//! Portable CPU decoder: 8-bit block-quantized weights, f32 activations.
//!
//! Batch-1 decoding reads every weight once per token, so it is bound by
//! memory bandwidth: the file's `Q8_0` blocks (one scale per 32 weights,
//! widened to f32 at load) cut the traffic 4× against f32 while activations
//! and accumulation stay f32 (no activation quantization).
//!
//! A forward pass is ~250 dependent steps of a few microseconds each, far
//! below what a work-stealing pool can hand out profitably (its idle workers
//! sleep between steps). So one pass runs SPMD:
//! [`rayon::ThreadPool::broadcast`] starts every worker of a private pool once,
//! each takes its share of every step (weight rows for mat-vecs, tokens or
//! heads elsewhere), and a spinning [`Barrier`] separates the steps. Workers
//! write disjoint ranges of shared buffers ([`Shared`]) between barriers.

use std::{
    io::{Read, Seek},
    marker::PhantomData,
    ops::Range,
    sync::atomic::{AtomicUsize, Ordering},
};

use super::{
    config::{Decoder, KvRow, LlamaConfig, LlamaWeights, Proj},
    gguf::{Q8_BLOCK as BLOCK, Q8Blocks},
    kernels::{self, dot_f32, dot4},
    weight_cache::{self, Buffer, Reader, Writer},
};

/// Row-major matrix of 8-bit blocks with one f32 scale per block.
struct Q8 {
    rows: usize,
    cols: usize,
    quants: Buffer<[i8; BLOCK]>,
    scales: Buffer<f32>,
}

impl Q8 {
    fn new(matrix: &Q8Blocks) -> Self {
        let (scales, quants): (Vec<_>, Vec<_>) = matrix.blocks().unzip();
        Self {
            rows: matrix.rows,
            cols: matrix.cols,
            quants: quants.into(),
            scales: scales.into(),
        }
    }

    fn write(&self, out: &mut Writer) -> anyhow::Result<()> {
        out.write(&self.quants)?;
        out.write(&self.scales)
    }

    fn mapped(input: &mut Reader, rows: usize, cols: usize) -> anyhow::Result<Self> {
        let blocks = rows
            .checked_mul(cols / BLOCK)
            .ok_or_else(|| anyhow::anyhow!("cache matrix overflow"))?;
        Ok(Self {
            rows,
            cols,
            quants: input.read(blocks)?,
            scales: input.read(blocks)?,
        })
    }

    const fn blocks_per_row(&self) -> usize {
        self.cols / BLOCK
    }

    /// `row_j · x`.
    #[inline]
    fn dot(&self, j: usize, x: &[f32]) -> f32 {
        let per = self.blocks_per_row();
        kernels::dot_q8(
            &self.quants[j * per..(j + 1) * per],
            &self.scales[j * per..(j + 1) * per],
            x,
        )
    }

    fn dequantize_row(&self, j: usize, out: &mut [f32]) {
        let per = self.blocks_per_row();
        kernels::dequantize(
            &self.quants[j * per..(j + 1) * per],
            &self.scales[j * per..(j + 1) * per],
            out,
        );
    }
}

/// `w_j · input[l]` for every token row `l < n` of `input`, reported through
/// `emit(l, value)`. One token uses the 8-bit dot directly; more tokens
/// dequantize the row once into `scratch` and reuse it.
fn row_times(
    w: &Q8,
    j: usize,
    input: &Shared<'_>,
    n: usize,
    scratch: &mut [f32],
    mut emit: impl FnMut(usize, f32),
) {
    let cols = w.cols;
    // SAFETY: every caller reads a step input written before the last barrier.
    let token = |l: usize| unsafe { input.get(l * cols..(l + 1) * cols) };
    if n == 1 {
        emit(0, w.dot(j, token(0)));
        return;
    }
    let weights = &mut scratch[..cols];
    w.dequantize_row(j, weights);
    let mut l = 0;
    while l + 4 <= n {
        let values = dot4(
            weights,
            [token(l), token(l + 1), token(l + 2), token(l + 3)],
        );
        for (t, value) in values.into_iter().enumerate() {
            emit(l + t, value);
        }
        l += 4;
    }
    for l in l..n {
        emit(l, dot_f32(weights, token(l)));
    }
}

/// Contiguous share `tid` of `0..total` split `threads` ways.
const fn share(total: usize, tid: usize, threads: usize) -> Range<usize> {
    let (base, extra) = (total / threads, total % threads);
    let start = tid * base + if tid < extra { tid } else { extra };
    start..start + base + if tid < extra { 1 } else { 0 }
}

/// Sense-free spinning barrier for the workers of one forward pass.
struct Barrier {
    arrived: AtomicUsize,
    generation: AtomicUsize,
    threads: usize,
}

impl Barrier {
    const fn new(threads: usize) -> Self {
        Self {
            arrived: AtomicUsize::new(0),
            generation: AtomicUsize::new(0),
            threads,
        }
    }

    fn wait(&self) {
        if self.threads == 1 {
            return;
        }
        let generation = self.generation.load(Ordering::Acquire);
        if self.arrived.fetch_add(1, Ordering::AcqRel) + 1 == self.threads {
            self.arrived.store(0, Ordering::Relaxed);
            self.generation.store(generation + 1, Ordering::Release);
            return;
        }
        let mut spins = 0u32;
        while self.generation.load(Ordering::Acquire) == generation {
            if spins < 1 << 14 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                // A preempted worker: stop burning its core.
                std::thread::yield_now();
            }
        }
    }
}

/// A buffer the workers of one pass share. Within a step each element is
/// written by at most one worker and not read by others; [`Barrier::wait`]
/// orders a step's writes before the next step's reads.
struct Shared<'a> {
    ptr: *mut f32,
    len: usize,
    _data: PhantomData<&'a mut [f32]>,
}

// SAFETY: `Shared` only hands out access through its unsafe methods, whose
// callers uphold the per-step disjointness rule above; the pointee is plain
// `f32` data borrowed for `'a`.
unsafe impl Send for Shared<'_> {}
// SAFETY: as above.
unsafe impl Sync for Shared<'_> {}

impl<'a> Shared<'a> {
    const fn new(data: &'a mut [f32]) -> Self {
        Self {
            ptr: data.as_mut_ptr(),
            len: data.len(),
            _data: PhantomData,
        }
    }

    /// # Safety
    /// No worker writes `range` during the current step.
    unsafe fn get(&self, range: Range<usize>) -> &[f32] {
        assert!(range.end <= self.len, "range past the buffer");
        assert!(range.start <= range.end, "inverted range");
        // SAFETY: in bounds (checked); no concurrent writer per the contract.
        unsafe { std::slice::from_raw_parts(self.ptr.add(range.start), range.len()) }
    }

    /// # Safety
    /// Only this worker touches `range` during the current step.
    #[expect(
        clippy::mut_from_ref,
        reason = "disjoint per-worker ranges, see the type docs"
    )]
    unsafe fn get_mut(&self, range: Range<usize>) -> &mut [f32] {
        assert!(range.end <= self.len, "range past the buffer");
        assert!(range.start <= range.end, "inverted range");
        // SAFETY: in bounds (checked); exclusive per the contract.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(range.start), range.len()) }
    }

    /// # Safety
    /// Only this worker touches element `at` during the current step.
    unsafe fn set(&self, at: usize, value: f32) {
        assert!(at < self.len);
        // SAFETY: in bounds (checked); exclusive per the contract.
        unsafe { self.ptr.add(at).write(value) }
    }
}

struct Layer {
    attn_norm: Buffer<f32>,
    /// `[q; k; v]` fused.
    qkv: Q8,
    out: Q8,
    mlp_norm: Buffer<f32>,
    gate: Q8,
    up: Q8,
    down: Q8,
}

/// The immutable model: weights and tables.
struct Weights {
    config: LlamaConfig,
    /// Token embedding, also the tied LM head.
    embed: Q8,
    layers: Vec<Layer>,
    norm: Buffer<f32>,
    cos: Buffer<f32>,
    sin: Buffer<f32>,
}

/// `SmolLM2` on the CPU.
pub struct CpuLlama {
    weights: Weights,
    pool: rayon::ThreadPool,
    threads: usize,
    /// Per layer `[position][kv_head][head_dim]`.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    len: usize,
}

fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean + eps).sqrt();
    for ((d, &v), &w) in out.iter_mut().zip(x).zip(weight) {
        *d = v * inv * w;
    }
}

/// Non-interleaved `RoPE` (`x·cos + rotate_half(x)·sin`) on every head of one
/// token.
#[allow(
    clippy::suboptimal_flops,
    reason = "mul_add is a libm call without target FMA (x86-64-v2 builds)"
)]
fn rope(x: &mut [f32], head_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = head_dim / 2;
    for head in x.chunks_mut(head_dim) {
        let (a, b) = head.split_at_mut(half);
        for i in 0..half {
            let (x1, x2) = (a[i], b[i]);
            a[i] = x1 * cos[i] - x2 * sin[i];
            b[i] = x1 * sin[i] + x2 * cos[i];
        }
    }
}

/// Dimensions of one forward pass.
#[derive(Clone, Copy)]
struct Pass {
    pos: usize,
    n: usize,
    keep_from: usize,
    threads: usize,
    /// Every token sits at `pos` and attends to the cache and itself only.
    siblings: bool,
}

/// Buffers of one forward pass, shared by its workers.
struct Buffers<'a> {
    /// Residual stream `[n][hidden]`.
    x: Shared<'a>,
    /// Normalized input of the current block `[n][hidden]`.
    h: Shared<'a>,
    /// `[n][hidden + 2·kv]`.
    qkv: Shared<'a>,
    /// Attention output `[n][hidden]`.
    attended: Shared<'a>,
    /// Projection output `[n][hidden]`.
    proj: Shared<'a>,
    /// `SwiGLU` activations `[n][inter]`.
    act: Shared<'a>,
    /// `[kept][vocab]`.
    logits: Shared<'a>,
    /// Per worker and kept row: `(max, Σ exp(v - max))` of its logits share.
    partial: Shared<'a>,
    keys: Vec<Shared<'a>>,
    values: Vec<Shared<'a>>,
}

impl CpuLlama {
    /// Load `weights` and start the worker pool; `threads` overrides the
    /// default worker count.
    ///
    /// # Errors
    /// Fails for missing, mistyped, or mis-shaped tensors and when no worker
    /// thread can be spawned.
    pub fn load(
        weights: LlamaWeights<impl Read + Seek>,
        threads: Option<usize>,
    ) -> anyhow::Result<Self> {
        if let Some(cache) = weights.cache.clone() {
            return Self::load_cached(weights, threads, &cache.path, cache.key);
        }
        Self::with_weights(Weights::load(weights)?, threads)
    }

    fn load_cached(
        mut weights: LlamaWeights<impl Read + Seek>,
        threads: Option<usize>,
        path: &std::path::Path,
        key: [u8; 32],
    ) -> anyhow::Result<Self> {
        let config = weights.config().clone();
        if let Ok(mapped) = Weights::mapped(config.clone(), path, &key) {
            return Self::with_weights(mapped, threads);
        }
        if !path.try_exists().unwrap_or(true) {
            // Transform one tensor at a time into staging. Building a full
            // owned model first leaves large freed arenas resident on glibc.
            // On failure the seekable source remains usable by the old loader.
            let published =
                weight_cache::publish(path, &key, |out| Weights::write_from(&mut weights, out));
            if published.is_ok()
                && let Ok(mapped) = Weights::mapped(config.clone(), path, &key)
            {
                return Self::with_weights(mapped, threads);
            }
        } else if let Ok(mapped) = Weights::mapped(config, path, &key) {
            // Another process may publish between the first open and the
            // existence check. Always try to use that winner before fallback.
            return Self::with_weights(mapped, threads);
        }
        // Invalid existing files are never repaired/replaced. Permissions,
        // disk full, mapping and publication errors retain the owned loader.
        Self::with_weights(Weights::load(weights)?, threads)
    }

    fn with_weights(weights: Weights, threads: Option<usize>) -> anyhow::Result<Self> {
        // Batch-1 mat-vecs saturate memory bandwidth well before all cores,
        // and every barrier waits for the slowest worker (efficiency cores).
        let threads = threads.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map_or(4, usize::from)
                .clamp(1, 8)
        });
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("pi-smollm-{i}"))
            .build()?;
        let count = weights.config.num_hidden_layers;
        Ok(Self {
            weights,
            pool,
            threads,
            keys: vec![Vec::new(); count],
            values: vec![Vec::new(); count],
            len: 0,
        })
    }

    fn forward_inner(
        &mut self,
        tokens: &[u32],
        keep_from: usize,
        siblings: bool,
    ) -> anyhow::Result<Vec<f32>> {
        let c = &self.weights.config;
        let (pos, n) = (self.len, tokens.len());
        anyhow::ensure!(
            pos + n <= c.max_position_embeddings,
            "sequence exceeds {} positions",
            c.max_position_embeddings
        );
        let (hidden, inter, vocab) = (c.hidden_size, c.intermediate_size, c.vocab_size);
        let kv_width = c.num_key_value_heads * c.head_dim();
        let kept = n - keep_from;
        let threads = self.threads;

        let mut x = vec![0f32; n * hidden];
        for (row, &token) in x.chunks_mut(hidden).zip(tokens) {
            anyhow::ensure!((token as usize) < vocab, "token {token} out of range");
            self.weights.embed.dequantize_row(token as usize, row);
        }
        let mut h = vec![0f32; n * hidden];
        let mut qkv = vec![0f32; n * (hidden + 2 * kv_width)];
        let mut attended = vec![0f32; n * hidden];
        let mut proj = vec![0f32; n * hidden];
        let mut act = vec![0f32; n * inter];
        let mut logits = vec![0f32; kept * vocab];
        let mut partial = vec![0f32; threads * kept * 2];
        for cache in self.keys.iter_mut().chain(self.values.iter_mut()) {
            cache.resize((pos + n) * kv_width, 0.0);
        }
        let buffers = Buffers {
            x: Shared::new(&mut x),
            h: Shared::new(&mut h),
            qkv: Shared::new(&mut qkv),
            attended: Shared::new(&mut attended),
            proj: Shared::new(&mut proj),
            act: Shared::new(&mut act),
            logits: Shared::new(&mut logits),
            partial: Shared::new(&mut partial),
            keys: self.keys.iter_mut().map(|k| Shared::new(k)).collect(),
            values: self.values.iter_mut().map(|v| Shared::new(v)).collect(),
        };
        let pass = Pass {
            pos,
            n,
            keep_from,
            threads,
            siblings,
        };
        let barrier = Barrier::new(threads);
        let weights = &self.weights;
        self.pool
            .broadcast(|ctx| weights.work(ctx.index(), pass, &buffers, &barrier));
        drop(buffers);
        self.len = if siblings { pos } else { pos + n };
        Ok(logits)
    }
}

impl Weights {
    fn load(mut weights: LlamaWeights<impl Read + Seek>) -> anyhow::Result<Self> {
        let config = weights.config().clone();
        let c = &config;
        let embed = Q8::new(&weights.embedding()?);
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for i in 0..c.num_hidden_layers {
            let (attn_norm, mlp_norm) = weights.norms(i)?;
            let mut project = |parts: &[Proj]| weights.stacked(i, parts).map(|m| Q8::new(&m));
            layers.push(Layer {
                attn_norm: attn_norm.into(),
                qkv: project(&[Proj::Q, Proj::K, Proj::V])?,
                out: project(&[Proj::Out])?,
                mlp_norm: mlp_norm.into(),
                gate: project(&[Proj::Gate])?,
                up: project(&[Proj::Up])?,
                down: project(&[Proj::Down])?,
            });
        }
        let norm = weights.output_norm()?;
        let (cos, sin) = c.rope_tables();
        Ok(Self {
            config,
            embed,
            layers,
            norm: norm.into(),
            cos: cos.into(),
            sin: sin.into(),
        })
    }

    fn write_from(
        weights: &mut LlamaWeights<impl Read + Seek>,
        out: &mut Writer,
    ) -> anyhow::Result<()> {
        let c = weights.config().clone();
        Q8::new(&weights.embedding()?).write(out)?;
        for i in 0..c.num_hidden_layers {
            let (attn_norm, mlp_norm) = weights.norms(i)?;
            out.write(&attn_norm)?;
            Q8::new(&weights.stacked(i, &[Proj::Q, Proj::K, Proj::V])?).write(out)?;
            Q8::new(&weights.stacked(i, &[Proj::Out])?).write(out)?;
            out.write(&mlp_norm)?;
            for part in [Proj::Gate, Proj::Up, Proj::Down] {
                Q8::new(&weights.stacked(i, &[part])?).write(out)?;
            }
        }
        out.write(&weights.output_norm()?)?;
        let (cos, sin) = c.rope_tables();
        out.write(&cos)?;
        out.write(&sin)
    }

    /// Derive every tensor extent from the validated config, never from cache
    /// offsets/counts. Checked arithmetic rejects oversized cache shapes.
    fn payload_size(c: &LlamaConfig) -> Option<usize> {
        let (h, i) = (c.hidden_size, c.intermediate_size);
        let kv = c.num_key_value_heads.checked_mul(c.head_dim())?;
        let matrix =
            |rows: usize, cols: usize| rows.checked_mul(cols / BLOCK)?.checked_mul(BLOCK + 4);
        let sum = |sizes: &[usize]| sizes.iter().try_fold(0usize, |a, b| a.checked_add(*b));
        let layer = sum(&[
            h.checked_mul(8)?,
            matrix(h.checked_add(kv.checked_mul(2)?)?, h)?,
            matrix(h, h)?,
            matrix(i, h)?.checked_mul(2)?,
            matrix(h, i)?,
        ])?;
        sum(&[
            matrix(c.vocab_size, h)?,
            c.num_hidden_layers.checked_mul(layer)?,
            h.checked_mul(4)?,
            c.max_position_embeddings
                .checked_mul(c.head_dim() / 2)?
                .checked_mul(8)?,
        ])
    }

    fn mapped(config: LlamaConfig, path: &std::path::Path, key: &[u8; 32]) -> anyhow::Result<Self> {
        let c = &config;
        let bytes = Self::payload_size(c).ok_or_else(|| anyhow::anyhow!("cache shape overflow"))?;
        let mut input = Reader::open(path, key, bytes)?;
        let (h, i) = (c.hidden_size, c.intermediate_size);
        let kv = c.num_key_value_heads * c.head_dim();
        let embed = Q8::mapped(&mut input, c.vocab_size, h)?;
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for _ in 0..c.num_hidden_layers {
            layers.push(Layer {
                attn_norm: input.read(h)?,
                qkv: Q8::mapped(&mut input, h + 2 * kv, h)?,
                out: Q8::mapped(&mut input, h, h)?,
                mlp_norm: input.read(h)?,
                gate: Q8::mapped(&mut input, i, h)?,
                up: Q8::mapped(&mut input, i, h)?,
                down: Q8::mapped(&mut input, h, i)?,
            });
        }
        let norm = input.read(h)?;
        let rope = c.max_position_embeddings * (c.head_dim() / 2);
        let cos = input.read(rope)?;
        let sin = input.read(rope)?;
        input.finish()?;
        Ok(Self {
            config,
            embed,
            layers,
            norm,
            cos,
            sin,
        })
    }

    /// One worker's part of a forward pass.
    #[allow(
        clippy::many_single_char_names,
        reason = "q/k/v/n/c follow the transformer notation"
    )]
    fn work(&self, tid: usize, pass: Pass, b: &Buffers<'_>, barrier: &Barrier) {
        let c = &self.config;
        let Pass {
            pos,
            n,
            keep_from,
            threads,
            siblings,
        } = pass;
        let (hidden, inter, vocab) = (c.hidden_size, c.intermediate_size, c.vocab_size);
        let (heads, kv_heads, head_dim) =
            (c.num_attention_heads, c.num_key_value_heads, c.head_dim());
        let (kv_width, group, half) = (kv_heads * head_dim, heads / kv_heads, head_dim / 2);
        let qkv_width = hidden + 2 * kv_width;
        let eps = c.rms_norm_eps as f32;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let my_tokens = share(n, tid, threads);
        // Dequantized weight rows (two for SwiGLU) and per-token gate values.
        let mut row = vec![0f32; 2 * hidden.max(inter)];
        let mut gates = vec![0f32; n];

        // `out[l][j] = w_j · input[l]` for this worker's rows of `w`.
        let matmul = |w: &Q8, input: &Shared<'_>, out: &Shared<'_>, row: &mut [f32]| {
            for j in share(w.rows, tid, threads) {
                row_times(w, j, input, n, row, |l, value| {
                    // SAFETY: element (l, j) belongs to this worker's rows.
                    unsafe { out.set(l * w.rows + j, value) }
                });
            }
        };

        for (index, layer) in self.layers.iter().enumerate() {
            for l in my_tokens.clone() {
                // SAFETY: token rows are this worker's in this step.
                unsafe {
                    rms_norm(
                        b.x.get(l * hidden..(l + 1) * hidden),
                        &layer.attn_norm,
                        eps,
                        b.h.get_mut(l * hidden..(l + 1) * hidden),
                    );
                };
            }
            barrier.wait();
            matmul(&layer.qkv, &b.h, &b.qkv, &mut row);
            barrier.wait();
            for l in my_tokens.clone() {
                let at = (pos + if siblings { 0 } else { l }) * half;
                // SAFETY: token rows are this worker's in this step, and so are
                // the KV positions they fill.
                let (q_row, keys, values) = unsafe {
                    (
                        b.qkv.get_mut(l * qkv_width..(l + 1) * qkv_width),
                        b.keys[index].get_mut((pos + l) * kv_width..(pos + l + 1) * kv_width),
                        b.values[index].get_mut((pos + l) * kv_width..(pos + l + 1) * kv_width),
                    )
                };
                let (q, kv) = q_row.split_at_mut(hidden);
                let (k, v) = kv.split_at_mut(kv_width);
                rope(
                    q,
                    head_dim,
                    &self.cos[at..at + half],
                    &self.sin[at..at + half],
                );
                rope(
                    k,
                    head_dim,
                    &self.cos[at..at + half],
                    &self.sin[at..at + half],
                );
                keys.copy_from_slice(k);
                values.copy_from_slice(v);
            }
            barrier.wait();
            let mut scores = Vec::new();
            for slot in share(n * heads, tid, threads) {
                let (l, head) = (slot / heads, slot % heads);
                let visible = if siblings { pos } else { pos + l + 1 };
                let offset = (head / group) * head_dim;
                let own = (pos + l) * kv_width..(pos + l + 1) * kv_width;
                // SAFETY: queries and KV rows were written before the barrier;
                // the output slot is this worker's.
                let (q, keys, values, own, out) = unsafe {
                    (
                        b.qkv.get(
                            l * qkv_width + head * head_dim..l * qkv_width + (head + 1) * head_dim,
                        ),
                        b.keys[index].get(0..visible * kv_width),
                        b.values[index].get(0..visible * kv_width),
                        siblings.then(|| {
                            (
                                b.keys[index].get(own.clone()),
                                b.values[index].get(own.clone()),
                            )
                        }),
                        b.attended.get_mut(slot * head_dim..(slot + 1) * head_dim),
                    )
                };
                kernels::attend(
                    q,
                    (keys, values),
                    own,
                    (kv_width, offset),
                    scale,
                    &mut scores,
                    out,
                );
            }
            barrier.wait();
            matmul(&layer.out, &b.attended, &b.proj, &mut row);
            barrier.wait();
            for l in my_tokens.clone() {
                let token = l * hidden..(l + 1) * hidden;
                // SAFETY: token rows are this worker's in this step.
                let (x, proj, h) = unsafe {
                    (
                        b.x.get_mut(token.clone()),
                        b.proj.get(token.clone()),
                        b.h.get_mut(token),
                    )
                };
                for (a, p) in x.iter_mut().zip(proj) {
                    *a += p;
                }
                rms_norm(x, &layer.mlp_norm, eps, h);
            }
            barrier.wait();
            // SwiGLU with gate and up rows side by side, so each worker
            // finishes its activations without another step.
            let (gate_row, up_row) = row.split_at_mut(hidden);
            for i in share(inter, tid, threads) {
                row_times(&layer.gate, i, &b.h, n, gate_row, |l, value| {
                    gates[l] = value
                });
                row_times(&layer.up, i, &b.h, n, up_row, |l, u| {
                    let g = gates[l];
                    // SAFETY: activation (l, i) belongs to this worker's rows.
                    unsafe { b.act.set(l * inter + i, g / (1.0 + (-g).exp()) * u) };
                });
            }
            barrier.wait();
            matmul(&layer.down, &b.act, &b.proj, &mut row);
            barrier.wait();
            for l in my_tokens.clone() {
                let token = l * hidden..(l + 1) * hidden;
                // SAFETY: token rows are this worker's in this step (and in the
                // next layer's first step, so no barrier is needed here).
                let (x, proj) = unsafe { (b.x.get_mut(token.clone()), b.proj.get(token)) };
                for (a, p) in x.iter_mut().zip(proj) {
                    *a += p;
                }
            }
        }

        let kept = n - keep_from;
        for l in my_tokens.filter(|&l| l >= keep_from) {
            let (src, dst) = (
                l * hidden..(l + 1) * hidden,
                (l - keep_from) * hidden..(l - keep_from + 1) * hidden,
            );
            // SAFETY: token rows are this worker's in this step; `h` rows of
            // kept tokens are rewritten by their own worker.
            unsafe { rms_norm(b.x.get(src), &self.norm, eps, b.h.get_mut(dst)) };
        }
        barrier.wait();
        // LM head over this worker's vocab rows, with a partial log-sum-exp.
        let rows = share(vocab, tid, threads);
        for l in 0..kept {
            // SAFETY: normalized rows were written before the barrier; the
            // logits slice and partial slot are this worker's.
            let (h, out, part) = unsafe {
                (
                    b.h.get(l * hidden..(l + 1) * hidden),
                    b.logits
                        .get_mut(l * vocab + rows.start..l * vocab + rows.end),
                    b.partial
                        .get_mut((tid * kept + l) * 2..(tid * kept + l) * 2 + 2),
                )
            };
            for (o, j) in out.iter_mut().zip(rows.clone()) {
                *o = self.embed.dot(j, h);
            }
            let max = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            part[0] = max;
            part[1] = out.iter().map(|&v| (v - max).exp()).sum();
        }
        barrier.wait();
        for l in 0..kept {
            // SAFETY: every worker's partials were written before the barrier.
            let parts = unsafe { b.partial.get(0..threads * kept * 2) };
            let slots =
                (0..threads).map(|t| (parts[(t * kept + l) * 2], parts[(t * kept + l) * 2 + 1]));
            let max = slots
                .clone()
                .map(|(m, _)| m)
                .fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = slots
                .map(|(m, s)| f64::from(s) * f64::from(m - max).exp())
                .sum();
            let log_z = max + sum.ln() as f32;
            // SAFETY: this worker's logits share.
            let out = unsafe {
                b.logits
                    .get_mut(l * vocab + rows.start..l * vocab + rows.end)
            };
            for v in out {
                *v -= log_z;
            }
        }
    }
}

impl CpuLlama {
    /// Keys and values stored at position `at` (which may lie past the
    /// cached length, where a sibling pass leaves them).
    fn kv_row(&self, at: usize) -> KvRow {
        let c = &self.weights.config;
        let width = c.num_key_value_heads * c.head_dim();
        let at = at * width..(at + 1) * width;
        let mut row = Vec::with_capacity(2 * width * self.keys.len());
        for (keys, values) in self.keys.iter().zip(&self.values) {
            row.extend_from_slice(&keys[at.clone()]);
            row.extend_from_slice(&values[at.clone()]);
        }
        KvRow::Host(row.into())
    }
}

impl Decoder for CpuLlama {
    fn vocab_size(&self) -> usize {
        self.weights.config.vocab_size
    }

    fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    fn last_kv(&self) -> anyhow::Result<KvRow> {
        anyhow::ensure!(self.len > 0, "empty KV cache");
        Ok(self.kv_row(self.len - 1))
    }

    fn forward_siblings(&mut self, tokens: &[u32]) -> anyhow::Result<(Vec<f32>, Vec<KvRow>)> {
        anyhow::ensure!(!tokens.is_empty(), "nothing to score");
        let pos = self.len;
        match self.forward_inner(tokens, 0, true) {
            Ok(rows) => Ok((
                rows,
                (pos..pos + tokens.len())
                    .map(|at| self.kv_row(at))
                    .collect(),
            )),
            Err(error) => {
                self.len = 0;
                Err(error)
            }
        }
    }

    fn restore(&mut self, at: usize, row: &KvRow) -> anyhow::Result<()> {
        let KvRow::Host(row) = row;
        anyhow::ensure!(at <= self.len, "restore past the cached length");
        let c = &self.weights.config;
        let width = c.num_key_value_heads * c.head_dim();
        anyhow::ensure!(
            row.len() == 2 * width * self.keys.len(),
            "KV row of another model"
        );
        for ((keys, values), layer) in self
            .keys
            .iter_mut()
            .zip(&mut self.values)
            .zip(row.chunks_exact(2 * width))
        {
            keys.resize((at + 1) * width, 0.0);
            values.resize((at + 1) * width, 0.0);
            keys[at * width..].copy_from_slice(&layer[..width]);
            values[at * width..].copy_from_slice(&layer[width..]);
        }
        self.len = at + 1;
        Ok(())
    }

    fn forward(&mut self, tokens: &[u32], keep_from: usize) -> anyhow::Result<Vec<f32>> {
        anyhow::ensure!(keep_from < tokens.len(), "nothing to score");
        let result = self.forward_inner(tokens, keep_from, false);
        if result.is_err() {
            self.len = 0;
        }
        result
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::{
        super::config::tests::{random_weights, tiny_config},
        *,
    };

    pub fn random(vocab: usize, seed: u64) -> CpuLlama {
        CpuLlama::load(random_weights(&tiny_config(vocab), seed), None).expect("random llama")
    }

    fn close(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4)
    }

    #[test]
    fn cached_and_truncated_forwards_match_a_full_pass() {
        let tokens = [1u32, 7, 3, 9, 4, 4, 2];
        let vocab = 12;
        let mut model = random(vocab, 7);
        let full = model.forward(&tokens, 0).expect("full");

        model.truncate(0);
        for (i, &t) in tokens.iter().enumerate() {
            let row = model.forward(&[t], 0).expect("step");
            assert!(close(&row, &full[i * vocab..(i + 1) * vocab]), "step {i}");
        }
        // Branch: cut back to 3 tokens, extend differently, then return.
        model.truncate(3);
        model.forward(&[11, 10], 0).expect("branch");
        model.truncate(3);
        let rest = model.forward(&tokens[3..], 1).expect("rest");
        assert!(close(&rest, &full[4 * vocab..]));
        let row_sum: f32 = rest[..vocab].iter().map(|lp| lp.exp()).sum();
        assert!((row_sum - 1.0).abs() < 1e-4, "log-probs are normalized");
    }

    #[test]
    fn siblings_match_scoring_each_alternative_alone() {
        let vocab = 12;
        let mut model = random(vocab, 4);
        model.forward(&[1, 7, 3], 2).expect("prefix");
        let (rows, kv) = model.forward_siblings(&[9, 4, 2]).expect("siblings");
        assert_eq!(model.len, 3, "the cache is unchanged");
        for (k, &token) in [9u32, 4, 2].iter().enumerate() {
            model.truncate(3);
            let alone = model.forward(&[token], 0).expect("alone");
            assert!(
                close(&rows[k * vocab..(k + 1) * vocab], &alone),
                "sibling {k}"
            );
            let (KvRow::Host(a), KvRow::Host(b)) = (&kv[k], model.last_kv().expect("kv"));
            assert!(close(a, &b), "sibling {k} KV");
        }
    }

    #[test]
    fn worker_count_does_not_change_the_result() {
        let tokens = [1u32, 7, 3, 9, 4];
        let mut many = random(40, 9);
        let mut one = random(40, 9);
        one.threads = 1;
        one.pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("pool");
        assert!(close(
            &many.forward(&tokens, 0).expect("many"),
            &one.forward(&tokens, 0).expect("one")
        ));
        assert!(close(
            &many.forward(&[5], 0).expect("many"),
            &one.forward(&[5], 0).expect("one")
        ));
    }

    #[test]
    fn overlong_sequences_fail_and_empty_the_cache() {
        let mut model = random(12, 1);
        let limit = model.weights.config.max_position_embeddings;
        model.forward(&vec![1; limit - 1], limit - 2).expect("fits");
        assert!(model.forward(&[1, 2], 1).is_err());
        assert_eq!(model.len, 0);
    }
}

#[cfg(test)]
mod cache_tests {
    use super::{
        super::config::tests::{random_weights, tiny_config},
        *,
    };

    // Contract: cached decoders return identical log probabilities and own their KV state.
    // Regression: omitting a projection/reorder or sharing mutable state breaks equality.
    // Uniqueness: existing decoder tests never reopen a file-backed transformed layout.
    // Seam: load_cached is the same cache path used by production open, not a test-only hook.
    #[test]
    fn mapped_weights_match_owned_and_keep_sessions_independent() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("weights.bin");
        let config = tiny_config(40);
        let mut owned = CpuLlama::load(random_weights(&config, 9), Some(1)).unwrap();
        let mut first =
            CpuLlama::load_cached(random_weights(&config, 9), Some(1), &path, [7; 32]).unwrap();
        let mut second =
            CpuLlama::load_cached(random_weights(&config, 9), Some(1), &path, [7; 32]).unwrap();
        assert!(first.weights.embed.quants.is_mapped());
        assert!(second.weights.embed.scales.is_mapped());
        let expected = owned.forward(&[1, 7, 3, 9], 0).unwrap();
        assert_eq!(first.forward(&[1, 7, 3, 9], 0).unwrap(), expected);
        second.forward(&[4, 2], 0).unwrap();
        first.truncate(2);
        owned.truncate(2);
        assert_eq!(
            first.forward(&[11], 0).unwrap(),
            owned.forward(&[11], 0).unwrap()
        );
        second.truncate(0);
        assert_eq!(second.forward(&[1, 7, 3, 9], 0).unwrap(), expected);
        drop((first, second));
        dir.close().unwrap();
    }

    #[test]
    fn invalid_caches_fall_back_without_rewriting_existing_files() {
        let dir = tempfile::tempdir().unwrap();
        let config = tiny_config(40);
        let path = dir.path().join("weights.bin");
        let key = [7; 32];
        drop(CpuLlama::load_cached(random_weights(&config, 9), Some(1), &path, key).unwrap());
        let valid = std::fs::read(&path).unwrap();
        let expected = CpuLlama::load(random_weights(&config, 9), Some(1))
            .unwrap()
            .forward(&[1, 7, 3], 0)
            .unwrap();
        // Magic/version, source identity, checksum, total size, quant bytes,
        // truncated payload and trailing bytes must all be rejected.
        for corruption in 0..7 {
            let mut bytes = valid.clone();
            match corruption {
                0 => bytes[0] ^= 1,
                1 => bytes[8] ^= 1,
                2 => bytes[40] ^= 1,
                3 => bytes[72] ^= 1,
                4 => bytes[80] ^= 127,
                5 => {
                    bytes.pop();
                }
                _ => bytes.push(0),
            }
            std::fs::write(&path, &bytes).unwrap();
            let mut model =
                CpuLlama::load_cached(random_weights(&config, 9), Some(1), &path, key).unwrap();
            assert!(
                !model.weights.embed.quants.is_mapped(),
                "corruption {corruption}"
            );
            assert_eq!(model.forward(&[1, 7, 3], 0).unwrap(), expected);
            assert_eq!(
                std::fs::read(&path).unwrap(),
                bytes,
                "never replace an existing cache"
            );
        }
        // Valid old model/config cache with the wrong identity is also stale.
        std::fs::write(&path, valid).unwrap();
        let model =
            CpuLlama::load_cached(random_weights(&config, 10), Some(1), &path, [8; 32]).unwrap();
        assert!(!model.weights.embed.quants.is_mapped());
    }

    #[test]
    fn unwritable_cache_location_keeps_owned_loader_available() {
        let dir = tempfile::tempdir().unwrap();
        // An ordinary file cannot be a directory on any supported OS, even
        // when the tests run as root. Exercise the actual filesystem error.
        let blocked = dir.path().join("not-a-directory");
        std::fs::write(&blocked, b"leave this file alone").unwrap();
        let config = tiny_config(40);
        let mut model = CpuLlama::load_cached(
            random_weights(&config, 9),
            Some(1),
            &blocked.join("weights.bin"),
            [7; 32],
        )
        .unwrap();
        assert!(!model.weights.embed.quants.is_mapped());
        assert_eq!(
            model.forward(&[1, 7, 3], 0).unwrap(),
            CpuLlama::load(random_weights(&config, 9), Some(1))
                .unwrap()
                .forward(&[1, 7, 3], 0)
                .unwrap()
        );
        assert_eq!(std::fs::read(&blocked).unwrap(), b"leave this file alone");
    }

    #[test]
    fn cache_process_child() {
        let Some(path) = std::env::var_os("NEXT_WORD_CACHE_TEST_PATH") else {
            return;
        };
        let config = tiny_config(40);
        let mut model = CpuLlama::load_cached(
            random_weights(&config, 9),
            Some(1),
            std::path::Path::new(&path),
            [7; 32],
        )
        .unwrap();
        assert!(model.weights.embed.quants.is_mapped());
        assert_eq!(
            model.forward(&[1, 7, 3], 0).unwrap(),
            CpuLlama::load(random_weights(&config, 9), Some(1))
                .unwrap()
                .forward(&[1, 7, 3], 0)
                .unwrap()
        );
    }

    #[test]
    fn concurrent_processes_publish_one_complete_cache() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("weights.bin");
        let children: Vec<_> = (0..4)
            .map(|_| {
                std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        "smollm::cpu::cache_tests::cache_process_child",
                        "--nocapture",
                    ])
                    .env("NEXT_WORD_CACHE_TEST_PATH", &path)
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::piped())
                    .spawn()
                    .unwrap()
            })
            .collect();
        for child in children {
            let output = child.wait_with_output().unwrap();
            assert!(
                output.status.success(),
                "child failed: {} {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        assert_eq!(
            std::fs::read_dir(dir.path()).unwrap().count(),
            1,
            "losing publishers clean temporary files"
        );
        let config = tiny_config(40);
        assert!(Weights::mapped(config, &path, &[7; 32]).is_ok());
    }

    #[test]
    fn file_loader_selects_shared_cache_and_invalidates_changed_source_or_config() {
        use super::super::config::tests::random_gguf;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        let config = tiny_config(40);
        std::fs::write(&path, random_gguf(&config, 9)).unwrap();
        let first = LlamaWeights::open(&path, config.clone()).unwrap();
        let original = first.cache.clone().unwrap();
        let mut engine = CpuLlama::load(first, Some(1)).unwrap();
        assert!(engine.weights.embed.quants.is_mapped());
        assert_eq!(
            engine.forward(&[1, 7, 3], 0).unwrap(),
            CpuLlama::load(random_weights(&config, 9), Some(1))
                .unwrap()
                .forward(&[1, 7, 3], 0)
                .unwrap()
        );
        // Keep the original mapping live while new model/config versions load.
        std::fs::write(&path, random_gguf(&config, 10)).unwrap();
        let next = LlamaWeights::open(&path, config.clone()).unwrap();
        assert_ne!(next.cache.as_ref().unwrap().key, original.key);
        assert_ne!(next.cache.as_ref().unwrap().path, original.path);
        let mut changed = CpuLlama::load(next, Some(1)).unwrap();
        assert!(changed.weights.embed.quants.is_mapped());
        assert_eq!(
            changed.forward(&[1, 7, 3], 0).unwrap(),
            CpuLlama::load(random_weights(&config, 10), Some(1))
                .unwrap()
                .forward(&[1, 7, 3], 0)
                .unwrap()
        );
        let mut other = config.clone();
        other.rope_theta = 20_000.0;
        let next = LlamaWeights::open(&path, other).unwrap();
        let current = LlamaWeights::open(&path, config).unwrap();
        assert_ne!(next.cache.unwrap().key, current.cache.unwrap().key);
        assert!(
            original.path.exists(),
            "old mappings are never replaced/deleted"
        );
    }
    #[test]
    fn publisher_that_loses_during_transform_maps_the_winner() {
        use super::super::{config::tests::random_gguf, gguf::Gguf};
        use std::{
            io::{Cursor, SeekFrom},
            sync::{Arc, atomic::AtomicBool, mpsc},
        };
        struct PausedRead {
            source: Cursor<Vec<u8>>,
            armed: Arc<AtomicBool>,
            ready: mpsc::Sender<()>,
            resume: mpsc::Receiver<()>,
        }
        impl Read for PausedRead {
            fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
                if self.armed.swap(false, Ordering::SeqCst) {
                    self.ready.send(()).unwrap();
                    self.resume.recv().unwrap();
                }
                self.source.read(bytes)
            }
        }
        impl Seek for PausedRead {
            fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
                self.source.seek(position)
            }
        }
        let config = tiny_config(40);
        let armed = Arc::new(AtomicBool::new(false));
        let (ready_tx, ready_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let reader = PausedRead {
            source: Cursor::new(random_gguf(&config, 9)),
            armed: armed.clone(),
            ready: ready_tx,
            resume: resume_rx,
        };
        let weights = LlamaWeights::new(Gguf::new(reader).unwrap(), config.clone()).unwrap();
        armed.store(true, Ordering::SeqCst);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("weights.bin");
        let losing_path = path.clone();
        let losing = std::thread::spawn(move || {
            CpuLlama::load_cached(weights, Some(1), &losing_path, [7; 32]).unwrap()
        });
        ready_rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .unwrap();
        let winner =
            CpuLlama::load_cached(random_weights(&config, 9), Some(1), &path, [7; 32]).unwrap();
        assert!(winner.weights.embed.quants.is_mapped());
        resume_tx.send(()).unwrap();
        let loser = losing.join().unwrap();
        assert!(
            loser.weights.embed.quants.is_mapped(),
            "loser reuses the complete published winner instead of staying owned"
        );
    }
    #[test]
    fn interrupted_stream_cleans_staging_and_retries_the_owned_loader() {
        use super::super::{config::tests::random_gguf, gguf::Gguf};
        use std::{
            io::{Cursor, SeekFrom},
            sync::{Arc, atomic::AtomicBool},
        };
        struct InterruptedRead {
            source: Cursor<Vec<u8>>,
            fail: Arc<AtomicBool>,
        }
        impl Read for InterruptedRead {
            fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
                if self.fail.swap(false, Ordering::SeqCst) {
                    return Err(std::io::Error::other("interrupted source read"));
                }
                self.source.read(bytes)
            }
        }
        impl Seek for InterruptedRead {
            fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
                self.source.seek(position)
            }
        }
        let config = tiny_config(40);
        let fail = Arc::new(AtomicBool::new(false));
        let reader = InterruptedRead {
            source: Cursor::new(random_gguf(&config, 9)),
            fail: fail.clone(),
        };
        let weights = LlamaWeights::new(Gguf::new(reader).unwrap(), config.clone()).unwrap();
        fail.store(true, Ordering::SeqCst);
        let dir = tempfile::tempdir().unwrap();
        let mut model =
            CpuLlama::load_cached(weights, Some(1), &dir.path().join("weights.bin"), [7; 32])
                .unwrap();
        assert!(!model.weights.embed.quants.is_mapped());
        assert_eq!(
            model.forward(&[1, 7, 3], 0).unwrap(),
            CpuLlama::load(random_weights(&config, 9), Some(1))
                .unwrap()
                .forward(&[1, 7, 3], 0)
                .unwrap()
        );
        assert_eq!(
            std::fs::read_dir(dir.path()).unwrap().count(),
            0,
            "failed stream leaves no partial cache or staging file"
        );
    }
}
