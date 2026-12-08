//! Inner-product kernels with a portable version and, on x86-64, AVX2+FMA
//! versions picked at run time, so one binary runs on any x86-64 CPU and
//! uses the wide units where they exist.
//!
//! The portable versions keep lane-wise accumulators: the reduction order
//! is fixed per lane, so the compiler vectorizes them for the baseline
//! target without reassociating float adds.

use super::gguf::Q8_BLOCK as BLOCK;

/// Whether the AVX2+FMA kernels run on this CPU.
#[cfg(target_arch = "x86_64")]
fn wide() -> bool {
    use std::sync::OnceLock;
    static WIDE: OnceLock<bool> = OnceLock::new();
    *WIDE.get_or_init(|| {
        std::env::var_os("GHOST_PORTABLE_KERNELS").is_none()
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
    })
}

/// Name of the kernel set in use, for benchmark reports.
#[cfg(feature = "bench")]
pub fn active() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    if wide() {
        return "avx2+fma";
    }
    "portable"
}

/// `Σ_b scale[b] · (quants[b] · x[b])` over 32-wide blocks.
#[inline]
pub fn dot_q8(quants: &[[i8; BLOCK]], scales: &[f32], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if wide() {
        // SAFETY: the CPU supports AVX2 and FMA (checked above).
        return unsafe { x86::dot_q8(quants, scales, x) };
    }
    portable::dot_q8(quants, scales, x)
}

/// `a · b`.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if wide() {
        // SAFETY: the CPU supports AVX2 and FMA (checked above).
        return unsafe { x86::dot_f32(a, b) };
    }
    portable::dot_f32(a, b)
}

/// `a · b[t]` for four rows of `b` at once: independent accumulator chains
/// keep the multiply and add pipes busy (the multi-token path is
/// compute-bound).
#[inline]
pub fn dot4(a: &[f32], b: [&[f32]; 4]) -> [f32; 4] {
    assert!(b.iter().all(|row| row.len() >= a.len() / 8 * 8));
    #[cfg(target_arch = "x86_64")]
    if wide() {
        // SAFETY: the CPU supports AVX2 and FMA (checked above).
        return unsafe { x86::dot4(a, b) };
    }
    portable::dot4(a, b)
}

/// One query head's attention: `out = Σ_t softmax(scale · q · k_t) · v_t`,
/// where `k_t` and `v_t` are `q.len()` floats at `offset` in each
/// `stride`-wide row of `keys` and `values`, followed by the `own` key and
/// value rows when given. `scores` is scratch space.
#[inline]
pub fn attend(
    q: &[f32],
    (keys, values): (&[f32], &[f32]),
    own: Option<(&[f32], &[f32])>,
    (stride, offset): (usize, usize),
    scale: f32,
    scores: &mut Vec<f32>,
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if wide() {
        // SAFETY: the CPU supports AVX2 and FMA (checked above).
        return unsafe {
            x86::attend(q, (keys, values), own, (stride, offset), scale, scores, out)
        };
    }
    portable::attend(q, (keys, values), own, (stride, offset), scale, scores, out);
}

/// `out[b] = scale[b] · quants[b]` for 32-wide blocks.
#[inline]
pub fn dequantize(quants: &[[i8; BLOCK]], scales: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if wide() {
        // SAFETY: the CPU supports AVX2 and FMA (checked above).
        return unsafe { x86::dequantize(quants, scales, out) };
    }
    portable::dequantize(quants, scales, out);
}

pub mod portable {
    use super::BLOCK;

    #[allow(
        clippy::suboptimal_flops,
        reason = "mul_add is a libm call without target FMA"
    )]
    pub fn dot_q8(quants: &[[i8; BLOCK]], scales: &[f32], x: &[f32]) -> f32 {
        let (xs, _) = x.as_chunks::<BLOCK>();
        let mut acc = [0f32; 8];
        for ((q, x), &scale) in quants.iter().zip(xs).zip(scales) {
            let mut block = [0f32; 8];
            for (qc, xc) in q.as_chunks::<8>().0.iter().zip(x.as_chunks::<8>().0) {
                for k in 0..8 {
                    block[k] += f32::from(qc[k]) * xc[k];
                }
            }
            for k in 0..8 {
                acc[k] += scale * block[k];
            }
        }
        acc.iter().sum()
    }

    #[allow(
        clippy::suboptimal_flops,
        reason = "mul_add is a libm call without target FMA"
    )]
    pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let mut acc = [0f32; 8];
        for (x, y) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
            for k in 0..8 {
                acc[k] += x[k] * y[k];
            }
        }
        acc.iter().sum()
    }

    #[allow(
        clippy::suboptimal_flops,
        reason = "mul_add is a libm call without target FMA"
    )]
    pub fn dot4(a: &[f32], b: [&[f32]; 4]) -> [f32; 4] {
        let (a, _) = a.as_chunks::<8>();
        let b = b.map(|row| row.as_chunks::<8>().0);
        let mut acc = [[0f32; 8]; 4];
        for (i, x) in a.iter().enumerate() {
            for (acc, row) in acc.iter_mut().zip(&b) {
                for k in 0..8 {
                    acc[k] += x[k] * row[i][k];
                }
            }
        }
        acc.map(|lanes| lanes.iter().sum())
    }

    pub fn attend(
        q: &[f32],
        (keys, values): (&[f32], &[f32]),
        own: Option<(&[f32], &[f32])>,
        (stride, offset): (usize, usize),
        scale: f32,
        scores: &mut Vec<f32>,
        out: &mut [f32],
    ) {
        let width = q.len();
        scores.clear();
        let (own_k, own_v) = own.unzip();
        scores.extend(
            keys.chunks_exact(stride)
                .chain(own_k)
                .map(|k| dot_f32(q, &k[offset..offset + width]) * scale),
        );
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0f32;
        for s in scores.iter_mut() {
            *s = (*s - max).exp();
            sum += *s;
        }
        out.fill(0.0);
        for (&p, v) in scores.iter().zip(values.chunks_exact(stride).chain(own_v)) {
            axpy(out, p / sum, &v[offset..offset + width]);
        }
    }

    pub fn dequantize(quants: &[[i8; BLOCK]], scales: &[f32], out: &mut [f32]) {
        for ((chunk, q), &scale) in out
            .as_chunks_mut::<BLOCK>()
            .0
            .iter_mut()
            .zip(quants)
            .zip(scales)
        {
            for (o, &q) in chunk.iter_mut().zip(q) {
                *o = f32::from(q) * scale;
            }
        }
    }

    #[allow(
        clippy::suboptimal_flops,
        reason = "mul_add is a libm call without target FMA"
    )]
    pub fn axpy(out: &mut [f32], w: f32, v: &[f32]) {
        for (o, &x) in out.iter_mut().zip(v) {
            *o += w * x;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::{
        __m256, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_loadl_epi64, _mm_movehl_ps,
        _mm_shuffle_ps, _mm256_castps256_ps128, _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps,
        _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };

    use super::BLOCK;

    #[target_feature(enable = "avx2,fma")]
    fn hsum(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps::<1>(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        _mm_cvtss_f32(s)
    }

    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q8(quants: &[[i8; BLOCK]], scales: &[f32], x: &[f32]) -> f32 {
        let blocks = quants.len().min(scales.len()).min(x.len() / BLOCK);
        let mut acc = _mm256_setzero_ps();
        for b in 0..blocks {
            let q = quants[b].as_ptr();
            let xb = &x[b * BLOCK..(b + 1) * BLOCK];
            // SAFETY: `q` points at 32 bytes and `xb` at 32 floats; each load
            // reads 8 of them.
            let block = unsafe {
                let mut sum = _mm256_setzero_ps();
                for k in 0..4 {
                    let bytes = _mm_loadl_epi64(q.add(8 * k).cast());
                    let w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
                    sum = _mm256_fmadd_ps(w, _mm256_loadu_ps(xb.as_ptr().add(8 * k)), sum);
                }
                sum
            };
            acc = _mm256_fmadd_ps(_mm256_set1_ps(scales[b]), block, acc);
        }
        hsum(acc)
    }

    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len()) / 8 * 8;
        let (mut s0, mut s1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let mut i = 0;
        // SAFETY: every load reads 8 floats below `n`.
        unsafe {
            while i + 16 <= n {
                s0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a.as_ptr().add(i)),
                    _mm256_loadu_ps(b.as_ptr().add(i)),
                    s0,
                );
                s1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a.as_ptr().add(i + 8)),
                    _mm256_loadu_ps(b.as_ptr().add(i + 8)),
                    s1,
                );
                i += 16;
            }
            if i < n {
                s0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a.as_ptr().add(i)),
                    _mm256_loadu_ps(b.as_ptr().add(i)),
                    s0,
                );
            }
        }
        hsum(std::arch::x86_64::_mm256_add_ps(s0, s1))
    }

    /// # Safety
    /// The CPU must support AVX2 and FMA; every row of `b` holds at least
    /// `a.len() / 8 * 8` floats.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot4(a: &[f32], b: [&[f32]; 4]) -> [f32; 4] {
        let n = a.len() / 8 * 8;
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i < n {
            // SAFETY: `i + 8 <= n`, within `a` and every row of `b`.
            unsafe {
                let x = _mm256_loadu_ps(a.as_ptr().add(i));
                for t in 0..4 {
                    acc[t] = _mm256_fmadd_ps(x, _mm256_loadu_ps(b[t].as_ptr().add(i)), acc[t]);
                }
            }
            i += 8;
        }
        acc.map(|v| hsum(v))
    }

    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn attend(
        q: &[f32],
        (keys, values): (&[f32], &[f32]),
        own: Option<(&[f32], &[f32])>,
        (stride, offset): (usize, usize),
        scale: f32,
        scores: &mut Vec<f32>,
        out: &mut [f32],
    ) {
        let width = q.len();
        scores.clear();
        // SAFETY: same CPU features as this function.
        let (own_k, own_v) = own.unzip();
        scores.extend(
            keys.chunks_exact(stride)
                .chain(own_k)
                .map(|k| unsafe { dot_f32(q, &k[offset..offset + width]) } * scale),
        );
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0f32;
        for s in scores.iter_mut() {
            *s = (*s - max).exp();
            sum += *s;
        }
        let inv = 1.0 / sum;
        out.fill(0.0);
        for (&p, v) in scores.iter().zip(values.chunks_exact(stride).chain(own_v)) {
            // SAFETY: same CPU features as this function.
            unsafe { axpy(out, p * inv, &v[offset..offset + width]) };
        }
    }

    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dequantize(quants: &[[i8; BLOCK]], scales: &[f32], out: &mut [f32]) {
        let blocks = quants.len().min(scales.len()).min(out.len() / BLOCK);
        for b in 0..blocks {
            let scale = _mm256_set1_ps(scales[b]);
            let q = quants[b].as_ptr();
            // SAFETY: `q` points at 32 bytes and `out` holds 32 floats from
            // `b * BLOCK`; each step covers 8 of them.
            unsafe {
                let o = out.as_mut_ptr().add(b * BLOCK);
                for k in 0..4 {
                    let bytes = _mm_loadl_epi64(q.add(8 * k).cast());
                    let w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
                    _mm256_storeu_ps(o.add(8 * k), std::arch::x86_64::_mm256_mul_ps(w, scale));
                }
            }
        }
    }

    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy(out: &mut [f32], w: f32, v: &[f32]) {
        let n = out.len().min(v.len());
        let wv = _mm256_set1_ps(w);
        let mut i = 0;
        // SAFETY: every access covers 8 floats below `n`.
        unsafe {
            while i + 8 <= n {
                let o = out.as_mut_ptr().add(i);
                _mm256_storeu_ps(
                    o,
                    _mm256_fmadd_ps(wv, _mm256_loadu_ps(v.as_ptr().add(i)), _mm256_loadu_ps(o)),
                );
                i += 8;
            }
        }
        for k in i..n {
            out[k] = w.mul_add(v[k], out[k]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1 << 24) as f32 - 0.5
            })
            .collect()
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-4 * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn dispatched_kernels_match_the_portable_ones() {
        let a = data(576, 1);
        let rows: Vec<Vec<f32>> = (0..4).map(|t| data(576, 10 + t)).collect();
        assert!(close(
            dot_f32(&a, &rows[0]),
            portable::dot_f32(&a, &rows[0])
        ));
        let b = [&rows[0][..], &rows[1], &rows[2], &rows[3]];
        for (x, y) in dot4(&a, b).into_iter().zip(portable::dot4(&a, b)) {
            assert!(close(x, y), "{x} vs {y}");
        }
        let quants: Vec<[i8; BLOCK]> = (0..576 / BLOCK)
            .map(|b| std::array::from_fn(|k| ((b * 31 + k * 7) % 255) as i8))
            .collect();
        let scales = data(576 / BLOCK, 3);
        assert!(close(
            dot_q8(&quants, &scales, &a),
            portable::dot_q8(&quants, &scales, &a)
        ));
        let mut wide_rows = vec![0f32; 576];
        let mut narrow = vec![0f32; 576];
        dequantize(&quants, &scales, &mut wide_rows);
        portable::dequantize(&quants, &scales, &mut narrow);
        assert_eq!(wide_rows, narrow);
        let keys = data(64 * 3 * 20, 7);
        let values = data(64 * 3 * 20, 8);
        let (mut scores, mut fast, mut slow) = (Vec::new(), vec![0f32; 64], vec![0f32; 64]);
        attend(
            &a[..64],
            (&keys, &values),
            Some((&keys[..192], &values[..192])),
            (192, 64),
            0.125,
            &mut scores,
            &mut fast,
        );
        portable::attend(
            &a[..64],
            (&keys, &values),
            Some((&keys[..192], &values[..192])),
            (192, 64),
            0.125,
            &mut scores,
            &mut slow,
        );
        assert!(fast.iter().zip(&slow).all(|(x, y)| close(*x, *y)));
    }
}
