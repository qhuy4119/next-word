# Engine results

Same setup as [engine-baseline.md](engine-baseline.md) unless stated: corpus snapshot (3,046
history / 762 held out after dropping `Task:` rows and repeats), 40 sampled prompts, seed 7, ≤ 40
words each, 837 calls over 521 words when the call sequence is unchanged. The machine is shared
with other agent sessions, so latency tails carry preemption noise; forwards and tokens do not.
Agreement compares the suffix shown at each (prompt, word, prefix) call against the baseline run.

## Replay per LM call

| step | code state | latency ms p50 / p95 / p99 | no-head latency p50 / p95 / p99 | forwards / call mean (p50 / p95) | expansions / call mean | tokens / call mean | precision | coverage | agreement |
|---|---|---|---|---|---|---|---|---|---|
| baseline | upstream engine + counters | 67.8 / 872 / 2986 | 66.7 / 201 / 912 | 5.1 (5 / 8) | 7.0 | 28.6 | 60.6 % | 53.2 % | — |
| lazy alternatives | lazy alternatives | 39.3 / 923 / 3301 | 37.5 / 213 / 995 | 3.1 (2 / 8) | 4.5 | 26.6 | 60.6 % | 53.2 % | 837/837 |
| typed-past on paint | paint-only exposure | 42.7 / 973 / 3332 | 40.7 / 221 / 1056 | 3.1 (2 / 8) | 4.5 | 26.6 | 60.6 % | 53.2 % | 837/837 |
| + cancellation (32-token prefill pieces) | + cancellation | 29.9 / 892 / 3037 | 27.7 / 143 / 913 | 3.8 (2 / 10) | 4.5 | 26.6 | 60.6 % | 53.2 % | 837/837 |
| + head warmed after each prompt | + head warm | 26.6 / 146 / 940 | same (no head work in calls) | 3.2 (2 / 8) | 4.5 | 7.6 | 60.6 % | 53.2 % | 837/837 |
| + AVX2+FMA kernels, 8 threads (default) | + AVX2+FMA | 21.9 / 96 / 335 | same | 3.2 (2 / 8) | 4.5 | 7.6 | 60.6 % | 53.2 % | 837/837 |
| same, 4 threads | + AVX2+FMA | 21.4 / 96 / 549 | same | 3.2 | 4.5 | 7.6 | 60.6 % | 53.2 % | 837/837 |
| same, 16 threads | + AVX2+FMA | 20.1 / 86 / 244 | same | 3.2 | 4.5 | 7.6 | 60.6 % | 53.2 % | 837/837 |
| sibling batching off (control run) | final | 22.8 / 103 / 356 | same | 3.2 (2 / 8) | 4.5 | 7.6 | 60.6 % | 53.2 % | 837/837 |
| sibling batching on | final, flag on | 28.2 / 132 / 375 | same | 2.6 (2 / 8) | 4.5 | 11.7 | 60.6 % | 53.2 % | 837/837 |

### Lazy alternatives

The search stops at the first completion when its confidence (computed against the mass refined so
far, a lower bound of the final one) already clears the show threshold and it is not typed past;
otherwise it resumes and performs exactly the expansions the eager search would have. Shown
suffixes agree on all 837 calls. The returned confidence is the lower bound when the search stops
early (max difference 0.59 against the eager value); it only feeds the ≥ 0.15 gate, which both
sides pass. Forwards per call drop 39 % and median latency 42 %; the tail is head and context
prefill, which this step does not touch.

### Typed-past on paint

`complete()` no longer records anything; the replay calls `painted()` for every suggestion it
shows, as the editor would. Agreement 837/837, identical work. Latency differences against the
previous row are machine noise (another agent's build overlapped this run).

### Cancellation

Prefill is split into 32-token decoder calls so a cancel lands within one piece (and pieces already
scored stay cached). The replay never cancels, so this row measures the cost of the split: more
forwards per call on prefill-heavy calls (p99 11 → 21), no visible latency cost (multi-token
efficiency at 32 tokens per pass is already near its plateau on this path). Cancellation itself is
covered by unit tests (engine: cancelled prefill keeps its pieces and resumes to the same rows;
addon: `cancel` reaches running and queued requests outside the job queue).

### Head warm

`ghost-bench head` (cold vs warmed, same history, 468-token head):

| | warm call | first completion | next completion, same context | new context |
|---|---|---|---|---|
| cold head | — | 2,473 ms | 39 ms | 21 ms |
| warmed head | 2,087 ms (off the typing path) | 17.7 ms | 34 ms | 18 ms |

In the replay, warming the head after each observed prompt (as the addon does after `ready()` and
`observe()`) removes head work from every completion call: all-call p95 872 → 146 ms, p99 2986 →
940 ms, tokens per call 28.6 → 7.6. The remaining tail is context prefill when the context anchor
moves. Persisting head KV was not pursued: the head is re-tokenized whenever the memory changes,
so a persisted KV would only help the first prompt after a restart, and the background warm
already hides that cost unless the user types within ~2 s of startup.

### AVX2+FMA kernels

Runtime dispatch (`is_x86_feature_detected!` once, cached) to `#[target_feature(enable =
"avx2,fma")]` kernels for the Q8 dot, f32 dot, four-row dot, row dequantization and per-head
attention; the portable kernels stay for other CPUs and are forced with
`GHOST_PORTABLE_KERNELS=1`. No NEON-specific code was added; the portable path is unchanged.

Numerics (`ghost-bench logits` in both modes, 64 rows after a 300-token prefix): max |Δ log-prob|
2.3e-5 over tokens above −20, top-1 identical on 64/64 rows. Replay: 837/837 shown suffixes agree
with the baseline.

Microbenchmark (single-token forward ms p50, prefill tok/s; machine 17–30 % busy, no other
benchmark running; portable numbers re-measured in the same session):

| threads | KV | portable fwd ms | AVX2 fwd ms | portable prefill tok/s | AVX2 prefill tok/s |
|---|---|---|---|---|---|
| 1 | 100 | 34.7 | 9.4 | 61 | 207 |
| 1 | 700 | 42.8 | 17.6 | 46 | 130 |
| 1 | 1500 | 52.8 | 23.4 | 38 | 92 |
| 4 | 100 | 11.2 | 7.4 | 148 | 445 |
| 4 | 700 | 15.7 | 9.8 | 124 | 314 |
| 4 | 1500 | 19.4 | 14.1 | 99 | 231 |
| 8 | 100 | 6.7 | 7.1 | 268 | 492 |
| 8 | 700 | 10.5 | 9.1 | 216 | 522 |
| 8 | 1500 | 14.6 | 12.1 | 186 | 394 |
| 16 | 100 | — | 6.1 | — | 1224 |
| 16 | 1500 | — | 13.0 | — | 591 |

Single-token decode at 8 threads was already near the memory/synchronization floor, so it barely
moves (llama.cpp on the same GGUF: 6.4–7.1 ms at ~100 KV, ~9 ms at ~1500). The win is in
multi-token prefill (2–3×) and one-thread decode (3.7×), which is what shrinks the replay tail:
p95 146 → 96 ms, p99 940 → 335 ms. The remaining KV-length cost is attention reading an f32 KV
cache once per query head (grouped-query heads re-read the same keys); an f16 cache or
group-shared attention would be the next step there.

Thread count: medians are flat from 4 to 16 threads; 16 threads trims the prefill tail (p99 335 →
244 ms) and halves background head warming, but each engine spins all its workers at barriers,
and on this shared machine (and with several sessions open) more spinning workers raise the risk
of preemption stalls. The default stays `min(available_parallelism, 8)`.

### Weights: load time and memory

`ghost-bench load` (open the engine, run one completion, read memory from outside):

| processes started together | load ms each | working set each | private each |
|---|---|---|---|
| 1 | 146 | 161 MB | 155 MB |
| 3 | 144–149 | 162 MB | 156 MB |

Load is already ~145 ms with the GGUF in the OS page cache and happens off the typing path. A
pre-split cache file mapped read-only would let processes share the ~140 MB of weights (projected,
not measured: private memory would fall to the KV cache and pass buffers), but it needs a mapped
storage path through the decoder (weights borrowed from the mapping instead of owned `Vec`s), a
cache file with its own invalidation, and platform mapping code. With 2–4 sessions on a 64 GB
machine that buys ~150–450 MB and no latency, so it was not implemented; it becomes worth doing
for many concurrent sessions or small-memory machines.

### Sibling batching (`SearchParams::sibling_batch`, default off)

When a node is expanded, its children that may be expanded later are scored in one decoder call
where each child sits at the same position and attends to the cached prefix and itself only
(`Decoder::forward_siblings`, with per-child KV snapshots so a later expansion re-enters the
branch without re-scoring). Rows match single-token scoring within 1e-4 in unit tests, and the
replay's shown suffixes agree 837/837.

Total work goes the wrong way on this corpus: forwards per call fall 3.2 → 2.6, but tokens per
call rise 7.6 → 11.7 because most prefetched siblings are never expanded (the lazy search usually
stops at the first completion), and each sibling also pays its own LM-head row. Median latency
rises 22.8 → 28.2 ms and p95 103 → 132 ms against a control run made back to back. The flag stays
off.

## Final before/after (back to back, same session)

Baseline build (upstream engine + counters), then the final build (all steps, sibling batching
off, default threads), run one after the other. The machine was **not idle**: other agent sessions
kept total CPU 20–85 % busy (sampled before each run); no llama.cpp benchmark process was running.

| | baseline | final |
|---|---|---|
| latency ms p50 / p95 / p99, all 837 calls | 59.6 / 863 / 2803 | 21.5 / 90 / 365 |
| latency ms mean | 164.9 | 38.3 |
| calls with head scoring | 40 | 0 (warmed off the typing path) |
| forwards / call mean (p95) | 5.1 (8) | 3.2 (8) |
| expansions / call mean | 7.0 | 4.5 |
| tokens forwarded / call mean (p99) | 28.6 (601) | 7.6 (177) |
| precision / coverage / chars saved | 60.6 % / 53.2 % / 44.0 % | identical |
| shown-suffix agreement | — | 837/837 |
| first completion after load, cold head | 1,661 ms | 644 ms (18 ms once warmed; warm takes 532 ms in background) |

## Engine API for the addon and sidecar

`ghost_predictor::Predictor` (Rust):

- `complete(&mut self, query: &Query) -> Option<Suggestion>`: pure with respect to learned and
  typed-past state.
- `complete_until(&mut self, query: &Query, stop: &dyn Fn() -> bool) -> Option<Suggestion>`:
  returns `None` early once `stop()` holds; never a failure.
- `painted(&mut self, query: &Query, suffix: &str)`: call when the suggestion is actually drawn.
- `warm(&mut self, before: &str, stop: &dyn Fn() -> bool)`: `""` scores the head; a non-empty
  `before` also pre-scores its context.
- `observe`, `feedback`, `persist`: unchanged.
- `ghost_predictor::Generations` (clone, share across threads): `cancel_through(gen)` from the
  receiving thread, `is_cancelled(gen)` as the `stop` predicate.

napi `TextPredictor` (JS numbers for generations):

- `complete(before: string, prefix: string, generation?: number): Promise<PredictedWord | null>`
- `cancel(generation: number): void` (sync, outside the queue; cancels that generation and older)
- `painted(before: string, prefix: string, suffix: string): Promise<void>`
- `ready()`, `observe(prompts)` now also queue a background head warm that yields to queued
  completions; `feedback`, `persist`, `close` unchanged.
