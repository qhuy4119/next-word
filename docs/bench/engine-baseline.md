# Engine baseline (upstream decoder and search)

Engine code: the upstream engine at the fork point plus work counters only (`Session::stats`, the
`bench` feature, and a worker-count override that defaults to the upstream value). The algorithm is unchanged.

- Machine: Ryzen 9 5950X (16C/32T, AVX2+FMA), DDR4-3200, Windows 11. The machine was shared with
  other agent sessions during the runs (40–85 % total CPU busy before the benchmark started), so
  tail latencies are inflated by preemption. Work counters (forwards, tokens) are load-independent.
- Build: `cargo build -p ghost-bench --release` (Rust 1.90.0, default release profile, no
  `target-cpu`; x86-64 baseline code). Decoder workers: upstream default
  `min(available_parallelism, 8)` = 8.
- Model: SmolLM2-135M Q8_0 (the hash-pinned files from `src/model/manifest.ts`).

## Replay

Command:

```
ghost-bench replay --corpus <snapshot>.jsonl --model-dir <models> --prompts 40 --max-words 40 --seed 7
```

- Corpus: snapshot of the private `prompts.jsonl` (4,100 rows at the time). Rows starting with
  `Task:` and exact repeats of an earlier row are dropped (repeats sit in the engine's recent-prompt
  memory and get copied verbatim: with them, precision read 96 %). 3,808 rows remain; the oldest
  80 % (3,046) are observed as history, the newest 20 % (762) are held out. 40 held-out prompts are
  sampled with seed 7, at most 40 prose words each.
- Simulation: each prose word (`prose_words`, the editor's line and buffer gates) is typed letter by
  letter. From the second letter on, each keystroke calls `complete(before, prefix)` with `before`
  the prompt text before the word (last 2,000 UTF-16 units) and the typed prefix. The first correct
  suggestion is accepted (`feedback(accepted)`, rest of the word skipped, its remaining characters
  count as saved); a wrong one is typed past. Held-out prompts that are not sampled are still
  observed, in order, so the memory evolves as in live use.
- Samples: 837 calls over 521 words.

| metric | p50 | p95 | p99 | mean |
|---|---|---|---|---|
| latency ms, all calls | 67.8 | 872.0 | 2986.0 | 182.8 |
| latency ms, calls without head scoring (797) | 66.7 | 201.4 | 912.4 | 90.5 |
| search expansions / call | 7 | 11 | 20 | 7.0 |
| decoder forwards / call | 5 | 8 | 11 | 5.1 |
| tokens forwarded / call | 6 | 179 | 601 | 28.6 |
| KV snapshot restores / call | 0 | 3 | 9 | 0.6 |

Shown on 74.1 % of calls; precision when shown 60.6 %; coverage 53.2 % of the 707 calls whose prefix
was not yet the whole word; characters saved 1,066 / 2,424 (44.0 %).

Observations:

- The first call after each submitted prompt re-scores the head (memory append, ~470 tokens after a
  trim): 40 of 837 calls, and they are the p95+ tail.
- Without head work, the tail comes from context prefill (a new word moves the context window; every
  ~16 words the anchor moves and ~100–180 tokens are re-scored) running at ~200 tokens/s.
- Expansions exceed forwards: the root row is memoized, and `ALTERNATIVES = 3` keeps expanding after
  the answer is known (expansion p99 hits the 20 budget).

## Forward microbenchmark

`ghost-bench micro --model-dir <models> --reps 20`: single-token forward after a KV cache of the
given length (20 timed reps after 3 warm-up), and the prefill of that many tokens in one call.
Filler tokens; timing does not depend on token identity.

| threads | KV len | single-token forward ms p50 / p90 | prefill tok/s |
|---|---|---|---|
| 1 | 100 | 35.77 / 36.76 | 50 |
| 1 | 700 | 46.62 / 49.29 | 42 |
| 1 | 1500 | 58.65 / 62.70 | 33 |
| 2 | 100 | 18.72 / 21.39 | 82 |
| 2 | 700 | 26.79 / 28.29 | 68 |
| 2 | 1500 | 34.86 / 37.89 | 48 |
| 4 | 100 | 11.50 / 11.98 | 136 |
| 4 | 700 | 16.83 / 17.50 | 111 |
| 4 | 1500 | 28.00 / 35.39 | 98 |
| 6 | 100 | 9.13 / 10.44 | 159 |
| 6 | 700 | 14.54 / 16.93 | 153 |
| 6 | 1500 | 20.28 / 26.56 | 115 |
| 8 | 100 | 8.16 / 8.96 | 241 |
| 8 | 700 | 11.07 / 12.73 | 215 |
| 8 | 1500 | 14.19 / 15.08 | 176 |
| 16 | 100 | 6.19 / 6.86 | 458 |
| 16 | 700 | 10.84 / 12.70 | 382 |
| 16 | 1500 | 22.39 / 25.51 | 245 |

One thread reads ~150 MB per forward in 36 ms (~4 GB/s), far below DDR4 bandwidth: the scalar
int8-to-float path is compute-bound, so the forward is not yet memory-bound. Prefill at
33–50 tokens/s per thread is likewise compute-bound (no wide FMA in the x86-64 baseline build).

## Cold head

`ghost-bench head`: open, observe the history, then the first completion with an empty `before`.

- Engine open (weights load and pool start): 128–322 ms.
- First completion: 1,789 ms (head of 468 tokens; 2.8–3.5 s in runs with heavier machine load).
- Next completion with the same context: 45 ms; a new context: 40 ms.
