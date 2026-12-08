# Sidecar round-trip latency

Code: the upstream engine at the fork point plus the `native/sidecar` crate, engine unchanged
from upstream (no cancellation inside a job, no painted/warm, Q8 weights copied per engine).
Machine: AMD Ryzen 9 5950X (16C/32T), 64 GB DDR4-3200, Windows 11. Build: `cargo build --release`
(toolchain 1.90.0, no `target-cpu`). Model: SmolLM2-135M Q8_0. Date: 2026-12-07. One run.

Reproduce:

```
cd native
cargo build --release -p next-word-sidecar
cargo run --release -p next-word-sidecar --example bench -- <model_dir>
```

Method: the client spawns `next-word-sidecar.exe`, talks over its stdin/stdout pipes with the real
framing, and awaits each reply before the next request. `health` is answered by the stdin reader
thread, so it measures pipes + framing + JSON only. `complete` replays 6 fixed public sentences
keystroke by keystroke (every word prefix of 2+ letters: 399 requests per session) after one
warm-up completion that scores the head. "Round trip" is client-side wall time; "in sidecar" is
the reply's `ms` (frame read to reply written); "engine" is `engineMs` (time inside
`Predictor::complete`).

| scenario | n | round trip p50 / p95 ms | in sidecar p50 / p95 ms | engine p50 / p95 ms | shown |
|---|---|---|---|---|---|
| health, no session | 2000 | 0.056 / 0.084 | 0.005 / 0.008 | - | 0 |
| health, 1 session loaded | 2000 | 0.051 / 0.078 | 0.005 / 0.009 | - | 0 |
| complete, 1 session | 399 | 21.25 / 75.78 | 21.13 / 75.67 | 21.10 / 75.64 | 129 |
| complete, 4 sessions in 1 process (lockstep) | 1596 | 52.44 / 223.14 | 52.34 / 222.90 | 52.32 / 221.53 | 516 |
| complete, 4 processes x 1 session | 1596 | 55.84 / 369.63 | 55.71 / 369.52 | 55.68 / 369.49 | 516 |

RSS: 167 MiB for one session; 654 MiB for 4 sessions in one process; ~168 MiB per process for 4
processes.

## Reading

- Protocol overhead is negligible: ~0.05 ms per round trip on Windows pipes, ~0.1 ms between
  engine time and client wall time for `complete`. All of the latency is the engine.
- One session: p50 21 ms, p95 76 ms per keystroke for back-to-back requests. The p95 is the
  first keystroke of each word, where the context changes and is re-prefilled.
- Four simultaneous typists slow each engine 2.5x at p50 and 3-5x at p95. Each engine builds a
  private 8-thread rayon pool, so 4 engines run 32 spinning workers on 32 logical cores and share
  memory bandwidth; batch-1 forwards are bandwidth-bound. Thread count per engine under
  concurrency is the engine's knob (see the thread-count results in
  [engine-results.md](engine-results.md)), not the sidecar's.
- The lockstep in-process case puts all 4 sessions' requests on one pipe; it is a stress shape,
  not what Claude Code does (one sidecar process per window). Neither scenario includes the
  cancellation the mod applies while typing, which skips superseded keystrokes entirely.
- Weights are per engine (~150 MiB each). Sharing mapped weights across sessions would cut the
  multi-session RSS, not the latency.
