# Pi adapter: editor benchmark results

Machine: AMD Ryzen 9 5950X, 64 GB DDR4-3200, Windows 11. Node v26.12.1, Pi packages 1.3.0
(the repo's devDependencies). The machine was shared with other build jobs, so single runs
vary by up to 2x; the tables below use interleaved runs.

- Before: upstream editor, controller and query code at the fork point.
- After: the fork's Pi adapter, with revision-based updates, painted exposure, cancellation and the
  incremental prose mask.

## In-process A/B (primary result)

Plain `CustomEditor`, the before editor and the after editor are driven alternately in one
process (200 samples each, after 20 warm-up samples), with the packaged dictionary and a
model that returns no suggestion. "Typing" is five keys, each followed by a render. "Frame"
is one render of an unchanged editor (mean of 20). Microseconds, p50 / p95.

| Case | Plain editor | Before | After |
| --- | --- | --- | --- |
| short (15 chars) hit, typing | 95.9 / 222.6 | 160.6 / 338.7 | 172.6 / 351.9 |
| short miss, typing | 88.2 / 166.4 | 121.0 / 227.5 | 124.6 / 230.0 |
| long (13.9k chars) hit, typing | 1592.3 / 1984.1 | 3296.3 / 3967.8 | 2153.7 / 2641.4 |
| long miss, typing | 1631.8 / 1900.7 | 3304.9 / 3856.8 | 2122.0 / 2485.8 |
| short hit, frame | 1.1 / 2.1 | 3.5 / 7.1 | 2.8 / 5.9 |
| short miss, frame | 1.0 / 1.8 | 1.9 / 3.3 | 1.2 / 2.2 |
| long hit, frame | 269.5 / 316.8 | 286.5 / 341.2 | 278.6 / 329.9 |
| long miss, frame | 276.1 / 315.2 | 289.6 / 338.7 | 281.9 / 320.4 |

Ghost overhead above the plain editor on the long buffer drops from about 1,700 us to about
530 us per five keys. The short-buffer typing difference (+12 us per five keys) is within run
to run variation. The remaining frame overhead is `renderGhost` scanning the rendered rows.

Repaints no longer do dictionary or model work: the test "repaints read suggestion state
without recomputing it" pins zero controller updates and zero dictionary lookups across
repeated renders. Before, every render re-ran `controller.update` and the dictionary lookup.

## Whole-buffer prose mask (item 5)

`queryFor` on each keystroke at the end of the 13.9k-character buffer (seven keys per sample,
400 samples, interleaved), microseconds p50 / p95:

| Before | After |
| --- | --- |
| 234.4 / 423.2 | 43.2 / 99.9 |

Before, `ProseSource` re-masked the whole buffer whenever the text changed: about 213 us p50 /
411 us p95 for `maskNonProse` alone on this buffer, roughly 45% of the editor's per-key cost.
That is material for the dictionary path, which is synchronous on every keystroke, so the mask
is now extended or trimmed in place when letters, apostrophes, spaces or tabs are typed or
erased at the end of the buffer. Any other edit still rescans. A randomized test checks the
incremental mask against a full rescan.

## scripts/benchmark-editor.mjs

Separate processes, before and after alternated, medians of the per-run p50 / p95
(3 runs for long typing, 7 for the rest). These runs are noisier than the in-process A/B.

| Case | Before p50 / p95 | After p50 / p95 |
| --- | --- | --- |
| short hit, typing (us / 5 keys) | 216.5 / 380.4 | 347.9 / 627.4 |
| short miss, typing (us / 5 keys) | 125.0 / 191.9 | 230.3 / 319.4 |
| long hit, typing (us / 5 keys) | 3550.4 / 4532.3 | 2091.8 / 2476.6 |
| long miss, typing (us / 5 keys) | 3841.2 / 6150.0 | 2133.6 / 2459.5 |
| short hit, unchanged (us / frame) | 4.2 / 6.9 | 5.8 / 8.4 |
| short miss, unchanged (us / frame) | 1.9 / 2.9 | 1.9 / 3.3 |
| long hit, unchanged (us / frame) | 176.7 / 240.0 | 265.0 / 312.0 |
| long miss, unchanged (us / frame) | 291.2 / 339.4 | 246.5 / 289.6 |

The short-typing and long-hit-unchanged rows flip between runs (for example, six further
alternating pairs gave short hit typing p50 of 183 to 246 us before and 198 to 259 us after);
the in-process A/B above is the reliable comparison for them.

Work counts (`--counts`) are unchanged per typing sample: 5 queries, 4 dictionary ranks, and
2 (hit) or 4 (miss) model calls; 0 of each for unchanged frames.
