# Shared transformed CPU weights

Local implementation and measurements, 2026-12-28. Baseline: `f7042b1`.
No installed plugin, existing session, or user memory file was changed.

## Implementation

Both the Claude sidecar and Pi native addon use `native/predictor`, so the cache
is selected in the common `LlamaWeights::open` / `CpuLlama::load` path. No daemon,
lazy startup, kernel change, or shared mutable session/KV state was added.

- A BLAKE3 content key covers the complete open GGUF source, serialized config,
  and cache layout version. Replacing source bytes or changing model config
  selects a different filename, independent of timestamps. Hashing uses the same
  open source handle subsequently indexed by the GGUF loader, then rewinds it.
- Cache filename: `.next-word-weights-v1-<content-key>.bin`, next to the model.
  It contains the existing split i8 quants / f32 scales after Q/K row reordering
  and QKV fusion, plus immutable norm and RoPE tables. Its 80-byte header holds
  magic/version, source key, payload checksum, and total length.
- Readers require a regular non-symlink file, exact version, source key, expected
  shape-derived length, checksum, aligned typed slices, and complete consumption.
  Shape-size calculations are checked. The map is read-only; each typed buffer
  owns an `Arc` to keep it alive. No pointers borrow a moved/dropped owner.
- On a miss, the original loader transforms one tensor at a time into an
  exclusively created temporary file in the same directory. It flushes and syncs
  the completed header/payload before atomic no-clobber publication. Losers map
  the complete winner. Neither existing targets nor mapped files are modified,
  replaced, truncated, or deleted by the implementation.
- Streaming matters on Linux: building a full owned model then dropping it after
  mapping left 119 MiB of allocator-retained anonymous memory per creator.
  Streaming reduced the measured cold creators to 12.3 MiB anonymous PSS.
- Missing permissions, disk/I/O/publication/mapping errors, or an invalid existing
  cache fall back to the original owned loader. Failed streaming reuses the
  seekable source; normal errors/losing races clean their own temporary files.
  A process publishing while another is loading must not leave the loser owned.

### Disk, trust, and cleanup

The measured real-model cache is **153,527,632 bytes (146.42 MiB)**. Each distinct
source/config/layout needs another file; old versions are not automatically
collected. Concurrent cold creators can temporarily each write a file of that
size, although only one final file is published. A killed creator can leave an
unused `.next-word-weights-*.tmp`; no later reader treats a temporary as a cache.

The model/cache directory must be trusted and stable. Read-only mmap cannot
protect against another program writing/truncating a mapped file. The type check
rejects malformed filesystem entries, not a hostile directory rename race.
Checksums detect corruption; they are not authentication against a writer with
access to this directory. Cache files contain pretrained weights, not prompts.

A corrupt existing cache is deliberately left untouched: engines remain usable
with owned weights until it is removed while no engines use it. For cleanup,
first stop all engines that use that model folder; then remove only the derived
`.next-word-weights-v1-*.bin` and abandoned `.next-word-weights-*.tmp` files. Do not
remove the source GGUF/config/tokenizer or session memory files. Old binaries
ignore these derived files, so rolling back the binary does not require changing
model/user data. Do not modify or delete a cache in a live model directory as a
repair step.

## Measured memory

All real-model tests used copied assets and new test processes. Windows binaries
were built from baseline HEAD in a separate source tree and from the local
implementation. Linux ran in a temporary Docker `rust:1.90.0-slim-bookworm`
container on WSL2, x86_64/glibc. Measurements follow one completion so weights
have actually been touched. MiB means 1,048,576 bytes.

### Windows x64

| mode | processes | private committed memory per process | working set per process |
|---|---:|---:|---:|
| baseline owned | 3 | 155.29–155.57 MiB | 160.03–160.31 MiB |
| cache creation (streaming) | 1 | 9.22 MiB | 161.32 MiB |
| existing cache | 3 | 8.89–9.21 MiB | 159.30–159.74 MiB |

The reduction is about **146 MiB private commit per process**. Working set/RSS
alone does not show the saving because it includes the shared mapped pages.

### Linux x86_64

`/proc/<pid>/smaps_rollup`, three concurrent processes; PSS apportions shared
pages rather than counting them once for every process.

| mode | RSS per process | anonymous PSS per process | combined PSS |
|---|---:|---:|---:|
| baseline owned | 163.0–163.1 MiB | 158.7 MiB | 479.8 MiB |
| simultaneous cache creation | 161.4–161.8 MiB | 12.3 MiB | 185.7 MiB |
| existing cache | 157.1–157.3 MiB | 6.3 MiB | 169.1 MiB |

Warm aggregate PSS fell **310.7 MiB for three processes**. Four independent cold
launch groups (one simultaneous and three staggered by 220 ms) mapped all 12/12
processes to their group's winning inode, with one final file and no temporary
leftovers. THP was `madvise`; no anonymous/file huge pages were used in these
samples. THP-enabled performance remains unverified.

### Latency and parity

The busy shared host produced unstable timings, so these runs establish no
speedup or latency regression bound. One Windows run measured 1,918 ms for first
cache creation, and 376–514 ms for three warm hits. Earlier baseline concurrent
loads ranged 777–1,894 ms. Full source + cache checksum scans are intentional
startup costs, outside the typing path. Every open scans approximately 285 MiB
(about 298 MB decimal) across the GGUF and transformed cache. Concurrent engines
each repeat these scans; there is no shared hash-result service. The source scan
also populates the original GGUF in the OS page cache, so both original and
transformed files can occupy evictable file-cache memory after startup. This is
not private per-engine memory, but it is additional global cache occupancy until
reclaimed. The historical ~146–209 ms baseline opens and these 376–514 ms warm
hits suggest a startup-time trade-off; the runs were not controlled enough to
quantify it. Reusing source identity based on timestamps would change the current
content-validation guarantee and is not implemented. Decoder microbenchmarks
also had large scheduler outliers; do not interpret this as a speed claim.

Original/current real-model logits were byte-identical: 64 × 49,152 f32 values.
Linux checked both AVX2+FMA and forced portable kernels against their respective
baseline output. The Windows real-model sidecar integration suite passed; two
freshly built addon engines returned the same completion/confidence with separate
temporary state directories.

## Verification

Windows: workspace tests, workspace clippy with `-D warnings`, rustfmt, and
`git diff --check` passed. The workspace's real-model test normally skips without
`NEXT_WORD_MODEL_DIR`; it was also run separately with copied real assets and
passed. Linux predictor/sidecar release tests were run with real assets: **74/74
passed** (45 predictor unit, 2 contract, 13 sidecar unit, 2 real-model integration,
12 serve). A real FIFO at the exact cache-key path also returned normally within
a 35-second limit, preserved the FIFO inode, and produced baseline-identical
logits.
Windows ARM64 and Linux ARM64 were **not built or run locally**; the mapping,
byte order, alignment checks, and format are portable to both little-endian
architectures, but that is not runtime evidence. macOS was not tested.

New tests cover exact owned/mapped logits, independent KV/truncation, content and
config invalidation, seven corrupt layouts, inaccessible cache location,
interrupted streaming/cleanup/fallback, deterministic staged publication and
mapped-winner preservation, a paused-transform publication race, separate-process
cold startup, typed bounds/alignment, and Unix symlink rejection. Initial parity
was RED before implementation; checksum/source-key/staging mutation checks failed
for the expected reasons, then were restored. The paused-transform regression
failed on the initial implementation before the streaming/race correction. The
Unix symlink test also failed before adding the regular-file check. No existing
decoder guard, limit, timeout, or special case was loosened.

Local raw evidence (ignored build output):
`native/target/cache-bench-results/`, including `windows-memory-streaming.json`,
`baseline-micro.txt`, `cached-micro.txt`, and `linux/summary.txt` plus its referenced
logs (`tests-green`, `symlink-red`, `symlink-green`, `fifolog`). These are not release artifacts. Rust dependency inventory and license
texts were regenerated, including arrayref's BSD-2-Clause notice.

### Change-safety status

- Passed: 1 (Windows normal user; Linux UID 65534 denied-write fallback),
  3 (failure/cleanup tests preserve existing files and original owned loading),
  4 (first real write is the exclusive staging file in a copied model folder),
  5 (reviewed tests: only disposable cache/temp data is removed).
- Skipped: 2 (no external-system response mocks); 6–8 (no deployment or rollout
  was requested; installed plugins and running sessions were left alone).
- Open before release: ARM64 build/runtime verification, controlled latency/THP
  measurements, then a small explicit rollout with memory/fallback observation.
  Idle KV-buffer release is separate follow-up work and is not implemented here.
