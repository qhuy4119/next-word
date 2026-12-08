# Tier-1 offline results (dictionary, word n-gram, combined)

- Code: `native/lexicon`, evaluation binary `lexicon-eval`, native build of the first complete tier-1 engine
  (before the WebAssembly packaging and the binary prior and state formats).
- Machine: Ryzen 9 5950X, 64 GB, Windows 11; rustc 1.90.0, `cargo build --release` (x86-64 baseline, no target-cpu), one thread.
- Corpus: `prompts.jsonl` from `scripts/extract-history.mjs` (human-typed prompts only), 4,100 prompts
  (Claude Code 591, Pi 3,509), 2026-06-25 to 2026-12-07. Private; only aggregates appear here.
- Split by time: train = first 80% (3,280 prompts), held out = last 20% (820 prompts, 8,983 prose words of
  3+ letters). Tuning used only the training period: fit on its first 80% (2,624 prompts), tune on its last
  20% (656 prompts).
- Vietnamese: the extracted corpus contains no Vietnamese-containing prompts (0 train, 0 held out), so the
  Vietnamese rows are empty. Vietnamese handling (NFC/NFD input, diacritics, casing) is covered by unit tests
  and by the parity fixtures (644 Vietnamese lookups), not by this replay.

## Method

Each held-out prompt is replayed in time order. Every prose word (both prose gates of the editor pass: not
in code spans/fences/HTML, not in paths, identifiers, slash-command lines, digits) of 3+ letters is typed one
letter at a time from a 2-letter prefix; `before` is the prompt text up to the word (capped at 2,000
characters, as the editor sends). At each keystroke the engine is asked once. A correct suggestion is
accepted (typing stops, the remaining characters count as saved, and the acceptance is fed back to the
dictionary); a wrong one is counted and typing continues. After the prompt is replayed it is learned, as the
live system does on submit.

- shown: share of keystroke states with a suggestion.
- precision when shown: correct / shown.
- chars saved: saved characters / characters of the replayed words.
- false per 100 words: wrong suggestions per 100 replayed words.

Operating points were chosen on the tuning split only: *utility* maximizes characters saved minus 2 x false
suggestions; *high-precision* maximizes characters saved subject to precision when shown >= 85%.

## Held-out results

| tier | words | keystroke states | shown | precision when shown | chars saved | false per 100 words |
|---|---|---|---|---|---|---|
| (a) dictionary (JS parity) | 8,983 | 28,372 | 8.3% | 90.1% | 8.0% | 2.6 |
| (b) n-gram, utility (KN, D 0.9, prior 3000, cache 0.05, threshold 0.70) | 8,983 | 21,198 | 37.0% | 77.5% | 31.2% | 19.6 |
| (b) n-gram, high-precision (KN, D 0.8, prior 3000, cache 0.05, threshold 0.90) | 8,983 | 23,314 | 24.2% | 86.8% | 24.3% | 8.3 |
| (c) combined, utility (dictionary first, else n-gram >= 0.70) | 8,983 | 21,188 | 37.3% | 77.1% | 31.2% | 20.2 |
| (c) combined, high-precision (dictionary first, else n-gram >= 0.94, AD D 0.9) | 8,983 | 23,567 | 23.7% | 86.4% | 23.6% | 8.5 |
| Vietnamese-containing prompts, all tiers | 0 | 0 | - | - | - | - |

Keystroke states differ between rows because typing stops at the first accepted suggestion.

Findings:

- The context-free dictionary is precise but rarely fires: at its policy (share >= 0.85, margin >= 4) it
  saves 8% of characters. The n-gram model at a similar precision (87%) saves 24%, three times as much, with
  8.3 false suggestions per 100 words instead of 2.6.
- Putting the dictionary first adds nothing measurable once the n-gram model is on: almost every confident
  dictionary answer is also a confident n-gram answer.
- Kneser-Ney won narrowly on this sparse personal data; it was not a given. Best tuning-split values
  (characters saved at >= 85% precision): Kneser-Ney 8,014, absolute discounting 7,938, Witten-Bell 7,270.
  A larger prior weight (3,000) and a small cache weight (0.05) were best for every smoothing.
- `EngineConfig::default()` is the high-precision n-gram point (threshold 0.90).

## Native lookup latency

Per `Engine::lookup` call during the held-out replay (includes deriving the word context from `before`, which
is cached per `before` string, so the first keystroke of each word pays it).

| tier | lookups | p50 µs | p95 µs | p99 µs | max µs |
|---|---|---|---|---|---|
| (a) dictionary (JS parity) | 28,372 | 0.6 | 3.2 | 4.8 | 226 |
| (b) n-gram, high-precision | 23,314 | 2.1 | 21.0 | 43.5 | 481 |
| (c) combined, high-precision | 23,567 | 3.9 | 21.6 | 48.3 | 254 |

## Not covered

- No general-English bigram prior: no licensed English bigram data is available offline, so the prior is
  the wordfreq unigram list only (`src/dictionary/common-en.json`). The model format reserves no section for
  it yet; adding one is a format version bump.
- Prose gating in the replay uses the full prompt's gates, not the partial-line gates the editor applies
  while typing; the difference is limited to unclosed code spans and tags.

## Tuning grid (tuning split)

Operating points: *utility* maximizes characters saved - 2 x false suggestions; *high-precision* maximizes characters saved subject to precision when shown >= 85%.

| smoothing | D | prior weight | cache weight | n-gram utility (threshold) | n-gram high-precision saved (threshold) | combined utility (threshold) | combined high-precision saved (threshold) |
|---|---|---|---|---|---|---|---|
| WittenBell | 0.75 | 300 | 0 | 7205 (0.75) | 5758 (0.99) | 7182 (0.75) | 6230 (0.99) |
| WittenBell | 0.75 | 300 | 0.05 | 7320 (0.75) | 5699 (0.99) | 7303 (0.75) | 6149 (0.99) |
| WittenBell | 0.75 | 300 | 0.15 | 7221 (0.75) | 5656 (0.99) | 7205 (0.75) | 6084 (0.99) |
| WittenBell | 0.75 | 3000 | 0 | 7267 (0.75) | 6745 (0.97) | 7244 (0.75) | 6652 (0.98) |
| WittenBell | 0.75 | 3000 | 0.05 | 7359 (0.75) | 7221 (0.96) | 7341 (0.75) | 6583 (0.98) |
| WittenBell | 0.75 | 3000 | 0.15 | 7248 (0.75) | 6748 (0.97) | 7232 (0.75) | 6551 (0.98) |
| WittenBell | 0.75 | 30000 | 0 | 7359 (0.70) | 6912 (0.96) | 7332 (0.70) | 6431 (0.98) |
| WittenBell | 0.75 | 30000 | 0.05 | 7445 (0.70) | 7270 (0.95) | 7422 (0.70) | 6822 (0.97) |
| WittenBell | 0.75 | 30000 | 0.15 | 7278 (0.70) | 6505 (0.97) | 7256 (0.70) | 6358 (0.98) |
| Absolute | 0.5 | 300 | 0 | 7300 (0.75) | 6138 (0.99) | 7281 (0.75) | 6594 (0.99) |
| Absolute | 0.5 | 300 | 0.05 | 7394 (0.81) | 6077 (0.99) | 7391 (0.81) | 6499 (0.99) |
| Absolute | 0.5 | 300 | 0.15 | 7240 (0.80) | 5987 (0.99) | 7239 (0.81) | 6397 (0.99) |
| Absolute | 0.5 | 3000 | 0 | 7371 (0.75) | 7210 (0.97) | 7352 (0.75) | 7035 (0.98) |
| Absolute | 0.5 | 3000 | 0.05 | 7469 (0.81) | 7162 (0.97) | 7463 (0.81) | 6945 (0.98) |
| Absolute | 0.5 | 3000 | 0.15 | 7307 (0.81) | 6566 (0.98) | 7305 (0.81) | 6196 (0.99) |
| Absolute | 0.5 | 30000 | 0 | 7377 (0.75) | 6895 (0.97) | 7349 (0.75) | 6829 (0.98) |
| Absolute | 0.5 | 30000 | 0.05 | 7457 (0.75) | 6894 (0.97) | 7434 (0.75) | 7230 (0.97) |
| Absolute | 0.5 | 30000 | 0.15 | 7279 (0.81) | 6347 (0.98) | 7268 (0.81) | 6748 (0.98) |
| Absolute | 0.8 | 300 | 0 | 7484 (0.75) | 7027 (0.97) | 7464 (0.75) | 6871 (0.98) |
| Absolute | 0.8 | 300 | 0.05 | 7544 (0.75) | 6980 (0.97) | 7531 (0.81) | 6767 (0.98) |
| Absolute | 0.8 | 300 | 0.15 | 7423 (0.75) | 6952 (0.97) | 7411 (0.75) | 6717 (0.98) |
| Absolute | 0.8 | 3000 | 0 | 7553 (0.75) | 7589 (0.95) | 7533 (0.75) | 7505 (0.96) |
| Absolute | 0.8 | 3000 | 0.05 | 7616 (0.81) | 7867 (0.94) | 7599 (0.81) | 7465 (0.96) |
| Absolute | 0.8 | 3000 | 0.15 | 7462 (0.81) | 7550 (0.95) | 7462 (0.81) | 7037 (0.97) |
| Absolute | 0.8 | 30000 | 0 | 7517 (0.75) | 7938 (0.92) | 7491 (0.75) | 7205 (0.96) |
| Absolute | 0.8 | 30000 | 0.05 | 7598 (0.75) | 7776 (0.93) | 7585 (0.75) | 7492 (0.95) |
| Absolute | 0.8 | 30000 | 0.15 | 7483 (0.75) | 7277 (0.95) | 7469 (0.75) | 7185 (0.96) |
| Absolute | 0.9 | 300 | 0 | 7472 (0.75) | 7277 (0.96) | 7451 (0.75) | 6739 (0.98) |
| Absolute | 0.9 | 300 | 0.05 | 7585 (0.75) | 7553 (0.95) | 7564 (0.75) | 7129 (0.97) |
| Absolute | 0.9 | 300 | 0.15 | 7452 (0.75) | 7208 (0.96) | 7441 (0.75) | 6608 (0.98) |
| Absolute | 0.9 | 3000 | 0 | 7535 (0.75) | 7748 (0.94) | 7513 (0.75) | 7686 (0.95) |
| Absolute | 0.9 | 3000 | 0.05 | 7616 (0.75) | 7935 (0.93) | 7603 (0.75) | 7910 (0.94) |
| Absolute | 0.9 | 3000 | 0.15 | 7504 (0.75) | 7752 (0.94) | 7492 (0.75) | 7308 (0.96) |
| Absolute | 0.9 | 30000 | 0 | 7569 (0.75) | 7822 (0.92) | 7537 (0.75) | 7613 (0.94) |
| Absolute | 0.9 | 30000 | 0.05 | 7633 (0.75) | 7850 (0.92) | 7616 (0.75) | 7802 (0.93) |
| Absolute | 0.9 | 30000 | 0.15 | 7530 (0.75) | 7699 (0.93) | 7514 (0.75) | 7381 (0.95) |
| KneserNey | 0.5 | 300 | 0 | 7284 (0.70) | 6251 (0.98) | 7258 (0.70) | 6050 (0.99) |
| KneserNey | 0.5 | 300 | 0.05 | 7508 (0.75) | 6780 (0.97) | 7491 (0.75) | 6623 (0.98) |
| KneserNey | 0.5 | 300 | 0.15 | 7344 (0.75) | 6216 (0.98) | 7330 (0.75) | 5909 (0.99) |
| KneserNey | 0.5 | 3000 | 0 | 7365 (0.70) | 7080 (0.96) | 7337 (0.70) | 7024 (0.97) |
| KneserNey | 0.5 | 3000 | 0.05 | 7519 (0.75) | 7394 (0.95) | 7501 (0.75) | 7370 (0.96) |
| KneserNey | 0.5 | 3000 | 0.15 | 7387 (0.75) | 7088 (0.96) | 7371 (0.75) | 6975 (0.97) |
| KneserNey | 0.5 | 30000 | 0 | 7359 (0.70) | 6879 (0.96) | 7328 (0.70) | 6943 (0.97) |
| KneserNey | 0.5 | 30000 | 0.05 | 7444 (0.70) | 7233 (0.95) | 7425 (0.70) | 7221 (0.96) |
| KneserNey | 0.5 | 30000 | 0.15 | 7273 (0.70) | 6934 (0.96) | 7254 (0.70) | 6931 (0.97) |
| KneserNey | 0.8 | 300 | 0 | 7589 (0.70) | 6932 (0.95) | 7573 (0.70) | 6600 (0.97) |
| KneserNey | 0.8 | 300 | 0.05 | 7728 (0.70) | 7224 (0.94) | 7718 (0.70) | 6929 (0.96) |
| KneserNey | 0.8 | 300 | 0.15 | 7617 (0.70) | 6941 (0.95) | 7612 (0.70) | 6909 (0.96) |
| KneserNey | 0.8 | 3000 | 0 | 7654 (0.70) | 7835 (0.91) | 7636 (0.70) | 7637 (0.93) |
| KneserNey | 0.8 | 3000 | 0.05 | 7764 (0.70) | 8014 (0.90) | 7760 (0.70) | 7620 (0.93) |
| KneserNey | 0.8 | 3000 | 0.15 | 7635 (0.70) | 7667 (0.92) | 7625 (0.70) | 7365 (0.94) |
| KneserNey | 0.8 | 30000 | 0 | 7643 (0.70) | 7899 (0.89) | 7617 (0.70) | 7623 (0.92) |
| KneserNey | 0.8 | 30000 | 0.05 | 7740 (0.70) | 7819 (0.90) | 7730 (0.70) | 7816 (0.91) |
| KneserNey | 0.8 | 30000 | 0.15 | 7576 (0.70) | 7509 (0.92) | 7567 (0.70) | 7231 (0.94) |
| KneserNey | 0.9 | 300 | 0 | 7576 (0.70) | 7043 (0.94) | 7556 (0.70) | 6737 (0.96) |
| KneserNey | 0.9 | 300 | 0.05 | 7703 (0.70) | 7504 (0.92) | 7691 (0.70) | 6716 (0.96) |
| KneserNey | 0.9 | 300 | 0.15 | 7583 (0.70) | 7044 (0.94) | 7575 (0.70) | 6720 (0.96) |
| KneserNey | 0.9 | 3000 | 0 | 7650 (0.70) | 7945 (0.89) | 7628 (0.70) | 7607 (0.92) |
| KneserNey | 0.9 | 3000 | 0.05 | 7774 (0.70) | 7986 (0.89) | 7763 (0.70) | 7799 (0.91) |
| KneserNey | 0.9 | 3000 | 0.15 | 7637 (0.70) | 7675 (0.91) | 7624 (0.70) | 7432 (0.93) |
| KneserNey | 0.9 | 30000 | 0 | 7645 (0.65) | 7923 (0.88) | 7633 (0.65) | 7600 (0.91) |
| KneserNey | 0.9 | 30000 | 0.05 | 7759 (0.70) | 7809 (0.89) | 7746 (0.70) | 7805 (0.90) |
| KneserNey | 0.9 | 30000 | 0.15 | 7578 (0.70) | 7502 (0.91) | 7564 (0.70) | 7298 (0.93) |

Dictionary on the tuning split: utility 2389, saved 2713, precision 90.5%.

- n-gram utility: KneserNey, D 0.9, prior weight 3000, cache weight 0.05, threshold 0.70
- n-gram high-precision: KneserNey, D 0.8, prior weight 3000, cache weight 0.05, threshold 0.90
- combined utility: KneserNey, D 0.9, prior weight 3000, cache weight 0.05, threshold 0.70
- combined high-precision: Absolute, D 0.9, prior weight 3000, cache weight 0.05, threshold 0.94


## WebAssembly build

`node native/lexicon/js/build-wasm.mjs` (wasm32-unknown-unknown, `embedded-model`, opt-level "s", LTO,
one codegen unit, panic=abort, stripped).

- Size: 535,501 bytes with the bundled prior (419,027 without; the prior model is 112,778 bytes,
  opt-level "z" saves only 18 KB). `WebAssembly.Module.imports` returns `[]`.
- Exports: `memory`, `glx_alloc`, `glx_free`, `glx_new`, `glx_new_default`, `glx_drop`, `glx_configure`,
  `glx_lookup`, `glx_confidence`, `glx_source`, `glx_out_ptr`, `glx_learn`, `glx_accept`, `glx_save_state`,
  `glx_load_state`, `glx_reset`.

`node --experimental-strip-types native/lexicon/js/bench-wasm.mjs <prompts.jsonl> <mode>` under Node 26.12,
through the TypeScript wrapper `native/lexicon/js/lexicon.ts`: learn the first 80% of prompts, then replay
every letter run of 3+ letters of the last 20% (no prose gating in this script, so its hit counts are not
comparable with the table above; it measures latency only).

| mode | lookups | p50 µs | p95 µs | p99 µs | max µs |
|---|---|---|---|---|---|
| dictionary | 37,451 | 1.1 | 3.8 | 6.0 | 581 |
| n-gram (threshold 0.9) | 31,132 | 2.6 | 22.0 | 58.7 | 1,099 |

Other costs (n-gram mode): module compile 0.7 ms, engine creation with the bundled prior 16 ms, learning
36 µs per prompt, learned state for this history 391,112 bytes, save 7.7 ms, load 17.5 ms.
