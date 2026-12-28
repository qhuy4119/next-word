# next-word

Local, private ghost-text word completion for **Claude Code** and **Pi**. As you type, the rest of
the current word appears dimmed at the cursor; `Tab` or `→` accepts it. Nothing leaves the machine:
no API key, no inference server, no network at completion time.

This is a fork of [softsock/pi-autocomplete](https://github.com/softsock/pi-autocomplete) (a Pi
extension with a JS dictionary and a SmolLM2 fallback). The fork adds a Claude Code front end, a
faster first tier and a faster model engine, and keeps the Pi extension working with the same
commands.

## How a suggestion is made

```text
keystroke
  -> tier 1: word n-gram over a general-English prior and your own history   (~2 µs p50, synchronous)
  -> only if tier 1 has nothing: SmolLM2-135M on the CPU, in the background   (cancelled by the next key)
  -> ghost text at the cursor
```

- **Tier 1** (`native/lexicon`, Rust compiled to import-free WebAssembly) answers inside the
  keystroke. It learns from the prompts you submit and the ghosts you accept. On held-out personal
  history at the default threshold (0.90) it shows a suggestion on 24% of word states at 86.8%
  precision and saves 24% of typed characters (the old dictionary alone: 8.3% shown, 90.1%
  precision). Details: [`docs/bench/tier1-results.md`](docs/bench/tier1-results.md).
- **Model tier**: SmolLM2-135M (Q8_0) through the Rust predictor in `native/predictor`, with
  cancellation, painted-only exposure and a low-priority warm-up after each finished word. Engine
  and sidecar numbers: [`docs/bench/engine-results.md`](docs/bench/engine-results.md),
  [`docs/bench/sidecar-results.md`](docs/bench/sidecar-results.md).
- Ghosts appear only for prose: not in code spans or fences, paths, identifiers, slash commands
  or pastes.

## Front ends

### Claude Code mod (`claude-code-mod/`)

A Claude Code plugin of function hooks. `prompt.edit` answers from tier 1 synchronously; when tier
1 has nothing it asks `next-word-sidecar`, a stdio process running the model, and paints the answer
when it arrives if the draft has not changed. Commands: `/next-word status | on | off | reset`. See
[`claude-code-mod/README.md`](claude-code-mod/README.md) for what it stores and where.

### Pi extension (`src/`)

The upstream Pi extension, with tier 1 now the same WebAssembly lexicon (Node runs it directly) and
the model through the native addon. All `/autocomplete-*` commands remain. Changes from upstream:

- Suggestions come from the lexicon, using the text before the word as context. The JS dictionary
  answers while the lexicon loads and whenever it cannot load, so completion keeps working when the
  model fails, and startup never waits for the model.
- The lexicon's learned state is `dictionary/lexicon-v1.glxs` beside `personal-v1.json`. On first
  start the old personal dictionary is imported once as learned observations; `personal-v1.json`
  is never deleted and keeps learning, because it backs the dictionary menu.
- `/autocomplete-dictionary` still lists, searches, exports and imports the personal word list.
  What changed: forgetting a word or importing a backup edits that list only. The lexicon's n-gram
  counts cannot be edited word by word, so a forgotten word can still be suggested from context;
  `/autocomplete-dictionary-clear` clears both.
- Ghost text shows and is accepted only while a word is being typed: after a key that inserted
  text at the cursor. Escape, a paste, or a key that only moved the cursor ends it, so moving back
  to the end of a word with `→` does not accept anything. A Vim-style editor that exposes its mode
  (`getMode()`, `vimMode` or `mode`) gets no ghost outside insert mode.

## Build

Requirements: Rust 1.90 (`rust-toolchain.toml`), the `wasm32-unknown-unknown` target
(`rustup target add wasm32-unknown-unknown`), Node.js 22.19 or newer.

```sh
npm ci --ignore-scripts

# Tier 1: build the WebAssembly lexicon and install it, its prior and the TypeScript wrapper
# into claude-code-mod/ and src/lexicon/ (the built copies are committed).
node scripts/build-lexicon.mjs
node scripts/build-lexicon.mjs --check   # fails if a committed copy is stale

# Both native binaries: Claude sidecar and Pi addon in artifacts/.
node scripts/build-native.mjs
```

Model files (`config.json`, `tokenizer.json`, `SmolLM2-135M.Q8_0.gguf`, hash-pinned in
`src/model/manifest.ts`) are downloaded and verified by the Pi extension on first use. For Claude
Code, point `NEXT_WORD_MODEL_DIR` (or the mod's `modelDir` option) at a folder holding them.

## Try it

**Claude Code**, for one session, without installing anything:

```sh
NEXT_WORD_MODEL_DIR=/path/to/smollm2 claude --plugin-dir ./claude-code-mod
```

Tier 1 works without the sidecar or the model. `/next-word status` shows what is running.

**Pi**: load the extension from this checkout (`pi --extension ./src/pi-next-word.ts`) with
`PI_GHOST_NATIVE_PATH=<absolute path to artifacts/ghost-native.node>` so it uses the addon you
built. `node scripts/install-local.mjs` installs packed release tarballs into Pi instead; packing
is described in [`docs/releasing.md`](docs/releasing.md).

## Install

Download the [latest GitHub release](https://github.com/qhuy4119/next-word/releases/latest) for
Windows x64, Linux x64/ARM64 (glibc), or macOS ARM64, or build both binaries from source.
Verify the archive against `SHA256SUMS` (`Get-FileHash -Algorithm SHA256` in PowerShell or
`shasum -a 256` on Unix). Extract it into a new versioned directory. The binaries are in
`package/`: `next-word-sidecar` (`.exe` on Windows) and `ghost-native.node`. On Unix,
run `chmod +x package/next-word-sidecar` after extraction.

**Upgrading to v0.2.0:** updating the extension alone does not replace native binaries.
Run `claude plugin marketplace update next-word` then `claude plugin update next-word@next-word`,
or `pi update git:github.com/qhuy4119/next-word`. Update the paths below and restart the hosts.
Keep old binaries for rollback. If upgrading from an older Pi lock implementation, follow
[the restart instructions](#upgrading-model-lock-recovery) first.

Use the same trusted model folder for both hosts to share the read-only cache. Each window
keeps its own inference state. In x64 tests Windows private memory fell from ~155 to ~9 MiB
per engine, and Linux combined proportional memory for three engines fell from ~480 to ~169 MiB.
The cache needs 146.42 MiB per model/config version plus temporary staging space. Each open
scans ~285 MiB for integrity. Never modify a live cache. If the directory is not writable and
there is no valid cache, the model still runs with private weights. See
[benchmarks and cleanup](docs/bench/shared-weight-cache.md).

**Claude Code**:

```sh
claude plugin marketplace add qhuy4119/next-word
claude plugin install next-word@next-word
```

Then set the plugin's options (`claude plugin configure next-word`): `sidecarPath` to the copied
sidecar and `modelDir` to the folder holding the model files (the Pi extension's download,
`~/.pi/agent/ghost-autocomplete/models/<model id>/`, works).

**Pi**:

```sh
pi install git:github.com/qhuy4119/next-word
```

and set `PI_GHOST_NATIVE_PATH` to the absolute path of the copied `ghost-native.node` in the
environment Pi starts from. Remove `pi-autocomplete` first if it is installed: both replace the
editor's ghost text. next-word imports its personal dictionary on first start.

### Upgrading model-lock recovery

Close **all Pi processes sharing the model cache** before starting the upgraded extension.
Do not run older and newer copies together during this upgrade: older copies use an ownerless
recovery file and cannot coordinate safely with the new recovery directory.

Abandoned recovery directories are now reclaimed when their owner process is gone. Leftover
recovery files from older versions are reclaimed after a two-minute grace period. Once all Pi
processes have restarted, use `/autocomplete retry` if model initialization previously failed;
there is no need to delete the downloaded model.

## Privacy

- Everything runs locally. Prompt text is never sent anywhere; the only network access is the Pi
  extension's one-time model download from Hugging Face, verified against pinned hashes.
- Learned state stays in per-user folders: Claude Code's plugin data folder for the mod, and
  `~/.pi/agent/ghost-autocomplete` (or `PI_GHOST_STATE_DIR`) for Pi. Nothing is written inside a
  repository or project. `/next-word reset` (Claude Code) and `/autocomplete-dictionary-clear` (Pi) forget it.
- Only prompts you submit yourself are learned (in Claude Code: from the composer, not slash
  commands or prompts other plugins send; in Pi: interactive input), plus the ghosts you accept.
  `/autocomplete-learning-off` stops learning in Pi.
- Importing past history is opt-in and local: `scripts/extract-history.mjs` reads your own Claude
  Code and Pi session logs into a JSONL file you choose (keep it outside any repository); it is
  used only for offline evaluation and nothing reads it automatically.

## Develop and test

```sh
npm test && npm run check                                  # Pi extension
claude plugin test claude-code-mod                         # Claude Code mod (runs the real wasm)
claude plugin validate claude-code-mod
cd native && cargo test -p ghost-lexicon -p next-word-sidecar
```

The release preflight test (`test/release.test.mjs`) fails under Git Bash on Windows because its
`tar` cannot read `C:\` paths; it is unrelated to completion. Opt-in tests against the real addon
and model: `PI_GHOST_NATIVE_PATH=... PI_GHOST_MODEL_TEST=1 PI_GHOST_CACHE_DIR=... npm test`.

Design notes and the engine contract: [`docs/design.md`](docs/design.md).

## Licensing

- Code: MIT ([`LICENSE`](LICENSE)), including code adapted from Oh My Pi
  ([`licenses/OMP-MIT.txt`](licenses/OMP-MIT.txt)).
- SmolLM2-135M and its Q8_0 conversion: Apache-2.0
  ([`licenses/SmolLM2-APACHE-2.0.txt`](licenses/SmolLM2-APACHE-2.0.txt)). Weights are downloaded
  separately, never bundled.
- The general-English prior (`common-en.glxm`, shipped in `claude-code-mod/lexicon/` and
  `src/lexicon/`) and the JS dictionary (`src/dictionary/common-en.json`) derive from
  [wordfreq](https://github.com/rspeer/wordfreq) 3.1.1 by Robyn Speer and are licensed
  CC BY-SA 4.0, separately from the code. Each copy of the prior ships with
  `common-en.NOTICE.md`; keep it with the file.

Full attribution: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
