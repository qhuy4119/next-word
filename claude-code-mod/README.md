# next-word (Claude Code mod)

Dim ghost text completing the word being typed in Claude Code's prompt box. Tier 1, a word
n-gram model with a general-English prior (`lexicon/lexicon.wasm`), answers inside the edit with
no waiting; only when it has nothing is SmolLM2, running locally in `next-word-sidecar`, asked in the
background. Tab or Right accepts. Everything stays on this machine.

`/next-word status` shows tier 1 (state, learned-state size and file) and the model (sidecar, model
state, memory, round-trip latency); `/next-word on` and `/next-word off` switch completion;
`/next-word reset` forgets everything tier 1 learned, without asking (the general-English prior stays;
the model's recent-prompt memory is not touched).

## Build

The mod ships `lexicon/lexicon.wasm`, `lexicon/common-en.glxm` (the prior) and
`hooks/lexicon.ts` (the wrapper), all built from `native/lexicon`. After changing the lexicon:

```
node scripts/build-lexicon.mjs          # from the repository root
node scripts/build-lexicon.mjs --check  # fails when a shipped copy is out of date
```

It runs `cargo build --release --target wasm32-unknown-unknown -p ghost-lexicon --lib` with a
size-optimized profile (target `wasm32-unknown-unknown` via `rustup target add`), checks that the
module has no imports, and copies the module, the prior with its data notice
(`common-en.NOTICE.md`, CC BY-SA 4.0, wordfreq) and the wrapper here and into the Pi extension's
`src/lexicon/`.

The model tier also needs the sidecar: `cd native && cargo build --release -p next-word-sidecar`. The
mod finds `native/target/release/next-word-sidecar.exe` next to this folder; a copy in
`claude-code-mod/native/` or the `sidecarPath` option also works.

## Try it

1. Build as above. Tier 1 works with no sidecar and no model.
2. For the model tier, set `NEXT_WORD_MODEL_DIR` (or the `modelDir` option) to the folder holding
   `config.json`, `tokenizer.json` and `SmolLM2-135M.Q8_0.gguf`.
3. Start a session with the mod: `claude --plugin-dir <repo>/claude-code-mod`. Options for a
   `--plugin-dir` plugin live in settings under `pluginConfigs["next-word"]`.

## What it learns, and where it is kept

- Every prompt typed in the composer (not commands, pastes over 100,000 characters or other
  plugins' prompts) is learned by tier 1 when it is submitted, and sent to the sidecar for the
  model's memory. Every accepted ghost is learned as an acceptance.
- Tier 1's learned state is one binary file, `<plugin data>/lexicon/state-v1.glxs`, where
  `<plugin data>` is the per-user folder Claude Code gives the plugin (`CLAUDE_PLUGIN_DATA`, under
  the user's Claude Code configuration directory), never the repository or a project. It is
  loaded at session start and written about 2 s after the last prompt or acceptance and at
  session end. About 400 KB after five months of history.
- Sessions share the file. A save that finds the file changed by another session reloads it and
  replays its own unsaved learning on top, then writes with a version check, so no session's
  learning overwrites another's. A file this version cannot read is left untouched; learning then
  stays in memory for the session and `/next-word status` says so.
- Size limits: `$.fs.read` answers at most 4 MiB per call, so the file is read in 2 MiB ranges and
  has no practical cap; `$.store` (4 MiB of JSON for the whole plugin) holds only the on/off
  switch. The model's state is the sidecar's, in `<plugin data>/state`.

## Develop

- `claude plugin validate claude-code-mod` and `claude plugin test claude-code-mod`. The tests run
  the real `lexicon.wasm` with an eight-word prior (`tests/fixtures/tiny-prior.ts`).
- Type-check: once a session has loaded the mod, `tsc -p claude-code-mod`; before that, a
  tsconfig outside this folder whose `include` names the plugin-authoring skill's
  `claude-code.d.ts` plus `hooks` and `tests`.
