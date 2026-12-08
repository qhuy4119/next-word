# Design

next-word completes the word being typed with dim ghost text, in Claude Code and in Pi, from
local models only. Key-to-visible-suggestion latency comes first; nothing leaves the machine.

## Architecture

One Rust core in `native/`, two front ends.

Crates:

- `native/lexicon` (`ghost-lexicon`, tier 1): dictionary, word n-gram over a general-English
  prior plus the user's own history, and a recent-context cache. Builds natively and to
  `wasm32-unknown-unknown` with no imports (Claude Code's `$.wasm` supplies none), exposing C-ABI
  functions with manual memory (`glx_alloc` / `glx_free`). `scripts/build-lexicon.mjs` builds it
  and installs the module, the prior and the TypeScript wrapper into both front ends.
- `native/predictor` (`ghost-predictor`, model tier): SmolLM2-135M Q8_0 on the CPU, with no napi
  dependency. Defines the engine contract below.
- `native/sidecar` (`next-word-sidecar`): stdio process serving the predictor to Claude Code,
  whose mod runtime cannot load a native addon. Protocol below.
- `native/addon` (`ghost-native`): napi addon serving the predictor to Pi in-process.
- `native/bench` (`ghost-bench`): offline replay and micro benchmarks of the predictor.

Front ends:

- `claude-code-mod/`: a Claude Code plugin of function hooks. Tier 1 runs in the hook process as
  WebAssembly; the model runs in the sidecar.
- `src/`: the Pi extension. Tier 1 is the same WebAssembly lexicon (Node runs it directly, with
  the JS dictionary as a fallback while it loads or when it cannot load); the model runs through
  the addon.

Engine state (KV cache, recent-prompt memory, typed-past exclusion) is per session. Each sidecar
session has its own engine thread, so one window's long prefill never delays another's
keystrokes. Weights are loaded per engine (about 150 MiB each); they are not shared between
sessions.

## Engine contract

`ghost_predictor::Predictor` (`native/predictor/src/lib.rs`), called from one engine thread only:

- `complete(query)` returns the best suggestion already gated by the show threshold, or nothing.
  It changes no learned or typed-past state; `&mut` exists only for inference caches.
- `painted(query, suffix)` records that a suggestion was actually drawn. Only painted exposure
  counts toward typed-past exclusion (a word the user typed past is not offered again), never
  what `complete` computed but the editor did not show.
- `feedback(query, suffix, accepted)` reports an acceptance or a typed-past rejection.
- `observe(prompt)` learns from one submitted prompt (the model's recent-prompt memory).
- Cancellation by generation: requests carry increasing generation numbers, and a shared
  `Generations` floor (`Arc<AtomicU64>`) is raised from outside the engine's queue when a newer
  request or a `cancel` arrives. `complete_until(query, stop)` checks it before prefill, between
  32-token prefill pieces and before each search expansion. A cancelled completion returns
  nothing, is not a failure, and keeps the work already cached for the next request.
- `warm(before, stop)`: optional low-priority, cancellable precompute for the next word (with an
  empty `before`, the fixed head). It keeps the token-healing invariant: the last token of the
  context may merge with the next word, so it is left to that word's own healed prefill.
- `persist()` flushes learned state to the session's state directory.

## Sidecar protocol

Both pipes carry frames: a 4-byte little-endian payload length, then that many bytes of UTF-8
JSON (at most 16 MiB). Every request except `cancel` carries an `id`, which its reply echoes; a
request without an `id` gets no reply.

```
→ {"id":1,"op":"open","session":"s","modelDir":"...","stateDir":"..."}
← {"id":1,"ok":true,"model":"loading|ready|failed: ...","ms":...}
→ {"id":2,"op":"complete","session":"s","gen":17,"before":"...","prefix":"dep","deadlineMs":150}
← {"id":2,"ok":true,"gen":17,"suffix":"loy","confidence":0.42,"source":"model","engineMs":...,"ms":...}
← {"id":2,"ok":true,"gen":17,"suffix":null,"cancelled":"superseded|deadline","ms":...}
→ {"op":"cancel","session":"s","gen":17}        (no reply; cancels gen 17 and every older one)
→ {"id":3,"op":"painted","session":"s","before":"...","prefix":"dep","suffix":"loy"}
→ {"id":4,"op":"feedback","session":"s","before":"...","prefix":"dep","suffix":"loy","accepted":true}
→ {"id":5,"op":"observe","session":"s","prompt":"..."}
→ {"id":6,"op":"warm","session":"s","before":"..."}
→ {"id":7,"op":"health"}
← {"id":7,"ok":true,"model":"idle|loading|ready|failed: ...","sessions":{...},"rssMb":...,"pid":...,"ms":...}
→ {"id":8,"op":"close","session":"s"}           (replies once the session's state is persisted)
← {"id":n,"ok":false,"error":"..."}
```

`deadlineMs` is optional and counted from when the request was read. `ms` in a reply is the time
from reading the request to replying; `engineMs` is the time inside the engine.

A reader thread owns stdin. It applies `cancel` and the cancellation implied by a newer
`complete` at once, answers `health` and `open` itself, and queues the other ops on their
session. Each session's queue keeps only the newest `complete` (an older queued one is answered
as cancelled) and only the newest `warm`, which runs only when nothing else is queued and is void
once the next `complete` or `cancel` arrives. When stdin ends, every session persists and the
process exits.

## Claude Code mod rules

- `prompt.edit` answers from in-memory state only: the model's last painted word while the user
  is still typing into it, then tier 1. It never awaits the sidecar. The ghost is a decoration at
  the cursor with `virtualText` and `dimColor: true`, re-emitted on every edit. Edits without a
  key (pastes, folded bursts) get no ghost and no request.
- When memory has nothing, the mod sends `complete` with a new generation and cancels the
  previous one. A model answer is drawn with `$.prompt.paint({ text, decorations })`, which
  refuses a draft that changed in the meantime; the next edit takes the paint down.
- After a finished word the mod sends `warm` with the text before the cursor.
- `ui.key` on `{ component: 'Prompt', key: ['tab', 'right'] }`: when a ghost is showing on the
  current draft, the key has no modifier and `e.action` is not an autocomplete action, the mod
  inserts the suffix with `$.prompt.fill({ text: suffix, mode: 'insert' })` and takes the key;
  otherwise the key passes through.
- Only prompts typed in the composer are learned (not slash commands, meta prompts, prompts other
  plugins send, or pastes over 100,000 characters). Tier 1 learns them and every acceptance; the
  model hears submitted prompts through `observe` and its own ghosts through `painted` and
  `feedback`.
- The sidecar is started with `$.process.open` (argv only), read in a background loop with the
  mod's own framing, and restarted with exponential backoff (1 s up to 60 s) when it exits.
- Learned state lives in the plugin's data folder, never in a repository or project. Details:
  [`claude-code-mod/README.md`](../claude-code-mod/README.md).
