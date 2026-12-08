// Measures the WebAssembly engine under Node: instantiation, learning, lookup
// latency while replaying the held-out 20% of a prompt history, and state size.
// Prints aggregates only.
//
// Usage: node --experimental-strip-types native/lexicon/js/bench-wasm.mjs <prompts.jsonl> [mode]
import { readFileSync } from "node:fs";
import { Lexicon } from "./lexicon.ts";

const [corpus, mode = "ngram"] = process.argv.slice(2);
if (!corpus) {
  console.error("usage: bench-wasm.mjs <prompts.jsonl> [dictionary|ngram|combined]");
  process.exit(2);
}
const wasm = readFileSync(new URL("../../target/wasm32-unknown-unknown/release/ghost_lexicon.wasm", import.meta.url));
const ns = () => process.hrtime.bigint();
const us = (a, b) => Number(b - a) / 1000;

let t = ns();
const module = new WebAssembly.Module(wasm);
const compileUs = us(t, ns());
t = ns();
const lex = Lexicon.create(module);
const createUs = us(t, ns());
lex.configure(mode);

const rows = readFileSync(corpus, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
rows.sort((a, b) => Date.parse(a.ts) - Date.parse(b.ts));
const split = Math.floor(rows.length * 0.8);
t = ns();
for (const r of rows.slice(0, split)) lex.learn(r.text, Date.parse(r.ts));
const learnUs = us(t, ns()) / split;

const latency = [];
let shown = 0, correct = 0, words = 0;
for (const r of rows.slice(split)) {
  const now = Date.parse(r.ts);
  for (const m of r.text.matchAll(/[\p{L}\p{M}'’]{3,}/gu)) {
    words++;
    const word = m[0];
    const before = r.text.slice(Math.max(0, m.index - 2000), m.index);
    for (let k = 2; k < word.length; k++) {
      const prefix = word.slice(0, k);
      const t0 = ns();
      const s = lex.lookup(before, prefix, now);
      latency.push(us(t0, ns()));
      if (!s) continue;
      shown++;
      if ((prefix + s.suffix).toLowerCase() === word.toLowerCase()) {
        correct++;
        lex.accept(prefix, s.suffix, now);
        break;
      }
    }
  }
  lex.learn(r.text, now);
}
latency.sort((a, b) => a - b);
const pct = (p) => latency[Math.round((latency.length - 1) * p)].toFixed(1);
t = ns();
const state = lex.saveState(Date.parse(rows.at(-1).ts));
const saveUs = us(t, ns());
const other = Lexicon.create(module);
t = ns();
const loaded = other.loadState(state);
const loadUs = us(t, ns());

const imports = WebAssembly.Module.imports(module);
console.log(JSON.stringify({
  wasmBytes: wasm.length,
  imports: imports.length,
  exports: WebAssembly.Module.exports(module).map((e) => e.name),
  mode,
  compileMs: +(compileUs / 1000).toFixed(1),
  createMs: +(createUs / 1000).toFixed(1),
  learnUsPerPrompt: +learnUs.toFixed(1),
  lookups: latency.length,
  lookupUs: { p50: +pct(0.5), p95: +pct(0.95), p99: +pct(0.99), max: +latency.at(-1).toFixed(1) },
  words, shown, correct,
  stateBytes: state.length, saveMs: +(saveUs / 1000).toFixed(1), loadMs: +(loadUs / 1000).toFixed(1), loaded,
}, null, 1));
