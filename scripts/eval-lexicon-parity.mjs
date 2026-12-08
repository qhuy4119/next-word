// Generates parity fixtures for native/lexicon by running the JS dictionary
// (src/dictionary/lexicon.ts) over seeded synthetic sessions. The Rust tests
// replay the same operations and must reproduce every lookup, every learned word
// set and the final state. Inputs are synthetic; no private text is involved.
//
// Usage: node --experimental-strip-types scripts/eval-lexicon-parity.mjs <out.json>
import { readFileSync, writeFileSync } from "node:fs";
import { DictionaryIndex, wordsFromPrompt } from "../src/dictionary/lexicon.ts";

const out = process.argv[2];
if (!out) {
  console.error("usage: eval-lexicon-parity.mjs <out.json>");
  process.exit(2);
}
const common = JSON.parse(readFileSync(new URL("../src/dictionary/common-en.json", import.meta.url), "utf8"));

function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const VIETNAMESE = [
  "những", "người", "được", "không", "nhưng", "trường", "nghiệp", "thương", "chuyển", "khuyến",
  "nguyễn", "tiếng", "việt", "đường", "nước", "chương", "trình", "thường", "xuyên", "hướng",
  "dẫn", "kiểm", "tra", "thử", "nghiệm", "phần", "mềm", "chức", "năng", "người", "dùng",
];
const ODD = ["naïve", "café", "straße", "ŉame", "ǅemal", "σοφία", "ΟΔΟΣ", "ﬁnal", "İstanbul", "𐐨𐐯𐐻", "o'neil", "rock’n’roll"];

function scenario(seed, policy, steps) {
  const r = rng(seed);
  const pick = (list) => list[Math.floor(r() * list.length)];
  const commonWords = common.map(([w]) => w);
  const letters = "abcdefghijklmnoprstuvwy";
  const personal = Array.from({ length: 400 }, () => {
    const base = pick(commonWords.filter((w) => w.length >= 3)).slice(0, 3 + Math.floor(r() * 3));
    let tail = "";
    for (let i = 0, n = 2 + Math.floor(r() * 6); i < n; i++) tail += letters[Math.floor(r() * letters.length)];
    return base + tail;
  });
  const vocab = () => {
    const x = r();
    if (x < 0.45) return pick(commonWords);
    if (x < 0.8) return pick(personal);
    if (x < 0.92) return r() < 0.3 ? pick(VIETNAMESE).normalize("NFD") : pick(VIETNAMESE);
    return pick(ODD);
  };
  const cased = (w) => {
    const x = r();
    if (x < 0.7) return w;
    if (x < 0.82) return w[0].toUpperCase() + w.slice(1);
    if (x < 0.92) return w.toUpperCase();
    return [...w].map((c) => (r() < 0.5 ? c.toUpperCase() : c)).join("");
  };
  const noise = () =>
    pick([
      "`inline code span`", "src/foo/bar.ts", "camelCaseThing", "snake_case_name", "v2", "<b>bold tag</b>",
      "https://example.com/path", "x=1", "@mention", "a:b", "-", "!", "(paren)", "it’s", "don't", "<!-- note -->",
    ]);
  const prompt = () => {
    const lines = [];
    for (let l = 0, nl = 1 + Math.floor(r() * 3); l < nl; l++) {
      const words = [];
      for (let i = 0, n = 3 + Math.floor(r() * 18); i < n; i++) words.push(r() < 0.12 ? noise() : cased(vocab()));
      let line = words.join(" ");
      const y = r();
      if (y < 0.05) line = "/" + line;
      else if (y < 0.08) line = "-> " + line;
      lines.push(line);
      if (r() < 0.08) lines.push("```", "fenced " + words.slice(0, 3).join(" "), "```");
    }
    return lines.join("\n");
  };
  const prefixOf = (w) => {
    const chars = [...w.normalize("NFC")];
    const n = 1 + Math.floor(r() * Math.min(chars.length, 7));
    return cased(chars.slice(0, n).join(""));
  };

  const d = new DictionaryIndex(common, policy);
  let now = Date.UTC(2026, 0, 1);
  const ops = [];
  for (let s = 0; s < steps; s++) {
    now += Math.floor(r() < 0.1 ? r() * 20 * 86_400_000 : r() * 3_600_000);
    const x = r();
    if (x < 0.25) {
      const text = prompt();
      ops.push(["words", text, wordsFromPrompt(text)]);
      d.learnPrompt(text, now);
      ops.push(["learn", text, now]);
    } else if (x < 0.32) {
      const w = vocab().normalize("NFC");
      const chars = [...w];
      if (chars.length < 3) continue;
      const k = 1 + Math.floor(r() * (chars.length - 1));
      const prefix = cased(chars.slice(0, k).join(""));
      const suffix = chars.slice(k).join("");
      d.accept(prefix, suffix, now);
      ops.push(["accept", prefix, suffix, now]);
    } else {
      // Look up at a time that may lie before the latest update, which disables decay.
      const at = r() < 0.05 ? now - Math.floor(r() * 86_400_000) : now;
      for (let i = 0; i < 6; i++) {
        let prefix = prefixOf(vocab());
        if (r() < 0.05) prefix = prefix.replaceAll("'", "’");
        const result = d.lookup(prefix, at);
        ops.push(["lookup", prefix, at, result?.suffix ?? null]);
      }
    }
  }
  // Counts travel as strings: JSON number parsers are not all correctly rounded.
  const raw = d.snapshot(now);
  const state = {
    ...raw,
    words: raw.words.map((w) => ({ ...w, promptCount: String(w.promptCount) })),
    pairs: raw.pairs.map((q) => ({ ...q, acceptCount: String(q.acceptCount) })),
  };
  return { policy, ops, final: { now, state } };
}

const fixtures = {
  scenarios: [
    scenario(1, {}, 1200),
    scenario(2, {}, 1200),
    scenario(3, { maxWords: 300, maxPairs: 40 }, 1200),
    scenario(4, { minPrefix: 2, minShare: 0.6, minMargin: 2 }, 900),
  ],
};
writeFileSync(out, JSON.stringify(fixtures));
const lookups = fixtures.scenarios.reduce((n, s) => n + s.ops.filter((o) => o[0] === "lookup").length, 0);
const shown = fixtures.scenarios.reduce((n, s) => n + s.ops.filter((o) => o[0] === "lookup" && o[3] !== null).length, 0);
console.log(`wrote ${fixtures.scenarios.length} scenarios, ${lookups} lookups (${shown} with a suggestion)`);
