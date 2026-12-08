import assert from "node:assert/strict";
import { test } from "node:test";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { LexiconTier } from "../src/lexicon/tier.ts";
import { HybridPredictor } from "../src/completion/hybrid-predictor.ts";
import { PersonalDictionaryStore } from "../src/dictionary/store.ts";
import { encodeDictionary } from "../src/dictionary/transfer.ts";
import type { Predictor } from "../src/completion/types.ts";

const PROMPT = "please deploy the service";

async function temp(t: { after(fn: () => Promise<void>): void }) {
  const dir = await mkdtemp(join(tmpdir(), "ghost-lexicon-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  return dir;
}

const learnedTimes = (tier: LexiconTier, times = 3) => {
  for (let i = 0; i < times; i++) tier.learn(PROMPT);
};

test("the shipped copies of the wrapper and module are the built ones", async () => {
  const read = (path: string) => readFile(new URL(`../${path}`, import.meta.url));
  const wrapper = await read("native/lexicon/js/lexicon.ts");
  assert.deepEqual(await read("src/lexicon/lexicon.ts"), wrapper);
  assert.deepEqual(await read("claude-code-mod/hooks/lexicon.ts"), wrapper);
  assert.deepEqual(
    await read("src/lexicon/lexicon.wasm"),
    await read("claude-code-mod/lexicon/lexicon.wasm"),
  );
  const prior = await read("native/lexicon/model/common-en.glxm");
  assert.deepEqual(await read("src/lexicon/common-en.glxm"), prior);
  assert.deepEqual(await read("claude-code-mod/lexicon/common-en.glxm"), prior);
});

test("learned prompts answer at once and survive a restart", async (t) => {
  const path = join(await temp(t), "lexicon-v1.glxs");
  const first = new LexiconTier(path, { debounceMs: 60_000 });
  await first.load();
  assert.equal(first.lookup("please ", "dep"), undefined);
  learnedTimes(first);
  assert.equal(first.lookup("please ", "dep")?.suffix, "loy");
  await first.close();
  const second = new LexiconTier(path);
  await second.load();
  assert.equal(second.lookup("please ", "Dep")?.suffix, "loy");
  assert.ok(second.stateBytes > 0);
  await second.close();
});

test("the old personal dictionary is imported once as observations and never touched", async (t) => {
  const dir = await temp(t);
  const legacyPath = join(dir, "personal-v1.json");
  const now = Date.now();
  const legacy = encodeDictionary({
    words: [{ word: "quokkas", promptCount: 3, updatedAt: now }],
    pairs: [{ prefix: "quo", word: "quokkas", acceptCount: 2, updatedAt: now }],
  });
  await writeFile(legacyPath, legacy);
  const store = new PersonalDictionaryStore(legacyPath, { common: [] });
  let reads = 0;
  const open = () =>
    new LexiconTier(join(dir, "lexicon-v1.glxs"), {
      legacy: () => {
        reads++;
        return store.readPersonalDictionary();
      },
    });
  const tier = open();
  await tier.load();
  assert.equal(tier.lookup("", "quok")?.suffix, "kas");
  await tier.close();
  const again = open();
  await again.load();
  assert.equal(again.lookup("", "quok")?.suffix, "kas");
  await again.close();
  await store.close();
  assert.equal(reads, 1);
  assert.equal(await readFile(legacyPath, "utf8"), legacy);
});

test("two instances saving the same file keep each other's learning", async (t) => {
  const path = join(await temp(t), "lexicon-v1.glxs");
  const a = new LexiconTier(path, { debounceMs: 60_000 });
  const b = new LexiconTier(path, { debounceMs: 60_000 });
  await Promise.all([a.load(), b.load()]);
  for (let i = 0; i < 3; i++) a.learn("please deploy the service");
  for (let i = 0; i < 3; i++) b.learn("restart the kubernetes cluster");
  await a.persist();
  await b.persist();
  assert.equal(b.lookup("please ", "dep")?.suffix, "loy");
  await Promise.all([a.close(), b.close()]);
  const c = new LexiconTier(path);
  await c.load();
  assert.equal(c.lookup("please ", "dep")?.suffix, "loy");
  assert.equal(c.lookup("the ", "kuber")?.suffix, "netes");
  await c.close();
});

test("clear forgets the learned state and does not import the old dictionary again", async (t) => {
  const dir = await temp(t);
  const path = join(dir, "lexicon-v1.glxs");
  const legacy = async () => ({
    words: [{ word: "quokkas", promptCount: 3, updatedAt: Date.now() }],
    pairs: [],
  });
  const tier = new LexiconTier(path, { legacy });
  await tier.load();
  learnedTimes(tier);
  await tier.clear();
  assert.equal(tier.lookup("please ", "dep"), undefined);
  assert.equal(tier.lookup("", "quok"), undefined);
  await tier.close();
  const reopened = new LexiconTier(path, { legacy });
  await reopened.load();
  assert.equal(reopened.lookup("", "quok"), undefined);
  await reopened.close();
});

test("an unreadable state file is left as it is", async (t) => {
  const path = join(await temp(t), "lexicon-v1.glxs");
  await writeFile(path, "not a state file");
  const messages: string[] = [];
  const tier = new LexiconTier(path, {
    onDiagnostic: (m) => messages.push(m),
  });
  await tier.load();
  assert.match(tier.status, /not a state file/);
  learnedTimes(tier);
  assert.equal(tier.lookup("please ", "dep")?.suffix, "loy");
  await tier.close();
  assert.equal(await readFile(path, "utf8"), "not a state file");
  assert.equal(messages.length, 1);
});

test("the JS dictionary answers when the lexicon cannot load", async (t) => {
  const dir = await temp(t);
  const model: Predictor = {
    async ready() {},
    async complete() {
      return null;
    },
    async observe() {},
    async feedback() {},
    async persist() {},
    async close() {},
  };
  const dictionary = new PersonalDictionaryStore(join(dir, "personal-v1.json"), {
    common: [["quokkas", 0.001]],
  });
  const lexicon = new LexiconTier(join(dir, "lexicon-v1.glxs"), {
    create: async () => {
      throw new Error("no wasm");
    },
  });
  const messages: string[] = [];
  const hybrid = new HybridPredictor(
    model,
    dictionary,
    (m) => messages.push(m),
    () => true,
    { dictionary: true, model: true },
    lexicon,
  );
  await hybrid.ready();
  assert.equal(hybrid.fastComplete("", "quok")?.suffix, "kas");
  assert.match(hybrid.dictionaryStatus, /lexicon unavailable: no wasm; using the JS dictionary/);
  assert.match(messages.join("\n"), /lexicon unavailable/);
  await hybrid.close();
});

test("with the lexicon ready, tier 1 answers from context and learns acceptances", async (t) => {
  const dir = await temp(t);
  const model: Predictor = {
    async ready() {},
    async complete() {
      return null;
    },
    async observe() {},
    async feedback() {},
    async persist() {},
    async close() {},
  };
  const dictionary = new PersonalDictionaryStore(join(dir, "personal-v1.json"), {
    common: [["quokkas", 0.001]],
  });
  const lexicon = new LexiconTier(join(dir, "lexicon-v1.glxs"));
  const hybrid = new HybridPredictor(model, dictionary, () => {}, () => true, undefined, lexicon);
  await hybrid.ready();
  assert.match(hybrid.dictionaryStatus, /^ready, lexicon n-gram/);
  for (let i = 0; i < 3; i++) await hybrid.observe([PROMPT]);
  assert.equal(hybrid.fastComplete("please ", "dep")?.suffix, "loy");
  // The JS dictionary keeps learning for the dictionary menu.
  assert.equal(dictionary.lookup("dep")?.suffix, "loy");
  await hybrid.close();
});
