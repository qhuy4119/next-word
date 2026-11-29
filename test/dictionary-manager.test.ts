import assert from "node:assert/strict";
import {
  mkdir,
  mkdtemp,
  readFile,
  rm,
  stat,
  writeFile,
} from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test, type TestContext } from "node:test";
import { PersonalDictionaryStore } from "../src/dictionary/store.ts";
import { DictionaryIndex, totalUsage } from "../src/dictionary/lexicon.ts";

async function setup(t: TestContext) {
  const root = await mkdtemp(join(tmpdir(), "pi-ghost-manager-"));
  const path = join(root, "state", "personal-v1.json");
  const make = () =>
    new PersonalDictionaryStore(path, {
      common: [["version", 0.1]],
      debounceMs: 60_000,
      now: () => 1000,
    });
  const first = make();
  const second = make();
  t.after(async () => {
    await Promise.all([first.close(), second.close()]);
    await rm(root, { recursive: true, force: true });
  });
  return { root, path, make, first, second };
}

test("dictionary management sees disk and pending learning without writing", async (t) => {
  const { first, second, path } = await setup(t);
  await first.load();
  first.recordPrompt("café");
  second.recordAcceptance("сві", "танок");
  await second.persist();
  const before = await readFile(path);
  const state = await first.readPersonalDictionary();
  assert.deepEqual(state.words.map(({ word }) => word).sort(), [
    "café",
    "світанок",
  ]);
  assert.deepEqual(await readFile(path), before);
});

test("forget removes pending and persisted statistics without overwriting another session", async (t) => {
  const { first, second, make } = await setup(t);
  first.recordPrompt("café");
  first.recordAcceptance("caf", "é");
  await first.persist();
  first.recordAcceptance("ca", "fé");
  second.recordPrompt("світанок");
  await second.persist();
  assert.equal(await first.forgetWord("CAFÉ"), true);
  assert.equal(first.lookup("caf"), undefined);
  const reopened = make();
  await reopened.load();
  const state = await reopened.readPersonalDictionary();
  assert.deepEqual(
    state.words.map(({ word }) => word),
    ["світанок"],
  );
  assert.deepEqual(state.pairs, []);
  first.recordPrompt("café");
  assert.equal(
    (await first.readPersonalDictionary()).words.find(
      ({ word }) => word === "café",
    )?.promptCount,
    1,
  );
  await reopened.close();
});

test("JSON transfer preserves current statistics and adds new history once", async (t) => {
  const { first, root } = await setup(t);
  const path = join(root, "backup.json");
  first.recordPrompt("café");
  first.recordAcceptance("caf", "é");
  first.recordAcceptance("сві", "танок");
  await first.exportDictionary(path);
  const backup = await readFile(path, "utf8");
  if (process.platform !== "win32")
    assert.equal((await stat(path)).mode & 0o777, 0o600);
  await assert.rejects(first.exportDictionary(path), { code: "EEXIST" });
  assert.equal(await readFile(path, "utf8"), backup);
  await first.forgetWord("світанок");
  first.recordPrompt("café");
  assert.deepEqual(await first.importDictionary(path), { words: 1, pairs: 1 });
  assert.deepEqual(await first.importDictionary(path), { words: 0, pairs: 0 });
  const current = await first.readPersonalDictionary();
  assert.equal(
    current.words.find(({ word }) => word === "café")?.promptCount,
    2,
  );
  assert.equal(
    current.pairs.find(({ word }) => word === "світанок")?.acceptCount,
    1,
  );
});

test("total usage includes forgotten words until the dictionary is cleared", async (t) => {
  const { first, make, root } = await setup(t);
  first.recordPrompt("café café світанок");
  await first.forgetWord("café");
  const reopened = make();
  t.after(() => reopened.close());
  const state = await reopened.readPersonalDictionary();
  assert.deepEqual(state.words.map(({ word }) => word), ["світанок"]);
  assert.deepEqual(totalUsage(state.words, state.archivedUsage), { count: 2 });
  const backup = join(root, "backup.json");
  await reopened.exportDictionary(backup);
  assert.equal(JSON.parse(await readFile(backup, "utf8")).archivedUsage, undefined);
  await reopened.clear();
  const cleared = await reopened.readPersonalDictionary();
  assert.equal(totalUsage(cleared.words, cleared.archivedUsage).count, 0);
});

test("usage survives vocabulary eviction without retaining the word", () => {
  const index = new DictionaryIndex([], { maxWords: 1 });
  index.learnWords(["café", "світанок"], 1000);
  const state = index.snapshot(1000);
  assert.equal(state.words.length, 1);
  assert.equal(totalUsage(state.words, state.archivedUsage).count, 2);
});

test("invalid imports and malformed local storage leave existing data intact", async (t) => {
  const { first, root, path } = await setup(t);
  const backup = join(root, "bad.json");
  first.recordPrompt("café");
  await first.persist();
  const before = await readFile(path, "utf8");
  await writeFile(
    backup,
    JSON.stringify({
      version: 1,
      words: [{ word: "\u001b[2J", promptCount: 1, updatedAt: 1 }],
      pairs: [],
    }),
  );
  await assert.rejects(
    first.importDictionary(backup),
    /Invalid personal dictionary/,
  );
  assert.equal(await readFile(path, "utf8"), before);
  await writeFile(path, "{broken");
  await assert.rejects(first.forgetWord("café"), /Invalid personal dictionary/);
  assert.equal(await readFile(path, "utf8"), "{broken");
});

test("discovery on a fresh profile does not create the dictionary directory", async (t) => {
  const { path, first } = await setup(t);
  assert.deepEqual(await first.readPersonalDictionary(), {
    words: [],
    pairs: [],
  });
  await assert.rejects(stat(dirname(path)), { code: "ENOENT" });
});

test("import rejects a merge over the word limit without evicting local words", async (t) => {
  const { root, path, first } = await setup(t);
  const words = Array.from({ length: 20_000 }, (_, index) => ({
    word:
      "zz" +
      index
        .toString(26)
        .replace(/[0-9a-p]/g, (char) =>
          String.fromCharCode(97 + parseInt(char, 26)),
        ),
    promptCount: 1,
    updatedAt: 1,
  }));
  await mkdir(dirname(path));
  const before = JSON.stringify({ version: 1, words, pairs: [] });
  await writeFile(path, before);
  const backup = join(root, "backup.json");
  await writeFile(
    backup,
    JSON.stringify({
      version: 1,
      words: [{ word: "café", promptCount: 1, updatedAt: 1 }],
      pairs: [],
    }),
  );
  await assert.rejects(first.importDictionary(backup), /capacity/);
  assert.equal(await readFile(path, "utf8"), before);
});

test("backup files contain only dictionary fields", async (t) => {
  const { root, first } = await setup(t);
  const source = join(root, "source.json");
  const destination = join(root, "export.json");
  const word = { word: "café", promptCount: 2, updatedAt: 1 };
  const pair = { word: "café", prefix: "caf", acceptCount: 3, updatedAt: 1 };
  await writeFile(
    source,
    JSON.stringify({
      version: 1,
      words: [{ ...word, unrelated: "extraneous source contents" }],
      pairs: [{ ...pair, unrelated: "extraneous source contents" }],
    }),
  );
  await first.importDictionary(source);
  await first.exportDictionary(destination);
  assert.deepEqual(JSON.parse(await readFile(destination, "utf8")), {
    version: 1,
    words: [word],
    pairs: [pair],
  });
});

test("export cannot create files reserved for the active dictionary", async (t) => {
  const { path, first } = await setup(t);
  await mkdir(dirname(path));
  for (const reserved of [
    path,
    path + ".lock",
    path + ".lock-v2",
    join(dirname(path), "learning-disabled"),
  ]) {
    await assert.rejects(
      first.exportDictionary(reserved),
      /Choose a backup filename/,
    );
    await assert.rejects(stat(reserved), { code: "ENOENT" });
  }
});

test("learning keeps valid counts after importing statistics at the limit", async (t) => {
  const { root, first } = await setup(t);
  const backup = join(root, "limit.json");
  const word = { word: "café", promptCount: 1e9, updatedAt: 1000 };
  const pair = {
    prefix: "caf",
    word: "café",
    acceptCount: 1e9,
    updatedAt: 1000,
  };
  await writeFile(
    backup,
    JSON.stringify({ version: 1, words: [word], pairs: [pair] }),
  );
  await first.importDictionary(backup);
  first.recordPrompt("café");
  first.recordAcceptance("caf", "é");
  await first.persist();
  assert.deepEqual(await first.readPersonalDictionary(), {
    words: [{ ...word, useCount: 1_000_000_001, usesEstimated: true }],
    pairs: [pair],
  });
});

test("legacy Unicode words remain visible and can be forgotten by their canonical form", async (t) => {
  const { path, first } = await setup(t);
  const legacy = "i\u0307\u0327a";
  const canonical = legacy.normalize("NFC");
  await mkdir(dirname(path));
  await writeFile(
    path,
    JSON.stringify({
      version: 1,
      words: [{ word: legacy, promptCount: 5, updatedAt: 1 }],
      pairs: [],
    }),
  );
  assert.equal((await first.readPersonalDictionary()).words[0]?.promptCount, 5);
  first.recordPrompt("İ\u0327a");
  assert.ok(
    (await first.readPersonalDictionary()).words.some(
      ({ word }) => word === canonical,
    ),
  );
  assert.equal(await first.forgetWord(canonical), true);
  assert.deepEqual((await first.readPersonalDictionary()).words, []);
});

test("the usage count survives decay, concurrent saves and backup transfer", async (t) => {
  const { root, first, second, make } = await setup(t);
  const backup = join(root, "counts.json");
  first.recordPrompt("café café");
  second.recordPrompt("café");
  first.recordAcceptance("сві", "танок");
  await Promise.all([first.persist(), second.persist()]);
  await first.exportDictionary(backup);
  const transfer = new PersonalDictionaryStore(
    join(root, "restored", "words.json"),
    {
      common: [],
      now: () => 31 * 86_400_000 + 1000,
    },
  );
  await transfer.importDictionary(backup);
  transfer.recordPrompt("café");
  const restored = (await transfer.readPersonalDictionary()).words;
  assert.equal(restored.find(({ word }) => word === "café")?.useCount, 3);
  assert.equal(restored.find(({ word }) => word === "світанок")?.useCount, 0);
  assert.ok(restored.find(({ word }) => word === "café")!.promptCount < 2);
  await transfer.close();
  const reopened = make();
  assert.equal(
    (await reopened.readPersonalDictionary()).words.find(
      ({ word }) => word === "café",
    )?.useCount,
    2,
  );
  await reopened.close();
});
