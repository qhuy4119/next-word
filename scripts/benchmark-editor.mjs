import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { registerHooks } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setImmediate } from "node:timers/promises";
import {
  ProcessTerminal,
  TuiMainScreen,
  setKeybindings,
} from "@earendil-works/pi-tui";
import { KeybindingsManager } from "../node_modules/@earendil-works/pi-coding-agent/dist/core/keybindings.js";
import { GhostController } from "../src/completion/controller.ts";
import { HybridPredictor } from "../src/completion/hybrid-predictor.ts";
import { DictionaryIndex } from "../src/dictionary/lexicon.ts";
import { PersonalDictionaryStore } from "../src/dictionary/store.ts";

// Run once normally for latency and once with --counts for work per sample.
const count = process.argv.includes("--counts");
const counters = { queries: 0, dictionary: 0, model: 0 };
if (count) {
  const queryUrl = new URL("../src/completion/query.ts", import.meta.url).href;
  globalThis.editorBenchmarkCounters = counters;
  registerHooks({
    load(url, context, nextLoad) {
      const loaded = nextLoad(url, context);
      if (url !== queryUrl) return loaded;
      const original = String(loaded.source);
      const source = original.replace(
        "export function queryFor(",
        "function queryForImpl(",
      );
      assert.notEqual(source, original);
      return {
        ...loaded,
        source:
          source +
          `
          export function queryFor(...args) {
            globalThis.editorBenchmarkCounters.queries++;
            return queryForImpl(...args);
          }
        `,
      };
    },
  });
  const method = "rank" in DictionaryIndex.prototype ? "rank" : "lookup";
  const original = DictionaryIndex.prototype[method];
  DictionaryIndex.prototype[method] = function (...args) {
    counters.dictionary++;
    return original.apply(this, args);
  };
}
const { GhostTextEditor } = await import("../src/editor/ghost-text-editor.ts");
const model = {
  async ready() {},
  async complete() {
    if (count) counters.model++;
    return null;
  },
  async observe() {},
  async feedback() {},
  async persist() {},
  async close() {},
};
const identity = (text) => text;
const theme = {
  borderColor: identity,
  selectList: {
    selectedPrefix: identity,
    selectedText: identity,
    description: identity,
    scrollInfo: identity,
    noMatch: identity,
  },
};
const keys = new KeybindingsManager();
setKeybindings(keys);
const terminal = new ProcessTerminal();
terminal.write = () => {};
const tui = new TuiMainScreen(terminal);
tui.requestRender = () => {};

const dir = await mkdtemp(join(tmpdir(), "ghost-editor-benchmark-"));
try {
  const dictionary = new PersonalDictionaryStore(join(dir, "dictionary.json"));
  await dictionary.load();
  assert.equal(dictionary.lookup("becau")?.suffix, "se");
  assert.equal(dictionary.lookup("qzxvk"), undefined);
  const long =
    "## Implementation notes\n" +
    "- Keep the **original behavior** and cover the case with `npm test`.\n".repeat(
      190,
    ) +
    "Please explain the changes and how each step affects the result. ".repeat(
      12,
    );
  assert.ok(long.length >= 10_000 && long.length <= 15_000);
  const predictor = new HybridPredictor(model, dictionary);
  for (const [size, prompt] of [
    ["short", "Please explain "],
    ["long", long],
  ]) {
    for (const [kind, typed] of [
      ["hit", "becau"],
      ["miss", "qzxvk"],
    ]) {
      for (const mode of ["unchanged", "typing"]) {
        const controller = new GhostController(predictor, () => {});
        const editor = new GhostTextEditor(
          tui,
          theme,
          keys,
          undefined,
          controller,
          "benchmark",
        );
        editor.focused = true;
        const samples = [];
        const frames = 40;
        for (let sample = -30; sample < 120; sample++) {
          controller.reset();
          editor.setText(prompt + (mode === "unchanged" ? typed : ""));
          editor.render(100);
          await setImmediate();
          Object.assign(counters, { queries: 0, dictionary: 0, model: 0 });
          let duration = 0;
          for (
            let step = 0;
            step < (mode === "unchanged" ? frames : typed.length);
            step++
          ) {
            const start = performance.now();
            if (mode === "typing") editor.handleInput(typed[step]);
            editor.render(100);
            duration += performance.now() - start;
            if (mode === "typing") await setImmediate();
          }
          assert.equal(editor.getText(), prompt + typed);
          assert.equal(
            controller.visible({
              text: editor.getText(),
              ...editor.getCursor(),
              session: "benchmark",
            }),
            kind === "hit" ? "se" : null,
          );
          if (count) {
            console.log(size, kind, mode, counters);
            break;
          }
          if (sample >= 0)
            samples.push(
              (1000 * duration) / (mode === "unchanged" ? frames : 1),
            );
        }
        if (!count) {
          samples.sort((a, b) => a - b);
          console.log(size, kind, mode, {
            p50: samples[59].toFixed(1),
            p95: samples[113].toFixed(1),
            unit:
              mode === "unchanged"
                ? "us/frame (40-frame mean)"
                : "us/5 keys + renders",
          });
        }
        controller.dispose();
      }
    }
  }
  await predictor.close();
} finally {
  await rm(dir, { recursive: true, force: true });
}
