import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { setImmediate as tick } from "node:timers/promises";
import {
  CURSOR_MARKER,
  ProcessTerminal,
  TuiMainScreen,
  visibleWidth,
  setKeybindings,
  renderFakeCursor,
  type AutocompleteProvider,
} from "@earendil-works/pi-tui";
import { KeybindingsManager } from "../node_modules/@earendil-works/pi-coding-agent/dist/core/keybindings.js";
import { GhostTextEditor } from "../src/editor/ghost-text-editor.ts";
import { CustomEditor } from "@earendil-works/pi-coding-agent";
import { GhostController } from "../src/completion/controller.ts";
import { HybridPredictor } from "../src/completion/hybrid-predictor.ts";
import { PersonalDictionaryStore } from "../src/dictionary/store.ts";
import type {
  CompletionController,
  Predictor,
  Query,
  Snapshot,
  Suggestion,
} from "../src/completion/types.ts";

const identity = (s: string) => s;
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
class FakeController implements CompletionController {
  dismissed = false;
  query: Query | undefined;
  update(_snapshot: Snapshot, query: Query | undefined) {
    this.query = query;
  }
  visible(_snapshot: Snapshot) {
    return !this.dismissed && this.query?.prefix === "hel" ? "lo" : null;
  }
  painted() {}
  dismiss() {
    this.dismissed = true;
  }
  accepted() {
    this.dismissed = true;
  }
}
function setup(controller: CompletionController = new FakeController()) {
  const keys = new KeybindingsManager();
  setKeybindings(keys);
  // Extra arguments become part of the implementation after this red gate.
  const terminal = new ProcessTerminal();
  terminal.write = () => {};
  const tui = new TuiMainScreen(terminal);
  tui.requestRender = () => {};
  const editor = new GhostTextEditor(
    tui,
    theme,
    keys,
    undefined,
    controller,
    "test",
  );
  editor.focused = true;
  return { editor, keys };
}
test("editor reuses the query across input and paint, and respects changing host eligibility", async () => {
  const controller = new FakeController();
  const { editor } = setup(controller);
  editor.setText("he");
  editor.handleInput("l");
  const query = controller.query;
  assert.deepEqual(query, { before: "", prefix: "hel" });
  editor.render(80);
  assert.equal(controller.query, query);
  editor.focused = false;
  editor.render(80);
  assert.equal(controller.query, undefined);
  editor.focused = true;
  editor.render(80);
  assert.deepEqual(controller.query, query);
  editor.handleInput("\x1b[D");
  editor.render(80);
  assert.equal(controller.query, undefined);
  // Moving back to the end of the word is not typing it: no query until a key inserts again.
  editor.handleInput("\x1b[C");
  assert.equal(controller.query, undefined);
  editor.handleInput("p");
  editor.handleInput("\x7f");
  assert.deepEqual(controller.query, query);
  editor.handleInput("\x1b[200~");
  editor.render(80);
  assert.equal(controller.query, undefined);
  editor.handleInput("\x1b[201~");
  assert.deepEqual(controller.query, query);

  editor.setAutocompleteProvider({
    async getSuggestions() {
      return {
        items: [
          { value: "help", label: "help" },
          { value: "hello", label: "hello" },
        ],
        prefix: "hel",
      };
    },
    applyCompletion() {
      assert.fail("The host menu should be dismissed without accepting");
    },
  });
  editor.setText("hel");
  editor.handleInput("\t");
  await tick();
  assert.equal(editor.isShowingAutocomplete(), true);
  editor.render(80);
  assert.equal(controller.query, undefined);
  editor.handleInput("\x1b");
  editor.render(80);
  assert.equal(editor.isShowingAutocomplete(), false);
  assert.deepEqual(controller.query, query);
});

test("dictionary load, learning, decay, merge and clear reach a stationary editor on refresh", async (t) => {
  const dir = await mkdtemp(join(tmpdir(), "ghost-editor-dictionary-"));
  const path = join(dir, "dictionary.json");
  const common = [["because", 0.001]] as const;
  let now = Date.now();
  const dictionary = new PersonalDictionaryStore(path, {
    common,
    now: () => now,
    debounceMs: 60_000,
  });
  const writer = new PersonalDictionaryStore(path, {
    common,
    now: () => now,
    debounceMs: 60_000,
  });
  let reply!: (value: Suggestion) => void;
  const model: Predictor = {
    async ready() {},
    async complete(_before, prefix) {
      return prefix === "becau"
        ? new Promise((resolve) => {
            reply = resolve;
          })
        : null;
    },
    async observe() {},
    async feedback() {},
    async persist() {},
    async close() {},
  };
  const hybrid = new HybridPredictor(model, dictionary);
  let updates = 0;
  const controller = new GhostController(hybrid, () => updates++);
  t.after(async () => {
    controller.dispose();
    await Promise.all([hybrid.close(), writer.close()]);
    await rm(dir, { recursive: true, force: true });
  });
  const { editor } = setup(controller);
  const suffix = () =>
    /\x1b\[2m(.*?)\x1b\[22m/.exec(editor.render(80).join(""))?.[1] ?? null;
  const refreshed = () => {
    controller.refresh();
    return suffix();
  };

  editor.setText("becau");
  assert.equal(suffix(), null);
  await dictionary.load();
  assert.equal(refreshed(), "se");
  const repaints = updates;
  reply({ suffix: "wrong", confidence: 1 });
  await tick();
  assert.equal(updates, repaints);
  assert.equal(suffix(), "se");

  editor.setText("capric");
  assert.equal(suffix(), null);
  dictionary.recordPrompt("capricorn");
  dictionary.recordPrompt("capricorn");
  assert.equal(refreshed(), "orn");
  now += 30 * 86_400_000;
  assert.equal(refreshed(), null);

  editor.setText("novel");
  assert.equal(suffix(), null);
  await writer.load();
  writer.recordAcceptance("novel", "ist");
  await writer.persist();
  assert.equal(refreshed(), null);
  await dictionary.persist();
  assert.equal(refreshed(), "ist");
  await dictionary.clear();
  controller.refresh();
  editor.handleInput("\t");
  assert.equal(editor.getText(), "novel");
  assert.equal(suffix(), null);
});
test("repaints read suggestion state without recomputing it", () => {
  const updates: (Query | undefined)[] = [];
  let lookups = 0;
  const controller = new GhostController(
    {
      fastComplete(_before, prefix) {
        lookups++;
        return prefix === "hel" ? { suffix: "lo", confidence: 1 } : undefined;
      },
      async ready() {},
      async complete() {
        return null;
      },
      async observe() {},
      async feedback() {},
      async persist() {},
      async close() {},
    },
    () => {},
  );
  const update = controller.update.bind(controller);
  controller.update = (snapshot, query) => {
    updates.push(query);
    update(snapshot, query);
  };
  const { editor } = setup(controller);
  editor.setText("hel");
  const before = { updates: updates.length, lookups };
  for (let i = 0; i < 5; i++)
    assert.ok(editor.render(80).some((row) => row.includes("\x1b[2mlo")));
  assert.deepEqual({ updates: updates.length, lookups }, before);
  editor.focused = false;
  editor.render(80);
  assert.equal(updates.length, before.updates + 1);
  assert.equal(updates.at(-1), undefined);
});
test("real CustomEditor render is pure and Enter excludes ghost", () => {
  const { editor } = setup();
  editor.setText("hel");
  const change = () => {};
  editor.onChange = change;
  const rows = editor.render(20);
  assert.ok(rows.some((row) => row.includes("lo")));
  for (let i = 0; i < 3; i++) editor.render(20);
  assert.equal(editor.getText(), "hel");
  assert.equal(editor.getExpandedText(), "hel");
  assert.equal(editor.onChange, change);
  assert.equal(rows.join("").split(CURSOR_MARKER).length, 2);
  for (const row of rows) assert.equal(visibleWidth(row), 20);
  let submitted = "";
  editor.onSubmit = (value) => {
    submitted = value;
  };
  editor.handleInput("\r");
  assert.equal(submitted, "hel");
});
for (const key of ["\t", "\x1b[C"])
  test(`accept ${JSON.stringify(key)} is atomic, no space`, () => {
    const { editor, keys } = setup();
    editor.setText("hel");
    editor.render(20);
    editor.handleInput(key);
    assert.equal(editor.getText(), "hello");
    const undo = keys.getKeys("tui.editor.undo")[0];
    const undoInput: Record<string, string> = {
      "alt+z": "\x1bz",
      "ctrl+z": "\x1a",
      "ctrl+-": "\x1f",
    };
    assert.ok(undoInput[undo], `Unmapped host Undo binding: ${undo}`);
    editor.handleInput(undoInput[undo]);
    assert.equal(editor.getText(), "hel");
  });
test("Unicode suffixes render and accept only when they fit", () => {
  for (const [prefix, suffix, key] of [
    ["пам", "’ятати", "\t"],
    ["don", "’t", "\x1b[C"],
    ["isn", "'t", "\t"],
    ["caf", "e\u0301", "\x1b[C"],
  ]) {
    const accepted: string[] = [];
    const controller = new GhostController(
      {
        fastComplete: (_before, current) =>
          current === prefix ? { suffix, confidence: 1 } : undefined,
        async ready() {},
        async complete() {
          return null;
        },
        async observe() {},
        async feedback(_before, _prefix, value, didAccept) {
          if (didAccept) accepted.push(value);
        },
        async persist() {},
        async close() {},
      },
      () => {},
    );
    const { editor } = setup(controller);
    editor.setText(prefix);
    const width = visibleWidth(prefix + suffix) + 3;
    const decoration = "\x1b[2m" + suffix + "\x1b[22m";
    const rows = editor.render(width);
    assert.ok(rows.some((row) => row.includes(decoration)), prefix + suffix);
    assert.ok(rows.every((row) => visibleWidth(row) === width));
    assert.equal(editor.getText(), prefix);

    const narrow = editor.render(visibleWidth(prefix) + 1);
    assert.ok(narrow.every((row) => !row.includes(decoration)));
    editor.handleInput("\x1b[C");
    assert.equal(editor.getText(), prefix);
    assert.deepEqual(accepted, []);

    editor.render(width);
    editor.handleInput(key);
    assert.equal(editor.getText(), prefix + suffix);
    assert.deepEqual(accepted, [suffix]);
  }
});
test("Escape dismisses once then delegates", () => {
  const { editor } = setup();
  let escaped = 0;
  editor.onEscape = () => escaped++;
  editor.setText("hel");
  editor.render(20);
  editor.handleInput("\x1b");
  assert.equal(escaped, 0);
  assert.ok(!editor.render(20).some((row) => row.includes("lo")));
  editor.handleInput("\x1b");
  assert.equal(escaped, 1);
});
test("extension shortcuts win and invisible hints cannot be accepted", () => {
  const { editor } = setup();
  let shortcuts = 0;
  editor.setText("hel");
  editor.render(20);
  editor.onExtensionShortcut = () => {
    shortcuts++;
    return true;
  };
  editor.handleInput("\t");
  assert.equal(editor.getText(), "hel");
  assert.equal(shortcuts, 1);
  editor.onExtensionShortcut = undefined;
  for (const width of [1, 2, 4, 5]) {
    editor.render(width);
    editor.handleInput("\x1b[C");
    assert.equal(editor.getText(), "hel");
  }
  editor.focused = false;
  editor.render(80);
  editor.handleInput("\x1b[C");
  assert.equal(editor.getText(), "hel");
});
test("slash and path contexts suppress even pending completion", () => {
  const { editor } = setup();
  for (const text of [
    "/hel",
    "@hel",
    "read ./hel",
    "read C:\\hel",
    "read /hel",
  ]) {
    editor.setText(text);
    editor.render(80);
    editor.handleInput("\x1b[C");
    assert.equal(editor.getText(), text);
  }
});
test("delayed slash/file completion retains Tab and Escape semantics", async () => {
  for (const prefix of ["/hel", "@hel"]) {
    const { editor } = setup();
    let release: (
      result: Awaited<ReturnType<AutocompleteProvider["getSuggestions"]>>,
    ) => void = () => {};
    const provider: AutocompleteProvider = {
      getSuggestions() {
        return new Promise((resolve) => {
          release = resolve;
        });
      },
      applyCompletion(lines, line, col, item, prefix) {
        const updated = [...lines];
        updated[line] = lines[line].slice(0, col - prefix.length) + item.value;
        return {
          lines: updated,
          cursorLine: line,
          cursorCol: updated[line].length,
        };
      },
    };
    editor.setAutocompleteProvider(provider);
    editor.setText(prefix);
    editor.handleInput("\t");
    editor.render(80);
    assert.equal(editor.getText(), prefix);
    await new Promise((resolve) => setImmediate(resolve));
    release({
      items: [
        { value: "completed", label: "completed" },
        { value: "other", label: "other" },
      ],
      prefix,
    });
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(editor.isShowingAutocomplete(), true);
    editor.render(80);
    editor.handleInput("\t");
    assert.equal(editor.getText(), "completed");
  }
});
test("configured acceptance, external mutation, paste and history remain host actions", () => {
  const { editor, keys } = setup();
  keys.setUserBindings({
    "tui.input.tab": "ctrl+y",
    "tui.editor.cursorRight": "ctrl+f",
  });
  editor.setText("hel");
  editor.render(80);
  editor.handleInput("\x19");
  assert.equal(editor.getText(), "hello");
  editor.setText("hel");
  editor.render(80);
  editor.insertTextAtCursor("p");
  editor.handleInput("\t");
  assert.equal(editor.getText(), "help");
  editor.setText("hel");
  editor.render(80);
  editor.handleInput("\x1b[200~world\x1b[201~");
  assert.equal(editor.getText(), "helworld");
  editor.addToHistory("old prompt");
  editor.setText("");
  editor.handleInput("\x1b[A");
  assert.equal(editor.getText(), "old prompt");
});
test("Unicode, scrolling, wrap and resize preserve real text and cursor tokens", () => {
  const { editor } = setup();
  for (const text of [
    "😀 世界 e\u0301 hel",
    "line\n".repeat(100) + "hel",
    "a".repeat(76) + " hel",
  ]) {
    editor.setText(text);
    for (const width of [1, 2, 20, 80]) {
      const rows = editor.render(width);
      assert.equal(editor.getText(), text);
      assert.equal(editor.getExpandedText(), text);
      if (width >= 3) {
        assert.equal(rows.join("").split(CURSOR_MARKER).length, 2);
        assert.ok(rows.join("").includes(renderFakeCursor(" ")));
      }
      assert.deepEqual(editor.render(width), rows);
    }
  }
});
test("app action and clipboard bindings keep precedence when remapped onto ghost keys", () => {
  for (const action of [
    "app.model.cycleForward",
    "app.clipboard.pasteImage",
  ] as const) {
    const { editor, keys } = setup();
    let actions = 0;
    keys.setUserBindings({ "tui.input.tab": "ctrl+p", [action]: "ctrl+p" });
    if (action === "app.clipboard.pasteImage")
      editor.onPasteImage = () => actions++;
    else editor.onAction(action, () => actions++);
    editor.setText("hel");
    editor.render(80);
    editor.handleInput("\x10");
    assert.equal(actions, 1);
    assert.equal(editor.getText(), "hel");
  }
});
test("split bracketed paste buffers control keys without accepting ghost", () => {
  const { editor, keys } = setup();
  editor.setText("hel");
  editor.render(80);
  const terminal = new ProcessTerminal();
  terminal.write = () => {};
  const tui = new TuiMainScreen(terminal);
  tui.requestRender = () => {};
  const plain = new CustomEditor(tui, theme, keys);
  plain.setText("hel");
  for (const data of ["\x1b[200~", "\t", "\x1b[201~"]) {
    editor.handleInput(data);
    editor.render(80);
    plain.handleInput(data);
  }
  assert.equal(editor.getText(), plain.getText());
  assert.ok(!editor.getText().includes("hello"));
});
test("a suggestion that does not fit is never an exposure", async () => {
  const feedback: boolean[] = [];
  const painted: string[] = [];
  const controller = new GhostController(
    {
      async ready() {},
      async complete(_before, prefix) {
        return prefix === "hel" ? { suffix: "lo", confidence: 1 } : null;
      },
      painted(_before, prefix, suffix) {
        painted.push(prefix + suffix);
      },
      async observe() {},
      async feedback(_before, _prefix, _suffix, accepted) {
        feedback.push(accepted);
      },
      async persist() {},
      async close() {},
    },
    () => {},
  );
  const { editor } = setup(controller);
  editor.setText("hel");
  await tick();
  assert.ok(!editor.render(4).join("").includes("\x1b[2m"));
  editor.handleInput("x");
  assert.deepEqual({ feedback, painted }, { feedback: [], painted: [] });
  editor.handleInput("\x7f");
  await tick();
  assert.ok(editor.render(40).join("").includes("\x1b[2mlo"));
  editor.render(40);
  editor.handleInput("x");
  assert.deepEqual({ feedback, painted }, { feedback: [false], painted: ["hello"] });
});
