import assert from "node:assert/strict";
import { test } from "node:test";
import {
  ProcessTerminal,
  TuiMainScreen,
  setKeybindings,
  matchesKey,
} from "@earendil-works/pi-tui";
import { CustomEditor } from "@earendil-works/pi-coding-agent";
import { KeybindingsManager } from "../node_modules/@earendil-works/pi-coding-agent/dist/core/keybindings.js";
import { attachGhost, isTypingMode } from "../src/editor/ghost-text-editor.ts";
import type {
  CompletionController,
  Query,
  Snapshot,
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
  query: Query | undefined;
  acceptances = 0;
  update(_snapshot: Snapshot, query: Query | undefined) {
    this.query = query;
  }
  visible() {
    return this.query?.prefix === "hel" ? "lo" : null;
  }
  painted() {}
  dismiss() {}
  accepted() {
    this.acceptances++;
  }
}

/** Pi's modal-editor example: Vim-style modes kept in a field named `mode`. */
class ModalEditor extends CustomEditor {
  mode: "normal" | "insert" = "insert";
  override handleInput(data: string): void {
    if (matchesKey(data, "escape")) {
      if (this.mode === "insert") this.mode = "normal";
      else super.handleInput(data);
      return;
    }
    if (this.mode === "insert") {
      super.handleInput(data);
      return;
    }
    if (data === "i") this.mode = "insert";
    else if (data === "a") {
      this.mode = "insert";
      super.handleInput("\x1b[C");
    } else if (data === "h") super.handleInput("\x1b[D");
    else if (data === "l") super.handleInput("\x1b[C");
    else if (data.length !== 1 || data.charCodeAt(0) < 32) super.handleInput(data);
  }
}

/** A modal editor that keeps its mode where nothing outside can read it. */
class HiddenModeEditor extends CustomEditor {
  #normal = false;
  override handleInput(data: string): void {
    if (data === "\x1b") {
      this.#normal = true;
      return;
    }
    if (this.#normal && data === "i") {
      this.#normal = false;
      return;
    }
    if (this.#normal && data === "l") {
      super.handleInput("\x1b[C");
      return;
    }
    if (this.#normal && data === "h") {
      super.handleInput("\x1b[D");
      return;
    }
    super.handleInput(data);
  }
}

function host<E extends CustomEditor>(
  Editor: new (...args: ConstructorParameters<typeof CustomEditor>) => E,
) {
  const keys = new KeybindingsManager();
  setKeybindings(keys);
  const terminal = new ProcessTerminal();
  terminal.write = () => {};
  const tui = new TuiMainScreen(terminal);
  tui.requestRender = () => {};
  const editor = new Editor(tui, theme, keys);
  const controller = new FakeController();
  attachGhost(editor, {
    keys,
    controller,
    session: "test",
    requestRender: () => {},
  });
  editor.focused = true;
  const ghost = () => editor.render(40).some((row) => row.includes("\x1b[2mlo"));
  const type = (text: string) => {
    for (const key of text) editor.handleInput(key);
  };
  return { editor, controller, ghost, type };
}

test("the conventional mode spellings are read; editors without one count as typing", () => {
  assert.equal(isTypingMode({}), true);
  assert.equal(isTypingMode({ mode: "insert" }), true);
  assert.equal(isTypingMode({ mode: "INSERT" }), true);
  assert.equal(isTypingMode({ mode: "normal" }), false);
  assert.equal(isTypingMode({ vimMode: "visual" }), false);
  assert.equal(isTypingMode({ getMode: () => "normal", mode: "insert" }), false);
  assert.equal(isTypingMode({ mode: 3 }), true);
});

test("normal mode shows no ghost and Right or Tab accepts nothing", () => {
  const { editor, controller, ghost, type } = host(ModalEditor);
  type("hel");
  assert.equal(ghost(), true);
  editor.handleInput("\x1b"); // dismisses the ghost
  editor.handleInput("\x1b"); // insert -> normal
  assert.equal(editor.mode, "normal");
  assert.equal(ghost(), false);
  editor.handleInput("\x1b[C");
  editor.handleInput("\t");
  editor.handleInput("l");
  assert.equal(editor.getText(), "hel");
  assert.equal(controller.acceptances, 0);
  // Back in insert mode at the end of the word: still no ghost until a key inserts.
  editor.handleInput("a");
  assert.equal(editor.mode, "insert");
  assert.equal(ghost(), false);
  editor.handleInput("\x1b[C");
  assert.equal(editor.getText(), "hel");
  type("p");
  editor.handleInput("\x7f");
  assert.equal(ghost(), true);
  editor.handleInput("\x1b[C");
  assert.equal(editor.getText(), "hello");
  assert.equal(controller.acceptances, 1);
});

test("text set while in normal mode gets no ghost", () => {
  const { editor, ghost } = host(ModalEditor);
  editor.handleInput("\x1b");
  editor.setText("hel");
  assert.equal(ghost(), false);
  editor.handleInput("\x1b[C");
  assert.equal(editor.getText(), "hel");
});

test("without a readable mode, a cursor that only moved to the end of a word accepts nothing", () => {
  const { editor, controller, ghost, type } = host(HiddenModeEditor);
  type("hel");
  assert.equal(ghost(), true);
  editor.handleInput("\x1b"); // dismisses the ghost
  editor.handleInput("\x1b"); // normal mode, unseen by the ghost
  assert.equal(ghost(), false);
  editor.handleInput("h");
  editor.handleInput("l");
  assert.equal(ghost(), false);
  editor.handleInput("l");
  editor.handleInput("\x1b[C");
  assert.equal(editor.getText(), "hel");
  assert.equal(controller.acceptances, 0);
  editor.handleInput("i");
  type("p");
  editor.handleInput("\x7f");
  assert.equal(ghost(), true);
});

test("pasted text is not typing", () => {
  const { editor, ghost } = host(ModalEditor);
  editor.handleInput("\x1b[200~hel\x1b[201~");
  assert.equal(editor.getText(), "hel");
  assert.equal(ghost(), false);
});
