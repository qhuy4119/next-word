import {
  CustomEditor,
  type KeybindingsManager,
  type CustomEditorOptions,
} from "@earendil-works/pi-coding-agent";
import {
  getKeybindings,
  type EditorTheme,
  type TUI,
  type TuiMouseEvent,
} from "@earendil-works/pi-tui";
import type {
  CompletionController,
  Query,
  Snapshot,
} from "../completion/types.ts";
import { renderGhost } from "./render-ghost.ts";
import { queryFor } from "../completion/query.ts";

// Shared by every editor instance so a controller that outlives one editor never matches
// a cached suggestion to another editor's text.
let nextRevision = 0;

/**
 * The editor surface ghost text needs. Pi's CustomEditor and editors derived from it
 * (Vim-style or decorated editors installed by other extensions) provide it.
 */
export interface GhostHostEditor {
  focused: boolean;
  render(width: number): string[];
  handleInput(data: string): void;
  setText(text: string): void;
  insertTextAtCursor(text: string): void;
  getLines(): string[];
  getCursor(): { line: number; col: number };
  isShowingAutocomplete?(): boolean;
  handleMouse?(event: TuiMouseEvent): unknown;
  invalidate?(): void;
  onExtensionShortcut?: (data: string) => boolean;
  actionHandlers?: unknown;
}

/**
 * Whether a modal (Vim-style) editor is in a typing mode. Pi defines no mode
 * API, so this reads the conventional spellings (`getMode()`, `vimMode`,
 * `mode`); an editor exposing none of them counts as always typing, and the
 * insertion check in `GhostAttachment` covers it.
 */
export function isTypingMode(editor: object): boolean {
  const candidate = editor as Record<string, unknown>;
  const mode =
    typeof candidate.getMode === "function"
      ? (candidate.getMode as () => unknown).call(editor)
      : (candidate.vimMode ?? candidate.mode);
  return typeof mode !== "string" || /^insert/i.test(mode);
}

const CONTROL = /[\x00-\x1f\x7f]/;

export function canHostGhost(editor: unknown): editor is GhostHostEditor {
  if (!editor || typeof editor !== "object") return false;
  const candidate = editor as Record<string, unknown>;
  return [
    "render",
    "handleInput",
    "setText",
    "insertTextAtCursor",
    "getLines",
    "getCursor",
  ].every((name) => typeof candidate[name] === "function");
}

export interface GhostOptions {
  keys: KeybindingsManager;
  controller: CompletionController;
  session: string;
  requestRender(): void;
}

/**
 * Adds ghost text to an existing editor instance by wrapping its own methods, so the
 * editor keeps its class, its host wiring and any behaviour a subclass added.
 */
export function attachGhost(editor: GhostHostEditor, options: GhostOptions): void {
  new GhostAttachment(editor, options);
}

class GhostAttachment {
  private editor: GhostHostEditor;
  private controller: CompletionController;
  private keys: KeybindingsManager;
  private session: string;
  private requestRender: () => void;
  private pasting = false;
  private lines: string[] | undefined;
  private revision = 0;
  private state:
    | {
        revision: number;
        line: number;
        col: number;
        eligible: boolean;
        snapshot: Snapshot;
        query: Query | undefined;
      }
    | undefined;
  private painted: { snapshot: Snapshot; suffix: string } | undefined;
  /**
   * Whether the word at the cursor is being typed: the last key inserted text
   * at the cursor (or erased behind it while typing), or the text was set from
   * outside. A key that only moved the cursor, Escape, or any other edit ends
   * it, so a modal editor's normal-mode motions never show or accept a ghost.
   */
  private typing = true;
  private base: {
    render(width: number): string[];
    handleInput(data: string): void;
    setText(text: string): void;
    insertTextAtCursor(text: string): void;
    handleMouse?(event: TuiMouseEvent): unknown;
    invalidate?(): void;
  };

  constructor(editor: GhostHostEditor, options: GhostOptions) {
    this.editor = editor;
    this.controller = options.controller;
    this.keys = options.keys;
    this.session = options.session;
    this.requestRender = options.requestRender;
    this.base = {
      render: editor.render.bind(editor),
      handleInput: editor.handleInput.bind(editor),
      setText: editor.setText.bind(editor),
      insertTextAtCursor: editor.insertTextAtCursor.bind(editor),
      handleMouse: editor.handleMouse?.bind(editor),
      invalidate: editor.invalidate?.bind(editor),
    };
    editor.render = (width) => this.render(width);
    editor.handleInput = (data) => this.handleInput(data);
    editor.setText = (text) => {
      this.base.setText(text);
      this.painted = undefined;
      this.typing = true;
      this.sync(true);
    };
    editor.insertTextAtCursor = (text) => {
      this.base.insertTextAtCursor(text);
      this.painted = undefined;
      this.typing = true;
      this.sync(true);
    };
    const handleMouse = this.base.handleMouse;
    if (handleMouse)
      editor.handleMouse = (event) => {
        this.painted = undefined;
        const result = handleMouse(event);
        this.sync(false, "");
        return result;
      };
    const invalidate = this.base.invalidate;
    if (invalidate)
      editor.invalidate = () => {
        this.painted = undefined;
        invalidate();
      };
  }

  private eligible(): boolean {
    return (
      this.editor.focused &&
      !this.pasting &&
      this.typing &&
      isTypingMode(this.editor) &&
      !this.editor.isShowingAutocomplete?.()
    );
  }

  /** Whether `key`, which turned `before` into `after`, leaves a word being typed. */
  private stillTyping(
    key: string,
    before: { lines: string[]; line: number; col: number } | undefined,
    after: { lines: string[]; line: number; col: number },
    changed: boolean,
  ): boolean {
    if (key === "\x1b") return false;
    if (!before) return changed ? false : this.typing;
    const moved = before.line !== after.line || before.col !== after.col;
    if (!changed) return moved ? false : this.typing;
    if (
      before.line !== after.line ||
      before.lines.length !== after.lines.length ||
      after.lines.some((text, i) => i !== after.line && text !== before.lines[i])
    )
      return false;
    const was = before.lines[before.line] ?? "";
    const now = after.lines[after.line] ?? "";
    const from = before.col;
    const to = after.col;
    if (to > from) {
      const inserted = now.slice(from, to);
      return (
        !CONTROL.test(inserted) &&
        now === was.slice(0, from) + inserted + was.slice(from)
      );
    }
    if (to < from && now === was.slice(0, to) + was.slice(from))
      return this.typing;
    return false;
  }

  /**
   * Brings the controller up to date after anything that can move the text, the cursor
   * or eligibility. Repaints never call it unless eligibility changed, so painting stays
   * free of dictionary and model work. Text replaced from outside the keyboard path
   * always counts as new, so a suggestion dismissed or computed for it is not reused.
   */
  private sync(replaced = false, key?: string): void {
    const editor = this.editor;
    const lines = editor.getLines();
    const known = this.lines;
    const changed =
      known?.length !== lines.length ||
      lines.some((text, index) => text !== known[index]);
    if (replaced || changed) {
      this.lines = lines;
      this.revision = ++nextRevision;
    }
    const { line, col } = editor.getCursor();
    if (key !== undefined) {
      const previous = this.state;
      this.typing = this.stillTyping(
        key,
        known && previous
          ? { lines: known, line: previous.line, col: previous.col }
          : undefined,
        { lines, line, col },
        changed,
      );
    }
    const eligible = this.eligible();
    const state = this.state;
    if (
      state?.revision === this.revision &&
      state.line === line &&
      state.col === col &&
      state.eligible === eligible
    )
      return;
    const snapshot = {
      revision: this.revision,
      line,
      col,
      session: this.session,
    };
    const activeLine = lines[line] ?? "";
    const query =
      eligible &&
      col === activeLine.length &&
      !activeLine.trimStart().startsWith("/") &&
      !/[\\/@_:{}\[\]<>=]/.test(activeLine.split(/\s/).at(-1) ?? "")
        ? queryFor(this.lines!, line, col)
        : undefined;
    this.state = { revision: this.revision, line, col, eligible, snapshot, query };
    this.controller.update(snapshot, query);
  }

  private render(width: number): string[] {
    // Pi 1.3.0 wordWrapLine recurses indefinitely for a two-cell grapheme
    // at layout width 1 (terminal width 1/2). Wait for a usable terminal width.
    if (width < 3) {
      this.painted = undefined;
      return [" ".repeat(Math.max(0, width))];
    }
    const rows = this.base.render(width);
    if (this.state?.eligible !== this.eligible()) this.sync();
    this.painted = undefined;
    const snapshot = this.state?.query && this.state.snapshot;
    if (!snapshot) return rows;
    const suffix = this.controller.visible(snapshot);
    if (!suffix) return rows;
    const decorated = renderGhost(rows, width, suffix);
    if (decorated.some((row, i) => row !== rows[i])) {
      this.painted = { snapshot, suffix };
      this.controller.painted(snapshot, suffix);
    }
    return decorated;
  }

  private handleInput(data: string): void {
    const editor = this.editor;
    // The host gives extension shortcuts precedence. Avoid calling them twice on delegation.
    const shortcut = editor.onExtensionShortcut;
    if (shortcut?.(data)) return;
    editor.onExtensionShortcut = undefined;
    // What the key did to the word; Escape that closes the host's completion menu leaves it typed.
    let key =
      data === "\x1b" && editor.isShowingAutocomplete?.() ? "" : data;
    try {
      if (data.includes("\x1b[200~")) this.pasting = true;
      if (this.pasting) {
        this.painted = undefined;
        const before = editor.getLines().join("\n");
        this.base.handleInput(data);
        if (data.includes("\x1b[201~")) this.pasting = false;
        // Pasted text is not typed: it ends the word like Escape does.
        key = editor.getLines().join("\n") === before ? "" : "\x1b";
        return;
      }
      // These precede ordinary editor handling in the actual CustomEditor.
      const actions =
        editor.actionHandlers instanceof Map
          ? [...(editor.actionHandlers as Map<string, unknown>).keys()]
          : [];
      if (
        this.keys.matches(data, "app.clipboard.pasteImage") ||
        this.keys.matches(data, "tui.editor.historyPrevious") ||
        this.keys.matches(data, "tui.editor.historyNext") ||
        actions.some(
          (action) =>
            action !== "app.interrupt" &&
            action !== "app.exit" &&
            this.keys.matches(data, action as Parameters<KeybindingsManager["matches"]>[1]),
        )
      ) {
        this.base.handleInput(data);
        return;
      }
      const painted = this.painted;
      if (painted) {
        const dismiss = this.keys.matches(data, "app.interrupt");
        const kb = getKeybindings();
        if (
          dismiss ||
          kb.matches(data, "tui.input.tab") ||
          kb.matches(data, "tui.editor.cursorRight")
        ) {
          this.sync();
          const snapshot = this.state?.snapshot;
          if (
            snapshot &&
            snapshot === painted.snapshot &&
            this.controller.visible(snapshot) === painted.suffix
          ) {
            this.painted = undefined;
            if (dismiss) {
              this.controller.dismiss(snapshot);
              this.requestRender();
            } else {
              this.controller.accepted(snapshot);
              editor.insertTextAtCursor(painted.suffix);
            }
            return;
          }
        }
      }
      this.base.handleInput(data);
    } finally {
      editor.onExtensionShortcut = shortcut;
      this.sync(false, key);
    }
  }
}

/** Pi's default editor with ghost text. */
export class GhostTextEditor extends CustomEditor {
  constructor(
    tui: TUI,
    theme: EditorTheme,
    keys: KeybindingsManager,
    options: CustomEditorOptions | undefined,
    controller: CompletionController,
    session: string,
  ) {
    super(tui, theme, keys, options);
    attachGhost(this, {
      keys,
      controller,
      session,
      requestRender: () => tui.requestRender(),
    });
  }
}
