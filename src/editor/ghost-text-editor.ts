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

export class GhostTextEditor extends CustomEditor {
  private ghostController: CompletionController;
  private ghostKeys: KeybindingsManager;
  private session: string;
  private pasting = false;
  private prepared:
    | {
        lines: string[];
        snapshot: Snapshot;
        eligible: boolean;
        query: Query | undefined;
      }
    | undefined;
  private painted: { snapshot: Snapshot; suffix: string } | undefined;

  constructor(
    tui: TUI,
    theme: EditorTheme,
    keys: KeybindingsManager,
    options: CustomEditorOptions | undefined,
    controller: CompletionController,
    session: string,
  ) {
    super(tui, theme, keys, options);
    this.ghostController = controller;
    this.ghostKeys = keys;
    this.session = session;
  }
  private reconcile(): Snapshot | undefined {
    if (!this.ghostController) return;
    const lines = this.getLines();
    const { line, col } = this.getCursor();
    const eligible =
      this.focused && !this.pasting && !this.isShowingAutocomplete();
    const previous = this.prepared;
    let state = previous;
    const sameLines =
      previous?.lines.length === lines.length &&
      lines.every((text, index) => text === previous.lines[index]);
    if (
      !state ||
      !sameLines ||
      state.snapshot.line !== line ||
      state.snapshot.col !== col ||
      state.snapshot.session !== this.session ||
      state.eligible !== eligible
    ) {
      const text = sameLines && state ? state.snapshot.text : lines.join("\n");
      const snapshot = { text, line, col, session: this.session };
      const activeLine = lines[line] ?? "";
      const query =
        eligible &&
        col === activeLine.length &&
        !activeLine.trimStart().startsWith("/") &&
        !/[\\/@_:{}\[\]<>=]/.test(activeLine.split(/\s/).at(-1) ?? "")
          ? queryFor(lines, line, col, text)
          : undefined;
      this.prepared = state = { lines, snapshot, eligible, query };
    }
    this.ghostController.update(state.snapshot, state.query);
    return state.query ? state.snapshot : undefined;
  }
  override render(width: number): string[] {
    // Pi 1.3.0 wordWrapLine recurses indefinitely for a two-cell grapheme
    // at layout width 1 (terminal width 1/2). Wait for a usable terminal width.
    if (width < 3) {
      this.painted = undefined;
      return [" ".repeat(Math.max(0, width))];
    }
    const rows = super.render(width);
    const snapshot = this.reconcile();
    this.painted = undefined;
    if (!snapshot) return rows;
    const suffix = this.ghostController.visible(snapshot);
    if (!suffix) return rows;
    const decorated = renderGhost(rows, width, suffix);
    if (decorated.some((row, i) => row !== rows[i]))
      this.painted = { snapshot, suffix };
    return decorated;
  }
  override handleInput(data: string): void {
    // The host gives extension shortcuts precedence. Avoid calling them twice on delegation.
    const shortcut = this.onExtensionShortcut;
    if (shortcut?.(data)) return;
    this.onExtensionShortcut = undefined;
    try {
      if (data.includes("\x1b[200~")) this.pasting = true;
      if (this.pasting) {
        this.painted = undefined;
        super.handleInput(data);
        if (data.includes("\x1b[201~")) this.pasting = false;
        return;
      }
      // These precede ordinary editor handling in the actual CustomEditor.
      if (
        this.ghostKeys.matches(data, "app.clipboard.pasteImage") ||
        this.ghostKeys.matches(data, "tui.editor.historyPrevious") ||
        this.ghostKeys.matches(data, "tui.editor.historyNext") ||
        [...this.actionHandlers.keys()].some(
          (action) =>
            action !== "app.interrupt" &&
            action !== "app.exit" &&
            this.ghostKeys.matches(data, action),
        )
      ) {
        super.handleInput(data);
        return;
      }
      const painted = this.painted;
      if (painted) {
        const dismiss = this.ghostKeys.matches(data, "app.interrupt");
        const kb = getKeybindings();
        if (
          dismiss ||
          kb.matches(data, "tui.input.tab") ||
          kb.matches(data, "tui.editor.cursorRight")
        ) {
          const snapshot = this.reconcile();
          if (
            snapshot === painted.snapshot &&
            this.ghostController.visible(snapshot) === painted.suffix
          ) {
            this.painted = undefined;
            if (dismiss) {
              this.ghostController.dismiss(snapshot);
              this.tui.requestRender();
            } else {
              this.ghostController.accepted(snapshot);
              this.insertTextAtCursor(painted.suffix);
            }
            return;
          }
        }
      }
      super.handleInput(data);
    } finally {
      this.onExtensionShortcut = shortcut;
      this.reconcile();
    }
  }
  override setText(text: string): void {
    super.setText(text);
    this.painted = undefined;
    this.reconcile();
  }
  override insertTextAtCursor(text: string): void {
    super.insertTextAtCursor(text);
    this.painted = undefined;
    this.reconcile();
  }
  override handleMouse(event: TuiMouseEvent) {
    this.painted = undefined;
    const result = super.handleMouse(event);
    this.reconcile();
    return result;
  }
  override invalidate(): void {
    this.painted = undefined;
    super.invalidate();
  }
}
