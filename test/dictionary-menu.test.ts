import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import {
  createEventBus,
  type ExtensionContext,
} from "@earendil-works/pi-coding-agent";
import {
  ProcessTerminal,
  TuiMainScreen,
  stripTerminalSequences,
  visibleWidth,
} from "@earendil-works/pi-tui";
import {
  createExtensionRuntime,
  loadExtensionFromFactory,
} from "../node_modules/@earendil-works/pi-coding-agent/dist/core/extensions/loader.js";
import { KeybindingsManager } from "../node_modules/@earendil-works/pi-coding-agent/dist/core/keybindings.js";
import {
  initTheme,
  theme,
} from "../node_modules/@earendil-works/pi-coding-agent/dist/modes/interactive/theme/theme.js";
import ghostAutocomplete from "../src/pi-next-word.ts";
import { PersonalDictionaryStore } from "../src/dictionary/store.ts";

test("the Pi command ranks, searches and confirms deletion while Ghost is off", async (t) => {
  const cwd = await mkdtemp(join(tmpdir(), "pi-dictionary-menu-"));
  t.after(() => rm(cwd, { recursive: true, force: true }));
  const folder = join(cwd, "dictionary");
  const path = join(folder, "personal-v1.json");
  await mkdir(folder);
  await writeFile(
    path,
    JSON.stringify({
      version: 1,
      words: ["alpha", "café", "світанок", "οσα"].map((word, i) => ({
        word,
        promptCount: [2, 1, 4, 1][i],
        ...(word === "café" ? { useCount: 6 } : {}),
        updatedAt: 1000,
      })),
      pairs: [{ word: "café", prefix: "caf", acceptCount: 2, updatedAt: 1000 }],
    }),
  );
  let modelAttempts = 0;
  const extension = await loadExtensionFromFactory(
    (pi) =>
      ghostAutocomplete(pi, {
        checkNative() {
          modelAttempts++;
        },
        async prepare() {
          throw new Error("No model in this test");
        },
        load() {
          throw new Error("No model in this test");
        },
        createDictionary: () =>
          new PersonalDictionaryStore(path, { now: () => 1000 }),
      }),
    cwd,
    createEventBus(),
    createExtensionRuntime(),
  );
  initTheme("dark", false);
  const terminal = new ProcessTerminal();
  let height = 24;
  Object.defineProperty(terminal, "rows", { get: () => height });
  const tui = new TuiMainScreen(terminal);
  tui.requestRender = () => {};
  const keys = new KeybindingsManager();
  const screen = (lines: readonly string[]) =>
    lines.map(stripTerminalSequences).join("\n");
  let shown = 0;
  let confirmations = 0;
  const filters = ["ΟΣ", "СВІ"];
  const ctx = {
    cwd,
    mode: "tui",
    ui: {
      setStatus() {},
      notify: (message: string) => assert.fail(message),
      input: async (title: string) =>
        title === "Export personal dictionary"
          ? "backup.json"
          : filters.shift(),
      custom: async (
        factory: Parameters<ExtensionContext["ui"]["custom"]>[0],
        options: Parameters<ExtensionContext["ui"]["custom"]>[1],
      ) => {
        let action: unknown;
        const component = await factory(tui, theme, keys, (result) => {
          action = result;
        });
        const lines = component.render(80);
        const wide = screen(lines);
        if (wide.includes("Forget learned word?")) {
          assert.match(wide, /світанок/);
          assert.match(wide, /› Cancel/);
          assert.ok(
            lines.some((line) =>
              line.includes(theme.getFgAnsi("error") + "  Forget word"),
            ),
          );
          if (++confirmations === 2) component.handleInput?.("\u001b[C");
          component.handleInput?.("\r");
          return action;
        }
        const large = component.render(120).map(stripTerminalSequences);
        assert.deepEqual(options?.overlayOptions, {
          width: "100%",
          anchor: "top-center",
          margin: { top: 1 },
        });
        assert.equal(large.length, 17);
        assert.match(large[0], /^ ╭─{116}╮ $/);
        assert.match(large.at(-2)!, /Esc Close/);
        assert.match(large.at(-1)!, /^ ╰─{116}╯ $/);
        height = 18;
        const narrow = component.render(35);
        height = 24;
        assert.equal(narrow.length, 13);
        assert.ok(narrow.every((line) => visibleWidth(line) <= 35));
        assert.match(screen(narrow.slice(-3)), /Esc Close/);
        assert.match(screen(narrow), /~13 total uses/);
        assert.match(wide, /Personal dictionary/);
        assert.match(wide, /~13 total uses/);
        assert.doesNotMatch(wide, /PgUp\/PgDn/);
        switch (++shown) {
          case 1:
            assert.match(wide, /café[\s\S]*світанок[\s\S]*alpha/);
            assert.match(wide, /café +6 +світанок +~4 +alpha +~2/);
            assert.doesNotMatch(wide, /■/);
            assert.match(screen(narrow), /café +6[^\n]*\n[^\n]*світанок +~4/);
            component.render(80);
            component.handleInput?.("\u001b[C");
            assert.match(screen(component.render(80)), /› світанок/);
            component.handleInput?.("\u001b[B");
            assert.match(screen(component.render(80)), /› οσα/);
            component.handleInput?.("/");
            break;
          case 2:
            assert.match(wide, /› οσα/);
            component.handleInput?.("/");
            break;
          case 3:
          case 4:
            assert.match(wide, /світанок/);
            assert.doesNotMatch(wide, /café|alpha/);
            component.handleInput?.("\u001b[3~");
            break;
          case 5:
            assert.match(wide, /No matching words/);
            component.handleInput?.("e");
            break;
          case 6:
            assert.match(wide, /Exported 3 words/);
            component.handleInput?.("\u001b");
            break;
          default:
            assert.fail("Unexpected extra panel");
        }
        assert.ok(action);
        return action;
      },
    },
  } as unknown as ExtensionContext;
  const command = extension.commands.get("autocomplete")!;
  await command.handler("off", ctx as never);
  await command.handler("dictionary", ctx as never);
  const backup = JSON.parse(await readFile(join(cwd, "backup.json"), "utf8"));
  assert.deepEqual(
    backup.words.map(({ word }: { word: string }) => word),
    ["alpha", "café", "οσα"],
  );
  assert.equal(shown, 6);
  assert.equal(confirmations, 2);
  assert.equal(modelAttempts, 0);
});
