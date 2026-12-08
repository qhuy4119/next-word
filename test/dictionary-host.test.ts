import assert from "node:assert/strict";
import { test } from "node:test";
import { mkdtemp, rm, readFile, mkdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  loadExtensionFromFactory,
  createExtensionRuntime,
} from "../node_modules/@earendil-works/pi-coding-agent/dist/core/extensions/loader.js";
import {
  createEventBus,
  type ExtensionContext,
} from "@earendil-works/pi-coding-agent";
import {
  CombinedAutocompleteProvider,
  ProcessTerminal,
  TuiMainScreen,
  setKeybindings,
  type AutocompleteProvider,
} from "@earendil-works/pi-tui";
import { KeybindingsManager } from "../node_modules/@earendil-works/pi-coding-agent/dist/core/keybindings.js";
import {
  initTheme,
  getEditorTheme,
} from "../node_modules/@earendil-works/pi-coding-agent/dist/modes/interactive/theme/theme.js";
import ghostAutocomplete from "../src/pi-autocomplete.ts";
import { PersonalDictionaryStore } from "../src/dictionary/store.ts";
import type { Predictor } from "../src/completion/types.ts";
import type { GhostTextEditor } from "../src/editor/ghost-text-editor.ts";

test("Pi dictionary learns before model ready and honors learning off across restarts and clearing", async (t) => {
  const dir = await mkdtemp(join(tmpdir(), "ghost-host-dictionary-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const path = join(dir, "dictionary.json"),
    messages: string[] = [];
  let finish!: (s: string) => void,
    preparations = 0,
    completions = 0;
  let dictionary!: PersonalDictionaryStore;
  const observedPrompts: string[] = [];
  const model: Predictor = {
    async ready() {},
    async complete(_before, prefix) {
      completions++;
      return prefix === "capric" ? { suffix: "es", confidence: 1 } : null;
    },
    async observe(prompts) {
      observedPrompts.push(...prompts);
    },
    async feedback() {},
    async persist() {},
    async close() {},
  };
  const openExtension = () =>
    loadExtensionFromFactory(
      (pi) =>
        ghostAutocomplete(pi, {
          checkNative() {},
          load: () => model,
          prepare() {
            preparations++;
            return new Promise((r) => {
              finish = r;
            });
          },
          createDictionary(diagnostic) {
            dictionary = new PersonalDictionaryStore(path, {
              common: [
                ["because", 0.001],
                ["elephant", 0.001],
              ],
              onDiagnostic: diagnostic,
            });
            return dictionary;
          },
          // Pins suggestions to the JS dictionary, whose learning rules this test covers.
          createLexicon: () => undefined,
        }),
      process.cwd(),
      createEventBus(),
      createExtensionRuntime(),
    );
  let extension = await openExtension();
  let factory: Parameters<ExtensionContext["ui"]["setEditorComponent"]>[0];
  let autocomplete: AutocompleteProvider = new CombinedAutocompleteProvider(
    [...extension.commands.values()],
    dir,
  );
  const ctx = {
    mode: "tui",
    ui: {
      addAutocompleteProvider: (
        wrap: Parameters<ExtensionContext["ui"]["addAutocompleteProvider"]>[0],
      ) => {
        autocomplete = wrap(autocomplete);
      },
      getEditorComponent: () => factory,
      setEditorComponent: (f: typeof factory) => {
        factory = f;
      },
      setStatus() {},
      notify(m: string) {
        messages.push(m);
      },
    },
    sessionManager: { getSessionId: () => "dictionary-host" },
  } as unknown as ExtensionContext;
  const emit = async (name: string, event: object = { type: name }) => {
    for (const h of extension.handlers.get(name) ?? []) await h(event, ctx);
  };
  const command = (text: string) =>
    extension.commands.get("autocomplete")!.handler(text, ctx as never);
  const complete = extension.commands.get("autocomplete")!.getArgumentCompletions!;
  const actions = await complete("");
  assert.deepEqual(
    actions?.map(({ value }) => value).sort(),
    [
      "dictionary", "dictionary clear", "dictionary off", "dictionary on",
      "learning off", "learning on", "model off", "model on", "off", "on",
      "retry", "status",
    ],
  );
  assert.deepEqual(
    (await complete("learning   of"))?.map(({ value }) => value),
    ["learning off"],
  );
  assert.deepEqual(
    (await complete("dictionary "))?.map(({ value }) => value),
    ["dictionary on", "dictionary off", "dictionary clear"],
  );
  assert.equal(await complete("unknown"), null);
  const alias = (name: string, args = "") =>
    extension.commands.get(`autocomplete-${name}`)!.handler(args, ctx as never);
  for (const { value } of actions!)
    assert.ok(extension.commands.has(`autocomplete-${value.replaceAll(" ", "-")}`));
  await emit("session_start");
  assert.equal(autocomplete.shouldTriggerFileCompletion?.(["/autocomplete "], 0, "/autocomplete ".length), true);
  const forced = await autocomplete.getSuggestions(["/autocomplete sta"], 0, "/autocomplete sta".length, {
    force: true,
    signal: new AbortController().signal,
  });
  assert.deepEqual(forced?.items.map(({ value }) => value), ["status"]);
  assert.equal(preparations, 1);
  await dictionary.load();
  initTheme("dark", false);
  const terminal = new ProcessTerminal();
  terminal.write = () => {};
  const tui = new TuiMainScreen(terminal);
  tui.requestRender = () => {};
  const keys = new KeybindingsManager();
  setKeybindings(keys);
  const editorFor = (prefix: string) => {
    const editor = factory!(tui, getEditorTheme(), keys) as GhostTextEditor;
    editor.focused = true;
    editor.setText(prefix);
    editor.render(80);
    return editor;
  };
  const accept = (prefix: string, word: string) => {
    const editor = editorFor(prefix);
    editor.handleInput("\t");
    assert.equal(editor.getText(), word);
  };
  const tick = () => new Promise((resolve) => setImmediate(resolve));
  for (const source of ["dictionary", "model"]) {
    const prefix = `/autocomplete-${source}-o`;
    const suggestions = await autocomplete.getSuggestions([prefix], 0, prefix.length, {
      force: false,
      signal: new AbortController().signal,
    });
    assert.deepEqual(
      suggestions?.items.map(({ value }) => value).sort(),
      [`autocomplete-${source}-off`, `autocomplete-${source}-on`],
    );
    const editor = editorFor(prefix + "f");
    editor.setAutocompleteProvider(autocomplete);
    editor.handleInput("\t");
    await tick();
    if (editor.isShowingAutocomplete()) editor.handleInput("\t");
    assert.equal(editor.getText().trimEnd(), `/autocomplete-${source}-off`);
  }
  accept("becau", "because");
  assert.equal(completions, 0);
  const event = { type: "input", source: "interactive", text: "capricorn" };
  await emit("input", event);
  await emit("input", event);
  assert.equal(dictionary.lookup("capric"), undefined);
  await emit("input", { ...event });
  assert.equal(dictionary.lookup("capric")?.suffix, "orn");
  await emit("input", { ...event, source: "rpc", text: "rpcword" });
  await emit("input", { ...event, source: "rpc", text: "rpcword" });
  assert.equal(dictionary.lookup("rpcw"), undefined);
  await command("status");
  assert.match(
    messages.pop()!,
    /dictionary on \(ready[^)]*\).*model on \(preparing model\).*learning on/,
  );
  const originalFactory = factory;
  await alias("learning-off");
  assert.equal(factory, originalFactory);
  const submit = (text: string) => emit("input", { ...event, text });
  await submit("octopus");
  await submit("octopus");
  accept("eleph", "elephant");
  finish("model");
  await new Promise((r) => setImmediate(r));
  assert.deepEqual(observedPrompts, ["capricorn", "capricorn"]);
  await emit("session_shutdown");
  assert.equal(factory, undefined);
  const saved = JSON.parse(await readFile(path, "utf8"));
  assert.deepEqual(
    saved.words.map((entry: { word: string }) => entry.word),
    ["because", "capricorn"],
  );
  assert.deepEqual(
    saved.pairs.map((entry: { word: string }) => entry.word),
    ["because"],
  );

  extension = await openExtension();
  await emit("session_start");
  await dictionary.load();
  await command("status");
  assert.match(messages.pop()!, /dictionary on \(ready\).*learning off/);
  const previousCompletions = completions;
  const editor = editorFor("capric");
  assert.match(editor.render(80).join("\n"), /orn/);
  await alias("dictionary-off");
  assert.doesNotMatch(editor.render(80).join("\n"), /orn/);
  await alias("model-off");
  await alias("status");
  assert.match(messages.pop()!, /dictionary off; model off; learning off/);
  finish("model");
  await tick();
  assert.equal(completions, previousCompletions);
  editor.render(80);
  await tick();
  assert.equal(completions, previousCompletions);
  await alias("model-on");
  await alias("status");
  assert.match(messages.pop()!, /dictionary off; model on \(ready\)/);
  editor.render(80);
  await tick();
  assert.equal(completions, previousCompletions + 1);
  editor.render(80);
  editor.handleInput("\t");
  assert.equal(editor.getText(), "caprices");
  await alias("model-off");
  await alias("dictionary-on");
  await alias("status");
  assert.match(messages.pop()!, /dictionary on \(ready\); model off/);
  accept("becau", "because");
  accept("capric", "capricorn");
  assert.equal(completions, previousCompletions + 1);
  await alias("model-on");
  await submit("rhinoceros");
  await submit("rhinoceros");
  assert.equal(dictionary.lookup("rhino"), undefined);
  await dictionary.persist();
  assert.deepEqual(JSON.parse(await readFile(path, "utf8")), saved);
  await alias("dictionary", "clear");
  assert.match(messages.pop()!, /Usage: \/autocomplete-dictionary$/);
  assert.deepEqual(JSON.parse(await readFile(path, "utf8")), saved);
  await alias("dictionary-clear");
  assert.equal(dictionary.lookup("capric"), undefined);
  assert.deepEqual(JSON.parse(await readFile(path, "utf8")), {
    version: 1,
    words: [],
    pairs: [],
  });
  assert.equal(await dictionary.readLearningPreference(), false);

  await command("off");
  await command("status");
  assert.match(messages.pop()!, /Ghost: off.*learning off/);
  await command("learning on");
  await command("on");
  await dictionary.load();
  accept("eleph", "elephant");
  await submit("octopus");
  await submit("octopus");
  assert.equal(dictionary.lookup("octop")?.suffix, "us");
  await emit("session_shutdown");
  const resumed = JSON.parse(await readFile(path, "utf8"));
  assert.deepEqual(
    resumed.words.map((entry: { word: string }) => entry.word),
    ["elephant", "octopus"],
  );
  assert.deepEqual(
    resumed.pairs.map((entry: { word: string }) => entry.word),
    ["elephant"],
  );
  assert.equal(await dictionary.readLearningPreference(), true);

  await mkdir(join(dir, "learning-disabled"));
  await command("learning off");
  assert.match(
    messages.pop()!,
    /could not save the learning preference.*Learning is off in this Pi instance/,
  );
  extension = await openExtension();
  await emit("session_start");
  await dictionary.load();
  assert.match(
    messages.pop()!,
    /learning is off because its preference could not be read/,
  );
  await submit("capricorn");
  await submit("capricorn");
  assert.equal(dictionary.lookup("capric"), undefined);
  await emit("session_shutdown");
});

test("shutdown reports unsaved dictionary data after the model close UI timeout", async (t) => {
  const dir = await mkdtemp(join(tmpdir(), "ghost-shutdown-dictionary-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const path = join(dir, "dictionary.json"),
    messages: string[] = [];
  let dictionary!: PersonalDictionaryStore;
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
  const extension = await loadExtensionFromFactory(
    (pi) =>
      ghostAutocomplete(pi, {
        checkNative() {},
        async prepare() {
          return "model";
        },
        load: () => model,
        createDictionary(diagnostic) {
          dictionary = new PersonalDictionaryStore(path, {
            common: [],
            lockTimeoutMs: 1900,
            onDiagnostic: diagnostic,
          });
          return dictionary;
        },
      }),
    process.cwd(),
    createEventBus(),
    createExtensionRuntime(),
  );
  let factory: Parameters<ExtensionContext["ui"]["setEditorComponent"]>[0];
  const ctx = {
    mode: "tui",
    ui: {
      getEditorComponent: () => factory,
      setEditorComponent: (f: typeof factory) => {
        factory = f;
      },
      setStatus() {},
      notify(m: string) {
        messages.push(m);
      },
    },
    sessionManager: { getSessionId: () => "shutdown-dictionary" },
  } as unknown as ExtensionContext;
  for (const h of extension.handlers.get("session_start") ?? [])
    await h({ type: "session_start" }, ctx);
  await dictionary.load();
  dictionary.recordPrompt("capricorn");
  await mkdir(path + ".lock");
  for (const h of extension.handlers.get("session_shutdown") ?? [])
    await h({ type: "session_shutdown" }, ctx);
  await dictionary.close();
  assert.ok(
    messages.some((m) => m.includes("unsaved")),
    messages.join("; "),
  );
});
