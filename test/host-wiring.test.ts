import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  Container,
  ProcessTerminal,
  TuiMainScreen,
  setKeybindings,
} from "@earendil-works/pi-tui";
import {
  CustomEditor,
  type ExtensionContext,
} from "@earendil-works/pi-coding-agent";
import { KeybindingsManager } from "../node_modules/@earendil-works/pi-coding-agent/dist/core/keybindings.js";
import { InteractiveMode } from "../node_modules/@earendil-works/pi-coding-agent/dist/modes/interactive/interactive-mode.js";
import {
  initTheme,
  getEditorTheme,
} from "../node_modules/@earendil-works/pi-coding-agent/dist/modes/interactive/theme/theme.js";
import {
  loadExtensions,
  loadExtensionFromFactory,
  createExtensionRuntime,
} from "../node_modules/@earendil-works/pi-coding-agent/dist/core/extensions/loader.js";
import { createEventBus } from "@earendil-works/pi-coding-agent";
import ghostAutocomplete from "../src/pi-autocomplete.ts";
import type { Predictor } from "../src/completion/types.ts";
import { GhostTextEditor } from "../src/editor/ghost-text-editor.ts";
import { PersonalDictionaryStore } from "../src/dictionary/store.ts";
import { LexiconTier } from "../src/lexicon/tier.ts";
import { fileURLToPath } from "node:url";

let stateDir: string;
const originalStateDir = process.env.PI_GHOST_STATE_DIR;
before(async () => {
  stateDir = await mkdtemp(join(tmpdir(), "ghost-host-wiring-"));
  process.env.PI_GHOST_STATE_DIR = stateDir;
});
after(async () => {
  if (originalStateDir === undefined) delete process.env.PI_GHOST_STATE_DIR;
  else process.env.PI_GHOST_STATE_DIR = originalStateDir;
  await rm(stateDir, { recursive: true, force: true });
});

for (const outcome of ["ready", "failure"] as const) {
  test(`session startup prepares the model without input and reports ${outcome}`, async () => {
    let finish!: (dir: string) => void;
    let reject!: (error: Error) => void;
    let preparations = 0;
    let completions = 0;
    let closed = 0;
    const engine: Predictor = {
      async ready() {},
      async complete() {
        completions++;
        return null;
      },
      async observe() {},
      async feedback() {},
      async persist() {},
      async close() {
        closed++;
      },
    };
    const extension = await loadExtensionFromFactory(
      (pi) =>
        ghostAutocomplete(pi, {
          checkNative() {},
          prepare() {
            preparations++;
            return new Promise<string>((resolve, fail) => {
              finish = resolve;
              reject = fail;
            });
          },
          load() {
            return engine;
          },
        }),
      process.cwd(),
      createEventBus(),
      createExtensionRuntime(),
    );
    let factory: Parameters<ExtensionContext["ui"]["setEditorComponent"]>[0];
    const footerStatuses: string[] = [];
    const notifications: string[] = [];
    const ctx = {
      mode: "tui",
      ui: {
        getEditorComponent() {
          return factory;
        },
        setEditorComponent(value: typeof factory) {
          factory = value;
        },
        setStatus(_key: string, value: string | undefined) {
          if (value) footerStatuses.push(value);
        },
        notify(message: string) {
          notifications.push(message);
        },
      },
      sessionManager: {
        getSessionId() {
          return "startup";
        },
      },
    } as unknown as ExtensionContext;
    const emit = async (name: string) => {
      for (const handler of extension.handlers.get(name) ?? [])
        await handler({ type: name }, ctx);
    };
    try {
      // The startup handler must return while model preparation is still pending.
      await emit("session_start");
      assert.ok(factory);
      assert.equal(preparations, 1);
      assert.deepEqual(footerStatuses, []);
      await extension.commands.get("autocomplete")!.handler("status", ctx as never);
      assert.match(
        notifications.pop()!,
        /^Ghost: on; dictionary on \((loading|ready)[^)]*\); model on \(preparing model\); learning on$/,
      );
      if (outcome === "ready") finish("model");
      else reject(new Error("offline"));
      await new Promise((resolve) => setImmediate(resolve));
      assert.deepEqual(footerStatuses, []);
      assert.equal(completions, 0);
      assert.equal(notifications.length, outcome === "ready" ? 0 : 1);
      if (outcome === "failure")
        assert.match(notifications[0], /offline.*\/autocomplete retry/);
      await extension.commands.get("autocomplete")!.handler("status", ctx as never);
      assert.match(
        notifications.pop()!,
        outcome === "ready"
          ? /^Ghost: on; dictionary on \((loading|ready)[^)]*\); model on \(ready\); learning on$/
          : /^Ghost: on; dictionary on \((loading|ready)[^)]*\); model on \(unavailable: offline\); learning on$/,
      );
    } finally {
      finish?.("model");
      await emit("session_shutdown");
    }
    assert.equal(closed, outcome === "ready" ? 1 : 0);
  });
}

test("actual Pi factory wiring preserves host callbacks and delegated actions", () => {
  initTheme("dark", false);
  const keys = new KeybindingsManager();
  setKeybindings(keys);
  const terminal = new ProcessTerminal();
  terminal.write = () => {};
  const ui = new TuiMainScreen(terminal);
  ui.requestRender = () => {};
  const original = new CustomEditor(ui, getEditorTheme(), keys);
  original.setText("hel");
  let submitted = "";
  let changes = 0;
  let escapes = 0;
  original.onSubmit = (text) => {
    submitted = text;
  };
  original.onChange = () => changes++;
  original.onEscape = () => escapes++;
  const host = {
    editor: original,
    defaultEditor: original,
    keybindings: keys,
    ui,
    editorContainer: new Container(),
    extensionDialogs: [],
    disposeActiveSelector() {},
  };
  const method = (
    InteractiveMode.prototype as unknown as {
      setCustomEditorComponent: (
        factory: Parameters<ExtensionContext["ui"]["setEditorComponent"]>[0],
      ) => void;
    }
  ).setCustomEditorComponent;
  const controller = {
    update() {},
    visible() {
      return "lo";
    },
    painted() {},
    dismiss() {},
    accepted() {},
  };
  method.call(
    host,
    (tui, theme, bindings) =>
      new GhostTextEditor(tui, theme, bindings, undefined, controller, "host"),
  );
  assert.ok(host.editor instanceof GhostTextEditor);
  assert.equal(host.editor.onSubmit, original.onSubmit);
  assert.equal(host.editor.onChange, original.onChange);
  host.editor.render(80);
  host.editor.handleInput("\r");
  assert.equal(submitted, "hel");
  assert.ok(changes >= 1);
  method.call(host, undefined);
  assert.equal(host.editor, original);
});
test("host extension loader and registered handlers stay inert in RPC, switch and shut down", async () => {
  const loaded = await loadExtensions(
    [
      fileURLToPath(
        new URL("../src/pi-autocomplete.ts", import.meta.url),
      ),
    ],
    process.cwd(),
  );
  assert.deepEqual(loaded.errors, []);
  const extension = loaded.extensions[0];
  assert.ok(extension.commands.has("autocomplete"));
  assert.equal(extension.commands.has("ghost"), false);
  let factory: Parameters<ExtensionContext["ui"]["setEditorComponent"]>[0];
  let installed = 0;
  const ui = {
    getEditorComponent() {
      return factory;
    },
    setEditorComponent(value: typeof factory) {
      factory = value;
      installed++;
    },
    setStatus() {},
    notify() {},
  };
  const ctx = {
    mode: "rpc",
    ui,
    sessionManager: {
      getSessionId() {
        return "test";
      },
    },
  } as unknown as ExtensionContext;
  const emit = async (name: string, event: unknown) => {
    for (const handler of extension.handlers.get(name) ?? [])
      await handler(event, ctx);
  };
  await emit("session_start", { type: "session_start" });
  assert.equal(installed, 0);
  (ctx as unknown as { mode: string }).mode = "tui";
  await emit("session_start", { type: "session_start" });
  assert.equal(installed, 1);
  assert.ok(factory);
  await emit("input", { type: "input", text: "ignored", source: "rpc" });
  await emit("session_shutdown", { type: "session_shutdown" });
  assert.equal(factory, undefined);
});
test("replacing the custom editor aborts preparation and cannot overwrite replacement status", async () => {
  let prepared = 0;
  let signal: AbortSignal | undefined;
  const engine: Predictor = {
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
        load() {
          return engine;
        },
        prepare(options) {
          prepared++;
          signal = options.signal;
          return new Promise((_r, reject) =>
            options.signal?.addEventListener("abort", () =>
              reject(new Error("aborted")),
            ),
          );
        },
      }),
    process.cwd(),
    createEventBus(),
    createExtensionRuntime(),
  );
  let factory: Parameters<ExtensionContext["ui"]["setEditorComponent"]>[0];
  const notifications: string[] = [];
  const ui = {
    getEditorComponent() {
      return factory;
    },
    setEditorComponent(value: typeof factory) {
      factory = value;
    },
    setStatus() {},
    notify(message: string) {
      notifications.push(message);
    },
  };
  const ctx = {
    mode: "tui",
    ui,
    sessionManager: {
      getSessionId() {
        return "replacement";
      },
    },
  } as unknown as ExtensionContext;
  const emit = async (name: string, event: unknown) => {
    for (const handler of extension.handlers.get(name) ?? [])
      await handler(event, ctx);
  };
  await emit("session_start", { type: "session_start" });
  const terminal = new ProcessTerminal();
  terminal.write = () => {};
  const tui = new TuiMainScreen(terminal);
  tui.requestRender = () => {};
  const keys = new KeybindingsManager();
  setKeybindings(keys);
  const editor = factory!(tui, getEditorTheme(), keys) as GhostTextEditor;
  editor.focused = true;
  editor.setText("hello wor");
  editor.render(80);
  await new Promise((r) => setImmediate(r));
  assert.equal(prepared, 1);
  const replacement: NonNullable<typeof factory> = (t, theme, k) =>
    new CustomEditor(t, theme, k);
  factory = replacement;
  await emit("input", {
    type: "input",
    text: "new editor prompt",
    source: "interactive",
  });
  await new Promise((r) => setTimeout(r, 350));
  assert.equal(signal?.aborted, true);
  assert.equal(factory, replacement);
  assert.deepEqual(notifications, []);
  await emit("session_shutdown", { type: "session_shutdown" });
});

class ModeEditor extends CustomEditor {
  mode = "insert";
  override render(width: number): string[] {
    return [...super.render(width), " MODE "];
  }
}

async function composedHost(
  previous: Parameters<ExtensionContext["ui"]["setEditorComponent"]>[0],
  prepare: () => Promise<string> = async () => "model",
  common: [string, number][] = [],
  loaded: Promise<void> = Promise.resolve(),
  // Undefined pins these hosts to the JS dictionary, the tier used when the lexicon cannot load.
  lexicon: () => LexiconTier | undefined = () => undefined,
) {
  let preparations = 0;
  const engine: Predictor = {
    async ready() {},
    async complete(_before, prefix) {
      return prefix === "zorb" ? { suffix: "ix", confidence: 1 } : null;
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
        prepare() {
          preparations++;
          return prepare();
        },
        load() {
          return engine;
        },
        createDictionary(onDiagnostic) {
          const store = new PersonalDictionaryStore(join(stateDir, "composed.json"), {
            common,
            onDiagnostic,
          });
          const load = store.load.bind(store);
          store.load = () => loaded.then(load);
          return store;
        },
        createLexicon: lexicon,
      }),
    process.cwd(),
    createEventBus(),
    createExtensionRuntime(),
  );
  initTheme("dark", false);
  const keys = new KeybindingsManager();
  setKeybindings(keys);
  const terminal = new ProcessTerminal();
  terminal.write = () => {};
  const tui = new TuiMainScreen(terminal);
  tui.requestRender = () => {};
  let factory = previous;
  let editor: unknown;
  const notifications: string[] = [];
  const ctx = {
    mode: "tui",
    ui: {
      getEditorComponent: () => factory,
      // Pi builds the editor as soon as a factory is installed.
      setEditorComponent(value: typeof factory) {
        factory = value;
        editor = value?.(tui, getEditorTheme(), keys);
      },
      setStatus() {},
      notify(message: string) {
        notifications.push(message);
      },
    },
    sessionManager: { getSessionId: () => "composed" },
  } as unknown as ExtensionContext;
  const emit = async (name: string) => {
    for (const handler of extension.handlers.get(name) ?? [])
      await handler({ type: name }, ctx);
  };
  return {
    emit,
    notifications,
    factory: () => factory,
    editor: () => editor,
    preparations: () => preparations,
  };
}

test("a custom editor installed by another extension keeps its class and gains ghost text", async () => {
  const previous: Parameters<ExtensionContext["ui"]["setEditorComponent"]>[0] = (
    tui,
    theme,
    keys,
  ) => new ModeEditor(tui, theme, keys);
  const host = await composedHost(previous);
  await host.emit("session_start");
  try {
    assert.notEqual(host.factory(), previous);
    const editor = host.editor() as ModeEditor;
    assert.ok(editor instanceof ModeEditor);
    editor.focused = true;
    editor.setText("zorb");
    editor.render(40);
    await new Promise((r) => setTimeout(r, 30));
    const rows = editor.render(40);
    assert.ok(rows.some((row) => row.includes("\x1b[2mix\x1b[22m")));
    assert.equal(rows.at(-1), " MODE ");
    editor.handleInput("\t");
    assert.equal(editor.getText(), "zorbix");
    assert.deepEqual(host.notifications, []);
  } finally {
    await host.emit("session_shutdown");
  }
  assert.equal(host.factory(), previous);
});

test("an editor without the text editing surface is left in place and the user is told", async () => {
  const opaque = {
    focused: false,
    render: () => [""],
    handleInput() {},
    invalidate() {},
  };
  const previous: Parameters<ExtensionContext["ui"]["setEditorComponent"]>[0] = () =>
    opaque as never;
  const host = await composedHost(previous);
  await host.emit("session_start");
  try {
    assert.equal(host.factory(), previous);
    assert.equal(host.editor(), opaque);
    assert.equal(host.preparations(), 0);
    assert.equal(host.notifications.length, 1);
    assert.match(host.notifications[0]!, /does not support/);
  } finally {
    await host.emit("session_shutdown");
  }
});

test("a failed model leaves dictionary ghost text working in the installed editor", async () => {
  let reject!: (error: Error) => void;
  let load!: () => void;
  const host = await composedHost(
    undefined,
    () => new Promise<string>((_resolve, fail) => (reject = fail)),
    [["quokkas", 0.001]],
    new Promise<void>((resolve) => (load = resolve)),
  );
  await host.emit("session_start");
  try {
    const editor = host.editor() as GhostTextEditor;
    assert.ok(editor instanceof GhostTextEditor);
    editor.focused = true;
    // Typed before the dictionary finished loading: the load must reach the idle editor.
    editor.setText("quok");
    assert.ok(!editor.render(40).join("").includes("[2m"));
    load();
    reject(new Error("offline"));
    await new Promise((r) => setTimeout(r, 30));
    assert.equal(host.notifications.length, 1);
    assert.match(host.notifications[0]!, /offline/);
    const rows = editor.render(40);
    assert.ok(rows.some((row) => row.includes("[2mkas[22m")));
    editor.handleInput("	");
    assert.equal(editor.getText(), "quokkas");
  } finally {
    await host.emit("session_shutdown");
  }
  assert.equal(host.factory(), undefined);
});

test("a failed model leaves lexicon ghost text working in the installed editor", async () => {
  let reject!: (error: Error) => void;
  const lexicon = new LexiconTier(join(stateDir, "composed-lexicon.glxs"));
  for (let i = 0; i < 3; i++) lexicon.learn("please deploy the service");
  const host = await composedHost(
    undefined,
    () => new Promise<string>((_resolve, fail) => (reject = fail)),
    [],
    Promise.resolve(),
    () => lexicon,
  );
  await host.emit("session_start");
  try {
    const editor = host.editor() as GhostTextEditor;
    editor.focused = true;
    reject(new Error("offline"));
    await new Promise((r) => setTimeout(r, 30));
    assert.match(host.notifications[0]!, /offline/);
    editor.setText("please dep");
    const rows = editor.render(40);
    assert.ok(rows.some((row) => row.includes("[2mloy[22m")));
    editor.handleInput("	");
    assert.equal(editor.getText(), "please deploy");
  } finally {
    await host.emit("session_shutdown");
  }
});

test("a ghost factory left installed by an earlier session is not wrapped again", async () => {
  const first = await composedHost(undefined);
  await first.emit("session_start");
  const stale = first.factory();
  const second = await composedHost(stale);
  await second.emit("session_start");
  try {
    const editor = second.editor() as GhostTextEditor;
    assert.ok(editor instanceof GhostTextEditor);
    // Every ghost layer reads the lines once per edit.
    let reads = 0;
    const getLines = CustomEditor.prototype.getLines;
    CustomEditor.prototype.getLines = function () {
      reads++;
      return getLines.call(this);
    };
    try {
      editor.setText("one layer");
    } finally {
      CustomEditor.prototype.getLines = getLines;
    }
    assert.equal(reads, 1);
  } finally {
    await second.emit("session_shutdown");
    await first.emit("session_shutdown");
  }
});
