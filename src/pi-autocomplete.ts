import {
  VERSION,
  type ExtensionAPI,
  type ExtensionContext,
} from "@earendil-works/pi-coding-agent";
import {
  GhostTextEditor,
  attachGhost,
  canHostGhost,
} from "./editor/ghost-text-editor.ts";
import { GhostController } from "./completion/controller.ts";
import { LazyPredictor } from "./runtime.ts";
import { HybridPredictor } from "./completion/hybrid-predictor.ts";
import { manageDictionary } from "./dictionary/menu.ts";
import { PersonalDictionaryStore } from "./dictionary/store.ts";
import { LexiconTier } from "./lexicon/tier.ts";
import { ensureWeights } from "./model/weights.ts";
import { loadPredictor, assertNativeAvailable } from "./native/load.ts";
import {
  cacheRoot,
  stateDirectory,
  personalDictionaryPath,
  lexiconStatePath,
} from "./paths.ts";
import type { Predictor } from "./completion/types.ts";
import type { PredictorOptions } from "./native/types.ts";
import type { WeightsOptions } from "./model/weights.ts";

type EditorFactory = Parameters<
  ExtensionContext["ui"]["setEditorComponent"]
>[0];
const commandName = "autocomplete";
// Lets a later session find the editor this extension wrapped instead of wrapping its own
// ghost factory a second time.
const wrappedFactory = new WeakMap<object, EditorFactory>();
const autocompleteActions = [
  ["status", "Show completion and learning status"],
  ["on", "Enable autocomplete"],
  ["off", "Disable autocomplete"],
  ["retry", "Retry predictor initialization"],
  ["learning on", "Enable personal vocabulary learning"],
  ["learning off", "Disable personal vocabulary learning"],
  ["dictionary", "Open the personal dictionary"],
  ["dictionary on", "Enable dictionary suggestions"],
  ["dictionary off", "Disable dictionary suggestions"],
  ["dictionary clear", "Clear the personal dictionary and its usage history"],
  ["model on", "Enable local model suggestions"],
  ["model off", "Disable local model suggestions"],
] as const;

const normalizeAction = (args: string) =>
  args.trimStart().replace(/\s+/g, " ").toLowerCase();

const isAutocompleteArgument = (lines: string[], line: number, column: number) =>
  line === 0 &&
  lines[0]?.slice(0, column).trimStart().startsWith(`/${commandName} `);

export interface GhostServices {
  prepare(options: WeightsOptions): Promise<string>;
  load(options: PredictorOptions): Predictor;
  checkNative(): void;
  createDictionary?(
    onDiagnostic: (message: string) => void,
  ): PersonalDictionaryStore;
  /** Tier 1 beside `dictionary`; undefined runs on the JS dictionary alone. */
  createLexicon?(
    dictionary: PersonalDictionaryStore,
    onDiagnostic: (message: string) => void,
  ): LexiconTier | undefined;
}
export default function ghostAutocomplete(
  pi: ExtensionAPI,
  services: GhostServices = {
    prepare: ensureWeights,
    load: loadPredictor,
    checkNative: assertNativeAvailable,
  },
): void {
  // Pi resolves host peers without checking their declared version range.
  if (!/^1\.[3-7]\.\d+(?:\+[\w.-]+)?$/.test(VERSION)) {
    throw new Error(
      `pi-autocomplete supports Pi 1.3 through 1.7 (found ${VERSION}). Install a supported Pi version or update pi-autocomplete.`,
    );
  }
  let enabled = true;
  const sources = { dictionary: true, model: true };
  let learningEnabled = false;
  let learningPreference: Promise<void> | undefined;
  let dictionary: PersonalDictionaryStore | undefined;
  let runtime: HybridPredictor | undefined;
  let controller: GhostController | undefined;
  let factory: EditorFactory;
  let previous: EditorFactory;
  let context: ExtensionContext | undefined;
  let status = "waiting for prose";
  let ownership:
    | {
        active: boolean;
        factory: EditorFactory;
        timer?: ReturnType<typeof setInterval>;
      }
    | undefined;
  const observed = new WeakSet<object>();
  function openDictionary(diagnostic: (message: string) => void) {
    return (
      services.createDictionary?.(diagnostic) ??
      new PersonalDictionaryStore(personalDictionaryPath(), {
        onDiagnostic: diagnostic,
      })
    );
  }
  function openLexicon(
    store: PersonalDictionaryStore,
    diagnostic: (message: string) => void,
  ) {
    if (services.createLexicon) return services.createLexicon(store, diagnostic);
    return new LexiconTier(lexiconStatePath(store.filePath), {
      legacy: () => store.readPersonalDictionary(),
      onDiagnostic: diagnostic,
    });
  }
  function dictionaryFor(ctx: ExtensionContext) {
    return dictionary ?? openDictionary((m) => ctx.ui.notify(m, "warning"));
  }
  function loadLearningPreference(ctx: ExtensionContext): Promise<void> {
    return (learningPreference ??= dictionaryFor(ctx)
      .readLearningPreference()
      .then((value) => {
        learningEnabled = value;
      })
      .catch((error) => {
        ctx.ui.notify(
          `Ghost learning is off because its preference could not be read: ${String(error)}`,
          "warning",
        );
      }));
  }
  async function stop(ctx: ExtensionContext): Promise<void> {
    if (ownership) {
      ownership.active = false;
      if (ownership.timer) clearInterval(ownership.timer);
      ownership = undefined;
    }
    controller?.dispose();
    controller = undefined;
    if (factory && ctx.ui.getEditorComponent() === factory)
      ctx.ui.setEditorComponent(previous);
    factory = undefined;
    previous = undefined;
    if (ctx.mode === "tui") ctx.ui.setStatus("ghost", undefined);
    const old = runtime;
    runtime = undefined;
    dictionary = undefined;
    if (old) {
      let timer: ReturnType<typeof setTimeout> | undefined;
      try {
        await Promise.race([
          old.close(),
          new Promise<void>((resolve) => {
            timer = setTimeout(() => {
              if (context === ctx && !ownership)
                ctx.ui.notify(
                  "Ghost worker is still closing in the background",
                  "warning",
                );
              resolve();
            }, 1500);
          }),
        ]);
      } catch (error) {
        if (context === ctx && !ownership)
          ctx.ui.notify(`Ghost close failed: ${String(error)}`, "warning");
      } finally {
        if (timer) clearTimeout(timer);
      }
    }
  }
  async function start(ctx: ExtensionContext): Promise<void> {
    if (ctx.mode !== "tui" || !enabled) return;
    let reported = false;
    let repaint = () => {};
    const lease: {
      active: boolean;
      factory: EditorFactory;
      timer?: ReturnType<typeof setInterval>;
    } = { active: true, factory: undefined };
    ownership = lease;
    const owns = () =>
      lease.active && ctx.ui.getEditorComponent() === lease.factory;
    const retire = () => {
      if (ownership === lease && lease.active) void stop(ctx);
    };
    const assertOwned = () => {
      if (!owns()) {
        retire();
        throw new Error("Ghost editor replaced");
      }
    };
    const fail = (error: unknown) => {
      if (!owns()) {
        retire();
        return;
      }
      status = `unavailable: ${error instanceof Error ? error.message : String(error)}`;
      if (!reported) {
        reported = true;
        ctx.ui.notify(`${status}. Use /${commandName} retry.`, "warning");
      }
    };
    const model = new LazyPredictor(
      stateDirectory(ctx.sessionManager.getSessionId()),
      {
        async prepare(signal) {
          assertOwned();
          services.checkNative();
          status = "preparing model";
          const model = await services.prepare({
            cacheRoot: cacheRoot(),
            signal,
            onProgress() {
              if (!owns()) retire();
            },
          });
          signal.throwIfAborted();
          assertOwned();
          return model;
        },
        load: services.load,
        canComplete: () => sources.model,
        onReady() {
          assertOwned();
          status = "ready";
        },
      },
    );
    const diagnostic = (message: string) => {
      // Persistence can finish after the model's UI timeout or after a new lease.
      // Deliver data-loss warnings to the current UI; gate stale startup messages.
      if (message.includes("unsaved"))
        (context ?? ctx).ui.notify(`${message}. Use /${commandName} retry.`, "warning");
      else if (owns())
        ctx.ui.notify(`${message}. Use /${commandName} retry.`, "warning");
    };
    dictionary = openDictionary(diagnostic);
    runtime = new HybridPredictor(
      model,
      dictionary,
      diagnostic,
      () => learningEnabled,
      sources,
      openLexicon(dictionary, diagnostic),
    );
    controller = new GhostController(
      runtime,
      () => {
        if (owns()) repaint();
        else retire();
      },
      fail,
    );
    const owned = controller;
    previous = ctx.ui.getEditorComponent();
    const base =
      previous && wrappedFactory.has(previous)
        ? wrappedFactory.get(previous)
        : previous;
    let incompatible = false;
    factory = (tui, theme, keys) => {
      repaint = () => tui.requestRender();
      const session = ctx.sessionManager.getSessionId();
      if (!base)
        return new GhostTextEditor(tui, theme, keys, undefined, owned, session);
      const editor = base(tui, theme, keys);
      if (!canHostGhost(editor)) {
        incompatible = true;
        return editor;
      }
      attachGhost(editor, {
        keys,
        controller: owned,
        session,
        requestRender: repaint,
      });
      return editor;
    };
    wrappedFactory.set(factory, base);
    lease.factory = factory;
    status = "waiting for prose";
    ctx.ui.setEditorComponent(factory);
    if (incompatible) {
      ctx.ui.notify(
        "Ghost text is off: the editor installed by another extension does not support it",
        "warning",
      );
      await stop(ctx);
      return;
    }
    // Pi has no custom-editor disposal hook. Detect replacement without owning callbacks.
    lease.timer = setInterval(() => {
      if (!owns()) retire();
    }, 250);
    lease.timer.unref();
    // Prepare in the background as soon as this session owns the editor.
    void runtime.ready().catch(fail);
    void dictionary
      .load()
      .then(() => {
        if (owns()) owned.refresh();
      })
      .catch(() => {});
    await loadLearningPreference(ctx);
  }
  pi.on("session_start", async (_event, ctx) => {
    ctx.ui.addAutocompleteProvider?.((provider) => ({
      triggerCharacters: provider.triggerCharacters,
      shouldTriggerFileCompletion: (lines, line, column) =>
        isAutocompleteArgument(lines, line, column) ||
        (provider.shouldTriggerFileCompletion?.(lines, line, column) ?? true),
      getSuggestions: (lines, line, column, options) =>
        provider.getSuggestions(
          lines,
          line,
          column,
          options.force && isAutocompleteArgument(lines, line, column)
            ? { ...options, force: false }
            : options,
        ),
      applyCompletion: provider.applyCompletion.bind(provider),
    }));
    if (context) await stop(context);
    context = ctx;
    await start(ctx);
  });
  pi.on("session_shutdown", async (_event, ctx) => {
    await stop(ctx);
    context = undefined;
  });
  pi.on("input", async (event, ctx) => {
    if (ownership && ctx.ui.getEditorComponent() !== ownership.factory)
      await stop(ctx);
    if (
      ctx.mode === "tui" &&
      enabled &&
      event.source === "interactive" &&
      !observed.has(event)
    ) {
      observed.add(event);
      controller?.reset();
      try {
        await runtime?.observe([event.text]);
      } catch (error) {
        ctx.ui.notify(`Ghost observation failed: ${String(error)}`, "warning");
      }
    }
    return { action: "continue" };
  });
  const autocompleteCommand: Parameters<ExtensionAPI["registerCommand"]>[1] = {
    description: "Manage autocomplete and the personal dictionary",
    getArgumentCompletions(prefix) {
      const query = normalizeAction(prefix);
      const matches = autocompleteActions
        .filter(([action]) => action.startsWith(query))
        .map(([value, description]) => ({ value, label: value, description }));
      return matches.length ? matches : null;
    },
    handler: async (args, ctx) => {
      const action = normalizeAction(args).trimEnd() || "status";
      if (action === "status") {
        await loadLearningPreference(ctx);
        const modelStatus =
          runtime?.modelStatus === "loading" ? status : runtime?.modelStatus;
        const dictionary = sources.dictionary
          ? `on (${runtime?.dictionaryStatus ?? "inactive"})`
          : "off";
        const model = sources.model ? `on (${modelStatus ?? "inactive"})` : "off";
        ctx.ui.notify(
          `Ghost: ${enabled && runtime ? "on" : "off"}; dictionary ${dictionary}; model ${model}; learning ${learningEnabled ? "on" : "off"}`,
          "info",
        );
        return;
      }
      const sourceAction = /^(dictionary|model) (on|off)$/.exec(action);
      if (sourceAction) {
        const source = sourceAction[1] === "model" ? "model" : "dictionary";
        const next = sourceAction[2] === "on";
        if (sources[source] !== next) {
          sources[source] = next;
          controller?.reset();
          controller?.refresh();
        }
        ctx.ui.notify(`Ghost ${source} suggestions ${sourceAction[2]}`, "info");
        return;
      }
      if (action === "learning on" || action === "learning off") {
        const next = action === "learning on";
        learningPreference = loadLearningPreference(ctx).then(async () => {
          if (!next) learningEnabled = false;
          try {
            await dictionaryFor(ctx).setLearningPreference(next);
            learningEnabled = next;
            ctx.ui.notify(`Ghost learning ${next ? "on" : "off"}`, "info");
          } catch (error) {
            ctx.ui.notify(
              `Ghost could not save the learning preference. Learning is ${learningEnabled ? "on" : "off"} in this Pi instance. ${String(error)}`,
              "warning",
            );
          }
        });
        await learningPreference;
        return;
      }
      if (action === "dictionary") {
        if (ctx.mode !== "tui") {
          ctx.ui.notify("The personal dictionary menu requires interactive Pi", "warning");
          return;
        }
        await loadLearningPreference(ctx);
        const active = dictionary;
        const store = active ?? dictionaryFor(ctx);
        try {
          await manageDictionary(ctx, store, learningEnabled, () => {
            controller?.reset();
            controller?.refresh();
          });
        } catch (error) {
          ctx.ui.notify(
            `Ghost dictionary menu failed: ${String(error)}`,
            "warning",
          );
        } finally {
          if (!active) await store.close();
        }
        return;
      }
      if (action === "dictionary clear") {
        try {
          if (runtime) await runtime.clearDictionary();
          else {
            const dictionary = dictionaryFor(ctx);
            const lexicon = openLexicon(dictionary, (m) =>
              ctx.ui.notify(m, "warning"),
            );
            try {
              await Promise.all([dictionary.clear(), lexicon?.clear()]);
            } finally {
              await Promise.all([dictionary.close(), lexicon?.close()]);
            }
          }
          controller?.reset();
          controller?.refresh();
          ctx.ui.notify("Ghost personal dictionary cleared", "info");
        } catch (error) {
          ctx.ui.notify(
            `Ghost dictionary clear failed: ${String(error)}`,
            "warning",
          );
        }
        return;
      }
      if (!["on", "off", "retry"].includes(action)) {
        ctx.ui.notify(
          `Usage: /${commandName} ${autocompleteActions.map(([name]) => name).join(" | ")}`,
          "warning",
        );
        return;
      }
      await stop(ctx);
      enabled = action !== "off";
      context = ctx;
      if (enabled) await start(ctx);
    },
  };
  pi.registerCommand(commandName, autocompleteCommand);
  for (const [action, description] of autocompleteActions) {
    const name = `${commandName}-${action.replaceAll(" ", "-")}`;
    pi.registerCommand(name, {
      description,
      async handler(args, ctx) {
        if (args.trim()) {
          ctx.ui.notify(`Usage: /${name}`, "warning");
          return;
        }
        await autocompleteCommand.handler(action, ctx);
      },
    });
  }
}
