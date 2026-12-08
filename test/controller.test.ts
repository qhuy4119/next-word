import assert from "node:assert/strict";
import { test } from "node:test";
import { GhostController } from "../src/completion/controller.ts";
import type {
  Predictor,
  Suggestion,
  Snapshot,
} from "../src/completion/types.ts";
// The same text always maps to the same revision, as it does within one editor.
const revisions = new Map<string, number>();
const revision = (text: string) => {
  if (!revisions.has(text)) revisions.set(text, revisions.size + 1);
  return revisions.get(text)!;
};
const snap = (text = "hel", session = "one"): Snapshot => ({
  revision: revision(text),
  line: 0,
  col: text.length,
  session,
});
const tick = () => new Promise((resolve) => setImmediate(resolve));
function setup() {
  const calls: string[] = [];
  const feedback: boolean[] = [];
  const replies: ((result: Suggestion | null) => void)[] = [];
  const backend: Predictor = {
    async ready() {},
    complete(_b, prefix) {
      calls.push(prefix);
      return new Promise((r) => replies.push(r));
    },
    async observe() {},
    async feedback(_b, _p, _s, accepted) {
      feedback.push(accepted);
    },
    async persist() {},
    async close() {},
  };
  let updates = 0;
  const controller = new GhostController(backend, () => updates++);
  return {
    controller,
    backend,
    calls,
    replies,
    feedback,
    updates: () => updates,
  };
}
test("one active plus newest queued, duplicate frames do not duplicate work", async () => {
  const f = setup();
  for (const text of ["he", "hel", "hell", "hell"])
    f.controller.update(snap(text), { before: "", prefix: text });
  assert.deepEqual(f.calls, ["he"]);
  f.replies.shift()!({ suffix: "llo", confidence: 1 });
  await tick();
  assert.deepEqual(f.calls, ["he", "hell"]);
  assert.equal(f.controller.visible(snap("hell")), null);
  f.replies.shift()!({ suffix: "o", confidence: 1 });
  await tick();
  assert.equal(f.controller.visible(snap("hell")), "o");
});
test("Escape tombstone, reset, sessions and dispose reject late results", async () => {
  for (const operation of ["dismiss", "reset", "dispose", "session"]) {
    const f = setup();
    const s = snap();
    f.controller.update(s, { before: "", prefix: "hel" });
    assert.equal(f.replies.length, 1);
    if (operation === "dismiss") f.controller.dismiss(s);
    else if (operation === "session")
      f.controller.update(snap("hel", "two"), undefined);
    else f.controller[operation as "reset" | "dispose"]();
    f.replies.shift()!({ suffix: "lo", confidence: 1 });
    await tick();
    assert.equal(f.controller.visible(s), null, operation);
  }
});
test("unchanged text is rescheduled after reset or switching sessions while ineligible", async () => {
  for (const change of ["reset", "session"]) {
    const f = setup();
    const query = { before: "", prefix: "hel" };
    const previous = snap();
    f.controller.update(previous, query);
    f.controller.update(previous, undefined);
    const current = change === "session" ? snap("hel", "two") : previous;
    if (change === "reset") f.controller.reset();
    else f.controller.update(current, undefined);
    f.controller.update(current, query);
    f.replies.shift()!({ suffix: "wrong", confidence: 1 });
    await tick();
    assert.deepEqual(f.calls, ["hel", "hel"]);
    assert.equal(f.controller.visible(current), null);
    f.replies.shift()!({ suffix: "lo", confidence: 1 });
    await tick();
    assert.equal(f.controller.visible(current), "lo");
  }
});
test("projection and divergence feedback once; reject malformed outputs", async () => {
  const f = setup();
  const s = snap();
  f.controller.update(s, { before: "", prefix: "hel" });
  f.replies.shift()!({ suffix: "lo", confidence: 1 });
  await tick();
  assert.equal(f.controller.visible(s), "lo");
  f.controller.painted(s, "lo");
  f.controller.update(snap("hell"), { before: "", prefix: "hell" });
  assert.equal(f.controller.visible(snap("hell")), "o");
  f.controller.painted(snap("hell"), "o");
  f.controller.update(snap("help"), { before: "", prefix: "help" });
  f.controller.update(snap("help"), { before: "", prefix: "help" });
  assert.deepEqual(f.feedback, [false]);
  for (const suffix of ["", "x y", "\n", "\x1b[31m", "1", "ok\u202e"]) {
    const g = setup();
    g.controller.update(s, { before: "", prefix: "hel" });
    g.replies.shift()!({ suffix, confidence: 1 });
    await tick();
    assert.equal(g.controller.visible(s), null);
  }
});
test("startup failure suspends retries and stale errors cannot touch disposed UI", async () => {
  let calls = 0,
    errors = 0;
  const backend: Predictor = {
    async ready() {},
    async complete() {
      calls++;
      throw new Error("offline");
    },
    async observe() {},
    async feedback() {},
    async persist() {},
    async close() {},
  };
  const controller = new GhostController(
    backend,
    () => {},
    () => {
      errors++;
    },
  );
  controller.update(snap(), { before: "", prefix: "hel" });
  await tick();
  for (const text of ["hel", "hell", "hel"]) {
    controller.update(snap(text), { before: "", prefix: text });
    await tick();
  }
  assert.equal(calls, 1);
  assert.equal(errors, 1);
  let reject: (reason: Error) => void = () => {};
  const late = {
    ...backend,
    complete() {
      return new Promise<null>((_r, j) => {
        reject = j;
      });
    },
  };
  const disposed = new GhostController(
    late,
    () => {},
    () => errors++,
  );
  disposed.update(snap(), { before: "", prefix: "hel" });
  disposed.dispose();
  reject(new Error("late"));
  await tick();
  assert.equal(errors, 1);
});
test("newest snapshot returning to active request clears obsolete queued work", async () => {
  const f = setup();
  for (const text of ["he", "hel", "he"])
    f.controller.update(snap(text), { before: "", prefix: text });
  f.replies.shift()!({ suffix: "llo", confidence: 1 });
  await tick();
  assert.deepEqual(f.calls, ["he"]);
});

test("fast dictionary hit bypasses active LLM and survives late results and Escape", async () => {
  const f = setup();
  // The real controller receives a synchronous local source and a deferred model boundary.
  const predictor = f.backend;
  predictor.fastComplete = (_before, prefix) =>
    prefix === "becau" ? { suffix: "se", confidence: 1 } : undefined;
  f.controller.update(snap("hel"), { before: "", prefix: "hel" });
  f.controller.update(snap("becau"), { before: "", prefix: "becau" });
  assert.equal(f.controller.visible(snap("becau")), "se");
  f.controller.painted(snap("becau"), "se");
  assert.deepEqual(f.calls, ["hel"]);
  f.replies.shift()!({ suffix: "lo", confidence: 1 });
  await tick();
  assert.equal(f.controller.visible(snap("becau")), "se");
  f.controller.dismiss(snap("becau"));
  f.controller.update(snap("becau"), { before: "", prefix: "becau" });
  assert.equal(f.controller.visible(snap("becau")), null);
  assert.deepEqual(f.feedback, [false]);
});

test("projected dictionary suffix disappears when its source no longer supports it", () => {
  const f = setup();
  let available = true;
  f.backend.fastComplete = (_before, prefix) =>
    available && prefix === "hel" ? { suffix: "lo", confidence: 1 } : undefined;
  f.controller.update(snap("hel"), { before: "", prefix: "hel" });
  assert.equal(f.controller.visible(snap("hel")), "lo");
  f.controller.painted(snap("hel"), "lo");
  f.controller.update(snap("hell"), { before: "", prefix: "hell" });
  assert.equal(f.controller.visible(snap("hell")), "o");
  available = false;
  f.controller.update(snap("hell"), { before: "", prefix: "hell" });
  assert.equal(f.controller.visible(snap("hell")), null);
});

test("dictionary ready after an in-flight miss wins for the same snapshot", async () => {
  const f = setup();
  const predictor = f.backend;
  f.controller.update(snap("becau"), { before: "", prefix: "becau" });
  predictor.fastComplete = () => ({ suffix: "se", confidence: 1 });
  f.controller.update(snap("becau"), { before: "", prefix: "becau" });
  assert.equal(f.controller.visible(snap("becau")), "se");
  f.replies.shift()!({ suffix: "wrong", confidence: 1 });
  await tick();
  assert.equal(f.controller.visible(snap("becau")), "se");
  f.controller.painted(snap("becau"), "se");
  f.controller.accepted(snap("becau"));
  f.controller.accepted(snap("becau"));
  assert.deepEqual(f.feedback, [true]);
});

test("fast source cannot bypass suffix validation", () => {
  for (const result of [
    { suffix: "\x1b[31m", confidence: 1 },
    { suffix: "two words", confidence: 1 },
    { suffix: "ok", confidence: NaN },
  ]) {
    const f = setup();
    f.backend.fastComplete = () => result;
    f.controller.update(snap(), { before: "", prefix: "hel" });
    assert.equal(f.controller.visible(snap()), null);
  }
});

test("only painted suggestions count as shown", async () => {
  const f = setup();
  const painted: string[] = [];
  f.backend.painted = (before, prefix, suffix) => {
    painted.push(`${before}|${prefix}|${suffix}`);
  };
  f.controller.update(snap("hel"), { before: "", prefix: "hel" });
  f.replies.shift()!({ suffix: "lo", confidence: 1 });
  await tick();
  assert.equal(f.controller.visible(snap("hel")), "lo");
  f.controller.update(snap("hex"), { before: "", prefix: "hex" });
  assert.deepEqual(f.feedback, []);
  assert.deepEqual(painted, []);

  f.controller.update(snap("hel"), { before: "", prefix: "hel" });
  f.replies.shift()!({ suffix: "lo", confidence: 1 });
  await tick();
  f.controller.painted(snap("hel"), "lo");
  f.controller.painted(snap("hel"), "lo");
  assert.deepEqual(painted, ["|hel|lo"]);
  f.controller.update(snap("hell"), { before: "", prefix: "hell" });
  assert.equal(f.controller.visible(snap("hell")), "o");
  f.controller.painted(snap("hell"), "o");
  assert.deepEqual(painted, ["|hel|lo"]);
  f.controller.update(snap("helm"), { before: "", prefix: "helm" });
  assert.deepEqual(f.feedback, [false]);
});

test("painted reports ignore stale snapshots and dictionary suggestions skip the model", () => {
  const f = setup();
  const painted: string[] = [];
  f.backend.painted = (_before, prefix, suffix) => {
    painted.push(prefix + suffix);
  };
  f.backend.fastComplete = (_before, prefix) =>
    prefix === "becau" ? { suffix: "se", confidence: 1 } : undefined;
  f.controller.update(snap("becau"), { before: "", prefix: "becau" });
  f.controller.painted(snap("becaus"), "se");
  f.controller.painted(snap("becau"), "xx");
  f.controller.update(snap("becax"), { before: "", prefix: "becax" });
  assert.deepEqual(f.feedback, []);
  f.controller.update(snap("becau"), { before: "", prefix: "becau" });
  f.controller.painted(snap("becau"), "se");
  f.controller.accepted(snap("becau"));
  assert.deepEqual(f.feedback, [true]);
  assert.deepEqual(painted, []);
});

function cancellable() {
  const f = setup();
  const generations: (number | undefined)[] = [];
  const cancelled: number[] = [];
  f.backend.complete = (_before, prefix, generation) => {
    f.calls.push(prefix);
    generations.push(generation);
    return new Promise((r) => f.replies.push(r));
  };
  f.backend.cancel = (generation) => {
    cancelled.push(generation);
  };
  return { ...f, generations, cancelled };
}

test("a newer query cancels the stale in-flight request by its own generation", async () => {
  const f = cancellable();
  f.controller.update(snap("he"), { before: "", prefix: "he" });
  f.controller.update(snap("hel"), { before: "", prefix: "hel" });
  f.controller.update(snap("hell"), { before: "", prefix: "hell" });
  assert.deepEqual(f.cancelled, [1]);
  f.replies.shift()!(null);
  await tick();
  assert.deepEqual(f.calls, ["he", "hell"]);
  f.controller.dismiss(snap("hell"));
  assert.deepEqual(f.cancelled, [1, 2]);
  f.replies.shift()!({ suffix: "o", confidence: 1 });
  await tick();
  assert.equal(f.controller.visible(snap("hell")), null);
  f.controller.update(snap("hello"), { before: "", prefix: "hello" });
  assert.deepEqual(f.generations, [1, 2, 3]);
});

test("a cancelled request is not cached and is asked again when its text returns", async () => {
  const f = cancellable();
  f.controller.update(snap("he"), { before: "", prefix: "he" });
  f.controller.update(snap("hel"), { before: "", prefix: "hel" });
  f.controller.update(snap("he"), { before: "", prefix: "he" });
  f.replies.shift()!({ suffix: "wrong", confidence: 1 });
  await tick();
  assert.equal(f.controller.visible(snap("he")), null);
  assert.deepEqual(f.calls, ["he", "he"]);
  f.replies.shift()!({ suffix: "llo", confidence: 1 });
  await tick();
  assert.equal(f.controller.visible(snap("he")), "llo");
  assert.equal(f.updates(), 1);
});

test("leaving the word cancels its in-flight request; same-word repeats do not", () => {
  const f = cancellable();
  f.controller.update(snap("hel"), { before: "", prefix: "hel" });
  f.controller.update(snap("hel"), { before: "", prefix: "hel" });
  assert.deepEqual(f.cancelled, []);
  f.controller.update(snap("hel "), undefined);
  assert.deepEqual(f.cancelled, [1]);
});
