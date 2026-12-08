// Extracts prompts the person typed themselves from local Claude Code and Pi
// session logs, for offline evaluation and personal language-model training.
// Output: JSONL rows {ts, source, project, text}, sorted by time. The output
// holds private text: write it outside any repository.
//
// Agents also write into these logs (subagent briefs, handoffs, relayed peer
// messages, harness notices, prompts fanned out to many sessions at once), and
// training on them would teach the model agent prose instead of the person's.
// Every rule below drops a class of agent-written text; when a rule cannot tell
// the two apart it errs toward dropping.
//
// Usage: node scripts/extract-history.mjs <out.jsonl> [claudeProjectsDir] [piSessionsDir]
import { readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join, relative, sep } from "node:path";

const [out, claudeDir = join(homedir(), ".claude", "projects"), piDir = join(homedir(), ".pi", "agent", "sessions")] =
  process.argv.slice(2);
if (!out) {
  console.error("usage: extract-history.mjs <out.jsonl> [claudeProjectsDir] [piSessionsDir]");
  process.exit(2);
}

// Text that a harness, plugin or another agent injected into a user turn.
const INJECTED = [
  /^\s*</, // <command-name>, <local-command-stdout>, <task-notification>, <hcom>, ...
  /^The [\w-]+ plugin sent a message/,
  /^\[Request interrupted/,
  /^\[SYSTEM NOTIFICATION/,
  /^Caveat:/,
  /^This session is being continued/,
  /^Another Claude session sent a message/,
  /^The coordinator sent a message/,
  /^Your claude\.ai usage limit has reset/,
  /^Inspect subagent updates above\./,
  /^Subagent updates above\./,
  /^User instruction \(relayed\)/,
  /^Base directory for this skill:/,
  /^Mid-run steering from/,
  /^Diagnostic only:/,
  /^You are (a|an) ([\w-]+ ){0,3}agent\b/,
];

// First prompts that mark a whole Pi session as launched by an agent or a test
// harness rather than opened by the person.
const AGENT_SESSION_OPENERS = [
  /^You are (a|an) ([\w-]+ ){0,3}agent\b/,
  /^Task:/,
  /^# Parent C/,
  /^Reply with OK only\.?$/,
  /^Call intercom_/,
  /^Use the intercom tool/,
];

const SUBAGENT_BRIEF = /^Task: You are (reviving|a delegated subagent)/;

// Leading attachment blocks Pi expands from `@file` and `/skill:` before the typed text.
const ATTACHMENT = /^\s*<(file|skill)\b[^>]*>[\s\S]*?<\/\1>\s*/;

function textOf(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content))
    return content
      .filter((b) => b && b.type === "text" && typeof b.text === "string")
      .map((b) => b.text)
      .join("\n");
  return "";
}

function* jsonlFiles(dir) {
  let entries;
  try {
    entries = readdirSync(dir);
  } catch {
    return;
  }
  for (const name of entries) {
    const path = join(dir, name);
    let st;
    try {
      st = statSync(path);
    } catch {
      continue;
    }
    if (st.isDirectory()) yield* jsonlFiles(path);
    else if (name.endsWith(".jsonl")) yield path;
  }
}

function records(path) {
  const rows = [];
  for (const line of readFileSync(path, "utf8").split("\n")) {
    if (!line) continue;
    try {
      rows.push(JSON.parse(line));
    } catch {}
  }
  return rows;
}

const stats = {};
const drop = (rule) => (stats[rule] = (stats[rule] ?? 0) + 1);

const candidates = [];
function add(ts, source, project, session, raw) {
  let text = raw.replace(/\r\n/g, "\n");
  while (ATTACHMENT.test(text)) text = text.replace(ATTACHMENT, "");
  text = text.trim();
  if (!text) return drop("empty");
  if (text.length > 20_000) return drop("too long");
  if (INJECTED.some((re) => re.test(text))) return drop("injected text");
  candidates.push({ ts, source, project, session, text });
}

// Claude Code: only rows the engine stamps as typed (or queued while busy) by the
// person. Rows from older builds carry no origin; keep those only when they are
// not meta rows. Subagent transcripts live under <session>/subagents/.
for (const file of jsonlFiles(claudeDir)) {
  const parts = relative(claudeDir, file).split(sep);
  const project = parts[0];
  if (parts.includes("subagents")) {
    drop("claude subagent file");
    continue;
  }
  for (const o of records(file)) {
    if (o.type !== "user") continue;
    const content = o.message?.content;
    if (Array.isArray(content) && content.some((b) => b?.type === "tool_result")) continue;
    if (o.isSidechain || o.isMeta || o.pluginPrompt || o.isCompactSummary) {
      drop("claude meta/sidechain/plugin");
      continue;
    }
    const kind = o.origin?.kind;
    const typed =
      (kind === "human" && (o.promptSource === "typed" || o.promptSource === "queued" || o.promptSource == null)) ||
      (kind == null && o.promptSource == null);
    if (!typed) {
      drop(`claude origin ${kind ?? "-"}/${o.promptSource ?? "-"}`);
      continue;
    }
    add(o.timestamp, "claude", project, file, textOf(content));
  }
}

// Pi: interactive sessions are the files directly under a project directory, plus
// /fork copies under <session>/forks/. Deeper files (run-N/session.jsonl,
// subagent-artifacts) are subagent runs.
for (const file of jsonlFiles(piDir)) {
  const parts = relative(piDir, file).split(sep);
  const project = parts[0];
  const isFork = parts.length === 4 && parts[2] === "forks";
  if (parts.length !== 2 && !isFork) {
    drop("pi nested subagent file");
    continue;
  }
  const rows = records(file);
  const header = rows[0];
  if (header?.type !== "session") {
    drop("pi non-session file");
    continue;
  }
  // A parented session that copied no history from its parent was spawned
  // by an agent (subagent or handoff); a /fork copies the parent's turns.
  const copied = rows.some((o) => o.type === "message" && o.timestamp < header.timestamp);
  if (header.parentSession && !copied) {
    drop("pi spawned child session");
    continue;
  }
  if (rows.some((o) => o.customType === "pi-sessions.handoff-bootstrap")) {
    drop("pi handoff session");
    continue;
  }
  const users = rows.filter((o) => o.type === "message" && o.message?.role === "user");
  const opened = users.length && AGENT_SESSION_OPENERS.some((re) => re.test(textOf(users[0].message.content).trim()));
  // Revived and forked subagents receive their brief as a later user turn.
  const subagent = users.some((o) => SUBAGENT_BRIEF.test(textOf(o.message.content).trim()));
  if (opened || subagent) {
    drop("pi agent-opened session");
    continue;
  }
  for (const o of users) {
    if (o.timestamp < header.timestamp) continue; // copied from the parent; counted there
    add(o.timestamp, "pi", project, file, textOf(o.message.content));
  }
}

// Prompts an agent fans out to several sessions within minutes share a template
// that differs only in ids, urls and numbers.
const FAN_OUT_WINDOW_MS = 30 * 60_000;
const FAN_OUT_SESSIONS = 3;
const template = (text) =>
  text
    .replace(/https?:\/\/\S+/g, "U")
    .replace(/\b(?=\w*\d)\w{3,}\b/g, "N")
    .replace(/\s+/g, " ")
    .slice(0, 60);
const fanOut = new Set();
{
  const byTemplate = new Map();
  for (const c of candidates) {
    if (c.text.length < 80) continue;
    const key = template(c.text);
    const list = byTemplate.get(key) ?? [];
    list.push(c);
    byTemplate.set(key, list);
  }
  for (const list of byTemplate.values()) {
    if (list.length < FAN_OUT_SESSIONS) continue;
    list.sort((a, b) => Date.parse(a.ts) - Date.parse(b.ts));
    for (let i = 0; i < list.length; i++) {
      const near = list.filter((c) => Math.abs(Date.parse(c.ts) - Date.parse(list[i].ts)) <= FAN_OUT_WINDOW_MS);
      if (new Set(near.map((c) => c.session)).size >= FAN_OUT_SESSIONS) fanOut.add(list[i]);
    }
  }
}

const rows = [];
const seen = new Set();
for (const c of candidates) {
  if (fanOut.has(c)) {
    drop("fan-out template");
    continue;
  }
  // Identical long prompts are re-sent or relayed, not retyped.
  const key = c.text.length >= 40 ? c.text : `${c.ts}\0${c.text}`;
  if (seen.has(key)) {
    drop("duplicate");
    continue;
  }
  seen.add(key);
  rows.push({ ts: c.ts, source: c.source, project: c.project, text: c.text });
}

rows.sort((a, b) => String(a.ts).localeCompare(String(b.ts)));
writeFileSync(out, rows.map((r) => JSON.stringify(r)).join("\n") + "\n");
const by = rows.reduce((m, r) => ((m[r.source] = (m[r.source] ?? 0) + 1), m), {});
console.log(`wrote ${rows.length} prompts`, by);
console.log("dropped", stats);
