import { getAgentDir } from "@earendil-works/pi-coding-agent";
import { createHash } from "node:crypto";
import { dirname, join } from "node:path";
export function cacheRoot(): string {
  return (
    process.env.PI_GHOST_CACHE_DIR ||
    join(getAgentDir(), "ghost-autocomplete", "models")
  );
}
export function stateDirectory(session: string): string {
  const hash = createHash("sha256").update(session).digest("hex");
  return join(
    process.env.PI_GHOST_STATE_DIR ||
      join(getAgentDir(), "ghost-autocomplete", "sessions"),
    hash,
  );
}
export function personalDictionaryPath(): string {
  return join(
    process.env.PI_GHOST_STATE_DIR || join(getAgentDir(), "ghost-autocomplete"),
    "dictionary",
    "personal-v1.json",
  );
}
/** Tier 1's learned state, beside the personal dictionary it was first imported from. */
export function lexiconStatePath(dictionaryPath: string): string {
  return join(dirname(dictionaryPath), "lexicon-v1.glxs");
}
