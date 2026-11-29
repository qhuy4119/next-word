import { constants } from "node:fs";
import { open, rm } from "node:fs/promises";
import {
  normalizeWord,
  pairKey,
  validWord,
  type DictionaryState,
  type PrefixStats,
  type WordStats,
} from "./lexicon.ts";
import {
  DEFAULT_DICTIONARY_POLICY as limits,
  MAX_DICTIONARY_COUNT,
} from "./ranking.ts";

const maxBackupBytes = 24 * 1024 * 1024;

export function encodeDictionary(state: DictionaryState): string {
  return JSON.stringify({ version: 1, ...state }) + "\n";
}

// Disk loading can recover valid rows from an old file. Explicit management
// operations require valid input so they cannot silently discard data.
export function decodeDictionary(
  text: string,
  now: number,
  invalid: (reason: string) => void,
  strict = false,
): DictionaryState {
  let data: {
    version?: number;
    words?: unknown;
    pairs?: unknown;
    archivedUsage?: DictionaryState["archivedUsage"];
  };
  try {
    data = JSON.parse(text);
  } catch {
    invalid("Dictionary state is malformed");
    return { words: [], pairs: [] };
  }
  if (
    !data ||
    data.version !== 1 ||
    !Array.isArray(data.words) ||
    !Array.isArray(data.pairs)
  ) {
    invalid("Dictionary state version/shape is unsupported");
    return { words: [], pairs: [] };
  }
  const validCount = (n: unknown) =>
    typeof n === "number" &&
    Number.isFinite(n) &&
    n >= 0 &&
    n <= MAX_DICTIONARY_COUNT;
  const validTime = (n: unknown) =>
    typeof n === "number" && Number.isFinite(n) && n >= 0 && n <= now;
  // Older Pi sessions could emit decomposed text when lowercasing a word.
  const stillCanonical = (text: string) =>
    normalizeWord(text) === text.normalize("NFC");
  const wordOK = (w: unknown): w is string =>
    typeof w === "string" && validWord(w) && stillCanonical(w);
  const words = (data.words as WordStats[]).filter(
    (w) =>
      w &&
      wordOK(w.word) &&
      validCount(w.promptCount) &&
      validTime(w.updatedAt),
  );
  const pairs = (data.pairs as PrefixStats[]).filter(
    (p) =>
      p &&
      wordOK(p.word) &&
      typeof p.prefix === "string" &&
      p.prefix.length >= 2 &&
      stillCanonical(p.prefix) &&
      p.word.startsWith(p.prefix) &&
      p.word !== p.prefix &&
      validCount(p.acceptCount) &&
      validTime(p.updatedAt),
  );
  const validUseCount = (n: unknown): n is number =>
    typeof n === "number" && Number.isSafeInteger(n) && n >= 0;
  const archive = data.archivedUsage;
  const validArchive =
    archive &&
    validUseCount(archive.count) &&
    (archive.estimated === undefined || archive.estimated === true);
  if (strict && archive !== undefined && !validArchive)
    invalid("Invalid archived usage");
  if (strict) {
    const wordKeys = new Set(words.map(({ word }) => word));
    if (
      words.length !== data.words.length ||
      pairs.length !== data.pairs.length ||
      words.some(
        ({ useCount, usesEstimated }) =>
          (useCount !== undefined && !validUseCount(useCount)) ||
          (usesEstimated !== undefined &&
            (usesEstimated !== true || !validUseCount(useCount))),
      ) ||
      wordKeys.size !== words.length ||
      new Set(pairs.map(({ prefix, word }) => pairKey(prefix, word))).size !==
        pairs.length ||
      pairs.some(({ word }) => !wordKeys.has(word))
    ) {
      invalid("Invalid word or prefix statistics");
    }
    checkCapacity({ words, pairs });
  }
  return {
    ...(validArchive
      ? {
          archivedUsage: {
            count: archive.count,
            ...(archive.estimated ? { estimated: archive.estimated } : {}),
          },
        }
      : {}),
    words: words.map(
      ({ word, promptCount, updatedAt, useCount, usesEstimated }) => ({
        word,
        promptCount,
        updatedAt,
        ...(validUseCount(useCount)
          ? { useCount, ...(usesEstimated === true ? { usesEstimated } : {}) }
          : {}),
      }),
    ),
    pairs: pairs.map(({ prefix, word, acceptCount, updatedAt }) => ({
      prefix,
      word,
      acceptCount,
      updatedAt,
    })),
  };
}

export function invalidDictionary(reason: string): never {
  throw new Error(`Invalid personal dictionary: ${reason}`);
}

export function checkCapacity({ words, pairs }: DictionaryState): void {
  if (words.length > limits.maxWords || pairs.length > limits.maxPairs)
    throw new Error("Personal dictionary capacity exceeded");
}

export async function readDictionaryBackup(
  path: string,
  now: number,
): Promise<DictionaryState> {
  const file = await open(
    path,
    constants.O_RDONLY | (constants.O_NONBLOCK ?? 0),
  );
  try {
    const info = await file.stat();
    if (!info.isFile() || info.size > maxBackupBytes)
      throw new Error("Select a regular JSON file no larger than 24 MiB");
    const buffer = Buffer.alloc(info.size + 1);
    let length = 0;
    while (length < buffer.length) {
      const { bytesRead } = await file.read(
        buffer,
        length,
        buffer.length - length,
        null,
      );
      if (!bytesRead) break;
      length += bytesRead;
    }
    if (length !== info.size)
      throw new Error("Dictionary backup changed during import");
    return decodeDictionary(
      new TextDecoder("utf-8", { fatal: true }).decode(
        buffer.subarray(0, length),
      ),
      now,
      invalidDictionary,
      true,
    );
  } finally {
    await file.close();
  }
}

export async function writeDictionaryBackup(
  path: string,
  { words, pairs }: DictionaryState,
): Promise<void> {
  const file = await open(path, "wx", 0o600);
  try {
    try {
      await file.writeFile(encodeDictionary({ words, pairs }), "utf8");
    } finally {
      await file.close();
    }
  } catch (error) {
    await rm(path);
    throw error;
  }
}
