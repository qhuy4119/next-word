import type { ModelAsset } from "./manifest.ts";
import { MODEL_ASSETS, MODEL_ID } from "./manifest.ts";
import { createHash, randomUUID } from "node:crypto";
import { createReadStream } from "node:fs";
import {
  mkdir,
  open,
  readFile,
  readdir,
  rename,
  rm,
  rmdir,
  unlink,
  stat,
  writeFile,
} from "node:fs/promises";
import { join, basename } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
export interface WeightsOptions {
  cacheRoot: string;
  signal?: AbortSignal;
  onProgress?: (loaded: number, total: number) => void;
}
export async function ensureWeights(options: WeightsOptions): Promise<string> {
  return prepareWeights(options, MODEL_ID, MODEL_ASSETS);
}
async function valid(path: string, asset: ModelAsset): Promise<boolean> {
  try {
    if ((await stat(path)).size !== asset.bytes) return false;
    const hash = createHash("sha256");
    for await (const chunk of createReadStream(path)) hash.update(chunk);
    return hash.digest("hex") === asset.sha256;
  } catch {
    return false;
  }
}
function code(error: unknown): string | undefined {
  return (error as NodeJS.ErrnoException)?.code;
}
function deadOwner(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return false;
  } catch (error) {
    return code(error) === "ESRCH";
  }
}
async function removeRecovery(path: string, owner?: string): Promise<void> {
  if (owner) await rm(join(path, owner), { force: true });
  try {
    // Never remove a successor's owner marker or its nonempty directory.
    await rmdir(path);
  } catch (error) {
    if (!["ENOENT", "ENOTEMPTY", "EEXIST"].includes(code(error) ?? ""))
      throw error;
  }
}
async function tryRecovery(
  path: string,
): Promise<(() => Promise<void>) | undefined> {
  const owner = `${process.pid}-${randomUUID()}`;
  const staging = path + "." + owner;
  await mkdir(staging, { mode: 0o700 });
  try {
    await writeFile(join(staging, owner), "", { mode: 0o600 });
    let legacy = false;
    try {
      legacy = (await stat(path)).isFile();
    } catch (error) {
      if (code(error) !== "ENOENT") throw error;
    }
    // Windows can replace a regular file with a directory during rename.
    if (!legacy) {
      try {
        // Publish a nonempty directory atomically; an existing owner's directory
        // cannot be replaced, even by a waiter inspecting an older dead owner.
        await rename(staging, path);
        return () => removeRecovery(path, owner);
      } catch (error) {
        if (
          !["EEXIST", "ENOTEMPTY", "EPERM", "ENOTDIR", "EISDIR"].includes(
            code(error) ?? "",
          )
        )
          throw error;
      }
    }
    try {
      const info = await stat(path);
      if (info.isFile()) {
        // Legacy guards have no owner metadata; allow the same grace as malformed main locks.
        if (Date.now() - info.mtimeMs > 120_000) {
          try {
            await unlink(path);
          } catch (error) {
            if (!["ENOENT", "EISDIR", "EPERM"].includes(code(error) ?? ""))
              throw error;
          }
        }
      } else if (info.isDirectory()) {
        const entries = await readdir(path);
        const pid =
          entries.length === 1
            ? /^([1-9]\d*)-/.exec(entries[0])?.[1]
            : undefined;
        if (pid && Number.isSafeInteger(Number(pid)) && deadOwner(Number(pid)))
          await removeRecovery(path, entries[0]);
        else if (entries.length === 0 && Date.now() - info.mtimeMs > 120_000)
          await removeRecovery(path);
      }
    } catch (error) {
      // Windows reports delete-pending directories as EPERM during contention.
      if (
        !["ENOENT", "ENOTDIR"].includes(code(error) ?? "") &&
        !(process.platform === "win32" && code(error) === "EPERM")
      )
        throw error;
    }
    return undefined;
  } finally {
    await rm(staging, { recursive: true, force: true });
  }
}
async function acquire(
  path: string,
  signal?: AbortSignal,
): Promise<() => Promise<void>> {
  const deadline = Date.now() + 180_000;
  for (;;) {
    signal?.throwIfAborted();
    try {
      const handle = await open(path, "wx", 0o600);
      try {
        await handle.writeFile(JSON.stringify({ pid: process.pid }));
      } finally {
        await handle.close();
      }
      return async () => {
        await rm(path, { force: true });
      };
    } catch (error) {
      if (process.platform === "win32" && code(error) === "EPERM") {
        // A released lock can remain delete-pending while another waiter has it open.
        if (Date.now() >= deadline) throw error;
        await delay(50, undefined, { signal });
        continue;
      }
      if (code(error) !== "EEXIST") throw error;
    }
    // Serialize stale-owner inspection and removal. Otherwise two waiters can
    // inspect the same dead owner and the second can rename a new live lock.
    const recovery = await tryRecovery(path + ".recovery");
    try {
      if (!recovery) {
        if (Date.now() >= deadline)
          throw new Error(`Model lock recovery timed out: ${path}.recovery`);
        await delay(50, undefined, { signal });
        continue;
      }
      let stale = false;
      const info = await stat(path);
      try {
        const owner = JSON.parse(await readFile(path, "utf8")) as {
          pid: number;
        };
        if (Number.isSafeInteger(owner.pid) && owner.pid > 0) {
          stale = deadOwner(owner.pid);
        }
      } catch {
        stale = Date.now() - info.mtimeMs > 120_000;
      }
      if (stale) {
        // Rename rather than unlink a possibly open lock; Windows failures are safe.
        const abandoned = path + "." + randomUUID();
        await rename(path, abandoned);
        await rm(abandoned, { force: true });
        continue;
      }
    } catch (e) {
      if (code(e) !== "ENOENT") throw e;
    } finally {
      if (recovery) await recovery();
    }
    if (Date.now() >= deadline) throw new Error("Model install lock timed out");
    await delay(50, undefined, { signal });
  }
}
/** Fixed manifest in production; injected manifests support deterministic offline tests. */
export async function prepareWeights(
  options: WeightsOptions,
  id: string,
  assets: readonly ModelAsset[],
): Promise<string> {
  if (
    !/^[a-zA-Z0-9_-]+$/.test(id) ||
    assets.some(
      (a) => basename(a.name) !== a.name || a.name === "." || a.name === "..",
    )
  )
    throw new Error("Invalid model manifest path");
  options.signal?.throwIfAborted();
  await mkdir(options.cacheRoot, { recursive: true, mode: 0o700 });
  const release = await acquire(
    join(options.cacheRoot, id + ".lock"),
    options.signal,
  );
  const destination = join(options.cacheRoot, id);
  let staging: string | undefined;
  try {
    if (
      (
        await Promise.all(
          assets.map((a) => valid(join(destination, a.name), a)),
        )
      ).every(Boolean)
    ) {
      options.signal?.throwIfAborted();
      return destination;
    }
    staging = join(options.cacheRoot, id + ".part-" + randomUUID());
    await mkdir(staging, { mode: 0o700 });
    const total = assets.reduce((sum, a) => sum + a.bytes, 0);
    let loaded = 0;
    for (const asset of assets) {
      const signal = options.signal
        ? AbortSignal.any([options.signal, AbortSignal.timeout(120_000)])
        : AbortSignal.timeout(120_000);
      const response = await fetch(asset.url, { signal });
      if (!response.ok || !response.body)
        throw new Error(
          `Model download HTTP ${response.status}: ${asset.name}`,
        );
      const file = await open(join(staging, asset.name), "wx", 0o600);
      const hash = createHash("sha256");
      let size = 0;
      try {
        for await (const chunk of response.body) {
          size += chunk.length;
          if (size > asset.bytes)
            throw new Error(`Model size mismatch: ${asset.name}`);
          hash.update(chunk);
          await file.writeFile(chunk);
          loaded += chunk.length;
          options.onProgress?.(loaded, total);
        }
        await file.sync();
      } finally {
        await file.close();
      }
      if (size !== asset.bytes)
        throw new Error(`Model size mismatch: ${asset.name}`);
      if (hash.digest("hex") !== asset.sha256)
        throw new Error(`Model SHA-256 mismatch: ${asset.name}`);
    }
    options.signal?.throwIfAborted();
    await writeFile(
      join(staging, "ready.json"),
      JSON.stringify({ id, assets }),
      { mode: 0o600 },
    );
    let previous: string | undefined;
    try {
      await stat(destination);
      previous = destination + ".old-" + randomUUID();
      await rename(destination, previous);
    } catch (e) {
      if (code(e) !== "ENOENT") throw e;
    }
    try {
      await rename(staging, destination);
      staging = undefined;
    } catch (e) {
      if (previous) await rename(previous, destination);
      throw e;
    }
    if (previous)
      await rm(previous, { recursive: true, force: true }).catch(() => {});
    return destination;
  } finally {
    if (staging) await rm(staging, { recursive: true, force: true });
    await release();
  }
}
