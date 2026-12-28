import { spawnSync } from "node:child_process";
import { copyFileSync, mkdirSync } from "node:fs";
import { resolve } from "node:path";
const result = spawnSync(
  process.env.CARGO || "cargo",
  [
    "build",
    "--manifest-path",
    "native/Cargo.toml",
    "--release",
    "--locked",
    "-p",
    "ghost-native",
    "-p",
    "next-word-sidecar",
  ],
  { stdio: "inherit" },
);
if (result.status !== 0) process.exit(result.status || 1);
mkdirSync("artifacts", { recursive: true });
const name =
  process.platform === "win32"
    ? "ghost_native.dll"
    : process.platform === "darwin"
      ? "libghost_native.dylib"
      : "libghost_native.so";
copyFileSync(
  resolve(process.env.CARGO_TARGET_DIR || "native/target", "release", name),
  "artifacts/ghost-native.node",
);
const sidecar =
  process.platform === "win32" ? "next-word-sidecar.exe" : "next-word-sidecar";
const path = resolve("artifacts", sidecar);
copyFileSync(
  resolve(process.env.CARGO_TARGET_DIR || "native/target", "release", sidecar),
  path,
);
// Validate the actual release executable, not just Cargo's test build.
const payload = Buffer.from(JSON.stringify({ id: 1, op: "health" }));
const header = Buffer.alloc(4);
header.writeUInt32LE(payload.length);
const probe = spawnSync(path, [], {
  input: Buffer.concat([header, payload]),
  timeout: 15000,
});
if (probe.status !== 0)
  throw probe.error ?? new Error(`Sidecar failed: ${probe.stderr}`);
const reply = JSON.parse(probe.stdout.subarray(4).toString());
if (
  !reply.ok ||
  reply.id !== 1 ||
  probe.stdout.readUInt32LE() !== probe.stdout.length - 4
)
  throw new Error("Invalid sidecar health response");
