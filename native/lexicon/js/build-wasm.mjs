// Builds the import-free WebAssembly module with the bundled prior.
// Size-optimized profile overrides are passed on the command line so the
// workspace's native release profile stays unchanged.
//
// Usage: node native/lexicon/js/build-wasm.mjs
// Output: native/target/wasm32-unknown-unknown/release/ghost_lexicon.wasm
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const workspace = fileURLToPath(new URL("../../", import.meta.url));
const profile = ['opt-level="s"', "lto=true", "codegen-units=1", 'panic="abort"', "strip=true"];
execFileSync(
  "cargo",
  [
    "build", "-p", "ghost-lexicon", "--lib", "--release",
    "--target", "wasm32-unknown-unknown", "--features", "embedded-model",
    ...profile.flatMap((p) => ["--config", `profile.release.${p}`]),
  ],
  { cwd: workspace, stdio: "inherit" },
);
const out = new URL("../../target/wasm32-unknown-unknown/release/ghost_lexicon.wasm", import.meta.url);
const bytes = readFileSync(out);
const imports = WebAssembly.Module.imports(new WebAssembly.Module(bytes));
if (imports.length) throw new Error(`wasm module has imports: ${JSON.stringify(imports)}`);
console.log(`${fileURLToPath(out)}: ${bytes.length} bytes, 0 imports`);
