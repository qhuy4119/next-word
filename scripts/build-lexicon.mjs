// Builds the tier-1 lexicon as import-free WebAssembly and installs it, its
// general-English prior (with the prior's data notice) and the TypeScript
// wrapper into both front ends: the Claude Code mod and the Pi extension.
//
// The prior ships as its own file instead of inside the module so the code
// (MIT) and the wordfreq-derived data (CC BY-SA 4.0) stay separable.
//
// Usage: node scripts/build-lexicon.mjs [--check]
//   --check: build, then fail if any installed copy differs instead of writing.
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const root = (path) => fileURLToPath(new URL(`../${path}`, import.meta.url));
const check = process.argv.includes("--check");

// Size-optimized overrides on the command line keep the native release profile unchanged.
const profile = ['opt-level="s"', "lto=true", "codegen-units=1", 'panic="abort"', "strip=true"];
execFileSync(
  "cargo",
  [
    "build", "--release", "--target", "wasm32-unknown-unknown", "-p", "ghost-lexicon", "--lib",
    ...profile.flatMap((p) => ["--config", `profile.release.${p}`]),
  ],
  { cwd: root("native"), stdio: "inherit" },
);

const wasm = root("native/target/wasm32-unknown-unknown/release/ghost_lexicon.wasm");
const imports = WebAssembly.Module.imports(new WebAssembly.Module(readFileSync(wasm)));
if (imports.length) throw new Error(`lexicon module has imports: ${JSON.stringify(imports)}`);

const sources = {
  wasm,
  prior: root("native/lexicon/model/common-en.glxm"),
  notice: root("native/lexicon/model/common-en.NOTICE.md"),
  wrapper: root("native/lexicon/js/lexicon.ts"),
};
const targets = [
  { wasm: "claude-code-mod/lexicon/lexicon.wasm", prior: "claude-code-mod/lexicon/common-en.glxm",
    notice: "claude-code-mod/lexicon/common-en.NOTICE.md", wrapper: "claude-code-mod/hooks/lexicon.ts" },
  { wasm: "src/lexicon/lexicon.wasm", prior: "src/lexicon/common-en.glxm",
    notice: "src/lexicon/common-en.NOTICE.md", wrapper: "src/lexicon/lexicon.ts" },
];

const stale = [];
for (const target of targets) {
  for (const [kind, to] of Object.entries(target)) {
    const from = sources[kind];
    if (check) {
      let same = false;
      try {
        same = readFileSync(from).equals(readFileSync(root(to)));
      } catch {}
      if (!same) stale.push(to);
      continue;
    }
    mkdirSync(root(to.slice(0, to.lastIndexOf("/"))), { recursive: true });
    copyFileSync(from, root(to));
  }
}
if (stale.length) {
  console.error(`out of date, run node scripts/build-lexicon.mjs: ${stale.join(", ")}`);
  process.exit(1);
}
console.log(`${check ? "checked" : "installed"} lexicon.wasm (${readFileSync(wasm).length} bytes, 0 imports)`);
