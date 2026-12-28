// Convert a verified CI release-candidate artifact into GitHub downloads.
// No network access, npm publishing or modification of existing releases.
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { releasePlan } from "./release.mjs";

export function githubAssets(parent, input, output) {
  const plan = releasePlan(parent, input);
  mkdirSync(output);
  const sums = [];
  for (const { target, path, version } of plan) {
    if (!target) continue; // GitHub already provides the source tree.
    const name = `next-word-${version}-${target}.tgz`;
    const contents = readFileSync(path);
    writeFileSync(join(output, name), contents, { flag: "wx" });
    sums.push(
      `${createHash("sha256").update(contents).digest("hex")}  ${name}`,
    );
  }
  writeFileSync(join(output, "SHA256SUMS"), sums.sort().join("\n") + "\n", {
    flag: "wx",
  });
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(resolve(process.argv[1])).href
) {
  const [, , input, output] = process.argv;
  if (!input || !output)
    throw new Error(
      "Usage: node scripts/github-assets.mjs <release-candidate> <new-output-directory>",
    );
  const parent = JSON.parse(
    readFileSync(new URL("../package.json", import.meta.url), "utf8"),
  );
  githubAssets(parent, input, output);
}
