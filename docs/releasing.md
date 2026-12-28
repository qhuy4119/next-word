# Releasing next-word on GitHub

Bump the Claude plugin, Pi package, four native packages, Rust workspace and lockfiles together.
Push the candidate and wait for all six native-package jobs on the exact commit. The native
matrix runs `scripts/build-native.mjs` to build both release binaries and probe the sidecar,
then `scripts/assemble-platform.mjs` bundles them with notices. The package-set job checks both
binaries in each platform archive. No npm publication is needed.

From that same clean revision, download the successful run's artifact to a new folder and prepare
the four platform downloads. Use a new output directory; existing files are never overwritten.

```sh
gh run download RUN_ID -n release-candidate -D artifacts/candidate
node scripts/github-assets.mjs artifacts/candidate artifacts/github
```

Verify the checksums, smoke-test an extracted pair with disposable state, and create a GitHub
release from that commit using the versioned release notes. Check that the published asset digests
match. Never attach a model, cache, local settings or user state. Keep the previous binary paths
until startup and memory have been verified. See [v0.2.0](release-v0.2.0.md) for rollback.

---

# Preparing v0.1.2 for publication

> This is upstream pi-autocomplete's npm release checklist, kept for reference. next-word is not
> published to npm; build it from source as the README describes.

The canonical repository is [`softsock/pi-autocomplete`](https://github.com/softsock/pi-autocomplete).
The npm parent is `pi-autocomplete`; the unscoped `pi-ghost-autocomplete` name
belongs to a different author and must not be used for this release.
The four existing `@sheethappiness/pi-ghost-autocomplete-<platform>` package names
are intentional and remain unchanged for compatibility.

**This document is a release checklist, not authorization to publish.**
Do not use `--publish` without explicit approval.

1. Wait for every native CI job, `pi-host-compatibility`, and `package-set` to succeed on the same commit.
   Each runner tests its own binary, real-model inference and Pi installation.
2. Download and extract that run's `release-candidate` artifact. It contains
   the parent plus Windows x64, Linux x64/glibc, Linux ARM64/glibc and macOS
   ARM64 packages, all with the same version.
3. Sign in to the npm account that owns `@sheethappiness` using `npm login`.
   Publishing requires the appropriate npm account/2FA authorization.
4. From the matching source checkout, validate without publishing:

   ```powershell
   node scripts/release.mjs path/to/release-candidate
   ```

5. Publish the verified archives:

   ```powershell
   node scripts/release.mjs path/to/release-candidate --publish
   ```

The release script checks that every required archive is present, versions and
platform declarations match, and licenses/native payloads exist before making
any writes. It publishes native dependencies first and the parent last, always
to the public npm registry with public access. An interrupted publish can be
retried: already published versions are skipped only when SHA-512 integrity
matches the local archive. A conflicting immutable version stops the release.
After npm accepts an upload, its publish-time processing can temporarily return
404. Verification waits up to ten minutes for availability and checks integrity.
If processing takes longer, do not upload the same version again: wait for npm
to make it available, then rerun the release script to verify and continue.

Finally use an isolated Pi profile to run `pi install npm:pi-autocomplete@0.1.2`
against the public registry. Confirm extension discovery, native package
resolution and model startup without a development binary override. The fixture
registry smoke test in CI verifies dependency selection and install/remove;
it does not claim that npm publication has happened.

Do not upload model weights, user sessions, npm credentials or local toolchains.
Model preparation still starts at interactive Pi startup and verifies pinned
weight hashes before native loading. Installation itself does not download weights.

## Release contents

0.1.2 updates the published extension entrypoint filename to
`src/pi-autocomplete.ts` without changing extension behavior. The existing
platform-scoped npm package names remain unchanged for compatibility.

## Pre-publication lockfile note

`package-lock.json` is aligned with 0.1.2, including all four optional native
packages. Their `resolved`/`integrity` fields are intentionally absent because
0.1.2 tarballs have not been published yet; keeping 0.1.0 integrity would point
to the wrong binaries. CI builds the platform artifacts from this commit and
runs installation against a local fixture registry, not the public npm release.
After publishing, regenerate and commit the lockfile so npm pins the actual
published 0.1.2 tarball integrity values.

The `SOURCE-MANIFEST.json`, `SHA256SUMS`, and dated implementation records are
historical evidence for 0.1.0, not manifests for this new release candidate.
Do not rename or rewrite their historical hashes.
