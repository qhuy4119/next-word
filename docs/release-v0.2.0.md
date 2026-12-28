# next-word v0.2.0 — shared model weights

Claude Code and Pi now share read-only model weights when they use the same model folder. Each window still has its own process or native engine, prompt history and inference state. No background service is needed.

- **Windows x64:** about 155 MiB → 9 MiB of private committed memory per process after one completion. Working set can still show ~160 MiB because it includes shared pages.
- **Linux x64:** three processes used 480 MiB → 169 MiB combined proportional memory with an existing cache, or 186 MiB when creating it together.
- Model scores matched the previous build byte for byte in the x64 comparisons. These are memory results, not a claim of faster startup. [Measurements and limitations](https://github.com/qhuy4119/next-word/blob/v0.2.0/docs/bench/shared-weight-cache.md).

## Upgrade

1. Download the archive for your OS and CPU and compare its SHA-256 with `SHA256SUMS`. Linux builds use glibc. Extract into a new versioned directory. On Linux/macOS run `chmod +x package/next-word-sidecar` after extraction.
2. Update the [Claude plugin or Pi extension](https://github.com/qhuy4119/next-word/blob/v0.2.0/README.md#install). **Also update the native binaries**: point Claude's `sidecarPath` to the extracted `package/next-word-sidecar` (`.exe` on Windows) and Pi's `PI_GHOST_NATIVE_PATH` to `package/ghost-native.node`. Keep both pointed at the same trusted model directory. Restart the hosts to use the new binaries.
3. The first model load creates a 146.42 MiB `.next-word-weights-v1-*.bin` next to the model. Each cache hit scans ~285 MiB for integrity; simultaneous first starts can temporarily use additional disk. A read-only directory or invalid cache falls back to private weights. Do not edit or truncate live cache files. Model weights and prompts are not bundled.

To roll back, point both hosts at their previous binaries and restart. No user data migration is required.
