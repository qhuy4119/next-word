<div align="center">

# pi-autocomplete

**Fast, private word completion for Pi – no API keys, no inference server to configure.**

[![npm](https://img.shields.io/npm/v/pi-autocomplete?style=flat&label=npm)](https://www.npmjs.com/package/pi-autocomplete)
[![npm downloads](https://img.shields.io/npm/dm/pi-autocomplete?style=flat&label=downloads%2Fmonth)](https://www.npmjs.com/package/pi-autocomplete)
[![Star on GitHub](https://img.shields.io/badge/Star%20on%20GitHub-24292f?style=flat&logo=github&logoColor=white)](https://github.com/softsock/pi-autocomplete)
[![Pi](https://img.shields.io/badge/Pi-extension-222?style=flat)](https://github.com/badlogic/pi-mono)
[![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=flat&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Rust](https://img.shields.io/badge/Rust-000?style=flat&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![SmolLM2](https://img.shields.io/badge/SmolLM2-135M-yellow?style=flat)](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
[![Node](https://img.shields.io/badge/Node.js-%E2%89%A522.19-339933?style=flat&logo=node.js&logoColor=white)](https://nodejs.org/)
[![License](https://img.shields.io/github/license/softsock/pi-autocomplete?style=flat)](LICENSE)

</div>

## 👻 What does it do?

`pi-autocomplete` adds **inline ghost-text completion** to Pi's prompt editor.

As you type, it suggests the rest of the **current word** as ghost text right at your cursor. It does not generate full prompts.

Press **`Tab`** or **`→`** to accept it.  
Press **`Esc`** to dismiss it.

#### It uses a local dictionary for obvious completions and falls back to a small local language model when the prefix is ambiguous.

<div align="center">

<img src="./assets/32.gif" alt="pi-autocomplete demo" width="100%">

</div>

The goal: spend less time finishing repetitive words while keeping Pi's usual editor behavior.

**Why this extension?**

- **Instant dictionary-first suggestions** for familiar words, with no model call.
- **On-device SmolLM2 fallback** when a word prefix is ambiguous.
- **Personal vocabulary** learned from prompts and accepted completions.
- **No API key, subscription or separate Ollama server** – inference runs locally on CPU.

## 💿 Install

**Requirements.** Pi 1.3 through 1.7 (stable releases) and Node.js 22.19 or newer. Check your host with `pi --version`.

**GitHub (stable releases)**

```sh
pi install git:github.com/softsock/pi-autocomplete@stable
```

The [`stable` branch](https://github.com/softsock/pi-autocomplete/tree/stable) tracks verified releases rather than in-progress changes on `main`. Update the extension through Pi:

```sh
pi update --extensions
```

**npm**

```sh
pi install npm:pi-autocomplete
```

Both methods use prebuilt native packages from npm, so **no Rust toolchain is needed** for normal installation. The GitHub installation also requires access to the npm registry to fetch the appropriate native package.

On the first interactive start, the small model's files are downloaded, verified and cached; afterward, inference runs locally. The dictionary keeps working even if the model is unavailable.

<p>
  <a href="https://pi.dev/packages/pi-autocomplete"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/pi-catalog-dark.png">
    <img src="assets/pi-catalog.png" width="152" height="24" alt="View in Pi Catalog">
  </picture></a>&nbsp;&nbsp;
  <a href="https://github.com/softsock/pi-autocomplete/issues"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/github-issues-dark.png">
    <img src="assets/github-issues.png" width="135" height="24" alt="Report an Issue">
  </picture></a>
</p>

<details>
<summary><strong>Pi compatibility and switching from npm</strong></summary>

Both Pi peer packages use `>=1.3.0 <1.8.0`. Pi 1.3.0 is the existing development baseline, and CI also checks installation, discovery, editor rendering, and keybindings on Pi 1.7.0. The upper bound is extended when the next Pi minor passes those checks. Pi supplies both peers when it loads the extension, so they are excluded from the installed extension's dependencies. See [Pi's package documentation](https://docs.pi.dev/latest/packages#declare-dependencies).

Switching from npm? Run `pi remove npm:pi-autocomplete` before installing the GitHub source, so Pi does not load the extension twice.

</details>

## ⚙️ How it works

The completion path is roughly:

```text
typed prefix
    ↓
common dictionary
    ↓
personal dictionary
    ↓
SmolLM2 fallback
    ↓
ghost suggestion
```

The plugin first checks a bundled English frequency dictionary together with locally learned vocabulary.

If it finds a confident match, the completion is returned immediately without model inference.

If the prefix is ambiguous, it falls back to **SmolLM2-135M** running locally on CPU.

The model is prepared in the background when an interactive Pi session starts.

## 📖 Personal dictionary

The personal dictionary learns from submitted prose and accepted suggestions. It is stored locally and shared between Pi sessions.

Run `/autocomplete-dictionary` to browse words and usage counts. Use the arrow keys to move, `/` to search, and `Delete` to forget a word.

![Pi personal dictionary showing example words and their usage counts](assets/personal-dictionary.png)

<details>
<summary><strong>Learning, ranking, and usage counts</strong></summary>

Run `/autocomplete-learning-off` to stop learning while keeping completions available. Previously learned words can still appear in suggestions. Turning learning off also stops updates to the local model's separate recent-prompt memory (`memory.json`). The preference survives restarts and dictionary clearing. Restart other Pi instances sharing the dictionary to apply changes. Run `/autocomplete-learning-on` to resume learning.

Ranking takes into account:

- common English frequency
- your own word frequency
- how recently you used the word
- previous acceptances for the same prefix

Cyrillic words are learned from submitted prompts and accepted suggestions, just like Latin words. No language selection is needed: dictionary suggestions match the prefix you type, including in mixed English/Cyrillic prompts. Learned words remain available after restarting Pi.

There is no bundled Cyrillic dictionary. A personal word normally needs to appear in at least two submitted prompts, or be accepted as a suggestion, before it can be suggested; ambiguous prefixes may still produce no dictionary suggestion.

Each word counts once per submitted prompt. A `~` marks counts that include estimates from older data. Total usage includes an anonymous count for words that were forgotten or removed at capacity. `/autocomplete-dictionary-clear` resets the dictionary and its total. The local model's separate recent-prompt memory remains on disk.

Forgetting a word removes its acceptance history too. It can be learned again while learning is on. Another Pi session may still have the word in memory or save earlier observations it had buffered.

Code, paths, slash commands and paste markers are excluded from personal vocabulary learning.

</details>

<details>
<summary><strong>Import and export</strong></summary>

In the dictionary menu, press `E` to export words and their statistics to a new JSON file or `I` to import a backup. The menu also works while autocomplete or learning is off. Relative paths start from the Pi session's working directory.

Import adds missing words and prefix entries while preserving existing statistics. The anonymous count for removed words stays local. Backups contain your learned vocabulary, so store them somewhere private. On Windows, backup permissions follow the destination folder.

</details>

<details>
<summary><strong>Storage, permissions, and crash recovery</strong></summary>

The dictionary stores learned words, counts and timestamps, and accepted prefix–word pairs in `dictionary/personal-v1.json` under `~/.pi/agent/ghost-autocomplete` by default. When set, `PI_GHOST_STATE_DIR` replaces that base directory. On Linux and macOS the extension sets `0700` on the dictionary directory and creates new dictionary files, including temporary files, with `0600`. It tightens the permissions of an existing dictionary owned by your account when it opens it. If it cannot safely open the personal dictionary, it reports a warning and other completions remain available. Use a state directory you control. On Windows, access follows the filesystem's inherited ACLs.

Pi can resume local dictionary writes after a crash once the previous lock owner is gone. Share the dictionary between sessions running in the same OS instance. Words still waiting to be saved at the time of the crash may be lost.

If an upgrade reports an empty legacy `personal-v1.json.lock` directory, close all Pi sessions using that dictionary, remove the empty directory at the path in the warning, and restart Pi. Keep `personal-v1.json`, which contains the saved vocabulary. The current version creates an empty `.lock` file to prevent older versions from writing concurrently. To roll back, close all Pi sessions and remove that empty file before starting the older version.

</details>

## ⌨️ Controls

| Key | Action |
|---|---|
| `Tab` | Accept the current suggestion |
| `→` | Accept the current suggestion |
| `Esc` | Dismiss it |
| Undo | Undo one accepted completion |

Pi's own slash commands and file completion keep priority.

#### Suggestions that cannot fit correctly in the available terminal width are hidden instead of forcing broken rendering.

## 📟 Commands

Type `/autocomplete-` and press `Tab` to browse commands.

| Command | Action |
|---|---|
| `/autocomplete-status` | Show dictionary, model, and learning status |
| `/autocomplete-on` | Enable autocomplete |
| `/autocomplete-off` | Disable autocomplete |
| `/autocomplete-retry` | Retry predictor initialization |
| `/autocomplete-learning-on` | Enable vocabulary learning |
| `/autocomplete-learning-off` | Disable vocabulary learning |
| `/autocomplete-dictionary` | Open the personal dictionary |
| `/autocomplete-dictionary-on` | Enable suggestions from the bundled and personal dictionaries |
| `/autocomplete-dictionary-off` | Disable dictionary suggestions |
| `/autocomplete-dictionary-clear` | Clear the personal dictionary and reset its total |
| `/autocomplete-model-on` | Enable local model suggestions |
| `/autocomplete-model-off` | Disable local model suggestions |

Source switches apply to the current Pi process. Vocabulary learning and model preparation are controlled separately.

## 🛰️ Local model

#### The fallback model is [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M).

It runs through a native Rust predictor on a dedicated thread.

Model files are downloaded on first use, verified, and cached locally.

Prompt text is not sent to an external model service.

#### The dictionary remains usable while the model is loading or if the native predictor fails.

## 🔌 Platforms

Prebuilt native packages are available for:

- Windows x64
- Linux x64
- Linux ARM64
- macOS ARM64

## 🧬 Stack

**Pi** · **TypeScript** · **Rust** · **SmolLM2-135M** · **Node.js**

The Pi extension, editor integration and completion orchestration are written in TypeScript.

The local predictor is implemented as a native Rust module.

## 🛠️ Development

```sh
npm ci --ignore-scripts
npm test
npm run check
```

Native development additionally requires Rust.

Run `node scripts/benchmark-editor.mjs` to measure repeated renders and typing
in Pi's editor using the bundled dictionary and a stub model. Run it with
`--counts` to count query computations, full dictionary lookups, and model
calls separately. To compare revisions, run the same script in both checkouts
with the same Node and Pi versions.

Release and packaging details are documented in [`docs/releasing.md`](docs/releasing.md).

## 🙏 Credits

Parts of the completion and predictor logic are adapted from [Oh My Pi](https://github.com/can1357/oh-my-pi).

The fallback model is [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), and the bundled English dictionary is based on [wordfreq](https://github.com/rspeer/wordfreq).

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for full attribution and license details.

## 📄 License

MIT
