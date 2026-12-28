//! CPU-only SmolLM2; algorithm and original unit tests retained from pinned OMP.
#[cfg(feature = "bench")]
pub mod bench;
mod config;
mod cpu;
mod gguf;
mod kernels;
mod search;
mod session;
mod tokenizer;
mod weight_cache;

use std::{
    collections::{HashSet, VecDeque},
    path::{Path, PathBuf},
};

use anyhow::Context as _;
use serde::{Deserialize, Serialize};

use self::{
    config::{Decoder, LlamaConfig, LlamaWeights},
    cpu::CpuLlama,
    search::{Search, SearchParams, TokenIndex},
    session::{Cancelled, Session, Stoppable, never},
    tokenizer::Tokenizer,
};
use crate::{
    Config, Predictor, Query, Suggestion,
    prose::{is_js_space, is_typed_like},
};

/// Head text before the memory: frames the context as a typed chat message.
const PREAMBLE: &str = include_str!("preamble.txt");
/// Context taken from `before`, in UTF-16 units.
const CONTEXT_UNITS: usize = 400;
/// How much further back [`context_window`] may start to reach an anchor.
const CONTEXT_SLACK: usize = 256;
/// One word in this many anchors context windows.
const ANCHOR_EVERY: u32 = 16;
/// Recent-prompt memory in the head after a trim, in UTF-16 units.
const MEMORY_UNITS: usize = 1500;
/// Memory size that triggers a trim back to [`MEMORY_UNITS`].
const MEMORY_MAX_UNITS: usize = 2500;
/// Default [`Config::show_threshold`].
const SHOW_THRESHOLD: f32 = 0.15;
/// Alternatives searched so typed-past exclusion has a fallback.
const ALTERNATIVES: usize = 3;
/// Weights in [`Config::model_dir`], next to `config.json` and
/// `tokenizer.json`.
const WEIGHTS_FILE: &str = "SmolLM2-135M.Q8_0.gguf";
/// Persisted recent-prompt memory in [`Config::state_dir`].
const STATE_FILE: &str = "memory.json";
const STATE_VERSION: u32 = 1;

/// Open the `SmolLM2` engine from weights in `config.model_dir` and restore the
/// recent-prompt memory from `config.state_dir`.
///
/// # Errors
/// Fails when `model_dir` is unset, the weights or tokenizer cannot be
/// loaded, or the persisted memory is corrupt.
pub fn open(config: &Config) -> anyhow::Result<Box<dyn Predictor>> {
    Ok(Box::new(open_engine(config, None)?))
}

fn open_engine(config: &Config, threads: Option<usize>) -> anyhow::Result<SmolLm> {
    let model_dir = config
        .model_dir
        .as_deref()
        .context("smollm needs Config::model_dir (the downloaded weights)")?;
    let llama = LlamaConfig::load(&model_dir.join("config.json"))?;
    let bos = llama.bos_token_id.unwrap_or(0);
    let weights = LlamaWeights::open(&model_dir.join(WEIGHTS_FILE), llama)?;
    let decoder = load_decoder(weights, threads)?;
    SmolLm::open(
        model_dir,
        &config.state_dir,
        config.show_threshold,
        decoder,
        bos,
    )
}

/// Portable CPU decoder on every platform.
fn load_decoder(
    weights: LlamaWeights<std::fs::File>,
    threads: Option<usize>,
) -> anyhow::Result<Box<dyn Decoder>> {
    Ok(Box::new(CpuLlama::load(weights, threads)?))
}

fn utf16_len(text: &str) -> usize {
    text.chars().map(char::len_utf16).sum()
}

/// Last `units` UTF-16 units of `before`, starting after a whitespace so no
/// word is cut in half.
fn context_tail(before: &str, units: usize) -> &str {
    let mut count = 0;
    let mut start = before.len();
    for (at, c) in before.char_indices().rev() {
        count += c.len_utf16();
        if count > units {
            break;
        }
        start = at;
    }
    if start == 0 {
        return before;
    }
    let tail = &before[start..];
    match tail.char_indices().find(|&(_, c)| is_js_space(c)) {
        Some((at, c)) => &tail[at + c.len_utf8()..],
        None => tail,
    }
}

/// Whether the word starting `text` anchors context windows: 1 in
/// [`ANCHOR_EVERY`] words, by a stable hash of the word itself.
fn is_anchor(text: &str) -> bool {
    let word = text.split(is_js_space).next().unwrap_or_default();
    // FNV-1a: stable across runs and platforms.
    let hash = word.bytes().fold(0x811c_9dc5u32, |h, b| {
        (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
    });
    hash % ANCHOR_EVERY == 0
}

/// The context `before` a word: the last [`CONTEXT_UNITS`] UTF-16 units,
/// extended back (by at most [`CONTEXT_SLACK`]) to the nearest word start
/// whose word [`is_anchor`]. The start then only moves when a new anchor
/// scrolls past the 400-unit mark (every ~16 words), so consecutive words
/// share their context prefix and its KV cache. Without an anchor in range
/// it falls back to [`context_tail`]. A pure function of `before`.
fn context_window(before: &str) -> &str {
    let total = utf16_len(before);
    if total <= CONTEXT_UNITS {
        return before;
    }
    let (lo, hi) = (
        total.saturating_sub(CONTEXT_UNITS + CONTEXT_SLACK),
        total - CONTEXT_UNITS,
    );
    let mut units = 0;
    let mut after_space = false;
    let mut anchor = None;
    for (at, c) in before.char_indices() {
        if units > hi {
            break;
        }
        let space = is_js_space(c);
        if units >= lo && after_space && !space && is_anchor(&before[at..]) {
            anchor = Some(at);
        }
        after_space = space;
        units += c.len_utf16();
    }
    anchor.map_or_else(|| context_tail(before, CONTEXT_UNITS), |at| &before[at..])
}

/// Token-heal `context + prefix`: the context's tokens up to the one holding
/// the word start, and the text of that token before the word (the lead the
/// search must re-spell, usually a space).
fn heal(tokenizer: &Tokenizer, context: &str, prefix: &str) -> (Vec<u32>, String) {
    let text = format!("{context}{prefix}");
    let mut encoding = tokenizer.encode(&text);
    let start = context.len();
    let cut_token = encoding
        .offsets
        .iter()
        .position(|&(_, end)| end > start)
        .unwrap_or(encoding.ids.len());
    let cut = encoding
        .offsets
        .get(cut_token)
        .map_or(start, |&(from, _)| from);
    if !text.is_char_boundary(cut) {
        // The word's first token also holds part of a character before it.
        return (tokenizer.encode(context).ids, String::new());
    }
    encoding.ids.truncate(cut_token);
    (encoding.ids, text[cut..start].to_owned())
}

/// Recent typed-like prompts in the head, oldest first. The window only
/// grows by appending, so a new prompt extends the head's KV cache instead
/// of re-scoring it, until it passes [`MEMORY_MAX_UNITS`]; then the oldest
/// prompts drop until it fits [`MEMORY_UNITS`] again.
#[derive(Default)]
struct Memory {
    recent: VecDeque<String>,
    /// UTF-16 units of [`Memory::text`].
    units: usize,
    /// The head no longer matches `recent`.
    dirty: bool,
}

impl Memory {
    fn remember(&mut self, prompt: &str) {
        if !is_typed_like(prompt) {
            return;
        }
        self.units += utf16_len(prompt) + 2;
        self.recent.push_back(prompt.to_owned());
        if self.units > MEMORY_MAX_UNITS {
            while self.units > MEMORY_UNITS && self.recent.len() > 1 {
                if let Some(old) = self.recent.pop_front() {
                    self.units -= utf16_len(&old) + 2;
                }
            }
        }
        self.dirty = true;
    }

    /// The window, each prompt followed by a blank line.
    fn text(&self) -> String {
        let mut text = String::with_capacity(self.units * 2);
        for prompt in &self.recent {
            text.push_str(prompt);
            text.push_str("\n\n");
        }
        text
    }
}

#[derive(Serialize, Deserialize)]
struct State {
    version: u32,
    /// Recent typed prompts, oldest first.
    recent: Vec<String>,
}

/// Words painted while the current word is typed. A word the user kept
/// typing past is not offered again for that word.
#[derive(Default)]
struct Shown {
    before: String,
    /// Prefix at the latest paint.
    prefix: String,
    words: HashSet<String>,
}

impl Shown {
    /// Whether `query` continues the word of the latest paint: same `before`,
    /// and the prefix extends the painted one. A shorter prefix is a new
    /// word (backspace or retype).
    fn continues(&self, query: &Query<'_>) -> bool {
        query.before == self.before && query.prefix.starts_with(self.prefix.as_str())
    }

    /// `prefix + suffix` was painted and the user has typed past its prefix.
    fn typed_past(&self, query: &Query<'_>, suffix: &str) -> bool {
        query.prefix.len() > self.prefix.len()
            && self.continues(query)
            && self.words.contains(&Self::key(query.prefix, suffix))
    }

    fn paint(&mut self, query: &Query<'_>, suffix: &str) {
        if !self.continues(query) {
            self.words.clear();
            query.before.clone_into(&mut self.before);
        }
        query.prefix.clone_into(&mut self.prefix);
        self.words.insert(Self::key(query.prefix, suffix));
    }

    fn key(prefix: &str, suffix: &str) -> String {
        format!("{prefix}{suffix}").to_lowercase()
    }
}

/// The word being completed: its context text and healed lead.
struct Word {
    context: String,
    lead: String,
}

struct SmolLm {
    tokenizer: Tokenizer,
    index: TokenIndex,
    session: Session,
    bos: u32,
    memory: Memory,
    shown: Shown,
    word: Option<Word>,
    show_threshold: f32,
    search: SearchParams,
    state_dir: PathBuf,
}

impl SmolLm {
    fn open(
        model_dir: &Path,
        state_dir: &Path,
        show_threshold: Option<f32>,
        decoder: Box<dyn Decoder>,
        bos: u32,
    ) -> anyhow::Result<Self> {
        let tokenizer = Tokenizer::load(&model_dir.join("tokenizer.json"))?;
        let vocab = decoder.vocab_size();
        let index = TokenIndex::new(tokenizer.token_bytes(), vocab, |id| {
            tokenizer.token_text(id).is_some()
        });
        let mut memory = Memory::default();
        match std::fs::read(state_dir.join(STATE_FILE)) {
            Ok(bytes) => {
                let state: State =
                    serde_json::from_slice(&bytes).context("parse smollm memory.json")?;
                anyhow::ensure!(
                    state.version == STATE_VERSION,
                    "unknown smollm state version {}",
                    state.version
                );
                for prompt in state.recent {
                    memory.remember(&prompt);
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error).context("read smollm memory.json"),
        }
        memory.dirty = true;
        Ok(Self {
            tokenizer,
            index,
            session: Session::new(decoder),
            bos,
            memory,
            shown: Shown::default(),
            word: None,
            show_threshold: show_threshold.unwrap_or(SHOW_THRESHOLD),
            search: SearchParams::default(),
            state_dir: state_dir.to_owned(),
        })
    }

    /// Re-tokenize the head after a memory change; it is scored lazily.
    fn refresh_head(&mut self) {
        if std::mem::take(&mut self.memory.dirty) {
            let mut head = vec![self.bos];
            head.extend(
                self.tokenizer
                    .encode(&format!("{PREAMBLE}{}", self.memory.text()))
                    .ids,
            );
            self.session.set_head(head);
            self.word = None;
        }
    }

    fn try_warm(&mut self, before: &str, stop: &dyn Fn() -> bool) -> anyhow::Result<()> {
        if stop() {
            return Err(Cancelled.into());
        }
        self.refresh_head();
        if before.is_empty() {
            return self.session.warm_head(stop);
        }
        // The last token may merge with the next word, so it is left to the
        // word's own token-healed prefill.
        let mut ids = self.tokenizer.encode(context_window(before)).ids;
        ids.pop();
        self.session.warm_context(&ids, stop)
    }

    fn try_complete(
        &mut self,
        query: &Query<'_>,
        stop: &dyn Fn() -> bool,
    ) -> anyhow::Result<Option<Suggestion>> {
        let prefix = query.prefix;
        if prefix.is_empty() {
            return Ok(None);
        }
        if stop() {
            return Err(Cancelled.into());
        }
        self.refresh_head();
        let context = context_window(query.before);
        if self
            .word
            .as_ref()
            .is_none_or(|word| word.context != context)
        {
            let (ids, lead) = heal(&self.tokenizer, context, prefix);
            self.session.set_context(&ids, stop)?;
            self.word = Some(Word {
                context: context.to_owned(),
                lead,
            });
        }
        let lead = self.word.as_ref().map_or("", |word| word.lead.as_str());
        let target = format!("{lead}{prefix}");
        let mut search = Search::new(self.search, &target, ALTERNATIVES);
        let mut rows = Stoppable {
            session: &mut self.session,
            stop,
        };
        search.run(&self.index, 1, &mut rows)?;
        // The top completion's confidence only grows as the search goes on, so
        // a top completion that is already shown-worthy and not typed past is
        // the final answer; otherwise search on for alternatives and the
        // refined confidence.
        if !search.done()
            && let Some((suffix, confidence)) = search.first()
            && confidence >= self.show_threshold
            && !self.shown.typed_past(query, suffix)
        {
            let suffix = suffix.to_owned();
            return Ok(Some(Suggestion { suffix, confidence }));
        }
        search.run(&self.index, ALTERNATIVES, &mut rows)?;
        let alternatives = search.finish(ALTERNATIVES);
        let Some((suffix, confidence)) = alternatives
            .into_iter()
            .find(|(suffix, _)| !self.shown.typed_past(query, suffix))
        else {
            return Ok(None);
        };
        Ok((confidence >= self.show_threshold).then_some(Suggestion { suffix, confidence }))
    }
}

impl Predictor for SmolLm {
    fn complete(&mut self, query: &Query<'_>) -> Option<Suggestion> {
        self.complete_until(query, &never)
    }

    fn complete_until(&mut self, query: &Query<'_>, stop: &dyn Fn() -> bool) -> Option<Suggestion> {
        match self.try_complete(query, stop) {
            Ok(suggestion) => suggestion,
            Err(error) if error.is::<Cancelled>() => None,
            Err(_) => {
                // A failed forward leaves no usable cache; start clean next time.
                self.session.reset();
                self.memory.dirty = true;
                self.word = None;
                None
            }
        }
    }

    fn observe(&mut self, prompt: &str) {
        self.memory.remember(prompt);
    }

    fn warm(&mut self, before: &str, stop: &dyn Fn() -> bool) {
        match self.try_warm(before, stop) {
            Ok(()) => {}
            Err(error) if error.is::<Cancelled>() => {}
            Err(_) => {
                self.session.reset();
                self.memory.dirty = true;
                self.word = None;
            }
        }
    }

    fn painted(&mut self, query: &Query<'_>, suffix: &str) {
        self.shown.paint(query, suffix);
    }

    /// The pretrained LM learns only through the recent-prompt memory, and
    /// typed-past exclusion already follows what was painted; accept/reject
    /// feedback added nothing in the research runs.
    fn feedback(&mut self, _query: &Query<'_>, _suggestion: &str, _accepted: bool) {}

    fn persist(&mut self) -> anyhow::Result<()> {
        std::fs::create_dir_all(&self.state_dir)
            .with_context(|| format!("create {}", self.state_dir.display()))?;
        let state = State {
            version: STATE_VERSION,
            recent: self.memory.recent.iter().cloned().collect(),
        };
        let path = self.state_dir.join(STATE_FILE);
        let partial = path.with_extension("json.tmp");
        std::fs::write(&partial, serde_json::to_vec(&state)?)
            .with_context(|| format!("write {}", partial.display()))?;
        std::fs::rename(&partial, &path).with_context(|| format!("replace {}", path.display()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_tail_cuts_forward_to_a_whitespace() {
        assert_eq!(context_tail("short text", 400), "short text");
        assert_eq!(
            context_tail("abc defgh ijk", 8),
            "ijk",
            "the partial word 'efgh' is dropped"
        );
        assert_eq!(
            context_tail("abcdefghijk", 4),
            "hijk",
            "no whitespace: keep the raw tail"
        );
    }

    #[test]
    fn context_window_start_is_stable_while_typing() {
        let words: Vec<String> = (0..400)
            .map(|i| format!("word{}x", i * 7919 % 1000))
            .collect();
        let mut text = String::new();
        let (mut starts, mut changes, mut last) = (0, 0, None);
        for word in &words {
            text.push_str(word);
            text.push(' ');
            let window = context_window(&text);
            let start = text.len() - window.len();
            let units = utf16_len(window);
            if utf16_len(&text) > CONTEXT_UNITS + CONTEXT_SLACK {
                starts += 1;
                // The fallback may drop one partial word below 400 units.
                assert!(
                    (CONTEXT_UNITS - 16..=CONTEXT_UNITS + CONTEXT_SLACK).contains(&units),
                    "{units}"
                );
                assert!(
                    start == 0 || text.as_bytes()[start - 1] == b' ',
                    "starts at a word"
                );
                changes += usize::from(last.is_some_and(|l| l != start));
            }
            last = Some(start);
        }
        assert!(
            changes * 4 < starts,
            "{changes} start moves over {starts} words: the KV prefix is reused"
        );
    }

    #[test]
    fn memory_grows_by_appending_and_trims_to_the_newest() {
        let mut memory = Memory::default();
        memory.remember("/model set something");
        assert!(!memory.dirty, "slash commands are not typed prose");
        let prompt = |i: usize| format!("please refactor the parser module number {i} carefully");
        let mut trims = 0;
        let mut text = String::new();
        for i in 0..200 {
            memory.remember(&prompt(i));
            let next = memory.text();
            assert!(next.ends_with(&format!("{}\n\n", prompt(i))), "newest last");
            assert!(utf16_len(&next) <= MEMORY_MAX_UNITS);
            assert_eq!(utf16_len(&next), memory.units);
            if next.starts_with(&text) {
                // Append: the cached head stays a prefix of the new one.
            } else {
                trims += 1;
                assert!(
                    utf16_len(&next) <= MEMORY_UNITS,
                    "a trim goes back to the target size"
                );
            }
            text = next;
        }
        assert!((1..20).contains(&trims), "{trims} trims over 200 prompts");
        let mut restored = Memory::default();
        for kept in &memory.recent {
            restored.remember(kept);
        }
        assert_eq!(
            restored.text(),
            text,
            "replaying the persisted window restores it exactly"
        );
    }

    #[test]
    fn typed_past_follows_painted_words_only() {
        let q = |before, prefix| Query { before, prefix };
        let mut shown = Shown::default();
        shown.paint(&q("fix the ", "pa"), "rser");
        assert!(
            !shown.typed_past(&q("fix the ", "pa"), "rser"),
            "still on screen at the painted prefix"
        );
        assert!(shown.typed_past(&q("fix the ", "par"), "ser"), "typed past");
        assert!(
            !shown.typed_past(&q("fix the ", "par"), "ent"),
            "never painted"
        );
        shown.paint(&q("fix the ", "par"), "ent");
        assert!(
            shown.typed_past(&q("fix the ", "pare"), "nt")
                && shown.typed_past(&q("fix the ", "pars"), "er"),
            "same word, longer prefix keeps exclusions"
        );
        assert!(
            !shown.typed_past(&q("fix the ", "pb"), "rser"),
            "another prefix is another word"
        );
        assert!(
            !shown.typed_past(&q("fix the parser ", "par"), "ser"),
            "new before"
        );
        shown.paint(&q("fix the ", "p\u{e9}"), "riod");
        assert!(
            !shown.typed_past(&q("fix the ", "pare"), "nt"),
            "a paint for a new word clears the old one"
        );
    }

    /// The same suggestion, allowing for float rounding: rows scored in
    /// different pieces sum in a different order.
    fn assert_same(got: Option<Suggestion>, expected: &Option<Suggestion>) {
        match (got, expected) {
            (Some(got), Some(expected)) => {
                assert_eq!(got.suffix, expected.suffix);
                assert!(
                    (got.confidence - expected.confidence).abs()
                        <= 1e-5 * expected.confidence.max(1e-3),
                    "{} vs {}",
                    got.confidence,
                    expected.confidence
                );
            }
            (got, expected) => assert_eq!(&got, expected),
        }
    }

    fn tiny_tokenizer() -> Tokenizer {
        tokenizer::tests::tiny()
    }

    /// The engine over the tiny tokenizer and a random decoder, showing every
    /// completion.
    fn tiny_engine() -> SmolLm {
        let tokenizer = tiny_tokenizer();
        let vocab = 262;
        let mut llama = config::tests::tiny_config(vocab);
        llama.max_position_embeddings = 1024;
        let decoder =
            CpuLlama::load(config::tests::random_weights(&llama, 5), Some(2)).expect("decoder");
        let index = TokenIndex::new(tokenizer.token_bytes(), vocab, |id| {
            tokenizer.token_text(id).is_some()
        });
        let mut memory = Memory::default();
        memory.remember("please deploy the parser before the release goes out");
        SmolLm {
            tokenizer,
            index,
            session: Session::new(Box::new(decoder)),
            bos: 0,
            memory,
            shown: Shown::default(),
            word: None,
            show_threshold: f32::NEG_INFINITY,
            search: SearchParams::default(),
            state_dir: std::env::temp_dir(),
        }
    }

    #[test]
    fn a_cancelled_completion_returns_nothing_and_is_not_a_failure() {
        use std::cell::Cell;
        let query = Query {
            before: "we should ",
            prefix: "de",
        };
        let expected = tiny_engine().complete(&query);
        let mut engine = tiny_engine();
        let checks = Cell::new(0);
        let stop = || {
            checks.set(checks.get() + 1);
            checks.get() > 2
        };
        assert_eq!(engine.complete_until(&query, &stop), None);
        let scored = engine.session.stats.tokens;
        assert!(scored > 0, "some prefill happened before the cancel");
        assert!(!engine.memory.dirty, "the head was not dropped");
        assert_same(engine.complete(&query), &expected);
        assert!(
            engine.session.stats.tokens < tiny_engine_tokens(&query) + scored,
            "the pieces scored before the cancel are reused"
        );
        assert_eq!(engine.complete_until(&query, &|| true), None);
    }

    #[test]
    fn warming_moves_head_and_context_work_out_of_the_completion() {
        let query = Query {
            before: "we should deploy the ",
            prefix: "pa",
        };
        let mut cold = tiny_engine();
        let expected = cold.complete(&query);
        let mut warm = tiny_engine();
        warm.warm("", &never);
        assert!(warm.session.stats.head_tokens > 0, "head scored by warm");
        warm.warm(query.before, &never);
        let before = warm.session.stats;
        assert_same(warm.complete(&query), &expected);
        let after = warm.session.stats;
        assert_eq!(after.head_tokens, before.head_tokens, "no head work left");
        assert!(
            after.tokens - before.tokens < cold.session.stats.tokens / 2,
            "{} vs {} tokens",
            after.tokens - before.tokens,
            cold.session.stats.tokens
        );
        let mut stopped = tiny_engine();
        stopped.warm("", &|| true);
        assert_eq!(stopped.session.stats.tokens, 0);
        assert_same(stopped.complete(&query), &expected);
    }

    #[test]
    fn sibling_batching_gives_the_same_completions() {
        let mut plain = tiny_engine();
        let mut batched = tiny_engine();
        batched.search.sibling_batch = true;
        for prefix in ["de", "dep", "pa", "th"] {
            let query = Query {
                before: "we should ",
                prefix,
            };
            let (a, b) = (plain.complete(&query), batched.complete(&query));
            assert_eq!(a.map(|s| s.suffix), b.map(|s| s.suffix), "{prefix}");
        }
    }

    fn tiny_engine_tokens(query: &Query<'_>) -> u64 {
        let mut engine = tiny_engine();
        engine.complete(query);
        engine.session.stats.tokens
    }

    #[test]
    fn completing_does_not_count_as_shown() {
        let mut engine = tiny_engine();
        let at = |prefix| Query {
            before: "we should ",
            prefix,
        };
        let first = engine.complete(&at("de")).expect("a completion");
        let word = format!("de{}", first.suffix);
        let Some(rest) = word.strip_prefix("dep").filter(|rest| !rest.is_empty()) else {
            return;
        };
        let longer = engine.complete(&at("dep"));
        assert_eq!(
            longer.as_ref().map(|s| s.suffix.as_str()),
            Some(rest),
            "computed but never painted: still offered"
        );
        engine.painted(&at("de"), &first.suffix);
        assert_ne!(
            engine.complete(&at("dep")).map(|s| s.suffix),
            Some(rest.to_owned()),
            "painted and typed past: not offered again"
        );
    }

    #[test]
    fn healing_cuts_at_the_token_holding_the_word_start() {
        let tokenizer = tiny_tokenizer();
        // " dep" is one token, so the context ends before the space and the
        // search re-spells " dep".
        let (ids, lead) = heal(&tokenizer, "a ", "dep");
        assert_eq!(lead, " ");
        assert_eq!(ids, tokenizer.encode("a").ids);
        // After a newline the word starts its own token: nothing to re-spell.
        let (ids, lead) = heal(&tokenizer, "a\n", "dep");
        assert_eq!(lead, "");
        assert_eq!(ids, tokenizer.encode("a\n").ids);
    }
}
