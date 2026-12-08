//! Engine internals exposed to the benchmark crate: per-call work counters,
//! worker-count control, and direct access to the decoder.

use std::path::Path;

pub use super::session::Stats;
use super::{
    LlamaConfig, LlamaWeights, SmolLm, WEIGHTS_FILE, config::Decoder as _, cpu::CpuLlama,
    tokenizer::Tokenizer,
};
use crate::{Config, Predictor, Query, Suggestion};

/// The `SmolLM2` engine with its work counters visible.
pub struct Engine(SmolLm);

impl Engine {
    /// Open like [`crate::open`], with `threads` decoder workers (`None` =
    /// the engine default).
    ///
    /// # Errors
    /// As [`crate::open`].
    pub fn open(config: &Config, threads: Option<usize>) -> anyhow::Result<Self> {
        super::open_engine(config, threads).map(Self)
    }

    /// Score each expanded node's children in one sibling pass.
    pub const fn set_sibling_batch(&mut self, on: bool) {
        self.0.search.sibling_batch = on;
    }

    /// Work done since the engine was opened.
    pub const fn stats(&self) -> Stats {
        self.0.session.stats
    }

    /// Tokens in the scored head (BOS, preamble, memory), once scored.
    pub fn head_tokens(&self) -> usize {
        self.0.session.head_len()
    }
}

impl Predictor for Engine {
    fn complete(&mut self, query: &Query<'_>) -> Option<Suggestion> {
        self.0.complete(query)
    }

    fn complete_until(&mut self, query: &Query<'_>, stop: &dyn Fn() -> bool) -> Option<Suggestion> {
        self.0.complete_until(query, stop)
    }

    fn observe(&mut self, prompt: &str) {
        self.0.observe(prompt);
    }

    fn warm(&mut self, before: &str, stop: &dyn Fn() -> bool) {
        self.0.warm(before, stop);
    }

    fn painted(&mut self, query: &Query<'_>, suffix: &str) {
        self.0.painted(query, suffix);
    }

    fn feedback(&mut self, query: &Query<'_>, suggestion: &str, accepted: bool) {
        self.0.feedback(query, suggestion, accepted);
    }

    fn persist(&mut self) -> anyhow::Result<()> {
        self.0.persist()
    }
}

/// The CPU decoder on its own, for per-forward timing.
pub struct RawDecoder(CpuLlama);

impl RawDecoder {
    /// Load the weights in `model_dir` with `threads` workers.
    ///
    /// # Errors
    /// Fails when the weights or config cannot be loaded.
    pub fn open(model_dir: &Path, threads: Option<usize>) -> anyhow::Result<Self> {
        let config = LlamaConfig::load(&model_dir.join("config.json"))?;
        let weights = LlamaWeights::open(&model_dir.join(WEIGHTS_FILE), config)?;
        CpuLlama::load(weights, threads).map(Self)
    }

    /// See [`super::config::Decoder::forward`].
    ///
    /// # Errors
    /// As the decoder.
    pub fn forward(&mut self, tokens: &[u32], keep_from: usize) -> anyhow::Result<Vec<f32>> {
        self.0.forward(tokens, keep_from)
    }

    /// Drop cached tokens beyond `len`.
    pub fn truncate(&mut self, len: usize) {
        self.0.truncate(len);
    }
}

/// Name of the inner-product kernels in use.
pub fn kernels() -> &'static str {
    super::kernels::active()
}

/// Token ids of `text` under the tokenizer in `model_dir`.
///
/// # Errors
/// Fails when the tokenizer cannot be loaded.
pub fn encode(model_dir: &Path, text: &str) -> anyhow::Result<Vec<u32>> {
    Ok(Tokenizer::load(&model_dir.join("tokenizer.json"))?
        .encode(text)
        .ids)
}
