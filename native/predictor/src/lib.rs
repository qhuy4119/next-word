//! CPU-only SmolLM2 extraction from OMP. See vendor/omp/PROVENANCE.md.
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};
pub mod prose;
pub mod smollm;
/// Editor state when ghost text is requested.
#[derive(Clone, Copy, Debug)]
pub struct Query<'a> {
    /// Prompt text before the word being typed (may span lines and contain
    /// code). The client may truncate it to a recent tail.
    pub before: &'a str,
    /// Letters of the current prose word typed so far (`[\p{L}\p{M}']+`),
    /// at least 2 characters; may already be a finished word.
    pub prefix: &'a str,
}

/// Ghost text to paint after [`Query::prefix`].
#[derive(Clone, Debug, PartialEq)]
pub struct Suggestion {
    /// Non-empty characters appended after the prefix.
    pub suffix: String,
    /// Engine-calibrated probability that `suffix` is exactly right.
    pub confidence: f32,
}

/// Construction options shared by every engine.
#[derive(Clone, Debug, Default)]
pub struct Config {
    /// Private directory the engine persists learned state into.
    pub state_dir: PathBuf,
    /// Directory holding downloaded model weights (`SmolLM2` only).
    pub model_dir: Option<PathBuf>,
    /// Minimum confidence [`Predictor::complete`] returns; `None` = the
    /// engine's tuned default. Evaluation passes `f32::NEG_INFINITY` to trace
    /// the full curve.
    pub show_threshold: Option<f32>,
}

/// Request generations shared between the thread that receives requests and
/// the engine thread: cancelling a generation makes an engine working on it
/// (or on any older one) stop early, without waiting for the engine's queue.
#[derive(Clone, Debug, Default)]
pub struct Generations(Arc<AtomicU64>);

impl Generations {
    /// Cancel every generation up to and including `generation`.
    pub fn cancel_through(&self, generation: u64) {
        self.0
            .fetch_max(generation.saturating_add(1), Ordering::AcqRel);
    }

    pub fn is_cancelled(&self, generation: u64) -> bool {
        generation < self.0.load(Ordering::Acquire)
    }
}

/// A word-completion engine. Called from one engine thread only.
pub trait Predictor: Send {
    /// Best completion for `query`, already gated by the show threshold, or
    /// `None` to show nothing. Must not change learned state; `&mut` exists
    /// only for inference caches (e.g. a KV cache keyed by `before`).
    fn complete(&mut self, query: &Query<'_>) -> Option<Suggestion>;
    /// [`Predictor::complete`] that gives up and returns `None` once `stop`
    /// holds. A stopped request is not a failure: caches stay valid and the
    /// work already done is reused by the next request.
    fn complete_until(&mut self, query: &Query<'_>, stop: &dyn Fn() -> bool) -> Option<Suggestion> {
        if stop() { None } else { self.complete(query) }
    }
    /// Learn from one submitted prompt (bootstrap history rows and live
    /// submissions go through this same path). Engines own their filtering of
    /// code, pastes, and misspellings.
    fn observe(&mut self, prompt: &str);
    /// Precompute, at low priority, what the next completion after `before`
    /// will need (with an empty `before`: the engine's fixed head). Gives up
    /// once `stop` holds; work already done is kept. Changes no learned state.
    fn warm(&mut self, _before: &str, _stop: &dyn Fn() -> bool) {}
    /// `suffix` was painted after `query.prefix`. Engines that stop offering
    /// a word the user typed past count only painted exposure, never what
    /// [`Predictor::complete`] computed but the editor did not show.
    fn painted(&mut self, _query: &Query<'_>, _suffix: &str) {}
    /// Learn from a suggestion the user accepted (Tab) or typed past.
    fn feedback(&mut self, query: &Query<'_>, suggestion: &str, accepted: bool);
    /// Flush learned state to [`Config::state_dir`].
    ///
    /// # Errors
    /// Returns an error when the state directory cannot be written.
    fn persist(&mut self) -> anyhow::Result<()>;
}

pub fn open(config: &Config) -> anyhow::Result<Box<dyn Predictor>> {
    smollm::open(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelling_a_generation_cancels_it_and_every_older_one() {
        let generations = Generations::default();
        assert!(!generations.is_cancelled(0));
        generations.cancel_through(5);
        assert!(generations.is_cancelled(0) && generations.is_cancelled(5));
        assert!(!generations.is_cancelled(6));
        generations.cancel_through(2);
        assert!(generations.is_cancelled(5), "cancellation never moves back");
        generations.cancel_through(u64::MAX);
        assert!(generations.is_cancelled(u64::MAX - 1));
    }
}
