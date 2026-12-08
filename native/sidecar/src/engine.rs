//! The calls the sidecar makes on a completion engine, and their adapter onto
//! [`ghost_predictor::Predictor`].
//!

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ghost_predictor::{Config, Predictor, Query, Suggestion};

/// Shared "generations below this are dead" floor for one session. The reader
/// thread raises it when a newer `complete` or a `cancel` arrives, so an
/// engine checking it mid-job stops without waiting for its queue.
#[derive(Clone, Debug, Default)]
pub struct Generations(Arc<AtomicU64>);

impl Generations {
    /// A `complete` for `generation` makes every older generation stale.
    pub fn supersede_below(&self, generation: u64) {
        self.0.fetch_max(generation, Ordering::AcqRel);
    }

    /// A `cancel` for `generation` kills it and every older one.
    pub fn cancel_through(&self, generation: u64) {
        self.0
            .fetch_max(generation.saturating_add(1), Ordering::AcqRel);
    }

    pub fn is_live(&self, generation: u64) -> bool {
        generation >= self.0.load(Ordering::Acquire)
    }

    pub fn token(&self, generation: u64) -> Cancel {
        Cancel {
            floor: Arc::clone(&self.0),
            generation,
        }
    }

    /// A token cancelled by the next `complete` or `cancel`, for work that is
    /// only worth finishing while the person is idle.
    pub fn until_next(&self) -> Cancel {
        self.token(self.0.load(Ordering::Acquire))
    }

    /// The shared floor itself, for an engine that polls it directly.
    pub fn floor(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.0)
    }
}

/// One job's view of [`Generations`]: cancelled once the floor passes it.
#[derive(Clone, Debug)]
pub struct Cancel {
    floor: Arc<AtomicU64>,
    generation: u64,
}

impl Cancel {
    /// A token that is never cancelled, for work outside the generation scheme.
    pub fn never() -> Self {
        Self {
            floor: Arc::new(AtomicU64::new(0)),
            generation: u64::MAX,
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.generation < self.floor.load(Ordering::Acquire)
    }
}

/// What a completion job ended as.
#[derive(Debug, PartialEq)]
pub enum Outcome {
    Shown(Suggestion),
    Nothing,
    Cancelled,
}

/// A per-session completion engine. Runs on one engine thread only.
pub trait Engine: Send {
    /// Best completion, or [`Outcome::Cancelled`] once `cancel` fires. Must not
    /// change typed-past state: only [`Engine::painted`] records exposure.
    fn complete(&mut self, query: &Query<'_>, cancel: &Cancel) -> Outcome;
    /// The suggestion was actually drawn for the person to see.
    fn painted(&mut self, query: &Query<'_>, suffix: &str);
    fn feedback(&mut self, query: &Query<'_>, suffix: &str, accepted: bool);
    fn observe(&mut self, prompt: &str);
    /// Low-priority precompute for the word after `before`; abandons on cancel.
    fn warm(&mut self, before: &str, cancel: &Cancel);
    /// # Errors
    /// Returns an error when learned state cannot be written.
    fn persist(&mut self) -> anyhow::Result<()>;
}

/// Where one session's engine reads weights and keeps learned state.
#[derive(Clone, Debug)]
pub struct OpenParams {
    pub model_dir: PathBuf,
    pub state_dir: PathBuf,
}

/// Builds a session's engine on that session's thread.
pub type EngineFactory = dyn Fn(&OpenParams) -> anyhow::Result<Box<dyn Engine>> + Send + Sync;

/// Show threshold the Pi addon uses, kept equal so both front ends gate alike.
const SHOW_THRESHOLD: f32 = 0.15;

/// The real engine: `SmolLM2` through [`ghost_predictor::open`].
pub fn open_predictor(params: &OpenParams) -> anyhow::Result<Box<dyn Engine>> {
    let predictor = ghost_predictor::open(&Config {
        state_dir: params.state_dir.clone(),
        model_dir: Some(params.model_dir.clone()),
        show_threshold: Some(SHOW_THRESHOLD),
    })?;
    Ok(Box::new(PredictorEngine(predictor)))
}

pub struct PredictorEngine(pub Box<dyn Predictor>);

impl Engine for PredictorEngine {
    fn complete(&mut self, query: &Query<'_>, cancel: &Cancel) -> Outcome {
        if cancel.is_cancelled() {
            return Outcome::Cancelled;
        }
        let suggestion = self.0.complete_until(query, &|| cancel.is_cancelled());
        if cancel.is_cancelled() {
            return Outcome::Cancelled;
        }
        suggestion.map_or(Outcome::Nothing, Outcome::Shown)
    }

    fn painted(&mut self, query: &Query<'_>, suffix: &str) {
        self.0.painted(query, suffix);
    }

    fn feedback(&mut self, query: &Query<'_>, suffix: &str, accepted: bool) {
        self.0.feedback(query, suffix, accepted);
    }

    fn observe(&mut self, prompt: &str) {
        self.0.observe(prompt);
    }

    fn warm(&mut self, before: &str, cancel: &Cancel) {
        self.0.warm(before, &|| cancel.is_cancelled());
    }

    fn persist(&mut self) -> anyhow::Result<()> {
        self.0.persist()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_newer_complete_makes_older_generations_stale() {
        let generations = Generations::default();
        generations.supersede_below(5);
        assert!(!generations.is_live(4));
        assert!(generations.is_live(5));
        assert!(generations.is_live(6));
    }

    #[test]
    fn cancel_kills_its_own_generation_and_older() {
        let generations = Generations::default();
        let job = generations.token(7);
        assert!(!job.is_cancelled());
        generations.cancel_through(7);
        assert!(job.is_cancelled());
        assert!(generations.is_live(8));
    }

    #[test]
    fn the_floor_never_moves_back() {
        let generations = Generations::default();
        generations.cancel_through(9);
        generations.supersede_below(3);
        assert!(!generations.is_live(9));
        assert!(generations.is_live(10));
    }

    #[test]
    fn idle_work_ends_at_the_next_request() {
        let generations = Generations::default();
        generations.supersede_below(4);
        let idle = generations.until_next();
        assert!(!idle.is_cancelled());
        generations.supersede_below(5);
        assert!(idle.is_cancelled());
    }

    #[test]
    fn never_is_never_cancelled() {
        assert!(!Cancel::never().is_cancelled());
    }
}
