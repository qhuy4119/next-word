//! One completion session: its engine thread, its job queue and its
//! cancellation floor.
//!
//! Each session gets its own engine thread. Sessions are independent drafts
//! (separate Claude Code or Pi windows), so one session's long prefill must not
//! delay another's keystrokes; on a 16-core machine a few parallel engines cost
//! less than queueing behind each other. Weights are per engine today; sharing
//! them across sessions is the engine's concern (mmap), not the queue's.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ghost_predictor::Query;
use serde_json::{Value, json};

use crate::engine::{Cancel, Engine, EngineFactory, Generations, OpenParams, Outcome};
use crate::reply::{Replier, elapsed_ms};

#[derive(Clone, Debug, PartialEq)]
pub enum ModelState {
    Loading,
    Ready,
    Failed(String),
}

impl ModelState {
    pub fn describe(&self) -> String {
        match self {
            Self::Loading => "loading".into(),
            Self::Ready => "ready".into(),
            Self::Failed(error) => format!("failed: {error}"),
        }
    }
}

pub struct Job {
    pub id: Option<u64>,
    pub received: Instant,
    pub kind: JobKind,
}

pub enum JobKind {
    Complete {
        generation: u64,
        before: String,
        prefix: String,
        deadline: Option<Instant>,
    },
    Painted {
        before: String,
        prefix: String,
        suffix: String,
    },
    Feedback {
        before: String,
        prefix: String,
        suffix: String,
        accepted: bool,
    },
    Observe {
        prompt: String,
    },
    Warm {
        before: String,
        cancel: Cancel,
    },
    Close,
}

#[derive(Default)]
struct Queue {
    jobs: VecDeque<Job>,
    /// Only the newest warm request is worth doing, and only when idle.
    warm: Option<Job>,
}

struct Shared {
    queue: Mutex<Queue>,
    ready: Condvar,
    state: Mutex<ModelState>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub struct Session {
    generations: Generations,
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Session {
    pub fn spawn(
        name: &str,
        params: OpenParams,
        factory: Arc<EngineFactory>,
        replier: Replier,
    ) -> std::io::Result<Self> {
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue::default()),
            ready: Condvar::new(),
            state: Mutex::new(ModelState::Loading),
        });
        let generations = Generations::default();
        let thread = {
            let shared = Arc::clone(&shared);
            let generations = generations.clone();
            std::thread::Builder::new()
                .name(format!("ghost-session-{name}"))
                .spawn(move || run(&shared, &generations, &params, &*factory, &replier))?
        };
        Ok(Self {
            generations,
            shared,
            thread: Some(thread),
        })
    }

    pub fn state(&self) -> ModelState {
        lock(&self.shared.state).clone()
    }

    /// Cancellation for a `warm` job: void at the next `complete` or `cancel`.
    pub fn idle_token(&self) -> Cancel {
        self.generations.until_next()
    }

    pub fn cancel(&self, generation: u64) {
        self.generations.cancel_through(generation);
    }

    /// Queues `job`, applying its effect on the cancellation floor first so a
    /// running job sees it at once. A new `complete` replaces any queued one,
    /// which is answered as cancelled through `replier`.
    pub fn push(&self, job: Job, replier: &Replier) {
        match &job.kind {
            JobKind::Complete { generation, .. } => self.generations.supersede_below(*generation),
            JobKind::Close => self.generations.cancel_through(u64::MAX - 1),
            _ => {}
        }
        let mut superseded = Vec::new();
        {
            let mut queue = lock(&self.shared.queue);
            if matches!(job.kind, JobKind::Warm { .. }) {
                if let Some(old) = queue.warm.replace(job) {
                    superseded.push(old);
                }
            } else {
                if matches!(job.kind, JobKind::Complete { .. }) {
                    let (stale, keep): (VecDeque<Job>, VecDeque<Job>) = queue
                        .jobs
                        .drain(..)
                        .partition(|queued| matches!(queued.kind, JobKind::Complete { .. }));
                    queue.jobs = keep;
                    superseded.extend(stale);
                }
                queue.jobs.push_back(job);
            }
        }
        self.shared.ready.notify_one();
        for job in superseded {
            reply_cancelled(&job, replier, "superseded");
        }
    }

    /// Waits for the engine thread to finish its queue and persist.
    pub fn join(mut self) {
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn reply_cancelled(job: &Job, replier: &Replier, reason: &str) {
    let generation = match job.kind {
        JobKind::Complete { generation, .. } => Some(generation),
        _ => None,
    };
    replier.reply(
        job.id,
        json!({
            "ok": true,
            "gen": generation,
            "suffix": Value::Null,
            "cancelled": reason,
            "ms": elapsed_ms(job.received),
        }),
    );
}

fn next_job(shared: &Shared) -> Job {
    let mut queue = lock(&shared.queue);
    loop {
        if let Some(job) = queue.jobs.pop_front() {
            return job;
        }
        if let Some(job) = queue.warm.take() {
            return job;
        }
        queue = shared
            .ready
            .wait(queue)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
}

fn run(
    shared: &Shared,
    generations: &Generations,
    params: &OpenParams,
    factory: &EngineFactory,
    replier: &Replier,
) {
    let mut engine = match catch_unwind(AssertUnwindSafe(|| factory(params))) {
        Ok(Ok(engine)) => {
            *lock(&shared.state) = ModelState::Ready;
            Some(engine)
        }
        Ok(Err(error)) => {
            *lock(&shared.state) = ModelState::Failed(format!("{error:#}"));
            None
        }
        Err(_) => {
            *lock(&shared.state) = ModelState::Failed("engine panicked while loading".into());
            None
        }
    };
    loop {
        let job = next_job(shared);
        if matches!(job.kind, JobKind::Close) {
            let persisted = engine.as_mut().map_or(Ok(()), |engine| engine.persist());
            let body = match persisted {
                Ok(()) => json!({ "ok": true, "ms": elapsed_ms(job.received) }),
                Err(error) => json!({ "ok": false, "error": format!("persist: {error:#}") }),
            };
            replier.reply(job.id, body);
            return;
        }
        let Some(live) = engine.as_mut() else {
            let error = lock(&shared.state).describe();
            replier.reply(
                job.id,
                json!({ "ok": false, "error": format!("model {error}") }),
            );
            continue;
        };
        match catch_unwind(AssertUnwindSafe(|| {
            execute(live.as_mut(), generations, &job)
        })) {
            Ok(body) => replier.reply(job.id, body),
            Err(_) => {
                engine = None;
                *lock(&shared.state) = ModelState::Failed("engine panicked".into());
                replier.reply(job.id, json!({ "ok": false, "error": "engine panicked" }));
            }
        }
    }
}

fn execute(engine: &mut dyn Engine, generations: &Generations, job: &Job) -> Value {
    match &job.kind {
        JobKind::Complete {
            generation,
            before,
            prefix,
            deadline,
        } => {
            let generation = *generation;
            if !generations.is_live(generation) {
                return cancelled_body(generation, job.received, "superseded");
            }
            if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                return cancelled_body(generation, job.received, "deadline");
            }
            let started = Instant::now();
            let query = Query { before, prefix };
            let outcome = engine.complete(&query, &generations.token(generation));
            let engine_ms = elapsed_ms(started);
            match outcome {
                Outcome::Shown(suggestion) => json!({
                    "ok": true,
                    "gen": generation,
                    "suffix": suggestion.suffix,
                    "confidence": suggestion.confidence,
                    "source": "model",
                    "engineMs": engine_ms,
                    "ms": elapsed_ms(job.received),
                }),
                Outcome::Nothing => json!({
                    "ok": true,
                    "gen": generation,
                    "suffix": Value::Null,
                    "source": "model",
                    "engineMs": engine_ms,
                    "ms": elapsed_ms(job.received),
                }),
                Outcome::Cancelled => cancelled_body(generation, job.received, "superseded"),
            }
        }
        JobKind::Painted {
            before,
            prefix,
            suffix,
        } => {
            engine.painted(&Query { before, prefix }, suffix);
            json!({ "ok": true, "ms": elapsed_ms(job.received) })
        }
        JobKind::Feedback {
            before,
            prefix,
            suffix,
            accepted,
        } => {
            engine.feedback(&Query { before, prefix }, suffix, *accepted);
            json!({ "ok": true, "ms": elapsed_ms(job.received) })
        }
        JobKind::Observe { prompt } => {
            engine.observe(prompt);
            json!({ "ok": true, "ms": elapsed_ms(job.received) })
        }
        JobKind::Warm { before, cancel } => {
            if !cancel.is_cancelled() {
                engine.warm(before, cancel);
            }
            json!({ "ok": true, "cancelled": cancel.is_cancelled(), "ms": elapsed_ms(job.received) })
        }
        JobKind::Close => unreachable!("close is handled by the session loop"),
    }
}

fn cancelled_body(generation: u64, received: Instant, reason: &str) -> Value {
    json!({
        "ok": true,
        "gen": generation,
        "suffix": Value::Null,
        "cancelled": reason,
        "ms": elapsed_ms(received),
    })
}

/// `deadlineMs` counted from when the request was read.
pub fn deadline(received: Instant, deadline_ms: Option<f64>) -> Option<Instant> {
    deadline_ms
        .filter(|ms| ms.is_finite() && *ms >= 0.0)
        .map(|ms| received + Duration::from_secs_f64(ms / 1000.0))
}
