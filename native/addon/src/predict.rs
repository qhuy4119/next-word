// Dedicated engine thread adapted from OMP crates/pi-natives/src/predict.rs.
use ghost_predictor::{Config, Generations, Predictor, Query};
use napi::{Error, Result, Status};
use napi_derive::napi;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

#[napi(object)]
pub struct TextPredictorOptions {
    pub state_dir: String,
    pub model_dir: String,
}
#[napi(object)]
pub struct PredictedWord {
    pub suffix: String,
    pub confidence: f64,
}
type Engine = std::result::Result<Box<dyn Predictor>, String>;
type Job = Box<dyn FnOnce(&mut Engine) + Send>;

#[cfg(test)]
#[path = "worker_tests.rs"]
mod tests;

struct Worker {
    jobs: Mutex<Option<flume::Sender<Job>>>,
    thread: Mutex<Option<JoinHandle<std::result::Result<(), String>>>>,
    closed: tokio::sync::OnceCell<std::result::Result<(), String>>,
}
impl Worker {
    fn spawn(open: impl FnOnce() -> Engine + Send + 'static) -> Result<Self> {
        let (jobs, queue) = flume::bounded::<Job>(64);
        let thread = std::thread::Builder::new()
            .name("ghost-smollm".into())
            .spawn(move || {
                let mut engine = open();
                while let Ok(job) = queue.recv() {
                    job(&mut engine);
                }
                match &mut engine {
                    Ok(engine) => engine.persist().map_err(|e| format!("{e:#}")),
                    Err(_) => Ok(()),
                }
            })
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        Ok(Self {
            jobs: Mutex::new(Some(jobs)),
            thread: Mutex::new(Some(thread)),
            closed: tokio::sync::OnceCell::new(),
        })
    }
    async fn run<T: Send + 'static>(
        &self,
        work: impl FnOnce(&mut Box<dyn Predictor>) -> anyhow::Result<T> + Send + 'static,
    ) -> Result<T> {
        let (reply, result) = flume::bounded(1);
        {
            let guard = self
                .jobs
                .lock()
                .map_err(|_| Error::from_reason("worker poisoned"))?;
            let sender = guard
                .as_ref()
                .ok_or_else(|| Error::from_reason("prediction engine closed"))?;
            sender
                .try_send(Box::new(move |engine| {
                    let outcome = match engine {
                        Ok(engine) => work(engine).map_err(|e| format!("{e:#}")),
                        Err(e) => Err(e.clone()),
                    };
                    let _ = reply.send(outcome);
                }))
                .map_err(|error| {
                    Error::from_reason(format!("prediction engine busy or stopped: {error}"))
                })?;
        }
        result
            .recv_async()
            .await
            .map_err(|_| Error::from_reason("prediction engine stopped"))?
            .map_err(Error::from_reason)
    }
    /// Queue `work` without waiting for it; dropped when the queue is full
    /// or closed, which only background work may tolerate.
    fn submit(&self, work: impl FnOnce(&mut Box<dyn Predictor>) + Send + 'static) {
        if let Ok(guard) = self.jobs.lock()
            && let Some(sender) = guard.as_ref()
        {
            let _ = sender.try_send(Box::new(move |engine| {
                if let Ok(engine) = engine {
                    work(engine);
                }
            }));
        }
    }
    async fn close(&self) -> Result<()> {
        self.closed
            .get_or_init(|| async {
                self.jobs.lock().map_err(|_| "worker poisoned")?.take();
                let thread = self.thread.lock().map_err(|_| "worker poisoned")?.take();
                if let Some(thread) = thread {
                    tokio::task::spawn_blocking(move || {
                        thread
                            .join()
                            .map_err(|_| "prediction worker panicked".to_string())?
                    })
                    .await
                    .map_err(|e| e.to_string())?
                } else {
                    Ok(())
                }
            })
            .await
            .clone()
            .map_err(Error::from_reason)
    }
}

/// One queued `complete` request, counted until its job starts or is
/// dropped unrun.
struct Pending(Arc<AtomicUsize>);
impl Pending {
    fn new(count: &Arc<AtomicUsize>) -> Self {
        count.fetch_add(1, Ordering::AcqRel);
        Self(count.clone())
    }
}
impl Drop for Pending {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

#[napi]
pub struct TextPredictor {
    worker: Worker,
    generations: Generations,
    /// `complete` requests queued but not started: background warming yields
    /// to them.
    pending: Arc<AtomicUsize>,
}
#[napi]
impl TextPredictor {
    #[napi(constructor)]
    pub fn new(options: TextPredictorOptions) -> Result<Self> {
        let worker = Worker::spawn(move || {
            ghost_predictor::open(&Config {
                state_dir: options.state_dir.into(),
                model_dir: Some(options.model_dir.into()),
                show_threshold: Some(0.15),
            })
            .map_err(|e| format!("{e:#}"))
        })?;
        Ok(Self {
            worker,
            generations: Generations::default(),
            pending: Arc::new(AtomicUsize::new(0)),
        })
    }
    #[napi]
    pub async fn ready(&self) -> Result<()> {
        self.worker.run(|_| Ok(())).await?;
        self.warm_head();
        Ok(())
    }
    /// Score the engine's head in the background so the first completion
    /// after load or a memory change does not pay for it.
    fn warm_head(&self) {
        let pending = self.pending.clone();
        self.worker.submit(move |engine| {
            engine.warm("", &|| pending.load(Ordering::Acquire) > 0);
        });
    }
    /// Best completion, or `null`. With a `generation` (a non-negative
    /// integer), the request resolves to `null` early once that generation is
    /// cancelled, whether it is still queued or already running.
    #[napi]
    pub async fn complete(
        &self,
        before: String,
        prefix: String,
        generation: Option<i64>,
    ) -> Result<Option<PredictedWord>> {
        let generations = self.generations.clone();
        let generation = generation.and_then(|g| u64::try_from(g).ok());
        let pending = Pending::new(&self.pending);
        self.worker
            .run(move |engine| {
                drop(pending);
                let query = Query {
                    before: &before,
                    prefix: &prefix,
                };
                let suggestion = match generation {
                    Some(g) => engine.complete_until(&query, &|| generations.is_cancelled(g)),
                    None => engine.complete(&query),
                };
                Ok(suggestion.map(|s| PredictedWord {
                    suffix: s.suffix,
                    confidence: f64::from(s.confidence),
                }))
            })
            .await
    }
    /// Cancel `complete` requests of `generation` and every older one. Takes
    /// effect immediately, outside the request queue; negative values cancel
    /// nothing.
    #[napi]
    pub fn cancel(&self, generation: i64) {
        if let Ok(generation) = u64::try_from(generation) {
            self.generations.cancel_through(generation);
        }
    }
    #[napi]
    pub async fn observe(&self, prompts: Vec<String>) -> Result<()> {
        self.worker
            .run(move |engine| {
                for prompt in prompts {
                    engine.observe(&prompt);
                }
                Ok(())
            })
            .await?;
        self.warm_head();
        Ok(())
    }
    /// Record that `suffix` was painted after `prefix`; only painted words
    /// count as typed past when the user keeps typing.
    #[napi]
    pub async fn painted(&self, before: String, prefix: String, suffix: String) -> Result<()> {
        self.worker
            .run(move |engine| {
                engine.painted(
                    &Query {
                        before: &before,
                        prefix: &prefix,
                    },
                    &suffix,
                );
                Ok(())
            })
            .await
    }
    #[napi]
    pub async fn feedback(
        &self,
        before: String,
        prefix: String,
        suffix: String,
        accepted: bool,
    ) -> Result<()> {
        self.worker
            .run(move |engine| {
                engine.feedback(
                    &Query {
                        before: &before,
                        prefix: &prefix,
                    },
                    &suffix,
                    accepted,
                );
                Ok(())
            })
            .await
    }
    #[napi]
    pub async fn persist(&self) -> Result<()> {
        self.worker.run(|engine| engine.persist()).await
    }
    #[napi]
    pub async fn close(&self) -> Result<()> {
        self.worker.close().await
    }
}
