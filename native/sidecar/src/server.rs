//! The stdin reader: decodes requests, applies cancellation at once, answers
//! process-wide requests itself and queues the rest on their session.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use serde_json::{Value, json};

use crate::engine::{EngineFactory, OpenParams};
use crate::frame::read_frame;
use crate::protocol::{Op, Request};
use crate::reply::{Replier, elapsed_ms};
use crate::rss::resident_mib;
use crate::session::{Job, JobKind, ModelState, Session, deadline};

/// Serves requests from `input` until it ends, then closes every session
/// (each persists its learned state) and returns.
///
/// # Errors
/// Returns an error when `input` breaks mid-frame; sessions are still closed.
pub fn serve(
    mut input: impl Read,
    output: Box<dyn Write + Send>,
    factory: Arc<EngineFactory>,
) -> anyhow::Result<()> {
    let replier = Replier::new(output);
    let mut server = Server {
        sessions: HashMap::new(),
        factory,
        replier,
        closing: Vec::new(),
    };
    let ended = loop {
        match read_frame(&mut input) {
            Ok(Some(payload)) => server.handle(&payload, Instant::now()),
            Ok(None) => break Ok(()),
            Err(error) => break Err(error.into()),
        }
    };
    server.close_all();
    ended
}

struct Server {
    sessions: HashMap<String, Session>,
    factory: Arc<EngineFactory>,
    replier: Replier,
    /// Sessions closed by request, still persisting; joined before exit.
    closing: Vec<std::thread::JoinHandle<()>>,
}

impl Server {
    fn handle(&mut self, payload: &[u8], received: Instant) {
        let request: Request = match serde_json::from_slice(payload) {
            Ok(request) => request,
            Err(error) => {
                let id = serde_json::from_slice::<Value>(payload)
                    .ok()
                    .and_then(|value| value.get("id").and_then(Value::as_u64));
                self.fail(id, format!("bad request: {error}"));
                return;
            }
        };
        let id = request.id;
        let job = |kind| Job { id, received, kind };
        match request.op {
            Op::Cancel { session, r#gen } => {
                if let Some(session) = self.sessions.get(&session) {
                    session.cancel(r#gen);
                }
            }
            Op::Health => self.replier.reply(id, self.health(received)),
            Op::Open {
                session,
                model_dir,
                state_dir,
            } => self.open(id, received, session, model_dir, state_dir),
            Op::Complete {
                session,
                r#gen,
                before,
                prefix,
                deadline_ms,
            } => self.push(
                id,
                &session,
                job(JobKind::Complete {
                    generation: r#gen,
                    before,
                    prefix,
                    deadline: deadline(received, deadline_ms),
                }),
            ),
            Op::Painted {
                session,
                before,
                prefix,
                suffix,
            } => self.push(
                id,
                &session,
                job(JobKind::Painted {
                    before,
                    prefix,
                    suffix,
                }),
            ),
            Op::Feedback {
                session,
                before,
                prefix,
                suffix,
                accepted,
            } => self.push(
                id,
                &session,
                job(JobKind::Feedback {
                    before,
                    prefix,
                    suffix,
                    accepted,
                }),
            ),
            Op::Observe { session, prompt } => {
                self.push(id, &session, job(JobKind::Observe { prompt }));
            }
            Op::Warm { session, before } => {
                let Some(open) = self.sessions.get(&session) else {
                    self.fail(id, format!("unknown session {session}"));
                    return;
                };
                let cancel = open.idle_token();
                open.push(job(JobKind::Warm { before, cancel }), &self.replier);
            }
            Op::Close { session } => match self.sessions.remove(&session) {
                Some(open) => {
                    open.push(job(JobKind::Close), &self.replier);
                    // The thread replies once persisted; joining here would
                    // stall every other session's requests behind the write.
                    self.closing.push(std::thread::spawn(move || open.join()));
                }
                None => self.fail(id, format!("unknown session {session}")),
            },
        }
    }

    fn open(
        &mut self,
        id: Option<u64>,
        received: Instant,
        session: String,
        model_dir: String,
        state_dir: String,
    ) {
        if let Some(open) = self.sessions.get(&session) {
            self.replier.reply(
                id,
                json!({ "ok": true, "model": open.state().describe(), "ms": elapsed_ms(received) }),
            );
            return;
        }
        let params = OpenParams {
            model_dir: PathBuf::from(model_dir),
            state_dir: PathBuf::from(state_dir),
        };
        match Session::spawn(
            &session,
            params,
            Arc::clone(&self.factory),
            self.replier.clone(),
        ) {
            Ok(open) => {
                let state = open.state().describe();
                self.sessions.insert(session, open);
                self.replier.reply(
                    id,
                    json!({ "ok": true, "model": state, "ms": elapsed_ms(received) }),
                );
            }
            Err(error) => self.fail(id, format!("start session: {error}")),
        }
    }

    fn push(&self, id: Option<u64>, session: &str, job: Job) {
        match self.sessions.get(session) {
            Some(open) => open.push(job, &self.replier),
            None => self.fail(id, format!("unknown session {session}")),
        }
    }

    fn health(&self, received: Instant) -> Value {
        let states: Vec<(&String, ModelState)> = self
            .sessions
            .iter()
            .map(|(name, open)| (name, open.state()))
            .collect();
        let overall = states
            .iter()
            .map(|(_, state)| state)
            .find(|state| matches!(state, ModelState::Failed(_)))
            .or_else(|| {
                states
                    .iter()
                    .map(|(_, state)| state)
                    .find(|state| **state == ModelState::Loading)
            })
            .map_or_else(
                || {
                    if states.is_empty() {
                        "idle".to_owned()
                    } else {
                        "ready".to_owned()
                    }
                },
                ModelState::describe,
            );
        let sessions: serde_json::Map<String, Value> = states
            .iter()
            .map(|(name, state)| ((*name).clone(), state.describe().into()))
            .collect();
        json!({
            "ok": true,
            "model": overall,
            "sessions": sessions,
            "rssMb": resident_mib().map(|mib| (mib * 10.0).round() / 10.0),
            "pid": std::process::id(),
            "ms": elapsed_ms(received),
        })
    }

    fn fail(&self, id: Option<u64>, error: String) {
        self.replier
            .reply(id, json!({ "ok": false, "error": error }));
    }

    fn close_all(&mut self) {
        let sessions: Vec<Session> = self.sessions.drain().map(|(_, open)| open).collect();
        for open in &sessions {
            open.push(
                Job {
                    id: None,
                    received: Instant::now(),
                    kind: JobKind::Close,
                },
                &self.replier,
            );
        }
        for open in sessions {
            open.join();
        }
        for closing in self.closing.drain(..) {
            let _ = closing.join();
        }
    }
}
