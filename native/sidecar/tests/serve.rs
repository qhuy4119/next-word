//! The request loop against a scripted engine, over in-process pipes.

use std::io::{PipeReader, PipeWriter};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ghost_predictor::{Query, Suggestion};
use next_word_sidecar::engine::{Cancel, Engine, EngineFactory, OpenParams, Outcome};
use next_word_sidecar::frame::{read_frame, write_frame};
use serde_json::{Value, json};

#[derive(Default)]
struct Log(Mutex<Vec<String>>);

impl Log {
    fn push(&self, entry: String) {
        self.0.lock().unwrap().push(entry);
    }
    fn entries(&self) -> Vec<String> {
        self.0.lock().unwrap().clone()
    }
}

/// Completes `prefix` with "ed"; a prefix starting with "slow" runs until
/// cancelled, as a long prefill would.
struct Scripted(Arc<Log>);

impl Engine for Scripted {
    fn complete(&mut self, query: &Query<'_>, cancel: &Cancel) -> Outcome {
        self.0.push(format!("complete {}", query.prefix));
        if query.prefix.starts_with("slow") {
            let started = Instant::now();
            while !cancel.is_cancelled() {
                assert!(
                    started.elapsed() < Duration::from_secs(10),
                    "never cancelled"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            return Outcome::Cancelled;
        }
        if query.prefix == "zz" {
            return Outcome::Nothing;
        }
        Outcome::Shown(Suggestion {
            suffix: "ed".into(),
            confidence: 0.5,
        })
    }
    fn painted(&mut self, query: &Query<'_>, suffix: &str) {
        self.0.push(format!("painted {}{suffix}", query.prefix));
    }
    fn feedback(&mut self, query: &Query<'_>, suffix: &str, accepted: bool) {
        self.0
            .push(format!("feedback {}{suffix} {accepted}", query.prefix));
    }
    fn observe(&mut self, prompt: &str) {
        self.0.push(format!("observe {prompt}"));
    }
    fn warm(&mut self, before: &str, _cancel: &Cancel) {
        self.0.push(format!("warm {before}"));
    }
    fn persist(&mut self) -> anyhow::Result<()> {
        self.0.push("persist".into());
        Ok(())
    }
}

struct Harness {
    to_server: Option<PipeWriter>,
    from_server: PipeReader,
    server: Option<JoinHandle<anyhow::Result<()>>>,
    log: Arc<Log>,
}

impl Harness {
    fn start() -> Self {
        let log = Arc::new(Log::default());
        let engine_log = Arc::clone(&log);
        let factory: Arc<EngineFactory> = Arc::new(move |params: &OpenParams| {
            if params.model_dir.to_str() == Some("missing") {
                anyhow::bail!("no weights in missing");
            }
            Ok(Box::new(Scripted(Arc::clone(&engine_log))) as Box<dyn Engine>)
        });
        Self::with_factory(factory, log)
    }

    fn with_factory(factory: Arc<EngineFactory>, log: Arc<Log>) -> Self {
        let (server_in, to_server) = std::io::pipe().unwrap();
        let (from_server, server_out) = std::io::pipe().unwrap();
        let server = std::thread::spawn(move || {
            next_word_sidecar::serve(server_in, Box::new(server_out), factory)
        });
        Self {
            to_server: Some(to_server),
            from_server,
            server: Some(server),
            log,
        }
    }

    fn send(&mut self, request: &Value) {
        let writer = self.to_server.as_mut().unwrap();
        write_frame(writer, &serde_json::to_vec(request).unwrap()).unwrap();
    }

    fn receive(&mut self) -> Value {
        let payload = read_frame(&mut self.from_server).unwrap().unwrap();
        serde_json::from_slice(&payload).unwrap()
    }

    fn call(&mut self, request: &Value) -> Value {
        self.send(request);
        self.receive()
    }

    fn open(&mut self, session: &str) {
        let reply = self.call(&json!({
            "id": 0, "op": "open", "session": session, "modelDir": "m", "stateDir": "d"
        }));
        assert_eq!(reply["ok"], true);
    }

    /// Closes stdin and waits for the server to exit.
    fn finish(mut self) -> Vec<String> {
        drop(self.to_server.take());
        self.server.take().unwrap().join().unwrap().unwrap();
        self.log.entries()
    }
}

#[test]
fn health_answers_without_a_session() {
    let mut harness = Harness::start();
    let health = harness.call(&json!({ "id": 7, "op": "health" }));
    assert_eq!(health["id"], 7);
    assert_eq!(health["ok"], true);
    assert_eq!(health["model"], "idle");
    if cfg!(any(windows, target_os = "linux")) {
        assert!(health["rssMb"].as_f64().unwrap() > 0.0);
    } else {
        assert!(health["rssMb"].is_null() || health["rssMb"].as_f64().unwrap() > 0.0);
    }
    assert!(health["ms"].as_f64().is_some());
    harness.finish();
}

#[test]
fn completes_and_reports_timing() {
    let mut harness = Harness::start();
    harness.open("s");
    let reply = harness.call(&json!({
        "id": 2, "op": "complete", "session": "s", "gen": 17, "before": "it ", "prefix": "jump"
    }));
    assert_eq!(reply["id"], 2);
    assert_eq!(reply["gen"], 17);
    assert_eq!(reply["suffix"], "ed");
    assert_eq!(reply["source"], "model");
    assert!(reply["ms"].as_f64().unwrap() >= reply["engineMs"].as_f64().unwrap());
    let nothing = harness.call(&json!({
        "id": 3, "op": "complete", "session": "s", "gen": 18, "before": "", "prefix": "zz"
    }));
    assert_eq!(nothing["suffix"], Value::Null);
    assert!(nothing.get("cancelled").is_none());
    let health = harness.call(&json!({ "id": 4, "op": "health" }));
    assert_eq!(health["model"], "ready");
    assert_eq!(health["sessions"]["s"], "ready");
    harness.finish();
}

#[test]
fn a_newer_complete_cancels_the_running_one_and_replaces_queued_ones() {
    let mut harness = Harness::start();
    harness.open("s");
    harness.send(&json!({
        "id": 1, "op": "complete", "session": "s", "gen": 1, "before": "", "prefix": "slow"
    }));
    // Lets the engine thread pick gen 1 up before the newer ones queue.
    std::thread::sleep(Duration::from_millis(50));
    // Gens 2 and 3 also run until cancelled, so whether the engine picks one
    // up before its successor arrives does not change any reply.
    for (generation, prefix) in [(2, "slow"), (3, "slow"), (4, "w4")] {
        harness.send(&json!({
            "id": generation, "op": "complete", "session": "s", "gen": generation,
            "before": "", "prefix": prefix
        }));
    }
    let mut replies: Vec<Value> = (0..4).map(|_| harness.receive()).collect();
    replies.sort_by_key(|reply| reply["id"].as_u64());
    assert_eq!(replies[0]["cancelled"], "superseded");
    assert_eq!(replies[1]["cancelled"], "superseded");
    assert_eq!(replies[2]["cancelled"], "superseded");
    assert_eq!(replies[3]["suffix"], "ed");
    assert_eq!(replies[3]["gen"], 4);
    let log = harness.finish();
    assert_eq!(log.first().map(String::as_str), Some("complete slow"));
    assert_eq!(&log[log.len() - 2..], ["complete w4", "persist"]);
}

#[test]
fn cancel_stops_the_running_job_without_a_reply_of_its_own() {
    let mut harness = Harness::start();
    harness.open("s");
    harness.send(&json!({
        "id": 1, "op": "complete", "session": "s", "gen": 5, "before": "", "prefix": "slow"
    }));
    std::thread::sleep(Duration::from_millis(20));
    harness.send(&json!({ "op": "cancel", "session": "s", "gen": 5 }));
    let reply = harness.receive();
    assert_eq!(reply["id"], 1);
    assert_eq!(reply["cancelled"], "superseded");
    let health = harness.call(&json!({ "id": 2, "op": "health" }));
    assert_eq!(health["id"], 2);
    harness.finish();
}

#[test]
fn a_cancel_that_arrives_first_skips_the_job() {
    let mut harness = Harness::start();
    harness.open("s");
    harness.send(&json!({ "op": "cancel", "session": "s", "gen": 9 }));
    let reply = harness.call(&json!({
        "id": 1, "op": "complete", "session": "s", "gen": 9, "before": "", "prefix": "jump"
    }));
    assert_eq!(reply["cancelled"], "superseded");
    let log = harness.finish();
    assert_eq!(log, vec!["persist"]);
}

#[test]
fn an_expired_deadline_skips_the_job() {
    let mut harness = Harness::start();
    harness.open("s");
    harness.send(&json!({
        "id": 1, "op": "complete", "session": "s", "gen": 1, "before": "", "prefix": "slow"
    }));
    std::thread::sleep(Duration::from_millis(20));
    harness.send(&json!({ "op": "cancel", "session": "s", "gen": 1 }));
    // Queued behind the cancelled job with no time to spare.
    harness.send(&json!({
        "id": 2, "op": "complete", "session": "s", "gen": 2, "before": "", "prefix": "jump",
        "deadlineMs": 0
    }));
    let mut replies = [harness.receive(), harness.receive()];
    replies.sort_by_key(|reply| reply["id"].as_u64());
    assert_eq!(replies[1]["cancelled"], "deadline");
    harness.finish();
}

#[test]
fn learning_ops_reach_the_engine_in_order() {
    let mut harness = Harness::start();
    harness.open("s");
    for (id, request) in [
        json!({ "op": "painted", "session": "s", "before": "", "prefix": "jump", "suffix": "ed" }),
        json!({ "op": "feedback", "session": "s", "before": "", "prefix": "jump", "suffix": "ed", "accepted": true }),
        json!({ "op": "observe", "session": "s", "prompt": "hello there" }),
        json!({ "op": "warm", "session": "s", "before": "hello " }),
    ]
    .into_iter()
    .enumerate()
    {
        let mut request = request;
        request["id"] = json!(id);
        let reply = harness.call(&request);
        assert_eq!(reply["ok"], true, "{reply}");
    }
    let log = harness.finish();
    assert_eq!(
        log,
        vec![
            "painted jumped",
            "feedback jumped true",
            "observe hello there",
            "warm hello ",
            "persist"
        ]
    );
}

#[test]
fn close_persists_and_forgets_the_session() {
    let mut harness = Harness::start();
    harness.open("s");
    let closed = harness.call(&json!({ "id": 1, "op": "close", "session": "s" }));
    assert_eq!(closed["ok"], true);
    let after = harness.call(&json!({
        "id": 2, "op": "complete", "session": "s", "gen": 1, "before": "", "prefix": "jump"
    }));
    assert_eq!(after["ok"], false);
    let log = harness.finish();
    assert_eq!(log, vec!["persist"]);
}

#[test]
fn sessions_are_independent() {
    let mut harness = Harness::start();
    harness.open("a");
    harness.open("b");
    harness.send(&json!({
        "id": 1, "op": "complete", "session": "a", "gen": 1, "before": "", "prefix": "slow"
    }));
    // Session b answers while session a is still busy.
    let reply = harness.call(&json!({
        "id": 2, "op": "complete", "session": "b", "gen": 1, "before": "", "prefix": "jump"
    }));
    assert_eq!(reply["id"], 2);
    assert_eq!(reply["suffix"], "ed");
    harness.send(&json!({ "op": "cancel", "session": "a", "gen": 1 }));
    assert_eq!(harness.receive()["id"], 1);
    harness.finish();
}

#[test]
fn a_failed_model_is_reported_and_refuses_work() {
    let mut harness = Harness::start();
    let opened = harness.call(&json!({
        "id": 1, "op": "open", "session": "s", "modelDir": "missing", "stateDir": "d"
    }));
    assert_eq!(opened["ok"], true);
    let reply = harness.call(&json!({
        "id": 2, "op": "complete", "session": "s", "gen": 1, "before": "", "prefix": "jump"
    }));
    assert_eq!(reply["ok"], false);
    assert!(reply["error"].as_str().unwrap().contains("no weights"));
    let health = harness.call(&json!({ "id": 3, "op": "health" }));
    assert!(health["model"].as_str().unwrap().starts_with("failed: "));
    harness.finish();
}

#[test]
fn bad_requests_get_an_error_with_their_id() {
    let mut harness = Harness::start();
    let unknown = harness.call(&json!({ "id": 5, "op": "explode" }));
    assert_eq!(unknown["id"], 5);
    assert_eq!(unknown["ok"], false);
    let no_session = harness.call(&json!({
        "id": 6, "op": "observe", "session": "nope", "prompt": "x"
    }));
    assert_eq!(no_session["ok"], false);
    harness.finish();
}

#[test]
fn end_of_input_persists_every_session() {
    let mut harness = Harness::start();
    harness.open("a");
    harness.open("b");
    let log = harness.finish();
    assert_eq!(log, vec!["persist", "persist"]);
}
