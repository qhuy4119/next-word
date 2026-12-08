//! Round-trip latency of the built sidecar over real pipes.
//!
//! `cargo run --release -p next-word-sidecar --example bench -- <model_dir>`
//! (build the release binary first: `cargo build --release -p next-word-sidecar`).
//!
//! Scenarios: `health` (answered by the reader thread, so pure pipe and
//! framing cost) and `complete` replayed keystroke by keystroke over fixed
//! public sentences, each request awaited before the next. Concurrency runs N
//! client threads at once, either N sessions in one process or one session in
//! each of N processes (one Claude Code window each).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use next_word_sidecar::client::Client;
use serde_json::json;

const HEALTH_ROUNDS: usize = 2000;

/// Public-domain-style sentences; never the private prompt corpus.
const SENTENCES: &[&str] = &[
    "Please update the documentation so that the installation steps mention the new configuration file.",
    "Can you explain why the integration tests started failing after yesterday's dependency upgrade?",
    "I would like to refactor the authentication module before we deploy the release to production.",
    "Write a short summary of the changes and include the benchmark results in the pull request description.",
    "Investigate whether the cache invalidation happens before or after the background worker finishes.",
    "Make sure the error message tells the user which setting is missing and where to change it.",
];

fn binary() -> PathBuf {
    let exe = std::env::current_exe().expect("current exe");
    let profile_dir = exe
        .parent()
        .and_then(Path::parent)
        .expect("examples dir sits under the profile dir");
    profile_dir.join(format!("next-word-sidecar{}", std::env::consts::EXE_SUFFIX))
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let rank = (fraction * (sorted.len() - 1) as f64).round() as usize;
    sorted[rank.min(sorted.len() - 1)]
}

#[derive(Default)]
struct Samples {
    round_trip: Vec<f64>,
    server: Vec<f64>,
    engine: Vec<f64>,
    shown: usize,
}

impl Samples {
    fn merge(&mut self, other: Self) {
        self.round_trip.extend(other.round_trip);
        self.server.extend(other.server);
        self.engine.extend(other.engine);
        self.shown += other.shown;
    }

    fn row(mut self, label: &str) -> String {
        for list in [&mut self.round_trip, &mut self.server, &mut self.engine] {
            list.sort_by(f64::total_cmp);
        }
        let engine = if self.engine.is_empty() {
            "-".to_owned()
        } else {
            format!(
                "{:.2} / {:.2}",
                percentile(&self.engine, 0.5),
                percentile(&self.engine, 0.95)
            )
        };
        format!(
            "| {label} | {} | {:.3} / {:.3} | {:.3} / {:.3} | {engine} | {} |",
            self.round_trip.len(),
            percentile(&self.round_trip, 0.5),
            percentile(&self.round_trip, 0.95),
            percentile(&self.server, 0.5),
            percentile(&self.server, 0.95),
            self.shown,
        )
    }
}

fn health_rounds(client: &mut Client) -> Samples {
    let mut samples = Samples::default();
    for _ in 0..HEALTH_ROUNDS {
        let started = Instant::now();
        let reply = client.call(json!({ "op": "health" })).unwrap();
        samples
            .round_trip
            .push(started.elapsed().as_secs_f64() * 1000.0);
        samples.server.push(reply["ms"].as_f64().unwrap());
    }
    samples
}

/// Every prefix of two or more letters at the end of each word, as typed.
fn keystrokes() -> Vec<(String, String)> {
    let mut queries = Vec::new();
    for sentence in SENTENCES {
        let mut word_start = 0;
        for (index, c) in sentence.char_indices() {
            if !c.is_alphabetic() {
                word_start = index + c.len_utf8();
                continue;
            }
            let end = index + c.len_utf8();
            if sentence[word_start..end].chars().count() >= 2 {
                queries.push((
                    sentence[..word_start].to_owned(),
                    sentence[word_start..end].to_owned(),
                ));
            }
        }
    }
    queries
}

fn complete_rounds(client: &mut Client, session: &str) -> Samples {
    let mut samples = Samples::default();
    for (generation, (before, prefix)) in keystrokes().into_iter().enumerate() {
        let started = Instant::now();
        let reply = client
            .call(json!({
                "op": "complete", "session": session, "gen": generation,
                "before": before, "prefix": prefix,
            }))
            .unwrap();
        samples
            .round_trip
            .push(started.elapsed().as_secs_f64() * 1000.0);
        samples.server.push(reply["ms"].as_f64().unwrap());
        if let Some(engine) = reply["engineMs"].as_f64() {
            samples.engine.push(engine);
        }
        if reply["suffix"].is_string() {
            samples.shown += 1;
        }
    }
    samples
}

fn state_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ghost-bench-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn ready_client(sessions: &[String], model: &Path) -> Client {
    let mut client = Client::spawn(&binary()).unwrap();
    for session in sessions {
        client
            .open_ready(
                session,
                model,
                &state_dir(session),
                Duration::from_secs(120),
            )
            .unwrap();
        // Scores the head once so the samples measure steady typing.
        client
            .call(json!({
                "op": "complete", "session": session, "gen": 0, "before": "", "prefix": "he",
            }))
            .unwrap();
    }
    client
}

/// `sessions` sessions in one process over one pipe pair: each keystroke is
/// sent to every session at once and all replies are collected before the
/// next, as simultaneous typists sharing a process would load it.
fn sessions_in_one_process(sessions: usize, model: &Path) -> (Samples, Option<f64>) {
    let names: Vec<String> = (0..sessions).map(|i| format!("s{i}")).collect();
    let mut client = ready_client(&names, model);
    let mut samples = Samples::default();
    let queries = keystrokes();
    for (generation, (before, prefix)) in queries.iter().enumerate() {
        let mut sent = Vec::new();
        for name in &names {
            let at = Instant::now();
            let id = client
                .send(
                    json!({
                        "op": "complete", "session": name, "gen": generation + 1,
                        "before": before, "prefix": prefix,
                    }),
                    true,
                )
                .unwrap();
            sent.push((id, at));
        }
        for _ in 0..names.len() {
            let reply = client.receive().unwrap();
            let id = reply["id"].as_u64();
            let at = sent.iter().find(|(sent_id, _)| *sent_id == id).unwrap().1;
            samples.round_trip.push(at.elapsed().as_secs_f64() * 1000.0);
            samples.server.push(reply["ms"].as_f64().unwrap());
            if let Some(engine) = reply["engineMs"].as_f64() {
                samples.engine.push(engine);
            }
            if reply["suffix"].is_string() {
                samples.shown += 1;
            }
        }
    }
    let rss = client.call(json!({ "op": "health" })).unwrap()["rssMb"].as_f64();
    client.finish().unwrap();
    (samples, rss)
}

fn processes(count: usize, model: &Path) -> (Samples, Vec<f64>) {
    let handles: Vec<_> = (0..count)
        .map(|index| {
            let model = model.to_owned();
            std::thread::spawn(move || {
                let name = format!("p{index}");
                let mut client = ready_client(std::slice::from_ref(&name), &model);
                let samples = complete_rounds(&mut client, &name);
                let rss = client.call(json!({ "op": "health" })).unwrap()["rssMb"]
                    .as_f64()
                    .unwrap_or(f64::NAN);
                client.finish().unwrap();
                (samples, rss)
            })
        })
        .collect();
    let mut merged = Samples::default();
    let mut rss = Vec::new();
    for handle in handles {
        let (samples, one) = handle.join().unwrap();
        merged.merge(samples);
        rss.push(one);
    }
    (merged, rss)
}

fn main() {
    let Some(model) = std::env::args_os().nth(1).map(PathBuf::from) else {
        eprintln!("usage: cargo run --release -p next-word-sidecar --example bench -- <model_dir>");
        std::process::exit(2);
    };
    assert!(
        binary().is_file(),
        "build the sidecar first: {}",
        binary().display()
    );
    println!("binary: {}", binary().display());
    println!("keystrokes per session: {}", keystrokes().len());
    println!(
        "| scenario | n | round trip p50 / p95 ms | in sidecar p50 / p95 ms | engine p50 / p95 ms | shown |"
    );
    println!("|---|---|---|---|---|---|");

    let mut idle = Client::spawn(&binary()).unwrap();
    println!("{}", health_rounds(&mut idle).row("health, no session"));
    idle.finish().unwrap();

    let mut one = ready_client(&["solo".to_owned()], &model);
    println!(
        "{}",
        health_rounds(&mut one).row("health, 1 session loaded")
    );
    let solo = complete_rounds(&mut one, "solo");
    let solo_rss = one.call(json!({ "op": "health" })).unwrap()["rssMb"].as_f64();
    one.finish().unwrap();
    println!("{}", solo.row("complete, 1 session"));

    let (shared, shared_rss) = sessions_in_one_process(4, &model);
    println!(
        "{}",
        shared.row("complete, 4 sessions in 1 process (lockstep)")
    );

    let (separate, separate_rss) = processes(4, &model);
    println!("{}", separate.row("complete, 4 processes x 1 session"));

    println!();
    println!(
        "rss MiB: 1 session {solo_rss:?}; 4 sessions in 1 process {shared_rss:?}; 4 processes {separate_rss:?}"
    );
}
