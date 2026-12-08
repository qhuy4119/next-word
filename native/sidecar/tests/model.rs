//! The built binary over real pipes with the real model. Skipped unless
//! `NEXT_WORD_MODEL_DIR` names a folder holding the model files.

use std::path::{Path, PathBuf};
use std::time::Duration;

use next_word_sidecar::client::Client;
use serde_json::json;

fn model_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("NEXT_WORD_MODEL_DIR")?);
    dir.join("SmolLM2-135M.Q8_0.gguf").is_file().then_some(dir)
}

fn state_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("next-word-sidecar-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn completes_learns_and_persists_with_the_real_model() {
    let Some(model) = model_dir() else {
        eprintln!("skipped: NEXT_WORD_MODEL_DIR does not name a model directory");
        return;
    };
    let state = state_dir("model");
    let mut client = Client::spawn(Path::new(env!("CARGO_BIN_EXE_next-word-sidecar"))).unwrap();
    client
        .open_ready("s", &model, &state, Duration::from_secs(120))
        .unwrap();

    let observed = client
        .call(json!({ "op": "observe", "session": "s", "prompt": "Please deploy the staging build." }))
        .unwrap();
    assert_eq!(observed["ok"], true);

    let mut shown = 0;
    for (generation, (before, prefix)) in [
        ("Can you help me write a ", "fun"),
        ("Please run the unit ", "tes"),
        ("I think we should ", "dep"),
    ]
    .into_iter()
    .enumerate()
    {
        let reply = client
            .call(json!({
                "op": "complete", "session": "s", "gen": generation,
                "before": before, "prefix": prefix, "deadlineMs": 30_000,
            }))
            .unwrap();
        assert_eq!(reply["ok"], true, "{reply}");
        assert_eq!(reply["gen"], generation);
        assert!(reply["ms"].as_f64().unwrap() > 0.0);
        if let Some(suffix) = reply["suffix"].as_str() {
            assert!(!suffix.is_empty());
            assert!((0.0..=1.0).contains(&reply["confidence"].as_f64().unwrap()));
            shown += 1;
            let painted = client
                .call(json!({
                    "op": "painted", "session": "s", "before": before,
                    "prefix": prefix, "suffix": suffix,
                }))
                .unwrap();
            assert_eq!(painted["ok"], true);
        }
    }
    assert!(shown > 0, "the model completed none of the obvious words");

    let health = client.call(json!({ "op": "health" })).unwrap();
    assert_eq!(health["model"], "ready");
    assert!(health["rssMb"].as_f64().unwrap() > 50.0);

    let status = client.finish().unwrap();
    assert!(status.success());
    assert!(
        state.join("memory.json").is_file(),
        "end of input did not persist"
    );
    let _ = std::fs::remove_dir_all(&state);
}

#[test]
fn a_bad_model_directory_reports_failure_and_exits_cleanly() {
    let state = state_dir("bad");
    let mut client = Client::spawn(Path::new(env!("CARGO_BIN_EXE_next-word-sidecar"))).unwrap();
    let error = client
        .open_ready("s", &state.join("nowhere"), &state, Duration::from_secs(30))
        .unwrap_err();
    assert!(format!("{error:#}").contains("failed"), "{error:#}");
    assert!(client.finish().unwrap().success());
    let _ = std::fs::remove_dir_all(&state);
}
