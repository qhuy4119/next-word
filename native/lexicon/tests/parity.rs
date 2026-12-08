//! Replays the operations recorded by `scripts/eval-lexicon-parity.mjs` against
//! the Rust dictionary and requires identical lookups, learned words and state.

use ghost_lexicon::dict::{Dictionary, PairStats, Policy, WordStats};
use ghost_lexicon::prose::words_from_prompt;
use serde_json::Value;

fn common() -> Vec<(String, f64)> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../src/dictionary/common-en.json"
    );
    let raw: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    raw.as_array()
        .unwrap()
        .iter()
        .map(|e| (e[0].as_str().unwrap().to_string(), e[1].as_f64().unwrap()))
        .collect()
}

fn policy(v: &Value) -> Policy {
    let mut p = Policy::default();
    if let Some(x) = v.get("minPrefix") {
        p.min_prefix = x.as_u64().unwrap() as usize;
    }
    if let Some(x) = v.get("minShare") {
        p.min_share = x.as_f64().unwrap();
    }
    if let Some(x) = v.get("minMargin") {
        p.min_margin = x.as_f64().unwrap();
    }
    if let Some(x) = v.get("maxWords") {
        p.max_words = x.as_u64().unwrap() as usize;
    }
    if let Some(x) = v.get("maxPairs") {
        p.max_pairs = x.as_u64().unwrap() as usize;
    }
    p
}

fn count(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}

/// Decayed counts may differ in the last bit: `2 ** x` in V8 and `exp2` here
/// are both faithfully but not always identically rounded.
fn close(a: f64, b: f64) -> bool {
    a == b || (a - b).abs() <= 1e-12 * a.abs().max(b.abs())
}

#[test]
fn matches_javascript_dictionary() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/parity.json");
    let fixtures: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let common = common();
    let (mut lookups, mut shown, mut mismatches) = (0, 0, Vec::new());
    for (index, scenario) in fixtures["scenarios"].as_array().unwrap().iter().enumerate() {
        let mut d = Dictionary::from_common_entries(
            common.iter().map(|(w, f)| (w.as_str(), *f)),
            policy(&scenario["policy"]),
        );
        for op in scenario["ops"].as_array().unwrap() {
            match op[0].as_str().unwrap() {
                "words" => {
                    let expected: Vec<String> = op[2]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|w| w.as_str().unwrap().to_string())
                        .collect();
                    let got = words_from_prompt(op[1].as_str().unwrap());
                    if got != expected {
                        mismatches.push(format!(
                            "scenario {index} words {:?}: got {got:?} expected {expected:?}",
                            op[1]
                        ));
                    }
                }
                "learn" => d.learn_prompt(op[1].as_str().unwrap(), op[2].as_f64().unwrap()),
                "accept" => d.accept(
                    op[1].as_str().unwrap(),
                    op[2].as_str().unwrap(),
                    op[3].as_f64().unwrap(),
                ),
                "lookup" => {
                    lookups += 1;
                    let got = d.lookup(op[1].as_str().unwrap(), op[2].as_f64().unwrap());
                    let expected = op[3].as_str().map(str::to_string);
                    shown += expected.is_some() as usize;
                    if got != expected {
                        mismatches.push(format!(
                            "scenario {index} lookup {:?} at {}: got {got:?} expected {expected:?}",
                            op[1], op[2]
                        ));
                    }
                }
                other => panic!("unknown op {other}"),
            }
        }
        let now = scenario["final"]["now"].as_f64().unwrap();
        let state = d.snapshot(now).clone();
        let expected = &scenario["final"]["state"];
        let words = expected["words"].as_array().unwrap();
        assert_eq!(
            state.words.len(),
            words.len(),
            "scenario {index} word count"
        );
        for w in words {
            let got = state
                .words
                .get(w["word"].as_str().unwrap())
                .unwrap_or_else(|| panic!("scenario {index} missing {w}"));
            let want = WordStats {
                prompt_count: count(&w["promptCount"]),
                use_count: w.get("useCount").and_then(Value::as_f64),
                uses_estimated: w.get("usesEstimated").is_some(),
                updated_at: w["updatedAt"].as_f64().unwrap(),
            };
            assert!(
                close(got.prompt_count, want.prompt_count),
                "scenario {index} word {w}: {got:?}"
            );
            assert_eq!(
                (got.use_count, got.uses_estimated, got.updated_at),
                (want.use_count, want.uses_estimated, want.updated_at),
                "scenario {index} word {w}"
            );
        }
        let pairs = expected["pairs"].as_array().unwrap();
        assert_eq!(
            state.pair_count(),
            pairs.len(),
            "scenario {index} pair count"
        );
        for p in pairs {
            let got = &state.pairs[p["prefix"].as_str().unwrap()][p["word"].as_str().unwrap()];
            let want = PairStats {
                accept_count: count(&p["acceptCount"]),
                updated_at: p["updatedAt"].as_f64().unwrap(),
            };
            assert!(
                close(got.accept_count, want.accept_count) && got.updated_at == want.updated_at,
                "scenario {index} pair {p}: {got:?}"
            );
        }
        match expected.get("archivedUsage") {
            None => assert!(
                state.archived_usage.is_none(),
                "scenario {index} archived usage"
            ),
            Some(a) => {
                let got = state.archived_usage.unwrap();
                assert_eq!(got.count, a["count"].as_f64().unwrap());
                assert_eq!(got.estimated, a.get("estimated").is_some());
            }
        }
    }
    eprintln!(
        "{lookups} lookups, {shown} with a suggestion, {} mismatches",
        mismatches.len()
    );
    assert!(
        mismatches.is_empty(),
        "{} mismatches:\n{}",
        mismatches.len(),
        mismatches
            .iter()
            .take(30)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
