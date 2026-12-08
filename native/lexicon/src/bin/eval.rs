//! Offline replay of the private prompt history: trains on the first 80% of
//! prompts by time and simulates typing every prose word of the last 20%
//! letter by letter. Thresholds and n-gram settings are tuned on the last fifth
//! of the training period only; the held-out prompts are touched once.
//!
//! Usage: lexicon-eval <prompts.jsonl> <common-en.json> [--quick]
//! Prints a Markdown report; it contains aggregate numbers only, no prompt text.

use std::time::Instant;

use ghost_lexicon::engine::{Engine, EngineConfig, Mode};
use ghost_lexicon::ngram::{NgramConfig, Smoothing};
use ghost_lexicon::prose::{Token, tokens};
use ghost_lexicon::text::normalize_word;
use ghost_lexicon::trie::CommonTrie;
use serde_json::Value;

struct Prompt {
    ts: f64,
    text: String,
    vietnamese: bool,
}

/// Milliseconds since the epoch for `YYYY-MM-DDTHH:MM:SS(.fff)Z`.
fn parse_ts(s: &str) -> Option<f64> {
    let num = |a: usize, b: usize| s.get(a..b)?.parse::<i64>().ok();
    let (y, m, d) = (num(0, 4)?, num(5, 7)?, num(8, 10)?);
    let (hh, mm, ss) = (num(11, 13)?, num(14, 16)?, num(17, 19)?);
    let ms = if s.as_bytes().get(19) == Some(&b'.') {
        num(20, 23).unwrap_or(0)
    } else {
        0
    };
    let (y2, m2) = if m <= 2 { (y - 1, m + 9) } else { (y, m - 3) };
    let era = y2.div_euclid(400);
    let yoe = y2 - era * 400;
    let doy = (153 * m2 + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some((((days * 24 + hh) * 60 + mm) * 60 + ss) as f64 * 1000.0 + ms as f64)
}

/// Whether the text has letters that occur in Vietnamese but not in English or
/// common Western European text.
fn is_vietnamese(text: &str) -> bool {
    text.chars()
        .any(|c| matches!(c, 'ă' | 'Ă' | 'đ' | 'Đ' | 'ơ' | 'Ơ' | 'ư' | 'Ư' | 'Ạ'..='ỹ'))
}

/// At one prefix length: whether the dictionary's suggestion was right, and
/// whether the n-gram suggestion was right with its confidence (`None`: no suggestion).
type State = (Option<bool>, Option<(bool, f64)>);

/// One prose word of a held-out prompt and what each tier offered at every prefix length.
struct WordTrace {
    chars: usize,
    /// Per prefix length k (from 2): (dictionary correct?, n-gram (correct?, confidence)).
    states: Vec<State>,
}

struct Metrics {
    words: usize,
    chars: usize,
    states: usize,
    shown: usize,
    correct: usize,
    saved: usize,
    wrong: usize,
}

impl Metrics {
    fn new() -> Self {
        Metrics {
            words: 0,
            chars: 0,
            states: 0,
            shown: 0,
            correct: 0,
            saved: 0,
            wrong: 0,
        }
    }
    fn utility(&self) -> f64 {
        self.saved as f64 - 2.0 * self.wrong as f64
    }
    fn row(&self, name: &str) -> String {
        let pct = |a: usize, b: usize| {
            if b == 0 {
                0.0
            } else {
                100.0 * a as f64 / b as f64
            }
        };
        format!(
            "| {name} | {} | {} | {:.1}% | {:.1}% | {:.1}% | {:.1} |",
            self.words,
            self.states,
            pct(self.shown, self.states),
            pct(self.correct, self.shown),
            pct(self.saved, self.chars),
            if self.words == 0 {
                0.0
            } else {
                100.0 * self.wrong as f64 / self.words as f64
            },
        )
    }
}

/// Replays traces under a show/accept rule: typing stops at the first correct suggestion.
fn score(traces: &[WordTrace], rule: impl Fn(&State) -> Option<bool>) -> Metrics {
    let mut m = Metrics::new();
    for t in traces {
        m.words += 1;
        m.chars += t.chars;
        for (i, state) in t.states.iter().enumerate() {
            m.states += 1;
            match rule(state) {
                Some(true) => {
                    m.shown += 1;
                    m.correct += 1;
                    m.saved += t.chars - (i + 2);
                    break;
                }
                Some(false) => {
                    m.shown += 1;
                    m.wrong += 1;
                }
                None => {}
            }
        }
    }
    m
}

struct Word {
    start: usize,
    end: usize,
    word: String,
}

fn prose_words(text: &str) -> (Vec<char>, Vec<Word>) {
    let (chars, toks) = tokens(text);
    let words = toks
        .into_iter()
        .filter_map(|t| match t {
            Token::Prose(w) => Some(Word {
                start: w.start,
                end: w.end,
                word: w.word,
            }),
            Token::Rejected { .. } => None,
        })
        .collect();
    (chars, words)
}

fn before_text(chars: &[char], start: usize) -> String {
    let from = start.saturating_sub(2000);
    chars[from..start].iter().collect()
}

fn train(engine: &mut Engine, prompts: &[Prompt]) {
    for p in prompts {
        engine.learn(&p.text, p.ts);
    }
}

/// Records both tiers' answers at every prefix of every held-out word, learning each prompt after it is typed.
fn trace(engine: &mut Engine, prompts: &[Prompt]) -> Vec<(bool, WordTrace)> {
    let mut out = Vec::new();
    for p in prompts {
        let (chars, words) = prose_words(&p.text);
        for w in &words {
            let len = w.end - w.start;
            if len < 3 {
                continue;
            }
            let before = before_text(&chars, w.start);
            let mut states = Vec::new();
            for k in 2..len {
                let prefix: String = chars[w.start..w.start + k].iter().collect();
                let (d, n) = engine.probe(&before, &prefix, p.ts);
                let ok = |suffix: &str| normalize_word(&format!("{prefix}{suffix}")) == w.word;
                states.push((d.as_deref().map(ok), n.map(|(s, c)| (ok(&s), c))));
            }
            out.push((p.vietnamese, WordTrace { chars: len, states }));
        }
        engine.learn(&p.text, p.ts);
    }
    out
}

/// Live replay with the final configuration: real lookups, acceptances fed back, latency measured.
fn replay(engine: &mut Engine, prompts: &[Prompt]) -> (Metrics, Metrics, Vec<u64>) {
    let (mut en, mut vi) = (Metrics::new(), Metrics::new());
    let mut latency = Vec::new();
    for p in prompts {
        let (chars, words) = prose_words(&p.text);
        let m = if p.vietnamese { &mut vi } else { &mut en };
        for w in &words {
            let len = w.end - w.start;
            if len < 3 {
                continue;
            }
            m.words += 1;
            m.chars += len;
            let before = before_text(&chars, w.start);
            for k in 2..len {
                let prefix: String = chars[w.start..w.start + k].iter().collect();
                m.states += 1;
                let t0 = Instant::now();
                let s = engine.lookup(&before, &prefix, p.ts);
                latency.push(t0.elapsed().as_nanos() as u64);
                let Some(s) = s else { continue };
                m.shown += 1;
                if normalize_word(&format!("{prefix}{}", s.suffix)) == w.word {
                    m.correct += 1;
                    m.saved += len - k;
                    engine.accept(&prefix, &s.suffix, p.ts);
                    break;
                }
                m.wrong += 1;
            }
        }
        engine.learn(&p.text, p.ts);
    }
    (en, vi, latency)
}

/// Precision when shown that the high-precision operating point must reach on the tuning split.
const PRECISION_TARGET: f64 = 0.85;

fn percentile(sorted: &[u64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize] as f64 / 1000.0
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: lexicon-eval <prompts.jsonl> <common-en.json> [--quick]");
        std::process::exit(2);
    }
    let quick = args.iter().any(|a| a == "--quick");
    let mut prompts: Vec<Prompt> = std::fs::read_to_string(&args[1])
        .expect("read corpus")
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter_map(|v| {
            let text = v["text"].as_str()?.to_string();
            Some(Prompt {
                ts: parse_ts(v["ts"].as_str()?)?,
                vietnamese: is_vietnamese(&text),
                text,
            })
        })
        .collect();
    prompts.sort_by(|a, b| a.ts.total_cmp(&b.ts));
    let common: Value =
        serde_json::from_str(&std::fs::read_to_string(&args[2]).expect("read common")).unwrap();
    let entries: Vec<(String, f64)> = common
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            (
                normalize_word(e[0].as_str().unwrap()),
                e[1].as_f64().unwrap(),
            )
        })
        .collect();
    let trie = CommonTrie::new(entries);

    let n = prompts.len();
    let test_start = n * 8 / 10;
    let tune_start = test_start * 8 / 10;
    let (train_rows, test_rows) = prompts.split_at(test_start);
    let (fit_rows, tune_rows) = train_rows.split_at(tune_start);
    println!("# Tier-1 offline evaluation\n");
    println!(
        "Prompts: {n} (train {test_start}, held-out {}; tuning fit {tune_start}, tuning {}). Vietnamese-containing prompts: {} in train, {} held out.\n",
        n - test_start,
        test_start - tune_start,
        train_rows.iter().filter(|p| p.vietnamese).count(),
        test_rows.iter().filter(|p| p.vietnamese).count(),
    );

    // Tuning: n-gram settings and thresholds on the tuning split only.
    let mut grid = Vec::new();
    let alphas: &[f64] = if quick {
        &[3000.0]
    } else {
        &[300.0, 3000.0, 30000.0]
    };
    let mus: &[f64] = if quick { &[0.05] } else { &[0.0, 0.05, 0.15] };
    for &smoothing in &[
        Smoothing::WittenBell,
        Smoothing::Absolute,
        Smoothing::KneserNey,
    ] {
        let discounts: &[f64] = if smoothing == Smoothing::WittenBell || quick {
            &[0.75]
        } else {
            &[0.5, 0.8, 0.9]
        };
        for &discount in discounts {
            for &prior_weight in alphas {
                for &cache_weight in mus {
                    grid.push(NgramConfig {
                        smoothing,
                        discount,
                        prior_weight,
                        cache_weight,
                        ..NgramConfig::default()
                    });
                }
            }
        }
    }
    let thresholds: Vec<f64> = (1..16)
        .map(|i| i as f64 * 0.05)
        .chain((80..100).map(|i| i as f64 * 0.01))
        .collect();
    println!("## Tuning (tuning split)\n");
    println!(
        "Operating points: *utility* maximizes characters saved - 2 x false suggestions; *high-precision* maximizes characters saved subject to precision when shown >= {:.0}%.\n",
        PRECISION_TARGET * 100.0
    );
    println!(
        "| smoothing | D | prior weight | cache weight | n-gram utility (threshold) | n-gram high-precision saved (threshold) | combined utility (threshold) | combined high-precision saved (threshold) |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    // (value, config, threshold) for: n-gram utility, n-gram high-precision, combined utility, combined high-precision.
    let mut best: [Option<(f64, NgramConfig, f64)>; 4] = [None; 4];
    let mut dictionary_tuning: Option<Metrics> = None;
    for cfg in &grid {
        let mut engine = Engine::new(
            trie.clone(),
            EngineConfig {
                ngram: *cfg,
                ..EngineConfig::default()
            },
        );
        train(&mut engine, fit_rows);
        let traces: Vec<WordTrace> = trace(&mut engine, tune_rows)
            .into_iter()
            .map(|(_, t)| t)
            .collect();
        dictionary_tuning.get_or_insert_with(|| score(&traces, |s| s.0));
        let mut local = [(f64::MIN, f64::NAN); 4];
        for &tau in &thresholds {
            let ngram = score(&traces, |s| {
                s.1.filter(|(_, c)| *c >= tau).map(|(ok, _)| ok)
            });
            let combined = score(&traces, |s| {
                s.0.or(s.1.filter(|(_, c)| *c >= tau).map(|(ok, _)| ok))
            });
            for (k, m) in [(0, &ngram), (2, &combined)] {
                if m.utility() > local[k].0 {
                    local[k] = (m.utility(), tau);
                }
                let precision = m.correct as f64 / m.shown.max(1) as f64;
                if precision >= PRECISION_TARGET && m.saved as f64 > local[k + 1].0 {
                    local[k + 1] = (m.saved as f64, tau);
                }
            }
        }
        let cell = |(v, t): (f64, f64)| {
            if t.is_nan() {
                "-".to_string()
            } else {
                format!("{v:.0} ({t:.2})")
            }
        };
        println!(
            "| {:?} | {} | {} | {} | {} | {} | {} | {} |",
            cfg.smoothing,
            cfg.discount,
            cfg.prior_weight,
            cfg.cache_weight,
            cell(local[0]),
            cell(local[1]),
            cell(local[2]),
            cell(local[3])
        );
        for k in 0..4 {
            if !local[k].1.is_nan() && best[k].as_ref().is_none_or(|b| local[k].0 > b.0) {
                best[k] = Some((local[k].0, *cfg, local[k].1));
            }
        }
    }
    let dict = dictionary_tuning.unwrap();
    println!(
        "
Dictionary on the tuning split: utility {:.0}, saved {}, precision {:.1}%.
",
        dict.utility(),
        dict.saved,
        100.0 * dict.correct as f64 / dict.shown.max(1) as f64
    );
    let chosen = best.map(|b| b.expect("a feasible operating point"));
    for (name, (_, cfg, tau)) in [
        "n-gram utility",
        "n-gram high-precision",
        "combined utility",
        "combined high-precision",
    ]
    .iter()
    .zip(chosen)
    {
        println!(
            "- {name}: {:?}, D {}, prior weight {}, cache weight {}, threshold {tau:.2}",
            cfg.smoothing, cfg.discount, cfg.prior_weight, cfg.cache_weight
        );
    }
    println!();

    // Held-out evaluation, once per tier, with the tuned settings.
    println!(
        "## Held-out results (last 20% of prompts, online learning, accept-when-correct)
"
    );
    println!(
        "| tier | words | keystroke states | shown | precision when shown | chars saved | false per 100 words |"
    );
    println!("|---|---|---|---|---|---|---|");
    let ngram = |(_, cfg, tau): (f64, NgramConfig, f64)| EngineConfig {
        mode: Mode::Ngram,
        ngram: cfg,
        ngram_threshold: tau,
        ..EngineConfig::default()
    };
    let combined = |(_, cfg, tau): (f64, NgramConfig, f64)| EngineConfig {
        mode: Mode::Combined,
        ngram: cfg,
        combined_threshold: tau,
        ..EngineConfig::default()
    };
    let tiers = [
        (
            "(a) dictionary (JS parity)",
            EngineConfig {
                mode: Mode::Dictionary,
                ..EngineConfig::default()
            },
        ),
        ("(b) n-gram, utility", ngram(chosen[0])),
        ("(b) n-gram, high-precision", ngram(chosen[1])),
        ("(c) combined, utility", combined(chosen[2])),
        ("(c) combined, high-precision", combined(chosen[3])),
    ];
    let mut latency_rows = Vec::new();
    for (name, config) in tiers {
        let mut engine = Engine::new(trie.clone(), config);
        train(&mut engine, train_rows);
        let (en, vi, mut latency) = replay(&mut engine, test_rows);
        println!("{}", en.row(&format!("{name}, English-dominant")));
        println!("{}", vi.row(&format!("{name}, Vietnamese-containing")));
        latency.sort_unstable();
        latency_rows.push(format!(
            "| {name} | {} | {:.1} | {:.1} | {:.1} | {:.1} |",
            latency.len(),
            percentile(&latency, 0.5),
            percentile(&latency, 0.95),
            percentile(&latency, 0.99),
            percentile(&latency, 1.0)
        ));
    }
    println!("\n## Native lookup latency (µs per lookup, release build, one thread)\n");
    println!("| tier | lookups | p50 | p95 | p99 | max |");
    println!("|---|---|---|---|---|---|");
    for row in latency_rows {
        println!("{row}");
    }
}
