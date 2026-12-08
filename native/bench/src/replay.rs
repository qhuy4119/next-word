//! Replay held-out prompts through the engine the way the editor calls it:
//! each prose word is typed letter by letter, and from the second letter on
//! every keystroke asks for a completion of `before` + prefix. The first
//! correct suggestion is accepted (the rest of the word is skipped); a wrong
//! one is typed past.

use std::{
    io::{BufRead as _, BufWriter, Write as _},
    path::Path,
    time::Instant,
};

use anyhow::Context as _;
use ghost_predictor::{
    Config, Predictor as _, Query,
    prose::{is_letter, prose_words},
    smollm::bench::{Engine, Stats},
};
use serde::{Deserialize, Serialize};

use crate::{args::Args, summary};

/// Editor cap on `before`, in UTF-16 units.
const BEFORE_LIMIT: usize = 2000;
/// Fraction of the corpus (oldest first) used as history; the rest is held out.
const TRAIN_FRACTION: f64 = 0.8;

#[derive(Deserialize)]
struct Row {
    text: String,
}

/// One completion call.
#[derive(Serialize, Deserialize, Clone)]
pub struct Call {
    /// Held-out prompt index.
    pub p: usize,
    /// Word index within the prompt.
    pub w: usize,
    /// Prefix length in chars.
    pub k: usize,
    /// Word length in chars.
    pub n: usize,
    pub ms: f64,
    pub exp: u64,
    pub fwd: u64,
    pub tok: u64,
    pub rst: u64,
    /// Head tokens scored during this call.
    pub head: u64,
    pub suffix: Option<String>,
    pub conf: Option<f32>,
    pub ok: bool,
}

/// The corpus split: history rows and held-out rows, oldest first, with
/// agent-written task briefs and repeats of an earlier row dropped (a repeat
/// sits in the engine's recent-prompt memory and would be copied verbatim).
pub fn load_corpus(path: &Path) -> anyhow::Result<(Vec<String>, Vec<String>)> {
    let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut rows = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for line in std::io::BufReader::new(file).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let row: Row = serde_json::from_str(&line).context("corpus row")?;
        if row.text.trim_start().starts_with("Task:") || !seen.insert(row.text.trim().to_owned()) {
            continue;
        }
        rows.push(row.text);
    }
    let cut = (rows.len() as f64 * TRAIN_FRACTION).round() as usize;
    let held = rows.split_off(cut);
    Ok((rows, held))
}

/// `SplitMix64`: a fixed-seed sampler with no dependencies.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// `count` distinct indices below `total`, ascending.
fn sample(total: usize, count: usize, seed: u64) -> Vec<usize> {
    let mut rng = Rng(seed);
    let mut all: Vec<usize> = (0..total).collect();
    let count = count.min(total);
    for i in 0..count {
        let j = i + (rng.next() % (total - i) as u64) as usize;
        all.swap(i, j);
    }
    let mut picked = all[..count].to_vec();
    picked.sort_unstable();
    picked
}

/// The last [`BEFORE_LIMIT`] UTF-16 units of `text`.
fn editor_tail(text: &str) -> &str {
    let mut units = 0;
    for (at, c) in text.char_indices().rev() {
        units += c.len_utf16();
        if units > BEFORE_LIMIT {
            return &text[at + c.len_utf8()..];
        }
    }
    text
}

pub fn temp_state_dir(tag: &str) -> anyhow::Result<std::path::PathBuf> {
    let dir = std::env::temp_dir().join(format!("ghost-bench-{tag}-{}", std::process::id()));
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

pub fn open_engine(model_dir: &Path, threads: Option<usize>) -> anyhow::Result<Engine> {
    Engine::open(
        &Config {
            state_dir: temp_state_dir("state")?,
            model_dir: Some(model_dir.to_owned()),
            show_threshold: Some(0.15),
        },
        threads,
    )
}

fn delta(after: Stats, before: Stats) -> Stats {
    Stats {
        expansions: after.expansions - before.expansions,
        forwards: after.forwards - before.forwards,
        tokens: after.tokens - before.tokens,
        restores: after.restores - before.restores,
        head_tokens: after.head_tokens - before.head_tokens,
    }
}

pub fn run(args: &Args) -> anyhow::Result<()> {
    let corpus = args.path("corpus")?;
    let model_dir = args.path("model-dir")?;
    let prompts: usize = args.get("prompts", 40)?;
    let seed: u64 = args.get("seed", 7)?;
    let max_words: usize = args.get("max-words", 60)?;
    let threads: Option<usize> = args.opt("threads")?;
    let out = args.opt_path("out");
    // Score the head after each submitted prompt, off the typing path, as the
    // addon does after `observe`.
    let warm_head = args.get("warm-head", 1u8)? != 0;
    let siblings = args.get("siblings", 0u8)? != 0;

    let (history, held) = load_corpus(&corpus)?;
    let picked = sample(held.len(), prompts, seed);
    let loaded = Instant::now();
    let mut engine = open_engine(&model_dir, threads)?;
    engine.set_sibling_batch(siblings);
    let load_ms = loaded.elapsed().as_secs_f64() * 1e3;
    for prompt in &history {
        engine.observe(prompt);
    }
    if warm_head {
        engine.warm("", &|| false);
    }

    let mut calls = Vec::new();
    let mut word_chars = 0usize;
    let mut saved_chars = 0usize;
    let mut words = 0usize;
    let started = Instant::now();
    let mut next = picked.iter().peekable();
    for (p, text) in held.iter().enumerate() {
        if next.peek() == Some(&&p) {
            next.next();
            for (w, word) in prose_words(text).into_iter().take(max_words).enumerate() {
                let before = editor_tail(&text[..word.start]);
                let chars: Vec<(usize, char)> = text[word.start..word.end].char_indices().collect();
                let n = chars.len();
                words += 1;
                word_chars += n;
                let mut letters = 0;
                for (i, &(_, c)) in chars.iter().enumerate() {
                    letters += usize::from(is_letter(c));
                    if letters < 2 {
                        continue;
                    }
                    let k = i + 1;
                    let end =
                        word.start + chars.get(k).map_or(word.end - word.start, |&(at, _)| at);
                    let prefix = &text[word.start..end];
                    let query = Query { before, prefix };
                    let stats = engine.stats();
                    let clock = Instant::now();
                    let suggestion = engine.complete(&query);
                    let ms = clock.elapsed().as_secs_f64() * 1e3;
                    let work = delta(engine.stats(), stats);
                    if let Some(s) = &suggestion {
                        engine.painted(&query, &s.suffix);
                    }
                    let ok = suggestion.as_ref().is_some_and(|s| {
                        k < n && format!("{prefix}{}", s.suffix) == text[word.start..word.end]
                    });
                    calls.push(Call {
                        p,
                        w,
                        k,
                        n,
                        ms,
                        exp: work.expansions,
                        fwd: work.forwards,
                        tok: work.tokens,
                        rst: work.restores,
                        head: work.head_tokens,
                        suffix: suggestion.as_ref().map(|s| s.suffix.clone()),
                        conf: suggestion.as_ref().map(|s| s.confidence),
                        ok,
                    });
                    if let Some(s) = &suggestion
                        && ok
                    {
                        engine.feedback(&query, &s.suffix, true);
                        saved_chars += n - k;
                        break;
                    }
                }
            }
        }
        engine.observe(text);
        if warm_head {
            engine.warm("", &|| false);
        }
    }
    let wall = started.elapsed().as_secs_f64();

    if let Some(out) = out {
        let mut file = BufWriter::new(std::fs::File::create(&out)?);
        for call in &calls {
            serde_json::to_writer(&mut file, call)?;
            file.write_all(b"\n")?;
        }
    }
    println!(
        "corpus: {} history rows, {} held out; sampled {} prompts (seed {seed}, ≤{max_words} words each); threads {}; head warmed after each prompt: {warm_head}; sibling batching: {siblings}",
        history.len(),
        held.len(),
        picked.len(),
        threads.map_or_else(|| "default".to_owned(), |t| t.to_string())
    );
    println!("engine load {load_ms:.0} ms; replay wall {wall:.1} s");
    print_summary(&calls, words, word_chars, saved_chars);
    Ok(())
}

pub fn print_summary(calls: &[Call], words: usize, word_chars: usize, saved_chars: usize) {
    let col = |f: &dyn Fn(&Call) -> f64, only: &dyn Fn(&Call) -> bool| -> Vec<f64> {
        calls.iter().filter(|c| only(c)).map(f).collect()
    };
    let all = |_: &Call| true;
    let warm = |c: &Call| c.head == 0;
    let shown = calls.iter().filter(|c| c.suffix.is_some()).count();
    let correct = calls.iter().filter(|c| c.ok).count();
    let open = calls.iter().filter(|c| c.k < c.n).count();
    println!(
        "calls {} over {words} words; head re-scored in {}",
        calls.len(),
        calls.len() - col(&|c| c.ms, &warm).len()
    );
    println!("| metric | p50 / p95 / p99 (mean) |");
    println!("|---|---|");
    println!(
        "| latency ms, all calls | {} |",
        summary::spread(&col(&|c| c.ms, &all), 1)
    );
    println!(
        "| latency ms, no head scoring | {} |",
        summary::spread(&col(&|c| c.ms, &warm), 1)
    );
    println!(
        "| expansions / call | {} |",
        summary::spread(&col(&|c| c.exp as f64, &all), 1)
    );
    println!(
        "| forwards / call | {} |",
        summary::spread(&col(&|c| c.fwd as f64, &all), 1)
    );
    println!(
        "| tokens forwarded / call | {} |",
        summary::spread(&col(&|c| c.tok as f64, &all), 1)
    );
    println!(
        "| KV restores / call | {} |",
        summary::spread(&col(&|c| c.rst as f64, &all), 1)
    );
    println!(
        "shown {shown} ({:.1}% of calls); precision {:.1}%; coverage {:.1}% of {open} open calls; chars saved {saved_chars}/{word_chars} ({:.1}%)",
        100.0 * shown as f64 / calls.len() as f64,
        100.0 * correct as f64 / shown.max(1) as f64,
        100.0 * correct as f64 / open.max(1) as f64,
        100.0 * saved_chars as f64 / word_chars.max(1) as f64,
    );
}
