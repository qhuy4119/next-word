//! Decoder timings: single-token forwards against a KV cache of a given
//! length, multi-token prefill throughput, and cold head scoring.

use std::time::Instant;

use ghost_predictor::{Predictor as _, Query, smollm::bench::RawDecoder};

use crate::{args::Args, replay, summary};

/// Neutral filler prose: only token count and positions matter for timing.
const FILLER: &str = "The quick brown fox jumps over the lazy dog while the committee \
reviews every proposal in detail, and the engineers measure how long each step of the \
build takes before they decide which part of the pipeline to rewrite next week. ";

pub fn run(args: &Args) -> anyhow::Result<()> {
    let model_dir = args.path("model-dir")?;
    let threads = args.list("threads", &[1, 2, 4, 6, 8, 16])?;
    let kv = args.list("kv", &[100, 700, 1500])?;
    let reps: usize = args.get("reps", 40)?;
    let longest = kv.iter().copied().max().unwrap_or(0) + 1;
    let mut tokens = Vec::new();
    while tokens.len() < longest {
        tokens.extend(ghost_predictor::smollm::bench::encode(&model_dir, FILLER)?);
    }
    println!("kernels: {}", ghost_predictor::smollm::bench::kernels());
    println!("| threads | KV len | single-token forward ms p50 / p90 | prefill of KV len, tok/s |");
    println!("|---|---|---|---|");
    for &t in &threads {
        let mut model = RawDecoder::open(&model_dir, Some(t))?;
        // Warm the pool and the page cache.
        model.forward(&tokens[..32], 31)?;
        for &len in &kv {
            model.truncate(0);
            let clock = Instant::now();
            model.forward(&tokens[..len], len - 1)?;
            let prefill = len as f64 / clock.elapsed().as_secs_f64();
            let mut times = Vec::with_capacity(reps);
            for r in 0..reps + 3 {
                model.truncate(len);
                let clock = Instant::now();
                model.forward(&tokens[len..=len], 0)?;
                if r >= 3 {
                    times.push(clock.elapsed().as_secs_f64() * 1e3);
                }
            }
            println!(
                "| {t} | {len} | {:.2} / {:.2} | {prefill:.0} |",
                summary::percentile(&mut times, 50.0),
                summary::percentile(&mut times, 90.0),
            );
        }
    }
    Ok(())
}

/// Cold head cost: the first completion after load (or after a memory change)
/// scores BOS + preamble + memory before anything else, unless the head was
/// warmed in the background first.
pub fn head(args: &Args) -> anyhow::Result<()> {
    let corpus = args.path("corpus")?;
    let model_dir = args.path("model-dir")?;
    let threads: Option<usize> = args.opt("threads")?;
    let (history, _) = replay::load_corpus(&corpus)?;
    for warm in [false, true] {
        let clock = Instant::now();
        let mut engine = replay::open_engine(&model_dir, threads)?;
        let load_ms = clock.elapsed().as_secs_f64() * 1e3;
        for prompt in &history {
            engine.observe(prompt);
        }
        let clock = Instant::now();
        if warm {
            engine.warm("", &|| false);
        }
        let warm_ms = clock.elapsed().as_secs_f64() * 1e3;
        let mut time = |before: &str, prefix: &str| {
            let clock = Instant::now();
            engine.complete(&Query { before, prefix });
            clock.elapsed().as_secs_f64() * 1e3
        };
        let first = time("", "pl");
        let same = time("", "co");
        let next = time("Please ", "ch");
        println!(
            "{}: load {load_ms:.0} ms; warm {warm_ms:.1} ms; first completion {first:.1} ms (head {} tokens); same context {same:.1} ms; new context {next:.1} ms",
            if warm { "warmed head" } else { "cold head" },
            engine.head_tokens()
        );
    }
    Ok(())
}

/// Log-probability rows of the last 64 of 300 filler tokens, written as
/// little-endian f32, to compare kernel sets across processes.
pub fn logits(args: &Args) -> anyhow::Result<()> {
    let model_dir = args.path("model-dir")?;
    let out = args.path("out")?;
    let mut tokens = Vec::new();
    while tokens.len() < 300 {
        tokens.extend(ghost_predictor::smollm::bench::encode(&model_dir, FILLER)?);
    }
    let mut model = RawDecoder::open(&model_dir, None)?;
    let rows = model.forward(&tokens[..300], 300 - 64)?;
    let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&out, bytes)?;
    println!(
        "kernels {}; wrote {} rows",
        ghost_predictor::smollm::bench::kernels(),
        64
    );
    Ok(())
}

/// Largest log-probability difference and top-1 agreement of two `logits` outputs.
pub fn logits_diff(paths: &[String]) -> anyhow::Result<()> {
    let [a, b] = paths else {
        anyhow::bail!("logits-diff needs two files");
    };
    let read = |p: &str| -> anyhow::Result<Vec<f32>> {
        Ok(std::fs::read(p)?
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    };
    let (a, b) = (read(a)?, read(b)?);
    anyhow::ensure!(a.len() == b.len() && a.len() % 64 == 0, "mismatched files");
    let vocab = a.len() / 64;
    let argmax = |row: &[f32]| {
        row.iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .map_or(0, |(i, _)| i)
    };
    let mut worst = 0f32;
    let mut same = 0;
    for (x, y) in a.chunks_exact(vocab).zip(b.chunks_exact(vocab)) {
        same += usize::from(argmax(x) == argmax(y));
        for (p, q) in x.iter().zip(y) {
            // Only probable tokens matter to the search.
            if *p > -20.0 || *q > -20.0 {
                worst = worst.max((p - q).abs());
            }
        }
    }
    println!("max |Δ log-prob| over tokens above -20: {worst:.2e}; top-1 agrees on {same}/64 rows");
    Ok(())
}

/// Open the engine, report how long that took, run one completion so the
/// weights are touched, and stay alive for `--hold-ms` so an outside tool can
/// read the process memory.
pub fn load(args: &Args) -> anyhow::Result<()> {
    let model_dir = args.path("model-dir")?;
    let hold: u64 = args.get("hold-ms", 4000)?;
    let clock = Instant::now();
    let mut engine = replay::open_engine(&model_dir, None)?;
    let load_ms = clock.elapsed().as_secs_f64() * 1e3;
    engine.complete(&Query {
        before: "please ",
        prefix: "de",
    });
    println!("pid {} load {load_ms:.0} ms", std::process::id());
    std::thread::sleep(std::time::Duration::from_millis(hold));
    Ok(())
}
