//! Engine benchmarks: corpus replay, decoder microbenchmarks, and replay
//! agreement between two runs.
//!
//! ```text
//! ghost-bench replay  --corpus <prompts.jsonl> --model-dir <dir> [--prompts 40] [--seed 7] [--warm-head 1] [--siblings 0]
//!                     [--max-words 60] [--threads N] [--out calls.jsonl]
//! ghost-bench micro   --model-dir <dir> [--threads 1,2,4,6,8,16] [--kv 100,700,1500] [--reps 40]
//! ghost-bench head    --corpus <prompts.jsonl> --model-dir <dir> [--threads N]
//! ghost-bench compare <a.jsonl> <b.jsonl>
//! ghost-bench logits  --model-dir <dir> --out <file>   (GHOST_PORTABLE_KERNELS=1 forces portable)
//! ghost-bench logits-diff <a> <b>
//! ghost-bench load    --model-dir <dir> [--hold-ms 4000]
//! ```

mod args;
mod compare;
mod micro;
mod replay;
mod summary;

fn main() -> anyhow::Result<()> {
    let mut argv = std::env::args().skip(1);
    let command = argv.next().unwrap_or_default();
    let rest: Vec<String> = argv.collect();
    match command.as_str() {
        "replay" => replay::run(&args::Args::parse(&rest)?),
        "micro" => micro::run(&args::Args::parse(&rest)?),
        "head" => micro::head(&args::Args::parse(&rest)?),
        "compare" => compare::run(&rest),
        "load" => micro::load(&args::Args::parse(&rest)?),
        "logits" => micro::logits(&args::Args::parse(&rest)?),
        "logits-diff" => micro::logits_diff(&rest),
        _ => anyhow::bail!(
            "usage: ghost-bench replay|micro|head|compare|logits|logits-diff|load ... (see the crate docs)"
        ),
    }
}
