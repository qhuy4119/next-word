//! Writes the general-English prior model from `src/dictionary/common-en.json`.
//!
//! Usage: lexicon-build-model <common-en.json> <out.glxm>

use ghost_lexicon::dict::{Dictionary, Policy};
use ghost_lexicon::format::encode_model;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: lexicon-build-model <common-en.json> <out.glxm>");
        std::process::exit(2);
    }
    let raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&args[1]).expect("read word list"))
            .expect("parse word list");
    let entries = raw.as_array().expect("array of [word, frequency]");
    let dict = Dictionary::from_common_entries(
        entries.iter().map(|e| {
            (
                e[0].as_str().expect("word"),
                e[1].as_f64().expect("frequency"),
            )
        }),
        Policy::default(),
    );
    let bytes = encode_model(dict.common());
    std::fs::write(&args[2], &bytes).expect("write model");
    println!("wrote {} words, {} bytes", dict.common().len(), bytes.len());
}
