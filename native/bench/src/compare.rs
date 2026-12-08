//! Agreement of the suggestions two replay runs showed, keyed by
//! (prompt, word, prefix length). Runs can diverge after an accepted word, so
//! only calls present in both are compared.

use std::{collections::HashMap, io::BufRead as _};

use crate::replay::Call;

fn load(path: &str) -> anyhow::Result<HashMap<(usize, usize, usize), Call>> {
    let file = std::fs::File::open(path)?;
    let mut calls = HashMap::new();
    for line in std::io::BufReader::new(file).lines() {
        let call: Call = serde_json::from_str(&line?)?;
        calls.insert((call.p, call.w, call.k), call);
    }
    Ok(calls)
}

pub fn run(paths: &[String]) -> anyhow::Result<()> {
    let [a, b] = paths else {
        anyhow::bail!("compare needs two replay outputs");
    };
    let (a, b) = (load(a)?, load(b)?);
    let mut both = 0;
    let mut same = 0;
    let mut conf_diff = 0f64;
    for (key, x) in &a {
        let Some(y) = b.get(key) else { continue };
        both += 1;
        if x.suffix == y.suffix {
            same += 1;
            if let (Some(p), Some(q)) = (x.conf, y.conf) {
                conf_diff = conf_diff.max(f64::from((p - q).abs()));
            }
        }
    }
    println!(
        "{same}/{both} shared calls agree ({:.2}%); {} only in A, {} only in B; max confidence difference {conf_diff:.2e}",
        100.0 * f64::from(same) / f64::from(both.max(1)),
        a.len() - both as usize,
        b.len() - both as usize,
    );
    Ok(())
}
