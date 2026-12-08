use std::{collections::HashMap, path::PathBuf, str::FromStr};

use anyhow::Context as _;

/// `--key value` options.
pub struct Args(HashMap<String, String>);

impl Args {
    pub fn parse(raw: &[String]) -> anyhow::Result<Self> {
        let mut map = HashMap::new();
        let mut it = raw.iter();
        while let Some(key) = it.next() {
            let key = key
                .strip_prefix("--")
                .with_context(|| format!("expected --option, got {key:?}"))?;
            let value = it
                .next()
                .with_context(|| format!("--{key} needs a value"))?;
            map.insert(key.to_owned(), value.clone());
        }
        Ok(Self(map))
    }

    pub fn path(&self, key: &str) -> anyhow::Result<PathBuf> {
        self.0
            .get(key)
            .map(PathBuf::from)
            .with_context(|| format!("--{key} is required"))
    }

    pub fn opt_path(&self, key: &str) -> Option<PathBuf> {
        self.0.get(key).map(PathBuf::from)
    }

    pub fn get<T: FromStr>(&self, key: &str, default: T) -> anyhow::Result<T>
    where
        T::Err: std::fmt::Display,
    {
        self.0.get(key).map_or(Ok(default), |v| {
            v.parse().map_err(|e| anyhow::anyhow!("--{key} {v:?}: {e}"))
        })
    }

    pub fn opt<T: FromStr>(&self, key: &str) -> anyhow::Result<Option<T>>
    where
        T::Err: std::fmt::Display,
    {
        self.0
            .get(key)
            .map(|v| v.parse().map_err(|e| anyhow::anyhow!("--{key} {v:?}: {e}")))
            .transpose()
    }

    pub fn list(&self, key: &str, default: &[usize]) -> anyhow::Result<Vec<usize>> {
        self.0.get(key).map_or_else(
            || Ok(default.to_vec()),
            |v| {
                v.split(',')
                    .map(|n| n.trim().parse().with_context(|| format!("--{key} {v:?}")))
                    .collect()
            },
        )
    }
}
