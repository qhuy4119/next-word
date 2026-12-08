//! Tier-1 word completion: a prefix dictionary with exact parity to the
//! JavaScript dictionary, a personal word n-gram model, and a recent-context
//! cache. Builds natively and for `wasm32-unknown-unknown` with no imports.

pub mod abi;
pub mod dict;
pub mod engine;
mod fast_hash;
pub mod format;
pub mod ngram;
pub mod prose;
pub mod text;
pub mod trie;
