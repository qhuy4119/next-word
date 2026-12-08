//! KV-cache bookkeeping between the decoder and the search.
//!
//! The cache holds one token sequence: head (BOS + preamble + recent-prompt
//! memory), then the current word's context, then the search path being
//! scored. Each request re-uses the longest common prefix with what is cached,
//! so the head is computed once per memory change, the context once per word,
//! and every search node once per word (memoized by token path). When the
//! search jumps to another branch, the branch's tokens are put back from
//! per-node KV snapshots instead of being re-scored, so a node costs exactly
//! one single-token forward.

use std::{collections::HashMap, sync::Arc};

use super::{
    config::{Decoder, KvRow},
    search::Rows,
};

/// Work counters, for benchmarks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Rows the search asked for (node expansions).
    pub expansions: u64,
    /// Decoder forward calls.
    pub forwards: u64,
    /// Tokens passed to the decoder.
    pub tokens: u64,
    /// KV rows put back from branch snapshots.
    pub restores: u64,
    /// Tokens forwarded to score the head.
    pub head_tokens: u64,
}

/// Longest single decoder call while prefilling, in tokens: a long head or
/// context is scored in pieces so a cancelled request stops within one piece,
/// and the pieces already scored stay cached for the next request.
const PREFILL_CHUNK: usize = 32;

/// A request that stopped early because a newer one superseded it.
#[derive(Debug)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("completion cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// Never stop.
pub const fn never() -> bool {
    false
}

pub struct Session {
    model: Box<dyn Decoder>,
    pub stats: Stats,
    /// Token ids backing the KV cache (always `model.len()` long).
    cached: Vec<u32>,
    head: Vec<u32>,
    /// Head plus the current word's context.
    prefix: Vec<u32>,
    /// Next-token log-probs by search path, for the current context.
    memo: HashMap<Vec<u32>, Arc<[f32]>>,
    /// KV of each search path's last token, for the current context.
    kv: HashMap<Vec<u32>, KvRow>,
    /// Row after the head alone: the root for a prompt's first word.
    head_row: Option<Arc<[f32]>>,
    vocab: usize,
}

impl Session {
    pub fn new(model: Box<dyn Decoder>) -> Self {
        let vocab = model.vocab_size();
        Self {
            model,
            stats: Stats::default(),
            cached: Vec::new(),
            head: Vec::new(),
            prefix: Vec::new(),
            memo: HashMap::new(),
            kv: HashMap::new(),
            head_row: None,
            vocab,
        }
    }

    #[cfg(feature = "bench")]
    pub fn head_len(&self) -> usize {
        self.head.len()
    }

    /// Replace the head; the cached rows of the old one are dropped.
    pub fn set_head(&mut self, head: Vec<u32>) {
        if head != self.head {
            self.head = head;
            self.head_row = None;
        }
        self.prefix.clear();
        self.memo.clear();
        self.kv.clear();
    }

    /// Start a new word: `context` follows the head, and its root row is
    /// scored now.
    ///
    /// # Errors
    /// Propagates model failures, and fails with [`Cancelled`] once `stop`
    /// holds between prefill pieces.
    pub fn set_context(&mut self, context: &[u32], stop: &dyn Fn() -> bool) -> anyhow::Result<()> {
        self.memo.clear();
        self.kv.clear();
        self.prefix.clear();
        self.prefix.extend_from_slice(&self.head);
        self.prefix.extend_from_slice(context);
        if let (true, Some(row)) = (context.is_empty(), &self.head_row) {
            self.memo.insert(Vec::new(), row.clone());
            return Ok(());
        }
        self.score(&[], stop).map(drop)
    }

    /// Score the head now if it is not scored yet, so the first word does not
    /// wait for it.
    ///
    /// # Errors
    /// Propagates model failures, and fails with [`Cancelled`] once `stop`
    /// holds between prefill pieces; the pieces already scored stay cached.
    pub fn warm_head(&mut self, stop: &dyn Fn() -> bool) -> anyhow::Result<()> {
        if self.head_row.is_some() || self.head.is_empty() {
            return Ok(());
        }
        self.memo.clear();
        self.kv.clear();
        self.prefix.clone_from(&self.head);
        self.score(&[], stop).map(drop)
    }

    /// Put `context` after the head into the KV cache without starting a
    /// word, so the next word's context prefill only scores what differs.
    ///
    /// # Errors
    /// As [`Session::warm_head`].
    pub fn warm_context(&mut self, context: &[u32], stop: &dyn Fn() -> bool) -> anyhow::Result<()> {
        self.warm_head(stop)?;
        let mut full = self.head.clone();
        full.extend_from_slice(context);
        let common = self
            .cached
            .iter()
            .zip(&full)
            .take_while(|(a, b)| a == b)
            .count();
        if common >= full.len() {
            return Ok(());
        }
        let from = self.prefill(&full, common, full.len(), stop)?;
        self.extend(from, &full[from..], full.len() - from - 1)
            .map(drop)
    }

    /// Forget every cached row and KV entry (after a model error).
    pub fn reset(&mut self) {
        self.model.truncate(0);
        self.cached.clear();
        self.memo.clear();
        self.kv.clear();
        self.prefix.clear();
        self.head_row = None;
    }

    /// Cut the cache back to `from` tokens, append `tokens`, and return the
    /// rows after `tokens[keep_from..]`.
    fn extend(
        &mut self,
        from: usize,
        tokens: &[u32],
        keep_from: usize,
    ) -> anyhow::Result<Vec<f32>> {
        self.model.truncate(from);
        self.cached.truncate(from);
        self.stats.forwards += 1;
        self.stats.tokens += tokens.len() as u64;
        match self.model.forward(tokens, keep_from) {
            Ok(rows) => {
                self.cached.extend_from_slice(tokens);
                Ok(rows)
            }
            Err(error) => {
                self.cached.clear();
                Err(error)
            }
        }
    }
}

impl Rows for Session {
    fn row(&mut self, path: &[u32]) -> anyhow::Result<Arc<[f32]>> {
        self.stats.expansions += 1;
        self.score(path, &never)
    }
}

/// A session whose search stops with [`Cancelled`] once `stop` holds.
pub struct Stoppable<'a> {
    pub session: &'a mut Session,
    pub stop: &'a dyn Fn() -> bool,
}

impl Rows for Stoppable<'_> {
    fn row(&mut self, path: &[u32]) -> anyhow::Result<Arc<[f32]>> {
        if (self.stop)() {
            return Err(Cancelled.into());
        }
        self.session.stats.expansions += 1;
        self.session.score(path, self.stop)
    }

    fn prefetch(&mut self, parent: &[u32], children: &[u32]) -> anyhow::Result<()> {
        if (self.stop)() {
            return Err(Cancelled.into());
        }
        self.session.prefetch(parent, children)
    }
}

impl Session {
    /// Score `full[from..to]` in [`PREFILL_CHUNK`] pieces, keeping no rows,
    /// until at most one piece is left; returns where the rest starts.
    fn prefill(
        &mut self,
        full: &[u32],
        mut from: usize,
        to: usize,
        stop: &dyn Fn() -> bool,
    ) -> anyhow::Result<usize> {
        while to > from + PREFILL_CHUNK {
            if stop() {
                return Err(Cancelled.into());
            }
            let end = from + PREFILL_CHUNK;
            self.extend(from, &full[from..end], PREFILL_CHUNK - 1)?;
            from = end;
        }
        if stop() {
            return Err(Cancelled.into());
        }
        Ok(from)
    }

    /// Score every child of `parent` not scored yet in one sibling pass,
    /// when `parent` is what the cache holds.
    fn prefetch(&mut self, parent: &[u32], children: &[u32]) -> anyhow::Result<()> {
        let base = self.prefix.len();
        if self.cached.len() != base + parent.len()
            || self.cached[..base] != self.prefix[..]
            || self.cached[base..] != *parent
        {
            return Ok(());
        }
        let mut path = parent.to_vec();
        let todo: Vec<u32> = children
            .iter()
            .copied()
            .filter(|&child| {
                path.push(child);
                let missing = !self.memo.contains_key(&path);
                path.pop();
                missing
            })
            .collect();
        if todo.len() < 2 {
            return Ok(());
        }
        self.stats.forwards += 1;
        self.stats.tokens += todo.len() as u64;
        let (rows, kv) = match self.model.forward_siblings(&todo) {
            Ok(scored) => scored,
            Err(error) => {
                self.cached.clear();
                return Err(error);
            }
        };
        for ((&child, row), kv) in todo.iter().zip(rows.chunks_exact(self.vocab)).zip(kv) {
            path.push(child);
            self.memo.insert(path.clone(), row.into());
            self.kv.insert(path.clone(), kv);
            path.pop();
        }
        Ok(())
    }

    fn score(&mut self, path: &[u32], stop: &dyn Fn() -> bool) -> anyhow::Result<Arc<[f32]>> {
        if let Some(row) = self.memo.get(path) {
            return Ok(row.clone());
        }
        let mut full = Vec::with_capacity(self.prefix.len() + path.len());
        full.extend_from_slice(&self.prefix);
        full.extend_from_slice(path);
        let common = self
            .cached
            .iter()
            .zip(&full)
            .take_while(|(a, b)| a == b)
            .count();
        // A fully cached sequence still needs its last token re-scored.
        let mut from = common.min(full.len() - 1);
        let head = self.head.len();
        if from < head {
            // The head changed: score it alone first so its last row can root
            // every prompt-first word until the memory changes again.
            self.stats.head_tokens += (head - from) as u64;
            from = self.prefill(&full, from, head, stop)?;
            let row: Arc<[f32]> = self
                .extend(from, &full[from..head], head - 1 - from)?
                .into();
            self.head_row = Some(row.clone());
            if full.len() == head {
                self.memo.insert(Vec::new(), row.clone());
                return Ok(row);
            }
            from = head;
        }
        // Re-enter the branch: restore path tokens from their snapshots.
        let base = self.prefix.len();
        while from + 1 < full.len() && from >= base {
            let Some(row) = self.kv.get(&full[base..=from]) else {
                break;
            };
            self.stats.restores += 1;
            if let Err(error) = self.model.restore(from, row) {
                self.cached.clear();
                return Err(error);
            }
            self.cached.truncate(from);
            self.cached.push(full[from]);
            from += 1;
        }
        let keep = from.max(base - 1);
        let from = self.prefill(&full, from, keep, stop)?;
        let rows = self.extend(from, &full[from..], keep - from)?;
        if !path.is_empty() {
            self.kv.insert(path.to_vec(), self.model.last_kv()?);
        }
        let mut last = None;
        for (k, row) in rows.chunks_exact(self.vocab).enumerate() {
            let end = keep + k + 1;
            let row: Arc<[f32]> = row.into();
            self.memo
                .insert(full[self.prefix.len()..end].to_vec(), row.clone());
            last = Some(row);
        }
        last.ok_or_else(|| anyhow::anyhow!("decoder returned no rows"))
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::{super::cpu::tests::random, *};

    /// Drive a session through words, branches, and head changes, checking
    /// every row against a fresh full pass of `reference`.
    pub fn rows_match_fresh_scoring(
        decoder: Box<dyn Decoder>,
        mut reference: Box<dyn Decoder>,
        tolerance: f32,
    ) {
        let mut session = Session::new(decoder);
        let mut expect = |tokens: &[u32]| {
            reference.truncate(0);
            reference.forward(tokens, tokens.len() - 1).expect("fresh")
        };
        let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < tolerance);

        session.set_head(vec![0, 5, 6]);
        session.set_context(&[7, 8], &never).expect("context");
        let deep = session.row(&[1, 2]).expect("deep");
        assert!(close(&deep, &expect(&[0, 5, 6, 7, 8, 1, 2])));
        // Sibling path: the cache is cut back to the shared prefix.
        let sibling = session.row(&[3]).expect("sibling");
        assert!(close(&sibling, &expect(&[0, 5, 6, 7, 8, 3])));
        // Branch re-entry: [3]'s KV comes back from its snapshot.
        session.row(&[1]).expect("other branch");
        let reentered = session.row(&[3, 4]).expect("re-entered branch");
        assert!(close(&reentered, &expect(&[0, 5, 6, 7, 8, 3, 4])));
        let deeper = session.row(&[3, 4, 9]).expect("deeper");
        assert!(close(&deeper, &expect(&[0, 5, 6, 7, 8, 3, 4, 9])));
        // Next word: context grows past the old path.
        session
            .set_context(&[7, 8, 1, 9], &never)
            .expect("next word");
        let root = session.row(&[]).expect("root");
        assert!(close(&root, &expect(&[0, 5, 6, 7, 8, 1, 9])));
        // Prompt-first word (empty context) after a memory change.
        session.set_head(vec![0, 4]);
        session.set_context(&[], &never).expect("empty context");
        assert!(close(
            &session.row(&[]).expect("head root"),
            &expect(&[0, 4])
        ));
        session
            .set_context(&[10], &never)
            .expect("context after head");
        session
            .set_context(&[], &never)
            .expect("empty context again");
        assert!(close(
            &session.row(&[2]).expect("path"),
            &expect(&[0, 4, 2])
        ));
    }

    #[test]
    fn a_cancelled_prefill_keeps_its_scored_pieces_and_stays_consistent() {
        use std::cell::Cell;
        let mut session = Session::new(Box::new(random(12, 3)));
        let mut reference = random(12, 3);
        let head: Vec<u32> = (0..50).map(|i| i % 11).collect();
        session.set_head(head.clone());
        let checks = Cell::new(0);
        let stop = || {
            checks.set(checks.get() + 1);
            checks.get() > 1
        };
        let error = session.set_context(&[3, 4], &stop).expect_err("cancelled");
        assert!(error.is::<Cancelled>());
        assert_eq!(session.cached.len(), PREFILL_CHUNK, "one piece scored");
        let forwards = session.stats.forwards;
        session.set_context(&[3, 4], &never).expect("resumed");
        assert_eq!(
            session.stats.forwards,
            forwards + 2,
            "rest of the head, then the context"
        );
        let mut full = head;
        full.extend([3, 4]);
        let expect = reference.forward(&full, full.len() - 1).expect("fresh");
        let row = session.row(&[]).expect("root");
        assert!(row.iter().zip(&expect).all(|(a, b)| (a - b).abs() < 1e-4));
        let mut stopped = Stoppable {
            session: &mut session,
            stop: &|| true,
        };
        assert!(stopped.row(&[5]).expect_err("cancelled").is::<Cancelled>());
    }

    #[test]
    fn prefetched_siblings_match_fresh_scoring_and_re_enter_by_snapshot() {
        let mut session = Session::new(Box::new(random(12, 3)));
        let mut reference = random(12, 3);
        let mut expect = |tokens: &[u32]| {
            reference.truncate(0);
            reference.forward(tokens, tokens.len() - 1).expect("fresh")
        };
        let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4);
        session.set_head(vec![0, 5, 6]);
        session.set_context(&[7], &never).expect("context");
        session.row(&[1]).expect("parent");
        session.prefetch(&[1], &[2, 3, 4]).expect("siblings");
        let forwards = session.stats.forwards;
        let sibling = session.row(&[1, 3]).expect("memoized");
        assert_eq!(
            session.stats.forwards, forwards,
            "no forward for a prefetched child"
        );
        assert!(close(&sibling, &expect(&[0, 5, 6, 7, 1, 3])));
        let grandchild = session.row(&[1, 3, 9]).expect("grandchild");
        assert!(close(&grandchild, &expect(&[0, 5, 6, 7, 1, 3, 9])));
        assert_eq!(
            session.stats.forwards,
            forwards + 1,
            "child restored from its snapshot"
        );
        session
            .prefetch(&[2], &[8, 9])
            .expect("not the cached parent");
        assert_eq!(session.stats.forwards, forwards + 1, "skipped");
    }

    #[test]
    fn cpu_rows_match_fresh_scoring_across_words_branches_and_heads() {
        rows_match_fresh_scoring(Box::new(random(12, 3)), Box::new(random(12, 3)), 1e-4);
    }
}
