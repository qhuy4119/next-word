//! Prefix-constrained best-first decoding to a word boundary.
//!
//! The caller token-heals the context: it cuts the context at the token that
//! holds the word start, so every path here must first spell `target` (the
//! healed lead, usually a space, plus the typed prefix) and then continue
//! with word-character tokens until a boundary token. Paths are scored by
//! joint log-probability (uniform-cost search), so the first finished word
//! popped is the most probable completion; per-step normalization would walk
//! into non-canonical splits such as `Im`+`ple`.
//!
//! Confidence is P(word) / Z, where Z is the probability mass consistent with
//! the prefix, including "the prefix already is the whole word" (tokens that
//! spell the rest of the target and then a boundary, and the boundary mass
//! after an exact spelling). Z starts at the root's consistent mass and is
//! refined only when a partial token is expanded, so it is an upper bound and
//! the confidence is conservative.

use std::{cmp::Ordering, collections::BinaryHeap, sync::Arc};

use super::tokenizer::TokenBytes;
use crate::prose::is_word_char;

/// Token-text lookups for prefix-constrained decoding.
pub struct TokenIndex {
    /// The tokenizer's byte arena; only ids listed in `sorted` are read as
    /// text.
    tokens: Arc<TokenBytes>,
    /// Tokens whose text starts with a word character (continue a word).
    cont_ids: Vec<u32>,
    /// Every other token, including specials and partial characters: each
    /// ends the word.
    boundary_ids: Vec<u32>,
    /// Ids of the text tokens sorted by text bytes (ties by id), for "starts
    /// with" and exact-text ranges.
    sorted: Vec<u32>,
}

impl TokenIndex {
    /// Index ids `0..vocab` of `tokens`; `is_text(id)` holds for tokens that can
    /// spell a word (valid UTF-8 on their own, not special).
    pub fn new(tokens: Arc<TokenBytes>, vocab: usize, is_text: impl Fn(u32) -> bool) -> Self {
        let mut cont_ids = Vec::new();
        let mut boundary_ids = Vec::new();
        let mut sorted = Vec::new();
        for id in 0..vocab as u32 {
            let text = is_text(id)
                .then(|| std::str::from_utf8(tokens.get(id)).ok())
                .flatten();
            match text {
                Some(text) if text.chars().next().is_some_and(is_word_char) => cont_ids.push(id),
                _ => boundary_ids.push(id),
            }
            if text.is_some() {
                sorted.push(id);
            }
        }
        // Stable over ascending ids, so equal texts stay in id order.
        sorted.sort_by(|&a, &b| tokens.get(a).cmp(tokens.get(b)));
        Self {
            tokens,
            cont_ids,
            boundary_ids,
            sorted,
        }
    }

    /// Text of an id; empty for ids whose bytes are not valid UTF-8.
    fn text(&self, id: u32) -> &str {
        std::str::from_utf8(self.tokens.get(id)).unwrap_or_default()
    }

    /// Position in `sorted` of the first text not below `r`.
    fn lower_bound(&self, r: &str) -> usize {
        self.sorted
            .partition_point(|&id| self.tokens.get(id) < r.as_bytes())
    }

    /// Tokens whose text starts with `r` (including `r` itself).
    fn starting_with<'a>(&'a self, r: &'a str) -> impl Iterator<Item = u32> + 'a {
        self.sorted[self.lower_bound(r)..]
            .iter()
            .take_while(move |&&id| self.tokens.get(id).starts_with(r.as_bytes()))
            .copied()
    }

    /// Tokens whose text is a proper, non-empty prefix of `r`.
    fn proper_prefixes_of<'a>(&'a self, r: &'a str) -> impl Iterator<Item = u32> + 'a {
        r.char_indices().skip(1).flat_map(move |(at, _)| {
            let prefix = &r.as_bytes()[..at];
            self.sorted[self.lower_bound(&r[..at])..]
                .iter()
                .take_while(move |&&id| self.tokens.get(id) == prefix)
                .copied()
        })
    }

    /// Tokens consistent with the remaining target `r` whose word continues
    /// (proper prefixes of `r`, or tokens covering it and going on with word
    /// chars), and the ones that spell `r` and then hit a boundary.
    fn prefix_children(&self, r: &str) -> (Vec<u32>, Vec<u32>) {
        let mut cand: Vec<u32> = self.proper_prefixes_of(r).collect();
        let mut ends = Vec::new();
        for id in self.starting_with(r) {
            let ext = &self.text(id)[r.len()..];
            if ext.chars().next().is_some_and(|c| !is_word_char(c)) {
                ends.push(id);
            } else {
                cand.push(id);
            }
        }
        (cand, ends)
    }
}

/// Leading word-character run of `text`, and whether a boundary char
/// follows it inside `text`.
fn word_run(text: &str) -> (&str, bool) {
    match text.char_indices().find(|&(_, c)| !is_word_char(c)) {
        Some((at, _)) => (&text[..at], true),
        None => (text, false),
    }
}

/// `log Σ exp(row[id])` over `ids`.
fn logsumexp(row: &[f32], ids: &[u32]) -> f64 {
    let max = ids
        .iter()
        .map(|&id| row[id as usize])
        .fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    let sum: f64 = ids
        .iter()
        .map(|&id| f64::from(row[id as usize] - max).exp())
        .sum();
    f64::from(max) + sum.ln()
}

/// Search width and depth limits.
#[derive(Clone, Copy, Debug)]
pub struct SearchParams {
    /// Node expansions (model forwards) for the best completion; each extra
    /// requested alternative adds four.
    pub max_expand: usize,
    /// Children kept per node while the prefix is still being spelled.
    pub top_prefix: usize,
    /// Word-continuation children kept per node after the prefix.
    pub top_free: usize,
    /// Longest completion in characters beyond the prefix.
    pub max_chars: usize,
    /// Score a node's expandable children together in one decoder call as
    /// soon as the node is expanded.
    pub sibling_batch: bool,
}

impl Default for SearchParams {
    fn default() -> Self {
        Self {
            max_expand: 12,
            top_prefix: 6,
            top_free: 3,
            max_chars: 24,
            sibling_batch: false,
        }
    }
}

/// Next-token log-probabilities after the context plus a token path.
pub trait Rows {
    /// Log-probabilities over the vocabulary after `path`.
    ///
    /// # Errors
    /// Propagates model failures.
    fn row(&mut self, path: &[u32]) -> anyhow::Result<Arc<[f32]>>;

    /// Hint that the rows after `parent` + each of `children` will likely be
    /// asked for; `parent`'s row was the last one returned.
    ///
    /// # Errors
    /// Propagates model failures.
    fn prefetch(&mut self, _parent: &[u32], _children: &[u32]) -> anyhow::Result<()> {
        Ok(())
    }
}

struct Node {
    cost: f64,
    seq: u64,
    path: Vec<u32>,
    /// Part of the target not yet spelled.
    remaining: String,
    /// Word characters produced beyond the target.
    out: String,
    /// The word ended inside the last token.
    terminal: bool,
}

impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Node {}

impl PartialOrd for Node {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Node {
    /// Reversed so `BinaryHeap` pops the cheapest node, oldest first on ties.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

/// Up to `n` distinct completions `(suffix, confidence)` of `target`, most
/// probable first. `target` is the healed lead plus the typed prefix.
///
/// # Errors
/// Propagates model failures from `rows`.
#[cfg(test)]
pub fn complete_nbest(
    index: &TokenIndex,
    params: SearchParams,
    target: &str,
    n: usize,
    rows: &mut impl Rows,
) -> anyhow::Result<Vec<(String, f32)>> {
    let mut search = Search::new(params, target, n);
    search.run(index, n, rows)?;
    Ok(search.finish(n))
}

/// A best-first search that can stop after the first completion and resume
/// later for alternatives. Resuming performs exactly the expansions a search
/// for all alternatives up front would have, so the results are the same.
pub struct Search {
    params: SearchParams,
    heap: BinaryHeap<Node>,
    seq: u64,
    /// Prefix-consistent probability mass (upper bound), refined as partial
    /// tokens are expanded.
    mass: f64,
    expanded: usize,
    budget: usize,
    found: Vec<(String, f64)>,
    /// The expansion budget is spent or the frontier is empty.
    done: bool,
}

impl Search {
    /// A search for up to `alternatives` completions of `target`; the
    /// expansion budget grows with `alternatives`.
    pub fn new(params: SearchParams, target: &str, alternatives: usize) -> Self {
        let mut search = Self {
            params,
            heap: BinaryHeap::new(),
            seq: 0,
            mass: 1.0,
            expanded: 0,
            budget: params.max_expand + 4 * alternatives.saturating_sub(1),
            found: Vec::new(),
            done: false,
        };
        search.push(0.0, Vec::new(), target.to_owned(), String::new(), false);
        search
    }

    fn push(&mut self, cost: f64, path: Vec<u32>, remaining: String, out: String, terminal: bool) {
        self.seq += 1;
        self.heap.push(Node {
            cost,
            seq: self.seq,
            path,
            remaining,
            out,
            terminal,
        });
    }

    fn add(&mut self, out: String, logp: f64) {
        if !self.found.iter().any(|(word, _)| *word == out) {
            self.found.push((out, logp));
        }
    }

    /// Whether no further expansion can happen.
    pub const fn done(&self) -> bool {
        self.done
    }

    /// The most probable completion found so far, with its confidence
    /// against the mass refined so far. The mass only shrinks as the search
    /// goes on, so this confidence never exceeds the final one.
    pub fn first(&self) -> Option<(&str, f32)> {
        if self.mass <= 0.0 {
            return None;
        }
        self.found
            .first()
            .map(|(word, logp)| (word.as_str(), self.confidence(*logp)))
    }

    fn confidence(&self, logp: f64) -> f32 {
        (logp.exp() / self.mass).min(1.0) as f32
    }

    /// Expand until `n` distinct completions are found or the search ends.
    ///
    /// # Errors
    /// Propagates model failures from `rows`.
    pub fn run(
        &mut self,
        index: &TokenIndex,
        n: usize,
        rows: &mut impl Rows,
    ) -> anyhow::Result<()> {
        while !self.done && self.found.len() < n {
            let Some(node) = self.heap.pop() else {
                self.done = true;
                break;
            };
            let logp = -node.cost;
            if node.terminal {
                self.add(node.out, logp);
                continue;
            }
            if self.expanded >= self.budget {
                self.done = true;
                break;
            }
            self.expanded += 1;
            let row = rows.row(&node.path)?;
            let open = self.expand(index, &node, &row);
            if self.params.sibling_batch && open.len() > 1 {
                rows.prefetch(&node.path, &open)?;
            }
        }
        Ok(())
    }

    /// Push `node`'s children; returns the tokens of the ones that may be
    /// expanded later.
    fn expand(&mut self, index: &TokenIndex, node: &Node, row: &[f32]) -> Vec<u32> {
        let mut open = Vec::new();
        let logp = -node.cost;
        let node_mass = logp.exp();
        if !node.remaining.is_empty() {
            let r = node.remaining.as_str();
            let (cand, ends) = index.prefix_children(r);
            // Z keeps "the prefix is the whole word" (tokens that spell r then
            // a boundary): the editor also asks on finished words.
            let kept: Vec<u32> = cand.iter().chain(&ends).copied().collect();
            if kept.is_empty() {
                self.mass -= node_mass;
                return open;
            }
            self.mass = node_mass.mul_add(logsumexp(row, &kept).exp_m1(), self.mass);
            let mut ranked: Vec<(u32, f32)> =
                cand.iter().map(|&id| (id, row[id as usize])).collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            for &(id, lp) in ranked.iter().take(self.params.top_prefix) {
                let text = index.text(id);
                let mut path = node.path.clone();
                path.push(id);
                let cost = node.cost - f64::from(lp);
                if text.len() <= r.len() {
                    open.push(id);
                    self.push(cost, path, r[text.len()..].to_owned(), String::new(), false);
                } else {
                    // A boundary inside the covering token closes the word there.
                    let (run, closed) = word_run(&text[r.len()..]);
                    if !closed {
                        open.push(id);
                    }
                    self.push(cost, path, String::new(), run.to_owned(), closed);
                }
            }
            return open;
        }
        if !node.out.is_empty() {
            // "Stop here": the word ends before the next token.
            let boundary = logsumexp(row, &index.boundary_ids);
            self.push(
                node.cost - boundary,
                node.path.clone(),
                String::new(),
                node.out.clone(),
                true,
            );
        }
        if node.out.chars().count() >= self.params.max_chars {
            return open;
        }
        for (id, lp) in top_k(row, &index.cont_ids, self.params.top_free) {
            let (run, closed) = word_run(index.text(id));
            let mut path = node.path.clone();
            path.push(id);
            if !closed {
                open.push(id);
            }
            self.push(
                node.cost - f64::from(lp),
                path,
                String::new(),
                format!("{}{run}", node.out),
                closed,
            );
        }
        open
    }

    /// Up to `n` completions, most probable first: the ones found, topped up
    /// with the best finished words still queued when the budget ran out.
    pub fn finish(mut self, n: usize) -> Vec<(String, f32)> {
        let mut finished: Vec<Node> = std::mem::take(&mut self.heap)
            .into_iter()
            .filter(|node| node.terminal)
            .collect();
        finished.sort_by(|a, b| b.cmp(a));
        for node in finished {
            if self.found.len() >= n {
                break;
            }
            self.add(node.out, -node.cost);
        }
        if self.mass <= 0.0 {
            return Vec::new();
        }
        let mut found = std::mem::take(&mut self.found);
        found.sort_by(|a, b| b.1.total_cmp(&a.1));
        found
            .into_iter()
            .map(|(word, logp)| (word, self.confidence(logp)))
            .collect()
    }
}

/// The `k` highest `row[id]` over `ids`, best first.
fn top_k(row: &[f32], ids: &[u32], k: usize) -> Vec<(u32, f32)> {
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for &id in ids {
        let lp = row[id as usize];
        if best.len() == k && best.last().is_some_and(|&(_, worst)| lp <= worst) {
            continue;
        }
        let at = best.partition_point(|&(_, other)| other >= lp);
        best.insert(at, (id, lp));
        best.truncate(k);
    }
    best
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    /// A toy LM over a handful of token texts: `table[path]` lists
    /// `(token, probability)`; the rest of the mass is spread evenly.
    struct Toy {
        vocab: usize,
        table: HashMap<Vec<u32>, Vec<(u32, f32)>>,
        calls: usize,
    }

    impl Rows for Toy {
        fn row(&mut self, path: &[u32]) -> anyhow::Result<Arc<[f32]>> {
            self.calls += 1;
            let listed = self.table.get(path).cloned().unwrap_or_default();
            let rest = 1.0 - listed.iter().map(|(_, p)| p).sum::<f32>();
            let even = (rest.max(1e-9) / (self.vocab - listed.len()) as f32).ln();
            let mut row = vec![even; self.vocab];
            for (id, p) in listed {
                row[id as usize] = p.ln();
            }
            Ok(row.into())
        }
    }

    const TEXTS: &[&str] = &[
        ".", " ", " d", " dep", " de", "p", "loy", "end", "s", "th", "e", " the", "re", "ep",
    ];

    fn id(text: &str) -> u32 {
        TEXTS.iter().position(|t| *t == text).expect("token") as u32
    }

    fn index_of(texts: &[&str]) -> TokenIndex {
        TokenIndex::new(Arc::new(texts.iter().collect()), texts.len(), |_| true)
    }

    fn index() -> TokenIndex {
        index_of(TEXTS)
    }

    /// A token path and its next-token probabilities.
    type ToyEntry<'a> = (&'a [&'a str], &'a [(&'a str, f32)]);

    fn toy(entries: &[ToyEntry<'_>]) -> Toy {
        let table = entries
            .iter()
            .map(|(path, next)| {
                (
                    path.iter().map(|t| id(t)).collect(),
                    next.iter().map(|&(t, p)| (id(t), p)).collect(),
                )
            })
            .collect();
        Toy {
            vocab: TEXTS.len(),
            table,
            calls: 0,
        }
    }

    #[test]
    fn completions_spell_the_prefix_through_any_split() {
        // " dep" is spelled by " dep" or by " de"+"p"; "end" is only likely after
        // the split.
        let mut lm = toy(&[
            (&[], &[(" dep", 0.5), (" de", 0.3), (" d", 0.1)]),
            (&[" dep"], &[("loy", 0.6)]),
            (&[" de"], &[("p", 0.9)]),
            (&[" de", "p"], &[("end", 0.8)]),
            (&[" dep", "loy"], &[(".", 0.95)]),
            (&[" de", "p", "end"], &[(".", 0.95)]),
        ]);
        let alts =
            complete_nbest(&index(), SearchParams::default(), " dep", 3, &mut lm).expect("search");
        assert_eq!(alts[0].0, "loy", "{alts:?}");
        let end = alts
            .iter()
            .find(|(w, _)| w == "end")
            .expect("split path found");
        // 0.3·0.9·0.8·P(boundary) over Z ≈ 0.88; the unsplit " dep"+"end" path is
        // < 0.01.
        assert!(end.1 > 0.15, "{alts:?}");
        for (word, conf) in &alts {
            assert!(
                word.chars().all(is_word_char),
                "suffix {word:?} is word chars only"
            );
            assert!((0.0..=1.0).contains(conf));
        }
    }

    #[test]
    fn resuming_matches_searching_for_all_alternatives_up_front() {
        let entries: &[ToyEntry<'_>] = &[
            (&[], &[(" dep", 0.5), (" de", 0.3), (" d", 0.1)]),
            (&[" dep"], &[("loy", 0.6), ("end", 0.2)]),
            (&[" de"], &[("p", 0.9)]),
            (&[" de", "p"], &[("end", 0.8)]),
            (&[" dep", "loy"], &[(".", 0.95)]),
            (&[" de", "p", "end"], &[(".", 0.95)]),
        ];
        let mut eager = toy(entries);
        let all = complete_nbest(&index(), SearchParams::default(), " dep", 3, &mut eager)
            .expect("eager");
        let mut lazy = toy(entries);
        let mut search = Search::new(SearchParams::default(), " dep", 3);
        search.run(&index(), 1, &mut lazy).expect("first");
        let (word, confidence) = search.first().expect("a first completion");
        assert_eq!(word, all[0].0);
        assert!(confidence <= all[0].1, "{confidence} vs {}", all[0].1);
        assert!(
            lazy.calls < eager.calls,
            "{} vs {}",
            lazy.calls,
            eager.calls
        );
        search.run(&index(), 3, &mut lazy).expect("resume");
        assert_eq!(search.finish(3), all);
        assert_eq!(lazy.calls, eager.calls);
    }

    #[test]
    fn a_likely_finished_word_gets_low_confidence() {
        // After " the" the model mostly ends the word (" " / ".") and rarely goes
        // on with "re".
        let there: (&[&str], &[(&str, f32)]) = (&[" the", "re"], &[(".", 0.95)]);
        let finished = toy(&[
            (&[], &[(" the", 0.9)]),
            (&[" the"], &[(" ", 0.6), (".", 0.3), ("re", 0.05)]),
            there,
        ]);
        let open = toy(&[(&[], &[(" the", 0.9)]), (&[" the"], &[("re", 0.9)]), there]);
        let conf = |mut lm: Toy| {
            let alts = complete_nbest(&index(), SearchParams::default(), " the", 1, &mut lm)
                .expect("search");
            assert_eq!(alts.first().map(|(w, _)| w.as_str()), Some("re"));
            alts[0].1
        };
        let (finished, open) = (conf(finished), conf(open));
        assert!(finished < 0.1, "finished-word mass stays in Z: {finished}");
        assert!(open > 0.8, "{open}");
    }

    #[test]
    fn a_token_spelling_prefix_then_boundary_counts_as_finished() {
        // " the." would be one token in real vocabularies; here "the" + boundary
        // inside a covering token.
        let texts = [" the.", " the", "re", "."];
        let index = index_of(&texts);
        let mut lm = Toy {
            vocab: texts.len(),
            table: HashMap::from([
                (vec![], vec![(0, 0.8), (1, 0.2)]),
                (vec![1], vec![(2, 0.9)]),
                (vec![1, 2], vec![(3, 0.9)]),
            ]),
            calls: 0,
        };
        let alts =
            complete_nbest(&index, SearchParams::default(), " the", 1, &mut lm).expect("search");
        assert_eq!(alts[0].0, "re");
        assert!(
            alts[0].1 < 0.2,
            "the covering ' the.' token is finished-word mass: {alts:?}"
        );
    }

    #[test]
    fn inconsistent_prefix_yields_nothing() {
        let mut lm = toy(&[(&[], &[(" the", 0.9)])]);
        let alts =
            complete_nbest(&index(), SearchParams::default(), " zq", 3, &mut lm).expect("search");
        assert!(alts.is_empty());
    }

    #[test]
    fn expansions_respect_the_budget() {
        let mut lm = toy(&[(&[], &[(" dep", 0.9)])]);
        let params = SearchParams {
            max_expand: 3,
            ..SearchParams::default()
        };
        let _ = complete_nbest(&index(), params, " dep", 1, &mut lm).expect("search");
        assert!(lm.calls <= 3, "{} forwards", lm.calls);
    }
}
