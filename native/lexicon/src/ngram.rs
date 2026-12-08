//! Personal word trigram model for completing the word being typed from the
//! one or two words before it.
//!
//! Counts come from the person's own prompts, so most contexts are rare; the
//! model therefore interpolates trigram, bigram and a unigram level that is
//! itself a Dirichlet mixture of personal counts and the general-English prior,
//! and finally mixes in a cache of recently used words. A suggestion is the
//! most probable word extending the prefix, with confidence equal to its share
//! of the probability mass of all words extending the prefix (the prefix itself
//! included, so a prefix that is usually a whole word yields low confidence).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ops::Bound;

use crate::fast_hash::FastMap;
use crate::prose::{Token, tokens};
use crate::text::{is_js_space, letter_count, normalize_word};
use crate::trie::CommonTrie;

/// Sentence start, padding every sentence to a full trigram context.
pub const BOS: u32 = 0;
const UNKNOWN: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Smoothing {
    /// Witten-Bell interpolation: back-off weight grows with the number of distinct followers.
    WittenBell,
    /// Interpolated absolute discounting.
    Absolute,
    /// Interpolated Kneser-Ney: lower orders use continuation counts.
    KneserNey,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NgramConfig {
    pub smoothing: Smoothing,
    /// Discount for absolute discounting and Kneser-Ney.
    pub discount: f64,
    /// Pseudo-count of the general-English prior in the unigram level.
    pub prior_weight: f64,
    /// Weight of the recent-word cache in the final mixture.
    pub cache_weight: f64,
    /// Number of recent history tokens the cache remembers.
    pub cache_size: usize,
    /// Minimum letters typed before suggesting.
    pub min_prefix: usize,
}

/// Defaults are the settings tuned offline on the person's own history (see
/// `docs/bench/tier1-results.md`).
impl Default for NgramConfig {
    fn default() -> Self {
        NgramConfig {
            smoothing: Smoothing::KneserNey,
            discount: 0.8,
            prior_weight: 3000.0,
            cache_weight: 0.05,
            cache_size: 400,
            min_prefix: 2,
        }
    }
}

/// Followers of one context.
#[derive(Clone, Debug, Default)]
struct Context {
    total: u32,
    /// Distinct follower ids, kept sorted by word text for prefix ranges.
    followers: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct Ngram {
    config: NgramConfig,
    words: Vec<String>,
    ids: HashMap<String, u32>,
    sorted: BTreeMap<String, u32>,
    unigram: Vec<u32>,
    unigram_total: u64,
    /// Distinct left neighbours of each word (Kneser-Ney unigram level).
    continuation: Vec<u32>,
    continuation_total: u64,
    /// General-English frequency of each word, 0 when outside the prior.
    prior_frequency: Vec<f64>,
    bigram: FastMap<(u32, u32), u32>,
    trigram: FastMap<(u32, u32, u32), u32>,
    bigram_contexts: FastMap<u32, Context>,
    trigram_contexts: FastMap<(u32, u32), Context>,
    /// Distinct left neighbours of each bigram (Kneser-Ney bigram level).
    bigram_continuation: FastMap<(u32, u32), u32>,
    bigram_continuation_total: FastMap<u32, u32>,
    recent: VecDeque<u32>,
    /// Occurrences of each word id in `recent`.
    recent_counts: Vec<u32>,
}

/// The word context a lookup conditions on.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WordContext {
    /// The two previous words of the current sentence (BOS-padded), normalized.
    pub previous: [Option<String>; 2],
    /// Counts of the words in the text being typed, added to the cache.
    pub recent: HashMap<String, u32>,
    pub recent_total: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NgramSuggestion {
    pub word: String,
    pub confidence: f64,
}

fn gap_continues_sentence(chars: &[char], from: usize, to: usize) -> bool {
    chars[from..to]
        .iter()
        .all(|&c| (is_js_space(c) && c != '\n') || c == ',')
}

/// Splits text into sentences of normalized prose words. A sentence ends at
/// punctuation other than a comma, a line break, or any non-prose content.
/// The flag tells whether the text ends inside its last sentence.
pub fn sentences(text: &str) -> (Vec<Vec<String>>, bool) {
    let (chars, toks) = tokens(text);
    let mut out: Vec<Vec<String>> = vec![Vec::new()];
    let mut last_end = 0;
    let mut open = true;
    for token in toks {
        match token {
            Token::Prose(w) => {
                if !gap_continues_sentence(&chars, last_end, w.start)
                    && !out.last().unwrap().is_empty()
                {
                    out.push(Vec::new());
                }
                out.last_mut().unwrap().push(w.word);
                last_end = w.end;
                open = true;
            }
            Token::Rejected { end, .. } => {
                if !out.last().unwrap().is_empty() {
                    out.push(Vec::new());
                }
                last_end = end;
                open = false;
            }
        }
    }
    let open = open && gap_continues_sentence(&chars, last_end, chars.len());
    out.retain(|s| !s.is_empty());
    (out, open)
}

impl WordContext {
    /// The context for a word that starts right after `before`.
    pub fn from_before(before: &str) -> Self {
        let (sentences, open) = sentences(before);
        let mut previous = [None, None];
        if open && let Some(last) = sentences.last() {
            let n = last.len();
            previous[1] = last.get(n.wrapping_sub(1)).cloned();
            previous[0] = if n >= 2 {
                last.get(n - 2).cloned()
            } else {
                None
            };
        }
        let mut recent = HashMap::new();
        let mut recent_total = 0;
        for w in sentences.into_iter().flatten() {
            *recent.entry(w).or_insert(0) += 1;
            recent_total += 1;
        }
        WordContext {
            previous,
            recent,
            recent_total,
        }
    }
}

impl Ngram {
    pub fn new(config: NgramConfig) -> Self {
        let mut n = Ngram {
            config,
            ..Default::default()
        };
        n.intern("<s>", &CommonTrie::default());
        n
    }

    pub fn config(&self) -> &NgramConfig {
        &self.config
    }

    pub fn set_config(&mut self, config: NgramConfig) {
        self.config = config;
        while self.recent.len() > config.cache_size {
            self.forget_recent();
        }
    }

    fn intern(&mut self, word: &str, prior: &CommonTrie) -> u32 {
        if let Some(&id) = self.ids.get(word) {
            return id;
        }
        let id = self.words.len() as u32;
        self.words.push(word.to_string());
        self.ids.insert(word.to_string(), id);
        if id != BOS {
            self.sorted.insert(word.to_string(), id);
        }
        self.unigram.push(0);
        self.continuation.push(0);
        self.recent_counts.push(0);
        self.prior_frequency
            .push(prior.frequency(word).unwrap_or(0.0));
        id
    }

    fn id(&self, word: Option<&str>) -> u32 {
        match word {
            None => BOS,
            Some(w) => self.ids.get(w).copied().unwrap_or(UNKNOWN),
        }
    }

    fn insert_follower(words: &[String], ctx: &mut Context, w: u32) {
        let key = &words[w as usize];
        if let Err(at) = ctx
            .followers
            .binary_search_by(|f| words[*f as usize].as_str().cmp(key))
        {
            ctx.followers.insert(at, w);
        }
    }

    fn forget_recent(&mut self) {
        if let Some(old) = self.recent.pop_front() {
            self.recent_counts[old as usize] -= 1;
        }
    }

    fn remember(&mut self, w: u32) {
        self.recent.push_back(w);
        self.recent_counts[w as usize] += 1;
        while self.recent.len() > self.config.cache_size {
            self.forget_recent();
        }
    }

    /// Adds one sentence of normalized words; `prior` supplies the general-English frequency of new words.
    pub fn learn_sentence(&mut self, sentence: &[String], prior: &CommonTrie) {
        let ids: Vec<u32> = sentence.iter().map(|w| self.intern(w, prior)).collect();
        let (mut t, mut u) = (BOS, BOS);
        for &w in &ids {
            self.unigram[w as usize] += 1;
            self.unigram_total += 1;

            let bigram = self.bigram.entry((u, w)).or_insert(0);
            *bigram += 1;
            if *bigram == 1 {
                self.continuation[w as usize] += 1;
                self.continuation_total += 1;
                let ctx = self.bigram_contexts.entry(u).or_default();
                Self::insert_follower(&self.words, ctx, w);
            }
            self.bigram_contexts.entry(u).or_default().total += 1;

            let trigram = self.trigram.entry((t, u, w)).or_insert(0);
            *trigram += 1;
            if *trigram == 1 {
                *self.bigram_continuation.entry((u, w)).or_insert(0) += 1;
                *self.bigram_continuation_total.entry(u).or_insert(0) += 1;
                let ctx = self.trigram_contexts.entry((t, u)).or_default();
                Self::insert_follower(&self.words, ctx, w);
            }
            self.trigram_contexts.entry((t, u)).or_default().total += 1;

            self.remember(w);
            (t, u) = (u, w);
        }
    }

    pub fn learn_prompt(&mut self, text: &str, prior: &CommonTrie) {
        for sentence in sentences(text).0 {
            self.learn_sentence(&sentence, prior);
        }
    }

    pub fn vocabulary_size(&self) -> usize {
        self.words.len() - 1
    }

    fn unigram_level(&self, w: u32) -> (f64, f64) {
        let kn = self.config.smoothing == Smoothing::KneserNey;
        let count = match w {
            UNKNOWN => 0.0,
            w if kn => self.continuation[w as usize] as f64,
            w => self.unigram[w as usize] as f64,
        };
        let total = if kn {
            self.continuation_total
        } else {
            self.unigram_total
        } as f64;
        (count, total)
    }

    /// Interpolates one level: returns (own part for `count`, back-off weight)
    /// for a context seen `total` times with `distinct` followers.
    fn level(&self, count: f64, total: f64, distinct: f64) -> (f64, f64) {
        if total == 0.0 {
            return (0.0, 1.0);
        }
        match self.config.smoothing {
            Smoothing::WittenBell => (count / (total + distinct), distinct / (total + distinct)),
            Smoothing::Absolute | Smoothing::KneserNey => {
                let d = self.config.discount;
                ((count - d).max(0.0) / total, d * distinct / total)
            }
        }
    }

    fn bigram_stats(&self, u: u32, w: u32) -> (f64, f64, f64) {
        if self.config.smoothing == Smoothing::KneserNey {
            let total = self.bigram_continuation_total.get(&u).copied().unwrap_or(0) as f64;
            let distinct = self
                .bigram_contexts
                .get(&u)
                .map_or(0, |c| c.followers.len()) as f64;
            let count = self.bigram_continuation.get(&(u, w)).copied().unwrap_or(0) as f64;
            (count, total, distinct)
        } else {
            let ctx = self.bigram_contexts.get(&u);
            let count = self.bigram.get(&(u, w)).copied().unwrap_or(0) as f64;
            (
                count,
                ctx.map_or(0, |c| c.total) as f64,
                ctx.map_or(0, |c| c.followers.len()) as f64,
            )
        }
    }

    fn trigram_stats(&self, t: u32, u: u32, w: u32) -> (f64, f64, f64) {
        let ctx = self.trigram_contexts.get(&(t, u));
        let count = self.trigram.get(&(t, u, w)).copied().unwrap_or(0) as f64;
        (
            count,
            ctx.map_or(0, |c| c.total) as f64,
            ctx.map_or(0, |c| c.followers.len()) as f64,
        )
    }

    fn range<'a>(
        &'a self,
        ctx: Option<&'a Context>,
        prefix: &'a str,
    ) -> impl Iterator<Item = u32> + 'a {
        let followers = ctx.map_or(&[][..], |c| &c.followers[..]);
        let start = followers.partition_point(|&f| self.words[f as usize].as_str() < prefix);
        followers[start..]
            .iter()
            .copied()
            .take_while(move |&f| self.words[f as usize].starts_with(prefix))
    }

    /// Most probable word extending `prefix` (normalized) after `context`.
    pub fn suggest(
        &self,
        prior: &CommonTrie,
        context: &WordContext,
        prefix: &str,
    ) -> Option<NgramSuggestion> {
        if letter_count(prefix) < self.config.min_prefix {
            return None;
        }
        let t = self.id(context.previous[0].as_deref());
        let u = self.id(context.previous[1].as_deref());
        let prior_total = prior.total_frequency().max(f64::MIN_POSITIVE);
        let alpha = self.config.prior_weight;

        let (_, unigram_total) = self.unigram_level(UNKNOWN);
        let p1 = |count: f64, prior_frequency: f64| {
            (count + alpha * prior_frequency / prior_total) / (unigram_total + alpha)
        };

        let bigram_ctx = (u != UNKNOWN)
            .then(|| self.bigram_contexts.get(&u))
            .flatten();
        let (_, total2, distinct2) = self.bigram_stats(u, UNKNOWN);
        let gamma2 = if u == UNKNOWN {
            1.0
        } else {
            self.level(0.0, total2, distinct2).1
        };
        let trigram_ctx = (t != UNKNOWN && u != UNKNOWN)
            .then(|| self.trigram_contexts.get(&(t, u)))
            .flatten();
        let (_, total3, distinct3) = if trigram_ctx.is_some() {
            self.trigram_stats(t, u, UNKNOWN)
        } else {
            (0.0, 0.0, 0.0)
        };
        let gamma3 = self.level(0.0, total3, distinct3).1;
        let cache_total = (self.recent.len() + context.recent_total as usize) as f64;
        let mu = if cache_total > 0.0 {
            self.config.cache_weight
        } else {
            0.0
        };
        let per_cache = 1.0 / cache_total.max(1.0);

        let probability = |id: u32, word: &str, prior_frequency: f64| -> f64 {
            let count = self.unigram_level(id).0;
            let p1 = p1(count, prior_frequency);
            let p2 = if bigram_ctx.is_none() {
                gamma2 * p1
            } else {
                let (count, total, distinct) = self.bigram_stats(u, id);
                let (own, gamma) = self.level(count, total, distinct);
                own + gamma * p1
            };
            let p3 = if trigram_ctx.is_none() {
                gamma3 * p2
            } else {
                let (count, total, distinct) = self.trigram_stats(t, u, id);
                let (own, gamma) = self.level(count, total, distinct);
                own + gamma * p2
            };
            let history = if id == UNKNOWN {
                0
            } else {
                self.recent_counts[id as usize]
            };
            let in_prompt = context.recent.get(word).copied().unwrap_or(0);
            (1.0 - mu) * p3 + mu * (history + in_prompt) as f64 * per_cache
        };

        let mut best: Option<(&str, f64)> = None;

        // Personal words. Those that never followed `u` have no bigram or
        // trigram part, so their probability needs no per-word table lookups;
        // followers and words of the current prompt are re-scored in full below,
        // which can only raise their value.
        let chain = (1.0 - mu) * gamma3 * gamma2;
        let (mut personal_mass, mut history_mass) = (0.0, 0.0);
        for (word, &id) in self
            .sorted
            .range::<str, _>((Bound::Included(prefix), Bound::Unbounded))
        {
            if !word.starts_with(prefix) {
                break;
            }
            let count = self.unigram_level(id).0;
            let history = self.recent_counts[id as usize] as f64;
            personal_mass += count;
            history_mass += history;
            offer(
                prefix,
                word,
                chain * p1(count, self.prior_frequency[id as usize]) + mu * history * per_cache,
                &mut best,
            );
        }
        let subtree = prior.subtree(prefix);
        let m1 =
            (personal_mass + alpha * subtree.sum / 1e6 / prior_total) / (unigram_total + alpha);

        let mut m2_own = 0.0;
        for w in self.range(bigram_ctx, prefix) {
            let (count, total, distinct) = self.bigram_stats(u, w);
            m2_own += self.level(count, total, distinct).0;
            let word = self.words[w as usize].as_str();
            offer(
                prefix,
                word,
                probability(w, word, self.prior_frequency[w as usize]),
                &mut best,
            );
        }
        let m2 = m2_own + gamma2 * m1;
        let mut m3_own = 0.0;
        for w in self.range(trigram_ctx, prefix) {
            let (count, total, distinct) = self.trigram_stats(t, u, w);
            m3_own += self.level(count, total, distinct).0;
        }
        let m3 = m3_own + gamma3 * m2;

        let mut prompt_mass = 0.0;
        for (word, &c) in &context.recent {
            if word.starts_with(prefix) {
                prompt_mass += c as f64;
                let id = self.ids.get(word).copied().unwrap_or(UNKNOWN);
                let freq = if id == UNKNOWN {
                    prior.frequency(word).unwrap_or(0.0)
                } else {
                    self.prior_frequency[id as usize]
                };
                offer(prefix, word, probability(id, word, freq), &mut best);
            }
        }
        for id in subtree.top.into_iter().flatten() {
            let word = prior.word(id);
            if !self.ids.contains_key(word) {
                offer(
                    prefix,
                    word,
                    probability(UNKNOWN, word, prior.word_frequency(id)),
                    &mut best,
                );
            }
        }

        let mass = (1.0 - mu) * m3 + mu * (history_mass + prompt_mass) * per_cache;
        let (word, p) = best?;
        if mass <= 0.0 {
            return None;
        }
        Some(NgramSuggestion {
            word: word.to_string(),
            confidence: (p / mass).min(1.0),
        })
    }

    pub(crate) fn words(&self) -> &[String] {
        &self.words
    }

    pub(crate) fn recent_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.recent.iter().copied()
    }

    pub(crate) fn trigram_counts(&self) -> impl Iterator<Item = (&(u32, u32, u32), &u32)> {
        self.trigram.iter()
    }

    /// Restores counts from trigram occurrences; every lower-order count is derived from them.
    pub(crate) fn restore(
        config: NgramConfig,
        prior: &CommonTrie,
        words: Vec<String>,
        trigrams: Vec<((u32, u32, u32), u32)>,
        recent: Vec<u32>,
    ) -> Option<Self> {
        let mut n = Ngram::new(config);
        if words.first().map(String::as_str) != Some("<s>") {
            return None;
        }
        for w in &words[1..] {
            if n.ids.contains_key(w) {
                return None;
            }
            n.intern(w, prior);
        }
        let size = n.words.len() as u32;
        for ((t, u, w), count) in trigrams {
            if t >= size || u >= size || w >= size || w == BOS || count == 0 {
                return None;
            }
            n.add_trigram(t, u, w, count);
        }
        for id in recent {
            if id >= size {
                return None;
            }
            n.remember(id);
        }
        Some(n)
    }

    fn add_trigram(&mut self, t: u32, u: u32, w: u32, count: u32) {
        self.unigram[w as usize] += count;
        self.unigram_total += count as u64;
        let bigram = self.bigram.entry((u, w)).or_insert(0);
        let new_bigram = *bigram == 0;
        *bigram += count;
        if new_bigram {
            self.continuation[w as usize] += 1;
            self.continuation_total += 1;
            let ctx = self.bigram_contexts.entry(u).or_default();
            Self::insert_follower(&self.words, ctx, w);
        }
        self.bigram_contexts.entry(u).or_default().total += count;
        let trigram = self.trigram.entry((t, u, w)).or_insert(0);
        let new_trigram = *trigram == 0;
        *trigram += count;
        if new_trigram {
            *self.bigram_continuation.entry((u, w)).or_insert(0) += 1;
            *self.bigram_continuation_total.entry(u).or_insert(0) += 1;
            let ctx = self.trigram_contexts.entry((t, u)).or_default();
            Self::insert_follower(&self.words, ctx, w);
        }
        self.trigram_contexts.entry((t, u)).or_default().total += count;
    }
}

/// Keeps the most probable word strictly longer than the prefix, ties to the lexically smaller.
fn offer<'a>(prefix: &str, word: &'a str, p: f64, best: &mut Option<(&'a str, f64)>) {
    if word.len() > prefix.len() && best.is_none_or(|(b, bp)| p > bp || (p == bp && word < b)) {
        *best = Some((word, p));
    }
}

/// The normalized form of a raw prefix the n-gram model matches against.
pub fn normalize_prefix(raw: &str) -> String {
    normalize_word(raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prior() -> CommonTrie {
        CommonTrie::new(vec![
            ("the".into(), 0.05),
            ("deploy".into(), 1e-5),
            ("depend".into(), 2e-5),
        ])
    }

    #[test]
    fn context_follows_the_sentence() {
        let c = WordContext::from_before("We should. Please deploy the ");
        assert_eq!(c.previous, [Some("deploy".into()), Some("the".into())]);
        let c = WordContext::from_before("done. ");
        assert_eq!(c.previous, [None, None]);
        let c = WordContext::from_before("see `code` ");
        assert_eq!(c.previous, [None, None]);
    }

    #[test]
    fn learns_context_specific_words() {
        for smoothing in [
            Smoothing::WittenBell,
            Smoothing::Absolute,
            Smoothing::KneserNey,
        ] {
            let mut n = Ngram::new(NgramConfig {
                smoothing,
                cache_weight: 0.0,
                ..Default::default()
            });
            for _ in 0..5 {
                n.learn_prompt("please deploy the staging cluster", &prior());
                n.learn_prompt("we depend on the stable branch", &prior());
            }
            let ctx = WordContext::from_before("please deploy the ");
            assert_eq!(
                n.suggest(&prior(), &ctx, "st").unwrap().word,
                "staging",
                "{smoothing:?}"
            );
            let ctx = WordContext::from_before("we depend on the ");
            assert_eq!(
                n.suggest(&prior(), &ctx, "st").unwrap().word,
                "stable",
                "{smoothing:?}"
            );
        }
    }

    #[test]
    fn handles_vietnamese() {
        let mut n = Ngram::new(NgramConfig::default());
        let nfd: String =
            unicode_normalization::UnicodeNormalization::nfd("kiểm tra chức năng người dùng")
                .collect();
        n.learn_prompt(&nfd, &CommonTrie::default());
        n.learn_prompt("kiểm tra chức năng người dùng", &CommonTrie::default());
        let ctx = WordContext::from_before("kiểm tra chức năng ");
        let s = n
            .suggest(&CommonTrie::default(), &ctx, &normalize_prefix("ngư"))
            .unwrap();
        assert_eq!(s.word, "người");
    }
}
