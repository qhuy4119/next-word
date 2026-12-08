//! Prefix dictionary with the ranking policy of `src/dictionary/lexicon.ts`
//! (`DictionaryIndex`): a general-English prior plus decayed personal word and
//! acceptance counts, offering a completion only when one word clearly
//! dominates the prefix.
//!
//! Ranking is exact without scanning every word under the prefix. A word's
//! score is `common * 1e6 + personal + 3 * accepted`. The common part is static,
//! so the trie supplies the subtree's common mass and its best two common words;
//! personal and acceptance parts decay with each entry's own age, so they are
//! summed from the (small) personal entries under the prefix at lookup time.
//! Any word with no personal or acceptance part scores at most the trie's
//! second-best common word, so the best two words overall are always among the
//! trie's two and the personal entries.

use std::collections::{BTreeMap, HashMap};
use std::ops::Bound;

use crate::prose::words_from_prompt;
use crate::text::{casing_of, letter_count, normalize_word, style_suffix, valid_word};
use crate::trie::CommonTrie;

pub const ACCEPTANCE_WEIGHT: f64 = 3.0;
pub const MAX_DICTIONARY_COUNT: f64 = 1e9;
pub const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;
const HALF_LIFE_MS: f64 = 30.0 * 86_400_000.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Policy {
    pub min_prefix: usize,
    pub min_score: f64,
    pub min_share: f64,
    pub min_margin: f64,
    pub min_common_frequency: f64,
    pub max_words: usize,
    pub max_pairs: usize,
}

impl Default for Policy {
    fn default() -> Self {
        Policy {
            min_prefix: 3,
            min_score: 1.0,
            min_share: 0.85,
            min_margin: 4.0,
            min_common_frequency: 1e-6,
            max_words: 20_000,
            max_pairs: 20_000,
        }
    }
}

/// Halves a count every 30 days; counts never grow for times before their update.
pub fn decay(count: f64, updated_at: f64, now: f64) -> f64 {
    if count == 0.0 || now <= updated_at {
        return count;
    }
    count * libm::exp2(-(now - updated_at).max(0.0) / HALF_LIFE_MS)
}

#[derive(Clone, Debug, PartialEq)]
pub struct WordStats {
    /// Decayed number of prompts that used the word.
    pub prompt_count: f64,
    /// Lifetime use count; absent in states written before it was tracked.
    pub use_count: Option<f64>,
    pub uses_estimated: bool,
    pub updated_at: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PairStats {
    pub accept_count: f64,
    pub updated_at: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Usage {
    pub count: f64,
    pub estimated: bool,
}

fn word_usage(w: &WordStats) -> Usage {
    Usage {
        count: w.use_count.unwrap_or_else(|| w.prompt_count.round()),
        estimated: w.use_count.is_none() || w.uses_estimated,
    }
}

fn total_usage<'a>(words: impl Iterator<Item = &'a WordStats>, archived: Usage) -> Usage {
    let Usage {
        mut count,
        mut estimated,
    } = archived;
    for w in words {
        let usage = word_usage(w);
        if usage.estimated || count > MAX_SAFE_INTEGER - usage.count {
            estimated = true;
        }
        count = (count + usage.count).min(MAX_SAFE_INTEGER);
    }
    Usage { count, estimated }
}

/// Personal learning state, the persisted part of a dictionary.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PersonalState {
    pub words: BTreeMap<String, WordStats>,
    /// Acceptances by normalized typed prefix, then by accepted word.
    pub pairs: HashMap<String, BTreeMap<String, PairStats>>,
    pub archived_usage: Option<Usage>,
}

impl PersonalState {
    pub fn pair_count(&self) -> usize {
        self.pairs.values().map(BTreeMap::len).sum()
    }
}

/// The dictionary's verdict for one prefix.
#[derive(Clone, Debug, PartialEq)]
pub struct DictSuggestion {
    pub suffix: String,
    pub word: String,
    /// `top / sum`: the share of the prefix's score mass held by the suggested word.
    pub share: f64,
}

#[derive(Clone, Debug)]
pub struct Dictionary {
    common: CommonTrie,
    personal: PersonalState,
    policy: Policy,
    pair_total: usize,
}

struct Candidate<'a> {
    word: &'a str,
    score: f64,
    supported: bool,
}

impl Dictionary {
    pub fn new(common: CommonTrie, policy: Policy) -> Self {
        Dictionary {
            common,
            personal: PersonalState::default(),
            policy,
            pair_total: 0,
        }
    }

    /// Builds the prior from raw `[word, frequency]` entries, applying the same
    /// normalization and validity filter as the JavaScript constructor.
    pub fn from_common_entries<'a>(
        entries: impl IntoIterator<Item = (&'a str, f64)>,
        policy: Policy,
    ) -> Self {
        let mut map: HashMap<String, f64> = HashMap::new();
        for (raw, frequency) in entries {
            let word = normalize_word(raw);
            if valid_word(&word) && frequency.is_finite() && frequency > 0.0 && frequency <= 1.0 {
                map.insert(word, frequency);
            }
        }
        Self::new(CommonTrie::new(map.into_iter().collect()), policy)
    }

    pub fn common(&self) -> &CommonTrie {
        &self.common
    }

    pub fn policy(&self) -> &Policy {
        &self.policy
    }

    pub fn personal(&self) -> &PersonalState {
        &self.personal
    }

    pub fn replace(&mut self, state: PersonalState) {
        self.pair_total = state.pair_count();
        self.personal = state;
    }

    pub fn reset(&mut self) {
        self.replace(PersonalState::default());
    }

    pub fn learn_prompt(&mut self, text: &str, now: f64) {
        let words = words_from_prompt(text);
        self.learn_words(&words, now);
    }

    pub fn learn_words(&mut self, words: &[String], now: f64) {
        let mut seen = std::collections::HashSet::new();
        for word in words {
            if !seen.insert(word.as_str()) || !valid_word(word) {
                continue;
            }
            let old = self.personal.words.get(word);
            let at = now.max(old.map_or(now, |o| o.updated_at));
            let usage = old.map_or(Usage::default(), word_usage);
            let prompt_count = (old.map_or(0.0, |o| decay(o.prompt_count, o.updated_at, at))
                + decay(1.0, now, at))
            .min(MAX_DICTIONARY_COUNT);
            let stats = WordStats {
                prompt_count,
                use_count: Some((usage.count + 1.0).min(MAX_SAFE_INTEGER)),
                uses_estimated: usage.estimated || usage.count == MAX_SAFE_INTEGER,
                updated_at: at,
            };
            self.personal.words.insert(word.clone(), stats);
        }
        self.prune(now);
    }

    pub fn accept(&mut self, raw_prefix: &str, suffix: &str, now: f64) {
        let word = normalize_word(&format!("{raw_prefix}{suffix}"));
        let prefix = normalize_word(raw_prefix);
        if !valid_word(&word) || !word.starts_with(&prefix) || word == prefix {
            return;
        }
        let by_word = self.personal.pairs.entry(prefix).or_default();
        let old = by_word.get(&word);
        let at = now.max(old.map_or(now, |o| o.updated_at));
        let accept_count = (old.map_or(0.0, |o| decay(o.accept_count, o.updated_at, at))
            + decay(1.0, now, at))
        .min(MAX_DICTIONARY_COUNT);
        if old.is_none() {
            self.pair_total += 1;
        }
        by_word.insert(
            word.clone(),
            PairStats {
                accept_count,
                updated_at: at,
            },
        );
        self.personal.words.entry(word).or_insert(WordStats {
            prompt_count: 0.0,
            use_count: Some(0.0),
            uses_estimated: false,
            updated_at: now,
        });
        self.prune(now);
    }

    fn prune(&mut self, now: f64) {
        let policy = self.policy;
        if self.pair_total > policy.max_pairs {
            let mut all: Vec<(String, String, f64)> = Vec::with_capacity(self.pair_total);
            for (prefix, by_word) in &self.personal.pairs {
                for (word, p) in by_word {
                    all.push((
                        prefix.clone(),
                        word.clone(),
                        decay(p.accept_count, p.updated_at, now),
                    ));
                }
            }
            let key = |p: &(String, String, f64)| format!("{}\0{}", p.0, p.1);
            let order = |a: &(String, String, f64), b: &(String, String, f64)| {
                b.2.partial_cmp(&a.2)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| key(a).cmp(&key(b)))
            };
            let keep = policy.max_pairs;
            if keep > 0 {
                all.select_nth_unstable_by(keep - 1, order);
            }
            for (prefix, word, _) in all.drain(keep..) {
                if let Some(by_word) = self.personal.pairs.get_mut(&prefix) {
                    by_word.remove(&word);
                    if by_word.is_empty() {
                        self.personal.pairs.remove(&prefix);
                    }
                }
            }
            self.pair_total = keep;
        }
        if self.personal.words.len() > policy.max_words {
            let mut accepts: HashMap<&str, f64> = HashMap::new();
            for by_word in self.personal.pairs.values() {
                for (word, p) in by_word {
                    *accepts.entry(word.as_str()).or_insert(0.0) +=
                        ACCEPTANCE_WEIGHT * decay(p.accept_count, p.updated_at, now);
                }
            }
            let mut scored: Vec<(&str, f64)> = self
                .personal
                .words
                .iter()
                .map(|(w, s)| {
                    (
                        w.as_str(),
                        decay(s.prompt_count, s.updated_at, now)
                            + accepts.get(w.as_str()).unwrap_or(&0.0),
                    )
                })
                .collect();
            let keep = policy.max_words;
            let order = |a: &(&str, f64), b: &(&str, f64)| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(b.0))
            };
            if keep > 0 {
                scored.select_nth_unstable_by(keep - 1, order);
            }
            let dropped: Vec<String> = scored[keep..].iter().map(|(w, _)| w.to_string()).collect();
            let removed: Vec<WordStats> = dropped
                .iter()
                .filter_map(|w| self.personal.words.remove(w))
                .collect();
            self.personal.archived_usage = Some(total_usage(
                removed.iter(),
                self.personal.archived_usage.unwrap_or_default(),
            ));
            let mut pair_total = 0;
            self.personal.pairs.retain(|_, by_word| {
                by_word.retain(|w, _| self.personal.words.contains_key(w));
                pair_total += by_word.len();
                !by_word.is_empty()
            });
            self.pair_total = pair_total;
        }
    }

    /// Prunes to the policy's capacity and returns the state to persist.
    pub fn snapshot(&mut self, now: f64) -> &PersonalState {
        self.prune(now);
        &self.personal
    }

    /// The suffix to show for a typed prefix, or `None` when no single word dominates.
    pub fn lookup(&self, raw_prefix: &str, now: f64) -> Option<String> {
        self.rank(raw_prefix, now).map(|s| s.suffix)
    }

    pub fn rank(&self, raw_prefix: &str, now: f64) -> Option<DictSuggestion> {
        let prefix = normalize_word(raw_prefix);
        let policy = &self.policy;
        if letter_count(&prefix) < policy.min_prefix {
            return None;
        }
        let casing = casing_of(raw_prefix)?;
        if self.common.frequency(&prefix).is_some() || self.personal.words.contains_key(&prefix) {
            return None;
        }
        let subtree = self.common.subtree(&prefix);
        let pairs = self.personal.pairs.get(&prefix);
        let mut extra = 0.0;
        let mut top: Option<Candidate> = None;
        let mut runner = 0.0f64;
        let score_of = |word: &str, personal: Option<&WordStats>| -> (f64, f64, bool) {
            let common = self.common.frequency(word).unwrap_or(0.0);
            let count = personal.map_or(0.0, |p| decay(p.prompt_count, p.updated_at, now));
            let accepted = pairs
                .and_then(|m| m.get(word))
                .map_or(0.0, |p| decay(p.accept_count, p.updated_at, now));
            let score = common * 1e6 + count + ACCEPTANCE_WEIGHT * accepted;
            let supported = common >= policy.min_common_frequency || count > 1.0 || accepted > 0.0;
            (score, count + ACCEPTANCE_WEIGHT * accepted, supported)
        };

        let mut list: Vec<(&str, f64, bool)> = Vec::new();
        for (word, stats) in self
            .personal
            .words
            .range::<str, _>((Bound::Included(prefix.as_str()), Bound::Unbounded))
        {
            if !word.starts_with(&prefix) {
                break;
            }
            let (score, personal_part, supported) = score_of(word, Some(stats));
            extra += personal_part;
            list.push((word.as_str(), score, supported));
        }
        if let Some(by_word) = pairs {
            for word in by_word.keys() {
                if word.starts_with(&prefix)
                    && !self.personal.words.contains_key(word)
                    && self.common.frequency(word).is_some()
                {
                    let (score, personal_part, supported) = score_of(word, None);
                    extra += personal_part;
                    list.push((word.as_str(), score, supported));
                }
            }
        }
        for id in subtree.top.into_iter().flatten() {
            let word = self.common.word(id);
            if !self.personal.words.contains_key(word) && !list.iter().any(|(w, ..)| *w == word) {
                let (score, _, supported) = score_of(word, None);
                list.push((word, score, supported));
            }
        }
        for (word, score, supported) in list {
            match &top {
                Some(t) if !(score > t.score || (score == t.score && word < t.word)) => {
                    runner = runner.max(score)
                }
                _ => {
                    runner = runner.max(top.as_ref().map_or(0.0, |t| t.score));
                    top = Some(Candidate {
                        word,
                        score,
                        supported,
                    });
                }
            }
        }
        let sum = subtree.sum + extra;
        let top = top?;
        if !top.supported
            || top.score < policy.min_score
            || sum == 0.0
            || sum.is_nan()
            || top.score / sum < policy.min_share
            || (runner != 0.0 && top.score / runner < policy.min_margin)
        {
            return None;
        }
        let suffix = &top.word[prefix.len()..];
        if suffix.is_empty() {
            return None;
        }
        Some(DictSuggestion {
            suffix: style_suffix(raw_prefix, casing, suffix),
            word: top.word.to_string(),
            share: top.score / sum,
        })
    }
}
