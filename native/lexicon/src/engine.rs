//! The tier-1 completion engine: the parity dictionary and the n-gram model
//! behind one lookup, sharing one general-English prior and one learning feed.

use crate::dict::{Dictionary, PersonalState, Policy};
use crate::ngram::{Ngram, NgramConfig, WordContext};
use crate::text::{casing_of, normalize_word, style_suffix};
use crate::trie::CommonTrie;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Dictionary = 1,
    Ngram = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Dictionary,
    Ngram,
    /// The dictionary when it is confident, otherwise the n-gram model above its threshold.
    Combined,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineConfig {
    pub mode: Mode,
    pub policy: Policy,
    pub ngram: NgramConfig,
    /// Minimum n-gram confidence to show a suggestion in `Mode::Ngram`.
    pub ngram_threshold: f64,
    /// Minimum n-gram confidence to show a suggestion the dictionary did not make in `Mode::Combined`.
    pub combined_threshold: f64,
    /// In `Mode::Combined`, n-gram confidence at which a different n-gram word replaces the dictionary's.
    pub override_threshold: f64,
}

/// Defaults are the high-precision operating point from offline tuning: the
/// n-gram model alone at confidence >= 0.9 (precision when shown ~87%).
impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            mode: Mode::Ngram,
            policy: Policy::default(),
            ngram: NgramConfig::default(),
            ngram_threshold: 0.9,
            combined_threshold: 0.9,
            override_threshold: f64::INFINITY,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Suggestion {
    /// Text to insert after the typed prefix, in the prefix's casing.
    pub suffix: String,
    /// Dictionary: the word's share of the prefix's score mass. N-gram: its share of the probability mass.
    pub confidence: f64,
    pub source: Source,
}

#[derive(Clone, Debug)]
pub struct Engine {
    dict: Dictionary,
    ngram: Ngram,
    config: EngineConfig,
    context_for: Option<String>,
    context: WordContext,
}

impl Engine {
    pub fn new(common: CommonTrie, config: EngineConfig) -> Self {
        Engine {
            dict: Dictionary::new(common, config.policy),
            ngram: Ngram::new(config.ngram),
            config,
            context_for: None,
            context: WordContext::default(),
        }
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn set_config(&mut self, config: EngineConfig) {
        self.config = config;
        self.ngram.set_config(config.ngram);
        let personal = self.dict.personal().clone();
        self.dict = Dictionary::new(self.dict.common().clone(), config.policy);
        self.dict.replace(personal);
    }

    pub fn dictionary(&self) -> &Dictionary {
        &self.dict
    }

    pub fn ngram(&self) -> &Ngram {
        &self.ngram
    }

    pub(crate) fn parts_mut(&mut self) -> (&mut Dictionary, &mut Ngram) {
        (&mut self.dict, &mut self.ngram)
    }

    pub(crate) fn replace_state(&mut self, personal: PersonalState, ngram: Ngram) {
        self.dict.replace(personal);
        self.ngram = ngram;
        self.context_for = None;
    }

    /// Clears everything learned from the person; the general-English prior stays.
    pub fn reset(&mut self) {
        self.dict.reset();
        self.ngram = Ngram::new(self.config.ngram);
        self.context_for = None;
    }

    /// Learns a submitted prompt. `now` is milliseconds since the Unix epoch.
    pub fn learn(&mut self, prompt: &str, now: f64) {
        self.dict.learn_prompt(prompt, now);
        self.ngram.learn_prompt(prompt, self.dict.common());
        self.context_for = None;
    }

    /// Records that the person accepted `suffix` after typing `prefix`.
    pub fn accept(&mut self, prefix: &str, suffix: &str, now: f64) {
        self.dict.accept(prefix, suffix, now);
    }

    fn ngram_suggestion(&mut self, before: &str, prefix: &str) -> Option<(String, f64)> {
        if self.context_for.as_deref() != Some(before) {
            self.context = WordContext::from_before(before);
            self.context_for = Some(before.to_string());
        }
        let normalized = normalize_word(prefix);
        let s = self
            .ngram
            .suggest(self.dict.common(), &self.context, &normalized)?;
        Some((s.word[normalized.len()..].to_string(), s.confidence))
    }

    /// Both tiers' unfiltered answers: the dictionary's suffix and the n-gram
    /// model's suffix with its confidence, each in the prefix's casing. Used by
    /// offline evaluation to sweep thresholds without re-running lookups.
    pub fn probe(
        &mut self,
        before: &str,
        prefix: &str,
        now: f64,
    ) -> (Option<String>, Option<(String, f64)>) {
        let Some(casing) = casing_of(prefix) else {
            return (None, None);
        };
        let dictionary = self.dict.lookup(prefix, now);
        let ngram = self
            .ngram_suggestion(before, prefix)
            .map(|(s, c)| (style_suffix(prefix, casing, &s), c));
        (dictionary, ngram)
    }

    /// Completion for the word `prefix` typed right after `before`.
    pub fn lookup(&mut self, before: &str, prefix: &str, now: f64) -> Option<Suggestion> {
        let casing = casing_of(prefix)?;
        let dictionary = |engine: &Engine| {
            engine.dict.rank(prefix, now).map(|s| Suggestion {
                suffix: s.suffix,
                confidence: s.share,
                source: Source::Dictionary,
            })
        };
        let styled = |suffix: String, confidence: f64| Suggestion {
            suffix: style_suffix(prefix, casing, &suffix),
            confidence,
            source: Source::Ngram,
        };
        match self.config.mode {
            Mode::Dictionary => dictionary(self),
            Mode::Ngram => {
                let threshold = self.config.ngram_threshold;
                self.ngram_suggestion(before, prefix)
                    .filter(|(_, c)| *c >= threshold)
                    .map(|(s, c)| styled(s, c))
            }
            Mode::Combined => {
                let from_dictionary = dictionary(self);
                let (combined, override_at) = (
                    self.config.combined_threshold,
                    self.config.override_threshold,
                );
                if from_dictionary.is_some() && override_at > 1.0 {
                    return from_dictionary;
                }
                let from_ngram = self.ngram_suggestion(before, prefix);
                match (from_dictionary, from_ngram) {
                    (Some(d), Some((s, c)))
                        if c >= override_at && style_suffix(prefix, casing, &s) != d.suffix =>
                    {
                        Some(styled(s, c))
                    }
                    (Some(d), _) => Some(d),
                    (None, Some((s, c))) if c >= combined => Some(styled(s, c)),
                    _ => None,
                }
            }
        }
    }
}
