//! Character classes and word normalization with the exact semantics of the
//! JavaScript dictionary (`src/dictionary/lexicon.ts`): Unicode general
//! categories for `\p{L}` / `\p{M}`, JavaScript `\s`, and JavaScript case
//! mapping, so both implementations accept and rank the same words.

use unicode_general_category::{GeneralCategory as G, get_general_category};
use unicode_normalization::UnicodeNormalization;

/// `\p{L}`.
pub fn is_letter(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphabetic();
    }
    matches!(
        get_general_category(c),
        G::UppercaseLetter
            | G::LowercaseLetter
            | G::TitlecaseLetter
            | G::ModifierLetter
            | G::OtherLetter
    )
}

/// `\p{M}`.
pub fn is_mark(c: char) -> bool {
    !c.is_ascii()
        && matches!(
            get_general_category(c),
            G::NonspacingMark | G::SpacingMark | G::EnclosingMark
        )
}

pub fn is_lower(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_lowercase();
    }
    get_general_category(c) == G::LowercaseLetter
}

pub fn is_upper(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_uppercase();
    }
    get_general_category(c) == G::UppercaseLetter
}

/// `[\p{L}\p{M}'’]`: a character of a word candidate in prompt text.
pub fn is_word_char(c: char) -> bool {
    c == '\'' || c == '\u{2019}' || is_letter(c) || is_mark(c)
}

/// JavaScript `\s`, which is also the set `String.prototype.trim` strips.
pub const fn is_js_space(c: char) -> bool {
    matches!(
        c,
        '\t' | '\n' | '\u{0B}' | '\u{0C}' | '\r' | ' ' | '\u{A0}' | '\u{1680}' | '\u{2000}'
            ..='\u{200A}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202F}'
                | '\u{205F}'
                | '\u{3000}'
                | '\u{FEFF}'
    )
}

pub fn utf16_len(s: &str) -> usize {
    s.chars().map(char::len_utf16).sum()
}

/// `normalizeWord`: NFC, typographic apostrophe folded to ASCII, lowercase, NFC.
pub fn normalize_word(word: &str) -> String {
    if word.is_ascii() {
        return word.to_ascii_lowercase();
    }
    let nfc: String = word
        .nfc()
        .map(|c| if c == '\u{2019}' { '\'' } else { c })
        .collect();
    nfc.to_lowercase().nfc().collect()
}

/// `validWord`: letter/mark runs joined by single apostrophes, 2 to 64 code points.
pub fn valid_word(word: &str) -> bool {
    let mut count = 0usize;
    let mut previous_apostrophe = true;
    for c in word.chars() {
        count += 1;
        if c == '\'' {
            if previous_apostrophe {
                return false;
            }
            previous_apostrophe = true;
        } else if is_letter(c) || is_mark(c) {
            previous_apostrophe = false;
        } else {
            return false;
        }
    }
    !previous_apostrophe && (2..=64).contains(&count)
}

pub fn letter_count(s: &str) -> usize {
    s.chars().filter(|&c| is_letter(c)).count()
}

/// The casing a typed prefix asks the suggestion to follow, or `None` when the
/// prefix is mixed case and no completion should be offered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Casing {
    /// Lowercase or title case: the suffix stays lowercase.
    Plain,
    /// Every cased character is uppercase (including prefixes without cased characters).
    Upper,
}

pub fn casing_of(raw: &str) -> Option<Casing> {
    let upper = raw.to_uppercase();
    if raw == upper {
        return Some(Casing::Upper);
    }
    if raw == raw.to_lowercase() {
        return Some(Casing::Plain);
    }
    // JavaScript title case uppercases the first UTF-16 unit; an astral first
    // character is a lone surrogate there and stays unchanged.
    let mut chars = raw.chars();
    let first = chars.next()?;
    let rest = chars.as_str().to_lowercase();
    let mut title = String::with_capacity(raw.len());
    if first.len_utf16() == 1 {
        title.extend(first.to_uppercase());
    } else {
        title.push(first);
    }
    title.push_str(&rest);
    (raw == title).then_some(Casing::Plain)
}

/// Applies the typed prefix's casing and apostrophe style to a lowercase suffix.
pub fn style_suffix(raw_prefix: &str, casing: Casing, suffix: &str) -> String {
    let mut out = match casing {
        Casing::Upper => suffix.to_uppercase(),
        Casing::Plain => suffix.to_string(),
    };
    if raw_prefix.contains('\u{2019}') {
        out = out.replace('\'', "\u{2019}");
    }
    out
}

/// Code-point order, the tie-break the JavaScript ranking uses (`lexical`).
pub fn lexical(a: &str, b: &str) -> std::cmp::Ordering {
    a.cmp(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_vietnamese_from_nfd() {
        let nfd: String = "Người".nfd().collect();
        assert_eq!(normalize_word(&nfd), "người");
        assert!(valid_word("người"));
    }

    #[test]
    fn casing_matches_javascript_rules() {
        assert_eq!(casing_of("dep"), Some(Casing::Plain));
        assert_eq!(casing_of("Dep"), Some(Casing::Plain));
        assert_eq!(casing_of("DEP"), Some(Casing::Upper));
        assert_eq!(casing_of("dEp"), None);
        assert_eq!(casing_of("Đườ"), Some(Casing::Plain));
    }

    #[test]
    fn valid_word_rules() {
        assert!(valid_word("don't"));
        assert!(!valid_word("'tis"));
        assert!(!valid_word("a"));
        assert!(!valid_word("ab''c"));
    }
}
