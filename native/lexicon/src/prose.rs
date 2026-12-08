//! Prose gating with the exact semantics of `src/completion/markdown-prose.ts`
//! (`maskNonProse`) and `src/completion/prose-gate.ts` (`isProseWord`,
//! `ProseSource`): only words the editor would offer completion for are learned
//! or completed. Positions are char indices; the length caps count UTF-16 units
//! as the editor does.

use crate::text::{is_js_space, is_lower, is_upper, is_word_char, normalize_word, valid_word};

const MAX_PROSE_BUFFER_LENGTH: usize = 20_000;
const MAX_PROSE_LINE_LENGTH: usize = 1_000;
const CODEISH: &[char] = &['\\', '/', '@', '_', '=', ':', '{', '}', '[', ']', '<', '>'];

fn utf16(chars: &[char]) -> usize {
    chars.iter().map(|c| c.len_utf16()).sum()
}

fn starts_with(text: &[char], at: usize, pattern: &str) -> bool {
    let mut i = at;
    for p in pattern.chars() {
        if text.get(i) != Some(&p) {
            return false;
        }
        i += 1;
    }
    true
}

fn find(text: &[char], from: usize, pattern: &str) -> Option<usize> {
    (from..text.len()).find(|&i| starts_with(text, i, pattern))
}

fn backtick_run_end(text: &[char], i: usize) -> usize {
    let mut j = i;
    while j < text.len() && text[j] == '`' {
        j += 1;
    }
    j
}

fn find_backtick_close(text: &[char], from: usize, run: usize, masked: &[bool]) -> Option<usize> {
    let mut k = from;
    while k < text.len() {
        if masked[k] {
            k += 1;
            continue;
        }
        if text[k] == '`' {
            let e = backtick_run_end(text, k);
            if e - k == run {
                return Some(e);
            }
            k = e;
            continue;
        }
        k += 1;
    }
    None
}

/// `[A-Za-z][A-Za-z0-9-]*` at `at`; returns the end index.
fn tag_name(text: &[char], at: usize) -> Option<usize> {
    if !text.get(at)?.is_ascii_alphabetic() {
        return None;
    }
    let mut j = at + 1;
    while j < text.len() && (text[j].is_ascii_alphanumeric() || text[j] == '-') {
        j += 1;
    }
    Some(j)
}

fn find_tag_end(text: &[char], from: usize) -> Option<usize> {
    let mut quote: Option<char> = None;
    for (k, &ch) in text.iter().enumerate().skip(from) {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => quote = Some(ch),
            '>' => return Some(k),
            '<' => return None,
            _ => {}
        }
    }
    None
}

fn eq_ignore_ascii_case(a: &[char], b: &[char]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.eq_ignore_ascii_case(y))
}

fn find_matching_close(
    text: &[char],
    start: usize,
    name: &[char],
    masked: &[bool],
) -> Option<usize> {
    let mut depth = 1;
    let mut k = start;
    while k < text.len() {
        if masked[k] || text[k] != '<' {
            k += 1;
            continue;
        }
        let mut m = k + 1;
        let mut closing = false;
        if text.get(m) == Some(&'/') {
            closing = true;
            m += 1;
        }
        let Some(name_end) = tag_name(text, m) else {
            k += 1;
            continue;
        };
        let Some(gt) = find_tag_end(text, name_end) else {
            k += 1;
            continue;
        };
        if eq_ignore_ascii_case(&text[m..name_end], name) {
            if closing {
                depth -= 1;
                if depth == 0 {
                    return Some(gt + 1);
                }
            } else if text[gt - 1] != '/' {
                depth += 1;
            }
        }
        k = gt + 1;
    }
    None
}

fn mask_tag_at(text: &[char], i: usize, masked: &mut [bool]) -> usize {
    let n = text.len();
    if starts_with(text, i, "<!--") {
        let stop = find(text, i + 4, "-->").map_or(n, |e| e + 3);
        masked[i..stop].iter_mut().for_each(|m| *m = true);
        return stop;
    }
    let mut j = i + 1;
    let mut closing = false;
    if text.get(j) == Some(&'/') {
        closing = true;
        j += 1;
    }
    let Some(name_end) = tag_name(text, j) else {
        return i;
    };
    let Some(gt) = find_tag_end(text, name_end) else {
        return i;
    };
    let tag_end = gt + 1;
    let self_closing = text[gt - 1] == '/';
    masked[i..tag_end].iter_mut().for_each(|m| *m = true);
    if closing || self_closing {
        return tag_end;
    }
    let Some(close) = find_matching_close(text, tag_end, &text[j..name_end], masked) else {
        return tag_end;
    };
    masked[tag_end..close].iter_mut().for_each(|m| *m = true);
    close
}

/// `FENCE_RE = /^( {0,3})([`~]{3,})/`: (indent, marker length).
fn fence(line: &[char]) -> Option<(usize, usize)> {
    let indent = line.iter().take_while(|&&c| c == ' ').count();
    if indent > 3 {
        return None;
    }
    let marker = line[indent..]
        .iter()
        .take_while(|&&c| c == '`' || c == '~')
        .count();
    (marker >= 3).then_some((indent, marker))
}

/// `maskNonProse`: true for every char inside a fenced code block, inline code
/// span, or HTML/XML construct (newlines stay unmasked).
pub fn mask_non_prose(text: &[char]) -> Vec<bool> {
    let n = text.len();
    let mut masked = vec![false; n];
    if !text.contains(&'`') && !text.contains(&'<') && find(text, 0, "~~~").is_none() {
        return masked;
    }
    let mut fence_char: Option<char> = None;
    let mut fence_len = 0;
    let mut line_start = 0;
    while line_start <= n {
        let nl = (line_start..n).find(|&i| text[i] == '\n').unwrap_or(n);
        let line = &text[line_start..nl];
        let open = fence(line);
        if let Some(fc) = fence_char {
            masked[line_start..nl].iter_mut().for_each(|m| *m = true);
            if let Some((indent, len)) = open
                && line[indent] == fc
                && len >= fence_len
                && line[indent + len..].iter().all(|&c| is_js_space(c))
            {
                fence_char = None;
                fence_len = 0;
            }
        } else if let Some((indent, len)) = open {
            let ch = line[indent];
            if !(ch == '`' && line[indent + len..].contains(&'`')) {
                fence_char = Some(ch);
                fence_len = len;
                masked[line_start..nl].iter_mut().for_each(|m| *m = true);
            }
        }
        if nl == n {
            break;
        }
        line_start = nl + 1;
    }

    let mut i = 0;
    while i < n {
        if masked[i] {
            i += 1;
            continue;
        }
        match text[i] {
            '`' => {
                let run_end = backtick_run_end(text, i);
                if let Some(close) = find_backtick_close(text, run_end, run_end - i, &masked) {
                    masked[i..close].iter_mut().for_each(|m| *m = true);
                    i = close;
                } else {
                    i = run_end;
                }
            }
            '<' => {
                let end = mask_tag_at(text, i, &mut masked);
                i = if end > i { end } else { i + 1 };
            }
            _ => i += 1,
        }
    }
    for (m, &c) in masked.iter_mut().zip(text) {
        if c == '\n' {
            *m = false;
        }
    }
    masked
}

fn has_prose(text: &[char], masked: &[bool], start: usize, end: usize) -> bool {
    (start..end).any(|i| !masked[i] && !is_js_space(text[i]))
}

/// `isProseWord`: the word `[start, end)` of `line` is unmasked, not part of a
/// path- or identifier-like token, and not on a command line.
pub fn is_prose_word(line: &[char], masked: &[bool], start: usize, end: usize) -> bool {
    if end <= start || end > line.len() {
        return false;
    }
    if !has_prose(line, masked, start, end) {
        return false;
    }
    let mut token_start = start;
    while token_start > 0 && !is_js_space(line[token_start - 1]) {
        token_start -= 1;
    }
    let mut token_end = end;
    while token_end < line.len() && !is_js_space(line[token_end]) {
        token_end += 1;
    }
    let token = &line[token_start..token_end];
    if token
        .iter()
        .any(|c| CODEISH.contains(c) || c.is_ascii_digit())
    {
        return false;
    }
    if token.windows(2).any(|w| is_lower(w[0]) && is_upper(w[1])) {
        return false;
    }
    let first = line.iter().position(|&c| !is_js_space(c));
    !(first.is_some_and(|f| line[f] == '/')
        || starts_with(line, 0, "->")
        || starts_with(line, 0, "=>"))
}

/// A word occurrence that passes both prose gates.
#[derive(Clone, Debug, PartialEq)]
pub struct ProseWord {
    /// Char index of the first character in the whole text.
    pub start: usize,
    /// Char index one past the last character.
    pub end: usize,
    /// `normalizeWord` of the surface form.
    pub word: String,
}

/// A word-like run in the text, gated or not, in text order.
#[derive(Clone, Debug, PartialEq)]
pub enum Token {
    Prose(ProseWord),
    /// A word candidate the gates rejected (code, path, invalid word...).
    Rejected {
        start: usize,
        end: usize,
    },
}

/// Every `[\p{L}\p{M}'’]+` run of `text` with its gating verdict, as
/// `wordsFromPrompt` evaluates them (line mask and whole-text mask both apply).
pub fn tokens(text: &str) -> (Vec<char>, Vec<Token>) {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    if utf16(&chars) > 20_000 || text.contains("[paste #") {
        return (chars, out);
    }
    let whole_ok = utf16(&chars) <= MAX_PROSE_BUFFER_LENGTH;
    let whole_mask = mask_non_prose(&chars);
    let mut line_start = 0;
    loop {
        let nl = (line_start..chars.len())
            .find(|&i| chars[i] == '\n')
            .unwrap_or(chars.len());
        let line = &chars[line_start..nl];
        let line_ok = whole_ok && utf16(line) <= MAX_PROSE_LINE_LENGTH;
        let line_mask = mask_non_prose(line);
        let mut i = 0;
        while i < line.len() {
            if !is_word_char(line[i]) {
                i += 1;
                continue;
            }
            let start = i;
            while i < line.len() && is_word_char(line[i]) {
                i += 1;
            }
            let surface: String = line[start..i].iter().collect();
            let word = normalize_word(&surface);
            let (s, e) = (line_start + start, line_start + i);
            let ok = valid_word(&word)
                && is_prose_word(line, &line_mask, start, i)
                && line_ok
                && has_prose(&chars, &whole_mask, s, e);
            out.push(if ok {
                Token::Prose(ProseWord {
                    start: s,
                    end: e,
                    word,
                })
            } else {
                Token::Rejected { start: s, end: e }
            });
        }
        if nl == chars.len() {
            break;
        }
        line_start = nl + 1;
    }
    (chars, out)
}

/// `wordsFromPrompt`: the distinct normalized prose words of a prompt, in first-seen order.
pub fn words_from_prompt(text: &str) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for token in tokens(text).1 {
        if let Token::Prose(w) = token
            && seen.insert(w.word.clone())
        {
            out.push(w.word);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_code_and_tags() {
        let words = words_from_prompt(
            "please `skip this` and <b>this</b> but keep words\n```\nfenced text\n```\nafter",
        );
        assert_eq!(words, ["please", "and", "but", "keep", "words", "after"]);
    }

    #[test]
    fn rejects_paths_identifiers_and_commands() {
        assert_eq!(
            words_from_prompt("open src/main.rs camelCase snake_case v2 fine"),
            ["open", "fine"]
        );
        assert!(words_from_prompt("/review this please").is_empty());
    }
}
