//! Binary files for the general-English prior (model) and the per-user
//! learned state.
//!
//! Both start with a 4-byte magic and a little-endian `u16` version; readers
//! reject other versions instead of guessing. Integers are LEB128 varints,
//! floats are little-endian `f64` (counts must survive a round trip bit for
//! bit), strings are a varint byte length plus UTF-8. Sorted word lists are
//! front-coded: each word stores the byte length it shares with the previous
//! word and the remaining bytes.
//!
//! Model (`GLXM`, version 1):
//!   varint word count, varint distinct-frequency count, that many f64
//!   frequencies, then per word (sorted): front-coded word, varint frequency index.
//!
//! State (`GLXS`, version 1):
//!   dictionary: u8 archived-usage flags (bit 0 present, bit 1 estimated), f64 archived count;
//!     varint word count, per word (sorted): front-coded word, f64 prompt count,
//!     u8 flags (bit 0 has use count, bit 1 uses estimated), [f64 use count], f64 updated-at;
//!     varint pair count, per pair: string prefix, string word, f64 accept count, f64 updated-at.
//!   n-gram: varint word count (ids from 1; id 0 is the sentence start), per word: string;
//!     varint trigram count, per trigram (sorted): varint t, u, w, count;
//!     varint recent-word count, per word: varint id (oldest first).

use std::collections::{BTreeMap, HashMap};

use crate::dict::{PairStats, PersonalState, Usage, WordStats};
use crate::engine::Engine;
use crate::ngram::{BOS, Ngram};
use crate::trie::CommonTrie;

const MODEL_MAGIC: &[u8; 4] = b"GLXM";
const STATE_MAGIC: &[u8; 4] = b"GLXS";
pub const MODEL_VERSION: u16 = 1;
pub const STATE_VERSION: u16 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FormatError {
    BadMagic,
    UnsupportedVersion(u16),
    Truncated,
    Invalid(&'static str),
}

impl std::fmt::Display for FormatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FormatError::BadMagic => write!(f, "not a lexicon file"),
            FormatError::UnsupportedVersion(v) => write!(f, "unsupported lexicon file version {v}"),
            FormatError::Truncated => write!(f, "lexicon file is truncated"),
            FormatError::Invalid(what) => write!(f, "invalid lexicon file: {what}"),
        }
    }
}

impl std::error::Error for FormatError {}

#[derive(Default)]
struct Writer(Vec<u8>);

impl Writer {
    fn varint(&mut self, mut v: u64) {
        loop {
            let byte = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                self.0.push(byte);
                return;
            }
            self.0.push(byte | 0x80);
        }
    }
    fn f64(&mut self, v: f64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn str(&mut self, s: &str) {
        self.varint(s.len() as u64);
        self.0.extend_from_slice(s.as_bytes());
    }
    fn front_coded(&mut self, previous: &str, word: &str) {
        let shared = previous
            .bytes()
            .zip(word.bytes())
            .take_while(|(a, b)| a == b)
            .count();
        let mut shared = shared;
        while !word.is_char_boundary(shared) {
            shared -= 1;
        }
        self.varint(shared as u64);
        self.str(&word[shared..]);
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], magic: &[u8; 4], version: u16) -> Result<Self, FormatError> {
        if bytes.len() < 6 {
            return Err(FormatError::Truncated);
        }
        if &bytes[..4] != magic {
            return Err(FormatError::BadMagic);
        }
        let found = u16::from_le_bytes([bytes[4], bytes[5]]);
        if found != version {
            return Err(FormatError::UnsupportedVersion(found));
        }
        Ok(Reader { bytes, at: 6 })
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], FormatError> {
        let end = self.at.checked_add(n).ok_or(FormatError::Truncated)?;
        let out = self.bytes.get(self.at..end).ok_or(FormatError::Truncated)?;
        self.at = end;
        Ok(out)
    }
    fn varint(&mut self) -> Result<u64, FormatError> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = self.take(1)?[0];
            v |= ((byte & 0x7f) as u64) << shift;
            if byte & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(FormatError::Invalid("varint overflow"))
    }
    fn count(&mut self) -> Result<usize, FormatError> {
        let n = self.varint()?;
        // Every element takes at least one byte, which bounds allocations by the input size.
        if n > (self.bytes.len() - self.at) as u64 {
            return Err(FormatError::Truncated);
        }
        Ok(n as usize)
    }
    fn u32(&mut self) -> Result<u32, FormatError> {
        u32::try_from(self.varint()?).map_err(|_| FormatError::Invalid("id out of range"))
    }
    fn f64(&mut self) -> Result<f64, FormatError> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn u8(&mut self) -> Result<u8, FormatError> {
        Ok(self.take(1)?[0])
    }
    fn str(&mut self) -> Result<&'a str, FormatError> {
        let n = self.count()?;
        std::str::from_utf8(self.take(n)?).map_err(|_| FormatError::Invalid("string is not UTF-8"))
    }
    fn front_coded(&mut self, previous: &str) -> Result<String, FormatError> {
        let shared = self.varint()? as usize;
        let prefix = previous
            .get(..shared)
            .ok_or(FormatError::Invalid("front coding"))?;
        Ok(format!("{prefix}{}", self.str()?))
    }
    fn finish(&self) -> Result<(), FormatError> {
        if self.at == self.bytes.len() {
            Ok(())
        } else {
            Err(FormatError::Invalid("trailing bytes"))
        }
    }
}

fn header(magic: &[u8; 4], version: u16) -> Writer {
    let mut w = Writer::default();
    w.0.extend_from_slice(magic);
    w.0.extend_from_slice(&version.to_le_bytes());
    w
}

pub fn encode_model(trie: &CommonTrie) -> Vec<u8> {
    let mut w = header(MODEL_MAGIC, MODEL_VERSION);
    let entries: Vec<(&str, f64)> = trie.entries().collect();
    let mut table: Vec<f64> = entries.iter().map(|e| e.1).collect();
    table.sort_by(f64::total_cmp);
    table.dedup_by(|a, b| a.to_bits() == b.to_bits());
    w.varint(entries.len() as u64);
    w.varint(table.len() as u64);
    for &f in &table {
        w.f64(f);
    }
    let mut previous = "";
    for (word, f) in entries {
        w.front_coded(previous, word);
        w.varint(table.binary_search_by(|x| x.total_cmp(&f)).unwrap() as u64);
        previous = word;
    }
    w.0
}

pub fn decode_model(bytes: &[u8]) -> Result<CommonTrie, FormatError> {
    let mut r = Reader::new(bytes, MODEL_MAGIC, MODEL_VERSION)?;
    let n = r.count()?;
    let table_len = r.count()?;
    let table: Vec<f64> = (0..table_len).map(|_| r.f64()).collect::<Result<_, _>>()?;
    let mut entries = Vec::with_capacity(n);
    let mut previous = String::new();
    for _ in 0..n {
        let word = r.front_coded(&previous)?;
        if word <= previous && !entries.is_empty() {
            return Err(FormatError::Invalid("model words out of order"));
        }
        let f = *table
            .get(r.varint()? as usize)
            .ok_or(FormatError::Invalid("frequency index"))?;
        if !(f > 0.0 && f <= 1.0) {
            return Err(FormatError::Invalid("frequency out of range"));
        }
        previous.clone_from(&word);
        entries.push((word, f));
    }
    r.finish()?;
    Ok(CommonTrie::new(entries))
}

pub fn encode_state(engine: &mut Engine, now: f64) -> Vec<u8> {
    let mut w = header(STATE_MAGIC, STATE_VERSION);
    let (dict, ngram) = engine.parts_mut();
    let personal = dict.snapshot(now);
    match personal.archived_usage {
        None => {
            w.u8(0);
            w.f64(0.0);
        }
        Some(u) => {
            w.u8(1 | if u.estimated { 2 } else { 0 });
            w.f64(u.count);
        }
    }
    w.varint(personal.words.len() as u64);
    let mut previous = "";
    for (word, s) in &personal.words {
        w.front_coded(previous, word);
        w.f64(s.prompt_count);
        w.u8(s.use_count.is_some() as u8 | if s.uses_estimated { 2 } else { 0 });
        if let Some(c) = s.use_count {
            w.f64(c);
        }
        w.f64(s.updated_at);
        previous = word;
    }
    let mut pairs: Vec<(&String, &String, &PairStats)> = personal
        .pairs
        .iter()
        .flat_map(|(p, m)| m.iter().map(move |(word, s)| (p, word, s)))
        .collect();
    pairs.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
    w.varint(pairs.len() as u64);
    for (prefix, word, s) in pairs {
        w.str(prefix);
        w.str(word);
        w.f64(s.accept_count);
        w.f64(s.updated_at);
    }

    let words = ngram.words();
    w.varint(words.len() as u64 - 1);
    for word in &words[1..] {
        w.str(word);
    }
    let mut trigrams: Vec<(&(u32, u32, u32), &u32)> = ngram.trigram_counts().collect();
    trigrams.sort();
    w.varint(trigrams.len() as u64);
    for (&(t, u, x), &c) in trigrams {
        w.varint(t as u64);
        w.varint(u as u64);
        w.varint(x as u64);
        w.varint(c as u64);
    }
    let recent: Vec<u32> = ngram.recent_ids().collect();
    w.varint(recent.len() as u64);
    for id in recent {
        w.varint(id as u64);
    }
    w.0
}

/// Replaces the engine's learned state; on error the engine is unchanged.
pub fn decode_state(engine: &mut Engine, bytes: &[u8]) -> Result<(), FormatError> {
    let mut r = Reader::new(bytes, STATE_MAGIC, STATE_VERSION)?;
    let flags = r.u8()?;
    let archived_count = r.f64()?;
    let archived_usage = (flags & 1 != 0).then_some(Usage {
        count: archived_count,
        estimated: flags & 2 != 0,
    });
    let mut words = BTreeMap::new();
    let mut previous = String::new();
    for _ in 0..r.count()? {
        let word = r.front_coded(&previous)?;
        let prompt_count = r.f64()?;
        let flags = r.u8()?;
        let use_count = if flags & 1 != 0 { Some(r.f64()?) } else { None };
        let updated_at = r.f64()?;
        previous.clone_from(&word);
        words.insert(
            word,
            WordStats {
                prompt_count,
                use_count,
                uses_estimated: flags & 2 != 0,
                updated_at,
            },
        );
    }
    let mut pairs: HashMap<String, BTreeMap<String, PairStats>> = HashMap::new();
    for _ in 0..r.count()? {
        let prefix = r.str()?.to_string();
        let word = r.str()?.to_string();
        let accept_count = r.f64()?;
        let updated_at = r.f64()?;
        pairs.entry(prefix).or_default().insert(
            word,
            PairStats {
                accept_count,
                updated_at,
            },
        );
    }

    let mut vocabulary = vec!["<s>".to_string()];
    for _ in 0..r.count()? {
        vocabulary.push(r.str()?.to_string());
    }
    let mut trigrams = Vec::new();
    for _ in 0..r.count()? {
        trigrams.push(((r.u32()?, r.u32()?, r.u32()?), r.u32()?));
    }
    let mut recent = Vec::new();
    for _ in 0..r.count()? {
        let id = r.u32()?;
        if id == BOS {
            return Err(FormatError::Invalid("sentence start in recent words"));
        }
        recent.push(id);
    }
    r.finish()?;
    let config = *engine.ngram().config();
    let ngram = Ngram::restore(
        config,
        engine.dictionary().common(),
        vocabulary,
        trigrams,
        recent,
    )
    .ok_or(FormatError::Invalid("n-gram tables"))?;
    engine.replace_state(
        PersonalState {
            words,
            pairs,
            archived_usage,
        },
        ngram,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::EngineConfig;

    fn engine() -> Engine {
        let trie = CommonTrie::new(vec![
            ("deploy".into(), 3e-5),
            ("depend".into(), 2e-5),
            ("the".into(), 0.05),
        ]);
        Engine::new(trie, EngineConfig::default())
    }

    #[test]
    fn model_round_trips() {
        let e = engine();
        let bytes = encode_model(e.dictionary().common());
        let back = decode_model(&bytes).unwrap();
        assert_eq!(
            back.entries().collect::<Vec<_>>(),
            e.dictionary().common().entries().collect::<Vec<_>>()
        );
    }

    #[test]
    fn state_round_trips_and_resets() {
        let mut e = engine();
        e.learn("please deploy the staging cluster today", 1.0e12);
        e.learn("người dùng kiểm tra chức năng", 1.0e12 + 5.0);
        e.accept("stag", "ing", 1.0e12 + 9.0);
        let bytes = encode_state(&mut e, 1.0e12 + 10.0);
        let mut f = engine();
        decode_state(&mut f, &bytes).unwrap();
        assert_eq!(encode_state(&mut f, 1.0e12 + 10.0), bytes);
        let (before, prefix) = ("please deploy the ", "sta");
        assert_eq!(
            f.lookup(before, prefix, 1.0e12 + 20.0),
            e.lookup(before, prefix, 1.0e12 + 20.0)
        );
        f.reset();
        assert!(f.dictionary().personal().words.is_empty());
        assert_eq!(f.ngram().vocabulary_size(), 0);
    }

    #[test]
    fn rejects_bad_input_without_changing_state() {
        let mut e = engine();
        e.learn("keep this sentence", 1.0e12);
        let good = encode_state(&mut e, 1.0e12);
        let mut f = engine();
        assert_eq!(decode_state(&mut f, b"nope"), Err(FormatError::Truncated));
        assert_eq!(
            decode_state(&mut f, b"GLXM\x01\x00"),
            Err(FormatError::BadMagic)
        );
        assert_eq!(
            decode_state(&mut f, b"GLXS\x02\x00"),
            Err(FormatError::UnsupportedVersion(2))
        );
        for cut in 6..good.len() {
            assert!(decode_state(&mut f, &good[..cut]).is_err());
        }
        assert_eq!(f.ngram().vocabulary_size(), 0);
    }
}
