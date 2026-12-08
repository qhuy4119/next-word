//! Static character trie over the general-English word list. Every node stores
//! the frequency mass of its subtree and its two best words, so a prefix query
//! costs one walk down the prefix instead of a scan of every word under it.

use std::cmp::Ordering;

const NONE: u32 = u32::MAX;

#[derive(Clone, Debug)]
struct Node {
    ch: char,
    children: u32,
    child_count: u32,
    /// Index into `words` when this node ends a word.
    word: u32,
    /// Sum of `frequency * 1e6` over the subtree.
    sum: f64,
    /// Best two words of the subtree by frequency, ties to the lexically smaller.
    top: [u32; 2],
}

#[derive(Clone, Debug)]
pub struct CommonTrie {
    nodes: Vec<Node>,
    words: Vec<String>,
    frequencies: Vec<f64>,
}

/// What the trie knows about a prefix.
#[derive(Clone, Copy, Debug, Default)]
pub struct Subtree {
    pub sum: f64,
    pub top: [Option<u32>; 2],
}

impl Default for CommonTrie {
    fn default() -> Self {
        CommonTrie::new(Vec::new())
    }
}

impl CommonTrie {
    /// Builds from normalized, distinct words with frequencies in (0, 1].
    pub fn new(mut entries: Vec<(String, f64)>) -> Self {
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        entries.dedup_by(|b, a| a.0 == b.0);
        let chars: Vec<Vec<char>> = entries.iter().map(|(w, _)| w.chars().collect()).collect();
        let (words, frequencies) = entries.into_iter().unzip();
        let mut trie = CommonTrie {
            nodes: Vec::new(),
            words,
            frequencies,
        };
        trie.nodes.push(Node {
            ch: '\0',
            children: 0,
            child_count: 0,
            word: NONE,
            sum: 0.0,
            top: [NONE; 2],
        });
        trie.build(0, &chars, 0, chars.len(), 0);
        trie
    }

    fn score(&self, word: u32) -> f64 {
        self.frequencies[word as usize] * 1e6
    }

    fn better(&self, a: u32, b: u32) -> bool {
        match self.score(a).partial_cmp(&self.score(b)) {
            Some(Ordering::Greater) => true,
            Some(Ordering::Less) => false,
            _ => self.words[a as usize] < self.words[b as usize],
        }
    }

    fn build(&mut self, node: usize, chars: &[Vec<char>], mut lo: usize, hi: usize, depth: usize) {
        if lo < hi && chars[lo].len() == depth {
            self.nodes[node].word = lo as u32;
            lo += 1;
        }
        let mut groups = Vec::new();
        let mut i = lo;
        while i < hi {
            let c = chars[i][depth];
            let start = i;
            while i < hi && chars[i][depth] == c {
                i += 1;
            }
            groups.push((c, start, i));
        }
        let first = self.nodes.len();
        self.nodes[node].children = first as u32;
        self.nodes[node].child_count = groups.len() as u32;
        for &(c, ..) in &groups {
            self.nodes.push(Node {
                ch: c,
                children: 0,
                child_count: 0,
                word: NONE,
                sum: 0.0,
                top: [NONE; 2],
            });
        }
        for (k, &(_, start, end)) in groups.iter().enumerate() {
            self.build(first + k, chars, start, end, depth + 1);
        }
        let mut sum = 0.0;
        let mut top = [NONE; 2];
        let offer = |w: u32, top: &mut [u32; 2], trie: &CommonTrie| {
            if w == NONE {
                return;
            }
            if top[0] == NONE || trie.better(w, top[0]) {
                top[1] = top[0];
                top[0] = w;
            } else if top[1] == NONE || trie.better(w, top[1]) {
                top[1] = w;
            }
        };
        let own = self.nodes[node].word;
        if own != NONE {
            sum += self.score(own);
            offer(own, &mut top, self);
        }
        for k in 0..groups.len() {
            let child = &self.nodes[first + k];
            sum += child.sum;
            let child_top = child.top;
            for w in child_top {
                offer(w, &mut top, self);
            }
        }
        self.nodes[node].sum = sum;
        self.nodes[node].top = top;
    }

    fn find(&self, prefix: &str) -> Option<&Node> {
        let mut node = &self.nodes[0];
        for c in prefix.chars() {
            let children =
                &self.nodes[node.children as usize..(node.children + node.child_count) as usize];
            let k = children.binary_search_by(|n| n.ch.cmp(&c)).ok()?;
            node = &children[k];
        }
        Some(node)
    }

    pub fn subtree(&self, prefix: &str) -> Subtree {
        match self.find(prefix) {
            None => Subtree::default(),
            Some(n) => Subtree {
                sum: n.sum,
                top: n.top.map(|w| (w != NONE).then_some(w)),
            },
        }
    }

    pub fn frequency(&self, word: &str) -> Option<f64> {
        self.find(word)
            .filter(|n| n.word != NONE)
            .map(|n| self.frequencies[n.word as usize])
    }

    pub fn word(&self, id: u32) -> &str {
        &self.words[id as usize]
    }

    pub fn word_frequency(&self, id: u32) -> f64 {
        self.frequencies[id as usize]
    }

    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Sum of all frequencies, for normalizing the prior to a distribution.
    pub fn total_frequency(&self) -> f64 {
        self.nodes[0].sum / 1e6
    }

    pub fn entries(&self) -> impl Iterator<Item = (&str, f64)> {
        self.words
            .iter()
            .map(String::as_str)
            .zip(self.frequencies.iter().copied())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregates_match_a_scan() {
        let words = [
            ("deploy", 3e-5),
            ("depend", 2e-5),
            ("deposit", 2e-5),
            ("dog", 1e-4),
            ("de", 1e-6),
        ];
        let trie = CommonTrie::new(words.iter().map(|(w, f)| (w.to_string(), *f)).collect());
        let s = trie.subtree("dep");
        assert_eq!(trie.word(s.top[0].unwrap()), "deploy");
        assert_eq!(trie.word(s.top[1].unwrap()), "depend");
        assert!((s.sum - 70.0).abs() < 1e-9);
        assert_eq!(trie.frequency("de"), Some(1e-6));
        assert_eq!(trie.frequency("dep"), None);
        assert!(trie.subtree("x").top[0].is_none());
    }
}
