# common-en.glxm: data notice

`common-en.glxm` is the general-English prior of the tier-1 lexicon. It is built by
`lexicon-build-model` from `src/dictionary/common-en.json`, an adapted frequency asset from
**wordfreq 3.1.1** by **Robyn Speer**, and is licensed **CC BY-SA 4.0**
(<https://creativecommons.org/licenses/by-sa/4.0/>), separately from the MIT-licensed code.
It is a filtered, normalized, truncated selection of 20,000 English words with frequencies,
not the complete wordfreq dataset.

wordfreq credits Google Books Ngrams, Wikipedia, ParaCrawl, the Leeds Internet Corpus,
OpenSubtitles and the freely available SUBTLEX word lists by Marc Brysbaert et al. The full
upstream notice is `licenses/wordfreq-NOTICE.md` and the license text is
`licenses/wordfreq-CC-BY-SA-4.0.txt` in the source repository; provenance and hashes of the
source asset are in `src/dictionary/PROVENANCE.md` and `src/dictionary/provenance.json`.

Source: https://pypi.org/project/wordfreq/3.1.1/ - Upstream: https://github.com/rspeer/wordfreq

Keep this notice next to every copy of `common-en.glxm`.
