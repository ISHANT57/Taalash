"""
Text Preprocessing Pipeline
IR concept: Text Transformation — stopword removal + stemming.
Stopwords reduce noise; stemming collapses morphological variants (run/runs/running -> run).
"""

import os
import re

# Attempt to use NLTK; fall back to built-in list if unavailable
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer

    _NLTK_DATA = os.path.join(os.path.dirname(__file__), '..', 'data', 'nltk_data')
    nltk.data.path.insert(0, _NLTK_DATA)
    os.makedirs(_NLTK_DATA, exist_ok=True)

    try:
        _SW = set(stopwords.words('english'))
    except LookupError:
        nltk.download('stopwords', download_dir=_NLTK_DATA, quiet=True)
        _SW = set(stopwords.words('english'))

    _stemmer = PorterStemmer()
    _USE_NLTK = True

except ImportError:
    _USE_NLTK = False
    _stemmer = None
    _SW = {
        'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'is', 'was', 'are', 'were', 'be', 'been',
        'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
        'could', 'should', 'may', 'might', 'shall', 'can', 'not', 'no', 'nor',
        'so', 'yet', 'both', 'either', 'neither', 'this', 'that', 'these',
        'those', 'it', 'its', 'i', 'we', 'you', 'he', 'she', 'they', 'them',
        'their', 'what', 'which', 'who', 'whom', 'how', 'when', 'where', 'why',
        'as', 'if', 'up', 'out', 'about', 'into', 'through', 'than', 'more',
        'also', 'then', 'each', 'such', 'after', 'before', 'over', 'under',
    }


def _stem(word: str) -> str:
    """Apply Porter stemming if NLTK available, else return word unchanged."""
    if _USE_NLTK and _stemmer:
        return _stemmer.stem(word)
    # Minimal rule-based stemming fallback
    for suffix in ('ing', 'tion', 'ness', 'ment', 'ies', 'ied', 'er', 'ly', 's'):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def remove_stopwords(tokens: list) -> list:
    """
    IR concept: Stopword removal.
    High-frequency, low-information words are dropped to reduce index size.
    """
    return [t for t in tokens if t not in _SW and len(t) > 1]


def stem_tokens(tokens: list) -> list:
    """
    IR concept: Stemming (Porter algorithm).
    Reduces words to their root form so 'fishing', 'fished', 'fisher' all map to 'fish'.
    """
    return [_stem(t) for t in tokens]


def preprocess(tokens: list) -> list:
    """Full pipeline: stopword removal -> stemming."""
    return stem_tokens(remove_stopwords(tokens))


def spell_correct(query: str, vocabulary: set, index: dict = None,
                  df_lookup=None) -> str:
    """
    Spell correction using edit-distance 1 with index-frequency guidance.

    IR concept: query correction to improve recall — but ONLY correct when
    the original term is genuinely absent from the index.

    Algorithm:
    1. Stem the word; if the stemmed form is in the vocabulary → keep as-is.
    2. Generate all edit-distance-1 neighbours that are in the vocabulary.
    3. Stem each neighbour and count their document frequency.
    4. Only substitute if the best candidate has ≥ MIN_POSTINGS documents
       (avoids replacing proper nouns / out-of-corpus names with rare words).
    5. Among valid candidates pick the one with the highest document frequency
       (frequency-based, NOT shortest-word — shortest-word caused "sitare"→"stare").

    Memory note: `df_lookup(terms)->{term:df}` fetches document frequencies from
    the DB for just the handful of candidate terms, so the full inverted index no
    longer has to live in RAM. The legacy `index` dict is still accepted as a
    fallback (used by offline tests).
    """
    MIN_POSTINGS = 5   # minimum index hits required before we trust a correction

    def _df(term: str) -> int:
        if df_lookup is not None:
            return df_lookup([term]).get(term, 0)
        if index is not None:
            return len(index.get(term, {}))
        return 1

    words = query.split()
    corrected = []
    for word in words:
        # Keep short words and words already in vocabulary unchanged
        if len(word) <= 2 or word in vocabulary:
            corrected.append(word)
            continue

        # If the stemmed form is a known index term → the word is valid, keep it
        stemmed_orig = _stem(word)
        if stemmed_orig in vocabulary or (index is not None and stemmed_orig in index):
            corrected.append(word)
            continue

        # Generate edit-distance-1 candidates that exist in the surface vocabulary
        candidates = _edits1(word) & vocabulary
        if not candidates:
            corrected.append(word)
            continue

        # Batch document-frequency lookup for all candidate stems (one DB round-trip)
        stem_of  = {cand: _stem(cand) for cand in candidates}
        if df_lookup is not None:
            df_map = df_lookup(list(stem_of.values()))
        else:
            df_map = {s: (len(index.get(s, {})) if index else 1) for s in stem_of.values()}

        # Score each candidate by document frequency (stem → df lookup)
        best_word   = None
        best_count  = 0
        for cand, stemmed_cand in stem_of.items():
            count = df_map.get(stemmed_cand, 0)
            if count > best_count:
                best_count, best_word = count, cand

        # Only apply correction if the best candidate is well-attested in the index
        if best_word and best_count >= MIN_POSTINGS:
            corrected.append(best_word)
        else:
            corrected.append(word)   # keep original — out-of-corpus proper noun

    return ' '.join(corrected)


def _edits1(word: str) -> set:
    """All strings with edit distance 1 (insert, delete, replace, transpose)."""
    letters = 'abcdefghijklmnopqrstuvwxyz'
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = [L + R[1:] for L, R in splits if R]
    transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
    replaces = [L + c + R[1:] for L, R in splits if R for c in letters]
    inserts = [L + c + R for L, R in splits for c in letters]
    return set(deletes + transposes + replaces + inserts)
