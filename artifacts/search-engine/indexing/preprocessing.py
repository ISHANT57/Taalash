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


def spell_correct(query: str, vocabulary: set) -> str:
    """
    Basic spell correction using edit distance 1.
    IR concept: query correction to improve recall.
    """
    words = query.split()
    corrected = []
    for word in words:
        if word in vocabulary or len(word) <= 2:
            corrected.append(word)
            continue
        candidates = _edits1(word) & vocabulary
        if candidates:
            corrected.append(min(candidates, key=len))
        else:
            corrected.append(word)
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
