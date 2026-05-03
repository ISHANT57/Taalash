"""
Query Processor — tokenise + stem + spell-correct + synonyms + phrase detection
IR concept: apply the SAME text pipeline as indexing to every query so that
            query terms and index terms are always aligned.

Phrase queries: surround terms with double-quotes → "exact phrase"
  e.g.  machine learning "inverted index"
        → free terms: [machine, learning]
        → phrase    : [[invert, index]]

Phrase auto-detection: well-known multi-word IR/ML/CS terms are automatically
  wrapped in quotes when the user types them without explicit quoting.
"""

import re

from database.db import get_connection
from indexing.tokenizer import tokenize
from indexing.preprocessing import preprocess, spell_correct
from query.synonyms import expand_terms


# ──────────────────────────────────────────────────────────────────────────
# Known multi-word phrases that benefit from exact-phrase matching
# ──────────────────────────────────────────────────────────────────────────
KNOWN_PHRASES = [
    # Information Retrieval
    "information retrieval", "inverted index", "vector space model",
    "term frequency", "inverse document frequency", "tf idf",
    "query expansion", "relevance feedback", "passage retrieval",
    "mean average precision", "precision recall", "binary independence model",
    "okapi bm25", "language model", "probabilistic retrieval",
    "snippet extraction", "posting list",
    # Web / Crawling
    "web crawler", "web crawling", "search engine", "world wide web",
    "breadth first search", "depth first search", "page rank",
    "google search", "web indexing",
    # Machine Learning
    "machine learning", "deep learning", "natural language processing",
    "neural network", "convolutional neural network", "recurrent neural network",
    "random forest", "support vector machine", "logistic regression",
    "gradient descent", "back propagation", "transfer learning",
    "reinforcement learning", "supervised learning", "unsupervised learning",
    "large language model", "word embedding", "word2vec", "transformer model",
    "attention mechanism", "k means clustering", "principal component analysis",
    # Computer Science
    "data structure", "hash table", "linked list", "binary tree", "binary search",
    "dynamic programming", "time complexity", "space complexity",
    "operating system", "database management", "relational database",
    "open source", "version control", "distributed system",
    # General CS/Science
    "artificial intelligence", "computer science", "data science",
    "big data", "cloud computing", "software engineering",
]

# Pre-sort by length descending so longer phrases match before shorter ones
# (prevents "machine" matching before "machine learning")
KNOWN_PHRASES.sort(key=len, reverse=True)


def auto_detect_phrases(raw_query: str) -> str:
    """
    Automatically wrap known multi-word entities in double quotes when
    the user types them as plain text.

    Rules:
    - Only applies if the phrase is NOT already inside quotes
    - Case-insensitive matching
    - Longer phrases are matched before shorter ones (greedy-longest)
    - Only wraps if the phrase appears as whole words

    IR concept: exact phrase matching via positional index significantly
    improves precision for multi-word domain terms.
    """
    # Don't auto-detect if the user already used quotes (respect their intent)
    if '"' in raw_query:
        return raw_query

    result = raw_query
    for phrase in KNOWN_PHRASES:
        # Match phrase as whole words (word boundaries)
        pattern = r'(?<!\w)' + re.escape(phrase) + r'(?!\w)'
        if re.search(pattern, result, re.IGNORECASE):
            # Replace with quoted version, preserving original case
            result = re.sub(pattern,
                            lambda m: f'"{m.group(0)}"',
                            result,
                            flags=re.IGNORECASE)
    return result


def parse_phrases(raw_query: str) -> tuple[list, str]:
    """
    Extract double-quoted phrase literals from a raw query string.

    Returns
    -------
    phrases : list of raw phrase strings (e.g. ["inverted index"])
    rest    : remainder of query with quoted substrings removed
    """
    phrases = re.findall(r'"([^"]{2,})"', raw_query)
    rest    = re.sub(r'"[^"]+"', '', raw_query).strip()
    return phrases, rest


def process_query(
    raw_query: str,
    vocabulary: set = None,
    index: dict = None,
    correct_spelling: bool = True,
    use_synonyms: bool = True,
    auto_phrase: bool = True,
) -> dict:
    """
    Full query transformation pipeline.

    Steps
    -----
    0. Phrase auto-detection — wrap known multi-word terms in quotes
    1. Phrase extraction  — pull out "quoted phrases" before any other processing
    2. Spell correction   — edit-distance 1, vocabulary-bounded (free terms only)
    3. Tokenisation       — split on whitespace / punctuation
    4. Stopword removal + Porter stemming
    5. Synonym expansion  — controlled dictionary, additive, capped at 4 extras
    6. Phrase stemming    — apply the same pipeline to each quoted phrase

    Returns
    -------
    dict:
      original      : raw input
      auto_phrased  : query after phrase auto-detection
      corrected     : after spell correction
      was_corrected : bool
      was_auto_phrased : bool
      terms         : final processed + expanded free terms
      base_terms    : free terms before expansion
      expanded      : synonym additions
      phrases       : list of stemmed phrase token lists [[t1,t2], ...]
      raw_phrases   : list of original phrase strings (for display)
      is_phrase_mode: bool — True when at least one quoted phrase is present
    """
    # Step 0: phrase auto-detection
    auto_phrased = auto_detect_phrases(raw_query) if auto_phrase else raw_query
    was_auto_phrased = auto_phrased != raw_query

    # Step 1: phrase extraction
    raw_phrases, free_text = parse_phrases(auto_phrased)

    # Step 2: spell correction on free text only
    corrected_free = free_text
    if correct_spelling and vocabulary and free_text:
        corrected_free = spell_correct(free_text.lower(), vocabulary, index=index)

    # Steps 3–4: tokenise + stem free terms
    tokens         = tokenize(corrected_free)
    base_terms     = preprocess(tokens)
    raw_lower      = [t.lower() for t in tokens]

    # Step 5: synonym expansion
    if use_synonyms and base_terms:
        expanded_terms = expand_terms(base_terms, raw_lower, max_extra=4)
    else:
        expanded_terms = list(base_terms)

    expansions = [t for t in expanded_terms if t not in base_terms]

    # Step 6: stem each quoted phrase independently
    stemmed_phrases: list = []
    for phrase in raw_phrases:
        ph_tokens  = tokenize(phrase)
        ph_stemmed = preprocess(ph_tokens)
        if ph_stemmed:
            stemmed_phrases.append(ph_stemmed)
            # Also add phrase terms to the free query (expands candidate set)
            for t in ph_stemmed:
                if t not in expanded_terms:
                    expanded_terms.append(t)

    was_corrected = bool(corrected_free) and corrected_free.lower() != free_text.lower()
    corrected_full = (corrected_free + ' ' + ' '.join(f'"{p}"' for p in raw_phrases)).strip()

    return {
        'original':          raw_query,
        'auto_phrased':      auto_phrased,
        'was_auto_phrased':  was_auto_phrased,
        'corrected':         corrected_full,
        'was_corrected':     was_corrected,
        'terms':             expanded_terms,
        'base_terms':        base_terms,
        'expanded':          expansions,
        'phrases':           stemmed_phrases,        # [[t1,t2], …] for positional check
        'raw_phrases':       raw_phrases,            # ["original phrase", …]
        'is_phrase_mode':    bool(stemmed_phrases),
    }


def get_click_scores(query: str) -> dict:
    """
    Return {doc_id: click_count} for documents clicked during searches
    containing the same keywords as the current query.

    IR concept: implicit relevance feedback — user clicks are a low-noise
    signal that a document was relevant.  We use a substring match so that
    related past queries (e.g. 'machine learning algorithms' vs 'machine
    learning') also contribute click evidence.
    """
    if not query or len(query) < 3:
        return {}
    # Use up to 3 significant words from the query for the match
    keywords = [w for w in query.lower().split() if len(w) > 3][:3]
    if not keywords:
        return {}
    try:
        conn = get_connection()
        c    = conn.cursor()
        like_clause = ' OR '.join(['ql.query LIKE %s'] * len(keywords))
        params = [f'%{kw}%' for kw in keywords]
        c.execute(f'''
            SELECT cl.doc_id, COUNT(*) AS clicks
            FROM   click_log cl
            JOIN   query_log ql ON cl.query_id = ql.id
            WHERE  ({like_clause})
            GROUP  BY cl.doc_id
        ''', params)
        rows = c.fetchall()
        conn.close()
        return {row['doc_id']: row['clicks'] for row in rows}
    except Exception:
        return {}


def log_query(query: str, result_count: int) -> int:
    """Persist query to log table.  Returns query_id."""
    conn = get_connection()
    c    = conn.cursor()
    c.execute(
        'INSERT INTO query_log (query, result_count) VALUES (%s, %s) RETURNING id',
        (query.strip().lower(), result_count),
    )
    row = c.fetchone()
    conn.commit()
    conn.close()
    return row['id']


def log_click(query_id: int, doc_id: int):
    """Record a result click (implicit relevance signal for future re-ranking)."""
    conn = get_connection()
    c    = conn.cursor()
    c.execute(
        'INSERT INTO click_log (query_id, doc_id) VALUES (%s, %s)',
        (query_id, doc_id),
    )
    conn.commit()
    conn.close()


def get_suggestions(partial: str, limit: int = 7) -> list:
    """
    Log-based query autocomplete: prefix-match on past queries.
    Returns list of dicts: [{query, count}].
    """
    if not partial or len(partial) < 2:
        return []
    conn = get_connection()
    c    = conn.cursor()
    c.execute(
        '''SELECT query, COUNT(*) AS freq
           FROM   query_log
           WHERE  query LIKE %s
           GROUP  BY query
           ORDER  BY freq DESC
           LIMIT  %s''',
        (f'{partial.lower()}%', limit),
    )
    rows = c.fetchall()
    conn.close()
    return [{'query': row['query'], 'count': row['freq']} for row in rows]
