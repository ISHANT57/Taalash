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
    # Sports / events  (so "indian premier league" is treated as phrase)
    "indian premier league", "premier league", "world cup",
    "formula one", "super bowl",
]

# Pre-sort by length descending so longer phrases match before shorter ones
KNOWN_PHRASES.sort(key=len, reverse=True)


# ──────────────────────────────────────────────────────────────────────────
# Entity / acronym expansion map
# Maps a raw lowercase token → extra query terms that should be added.
# These bypass stemming — they are injected as raw lowercase strings so the
# ranker can find documents that use the expanded form even if the acronym
# itself never appears in the index.
# ──────────────────────────────────────────────────────────────────────────
ENTITY_EXPANSIONS: dict = {
    # Cricket / IPL
    'ipl':      ['cricket', 'indian', 'premier', 'league', 'bcci', 't20'],
    'cricket':  ['ipl', 'bcci', 't20', 'batting', 'bowling', 'wicket'],
    'bcci':     ['cricket', 'ipl', 'india'],
    't20':      ['cricket', 'ipl', 'twenty20'],
    # Other sports
    'nba':      ['basketball', 'playoffs', 'nba'],
    'nfl':      ['football', 'superbowl', 'nfl'],
    'fifa':     ['football', 'soccer', 'worldcup', 'goal'],
    'epl':      ['football', 'premier', 'league', 'england'],
    'ufc':      ['mma', 'fighting', 'martial', 'arts'],
    'f1':       ['formula', 'racing', 'grand', 'prix'],
    'f-1':      ['formula', 'racing', 'grand', 'prix'],
    'mlb':      ['baseball', 'worldseries'],
    # Tech acronyms
    'ai':       ['artificial', 'intelligence', 'machine', 'learning'],
    'ml':       ['machine', 'learning', 'model', 'training'],
    'nlp':      ['natural', 'language', 'processing', 'text'],
    'api':      ['interface', 'endpoint', 'rest', 'service'],
    'ui':       ['interface', 'design', 'frontend', 'user'],
    'ux':       ['design', 'user', 'experience'],
    'os':       ['operating', 'system', 'linux', 'kernel'],
    'db':       ['database', 'sql', 'storage'],
    'gpu':      ['graphics', 'processor', 'cuda', 'parallel'],
    'cpu':      ['processor', 'chip', 'hardware'],
    # Geography
    'us':       ['united', 'states', 'america', 'usa'],
    'usa':      ['united', 'states', 'america'],
    'uk':       ['united', 'kingdom', 'britain', 'england'],
    'eu':       ['european', 'union', 'europe'],
}

# Regex patterns for tokens that must NOT be spell-corrected
# 1. All-uppercase acronyms: IPL, NBA, FIFA, AI, ML …
_ACRONYM_RE = re.compile(r'^[A-Z]{2,7}$')
# 2. Year-like numbers: 1900–2099
_YEAR_RE = re.compile(r'^(19|20)\d{2}$')
# 3. Pure digit strings
_DIGIT_RE = re.compile(r'^\d+$')


def _is_protected(token: str) -> bool:
    """Return True if this token must never be spell-corrected."""
    return bool(
        _ACRONYM_RE.match(token)
        or _YEAR_RE.match(token.upper())
        or _DIGIT_RE.match(token)
    )


def auto_detect_phrases(raw_query: str) -> str:
    """
    Automatically wrap known multi-word entities in double quotes when
    the user types them as plain text.
    """
    if '"' in raw_query:
        return raw_query

    result = raw_query
    for phrase in KNOWN_PHRASES:
        pattern = r'(?<!\w)' + re.escape(phrase) + r'(?!\w)'
        if re.search(pattern, result, re.IGNORECASE):
            result = re.sub(pattern,
                            lambda m: f'"{m.group(0)}"',
                            result,
                            flags=re.IGNORECASE)
    return result


def parse_phrases(raw_query: str) -> tuple[list, str]:
    """
    Extract double-quoted phrase literals from a raw query string.
    Returns (phrases, remainder).
    """
    phrases = re.findall(r'"([^"]{2,})"', raw_query)
    rest    = re.sub(r'"[^"]+"', '', raw_query).strip()
    return phrases, rest


def _spell_correct_safe(text: str, vocabulary: set, index: dict, df_lookup=None) -> str:
    """
    Spell-correct text while preserving protected tokens (acronyms, years,
    numbers).  Processes each whitespace-separated token individually and
    only corrects tokens that are NOT protected.
    """
    words = text.split()
    result = []
    unprotected_buf = []

    def flush_buf():
        if unprotected_buf:
            corrected = spell_correct(' '.join(unprotected_buf), vocabulary,
                                      index=index, df_lookup=df_lookup)
            result.extend(corrected.split())
            unprotected_buf.clear()

    for w in words:
        if _is_protected(w) or _is_protected(w.upper()):
            flush_buf()
            result.append(w.lower())        # keep acronym as lowercase
        else:
            unprotected_buf.append(w)

    flush_buf()
    return ' '.join(result)


def _apply_entity_expansion(raw_tokens: list, stemmed_terms: list) -> tuple[list, list]:
    """
    For each raw token that appears in ENTITY_EXPANSIONS, append the mapped
    expansion terms to the query.

    Returns (expanded_terms, expansion_additions)
    Both lists contain raw/stemmed strings ready for the ranker.
    """
    expansions_added = []
    seen = set(stemmed_terms)

    for tok in raw_tokens:
        key = tok.lower()
        if key in ENTITY_EXPANSIONS:
            for exp in ENTITY_EXPANSIONS[key]:
                if exp not in seen:
                    expansions_added.append(exp)
                    seen.add(exp)

    return stemmed_terms + expansions_added, expansions_added


def process_query(
    raw_query: str,
    vocabulary: set = None,
    index: dict = None,
    correct_spelling: bool = True,
    use_synonyms: bool = True,
    auto_phrase: bool = True,
    df_lookup=None,
) -> dict:
    """
    Full query transformation pipeline.

    Steps
    -----
    0. Phrase auto-detection — wrap known multi-word terms in quotes
    1. Phrase extraction  — pull out "quoted phrases" before any other processing
    2. Spell correction   — edit-distance 1, vocabulary-bounded (free terms only)
                           SKIPS all-uppercase acronyms, years, and numeric tokens
    3. Tokenisation       — split on whitespace / punctuation
    4. Stopword removal + Porter stemming
    5. Entity expansion   — inject well-known entity synonyms (IPL→cricket etc.)
    6. Synonym expansion  — controlled dictionary, additive, capped at 4 extras
    7. Phrase stemming    — apply the same pipeline to each quoted phrase

    Returns
    -------
    dict with all query metadata (see field list below)
    """
    # Step 0: phrase auto-detection
    auto_phrased = auto_detect_phrases(raw_query) if auto_phrase else raw_query
    was_auto_phrased = auto_phrased != raw_query

    # Step 1: phrase extraction
    raw_phrases, free_text = parse_phrases(auto_phrased)

    # Step 2: spell correction on free text only
    # Protected tokens (acronyms, years, digits) are excluded from correction.
    corrected_free = free_text
    if correct_spelling and vocabulary and free_text:
        corrected_free = _spell_correct_safe(free_text, vocabulary, index, df_lookup=df_lookup)

    # Steps 3–4: tokenise + stem free terms
    tokens      = tokenize(corrected_free)
    base_terms  = preprocess(tokens)
    raw_lower   = [t.lower() for t in tokenize(free_text)]  # original raw tokens

    # Step 5: entity expansion (before synonym expansion)
    # Use the ORIGINAL raw tokens (pre-correction) so IPL, NBA etc. are caught
    original_raw_tokens = tokenize(free_text)
    entity_expanded, entity_additions = _apply_entity_expansion(
        original_raw_tokens, base_terms
    )

    # Step 6: synonym expansion (applied to entity-expanded list)
    if use_synonyms and entity_expanded:
        expanded_terms = expand_terms(entity_expanded, raw_lower, max_extra=4)
    else:
        expanded_terms = list(entity_expanded)

    expansions = [t for t in expanded_terms if t not in base_terms]

    # Step 7: stem each quoted phrase independently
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
        'phrases':           stemmed_phrases,
        'raw_phrases':       raw_phrases,
        'is_phrase_mode':    bool(stemmed_phrases),
        'entity_expansions': entity_additions,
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
