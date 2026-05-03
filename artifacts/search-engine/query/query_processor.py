"""
Query Processor (PostgreSQL + synonym expansion)
IR concept: apply the SAME text pipeline as indexing to every query
            (tokenise → stopwords → stem) to guarantee term alignment.
            Then optionally expand with controlled synonyms for better recall.
"""

from database.db import get_connection
from indexing.tokenizer import tokenize
from indexing.preprocessing import preprocess, spell_correct
from query.synonyms import expand_terms


def process_query(
    raw_query: str,
    vocabulary: set = None,
    correct_spelling: bool = True,
    use_synonyms: bool = True,
) -> dict:
    """
    Full query transformation pipeline.

    Steps:
    1. Spell correction (edit-distance 1, vocabulary-bounded)
    2. Tokenisation
    3. Stopword removal + Porter stemming
    4. Controlled synonym expansion (additive, deterministic)

    Returns
    -------
    dict with keys:
      original      : raw input string
      corrected     : after spell correction
      was_corrected : bool
      terms         : final processed + expanded term list
      base_terms    : terms without expansion (for display)
      expanded      : list of synonym expansions added
    """
    corrected = raw_query
    if correct_spelling and vocabulary:
        corrected = spell_correct(raw_query.lower(), vocabulary)

    tokens         = tokenize(corrected)
    base_terms     = preprocess(tokens)
    raw_lower      = [t.lower() for t in tokens]

    if use_synonyms and base_terms:
        expanded_terms = expand_terms(base_terms, raw_lower, max_extra=4)
    else:
        expanded_terms = base_terms

    expansions = [t for t in expanded_terms if t not in base_terms]

    return {
        'original':      raw_query,
        'corrected':     corrected,
        'was_corrected': corrected.lower() != raw_query.lower(),
        'terms':         expanded_terms,
        'base_terms':    base_terms,
        'expanded':      expansions,
    }


def log_query(query: str, result_count: int) -> int:
    """Persist query to log. Returns query_id."""
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        'INSERT INTO query_log (query, result_count) VALUES (%s, %s) RETURNING id',
        (query.strip().lower(), result_count)
    )
    row = c.fetchone()
    conn.commit()
    conn.close()
    return row['id']


def log_click(query_id: int, doc_id: int):
    """Record a result click (implicit relevance signal)."""
    conn = get_connection()
    c = conn.cursor()
    c.execute('INSERT INTO click_log (query_id, doc_id) VALUES (%s, %s)', (query_id, doc_id))
    conn.commit()
    conn.close()


def get_suggestions(partial: str, limit: int = 7) -> list:
    """Log-based query autocomplete."""
    if not partial or len(partial) < 2:
        return []
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        '''SELECT query, COUNT(*) AS freq
           FROM query_log
           WHERE query LIKE %s
           GROUP BY query
           ORDER BY freq DESC
           LIMIT %s''',
        (f'{partial.lower()}%', limit)
    )
    rows = c.fetchall()
    conn.close()
    return [row['query'] for row in rows]
