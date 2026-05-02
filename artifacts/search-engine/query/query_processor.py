"""
Query Processor
IR concept: Query Transformation — apply the same text pipeline to the query
as was applied during indexing, so query terms match index terms.
Also handles query suggestions based on query log history.
"""

from database.db import get_connection
from indexing.tokenizer import tokenize
from indexing.preprocessing import preprocess, spell_correct


def process_query(raw_query: str, vocabulary: set = None, correct_spelling: bool = True) -> dict:
    """
    Transform a raw query string into processed terms.
    
    Steps:
    1. (Optional) Spell correction
    2. Tokenization
    3. Stopword removal + stemming (same pipeline as indexing)
    
    Returns dict with original, corrected, and processed terms.
    """
    corrected = raw_query
    if correct_spelling and vocabulary:
        corrected = spell_correct(raw_query.lower(), vocabulary)

    tokens = tokenize(corrected)
    processed_terms = preprocess(tokens)

    return {
        'original': raw_query,
        'corrected': corrected,
        'terms': processed_terms,
        'was_corrected': corrected.lower() != raw_query.lower()
    }


def log_query(query: str, result_count: int) -> int:
    """
    Persist query to the query log.
    IR concept: query logging for evaluation + suggestions.
    Returns query_id.
    """
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        'INSERT INTO query_log (query, result_count) VALUES (?, ?)',
        (query.strip().lower(), result_count)
    )
    conn.commit()
    qid = c.lastrowid
    conn.close()
    return qid


def log_click(query_id: int, doc_id: int):
    """Record a user click (implicit relevance signal)."""
    conn = get_connection()
    c = conn.cursor()
    c.execute('INSERT INTO click_log (query_id, doc_id) VALUES (?, ?)', (query_id, doc_id))
    conn.commit()
    conn.close()


def get_suggestions(partial: str, limit: int = 5) -> list:
    """
    Return query suggestions based on logged past queries.
    IR concept: query completion from query log.
    """
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        '''SELECT query, COUNT(*) as freq
           FROM query_log
           WHERE query LIKE ?
           GROUP BY query
           ORDER BY freq DESC
           LIMIT ?''',
        (f'{partial.lower()}%', limit)
    )
    rows = c.fetchall()
    conn.close()
    return [row['query'] for row in rows]
