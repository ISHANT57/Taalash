"""
Query Processor (PostgreSQL version)
IR concept: query transformation + logging for evaluation and suggestions.
"""

from database.db import get_connection
from indexing.tokenizer import tokenize
from indexing.preprocessing import preprocess, spell_correct


def process_query(raw_query: str, vocabulary: set = None, correct_spelling: bool = True) -> dict:
    """
    Transform raw query: optional spell correct → tokenize → stopwords → stem.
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
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        'INSERT INTO click_log (query_id, doc_id) VALUES (%s, %s)',
        (query_id, doc_id)
    )
    conn.commit()
    conn.close()


def get_suggestions(partial: str, limit: int = 5) -> list:
    """Log-based query autocomplete."""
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
