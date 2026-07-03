"""
Lazy, per-query retrieval helpers (memory-safe).

Instead of loading the ENTIRE inverted index + every document's text into RAM at
startup (which does not fit in a 512 MB instance), these functions fetch from
PostgreSQL only what a single query needs:

  * postings for the query's terms only          -> fetch_postings()
  * doc_length + stemmed_title for candidates     -> fetch_doc_meta()
  * full content for candidate docs (proximity)   -> fetch_contents()
  * document-frequency for spell-correct guesses  -> term_doc_freqs()
  * corpus-wide N and avg doc length              -> corpus_stats()
  * the surface vocabulary (spell-correct)        -> load_vocabulary()
  * one document's term->tf vector (more-like-this)-> doc_terms()

The ranker is unchanged: it only ever reads index[term] for the query's terms,
so a per-query "mini index" is a drop-in replacement for the old global one.
"""

import json
from collections import defaultdict

from database.db import get_connection


def fetch_postings(terms) -> dict:
    """Return {term: {doc_id: {tf, positions}}} for the given terms only."""
    terms = list({t for t in terms if t})
    if not terms:
        return {}
    conn = get_connection()
    c    = conn.cursor()
    c.execute(
        'SELECT term, doc_id, tf, positions FROM inverted_index WHERE term = ANY(%s)',
        (terms,),
    )
    index: dict = defaultdict(dict)
    for row in c.fetchall():
        index[row['term']][row['doc_id']] = {
            'tf':        row['tf'],
            'positions': json.loads(row['positions']) if row['positions'] else [],
        }
    conn.close()
    return dict(index)


def fetch_doc_meta(doc_ids) -> tuple:
    """Return (doc_lengths {doc_id:int}, title_terms {doc_id:set}) for candidates."""
    ids = list({d for d in doc_ids})
    if not ids:
        return {}, {}
    conn = get_connection()
    c    = conn.cursor()
    c.execute(
        'SELECT doc_id, doc_length, stemmed_title FROM documents WHERE doc_id = ANY(%s)',
        (ids,),
    )
    doc_lengths: dict = {}
    title_terms: dict = {}
    for row in c.fetchall():
        doc_lengths[row['doc_id']] = row['doc_length'] or 0
        title_terms[row['doc_id']] = set((row['stemmed_title'] or '').split())
    conn.close()
    return doc_lengths, title_terms


def fetch_contents(doc_ids, cap: int = 1500) -> dict:
    """Return {doc_id: content} for candidate docs (used for proximity scoring)."""
    ids = list({d for d in doc_ids})[:cap]
    if not ids:
        return {}
    conn = get_connection()
    c    = conn.cursor()
    c.execute('SELECT doc_id, content FROM documents WHERE doc_id = ANY(%s)', (ids,))
    result = {row['doc_id']: (row['content'] or '') for row in c.fetchall()}
    conn.close()
    return result


def term_doc_freqs(terms) -> dict:
    """Return {term: document_frequency} for the given stemmed terms (spell-correct)."""
    terms = list({t for t in terms if t})
    if not terms:
        return {}
    conn = get_connection()
    c    = conn.cursor()
    c.execute(
        'SELECT term, COUNT(*) AS df FROM inverted_index WHERE term = ANY(%s) GROUP BY term',
        (terms,),
    )
    result = {row['term']: row['df'] for row in c.fetchall()}
    conn.close()
    return result


def corpus_stats() -> tuple:
    """Return (total_docs, avg_doc_len) with a single aggregate query."""
    conn = get_connection()
    c    = conn.cursor()
    c.execute('SELECT COUNT(*) AS n, AVG(doc_length) AS avg FROM documents')
    row = c.fetchone()
    conn.close()
    n   = row['n'] or 0
    avg = float(row['avg']) if row['avg'] else 300.0
    return n, avg


def load_vocabulary() -> set:
    """Return the set of indexed (stemmed) terms — used for spell correction."""
    conn = get_connection()
    c    = conn.cursor()
    c.execute('SELECT DISTINCT term FROM inverted_index')
    vocab = {row['term'] for row in c.fetchall()}
    conn.close()
    return vocab


def doc_terms(doc_id: int) -> dict:
    """Return {term: tf} for a single document (more-like-this / /api/similar)."""
    conn = get_connection()
    c    = conn.cursor()
    c.execute('SELECT term, tf FROM inverted_index WHERE doc_id = %s', (doc_id,))
    result = {row['term']: row['tf'] for row in c.fetchall()}
    conn.close()
    return result
