"""
Inverted Index Builder (PostgreSQL + BM25-ready)
IR concept: term → [(doc_id, tf, positions)] posting list.
Also stores per-document token length needed for BM25 normalisation.
"""

import json
import math
import os
from collections import defaultdict

import psycopg2.extras

from database.db import get_connection
from indexing.tokenizer import tokenize
from indexing.preprocessing import preprocess

INDEX_CACHE_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'index_cache.json')
DOC_LENGTHS_CACHE = os.path.join(os.path.dirname(__file__), '..', 'data', 'doc_lengths.json')


def build_index(documents: list = None) -> dict:
    """
    Build inverted index from all documents in the DB.

    IR concept: Inverted index
    - For each term, store posting list: {doc_id: {tf, positions}}
    - TF = raw_count / total_terms  (normalised)
    - Positions enable proximity scoring and phrase queries
    - Document lengths stored separately for BM25

    Returns {term: {doc_id: {tf, positions}}}
    """
    conn = get_connection()
    c = conn.cursor()

    if documents is None:
        c.execute('SELECT doc_id, content FROM documents')
        rows = c.fetchall()
        documents = [{'doc_id': row['doc_id'], 'content': row['content']} for row in rows]

    # Clear existing index and doc lengths
    c.execute('DELETE FROM inverted_index')
    c.execute('UPDATE documents SET doc_length = NULL')
    conn.commit()

    inverted_index = defaultdict(dict)   # term → {doc_id: {tf, positions}}
    doc_lengths    = {}                  # doc_id → token count

    for doc in documents:
        doc_id = doc['doc_id']
        if not doc_id:
            continue

        tokens    = tokenize(doc['content'])
        processed = preprocess(tokens)
        total     = len(processed)
        if total == 0:
            continue

        doc_lengths[doc_id] = total

        term_positions: dict = defaultdict(list)
        for pos, term in enumerate(processed):
            term_positions[term].append(pos)

        for term, positions in term_positions.items():
            tf = len(positions) / total
            inverted_index[term][doc_id] = {
                'tf': round(tf, 6),
                'positions': positions,
            }

    # ── Batch insert posting rows ──────────────────────────────────────────
    rows = [
        (term, doc_id, info['tf'], json.dumps(info['positions']))
        for term, postings in inverted_index.items()
        for doc_id, info in postings.items()
    ]
    if rows:
        psycopg2.extras.execute_values(
            c,
            'INSERT INTO inverted_index (term, doc_id, tf, positions) VALUES %s',
            rows,
            page_size=500,
        )

    # ── Persist document lengths ───────────────────────────────────────────
    if doc_lengths:
        psycopg2.extras.execute_values(
            c,
            'UPDATE documents SET doc_length = data.len FROM (VALUES %s) AS data(id, len) WHERE doc_id = data.id',
            [(doc_id, length) for doc_id, length in doc_lengths.items()],
            page_size=500,
        )

    conn.commit()
    conn.close()

    # Cache to disk for fast startup
    _save_cache(dict(inverted_index))
    _save_doc_lengths(doc_lengths)

    print(f"[Indexer] Built index: {len(inverted_index)} unique terms, "
          f"{len(documents)} docs, {len(rows)} postings.")
    return dict(inverted_index)


def load_index() -> dict:
    """Load from disk cache (fast) or rebuild from PostgreSQL."""
    if os.path.exists(INDEX_CACHE_PATH):
        with open(INDEX_CACHE_PATH, 'r') as f:
            data = json.load(f)
            return {
                term: {int(doc_id): info for doc_id, info in postings.items()}
                for term, postings in data.items()
            }
    return _load_from_db()


def load_doc_lengths() -> dict:
    """Load document lengths from cache or DB. Returns {doc_id: int}."""
    if os.path.exists(DOC_LENGTHS_CACHE):
        with open(DOC_LENGTHS_CACHE, 'r') as f:
            return {int(k): v for k, v in json.load(f).items()}
    return _load_doc_lengths_from_db()


def _load_from_db() -> dict:
    conn = get_connection()
    c = conn.cursor()
    c.execute('SELECT term, doc_id, tf, positions FROM inverted_index')
    index = defaultdict(dict)
    for row in c.fetchall():
        index[row['term']][row['doc_id']] = {
            'tf': row['tf'],
            'positions': json.loads(row['positions']),
        }
    conn.close()
    return dict(index)


def _load_doc_lengths_from_db() -> dict:
    conn = get_connection()
    c = conn.cursor()
    c.execute('SELECT doc_id, doc_length FROM documents WHERE doc_length IS NOT NULL')
    result = {row['doc_id']: row['doc_length'] for row in c.fetchall()}
    conn.close()
    return result


def _save_cache(index: dict):
    os.makedirs(os.path.dirname(INDEX_CACHE_PATH), exist_ok=True)
    with open(INDEX_CACHE_PATH, 'w') as f:
        json.dump(index, f)


def _save_doc_lengths(lengths: dict):
    os.makedirs(os.path.dirname(DOC_LENGTHS_CACHE), exist_ok=True)
    with open(DOC_LENGTHS_CACHE, 'w') as f:
        json.dump(lengths, f)


def compute_idf(index: dict, total_docs: int) -> dict:
    """
    Smoothed IDF = log((N+1)/(df+1)) + 1
    IR concept: rare terms carry more discriminating power than common ones.
    """
    return {
        term: math.log((total_docs + 1) / (len(postings) + 1)) + 1
        for term, postings in index.items()
    }


def get_vocabulary(index: dict) -> set:
    return set(index.keys())
