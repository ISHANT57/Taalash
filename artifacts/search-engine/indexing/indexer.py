"""
Inverted Index Builder (PostgreSQL version)
IR concept: term -> [(doc_id, tf, positions)] posting list.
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


def build_index(documents: list = None) -> dict:
    """
    Build an inverted index from all documents in the DB.
    TF = count(term in doc) / total_terms_in_doc  (normalized)
    Positions enable future phrase/proximity queries.
    """
    conn = get_connection()
    c = conn.cursor()

    if documents is None:
        c.execute('SELECT doc_id, content FROM documents')
        rows = c.fetchall()
        documents = [{'doc_id': row['doc_id'], 'content': row['content']} for row in rows]

    # Clear existing index
    c.execute('DELETE FROM inverted_index')
    conn.commit()

    inverted_index = defaultdict(dict)

    for doc in documents:
        doc_id = doc['doc_id']
        if not doc_id:
            continue
        tokens = tokenize(doc['content'])
        processed = preprocess(tokens)
        total_terms = len(processed)
        if total_terms == 0:
            continue

        term_positions = defaultdict(list)
        for pos, term in enumerate(processed):
            term_positions[term].append(pos)

        for term, positions in term_positions.items():
            tf = len(positions) / total_terms
            inverted_index[term][doc_id] = {'tf': round(tf, 6), 'positions': positions}

    # Batch insert all postings in one round-trip
    rows = []
    for term, postings in inverted_index.items():
        for doc_id, info in postings.items():
            rows.append((term, doc_id, info['tf'], json.dumps(info['positions'])))

    if rows:
        psycopg2.extras.execute_values(
            c,
            'INSERT INTO inverted_index (term, doc_id, tf, positions) VALUES %s',
            rows,
            page_size=500
        )

    conn.commit()
    conn.close()

    _save_cache(dict(inverted_index))
    print(f"[Indexer] Built index: {len(inverted_index)} unique terms from {len(documents)} docs.")
    return dict(inverted_index)


def load_index() -> dict:
    """Load from cache (fast) or rebuild from DB."""
    if os.path.exists(INDEX_CACHE_PATH):
        with open(INDEX_CACHE_PATH, 'r') as f:
            data = json.load(f)
            return {
                term: {int(doc_id): info for doc_id, info in postings.items()}
                for term, postings in data.items()
            }
    return _load_from_db()


def _load_from_db() -> dict:
    conn = get_connection()
    c = conn.cursor()
    c.execute('SELECT term, doc_id, tf, positions FROM inverted_index')
    rows = c.fetchall()
    conn.close()

    index = defaultdict(dict)
    for row in rows:
        index[row['term']][row['doc_id']] = {
            'tf': row['tf'],
            'positions': json.loads(row['positions'])
        }
    return dict(index)


def _save_cache(index: dict):
    os.makedirs(os.path.dirname(INDEX_CACHE_PATH), exist_ok=True)
    with open(INDEX_CACHE_PATH, 'w') as f:
        json.dump(index, f)


def compute_idf(index: dict, total_docs: int) -> dict:
    """IDF = log((N+1) / (df+1)) + 1  (smoothed)"""
    return {
        term: math.log((total_docs + 1) / (len(postings) + 1)) + 1
        for term, postings in index.items()
    }


def get_vocabulary(index: dict) -> set:
    return set(index.keys())
