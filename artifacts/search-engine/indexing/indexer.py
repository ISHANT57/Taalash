"""
Inverted Index Builder
IR concept: the core data structure of a search engine.
Maps each term to a posting list: term -> [(doc_id, tf, positions)]
Also computes IDF and stores it for TF-IDF ranking.
"""

import json
import math
import os
from collections import defaultdict

from database.db import get_connection
from indexing.tokenizer import tokenize
from indexing.preprocessing import preprocess

INDEX_CACHE_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'index_cache.json')


def build_index(documents: list = None) -> dict:
    """
    Build an inverted index from documents in the database.
    
    IR concept: Inverted index
    - For each term, store a posting list of (doc_id, tf, positions)
    - TF (term frequency) = count(term in doc) / total_terms_in_doc
    - Positions enable phrase queries and proximity ranking

    Returns: {term: {doc_id: {'tf': float, 'positions': [int]}}}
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

    inverted_index = defaultdict(dict)  # term -> {doc_id: {tf, positions}}

    for doc in documents:
        doc_id = doc['doc_id']
        tokens = tokenize(doc['content'])
        processed = preprocess(tokens)

        total_terms = len(processed)
        if total_terms == 0:
            continue

        # Count term frequencies and record positions
        term_positions = defaultdict(list)
        for pos, term in enumerate(processed):
            term_positions[term].append(pos)

        for term, positions in term_positions.items():
            tf = len(positions) / total_terms  # normalized TF

            inverted_index[term][doc_id] = {
                'tf': round(tf, 6),
                'positions': positions
            }

            # Persist to database
            c.execute(
                'INSERT INTO inverted_index (term, doc_id, tf, positions) VALUES (?,?,?,?)',
                (term, doc_id, round(tf, 6), json.dumps(positions))
            )

    conn.commit()
    conn.close()

    # Cache index to disk for fast startup
    _save_cache(dict(inverted_index))
    print(f"[Indexer] Built index with {len(inverted_index)} unique terms.")
    return dict(inverted_index)


def load_index() -> dict:
    """Load index from cache (fast) or rebuild from DB."""
    if os.path.exists(INDEX_CACHE_PATH):
        with open(INDEX_CACHE_PATH, 'r') as f:
            data = json.load(f)
            # Convert doc_id keys back to int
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
    """
    Compute IDF for all terms.
    IR concept: IDF = log(N / df) where N=total docs, df=docs containing term.
    Rare terms get high IDF; common terms get low IDF.
    """
    idf = {}
    for term, postings in index.items():
        df = len(postings)  # document frequency
        idf[term] = math.log((total_docs + 1) / (df + 1)) + 1  # smoothed IDF
    return idf


def get_vocabulary(index: dict) -> set:
    """Return all indexed terms (used for spell correction)."""
    return set(index.keys())
