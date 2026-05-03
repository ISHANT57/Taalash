"""
Inverted Index Builder (PostgreSQL + BM25-ready + field weights)
IR concept: term → [(doc_id, tf, positions)] posting list.
Also stores per-document token length (for BM25) and stemmed title tokens
(for field-weighted scoring: title match > body match).
"""

import json
import math
import os
from collections import defaultdict

import psycopg2.extras

from database.db import get_connection
from indexing.tokenizer import tokenize
from indexing.preprocessing import preprocess

INDEX_CACHE_PATH  = os.path.join(os.path.dirname(__file__), '..', 'data', 'index_cache.json')
DOC_LENGTHS_CACHE = os.path.join(os.path.dirname(__file__), '..', 'data', 'doc_lengths.json')
TITLE_TERMS_CACHE = os.path.join(os.path.dirname(__file__), '..', 'data', 'title_terms.json')


def build_index(documents: list = None) -> dict:
    """
    Build the inverted index from all documents in the DB.

    IR concepts:
    - Inverted index: term → posting list {doc_id: {tf, positions}}
    - TF (normalised): raw_count / total_tokens
    - Positions: enable phrase queries and proximity scoring
    - doc_length: token count stored for BM25 length normalisation
    - stemmed_title: separate field for title-boosted scoring

    Returns {term: {doc_id: {tf, positions}}}
    """
    conn = get_connection()
    c    = conn.cursor()

    if documents is None:
        c.execute('SELECT doc_id, title, content FROM documents')
        rows      = c.fetchall()
        documents = [
            {'doc_id': r['doc_id'], 'title': r['title'] or '', 'content': r['content'] or ''}
            for r in rows
        ]

    c.execute('DELETE FROM inverted_index')
    conn.commit()

    inverted_index: dict = defaultdict(dict)
    doc_lengths:    dict = {}          # doc_id → body token count
    title_terms_db: dict = {}          # doc_id → stemmed title terms (space-sep)

    for doc in documents:
        doc_id  = doc.get('doc_id')
        content = doc.get('content', '') or ''
        title   = doc.get('title', '')   or ''
        if not doc_id:
            continue

        # ── Body indexing ──────────────────────────────────────────────────
        body_tokens = preprocess(tokenize(content))
        total       = len(body_tokens)
        if total == 0:
            continue

        doc_lengths[doc_id] = total

        term_positions: dict = defaultdict(list)
        for pos, term in enumerate(body_tokens):
            term_positions[term].append(pos)

        for term, positions in term_positions.items():
            inverted_index[term][doc_id] = {
                'tf':        round(len(positions) / total, 6),
                'positions': positions,
            }

        # ── Title field (separate stemming) ───────────────────────────────
        title_tokens = preprocess(tokenize(title))
        title_terms_db[doc_id] = ' '.join(title_tokens)

    # ── Batch-insert postings ──────────────────────────────────────────────
    posting_rows = [
        (term, doc_id, info['tf'], json.dumps(info['positions']))
        for term, postings in inverted_index.items()
        for doc_id, info in postings.items()
    ]
    if posting_rows:
        psycopg2.extras.execute_values(
            c,
            'INSERT INTO inverted_index (term, doc_id, tf, positions) VALUES %s',
            posting_rows,
            page_size=500,
        )

    # ── Persist doc_length + stemmed_title to documents table ─────────────
    update_rows = [
        (doc_lengths.get(d, 0), title_terms_db.get(d, ''), d)
        for d in set(list(doc_lengths) + list(title_terms_db))
    ]
    if update_rows:
        for length, stemmed_title, doc_id in update_rows:
            c.execute(
                'UPDATE documents SET doc_length = %s, stemmed_title = %s WHERE doc_id = %s',
                (length, stemmed_title, doc_id),
            )

    conn.commit()
    conn.close()

    _save_cache(dict(inverted_index))
    _save_doc_lengths(doc_lengths)
    _save_title_terms(title_terms_db)

    print(f"[Indexer] Built index: {len(inverted_index)} unique terms, "
          f"{len(documents)} docs, {len(posting_rows)} postings.")
    return dict(inverted_index)


# ── Loaders ────────────────────────────────────────────────────────────────

def load_index() -> dict:
    """Load from disk cache (fast) or rebuild from PostgreSQL."""
    if os.path.exists(INDEX_CACHE_PATH):
        with open(INDEX_CACHE_PATH, 'r') as f:
            raw = json.load(f)
            return {
                term: {int(doc_id): info for doc_id, info in postings.items()}
                for term, postings in raw.items()
            }
    return _load_index_from_db()


def load_doc_lengths() -> dict:
    """Load {doc_id: token_count} from cache or DB."""
    if os.path.exists(DOC_LENGTHS_CACHE):
        with open(DOC_LENGTHS_CACHE, 'r') as f:
            return {int(k): v for k, v in json.load(f).items()}
    return _load_doc_lengths_from_db()


def load_title_terms() -> dict:
    """
    Load {doc_id: set(stemmed title tokens)} from cache or DB.
    Used for field-weighted scoring: title match = TITLE_BOOST × body match.
    """
    if os.path.exists(TITLE_TERMS_CACHE):
        with open(TITLE_TERMS_CACHE, 'r') as f:
            return {int(k): set(v.split()) for k, v in json.load(f).items()}
    return _load_title_terms_from_db()


# ── DB fallback loaders ────────────────────────────────────────────────────

def _load_index_from_db() -> dict:
    conn = get_connection()
    c    = conn.cursor()
    c.execute('SELECT term, doc_id, tf, positions FROM inverted_index')
    index: dict = defaultdict(dict)
    for row in c.fetchall():
        index[row['term']][row['doc_id']] = {
            'tf':        row['tf'],
            'positions': json.loads(row['positions']),
        }
    conn.close()
    return dict(index)


def _load_doc_lengths_from_db() -> dict:
    conn = get_connection()
    c    = conn.cursor()
    c.execute('SELECT doc_id, doc_length FROM documents WHERE doc_length IS NOT NULL')
    result = {row['doc_id']: row['doc_length'] for row in c.fetchall()}
    conn.close()
    return result


def _load_title_terms_from_db() -> dict:
    conn = get_connection()
    c    = conn.cursor()
    c.execute('SELECT doc_id, stemmed_title FROM documents WHERE stemmed_title IS NOT NULL')
    result = {
        row['doc_id']: set((row['stemmed_title'] or '').split())
        for row in c.fetchall()
    }
    conn.close()
    return result


# ── Cache writers ──────────────────────────────────────────────────────────

def _save_cache(index: dict):
    os.makedirs(os.path.dirname(INDEX_CACHE_PATH), exist_ok=True)
    with open(INDEX_CACHE_PATH, 'w') as f:
        json.dump(index, f)


def _save_doc_lengths(lengths: dict):
    os.makedirs(os.path.dirname(DOC_LENGTHS_CACHE), exist_ok=True)
    with open(DOC_LENGTHS_CACHE, 'w') as f:
        json.dump(lengths, f)


def _save_title_terms(title_terms: dict):
    """Cache as {doc_id: "stem1 stem2 …"} for fast JSON serialisation."""
    os.makedirs(os.path.dirname(TITLE_TERMS_CACHE), exist_ok=True)
    with open(TITLE_TERMS_CACHE, 'w') as f:
        json.dump(title_terms, f)


# ── IDF computation ────────────────────────────────────────────────────────

def compute_idf(index: dict, total_docs: int) -> dict:
    """
    Smoothed IDF = log((N+1) / (df+1)) + 1
    IR concept: rare terms are more discriminating than frequent ones.
    The +1 smoothing prevents zero IDF for universal terms.
    """
    return {
        term: math.log((total_docs + 1) / (len(postings) + 1)) + 1
        for term, postings in index.items()
    }


def get_vocabulary(index: dict) -> set:
    return set(index.keys())
