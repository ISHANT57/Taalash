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


def _batch_update_doc_meta(cursor, rows: list):
    """
    Update (doc_length, stemmed_title) for many docs in ONE round-trip.
    `rows` is a list of (doc_length, stemmed_title, doc_id) tuples.
    Replaces a per-doc UPDATE loop — the dominant cost when the DB is remote.
    """
    if not rows:
        return
    psycopg2.extras.execute_values(
        cursor,
        """UPDATE documents AS d
              SET doc_length    = v.dl,
                  stemmed_title = v.st
             FROM (VALUES %s) AS v(dl, st, did)
            WHERE d.doc_id = v.did""",
        rows,
        template='(%s::int, %s::text, %s::int)',
        page_size=500,
    )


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
    _batch_update_doc_meta(c, update_rows)

    conn.commit()
    conn.close()

    _save_cache(dict(inverted_index))
    _save_doc_lengths(doc_lengths)
    _save_title_terms(title_terms_db)

    print(f"[Indexer] Built index: {len(inverted_index)} unique terms, "
          f"{len(documents)} docs, {len(posting_rows)} postings.")
    return dict(inverted_index)


def index_new_documents(documents: list = None) -> dict:
    """
    INCREMENTAL indexing — index only documents not yet indexed and APPEND
    their postings, without the full `DELETE FROM inverted_index` + rebuild.

    A document counts as "not yet indexed" when its `doc_length IS NULL`
    (the crawler / importers insert new rows without a doc_length). This makes
    large ingests O(new docs) instead of O(whole corpus), so reindexing after
    a crawl stays fast even as the corpus grows into the thousands.

    Side effects: inserts new postings into `inverted_index`, sets each new
    doc's `doc_length` + `stemmed_title`, and merges the new data into the
    on-disk JSON caches so a later restart stays consistent with the DB.

    Returns {index, doc_lengths, title_terms, count} for the NEW docs only,
    so the caller can merge them into its in-memory state (no full reload).
    """
    conn = get_connection()
    c    = conn.cursor()

    if documents is None:
        c.execute('SELECT doc_id, title, content FROM documents '
                  'WHERE doc_length IS NULL')
        rows      = c.fetchall()
        documents = [
            {'doc_id': r['doc_id'], 'title': r['title'] or '', 'content': r['content'] or ''}
            for r in rows
        ]

    if not documents:
        conn.close()
        return {'index': {}, 'doc_lengths': {}, 'title_terms': {}, 'count': 0}

    new_index:   dict = defaultdict(dict)
    new_lengths: dict = {}
    new_titles:  dict = {}

    for doc in documents:
        doc_id  = doc.get('doc_id')
        content = doc.get('content', '') or ''
        title   = doc.get('title', '')   or ''
        if not doc_id:
            continue

        stemmed_title = ' '.join(preprocess(tokenize(title)))
        body_tokens   = preprocess(tokenize(content))
        total         = len(body_tokens)

        if total == 0:
            # Mark as indexed (length 0) so it is not rescanned every ingest.
            c.execute(
                'UPDATE documents SET doc_length = 0, stemmed_title = %s WHERE doc_id = %s',
                (stemmed_title, doc_id),
            )
            continue

        new_lengths[doc_id] = total
        new_titles[doc_id]  = stemmed_title

        term_positions: dict = defaultdict(list)
        for pos, term in enumerate(body_tokens):
            term_positions[term].append(pos)
        for term, positions in term_positions.items():
            new_index[term][doc_id] = {
                'tf':        round(len(positions) / total, 6),
                'positions': positions,
            }

    # ── Append new postings only (no DELETE of existing rows) ──────────────
    posting_rows = [
        (term, doc_id, info['tf'], json.dumps(info['positions']))
        for term, postings in new_index.items()
        for doc_id, info in postings.items()
    ]
    if posting_rows:
        psycopg2.extras.execute_values(
            c,
            'INSERT INTO inverted_index (term, doc_id, tf, positions) VALUES %s',
            posting_rows,
            page_size=500,
        )

    # Persist doc_length + stemmed_title for the docs that produced tokens.
    _batch_update_doc_meta(
        c, [(new_lengths[d], new_titles.get(d, ''), d) for d in new_lengths]
    )

    conn.commit()
    conn.close()

    _merge_into_caches(dict(new_index), new_lengths, new_titles)

    print(f"[Indexer] Incremental: +{len(new_lengths)} docs indexed, "
          f"{len(posting_rows)} new postings, {len(new_index)} terms touched.")
    return {
        'index':       dict(new_index),
        'doc_lengths': new_lengths,
        'title_terms': new_titles,
        'count':       len(new_lengths),
    }


def _merge_into_caches(new_index: dict, new_lengths: dict, new_titles: dict):
    """Merge incrementally-indexed data into the three on-disk JSON caches."""
    # Inverted index cache: {term: {doc_id(str): {tf, positions}}}
    cache = {}
    if os.path.exists(INDEX_CACHE_PATH):
        with open(INDEX_CACHE_PATH, 'r') as f:
            cache = json.load(f)
    for term, postings in new_index.items():
        bucket = cache.setdefault(term, {})
        for doc_id, info in postings.items():
            bucket[str(doc_id)] = info
    _save_cache(cache)

    # Doc-length cache
    lengths = {}
    if os.path.exists(DOC_LENGTHS_CACHE):
        with open(DOC_LENGTHS_CACHE, 'r') as f:
            lengths = json.load(f)
    for doc_id, val in new_lengths.items():
        lengths[str(doc_id)] = val
    _save_doc_lengths(lengths)

    # Stemmed-title cache
    titles = {}
    if os.path.exists(TITLE_TERMS_CACHE):
        with open(TITLE_TERMS_CACHE, 'r') as f:
            titles = json.load(f)
    for doc_id, val in new_titles.items():
        titles[str(doc_id)] = val
    _save_title_terms(titles)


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
