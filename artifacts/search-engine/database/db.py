"""
Database module: PostgreSQL (NeonDB) connection + schema.
IR concept: persistent document store, inverted index, query/click logs,
            evaluation data, field-specific stemmed titles.
"""

import os
import re

import psycopg2
import psycopg2.extras

_RAW_URL = os.environ.get('NEON_DATABASE_URL', '')


def _clean_url(url: str) -> str:
    """Strip params psycopg2 doesn't understand (e.g. channel_binding)."""
    url = re.sub(r'[&?]channel_binding=[^&]*', '', url)
    url = re.sub(r'\?$', '', url)
    return url


def get_connection():
    """Return a psycopg2 connection with RealDictCursor factory."""
    return psycopg2.connect(
        _clean_url(_RAW_URL),
        cursor_factory=psycopg2.extras.RealDictCursor,
    )


def init_db():
    """Create all tables and add any missing columns (safe to run repeatedly)."""
    conn = get_connection()
    c    = conn.cursor()

    # ── Document store ─────────────────────────────────────────────────────
    c.execute('''
        CREATE TABLE IF NOT EXISTS documents (
            doc_id         SERIAL PRIMARY KEY,
            url            TEXT UNIQUE NOT NULL,
            title          TEXT,
            content        TEXT,
            checksum       TEXT,
            pagerank       REAL    DEFAULT 1.0,
            doc_length     INTEGER,          -- body token count for BM25
            stemmed_title  TEXT              -- space-sep stemmed title tokens
        )
    ''')
    # Safe migrations for columns added after initial deploy
    for col, defn in [
        ('doc_length',    'INTEGER'),
        ('stemmed_title', 'TEXT'),
    ]:
        c.execute(f'''
            DO $$ BEGIN
                ALTER TABLE documents ADD COLUMN IF NOT EXISTS {col} {defn};
            EXCEPTION WHEN duplicate_column THEN NULL;
            END $$
        ''')

    # ── Inverted index ─────────────────────────────────────────────────────
    c.execute('''
        CREATE TABLE IF NOT EXISTS inverted_index (
            id        SERIAL PRIMARY KEY,
            term      TEXT    NOT NULL,
            doc_id    INTEGER NOT NULL,
            tf        REAL    NOT NULL,
            positions TEXT,
            FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
        )
    ''')
    c.execute('CREATE INDEX IF NOT EXISTS idx_term ON inverted_index(term)')

    # ── Query log ──────────────────────────────────────────────────────────
    c.execute('''
        CREATE TABLE IF NOT EXISTS query_log (
            id           SERIAL PRIMARY KEY,
            query        TEXT NOT NULL,
            timestamp    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            result_count INTEGER DEFAULT 0
        )
    ''')

    # ── Click log (implicit relevance feedback) ────────────────────────────
    c.execute('''
        CREATE TABLE IF NOT EXISTS click_log (
            id        SERIAL PRIMARY KEY,
            query_id  INTEGER,
            doc_id    INTEGER,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (query_id) REFERENCES query_log(id),
            FOREIGN KEY (doc_id)   REFERENCES documents(doc_id) ON DELETE CASCADE
        )
    ''')
    c.execute('CREATE INDEX IF NOT EXISTS idx_click_doc ON click_log(doc_id)')
    c.execute('CREATE INDEX IF NOT EXISTS idx_click_qid ON click_log(query_id)')

    # ── Ground-truth relevance judgments ──────────────────────────────────
    c.execute('''
        CREATE TABLE IF NOT EXISTS relevant_docs (
            id     SERIAL PRIMARY KEY,
            query  TEXT    NOT NULL,
            doc_id INTEGER NOT NULL,
            FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
        )
    ''')

    conn.commit()
    conn.close()
    print("[DB] PostgreSQL (NeonDB) schema ready.")
