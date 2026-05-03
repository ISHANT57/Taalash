"""
Database module: PostgreSQL (NeonDB) connection + schema.
IR concept: persistent document store, inverted index, query logs, evaluation data.
"""

import os
import re

import psycopg2
import psycopg2.extras

_RAW_URL = os.environ.get('NEON_DATABASE_URL', '')


def _clean_url(url: str) -> str:
    """Strip parameters psycopg2 doesn't understand (e.g. channel_binding)."""
    url = re.sub(r'[&?]channel_binding=[^&]*', '', url)
    url = re.sub(r'\?$', '', url)
    return url


def get_connection():
    """Return a psycopg2 connection with RealDictCursor factory."""
    conn = psycopg2.connect(_clean_url(_RAW_URL),
                            cursor_factory=psycopg2.extras.RealDictCursor)
    return conn


def init_db():
    """Create all tables if they don't exist."""
    conn = get_connection()
    c = conn.cursor()

    # Document store — doc_length added for BM25 normalisation
    c.execute('''
        CREATE TABLE IF NOT EXISTS documents (
            doc_id     SERIAL PRIMARY KEY,
            url        TEXT UNIQUE NOT NULL,
            title      TEXT,
            content    TEXT,
            checksum   TEXT,
            pagerank   REAL DEFAULT 1.0,
            doc_length INTEGER          -- token count for BM25
        )
    ''')
    # Add doc_length column if migrating from older schema
    c.execute('''
        DO $$ BEGIN
            ALTER TABLE documents ADD COLUMN IF NOT EXISTS doc_length INTEGER;
        EXCEPTION WHEN duplicate_column THEN NULL;
        END $$
    ''')

    # Inverted index: term → (doc_id, tf, positions)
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

    # Query log
    c.execute('''
        CREATE TABLE IF NOT EXISTS query_log (
            id           SERIAL PRIMARY KEY,
            query        TEXT NOT NULL,
            timestamp    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            result_count INTEGER DEFAULT 0
        )
    ''')

    # Click log (implicit relevance signal)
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

    # Ground-truth relevance judgments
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
