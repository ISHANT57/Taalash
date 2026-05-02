"""
Database module: PostgreSQL (NeonDB) connection + schema.
IR concept: persistent document store, inverted index, and query logs.
"""

import os
import re

import psycopg2
import psycopg2.extras

# Read from environment; fall back to SQLite-style path so dev doesn't break
_RAW_URL = os.environ.get('NEON_DATABASE_URL', '')


def _clean_url(url: str) -> str:
    """
    Strip parameters psycopg2 doesn't understand (e.g. channel_binding).
    psycopg2 chokes on unknown libpq keywords in the DSN.
    """
    url = re.sub(r'[&?]channel_binding=[^&]*', '', url)
    url = re.sub(r'\?$', '', url)
    return url


def get_connection():
    """Return a psycopg2 connection with DictCursor factory."""
    url = _clean_url(_RAW_URL)
    conn = psycopg2.connect(url, cursor_factory=psycopg2.extras.RealDictCursor)
    return conn


def init_db():
    """
    Create all tables if they don't exist.
    PostgreSQL syntax: SERIAL, %s placeholders, ON CONFLICT DO NOTHING.
    """
    conn = get_connection()
    c = conn.cursor()

    c.execute('''
        CREATE TABLE IF NOT EXISTS documents (
            doc_id   SERIAL PRIMARY KEY,
            url      TEXT UNIQUE NOT NULL,
            title    TEXT,
            content  TEXT,
            checksum TEXT,
            pagerank REAL DEFAULT 1.0
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS inverted_index (
            id        SERIAL PRIMARY KEY,
            term      TEXT NOT NULL,
            doc_id    INTEGER NOT NULL,
            tf        REAL NOT NULL,
            positions TEXT,
            FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
        )
    ''')
    c.execute('CREATE INDEX IF NOT EXISTS idx_term ON inverted_index(term)')

    c.execute('''
        CREATE TABLE IF NOT EXISTS query_log (
            id           SERIAL PRIMARY KEY,
            query        TEXT NOT NULL,
            timestamp    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            result_count INTEGER DEFAULT 0
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS click_log (
            id        SERIAL PRIMARY KEY,
            query_id  INTEGER,
            doc_id    INTEGER,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (query_id) REFERENCES query_log(id),
            FOREIGN KEY (doc_id)   REFERENCES documents(doc_id)
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS relevant_docs (
            id     SERIAL PRIMARY KEY,
            query  TEXT NOT NULL,
            doc_id INTEGER NOT NULL,
            FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
        )
    ''')

    conn.commit()
    conn.close()
    print("[DB] PostgreSQL (NeonDB) schema initialized.")
