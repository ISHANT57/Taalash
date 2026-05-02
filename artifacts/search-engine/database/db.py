"""
Database module: SQLite schema + connection management.
IR concept: persistent storage for document store, index, and query logs.
"""

import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'search_engine.db')


def get_connection():
    """Return a SQLite connection with row_factory for dict-like access."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """
    Initialize all tables.
    - documents: the document store (crawled pages)
    - inverted_index: term -> doc_id mapping with TF
    - query_log: every query issued (for evaluation/logging)
    - click_log: which results users clicked (for relevance feedback)
    - relevant_docs: ground-truth relevance judgments for evaluation
    """
    conn = get_connection()
    c = conn.cursor()

    # Document store
    c.execute('''
        CREATE TABLE IF NOT EXISTS documents (
            doc_id   INTEGER PRIMARY KEY AUTOINCREMENT,
            url      TEXT UNIQUE NOT NULL,
            title    TEXT,
            content  TEXT,
            checksum TEXT,          -- duplicate detection via MD5 hash
            pagerank REAL DEFAULT 1.0
        )
    ''')

    # Inverted index: term -> (doc_id, tf, positions)
    c.execute('''
        CREATE TABLE IF NOT EXISTS inverted_index (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            term      TEXT NOT NULL,
            doc_id    INTEGER NOT NULL,
            tf        REAL NOT NULL,
            positions TEXT,          -- JSON list of token positions
            FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
        )
    ''')
    c.execute('CREATE INDEX IF NOT EXISTS idx_term ON inverted_index(term)')

    # Query log (for evaluation & suggestions)
    c.execute('''
        CREATE TABLE IF NOT EXISTS query_log (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            query      TEXT NOT NULL,
            timestamp  DATETIME DEFAULT CURRENT_TIMESTAMP,
            result_count INTEGER DEFAULT 0
        )
    ''')

    # Click log (user clicked result -> implicit relevance signal)
    c.execute('''
        CREATE TABLE IF NOT EXISTS click_log (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            query_id   INTEGER,
            doc_id     INTEGER,
            timestamp  DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (query_id) REFERENCES query_log(id),
            FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
        )
    ''')

    # Relevance judgments (ground truth for precision/recall)
    c.execute('''
        CREATE TABLE IF NOT EXISTS relevant_docs (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            query    TEXT NOT NULL,
            doc_id   INTEGER NOT NULL,
            FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
        )
    ''')

    conn.commit()
    conn.close()
    print("[DB] Database initialized.")
