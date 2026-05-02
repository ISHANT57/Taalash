"""
Query Logger & Analytics (PostgreSQL version)
IR concept: query log analysis for user behaviour and coverage insights.
"""

from database.db import get_connection


def get_recent_queries(limit: int = 20) -> list:
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        '''SELECT query, timestamp, result_count
           FROM query_log ORDER BY timestamp DESC LIMIT %s''',
        (limit,)
    )
    rows = c.fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_top_queries(limit: int = 10) -> list:
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        '''SELECT query, COUNT(*) AS frequency, AVG(result_count) AS avg_results
           FROM query_log
           GROUP BY query
           ORDER BY frequency DESC
           LIMIT %s''',
        (limit,)
    )
    rows = c.fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_zero_result_queries(limit: int = 10) -> list:
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        '''SELECT query, COUNT(*) AS frequency
           FROM query_log
           WHERE result_count = 0
           GROUP BY query
           ORDER BY frequency DESC
           LIMIT %s''',
        (limit,)
    )
    rows = c.fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_stats() -> dict:
    conn = get_connection()
    c = conn.cursor()

    c.execute('SELECT COUNT(*) AS n FROM documents')
    doc_count = c.fetchone()['n']

    c.execute('SELECT COUNT(DISTINCT term) AS n FROM inverted_index')
    term_count = c.fetchone()['n']

    c.execute('SELECT COUNT(*) AS n FROM query_log')
    query_count = c.fetchone()['n']

    c.execute('SELECT COUNT(*) AS n FROM click_log')
    click_count = c.fetchone()['n']

    conn.close()
    return {
        'documents_indexed': doc_count,
        'unique_terms':      term_count,
        'total_queries':     query_count,
        'total_clicks':      click_count,
    }
