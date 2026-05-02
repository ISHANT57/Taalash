"""
Evaluation Metrics (PostgreSQL version)
IR concept: Precision, Recall, F1, P@k against ground-truth relevance judgments.
"""

from database.db import get_connection


def precision(retrieved: list, relevant: set) -> float:
    if not retrieved:
        return 0.0
    return sum(1 for r in retrieved if r in relevant) / len(retrieved)


def recall(retrieved: list, relevant: set) -> float:
    if not relevant:
        return 0.0
    return sum(1 for r in retrieved if r in relevant) / len(relevant)


def f1_score(prec: float, rec: float) -> float:
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def precision_at_k(retrieved: list, relevant: set, k: int) -> float:
    return precision(retrieved[:k], relevant)


def get_relevant_docs(query: str) -> set:
    conn = get_connection()
    c = conn.cursor()
    c.execute('SELECT doc_id FROM relevant_docs WHERE query = %s', (query.lower().strip(),))
    rows = c.fetchall()
    conn.close()
    return {row['doc_id'] for row in rows}


def add_relevant_doc(query: str, doc_id: int):
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        'INSERT INTO relevant_docs (query, doc_id) VALUES (%s, %s)',
        (query.lower().strip(), doc_id)
    )
    conn.commit()
    conn.close()


def evaluate_query(query: str, retrieved_ids: list) -> dict:
    relevant = get_relevant_docs(query)
    if not relevant:
        return {'note': 'No ground-truth relevance judgments for this query.'}

    prec  = precision(retrieved_ids, relevant)
    rec   = recall(retrieved_ids, relevant)
    f1    = f1_score(prec, rec)
    p_at5 = precision_at_k(retrieved_ids, relevant, 5)

    return {
        'precision':       round(prec,  4),
        'recall':          round(rec,   4),
        'f1':              round(f1,    4),
        'precision_at_5':  round(p_at5, 4),
        'relevant_total':  len(relevant),
        'retrieved_total': len(retrieved_ids),
        'relevant_retrieved': sum(1 for r in retrieved_ids if r in relevant),
    }
