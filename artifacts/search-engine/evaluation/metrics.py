"""
Evaluation Metrics
IR concept: measuring retrieval effectiveness.
- Precision: fraction of retrieved docs that are relevant
- Recall: fraction of relevant docs that were retrieved
- F1: harmonic mean of precision and recall
- Precision@k: precision among top-k results
"""

from database.db import get_connection


def precision(retrieved: list, relevant: set) -> float:
    """
    IR concept: Precision = |relevant ∩ retrieved| / |retrieved|
    Measures how much noise is in the results.
    """
    if not retrieved:
        return 0.0
    relevant_retrieved = sum(1 for r in retrieved if r in relevant)
    return relevant_retrieved / len(retrieved)


def recall(retrieved: list, relevant: set) -> float:
    """
    IR concept: Recall = |relevant ∩ retrieved| / |relevant|
    Measures how much relevant content was found.
    """
    if not relevant:
        return 0.0
    relevant_retrieved = sum(1 for r in retrieved if r in relevant)
    return relevant_retrieved / len(relevant)


def f1_score(prec: float, rec: float) -> float:
    """
    IR concept: F1 = 2 * P * R / (P + R)
    Balances precision and recall into a single metric.
    """
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def precision_at_k(retrieved: list, relevant: set, k: int) -> float:
    """P@k: precision considering only top-k results."""
    return precision(retrieved[:k], relevant)


def get_relevant_docs(query: str) -> set:
    """Load ground-truth relevant doc IDs for a query from the DB."""
    conn = get_connection()
    c = conn.cursor()
    c.execute('SELECT doc_id FROM relevant_docs WHERE query = ?', (query.lower().strip(),))
    rows = c.fetchall()
    conn.close()
    return {row['doc_id'] for row in rows}


def add_relevant_doc(query: str, doc_id: int):
    """Mark a document as relevant for a query (ground truth)."""
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        'INSERT OR IGNORE INTO relevant_docs (query, doc_id) VALUES (?, ?)',
        (query.lower().strip(), doc_id)
    )
    conn.commit()
    conn.close()


def evaluate_query(query: str, retrieved_ids: list) -> dict:
    """
    Compute P, R, F1 and P@5 for a query against stored ground truth.
    Returns a metrics dict.
    """
    relevant = get_relevant_docs(query)
    if not relevant:
        return {'note': 'No ground-truth relevance judgments for this query.'}

    prec = precision(retrieved_ids, relevant)
    rec = recall(retrieved_ids, relevant)
    f1 = f1_score(prec, rec)
    p_at_5 = precision_at_k(retrieved_ids, relevant, 5)

    return {
        'precision': round(prec, 4),
        'recall': round(rec, 4),
        'f1': round(f1, 4),
        'precision_at_5': round(p_at_5, 4),
        'relevant_total': len(relevant),
        'retrieved_total': len(retrieved_ids),
        'relevant_retrieved': sum(1 for r in retrieved_ids if r in relevant),
    }
