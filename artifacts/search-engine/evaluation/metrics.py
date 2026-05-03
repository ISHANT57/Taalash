"""
Evaluation Metrics (PostgreSQL version)
IR concept: Precision, Recall, F1, P@k against ground-truth relevance judgments.

Zero hallucination guarantee: every result is grounded in indexed documents.
"""

from database.db import get_connection


def precision(retrieved: list, relevant: set) -> float:
    """Precision = |relevant ∩ retrieved| / |retrieved|"""
    if not retrieved:
        return 0.0
    return sum(1 for r in retrieved if r in relevant) / len(retrieved)


def recall(retrieved: list, relevant: set) -> float:
    """Recall = |relevant ∩ retrieved| / |relevant|"""
    if not relevant:
        return 0.0
    return sum(1 for r in retrieved if r in relevant) / len(relevant)


def f1_score(prec: float, rec: float) -> float:
    """F1 = 2*P*R / (P+R)"""
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def precision_at_k(retrieved: list, relevant: set, k: int) -> float:
    return precision(retrieved[:k], relevant)


def average_precision(retrieved: list, relevant: set) -> float:
    """
    Average Precision (AP) — area under the precision-recall curve.
    IR concept: summarises precision at each recall point.
    """
    if not relevant:
        return 0.0
    hits, total = 0, 0
    ap = 0.0
    for i, doc_id in enumerate(retrieved, 1):
        if doc_id in relevant:
            hits += 1
            ap += hits / i
    return ap / len(relevant)


def get_relevant_docs(query: str) -> set:
    """Load ground-truth relevant doc IDs from the DB."""
    conn = get_connection()
    c = conn.cursor()
    c.execute('SELECT doc_id FROM relevant_docs WHERE query = %s', (query.lower().strip(),))
    rows = c.fetchall()
    conn.close()
    return {row['doc_id'] for row in rows}


def add_relevant_doc(query: str, doc_id: int):
    """Mark a document as relevant (ground truth)."""
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        '''INSERT INTO relevant_docs (query, doc_id)
           SELECT %s, %s
           WHERE NOT EXISTS (
               SELECT 1 FROM relevant_docs WHERE query = %s AND doc_id = %s
           )''',
        (query.lower().strip(), doc_id, query.lower().strip(), doc_id)
    )
    conn.commit()
    conn.close()


def evaluate_query(query: str, retrieved_ids: list) -> dict:
    """Compute full evaluation metrics for a query."""
    relevant = get_relevant_docs(query)
    if not relevant:
        return {'note': 'No ground-truth relevance judgments for this query.'}

    prec  = precision(retrieved_ids, relevant)
    rec   = recall(retrieved_ids, relevant)
    f1    = f1_score(prec, rec)
    p_at5 = precision_at_k(retrieved_ids, relevant, 5)
    ap    = average_precision(retrieved_ids, relevant)

    return {
        'precision':        round(prec, 4),
        'recall':           round(rec, 4),
        'f1':               round(f1, 4),
        'precision_at_5':   round(p_at5, 4),
        'average_precision': round(ap, 4),
        'relevant_total':   len(relevant),
        'retrieved_total':  len(retrieved_ids),
        'relevant_retrieved': sum(1 for r in retrieved_ids if r in relevant),
    }


def run_batch_evaluation(rank_fn, index, idf, doc_lengths=None, avg_doc_len=None,
                         doc_content_map=None, title_terms_map=None,
                         total_docs=None) -> dict:
    """
    Run evaluation over all labeled test queries.
    Returns mean Average Precision (MAP) and per-query breakdown.
    IR concept: MAP is the standard summary metric for ranked IR systems.
    """
    from evaluation.dataset import get_all_test_queries
    from query.query_processor import process_query

    results = {}
    ap_scores = []

    for query in get_all_test_queries():
        processed = process_query(query)
        ranked = rank_fn(
            processed['terms'], index, idf,
            top_k=20,
            doc_lengths=doc_lengths,
            avg_doc_len=avg_doc_len,
            raw_query=query,
            doc_content_map=doc_content_map,
            title_terms_map=title_terms_map or {},
            phrase_terms=processed.get('phrases'),
            total_docs=total_docs,
            base_query_terms=processed.get('base_terms'),
        )
        doc_ids = [doc_id for doc_id, _ in ranked]
        metrics = evaluate_query(query, doc_ids)

        if 'average_precision' in metrics:
            ap_scores.append(metrics['average_precision'])

        results[query] = metrics

    map_score = round(sum(ap_scores) / len(ap_scores), 4) if ap_scores else 0.0
    return {'map': map_score, 'queries': results}
