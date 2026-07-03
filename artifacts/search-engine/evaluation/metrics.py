"""
Evaluation Metrics (PostgreSQL version)
IR concept: Precision, Recall, F1, P@k, NDCG against ground-truth relevance judgments.

Zero hallucination guarantee: every result is grounded in indexed documents.
"""

import math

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


def ndcg_at_k(retrieved: list, relevant: set, k: int) -> float:
    """
    Normalized Discounted Cumulative Gain at k.
    IR concept: rewards relevant results ranked higher (log-discounted position).

    DCG@k  = Σ_{i=1}^{k}  rel_i / log2(i+1)       (binary relevance: rel=1 or 0)
    IDCG@k = DCG of ideal ranking (all relevant docs first)
    NDCG@k = DCG@k / IDCG@k
    """
    if not relevant:
        return 0.0
    dcg = sum(
        1.0 / math.log2(i + 2)           # i is 0-indexed → position is i+1 → log2(i+2)
        for i, doc_id in enumerate(retrieved[:k])
        if doc_id in relevant
    )
    ideal_len = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_len))
    return dcg / idcg if idcg > 0 else 0.0


def precision_recall_curve(retrieved: list, relevant: set) -> list:
    """
    Compute (recall, precision) pairs at every rank position.
    Returns a list of {k, precision, recall} dicts for plotting.
    IR concept: the P/R curve shows the precision-recall trade-off across ranks.
    """
    if not relevant:
        return []
    points = []
    hits = 0
    for k, doc_id in enumerate(retrieved, 1):
        if doc_id in relevant:
            hits += 1
        p = hits / k
        r = hits / len(relevant)
        points.append({'k': k, 'precision': round(p, 4), 'recall': round(r, 4)})
    return points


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
    """Compute full evaluation metrics for a query — including NDCG@5 and NDCG@10."""
    relevant = get_relevant_docs(query)
    if not relevant:
        return {'note': 'No ground-truth relevance judgments for this query.'}

    prec  = precision(retrieved_ids, relevant)
    rec   = recall(retrieved_ids, relevant)
    f1    = f1_score(prec, rec)
    p_at5 = precision_at_k(retrieved_ids, relevant, 5)
    ap    = average_precision(retrieved_ids, relevant)
    ndcg5  = ndcg_at_k(retrieved_ids, relevant, 5)
    ndcg10 = ndcg_at_k(retrieved_ids, relevant, 10)

    return {
        'precision':         round(prec,   4),
        'recall':            round(rec,    4),
        'f1':                round(f1,     4),
        'precision_at_5':    round(p_at5,  4),
        'average_precision': round(ap,     4),
        'ndcg_at_5':         round(ndcg5,  4),
        'ndcg_at_10':        round(ndcg10, 4),
        'relevant_total':    len(relevant),
        'retrieved_total':   len(retrieved_ids),
        'relevant_retrieved': sum(1 for r in retrieved_ids if r in relevant),
    }


def run_batch_evaluation(rank_fn, retrieve_fn, total_docs=None, avg_doc_len=None) -> dict:
    """
    Run evaluation over all labeled test queries.
    Returns MAP, mNDCG@5, mNDCG@10, and per-query breakdown.
    IR concept: MAP is the standard summary metric for ranked IR systems.

    `retrieve_fn(processed) -> ctx` fetches the per-query mini-index + candidate
    metadata from the DB (memory-safe), so the whole index need not be resident.
    """
    from evaluation.dataset import get_all_test_queries
    from query.query_processor import process_query

    results   = {}
    ap_scores = []
    ndcg5_scores  = []
    ndcg10_scores = []

    for query in get_all_test_queries():
        processed = process_query(query)
        ctx = retrieve_fn(processed)
        ranked = rank_fn(
            processed['terms'], ctx['index'], ctx['idf'],
            top_k=20,
            doc_lengths=ctx['doc_lengths'],
            avg_doc_len=avg_doc_len,
            raw_query=query,
            doc_content_map=ctx['content_map'],
            title_terms_map=ctx['title_terms'],
            phrase_terms=processed.get('phrases'),
            total_docs=total_docs,
            base_query_terms=processed.get('base_terms'),
        )
        doc_ids  = [doc_id for doc_id, _ in ranked]
        metrics  = evaluate_query(query, doc_ids)

        if 'average_precision' in metrics:
            ap_scores.append(metrics['average_precision'])
        if 'ndcg_at_5' in metrics:
            ndcg5_scores.append(metrics['ndcg_at_5'])
        if 'ndcg_at_10' in metrics:
            ndcg10_scores.append(metrics['ndcg_at_10'])

        results[query] = metrics

    map_score    = round(sum(ap_scores)    / len(ap_scores),    4) if ap_scores    else 0.0
    mndcg5_score = round(sum(ndcg5_scores) / len(ndcg5_scores), 4) if ndcg5_scores else 0.0
    mndcg10_score= round(sum(ndcg10_scores)/ len(ndcg10_scores),4) if ndcg10_scores else 0.0

    return {
        'map':      map_score,
        'mndcg_5':  mndcg5_score,
        'mndcg_10': mndcg10_score,
        'queries':  results,
    }
