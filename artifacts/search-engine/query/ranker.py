"""
Ranker — BM25 + Cosine TF-IDF + Proximity Boost + Phrase Matching
IR concept: multi-signal ranking for high accuracy, zero hallucination.

Signals combined:
  1. BM25 (primary relevance — de-facto IR standard, beats plain TF-IDF)
  2. TF-IDF cosine similarity (secondary)
  3. Proximity boost — terms close together in document → score multiplied
  4. Phrase match boost — exact query phrase found → strong additional bonus

All results are grounded in indexed documents only. No generated content.
"""

import math
import re
from collections import defaultdict


# ── BM25 constants (Okapi BM25 defaults) ──────────────────────────────────
K1 = 1.5   # term frequency saturation parameter
B  = 0.75  # length normalisation parameter


def rank(
    query_terms: list,
    index: dict,
    idf: dict,
    top_k: int = 20,
    doc_lengths: dict = None,
    avg_doc_len: float = None,
    raw_query: str = '',
    doc_content_map: dict = None,
) -> list:
    """
    Rank documents using BM25 + cosine TF-IDF + proximity + phrase signals.

    Parameters
    ----------
    query_terms     : stemmed/preprocessed query terms
    index           : {term: {doc_id: {tf, positions}}}
    idf             : {term: idf_score}
    top_k           : number of results to return
    doc_lengths     : {doc_id: token_count}  — needed for BM25 normalisation
    avg_doc_len     : average document length across corpus
    raw_query       : original unstemmed query string (for phrase matching)
    doc_content_map : {doc_id: raw_content_str}  — for phrase/proximity checks

    Returns
    -------
    list of (doc_id, score) sorted descending
    """
    if not query_terms:
        return []

    # ── Step 1: Candidate retrieval via inverted index ─────────────────────
    # IR concept: only docs that contain ≥1 query term are candidates.
    candidate_docs = set()
    for term in query_terms:
        if term in index:
            candidate_docs.update(index[term].keys())

    if not candidate_docs:
        return []

    # ── Step 2: BM25 scoring ───────────────────────────────────────────────
    # BM25 improves over TF-IDF by saturating TF (very frequent terms don't
    # dominate) and normalising by document length.
    bm25_scores = _bm25(
        query_terms, candidate_docs, index, idf,
        doc_lengths or {}, avg_doc_len or 300.0
    )

    # ── Step 3: TF-IDF cosine scoring (secondary signal) ──────────────────
    cosine_scores = _tfidf_cosine(query_terms, candidate_docs, index, idf)

    # ── Step 4: Combine BM25 + cosine ─────────────────────────────────────
    combined = {}
    all_docs = candidate_docs
    max_bm25   = max(bm25_scores.values(),   default=1.0) or 1.0
    max_cosine = max(cosine_scores.values(), default=1.0) or 1.0

    for doc_id in all_docs:
        bm25_n   = bm25_scores.get(doc_id, 0) / max_bm25
        cosine_n = cosine_scores.get(doc_id, 0) / max_cosine
        combined[doc_id] = 0.65 * bm25_n + 0.35 * cosine_n

    # ── Step 5: Proximity boost ────────────────────────────────────────────
    # IR concept: documents where query terms appear close together are more
    # likely to be topically relevant.
    if doc_content_map and len(query_terms) > 1:
        for doc_id in all_docs:
            content = doc_content_map.get(doc_id, '')
            if content:
                prox = _proximity_score(query_terms, content)
                combined[doc_id] *= (1.0 + 0.4 * prox)

    # ── Step 6: Exact phrase match boost ──────────────────────────────────
    # IR concept: exact phrase containment is a very strong relevance signal.
    if doc_content_map and raw_query:
        phrase = raw_query.strip().lower()
        for doc_id in all_docs:
            content = (doc_content_map.get(doc_id, '') or '').lower()
            if phrase in content:
                combined[doc_id] *= 1.6   # 60% boost for exact phrase

    # ── Step 7: Sort and return top_k ─────────────────────────────────────
    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


def _bm25(
    query_terms: list,
    candidate_docs: set,
    index: dict,
    idf: dict,
    doc_lengths: dict,
    avg_doc_len: float,
) -> dict:
    """
    Okapi BM25 scoring.
    Score(q,d) = Σ_t IDF(t) * (tf(t,d)*(K1+1)) / (tf(t,d) + K1*(1-B + B*|d|/avgdl))
    """
    scores = defaultdict(float)
    for term in query_terms:
        if term not in index:
            continue
        idf_t = idf.get(term, 0)
        for doc_id in candidate_docs:
            if doc_id not in index[term]:
                continue
            # BM25 uses raw-count TF, not normalised TF
            # index stores normalised tf; recover raw count from positions list
            positions = index[term][doc_id].get('positions', [])
            raw_tf = len(positions) if positions else max(1, round(
                index[term][doc_id]['tf'] * doc_lengths.get(doc_id, avg_doc_len)
            ))
            dl   = doc_lengths.get(doc_id, avg_doc_len)
            norm = K1 * (1 - B + B * dl / avg_doc_len)
            scores[doc_id] += idf_t * (raw_tf * (K1 + 1)) / (raw_tf + norm)
    return dict(scores)


def _tfidf_cosine(
    query_terms: list,
    candidate_docs: set,
    index: dict,
    idf: dict,
) -> dict:
    """
    TF-IDF cosine similarity (Vector Space Model).
    IR concept: represent query and document as TF-IDF weighted vectors.
    """
    # Query vector
    query_tf = defaultdict(int)
    for t in query_terms:
        query_tf[t] += 1
    total_q = len(query_terms)
    query_vec = {t: (cnt / total_q) * idf.get(t, 0) for t, cnt in query_tf.items()}
    q_norm = math.sqrt(sum(v ** 2 for v in query_vec.values())) or 1.0

    scores = {}
    for doc_id in candidate_docs:
        dot, d_norm_sq = 0.0, 0.0
        for term in query_terms:
            if term not in index or doc_id not in index[term]:
                continue
            tfidf_d = index[term][doc_id]['tf'] * idf.get(term, 0)
            tfidf_q = query_vec.get(term, 0)
            dot     += tfidf_q * tfidf_d
            d_norm_sq += tfidf_d ** 2
        d_norm = math.sqrt(d_norm_sq) or 1.0
        scores[doc_id] = dot / (q_norm * d_norm)
    return scores


def _proximity_score(query_terms: list, content: str) -> float:
    """
    Position-based proximity score.
    IR concept: terms that co-occur in a tight window signal topical coherence.
    Returns a value in [0, 1] — 1.0 means all terms appear within a 15-token window.
    """
    words = re.findall(r'\b\w+\b', content.lower())
    if not words:
        return 0.0

    # Find positions of each query term
    term_positions = defaultdict(list)
    for i, w in enumerate(words):
        if w in query_terms:
            term_positions[w].append(i)

    terms_found = [t for t in query_terms if t in term_positions]
    if len(terms_found) < 2:
        return 0.0

    # Sliding window: find the tightest window containing all found terms
    WINDOW = 20
    best = WINDOW
    pointers = {t: 0 for t in terms_found}
    all_pos = sorted(
        [(pos, t) for t, positions in term_positions.items() for pos in positions]
    )

    for _, _ in all_pos:
        positions_now = [term_positions[t][pointers[t]] for t in terms_found]
        span = max(positions_now) - min(positions_now)
        if span < best:
            best = span
        # Advance the pointer for the term with the smallest current position
        min_t = min(terms_found, key=lambda t: term_positions[t][pointers[t]])
        if pointers[min_t] + 1 < len(term_positions[min_t]):
            pointers[min_t] += 1
        else:
            break

    # Normalise: 0 span → 1.0, WINDOW span → 0.0
    return max(0.0, (WINDOW - best) / WINDOW)


def get_snippet(content: str, query_terms: list, length: int = 280) -> str:
    """
    Extract the most relevant passage from document content.
    IR concept: passage retrieval — find the window with the highest term density.
    Snippet is always from original stored content (no hallucination).
    """
    if not content:
        return ''

    words = content.split()
    if len(words) <= 45:
        return content[:length]

    WINDOW = 45
    best_start, best_count = 0, 0

    for i in range(len(words) - WINDOW):
        chunk_lower = ' '.join(words[i:i + WINDOW]).lower()
        count = sum(1 for t in query_terms if t in chunk_lower)
        if count > best_count:
            best_count = count
            best_start = i

    snippet = ' '.join(words[best_start: best_start + WINDOW])
    return (snippet[:length] + '…') if len(snippet) > length else snippet
