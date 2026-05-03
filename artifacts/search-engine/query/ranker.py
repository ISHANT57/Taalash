"""
Ranker — Corrected BM25 + Cosine + Title + Phrase + Click
IR concept: each signal is computed independently, normalised to [0,1],
            then combined with explicit weights. Weak-match docs are penalised.

Final Score = 0.6 × BM25  +  0.2 × Cosine  +  0.1 × Title  +  0.1 × Phrase
              ── then multiplied by term-coverage factor (0→1)
              ── then multiplied by click re-rank boost (log-scaled)

BM25 IDF formula (Robertson-Sparck Jones):
  IDF(t) = log( (N - df + 0.5) / (df + 0.5) )  clamped to ε to avoid negatives
  where N = total documents, df = number of docs containing the term.

k1 = 1.2  (term-frequency saturation — lower than 1.5 → less TF dominance)
b  = 0.75 (document-length normalisation)
"""

import math
import re
from collections import defaultdict

# ── BM25 hyper-parameters ──────────────────────────────────────────────────
K1  = 1.2
B   = 0.75
EPS = 1e-9          # floor for IDF to avoid zero / negative values

# ── Coverage penalty threshold ─────────────────────────────────────────────
COVERAGE_THRESHOLD = 0.5   # docs matching < 50 % of query terms get penalised
COVERAGE_PENALTY   = 0.25  # multiply score by this when below threshold

# ── Title field boost (additive signal, not multiplicative) ────────────────
TITLE_SIGNAL_SCALE = 1.0   # max possible title signal value (fraction matched)


# ──────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────

def rank(
    query_terms: list,
    index: dict,
    idf: dict,                     # smoothed IDF used for cosine only
    top_k: int = 20,
    doc_lengths: dict = None,
    avg_doc_len: float = None,
    raw_query: str = '',
    doc_content_map: dict = None,
    title_terms_map: dict = None,
    click_scores: dict = None,
    phrase_terms: list = None,
    total_docs: int = None,        # N for Robertson BM25 IDF
    base_query_terms: list = None, # original query terms WITHOUT synonym expansion
    weights: tuple = (0.50, 0.15, 0.25, 0.10),  # (bm25, cosine, title, phrase)
) -> list:
    """
    Rank documents by combined BM25 + Cosine + Title + Phrase score.

    Parameters
    ----------
    query_terms     : stemmed + expanded query tokens
    index           : {term: {doc_id: {tf, positions}}}
    idf             : {term: smoothed_idf}  — used only for cosine
    doc_lengths     : {doc_id: int}
    avg_doc_len     : corpus-average token count
    doc_content_map : {doc_id: str}  — proximity check
    title_terms_map : {doc_id: set(str)}  — field-weight signal
    click_scores    : {doc_id: int}  — implicit click feedback
    phrase_terms    : [[t1, t2, …], …]  — stemmed phrase lists (hard filter)
    total_docs      : N for Robertson IDF; inferred from index if omitted

    Returns
    -------
    list of (doc_id, final_score) sorted descending
    """
    if not query_terms:
        return []

    dl_map  = doc_lengths  or {}
    avg_dl  = avg_doc_len  or 300.0
    tt_map  = title_terms_map or {}

    # Infer N from the broadest posting list if not provided
    N = total_docs or max((len(v) for v in index.values()), default=1)

    # ── 1. Candidate retrieval ─────────────────────────────────────────────
    candidate_docs: set = set()
    for term in query_terms:
        if term in index:
            candidate_docs.update(index[term].keys())

    if not candidate_docs:
        return []

    # ── 2. Phrase hard filter ──────────────────────────────────────────────
    # Docs that do not contain the exact phrase are removed from candidates.
    phrase_matched: set = set()
    if phrase_terms:
        for phrase in phrase_terms:
            for doc_id in candidate_docs:
                if _check_phrase(phrase, index, doc_id):
                    phrase_matched.add(doc_id)
        candidate_docs &= phrase_matched
        if not candidate_docs:
            return []

    docs = list(candidate_docs)

    # ── 3. Coverage pre-filter (before scoring) ────────────────────────────
    # Require that candidates match enough of the ORIGINAL (pre-expansion) query
    # terms. Synonym expansions improve recall but must not inflate the coverage
    # denominator — a doc matching "machin"+"learn" for the query "machine learning"
    # is perfectly relevant even if it doesn't contain the synonym "optimization".
    #
    # Rules (tuned to query length, using base terms only):
    #   1-2 unique base terms → require ALL base terms to match (coverage = 1.0)
    #   3+ unique base terms  → require ≥ 50% of base terms to match
    #
    # IR concept: for short queries every word carries heavy weight, so partial
    # matches are near-meaningless. Filtering before normalisation prevents
    # normalising weak single-term matches up to look like strong results.
    cov_terms   = base_query_terms if base_query_terms else query_terms
    coverage    = _compute_coverage(cov_terms, docs, index)
    unique_q    = set(cov_terms)
    n_unique    = len(unique_q)
    req_cov     = 1.0 if n_unique <= 2 else 0.5
    docs        = [d for d in docs if coverage.get(d, 0.0) >= req_cov]

    if not docs:
        return []

    # ── 4. Compute individual signals ─────────────────────────────────────
    bm25_raw    = _compute_bm25(query_terms, docs, index, N, dl_map, avg_dl)
    cosine_raw  = _compute_cosine(query_terms, docs, index, idf)
    title_raw   = _compute_title(query_terms, docs, tt_map)
    phrase_raw  = _compute_phrase(docs, phrase_matched)

    # ── 5. Normalise each signal to [0, 1] ─────────────────────────────────
    bm25_n   = _normalise(bm25_raw)
    cosine_n = _normalise(cosine_raw)
    title_n  = _normalise(title_raw)
    phrase_n = _normalise(phrase_raw)

    # ── 6. Combine with explicit weights ──────────────────────────────────
    w_bm25, w_cosine, w_title, w_phrase = weights
    combined: dict = {}
    for doc_id in docs:
        score = (
            w_bm25   * bm25_n.get(doc_id,   0.0)
          + w_cosine * cosine_n.get(doc_id, 0.0)
          + w_title  * title_n.get(doc_id,  0.0)
          + w_phrase * phrase_n.get(doc_id, 0.0)
        )
        combined[doc_id] = score

    # ── 7. Soft coverage penalty for 3+ term queries ──────────────────────
    # Pre-filter already removed hard misses; apply a soft penalty for
    # 3+ term queries where some (but not all) query terms are absent.
    if n_unique >= 3:
        for doc_id in docs:
            cov = coverage.get(doc_id, 0.0)
            if cov < COVERAGE_THRESHOLD:
                combined[doc_id] *= COVERAGE_PENALTY
            elif cov < 0.75:
                combined[doc_id] *= (0.5 + 0.5 * cov)

    # ── 8. Proximity boost (positional co-occurrence) ─────────────────────
    if doc_content_map and len(query_terms) > 1:
        for doc_id in docs:
            prox = _proximity_score(query_terms, doc_content_map.get(doc_id, ''))
            if prox > 0:
                combined[doc_id] *= (1.0 + 0.3 * prox)

    # ── 8. Click re-rank (implicit relevance feedback) ─────────────────────
    if click_scores:
        for doc_id, clicks in click_scores.items():
            if doc_id in combined and clicks > 0:
                combined[doc_id] *= (1.0 + 0.25 * math.log1p(clicks))

    # ── 9. Strict descending sort ──────────────────────────────────────────
    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


# ──────────────────────────────────────────────────────────────────────────
# Signal: BM25 (Robertson-Sparck Jones)
# ──────────────────────────────────────────────────────────────────────────

def _compute_bm25(
    query_terms: list,
    docs: list,
    index: dict,
    N: int,
    dl_map: dict,
    avg_dl: float,
) -> dict:
    """
    Okapi BM25 with Robertson IDF.

    IDF(t) = max(ε, log( (N - df + 0.5) / (df + 0.5) ))
    Score(q,d) = Σ_t IDF(t) × (tf × (K1+1)) / (tf + K1 × (1 − B + B × |d|/avgdl))

    The Robertson IDF is 0 for df = N/2 and negative for df > N/2.
    Clamping to ε ensures every term contributes positively.
    """
    scores: dict = defaultdict(float)

    for term in query_terms:
        if term not in index:
            continue

        df    = len(index[term])
        idf_t = max(EPS, math.log((N - df + 0.5) / (df + 0.5)))

        for doc_id in docs:
            if doc_id not in index[term]:
                continue

            positions = index[term][doc_id].get('positions', [])
            tf_raw    = len(positions) if positions else max(
                1, round(index[term][doc_id]['tf'] * dl_map.get(doc_id, avg_dl))
            )
            dl   = dl_map.get(doc_id, avg_dl)
            norm = K1 * (1 - B + B * dl / avg_dl)
            scores[doc_id] += idf_t * (tf_raw * (K1 + 1)) / (tf_raw + norm)

    return dict(scores)


# ──────────────────────────────────────────────────────────────────────────
# Signal: TF-IDF Cosine Similarity
# ──────────────────────────────────────────────────────────────────────────

def _compute_cosine(
    query_terms: list,
    docs: list,
    index: dict,
    idf: dict,
) -> dict:
    """
    Vector Space Model cosine similarity using smoothed IDF weights.
    IR concept: represent query and doc as TF-IDF vectors; measure the angle.
    """
    qt_freq: dict = defaultdict(int)
    for t in query_terms:
        qt_freq[t] += 1
    total_q = len(query_terms)

    query_vec: dict = {t: (cnt / total_q) * idf.get(t, 0) for t, cnt in qt_freq.items()}
    q_norm = math.sqrt(sum(v ** 2 for v in query_vec.values())) or 1.0

    scores: dict = {}
    for doc_id in docs:
        dot, d_sq = 0.0, 0.0
        for term in query_terms:
            if term not in index or doc_id not in index[term]:
                continue
            w_d  = index[term][doc_id]['tf'] * idf.get(term, 0)
            w_q  = query_vec.get(term, 0)
            dot  += w_q * w_d
            d_sq += w_d ** 2
        d_norm = math.sqrt(d_sq) or 1.0
        scores[doc_id] = dot / (q_norm * d_norm)

    return scores


# ──────────────────────────────────────────────────────────────────────────
# Signal: Title field boost
# ──────────────────────────────────────────────────────────────────────────

def _compute_title(
    query_terms: list,
    docs: list,
    title_terms_map: dict,
) -> dict:
    """
    Title signal: F1 between query terms and title terms.

    title_recall    = |query ∩ title| / |query|
    title_precision = |query ∩ title| / |title|
    title_F1        = 2 * P * R / (P + R)

    IR concept: using F1 rather than recall alone penalises sub-topic pages
    whose titles contain the query terms PLUS many extra words.
    e.g. "machine learning" vs "machine learning in earth sciences":
      - main page F1 ≈ 0.80 (short exact-ish title)
      - sub-topic F1 ≈ 0.57 (title has extra words → lower precision)
    """
    if not title_terms_map or not query_terms:
        return {d: 0.0 for d in docs}

    unique_q = list(set(query_terms))
    n_q      = len(unique_q)
    scores: dict = {}
    for doc_id in docs:
        title_set = title_terms_map.get(doc_id, set())
        n_t       = len(title_set) or 1
        hits      = sum(1 for t in unique_q if t in title_set)
        recall    = hits / n_q
        precision = hits / n_t
        if precision + recall > 0:
            scores[doc_id] = 2 * precision * recall / (precision + recall)
        else:
            scores[doc_id] = 0.0
    return scores


# ──────────────────────────────────────────────────────────────────────────
# Signal: Phrase match
# ──────────────────────────────────────────────────────────────────────────

def _compute_phrase(docs: list, phrase_matched: set) -> dict:
    """
    Binary phrase-match signal: 1.0 if the doc passed the phrase hard filter,
    0.0 otherwise (non-phrase queries → all docs get 0.0).
    IR concept: exact phrase containment is a very strong relevance signal.
    """
    if not phrase_matched:
        return {d: 0.0 for d in docs}
    return {d: (1.0 if d in phrase_matched else 0.0) for d in docs}


# ──────────────────────────────────────────────────────────────────────────
# Coverage: term match fraction
# ──────────────────────────────────────────────────────────────────────────

def _compute_coverage(query_terms: list, docs: list, index: dict) -> dict:
    """
    Coverage = |unique query terms matched in doc| / |unique query terms|
    Docs below COVERAGE_THRESHOLD receive a COVERAGE_PENALTY multiplier.
    IR concept: a result that matches 1 of 5 query terms is likely off-topic
    despite potentially having a high IDF score for that one term.
    """
    unique_terms = list(set(query_terms))
    n            = len(unique_terms) or 1
    coverage: dict = {}
    for doc_id in docs:
        hits = sum(1 for t in unique_terms if t in index and doc_id in index[t])
        coverage[doc_id] = hits / n
    return coverage


# ──────────────────────────────────────────────────────────────────────────
# Normalisation helper
# ──────────────────────────────────────────────────────────────────────────

def _normalise(scores: dict) -> dict:
    """
    Min-max normalise a score dict to [0, 1].
    If all values are the same (or dict is empty), returns uniform 0.0 scores.
    IR concept: normalisation is required before linearly combining signals
    that live on very different numerical scales (BM25 ≫ cosine).
    """
    if not scores:
        return {}
    mn = min(scores.values())
    mx = max(scores.values())
    rng = mx - mn
    if rng < EPS:
        return {k: 0.0 for k in scores}
    return {k: (v - mn) / rng for k, v in scores.items()}


# ──────────────────────────────────────────────────────────────────────────
# Phrase checking (positional index)
# ──────────────────────────────────────────────────────────────────────────

def _check_phrase(phrase_tokens: list, index: dict, doc_id: int) -> bool:
    """
    Exact phrase check using stored token positions.
    IR concept: tokens must appear at consecutive positions (p, p+1, p+2…).
    Algorithm: maintain a set of valid anchor positions for the first token,
    then eliminate anchors that don't have successive tokens at p+i.
    """
    if not phrase_tokens:
        return False

    pos_lists: list = []
    for token in phrase_tokens:
        if token not in index or doc_id not in index[token]:
            return False
        pos_lists.append(set(index[token][doc_id].get('positions', [])))

    if not pos_lists[0]:
        return False

    candidates = pos_lists[0]
    for i, pos_set in enumerate(pos_lists[1:], start=1):
        candidates = {p for p in candidates if (p + i) in pos_set}
        if not candidates:
            return False

    return True


# ──────────────────────────────────────────────────────────────────────────
# Proximity score (positional window)
# ──────────────────────────────────────────────────────────────────────────

def _proximity_score(query_terms: list, content: str) -> float:
    """
    Proximity boost: query terms co-occurring in a 20-token window.
    Returns [0, 1]; applied as a multiplicative boost on the final score.
    """
    words = re.findall(r'\b\w+\b', content.lower())
    if not words:
        return 0.0

    term_positions: dict = defaultdict(list)
    for i, w in enumerate(words):
        if w in query_terms:
            term_positions[w].append(i)

    found_terms = [t for t in query_terms if t in term_positions]
    if len(found_terms) < 2:
        return 0.0

    WINDOW   = 20
    best     = WINDOW
    pointers = {t: 0 for t in found_terms}

    for _ in words:
        pos_now = [term_positions[t][pointers[t]] for t in found_terms]
        span    = max(pos_now) - min(pos_now)
        if span < best:
            best = span
        min_t = min(found_terms, key=lambda t: term_positions[t][pointers[t]])
        if pointers[min_t] + 1 < len(term_positions[min_t]):
            pointers[min_t] += 1
        else:
            break

    return max(0.0, (WINDOW - best) / WINDOW)


# ──────────────────────────────────────────────────────────────────────────
# Snippet extraction (passage retrieval)
# ──────────────────────────────────────────────────────────────────────────

def explain_rank(
    query_terms: list,
    index: dict,
    idf: dict,
    top_k: int = 10,
    doc_lengths: dict = None,
    avg_doc_len: float = None,
    doc_content_map: dict = None,
    title_terms_map: dict = None,
    click_scores: dict = None,
    phrase_terms: list = None,
    total_docs: int = None,
    base_query_terms: list = None,
) -> tuple:
    """
    Same as rank() but also returns a per-signal breakdown dict.

    Returns
    -------
    (ranked_list, signals_dict)
      ranked_list  : [(doc_id, final_score), …]
      signals_dict : {doc_id: {bm25_raw, bm25_norm, bm25_contrib,
                                cosine_raw, cosine_norm, cosine_contrib,
                                title_raw,  title_norm,  title_contrib,
                                phrase_raw, phrase_norm, phrase_contrib,
                                coverage, final}}
    """
    ranked = rank(
        query_terms, index, idf,
        top_k=top_k,
        doc_lengths=doc_lengths,
        avg_doc_len=avg_doc_len,
        doc_content_map=doc_content_map,
        title_terms_map=title_terms_map,
        click_scores=click_scores,
        phrase_terms=phrase_terms,
        total_docs=total_docs,
        base_query_terms=base_query_terms,
    )

    if not ranked:
        return [], {}

    doc_ids = [d for d, _ in ranked]
    dl_map  = doc_lengths   or {}
    avg_dl  = avg_doc_len   or 300.0
    tt_map  = title_terms_map or {}
    N       = total_docs or max((len(v) for v in index.values()), default=1)

    bm25_raw   = _compute_bm25(query_terms, doc_ids, index, N, dl_map, avg_dl)
    cosine_raw = _compute_cosine(query_terms, doc_ids, index, idf)
    title_raw  = _compute_title(query_terms, doc_ids, tt_map)

    phrase_matched: set = set()
    if phrase_terms:
        for phrase in phrase_terms:
            for doc_id in doc_ids:
                if _check_phrase(phrase, index, doc_id):
                    phrase_matched.add(doc_id)
    phrase_raw = _compute_phrase(doc_ids, phrase_matched)

    bm25_n   = _normalise(bm25_raw)
    cosine_n = _normalise(cosine_raw)
    title_n  = _normalise(title_raw)
    phrase_n = _normalise(phrase_raw)

    cov_terms = base_query_terms if base_query_terms else query_terms
    coverage  = _compute_coverage(cov_terms, doc_ids, index)

    signals: dict = {}
    for doc_id, final_score in ranked:
        signals[doc_id] = {
            'bm25_raw':       round(bm25_raw.get(doc_id, 0.0),    4),
            'bm25_norm':      round(bm25_n.get(doc_id, 0.0),      4),
            'bm25_contrib':   round(0.50 * bm25_n.get(doc_id, 0.0),   4),
            'cosine_raw':     round(cosine_raw.get(doc_id, 0.0),  6),
            'cosine_norm':    round(cosine_n.get(doc_id, 0.0),    4),
            'cosine_contrib': round(0.15 * cosine_n.get(doc_id, 0.0), 4),
            'title_raw':      round(title_raw.get(doc_id, 0.0),   4),
            'title_norm':     round(title_n.get(doc_id, 0.0),     4),
            'title_contrib':  round(0.25 * title_n.get(doc_id, 0.0),  4),
            'phrase_raw':     round(phrase_raw.get(doc_id, 0.0),  4),
            'phrase_norm':    round(phrase_n.get(doc_id, 0.0),    4),
            'phrase_contrib': round(0.10 * phrase_n.get(doc_id, 0.0), 4),
            'coverage':       round(coverage.get(doc_id, 0.0),    4),
            'final':          round(final_score,                   4),
        }

    return ranked, signals


def get_snippet(content: str, query_terms: list, length: int = 280) -> str:
    """
    Extract the highest query-term-density passage from stored content.
    Snippet always comes from the original document — zero hallucination.
    """
    if not content:
        return ''

    words = content.split()
    if len(words) <= 45:
        return content[:length]

    WINDOW         = 45
    best_start     = 0
    best_count     = 0
    term_set       = set(query_terms)

    for i in range(len(words) - WINDOW):
        chunk_lower = ' '.join(words[i: i + WINDOW]).lower()
        count = sum(1 for t in term_set if t in chunk_lower)
        if count > best_count:
            best_count, best_start = count, i

    snippet = ' '.join(words[best_start: best_start + WINDOW])
    return (snippet[:length] + '…') if len(snippet) > length else snippet
