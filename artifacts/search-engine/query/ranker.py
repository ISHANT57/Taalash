"""
Ranker — BM25 + Field Weighting + Phrase Queries + Proximity + Click Re-ranking
IR concept: multi-signal ranking for high accuracy, zero hallucination.

Ranking signals (in order of application):
  1. BM25          — primary term relevance (length-normalised, TF-saturating)
  2. TF-IDF cosine — vector space model as secondary signal
  3. Field weight  — title terms worth 3× body terms (precision boost)
  4. Phrase query  — "quoted phrases" use positional index for exact adjacency
  5. Proximity     — query terms close together in document → multiplied score
  6. Click re-rank — docs frequently clicked for similar queries → boosted

All results are grounded in indexed documents only.  No generated content.
"""

import math
import re
from collections import defaultdict


# ── BM25 hyper-parameters (Okapi BM25 defaults) ───────────────────────────
K1 = 1.5    # term-frequency saturation — reduces impact of very common terms
B  = 0.75   # document-length normalisation

# ── Field boost ────────────────────────────────────────────────────────────
TITLE_BOOST = 3.0    # title match counts as this many body matches


def rank(
    query_terms: list,
    index: dict,
    idf: dict,
    top_k: int = 20,
    doc_lengths: dict = None,
    avg_doc_len: float = None,
    raw_query: str = '',
    doc_content_map: dict = None,
    title_terms_map: dict = None,   # {doc_id: set of stemmed title tokens}
    click_scores: dict = None,      # {doc_id: click_count}
    phrase_terms: list = None,      # list of phrase token lists [[t1,t2], ...]
) -> list:
    """
    Rank documents using BM25 + field weight + phrase + proximity + click.

    Parameters
    ----------
    query_terms     : stemmed/preprocessed query terms (incl. expansions)
    index           : {term: {doc_id: {tf, positions}}}
    idf             : {term: idf_score}
    top_k           : number of results to return
    doc_lengths     : {doc_id: token_count}  — required for BM25
    avg_doc_len     : corpus-average token count
    raw_query       : original unstemmed query (phrase matching)
    doc_content_map : {doc_id: content_str}  — proximity / phrase check
    title_terms_map : {doc_id: set(stemmed title tokens)}
    click_scores    : {doc_id: int}  — implicit click feedback
    phrase_terms    : pre-parsed list of stemmed phrase token lists

    Returns
    -------
    list of (doc_id, score) sorted descending
    """
    if not query_terms:
        return []

    # ── 1. Candidate retrieval ─────────────────────────────────────────────
    # Retrieve only docs containing at least one query term (inverted index).
    candidate_docs: set = set()
    for term in query_terms:
        if term in index:
            candidate_docs.update(index[term].keys())

    if not candidate_docs:
        return []

    # ── 2. Phrase-query hard filter ────────────────────────────────────────
    # IR concept: a quoted phrase must appear in the doc with all terms
    # *consecutive* (positions differ by exactly 1).  Docs that don't contain
    # the phrase are removed from candidates — hard filter, not soft boost.
    phrase_docs: set | None = None
    if phrase_terms:
        phrase_docs = set()
        for phrase in phrase_terms:
            matching = {
                doc_id for doc_id in candidate_docs
                if _check_phrase(phrase, index, doc_id)
            }
            phrase_docs |= matching
        candidate_docs &= phrase_docs     # keep only phrase-containing docs
        if not candidate_docs:
            return []

    # ── 3. BM25 scoring (with field weighting on title) ────────────────────
    dl_map  = doc_lengths   or {}
    avg_dl  = avg_doc_len   or 300.0

    bm25_scores = _bm25_field(
        query_terms, candidate_docs, index, idf, dl_map, avg_dl,
        title_terms_map or {},
    )

    # ── 4. TF-IDF cosine scoring ────────────────────────────────────────────
    cosine_scores = _tfidf_cosine(query_terms, candidate_docs, index, idf)

    # ── 5. Combine BM25 + cosine ────────────────────────────────────────────
    max_bm25   = max(bm25_scores.values(),   default=1.0) or 1.0
    max_cosine = max(cosine_scores.values(), default=1.0) or 1.0

    combined: dict = {}
    for doc_id in candidate_docs:
        bm25_n   = bm25_scores.get(doc_id,   0.0) / max_bm25
        cosine_n = cosine_scores.get(doc_id, 0.0) / max_cosine
        combined[doc_id] = 0.65 * bm25_n + 0.35 * cosine_n

    # ── 6. Proximity boost ─────────────────────────────────────────────────
    # Terms appearing within a 20-token window multiply the score.
    if doc_content_map and len(query_terms) > 1:
        for doc_id in candidate_docs:
            prox = _proximity_score(query_terms, doc_content_map.get(doc_id, ''))
            if prox > 0:
                combined[doc_id] *= (1.0 + 0.4 * prox)

    # ── 7. Phrase boost (on top of hard filter) ────────────────────────────
    # Docs that passed the hard phrase filter get a strong additional boost.
    if phrase_docs:
        for doc_id in candidate_docs:
            combined[doc_id] *= 1.5

    # ── 8. Click-based re-ranking ──────────────────────────────────────────
    # IR concept: implicit relevance feedback — past user clicks signal
    # relevance; we apply a logarithmic boost so that a single click is
    # meaningful but a flood of clicks doesn't dominate.
    if click_scores:
        for doc_id, clicks in click_scores.items():
            if doc_id in combined and clicks > 0:
                combined[doc_id] *= (1.0 + 0.35 * math.log1p(clicks))

    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


# ── Field-weighted BM25 ────────────────────────────────────────────────────

def _bm25_field(
    query_terms: list,
    candidate_docs: set,
    index: dict,
    idf: dict,
    dl_map: dict,
    avg_dl: float,
    title_terms_map: dict,
) -> dict:
    """
    BM25 with field weighting.
    Title matches are treated as TITLE_BOOST copies of body matches, so a term
    appearing in the title contributes TITLE_BOOST× more to the BM25 score.

    IR concept: field-specific weights allow the model to prefer documents
    where the query topic is explicitly stated in the title (high precision).
    """
    scores: dict = defaultdict(float)

    for term in query_terms:
        if term not in index:
            continue
        idf_t = idf.get(term, 0.0)

        for doc_id in candidate_docs:
            if doc_id not in index[term]:
                continue

            positions = index[term][doc_id].get('positions', [])
            raw_tf = len(positions) if positions else max(
                1, round(index[term][doc_id]['tf'] * dl_map.get(doc_id, avg_dl))
            )

            # Field boost: title match → multiply effective TF
            in_title = term in title_terms_map.get(doc_id, set())
            effective_tf = raw_tf * (TITLE_BOOST if in_title else 1.0)

            dl   = dl_map.get(doc_id, avg_dl)
            norm = K1 * (1 - B + B * dl / avg_dl)
            scores[doc_id] += idf_t * (effective_tf * (K1 + 1)) / (effective_tf + norm)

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
    qt_freq: dict = defaultdict(int)
    for t in query_terms:
        qt_freq[t] += 1
    total_q = len(query_terms)
    query_vec = {t: (cnt / total_q) * idf.get(t, 0) for t, cnt in qt_freq.items()}
    q_norm = math.sqrt(sum(v ** 2 for v in query_vec.values())) or 1.0

    scores: dict = {}
    for doc_id in candidate_docs:
        dot, d_sq = 0.0, 0.0
        for term in query_terms:
            if term not in index or doc_id not in index[term]:
                continue
            tfidf_d = index[term][doc_id]['tf'] * idf.get(term, 0)
            dot  += query_vec.get(term, 0) * tfidf_d
            d_sq += tfidf_d ** 2
        scores[doc_id] = dot / (q_norm * (math.sqrt(d_sq) or 1.0))
    return scores


# ── Phrase checking ────────────────────────────────────────────────────────

def _check_phrase(phrase_tokens: list, index: dict, doc_id: int) -> bool:
    """
    Positional phrase check.
    IR concept: a phrase query (e.g. "inverted index") is satisfied only when
    all tokens appear consecutively in the document, i.e. positions form an
    arithmetic sequence with step 1.

    Algorithm (linear in |positions|):
    - Start with positions of phrase_tokens[0] for this doc.
    - For each subsequent token t_i, keep only starting positions p where
      p + i also exists in positions(t_i).
    - If any starting position survives all tokens, the phrase is present.
    """
    if not phrase_tokens:
        return False

    # Gather positions for each phrase token in this document
    pos_lists: list = []
    for token in phrase_tokens:
        if token not in index or doc_id not in index[token]:
            return False
        pos_lists.append(set(index[token][doc_id].get('positions', [])))

    if not pos_lists[0]:
        return False

    # Starting positions (from first token) that can anchor the phrase
    candidates = pos_lists[0]
    for i, pos_set in enumerate(pos_lists[1:], start=1):
        candidates = {p for p in candidates if (p + i) in pos_set}
        if not candidates:
            return False

    return True


# ── Proximity score ────────────────────────────────────────────────────────

def _proximity_score(query_terms: list, content: str) -> float:
    """
    Position-based proximity score.
    IR concept: co-occurrence in a tight window signals topical coherence.
    Returns value in [0, 1]; 1.0 = all terms within WINDOW tokens.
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

    WINDOW = 20
    best = WINDOW
    pointers = {t: 0 for t in found_terms}

    for _ in words:
        pos_now = [term_positions[t][pointers[t]] for t in found_terms]
        span = max(pos_now) - min(pos_now)
        if span < best:
            best = span
        min_t = min(found_terms, key=lambda t: term_positions[t][pointers[t]])
        if pointers[min_t] + 1 < len(term_positions[min_t]):
            pointers[min_t] += 1
        else:
            break

    return max(0.0, (WINDOW - best) / WINDOW)


# ── Snippet extraction ─────────────────────────────────────────────────────

def get_snippet(content: str, query_terms: list, length: int = 280) -> str:
    """
    Extract the highest-density passage from stored document content.
    IR concept: passage retrieval — find the 45-token window with the most
    query term hits.  Snippet always comes from original stored content.
    """
    if not content:
        return ''

    words = content.split()
    if len(words) <= 45:
        return content[:length]

    WINDOW = 45
    best_start, best_count = 0, 0
    term_set = set(query_terms)

    for i in range(len(words) - WINDOW):
        chunk_lower = ' '.join(words[i: i + WINDOW]).lower()
        count = sum(1 for t in term_set if t in chunk_lower)
        if count > best_count:
            best_count, best_start = count, i

    snippet = ' '.join(words[best_start: best_start + WINDOW])
    return (snippet[:length] + '…') if len(snippet) > length else snippet
