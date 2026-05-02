"""
Ranker — TF-IDF + Cosine Similarity
IR concept: Vector Space Model (VSM).

Each document and query is represented as a TF-IDF weighted vector.
Similarity(q, d) = cosine(q_vec, d_vec) = (q · d) / (|q| × |d|)

Higher cosine = more relevant document.
"""

import math
from collections import defaultdict

from database.db import get_connection
from indexing.indexer import compute_idf


def rank(query_terms: list, index: dict, idf: dict, top_k: int = 10) -> list:
    """
    Rank documents for a query using TF-IDF cosine similarity.
    
    Algorithm:
    1. Retrieve candidate documents from posting lists (inverted index lookup)
    2. Build TF-IDF vectors for query and each candidate doc
    3. Compute cosine similarity
    4. Sort by score descending
    
    Returns list of (doc_id, score) tuples.
    """
    if not query_terms:
        return []

    # Step 1: Candidate retrieval via inverted index
    candidate_docs = set()
    for term in query_terms:
        if term in index:
            candidate_docs.update(index[term].keys())

    if not candidate_docs:
        return []

    # Step 2: Build query TF-IDF vector
    # Query TF: term frequency within the query itself
    query_tf = defaultdict(int)
    for term in query_terms:
        query_tf[term] += 1
    total_query_terms = len(query_terms)

    query_vec = {}
    for term, count in query_tf.items():
        tf_q = count / total_query_terms
        idf_t = idf.get(term, 0)
        query_vec[term] = tf_q * idf_t

    query_norm = math.sqrt(sum(v ** 2 for v in query_vec.values()))

    # Step 3: Score each candidate document
    scores = {}
    for doc_id in candidate_docs:
        dot_product = 0.0
        doc_norm_sq = 0.0

        for term in query_terms:
            if term not in index or doc_id not in index[term]:
                continue
            tf_d = index[term][doc_id]['tf']
            idf_t = idf.get(term, 0)
            tfidf_d = tf_d * idf_t
            tfidf_q = query_vec.get(term, 0)

            dot_product += tfidf_q * tfidf_d
            doc_norm_sq += tfidf_d ** 2

        doc_norm = math.sqrt(doc_norm_sq)
        if query_norm > 0 and doc_norm > 0:
            scores[doc_id] = dot_product / (query_norm * doc_norm)
        else:
            scores[doc_id] = 0.0

    # Step 4: Sort by cosine similarity descending
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


def apply_pagerank_boost(ranked_results: list, pagerank_scores: dict, alpha: float = 0.3) -> list:
    """
    Combine TF-IDF cosine score with PageRank.
    IR concept: link analysis — pages with more inbound links rank higher.
    Final score = (1 - alpha) * cosine + alpha * pagerank
    """
    if not pagerank_scores:
        return ranked_results

    max_pr = max(pagerank_scores.values(), default=1.0)
    boosted = []
    for doc_id, cosine_score in ranked_results:
        pr = pagerank_scores.get(doc_id, 1.0) / max_pr
        final_score = (1 - alpha) * cosine_score + alpha * pr
        boosted.append((doc_id, final_score))
    return sorted(boosted, key=lambda x: x[1], reverse=True)


def compute_pagerank(link_graph: dict, doc_url_map: dict, iterations: int = 20, d: float = 0.85) -> dict:
    """
    Simple PageRank simulation.
    IR concept: link analysis — ranks pages by authority based on inbound links.
    PR(u) = (1-d)/N + d * Σ PR(v)/out_degree(v) for all v linking to u
    """
    urls = list(doc_url_map.keys())
    N = len(urls)
    if N == 0:
        return {}

    # Initialize scores uniformly
    pr = {url: 1.0 / N for url in urls}

    for _ in range(iterations):
        new_pr = {url: (1 - d) / N for url in urls}
        for src_url, out_links in link_graph.items():
            out_links_filtered = [l for l in out_links if l in pr]
            if not out_links_filtered:
                continue
            share = pr.get(src_url, 0) / len(out_links_filtered)
            for dst_url in out_links_filtered:
                if dst_url in new_pr:
                    new_pr[dst_url] += d * share
        pr = new_pr

    # Map URL -> doc_id -> PR score
    url_to_doc = {v: k for k, v in doc_url_map.items()}
    return {url_to_doc[url]: score for url, score in pr.items() if url in url_to_doc}


def get_snippet(content: str, query_terms: list, length: int = 250) -> str:
    """
    Extract the most relevant snippet from document content.
    IR concept: passage retrieval for result summaries.
    Finds the window with the highest concentration of query terms.
    """
    if not content:
        return ''

    words = content.split()
    if len(words) <= 40:
        return content[:length]

    best_start = 0
    best_count = 0
    window = 40

    for i in range(len(words) - window):
        chunk = ' '.join(words[i:i + window]).lower()
        count = sum(1 for t in query_terms if t in chunk)
        if count > best_count:
            best_count = count
            best_start = i

    snippet = ' '.join(words[best_start:best_start + window])
    return snippet[:length] + ('...' if len(snippet) > length else '')
