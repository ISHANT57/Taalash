"""
Labeled Evaluation Dataset
IR concept: ground-truth relevance judgments for computing Precision@k, Recall, F1.

These are deterministic, human-curated judgments based on the seeded Wikipedia
documents. Each entry maps (query → list of relevant URLs).
"""

# Ground-truth dataset: query → relevant document URLs
# Judgments are based on the seeded Wikipedia corpus.
RELEVANCE_JUDGMENTS = {
    "information retrieval": [
        "https://en.wikipedia.org/wiki/Information_retrieval",
        "https://en.wikipedia.org/wiki/Web_search_engine",
        "https://en.wikipedia.org/wiki/Search_engine",
        "https://en.wikipedia.org/wiki/Tf%E2%80%93idf",
        "https://en.wikipedia.org/wiki/Inverted_index",
    ],
    "pagerank algorithm": [
        "https://en.wikipedia.org/wiki/PageRank",
        "https://en.wikipedia.org/wiki/Web_search_engine",
        "https://en.wikipedia.org/wiki/Google_Search",
        "https://en.wikipedia.org/wiki/World_Wide_Web",
    ],
    "machine learning": [
        "https://en.wikipedia.org/wiki/Machine_learning",
        "https://en.wikipedia.org/wiki/Deep_learning",
        "https://en.wikipedia.org/wiki/Artificial_intelligence",
        "https://en.wikipedia.org/wiki/Natural_language_processing",
    ],
    "web crawler": [
        "https://en.wikipedia.org/wiki/Web_crawler",
        "https://en.wikipedia.org/wiki/World_Wide_Web",
        "https://en.wikipedia.org/wiki/Web_search_engine",
    ],
    "python programming": [
        "https://en.wikipedia.org/wiki/Python_(programming_language)",
        "https://en.wikipedia.org/wiki/Computer_science",
        "https://en.wikipedia.org/wiki/Open_source",
    ],
    "natural language processing": [
        "https://en.wikipedia.org/wiki/Natural_language_processing",
        "https://en.wikipedia.org/wiki/Machine_learning",
        "https://en.wikipedia.org/wiki/Artificial_intelligence",
    ],
    "search engine": [
        "https://en.wikipedia.org/wiki/Search_engine",
        "https://en.wikipedia.org/wiki/Web_search_engine",
        "https://en.wikipedia.org/wiki/Google_Search",
        "https://en.wikipedia.org/wiki/Information_retrieval",
        "https://en.wikipedia.org/wiki/Inverted_index",
        "https://en.wikipedia.org/wiki/Web_crawler",
    ],
    "deep learning neural network": [
        "https://en.wikipedia.org/wiki/Deep_learning",
        "https://en.wikipedia.org/wiki/Machine_learning",
        "https://en.wikipedia.org/wiki/Artificial_intelligence",
    ],
    "database management": [
        "https://en.wikipedia.org/wiki/Database",
        "https://en.wikipedia.org/wiki/Big_data",
        "https://en.wikipedia.org/wiki/Data_science",
    ],
    "open source software": [
        "https://en.wikipedia.org/wiki/Open_source",
        "https://en.wikipedia.org/wiki/Python_(programming_language)",
        "https://en.wikipedia.org/wiki/Computer_science",
    ],
}


def get_relevant_urls(query: str) -> list:
    """Return list of relevant URLs for a query (empty if no judgments)."""
    return RELEVANCE_JUDGMENTS.get(query.lower().strip(), [])


def get_all_test_queries() -> list:
    """Return all queries in the labeled dataset."""
    return list(RELEVANCE_JUDGMENTS.keys())


def seed_judgments_to_db():
    """
    Write all ground-truth judgments into the relevant_docs table so
    the evaluation endpoints can compute P/R/F1.
    """
    from database.db import get_connection
    conn = get_connection()
    c = conn.cursor()

    for query, urls in RELEVANCE_JUDGMENTS.items():
        for url in urls:
            c.execute('SELECT doc_id FROM documents WHERE url = %s', (url,))
            row = c.fetchone()
            if row:
                doc_id = row['doc_id']
                # Upsert: avoid duplicates
                c.execute(
                    '''INSERT INTO relevant_docs (query, doc_id)
                       SELECT %s, %s
                       WHERE NOT EXISTS (
                           SELECT 1 FROM relevant_docs WHERE query = %s AND doc_id = %s
                       )''',
                    (query, doc_id, query, doc_id)
                )

    conn.commit()
    conn.close()
    print("[Dataset] Ground-truth judgments seeded into relevant_docs.")
