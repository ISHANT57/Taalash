"""
Wikipedia Bulk Importer
Uses the wikipedia Python package (API-based) to fetch article text directly.
No dump files, no Google Drive, no Colab — works instantly from Replit.

IR concept: corpus expansion — the more documents indexed, the better the
            ranker can discriminate between relevant and irrelevant results.
"""

import hashlib
import time

import wikipedia

from database.db import get_connection

# Throttle API calls to be polite to Wikipedia servers
REQUEST_DELAY = 0.3   # seconds between requests

# Predefined topic packs the user can choose from
TOPIC_PACKS = {
    'information_retrieval': [
        'Information retrieval', 'Search engine', 'Web search engine',
        'Inverted index', 'TF-IDF', 'BM25', 'PageRank', 'Web crawler',
        'Query expansion', 'Relevance feedback', 'Precision and recall',
        'Okapi BM25', 'Vector space model', 'Latent semantic analysis',
        'Document retrieval', 'Full-text search', 'Boolean search',
        'Spell checker', 'Autocomplete', 'Search engine optimization',
    ],
    'machine_learning': [
        'Machine learning', 'Deep learning', 'Neural network',
        'Natural language processing', 'Artificial intelligence',
        'Supervised learning', 'Unsupervised learning', 'Reinforcement learning',
        'Convolutional neural network', 'Transformer (machine learning)',
        'BERT (language model)', 'GPT (language model)', 'Random forest',
        'Support vector machine', 'Gradient boosting', 'Logistic regression',
        'Overfitting', 'Backpropagation', 'Word2vec', 'Attention mechanism',
    ],
    'computer_science': [
        'Computer science', 'Algorithm', 'Data structure', 'Database',
        'Operating system', 'Computer network', 'Python (programming language)',
        'Object-oriented programming', 'Compiler', 'Big data',
        'Cloud computing', 'Distributed computing', 'Hash table',
        'Binary tree', 'Graph theory', 'Sorting algorithm',
        'Time complexity', 'Data science', 'Open source', 'Linux',
    ],
    'science': [
        'Physics', 'Chemistry', 'Biology', 'Mathematics', 'Statistics',
        'Quantum mechanics', 'Theory of relativity', 'Evolution',
        'DNA', 'Climate change', 'Renewable energy', 'Neuroscience',
        'Genetics', 'Astronomy', 'Black hole', 'Periodic table',
        'Thermodynamics', 'Electromagnetism', 'Organic chemistry', 'Ecology',
    ],
    'history': [
        'World War II', 'World War I', 'French Revolution', 'Industrial Revolution',
        'Cold War', 'Roman Empire', 'Ancient Egypt', 'Renaissance',
        'Age of Enlightenment', 'British Empire', 'American Revolution',
        'Russian Revolution', 'Ottoman Empire', 'Mongol Empire',
        'History of the Internet', 'Space Race', 'Vietnam War',
        'Civil rights movement', 'Colonialism', 'History of China',
    ],
}


def _md5(text: str) -> str:
    return hashlib.md5(text.encode('utf-8')).hexdigest()


def _retry(fn, *args, tries: int = 4, base_delay: float = 1.5, **kwargs):
    """
    Retry a Wikipedia API call with exponential backoff.

    Under bulk load Wikipedia rate-limits by returning a non-JSON error page,
    which surfaces inside the `wikipedia` package as a JSONDecodeError. Without
    a retry the article is silently dropped. DisambiguationError / PageError are
    re-raised immediately (they are meaningful, not transient).
    """
    last_err = None
    for i in range(tries):
        try:
            return fn(*args, **kwargs)
        except (wikipedia.exceptions.DisambiguationError,
                wikipedia.exceptions.PageError):
            raise
        except Exception as e:          # transient (rate-limit / network)
            last_err = e
            time.sleep(base_delay * (i + 1))
    if last_err:
        raise last_err


def import_topic_pack(pack_name: str, max_articles: int = 20) -> dict:
    """
    Fetch Wikipedia articles for a predefined topic pack and store to NeonDB.

    Returns summary dict: {imported, skipped_duplicate, skipped_error, articles}
    """
    topics = TOPIC_PACKS.get(pack_name, [])[:max_articles]
    return _import_articles(topics)


def import_custom_topics(topics_raw: str, max_articles: int = 30) -> dict:
    """
    Fetch Wikipedia articles for a user-supplied newline-separated topic list.
    """
    topics = [t.strip() for t in topics_raw.splitlines() if t.strip()][:max_articles]
    return _import_articles(topics)


def _import_articles(topics: list) -> dict:
    """
    Core import loop — fetch each topic from Wikipedia API and upsert to DB.
    """
    wikipedia.set_lang('en')

    conn = get_connection()
    c    = conn.cursor()

    imported   = 0
    duplicates = 0
    errors     = 0
    imported_titles = []

    for topic in topics:
        try:
            # Step 1: search for the canonical Wikipedia title first.
            # This handles slight variations ("World war 2" → "World War II"),
            # missing articles, and disambiguation far more robustly than a
            # direct page() call with an exact title requirement.
            search_results = _retry(wikipedia.search, topic, results=3)
            if not search_results:
                print(f'[WikiImport] No results for: {topic}')
                errors += 1
                time.sleep(REQUEST_DELAY)
                continue

            # Try each search result until one loads cleanly (with retry on
            # transient rate-limit errors so articles are not silently dropped).
            page = None
            for candidate in search_results:
                try:
                    page = _retry(wikipedia.page, candidate,
                                  auto_suggest=False, redirect=True)
                    break
                except wikipedia.exceptions.DisambiguationError as de:
                    try:
                        page = _retry(wikipedia.page, de.options[0],
                                      auto_suggest=False)
                        break
                    except Exception:
                        continue
                except Exception:
                    continue

            if page is None:
                print(f'[WikiImport] Could not load any result for: {topic}')
                errors += 1
                time.sleep(REQUEST_DELAY)
                continue

            url      = page.url
            title    = page.title
            content  = page.content          # plain text, no markup
            checksum = _md5(content)

            # Skip duplicates (same URL or identical content already indexed)
            c.execute('SELECT doc_id FROM documents WHERE url = %s OR checksum = %s',
                      (url, checksum))
            if c.fetchone():
                duplicates += 1
                time.sleep(REQUEST_DELAY)
                continue

            # Truncate very long articles — 15,000 chars gives ~3,000 tokens
            content_stored = content[:15000]

            c.execute(
                '''INSERT INTO documents (url, title, content, checksum)
                   VALUES (%s, %s, %s, %s)
                   ON CONFLICT (url) DO NOTHING
                   RETURNING doc_id''',
                (url, title, content_stored, checksum),
            )
            row = c.fetchone()
            if row:
                conn.commit()
                imported += 1
                imported_titles.append(title)
                print(f'[WikiImport] + {title}')
            else:
                duplicates += 1

        except Exception as ex:
            print(f'[WikiImport] Error on "{topic}": {ex}')
            errors += 1

        time.sleep(REQUEST_DELAY)

    conn.close()

    return {
        'imported':   imported,
        'duplicates': duplicates,
        'errors':     errors,
        'titles':     imported_titles,
    }
