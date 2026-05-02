"""
app.py — Flask entry point for the IR Search Engine.

Architecture:
- /           : Search home page
- /search     : Query processing + ranking + results
- /crawl      : Trigger BFS crawl (GET form / POST action)
- /reindex    : Rebuild inverted index (POST)
- /admin      : Admin dashboard (stats, logs, evaluation)
- /api/suggest: Query autocomplete suggestions
- /api/click  : Record result click
- /api/eval   : Evaluate precision/recall for a query
- /api/relevant: Mark a doc as relevant (ground truth)
- /api/stats  : JSON engine stats
"""

import hashlib
import json
import math
import os
import re
import sys

from flask import Flask, jsonify, redirect, render_template, request, url_for

sys.path.insert(0, os.path.dirname(__file__))

from database.db import get_connection, init_db
from indexing.indexer import build_index, compute_idf, load_index, get_vocabulary
from query.query_processor import get_suggestions, log_click, log_query, process_query
from query.ranker import get_snippet, rank
from evaluation.logger import get_recent_queries, get_stats, get_top_queries, get_zero_result_queries
from evaluation.metrics import add_relevant_doc, evaluate_query

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'ir-search-engine-dev')

# ─────────────────────────────────────────────
# Global in-memory state (rebuilt on startup)
# ─────────────────────────────────────────────
_index = {}
_idf = {}
_vocabulary = set()
_doc_count = 0


def _reload_index():
    global _index, _idf, _vocabulary, _doc_count
    conn = get_connection()
    c = conn.cursor()
    c.execute('SELECT COUNT(*) as n FROM documents')
    _doc_count = c.fetchone()['n']
    conn.close()

    if _doc_count > 0:
        _index = load_index()
        _idf = compute_idf(_index, _doc_count)
        _vocabulary = get_vocabulary(_index)
        print(f"[App] Index loaded: {len(_index)} terms, {_doc_count} docs.")


def _seed_sample_docs():
    """
    Insert sample IR/CS documents so the engine works immediately
    without needing to crawl the web.
    """
    samples = [
        {
            'url': 'https://example.com/information-retrieval',
            'title': 'Introduction to Information Retrieval',
            'content': (
                'Information retrieval is the science of searching for information in documents, '
                'searching for documents themselves, and also searching for metadata that describe data, '
                'and for databases of texts images or sounds. IR is used to obtain information systems '
                'such as search engines. The basic model of information retrieval involves queries and documents. '
                'A query is a formal statement of information needs. Documents are indexed and ranked by relevance. '
                'Key techniques include the vector space model tf-idf weighting and cosine similarity. '
                'Boolean retrieval model uses boolean logic to match documents. '
                'Probabilistic models estimate the probability of relevance. '
                'Modern search engines use inverted indexes for efficient retrieval.'
            ),
        },
        {
            'url': 'https://example.com/tfidf',
            'title': 'TF-IDF: Term Frequency Inverse Document Frequency',
            'content': (
                'TF-IDF stands for term frequency inverse document frequency. '
                'It is a numerical statistic that reflects how important a word is to a document '
                'in a collection or corpus. TF-IDF is often used as a weighting factor in searches '
                'of information retrieval and text mining. The tf-idf value increases proportionally '
                'to the number of times a word appears in the document and is offset by the number '
                'of documents in the corpus that contain the word. '
                'Term frequency measures how often a term occurs in a document. '
                'Inverse document frequency measures how rare a term is across all documents. '
                'The product of TF and IDF gives the TF-IDF weight. '
                'Higher TF-IDF weight means the term is characteristic of that document.'
            ),
        },
        {
            'url': 'https://example.com/inverted-index',
            'title': 'Inverted Index Data Structure',
            'content': (
                'An inverted index is a data structure used to create full-text search. '
                'Given a set of text files an inverted index is a mapping from content '
                'such as words or numbers to its locations in the database file or in a document '
                'or a set of documents. The purpose of an inverted index is to allow fast full-text searches '
                'at a cost of increased processing when a document is added to the database. '
                'The inverted index data structure is a central component of a typical search engine indexing algorithm. '
                'A posting list maps each term to the set of documents containing that term. '
                'Each posting may include term frequency and positional information for phrase queries. '
                'Index compression techniques include variable byte encoding and gamma codes.'
            ),
        },
        {
            'url': 'https://example.com/pagerank',
            'title': 'PageRank: Link Analysis Algorithm',
            'content': (
                'PageRank is a link analysis algorithm used by Google Search to rank websites in their search engine results. '
                'PageRank works by counting the number and quality of links to a page to determine a rough estimate of '
                'how important the website is. The underlying assumption is that more important websites are likely to '
                'receive more links from other websites. It was originally designed by Larry Page and Sergey Brin. '
                'The PageRank algorithm outputs a probability distribution used to represent the likelihood '
                'that a person randomly clicking on links will arrive at any particular page. '
                'Damping factor d is typically set to 0.85. '
                'PageRank can be combined with text relevance scores for better ranking.'
            ),
        },
        {
            'url': 'https://example.com/cosine-similarity',
            'title': 'Cosine Similarity in Vector Space Model',
            'content': (
                'Cosine similarity is a metric used to measure the similarity between two documents '
                'regardless of their size. Mathematically it measures the cosine of the angle between '
                'two vectors projected in a multi-dimensional space. '
                'In information retrieval documents and queries are represented as vectors in a high-dimensional '
                'term space. The vector space model represents each document as a bag of words weighted by TF-IDF. '
                'Cosine similarity between a query vector and a document vector gives a score between 0 and 1. '
                'A score of 1 means the vectors are identical in direction. '
                'Documents are ranked by decreasing cosine similarity to the query. '
                'This approach handles partial matches and multi-term queries naturally.'
            ),
        },
        {
            'url': 'https://example.com/web-crawler',
            'title': 'Web Crawlers and Spidering',
            'content': (
                'A web crawler is an Internet bot that systematically browses the World Wide Web '
                'typically for the purpose of web indexing. Web search engines and some other sites '
                'use web crawling or spidering software to update their web content or indices of others sites web content. '
                'A crawler starts with a list of URLs to visit called seeds. '
                'As the crawler visits these URLs it identifies all the hyperlinks in the page and adds them to the list of URLs to visit. '
                'URLs are organized in a queue called the URL frontier. '
                'BFS crawling explores pages level by level. DFS crawling goes deep first. '
                'Politeness policies prevent overloading web servers. '
                'Duplicate detection using checksums prevents re-indexing the same content.'
            ),
        },
        {
            'url': 'https://example.com/precision-recall',
            'title': 'Precision and Recall in Information Retrieval',
            'content': (
                'Precision and recall are the two most important metrics for evaluating information retrieval systems. '
                'Precision is the fraction of retrieved documents that are relevant. '
                'Recall is the fraction of relevant documents that are retrieved. '
                'There is usually a trade-off between precision and recall. '
                'Increasing recall typically decreases precision. '
                'The F1 score is the harmonic mean of precision and recall. '
                'Precision at k measures precision among only the top k results. '
                'Mean average precision MAP is a common summary metric for ranked retrieval. '
                'NDCG Normalized Discounted Cumulative Gain accounts for the graded relevance of results. '
                'A relevance judgment specifies which documents are truly relevant for a query.'
            ),
        },
        {
            'url': 'https://example.com/stemming-stopwords',
            'title': 'Text Processing: Stemming and Stopword Removal',
            'content': (
                'Text preprocessing is a crucial step in information retrieval and natural language processing. '
                'Stopword removal eliminates common words like the a and that carry little meaning. '
                'Stemming reduces words to their base or root form. '
                'The Porter Stemmer is the most widely used stemming algorithm for English. '
                'Lemmatization is similar to stemming but uses vocabulary and morphological analysis. '
                'Case folding converts all characters to lowercase. '
                'Tokenization splits text into individual terms or tokens. '
                'N-grams are contiguous sequences of n tokens used in language models. '
                'These text normalization steps ensure that running runs and ran all match the same index term.'
            ),
        },
        {
            'url': 'https://example.com/boolean-retrieval',
            'title': 'Boolean Retrieval Model',
            'content': (
                'The Boolean retrieval model is the simplest model in information retrieval. '
                'Queries are Boolean expressions combining terms with AND OR NOT operators. '
                'A document is either relevant or not relevant there are no partial matches. '
                'Boolean search is exact no ranking just yes or no. '
                'Extended Boolean models allow partial matching and ranking. '
                'The inverted index supports Boolean queries efficiently. '
                'An AND query intersects posting lists. An OR query merges them. NOT excludes a list. '
                'Despite its simplicity Boolean retrieval is still used in legal and patent search. '
                'Phrase queries require positional information in the index.'
            ),
        },
        {
            'url': 'https://example.com/query-expansion',
            'title': 'Query Expansion and Relevance Feedback',
            'content': (
                'Query expansion is the process of reformulating a seed query to improve retrieval performance. '
                'Relevance feedback incorporates user judgments to improve results. '
                'In the Rocchio algorithm the query vector is moved toward relevant documents and away from non-relevant ones. '
                'Pseudo relevance feedback assumes the top k results are relevant. '
                'Query expansion using WordNet adds synonyms to broaden recall. '
                'Spell correction suggests alternative query terms when no results are found. '
                'Query suggestions based on past logs help users formulate better queries. '
                'Log-based query expansion mines search logs for related queries. '
                'Automatic query expansion can improve recall but may hurt precision.'
            ),
        },
    ]

    conn = get_connection()
    c = conn.cursor()
    docs_inserted = []
    for s in samples:
        checksum = hashlib.md5(s['content'].encode()).hexdigest()
        c.execute(
            'INSERT OR IGNORE INTO documents (url, title, content, checksum) VALUES (?,?,?,?)',
            (s['url'], s['title'], s['content'], checksum)
        )
        if c.lastrowid:
            docs_inserted.append({'doc_id': c.lastrowid, 'content': s['content']})
    conn.commit()
    conn.close()

    if docs_inserted:
        build_index(docs_inserted)
        _reload_index()
        print(f"[App] Seeded {len(docs_inserted)} sample IR documents and built index.")


# ─────────────────────────────────────────────
# Jinja2 custom filter: highlight query terms
# ─────────────────────────────────────────────
@app.template_filter('highlight')
def highlight_filter(text: str, terms: list) -> str:
    """Wrap occurrences of query terms in <mark> tags for display."""
    if not terms or not text:
        return text
    pattern = re.compile(
        r'\b(' + '|'.join(re.escape(t) for t in terms if t) + r')\b',
        re.IGNORECASE
    )
    return pattern.sub(r'<mark>\1</mark>', text)


@app.template_filter('urlencode')
def urlencode_filter(s: str) -> str:
    from urllib.parse import quote_plus
    return quote_plus(s)


# ─────────────────────────────────────────────
# Initialize on startup
# ─────────────────────────────────────────────
with app.app_context():
    init_db()
    _reload_index()

    conn = get_connection()
    c = conn.cursor()
    c.execute('SELECT COUNT(*) as n FROM documents')
    count = c.fetchone()['n']
    conn.close()

    if count == 0:
        _seed_sample_docs()


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.route('/')
def index():
    stats = get_stats()
    return render_template('index.html', stats=stats)


@app.route('/search')
def search():
    raw_query = request.args.get('q', '').strip()
    if not raw_query:
        return redirect(url_for('index'))

    # Query transformation (tokenize + stopwords + stem)
    processed = process_query(raw_query, vocabulary=_vocabulary)
    query_terms = processed['terms']

    # Retrieve and rank via TF-IDF cosine similarity
    ranked = rank(query_terms, _index, _idf, top_k=20)

    # Fetch document metadata from DB
    results = []
    doc_ids = []
    if ranked:
        conn = get_connection()
        c = conn.cursor()
        for doc_id, score in ranked:
            c.execute('SELECT doc_id, url, title, content FROM documents WHERE doc_id = ?', (doc_id,))
            row = c.fetchone()
            if row:
                snippet = get_snippet(row['content'], query_terms)
                results.append({
                    'doc_id': row['doc_id'],
                    'url': row['url'],
                    'title': row['title'],
                    'snippet': snippet,
                    'score': round(score, 4),
                })
                doc_ids.append(doc_id)
        conn.close()

    # Log query
    query_id = log_query(raw_query, len(results))

    # Compute evaluation metrics (if ground truth exists)
    eval_metrics = evaluate_query(raw_query, doc_ids)

    return render_template(
        'results.html',
        query=raw_query,
        corrected=processed.get('corrected'),
        was_corrected=processed.get('was_corrected', False),
        results=results,
        query_id=query_id,
        eval_metrics=eval_metrics,
        query_terms=query_terms,
    )


@app.route('/crawl', methods=['GET', 'POST'])
def crawl():
    if request.method == 'GET':
        return render_template('crawl.html')

    seed_urls_raw = request.form.get('seed_urls', '').strip()
    max_depth = int(request.form.get('max_depth', 2))
    max_docs = int(request.form.get('max_docs', 20))
    same_domain = request.form.get('same_domain') == 'on'

    seed_urls = [u.strip() for u in seed_urls_raw.splitlines() if u.strip().startswith('http')]
    if not seed_urls:
        return render_template('crawl.html', error='Please enter at least one valid URL (starting with http/https).')

    from crawler.crawler import crawl as do_crawl
    documents, _ = do_crawl(seed_urls, max_depth=max_depth, max_docs=max_docs,
                             same_domain_only=same_domain)

    build_index()
    _reload_index()

    return render_template('crawl.html', success=True, doc_count=len(documents))


@app.route('/reindex', methods=['POST'])
def reindex():
    build_index()
    _reload_index()
    return redirect(url_for('admin'))


@app.route('/admin')
def admin():
    stats = get_stats()
    recent = get_recent_queries(20)
    top = get_top_queries(10)
    zero = get_zero_result_queries(10)
    return render_template('admin.html', stats=stats, recent=recent, top=top, zero=zero)


# ─────────────────────────────────────────────
# API Endpoints
# ─────────────────────────────────────────────

@app.route('/api/suggest')
def api_suggest():
    partial = request.args.get('q', '').strip()
    return jsonify(get_suggestions(partial))


@app.route('/api/click', methods=['POST'])
def api_click():
    data = request.get_json(force=True)
    log_click(data.get('query_id'), data.get('doc_id'))
    return jsonify({'status': 'ok'})


@app.route('/api/eval')
def api_eval():
    query = request.args.get('q', '').strip()
    if not query:
        return jsonify({'error': 'No query provided'}), 400
    processed = process_query(query, vocabulary=_vocabulary)
    ranked = rank(processed['terms'], _index, _idf, top_k=20)
    doc_ids = [doc_id for doc_id, _ in ranked]
    return jsonify(evaluate_query(query, doc_ids))


@app.route('/api/relevant', methods=['POST'])
def api_mark_relevant():
    data = request.get_json(force=True)
    add_relevant_doc(data.get('query', ''), data.get('doc_id'))
    return jsonify({'status': 'ok'})


@app.route('/api/stats')
def api_stats():
    return jsonify(get_stats())


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
