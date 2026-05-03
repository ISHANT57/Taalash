"""
app.py — Flask entry point for the IR Search Engine (PostgreSQL / NeonDB edition).

Architecture:
- /           : Search home page
- /search     : BM25 + cosine + proximity + phrase ranking
- /crawl      : BFS web crawler UI
- /reindex    : Rebuild inverted index
- /admin      : Analytics dashboard
- /api/suggest: Autocomplete suggestions
- /api/click  : Record result click
- /api/eval   : Precision / Recall for a query
- /api/eval/batch : MAP across full labeled dataset
- /api/relevant: Mark ground-truth relevant doc
- /api/stats  : Engine statistics (JSON)
"""

import hashlib
import json
import os
import re
import sys
import threading

from flask import Flask, jsonify, redirect, render_template, request, url_for

sys.path.insert(0, os.path.dirname(__file__))

from database.db import get_connection, init_db
from indexing.indexer import (
    build_index, compute_idf, load_index, load_doc_lengths, get_vocabulary
)
from query.query_processor import get_suggestions, log_click, log_query, process_query
from query.ranker import get_snippet, rank
from evaluation.logger import get_recent_queries, get_stats, get_top_queries, get_zero_result_queries
from evaluation.metrics import add_relevant_doc, evaluate_query, run_batch_evaluation

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'ir-search-engine-dev')

# ─────────────────────────────────────────────
# Global in-memory state
# ─────────────────────────────────────────────
_index       = {}   # {term: {doc_id: {tf, positions}}}
_idf         = {}   # {term: float}
_vocabulary  = set()
_doc_count   = 0
_doc_lengths = {}   # {doc_id: int}  — token counts for BM25
_avg_doc_len = 300.0
_doc_content_map = {}  # {doc_id: content_str} — for proximity + phrase matching
_crawl_status = {'running': False, 'message': ''}


def _reload_index():
    global _index, _idf, _vocabulary, _doc_count, _doc_lengths, _avg_doc_len, _doc_content_map
    conn = get_connection()
    c = conn.cursor()
    c.execute('SELECT COUNT(*) AS n FROM documents')
    _doc_count = c.fetchone()['n']

    # Load content for proximity/phrase scoring
    c.execute('SELECT doc_id, content FROM documents')
    _doc_content_map = {row['doc_id']: row['content'] or '' for row in c.fetchall()}
    conn.close()

    if _doc_count > 0:
        _index       = load_index()
        _idf         = compute_idf(_index, _doc_count)
        _vocabulary  = get_vocabulary(_index)
        _doc_lengths = load_doc_lengths()
        _avg_doc_len = (sum(_doc_lengths.values()) / len(_doc_lengths)
                        if _doc_lengths else 300.0)
        print(f"[App] Index loaded: {len(_index)} terms across {_doc_count} docs, "
              f"avg_len={_avg_doc_len:.0f} tokens.")


# ─────────────────────────────────────────────
# Seed sample IR documents (fallback)
# ─────────────────────────────────────────────
def _seed_sample_docs():
    samples = [
        ('https://example.com/information-retrieval', 'Introduction to Information Retrieval',
         'Information retrieval is the science of searching for information in documents and databases. '
         'The basic IR model involves queries and documents. A query is a formal statement of information needs. '
         'Documents are indexed and ranked by relevance using techniques like the vector space model, '
         'tf-idf weighting, and cosine similarity. Boolean retrieval uses AND OR NOT operators. '
         'Probabilistic models estimate the probability of relevance. '
         'Modern search engines use inverted indexes for efficient retrieval.'),
        ('https://example.com/tfidf', 'TF-IDF: Term Frequency Inverse Document Frequency',
         'TF-IDF is a numerical statistic reflecting how important a word is to a document in a corpus. '
         'Term frequency measures how often a term occurs in a document. '
         'Inverse document frequency measures how rare a term is across all documents. '
         'The product TF times IDF gives the weight. Higher weight means the term characterises that document. '
         'TF-IDF is the standard weighting scheme in the vector space model for ranked retrieval.'),
        ('https://example.com/inverted-index', 'Inverted Index Data Structure',
         'An inverted index maps each term to the posting list of documents containing it. '
         'It is the central data structure of search engine indexing. '
         'Each posting stores doc_id, term frequency, and token positions for phrase queries. '
         'Index compression uses variable byte encoding and gamma codes to reduce disk space. '
         'Boolean AND queries intersect posting lists; OR queries merge them.'),
        ('https://example.com/pagerank', 'PageRank: Link Analysis Algorithm',
         'PageRank ranks pages by counting the number and quality of inbound links. '
         'Originally designed by Larry Page and Sergey Brin for Google Search. '
         'PR(u) = (1-d)/N + d * sum(PR(v)/out_degree(v)). Damping factor d is typically 0.85. '
         'PageRank can be combined with TF-IDF text scores for improved ranking.'),
        ('https://example.com/cosine-similarity', 'Cosine Similarity in Vector Space Model',
         'Cosine similarity measures the angle between two TF-IDF weighted document vectors. '
         'Score between 0 and 1. Documents are ranked by decreasing cosine to the query vector. '
         'The vector space model represents documents as bags of words. '
         'Handles partial matches and multi-term queries naturally.'),
        ('https://example.com/web-crawler', 'Web Crawlers and Spidering',
         'A web crawler systematically browses the web for indexing purposes. '
         'Starts from seed URLs and follows outgoing links via a BFS URL frontier queue. '
         'Politeness delays prevent overloading servers. '
         'Duplicate detection via MD5 checksums avoids re-indexing identical content.'),
        ('https://example.com/precision-recall', 'Precision and Recall in Information Retrieval',
         'Precision = relevant retrieved / total retrieved. '
         'Recall = relevant retrieved / total relevant. '
         'F1 is the harmonic mean balancing precision and recall. '
         'Precision at k measures precision among the top k results. '
         'MAP and NDCG are standard summary metrics for ranked retrieval evaluation.'),
        ('https://example.com/stemming', 'Text Processing: Stemming and Stopword Removal',
         'Stopword removal drops high-frequency low-information words like the and of. '
         'The Porter Stemmer reduces words to their root form. '
         'Tokenization splits text into terms. Case folding lowercases everything. '
         'These normalization steps ensure running runs and ran match the same index term.'),
        ('https://example.com/boolean-retrieval', 'Boolean Retrieval Model',
         'The Boolean retrieval model uses AND OR NOT to combine query terms. '
         'A document is either relevant or not—no partial matches or ranking. '
         'Still used in legal and patent search for exact control. '
         'Phrase queries require positional index information.'),
        ('https://example.com/query-expansion', 'Query Expansion and Relevance Feedback',
         'Query expansion reformulates queries to improve retrieval. '
         'Rocchio algorithm moves query vector toward relevant documents. '
         'Pseudo relevance feedback assumes top-k are relevant. '
         'Spell correction improves recall for misspelled queries. '
         'Log-based suggestions mine past queries for autocomplete.'),
    ]

    conn = get_connection()
    c = conn.cursor()
    docs_inserted = []
    for url, title, content in samples:
        checksum = hashlib.md5(content.encode()).hexdigest()
        c.execute(
            '''INSERT INTO documents (url, title, content, checksum)
               VALUES (%s, %s, %s, %s)
               ON CONFLICT (url) DO NOTHING
               RETURNING doc_id''',
            (url, title, content, checksum)
        )
        row = c.fetchone()
        if row:
            docs_inserted.append({'doc_id': row['doc_id'], 'content': content})
    conn.commit()
    conn.close()

    if docs_inserted:
        build_index(docs_inserted)
        _reload_index()
        print(f"[App] Seeded {len(docs_inserted)} sample IR docs and built index.")


# ─────────────────────────────────────────────
# Background crawl
# ─────────────────────────────────────────────
FAMOUS_SEEDS = [
    'https://en.wikipedia.org/wiki/Information_retrieval',
    'https://en.wikipedia.org/wiki/Search_engine',
    'https://en.wikipedia.org/wiki/Web_search_engine',
    'https://en.wikipedia.org/wiki/PageRank',
    'https://en.wikipedia.org/wiki/Tf%E2%80%93idf',
    'https://en.wikipedia.org/wiki/Inverted_index',
    'https://en.wikipedia.org/wiki/Web_crawler',
    'https://en.wikipedia.org/wiki/Natural_language_processing',
    'https://en.wikipedia.org/wiki/Machine_learning',
    'https://en.wikipedia.org/wiki/Artificial_intelligence',
    'https://en.wikipedia.org/wiki/Python_(programming_language)',
    'https://en.wikipedia.org/wiki/Data_science',
    'https://en.wikipedia.org/wiki/Deep_learning',
    'https://en.wikipedia.org/wiki/World_Wide_Web',
    'https://en.wikipedia.org/wiki/Google_Search',
    'https://en.wikipedia.org/wiki/Database',
    'https://en.wikipedia.org/wiki/Algorithm',
    'https://en.wikipedia.org/wiki/Computer_science',
    'https://en.wikipedia.org/wiki/Big_data',
    'https://en.wikipedia.org/wiki/Open_source',
]


def _background_crawl():
    global _crawl_status
    _crawl_status = {'running': True, 'message': 'Crawling Wikipedia corpus…'}
    try:
        from crawler.crawler import crawl as do_crawl
        docs, _ = do_crawl(FAMOUS_SEEDS, max_depth=1, max_docs=80, same_domain_only=False)
        _crawl_status['message'] = f'Crawled {len(docs)} pages. Rebuilding index…'
        build_index()
        _reload_index()
        # Seed evaluation ground-truth judgments
        from evaluation.dataset import seed_judgments_to_db
        seed_judgments_to_db()
        _crawl_status = {'running': False, 'message': f'Done — {len(docs)} pages indexed.'}
        print(f"[App] Background crawl complete: {len(docs)} docs.")
    except Exception as e:
        _crawl_status = {'running': False, 'message': f'Crawl error: {e}'}
        print(f"[App] Background crawl error: {e}")


# ─────────────────────────────────────────────
# Jinja2 filters
# ─────────────────────────────────────────────
@app.template_filter('highlight')
def highlight_filter(text: str, terms: list) -> str:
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
# Startup
# ─────────────────────────────────────────────
with app.app_context():
    init_db()
    _reload_index()

    conn = get_connection()
    c = conn.cursor()
    c.execute('SELECT COUNT(*) AS n FROM documents')
    _existing = c.fetchone()['n']
    conn.close()

    if _existing == 0:
        _seed_sample_docs()

    # Always re-crawl in background to stay fresh; seeds evaluation dataset
    t = threading.Thread(target=_background_crawl, daemon=True)
    t.start()


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.route('/')
def index():
    stats = get_stats()
    return render_template('index.html', stats=stats, crawl_status=_crawl_status)


@app.route('/search')
def search():
    raw_query = request.args.get('q', '').strip()
    if not raw_query:
        return redirect(url_for('index'))

    # ── Query processing ──────────────────────────────────────────────────
    # Same pipeline as indexing: lowercase → tokenise → stopwords → stem
    # Then optionally expand with controlled synonyms.
    processed   = process_query(raw_query, vocabulary=_vocabulary, use_synonyms=True)
    query_terms = processed['terms']

    # ── Ranking: BM25 + cosine + proximity + phrase ───────────────────────
    # All signals operate strictly on stored documents — no generation.
    ranked = rank(
        query_terms,
        _index,
        _idf,
        top_k=20,
        doc_lengths=_doc_lengths,
        avg_doc_len=_avg_doc_len,
        raw_query=raw_query,
        doc_content_map=_doc_content_map,
    )

    # ── Hydrate results from DB ───────────────────────────────────────────
    results = []
    doc_ids = []
    if ranked:
        conn = get_connection()
        c = conn.cursor()
        for doc_id, score in ranked:
            c.execute(
                'SELECT doc_id, url, title, content FROM documents WHERE doc_id = %s',
                (doc_id,)
            )
            row = c.fetchone()
            if row:
                results.append({
                    'doc_id':  row['doc_id'],
                    'url':     row['url'],
                    'title':   row['title'],
                    'snippet': get_snippet(row['content'], processed['base_terms']),
                    'score':   round(score, 4),
                })
                doc_ids.append(doc_id)
        conn.close()

    query_id     = log_query(raw_query, len(results))
    eval_metrics = evaluate_query(raw_query, doc_ids)

    return render_template(
        'results.html',
        query=raw_query,
        corrected=processed.get('corrected'),
        was_corrected=processed.get('was_corrected', False),
        results=results,
        query_id=query_id,
        eval_metrics=eval_metrics,
        query_terms=processed['base_terms'],
        expanded_terms=processed.get('expanded', []),
    )


@app.route('/crawl', methods=['GET', 'POST'])
def crawl():
    if request.method == 'GET':
        return render_template('crawl.html', crawl_status=_crawl_status)

    seed_urls_raw = request.form.get('seed_urls', '').strip()
    max_depth     = int(request.form.get('max_depth', 2))
    max_docs      = int(request.form.get('max_docs', 20))
    same_domain   = request.form.get('same_domain') == 'on'

    seed_urls = [u.strip() for u in seed_urls_raw.splitlines()
                 if u.strip().startswith('http')]
    if not seed_urls:
        return render_template('crawl.html', error='Please enter at least one valid URL.',
                               crawl_status=_crawl_status)

    from crawler.crawler import crawl as do_crawl
    documents, _ = do_crawl(seed_urls, max_depth=max_depth, max_docs=max_docs,
                             same_domain_only=same_domain)
    build_index()
    _reload_index()

    return render_template('crawl.html', success=True, doc_count=len(documents),
                           crawl_status=_crawl_status)


@app.route('/reindex', methods=['POST'])
def reindex():
    build_index()
    _reload_index()
    return redirect(url_for('admin'))


@app.route('/admin')
def admin():
    stats  = get_stats()
    recent = get_recent_queries(20)
    top    = get_top_queries(10)
    zero   = get_zero_result_queries(10)
    return render_template('admin.html', stats=stats, recent=recent, top=top, zero=zero,
                           crawl_status=_crawl_status)


# ─────────────────────────────────────────────
# API Endpoints
# ─────────────────────────────────────────────
@app.route('/api/suggest')
def api_suggest():
    return jsonify(get_suggestions(request.args.get('q', '').strip()))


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
    ranked    = rank(
        processed['terms'], _index, _idf, top_k=20,
        doc_lengths=_doc_lengths, avg_doc_len=_avg_doc_len,
        raw_query=query, doc_content_map=_doc_content_map,
    )
    doc_ids = [doc_id for doc_id, _ in ranked]
    return jsonify(evaluate_query(query, doc_ids))


@app.route('/api/eval/batch')
def api_eval_batch():
    """
    Run Mean Average Precision (MAP) evaluation over all labeled test queries.
    IR concept: MAP summarises ranking quality across a query set.
    """
    result = run_batch_evaluation(
        rank,
        _index,
        _idf,
        doc_lengths=_doc_lengths,
        avg_doc_len=_avg_doc_len,
        doc_content_map=_doc_content_map,
    )
    return jsonify(result)


@app.route('/api/relevant', methods=['POST'])
def api_mark_relevant():
    data = request.get_json(force=True)
    add_relevant_doc(data.get('query', ''), data.get('doc_id'))
    return jsonify({'status': 'ok'})


@app.route('/api/stats')
def api_stats():
    return jsonify(get_stats())


@app.route('/api/crawl-status')
def api_crawl_status():
    return jsonify(_crawl_status)


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
