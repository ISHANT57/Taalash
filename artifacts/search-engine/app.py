"""
app.py — Flask entry point for the IR Search Engine (PostgreSQL / NeonDB edition).

Ranking pipeline (per query):
  BM25 (field-weighted, title 3×) + TF-IDF cosine + Proximity + Phrase + Click re-rank

Routes:
  /              home
  /search        ranked results
  /crawl         BFS crawler UI
  /reindex       rebuild inverted index
  /admin         analytics dashboard
  /api/suggest   autocomplete
  /api/click     record result click
  /api/eval      P/R/F1 for one query
  /api/eval/batch MAP across full labeled dataset
  /api/relevant  mark ground-truth relevant doc
  /api/stats     engine statistics (JSON)
  /api/crawl-status crawl progress (JSON)
"""

import hashlib
import os
import re
import sys
import threading

from flask import Flask, jsonify, redirect, render_template, request, url_for

sys.path.insert(0, os.path.dirname(__file__))

from database.db import get_connection, init_db
from indexing.indexer import (
    build_index, compute_idf,
    load_index, load_doc_lengths, load_title_terms,
    get_vocabulary,
)
from query.query_processor import (
    get_click_scores, get_suggestions,
    log_click, log_query, process_query,
)
from query.ranker import get_snippet, rank, explain_rank
from evaluation.logger  import get_recent_queries, get_stats, get_top_queries, get_zero_result_queries
from evaluation.metrics import add_relevant_doc, evaluate_query, run_batch_evaluation

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'ir-search-engine-dev')

# ─────────────────────────────────────────────────────────────
# Global in-memory state
# ─────────────────────────────────────────────────────────────
_index            = {}     # {term: {doc_id: {tf, positions}}}
_idf              = {}     # {term: float}
_vocabulary       = set()
_doc_count        = 0
_doc_lengths      = {}     # {doc_id: int}        — BM25 length normalisation
_avg_doc_len      = 300.0
_doc_content_map  = {}     # {doc_id: str}         — proximity / phrase check
_title_terms_map  = {}     # {doc_id: set(str)}    — field-weighted scoring
_crawl_status     = {'running': False, 'message': ''}


def _reload_index():
    global _index, _idf, _vocabulary, _doc_count
    global _doc_lengths, _avg_doc_len, _doc_content_map, _title_terms_map

    conn = get_connection()
    c    = conn.cursor()
    c.execute('SELECT COUNT(*) AS n FROM documents')
    _doc_count = c.fetchone()['n']

    # Load content + title for proximity / phrase / field-weight scoring
    c.execute('SELECT doc_id, content, stemmed_title FROM documents')
    rows = c.fetchall()
    _doc_content_map = {r['doc_id']: r['content'] or '' for r in rows}
    _title_terms_map = {
        r['doc_id']: set((r['stemmed_title'] or '').split())
        for r in rows
    }
    conn.close()

    if _doc_count > 0:
        _index       = load_index()
        _idf         = compute_idf(_index, _doc_count)
        _vocabulary  = get_vocabulary(_index)
        _doc_lengths = load_doc_lengths()
        _avg_doc_len = (sum(_doc_lengths.values()) / len(_doc_lengths)
                        if _doc_lengths else 300.0)
        print(f"[App] Index loaded: {len(_index)} terms, {_doc_count} docs, "
              f"avg_len={_avg_doc_len:.0f} tokens.")


# ─────────────────────────────────────────────────────────────
# Seed sample IR documents (fallback for empty DB)
# ─────────────────────────────────────────────────────────────
def _seed_sample_docs():
    samples = [
        ('https://example.com/information-retrieval', 'Introduction to Information Retrieval',
         'Information retrieval is the science of searching for information in documents. '
         'The basic IR model involves queries and documents. A query is a formal statement of information needs. '
         'Documents are indexed and ranked by relevance using tf-idf weighting and cosine similarity. '
         'Modern search engines use inverted indexes for efficient retrieval.'),
        ('https://example.com/tfidf', 'TF-IDF Term Frequency Inverse Document Frequency',
         'TF-IDF is a numerical statistic reflecting how important a word is to a document. '
         'Term frequency counts occurrences. Inverse document frequency measures rarity. '
         'TF-IDF is the standard weighting scheme in the vector space model for ranked retrieval.'),
        ('https://example.com/inverted-index', 'Inverted Index Data Structure',
         'An inverted index maps each term to the posting list of documents containing it. '
         'It is the central data structure of search engine indexing. '
         'Each posting stores doc_id, term frequency, and token positions for phrase queries.'),
        ('https://example.com/pagerank', 'PageRank Link Analysis Algorithm',
         'PageRank ranks pages by counting the number and quality of inbound links. '
         'Originally designed by Larry Page and Sergey Brin for Google Search. '
         'PageRank combined with TF-IDF text scores improves ranking quality.'),
        ('https://example.com/bm25', 'BM25 Okapi Best Match Ranking',
         'BM25 is a probabilistic ranking function used by search engines. '
         'It improves over TF-IDF by saturating term frequency and normalising document length. '
         'Parameters k1 and b control saturation and normalisation respectively.'),
        ('https://example.com/web-crawler', 'Web Crawlers and Spidering',
         'A web crawler systematically browses the web for indexing purposes. '
         'Starts from seed URLs and follows links via BFS URL frontier queue. '
         'Duplicate detection via MD5 checksums avoids re-indexing identical content.'),
        ('https://example.com/precision-recall', 'Precision and Recall in Information Retrieval',
         'Precision measures the fraction of retrieved documents that are relevant. '
         'Recall measures the fraction of relevant documents that are retrieved. '
         'F1 is the harmonic mean. MAP and NDCG are standard ranked evaluation metrics.'),
        ('https://example.com/query-expansion', 'Query Expansion and Relevance Feedback',
         'Query expansion improves recall by adding synonyms and related terms. '
         'Rocchio algorithm moves query vector toward relevant documents. '
         'Spell correction improves recall for misspelled queries.'),
    ]
    conn = get_connection()
    c    = conn.cursor()
    docs_inserted = []
    for url, title, content in samples:
        checksum = hashlib.md5(content.encode()).hexdigest()
        c.execute(
            '''INSERT INTO documents (url, title, content, checksum)
               VALUES (%s, %s, %s, %s)
               ON CONFLICT (url) DO NOTHING
               RETURNING doc_id''',
            (url, title, content, checksum),
        )
        row = c.fetchone()
        if row:
            docs_inserted.append({'doc_id': row['doc_id'], 'title': title, 'content': content})
    conn.commit()
    conn.close()
    if docs_inserted:
        build_index(docs_inserted)
        _reload_index()
        print(f"[App] Seeded {len(docs_inserted)} sample IR docs.")


# ─────────────────────────────────────────────────────────────
# Background crawl
# ─────────────────────────────────────────────────────────────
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
        from evaluation.dataset import seed_judgments_to_db
        seed_judgments_to_db()
        _crawl_status = {'running': False, 'message': f'Done — {len(docs)} pages indexed.'}
        print(f"[App] Background crawl complete: {len(docs)} docs.")
    except Exception as e:
        _crawl_status = {'running': False, 'message': f'Crawl error: {e}'}
        print(f"[App] Background crawl error: {e}")


# ─────────────────────────────────────────────────────────────
# Jinja2 filters
# ─────────────────────────────────────────────────────────────
@app.template_filter('highlight')
def highlight_filter(text: str, terms: list) -> str:
    if not terms or not text:
        return text
    pattern = re.compile(
        r'\b(' + '|'.join(re.escape(t) for t in terms if t) + r')\b',
        re.IGNORECASE,
    )
    return pattern.sub(r'<mark>\1</mark>', text)


@app.template_filter('urlencode')
def urlencode_filter(s: str) -> str:
    from urllib.parse import quote_plus
    return quote_plus(s)


# ─────────────────────────────────────────────────────────────
# Startup
# ─────────────────────────────────────────────────────────────
with app.app_context():
    init_db()
    _reload_index()

    conn = get_connection()
    c    = conn.cursor()
    c.execute('SELECT COUNT(*) AS n FROM documents')
    _existing = c.fetchone()['n']
    conn.close()

    if _existing == 0:
        _seed_sample_docs()

    t = threading.Thread(target=_background_crawl, daemon=True)
    t.start()


# ─────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html', stats=get_stats(), crawl_status=_crawl_status)


@app.route('/search')
def search():
    raw_query = request.args.get('q', '').strip()
    if not raw_query:
        return redirect(url_for('index'))

    # ── Step 1: Query processing ──────────────────────────────────────────
    # Same pipeline as indexing (tokenise → stopwords → stem) + synonym
    # expansion + phrase extraction from "quoted" substrings.
    no_correct  = request.args.get('nocorrect') == '1'
    processed   = process_query(
        raw_query,
        vocabulary=_vocabulary,
        index=_index,
        correct_spelling=not no_correct,
        use_synonyms=True,
    )
    query_terms = processed['terms']

    # ── Step 2: Click scores (implicit relevance feedback) ────────────────
    # Boost docs that users previously clicked for similar queries.
    click_scores = get_click_scores(raw_query)

    # ── Step 3: BM25 + field weight + phrase + proximity + click rank ─────
    ranked = rank(
        query_terms,
        _index,
        _idf,
        top_k=20,
        doc_lengths=_doc_lengths,
        avg_doc_len=_avg_doc_len,
        raw_query=raw_query,
        doc_content_map=_doc_content_map,
        title_terms_map=_title_terms_map,
        click_scores=click_scores,
        phrase_terms=processed.get('phrases'),
        total_docs=_doc_count,
        base_query_terms=processed.get('base_terms'),
    )

    # ── Step 4: Hydrate results from DB ───────────────────────────────────
    results  = []
    doc_ids  = []
    clicked_set = set(click_scores.keys()) if click_scores else set()

    # URL patterns that indicate crawler noise (Wikipedia edit/template/action pages)
    _NOISE_URL_PATTERNS = ('/w/index.php', 'action=edit', 'action=raw',
                           'action=history', 'Template:', 'Special:')

    if ranked:
        conn = get_connection()
        c    = conn.cursor()
        seen_urls:   set = set()   # deduplicate by canonical URL
        seen_titles: set = set()   # deduplicate by normalised title (catches same-title pages)
        for doc_id, score in ranked:
            c.execute(
                'SELECT doc_id, url, title, content FROM documents WHERE doc_id = %s',
                (doc_id,),
            )
            row = c.fetchone()
            if row:
                url = row['url']
                # Skip Wikipedia meta-pages (edit, template, history, etc.)
                if any(pat in url for pat in _NOISE_URL_PATTERNS):
                    continue
                if url in seen_urls:
                    continue
                # Normalise title: lowercase, strip "- wikipedia" suffix
                import re as _re
                norm_title = _re.sub(r'\s*[-–]\s*wikipedia\s*$', '',
                                     row['title'].lower().strip())
                if norm_title in seen_titles:
                    continue
                seen_urls.add(url)
                seen_titles.add(norm_title)
                # Skip near-zero scores — zero means the coverage penalty fired
                # and no meaningful term match exists in this document
                if score <= 0.0:
                    continue
                in_title    = bool(_title_terms_map.get(doc_id, set()) & set(query_terms))
                click_boost = doc_id in clicked_set
                results.append({
                    'doc_id':      row['doc_id'],
                    'url':         row['url'],
                    'title':       row['title'],
                    'snippet':     get_snippet(row['content'], processed['base_terms']),
                    'score':       round(score, 4),
                    'in_title':    in_title,
                    'click_boost': click_boost,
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
        raw_phrases=processed.get('raw_phrases', []),
        is_phrase_mode=processed.get('is_phrase_mode', False),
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


@app.route('/import/wikipedia', methods=['POST'])
def import_wikipedia():
    """
    Bulk-import Wikipedia articles via the wikipedia API package.
    Accepts either a named topic pack or a custom list of article titles.
    No dump files or Google Drive needed — fetches live from Wikipedia.
    """
    from importer.wikipedia_import import (
        import_topic_pack, import_custom_topics, TOPIC_PACKS
    )

    pack        = request.form.get('pack', '').strip()
    custom_raw  = request.form.get('custom_topics', '').strip()
    max_arts    = int(request.form.get('max_articles', 20))

    try:
        if custom_raw:
            result = import_custom_topics(custom_raw, max_articles=max_arts)
        elif pack and pack in TOPIC_PACKS:
            result = import_topic_pack(pack, max_articles=max_arts)
        else:
            return render_template('crawl.html',
                                   error='Select a topic pack or enter custom topics.',
                                   crawl_status=_crawl_status)

        # Rebuild index with the new articles
        if result['imported'] > 0:
            build_index()
            _reload_index()

        return render_template(
            'crawl.html',
            wiki_result=result,
            crawl_status=_crawl_status,
        )

    except Exception as e:
        return render_template('crawl.html',
                               error=f'Import error: {e}',
                               crawl_status=_crawl_status)


@app.route('/reindex', methods=['POST'])
def reindex():
    build_index()
    _reload_index()
    return redirect(url_for('admin'))


@app.route('/admin')
def admin():
    return render_template(
        'admin.html',
        stats=get_stats(),
        recent=get_recent_queries(20),
        top=get_top_queries(10),
        zero=get_zero_result_queries(10),
        crawl_status=_crawl_status,
    )


# ─────────────────────────────────────────────────────────────
# API Endpoints
# ─────────────────────────────────────────────────────────────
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
        title_terms_map=_title_terms_map,
        phrase_terms=processed.get('phrases'),
        total_docs=_doc_count,
        base_query_terms=processed.get('base_terms'),
    )
    return jsonify(evaluate_query(query, [d for d, _ in ranked]))


@app.route('/api/eval/batch')
def api_eval_batch():
    """MAP across all 10 labeled test queries."""
    return jsonify(run_batch_evaluation(
        rank, _index, _idf,
        doc_lengths=_doc_lengths, avg_doc_len=_avg_doc_len,
        doc_content_map=_doc_content_map,
        title_terms_map=_title_terms_map,
        total_docs=_doc_count,
    ))


@app.route('/api/relevant', methods=['POST'])
def api_mark_relevant():
    data = request.get_json(force=True)
    add_relevant_doc(data.get('query', ''), data.get('doc_id'))
    return jsonify({'status': 'ok'})


@app.route('/visualize')
def visualize():
    return render_template('visualize.html')


@app.route('/api/query-trace')
def api_query_trace():
    """
    Full pipeline trace for a query.
    Returns tokenization steps, synonym expansions, candidate count,
    and per-signal scores for each ranked result.
    """
    import time as _time
    raw_query = request.args.get('q', '').strip()
    if not raw_query:
        return jsonify({'error': 'No query provided'}), 400

    t0        = _time.time()
    processed = process_query(
        raw_query,
        vocabulary=_vocabulary,
        index=_index,
        correct_spelling=True,
        use_synonyms=True,
    )
    t_proc = _time.time() - t0

    click_scores = get_click_scores(raw_query)

    t1 = _time.time()
    ranked, signals = explain_rank(
        processed['terms'], _index, _idf,
        top_k=10,
        doc_lengths=_doc_lengths,
        avg_doc_len=_avg_doc_len,
        doc_content_map=_doc_content_map,
        title_terms_map=_title_terms_map,
        click_scores=click_scores,
        phrase_terms=processed.get('phrases'),
        total_docs=_doc_count,
        base_query_terms=processed.get('base_terms'),
    )
    t_rank = _time.time() - t1

    # Count unique candidate docs (before ranking filters)
    candidates: set = set()
    for t in processed['terms']:
        if t in _index:
            candidates.update(_index[t].keys())

    # Hydrate top results with titles
    results = []
    if ranked:
        conn = get_connection()
        c    = conn.cursor()
        for i, (doc_id, score) in enumerate(ranked):
            if score <= 0:
                continue
            c.execute(
                'SELECT doc_id, url, title FROM documents WHERE doc_id = %s',
                (doc_id,),
            )
            row = c.fetchone()
            if row:
                results.append({
                    'rank':        i + 1,
                    'doc_id':      doc_id,
                    'title':       row['title'],
                    'url':         row['url'],
                    'final_score': round(score, 4),
                    'signals':     signals.get(doc_id, {}),
                })
        conn.close()

    return jsonify({
        'raw':           raw_query,
        'corrected':     processed.get('corrected'),
        'was_corrected': processed.get('was_corrected', False),
        'raw_tokens':    raw_query.lower().split(),
        'base_terms':    processed.get('base_terms', []),
        'expanded':      processed.get('expanded', []),
        'phrases':       processed.get('raw_phrases', []),
        'candidates':    len(candidates),
        'results':       results,
        'timing': {
            'processing_ms': round(t_proc * 1000, 1),
            'ranking_ms':    round(t_rank * 1000, 1),
        },
    })


@app.route('/api/term-info')
def api_term_info():
    """
    Inverted index lookup for a single term.
    Returns DF, IDF values, and the top-8 posting list entries.
    """
    import math as _math
    raw_term = request.args.get('term', '').strip().lower()
    if not raw_term:
        return jsonify({'error': 'No term provided'}), 400

    from indexing.preprocessing import preprocess
    from indexing.tokenizer     import tokenize

    stems = preprocess(tokenize(raw_term))
    stemmed = stems[0] if stems else raw_term

    if stemmed not in _index:
        return jsonify({
            'term':    raw_term,
            'stemmed': stemmed,
            'found':   False,
            'df':      0,
        })

    posting = _index[stemmed]
    df      = len(posting)
    N       = max(1, _doc_count)
    idf_robertson = max(1e-9, _math.log((N - df + 0.5) / (df + 0.5)))
    idf_smoothed  = _idf.get(stemmed, 0.0)

    top_doc_ids = sorted(
        posting.keys(),
        key=lambda d: posting[d]['tf'],
        reverse=True,
    )[:8]

    top_docs = []
    if top_doc_ids:
        conn = get_connection()
        c    = conn.cursor()
        for doc_id in top_doc_ids:
            c.execute(
                'SELECT doc_id, url, title FROM documents WHERE doc_id = %s',
                (doc_id,),
            )
            row = c.fetchone()
            if row:
                pos = posting[doc_id].get('positions', [])
                top_docs.append({
                    'doc_id':          doc_id,
                    'title':           row['title'],
                    'url':             row['url'],
                    'tf_norm':         round(posting[doc_id]['tf'], 5),
                    'positions_count': len(pos),
                    'first_positions': pos[:6],
                })
        conn.close()

    return jsonify({
        'term':          raw_term,
        'stemmed':       stemmed,
        'found':         True,
        'df':            df,
        'total_docs':    _doc_count,
        'pct_coverage':  round(100 * df / max(1, _doc_count), 1),
        'idf_robertson': round(idf_robertson, 4),
        'idf_smoothed':  round(idf_smoothed,  4),
        'top_docs':      top_docs,
    })


@app.route('/api/stats')
def api_stats():
    return jsonify(get_stats())


@app.route('/api/crawl-status')
def api_crawl_status():
    return jsonify(_crawl_status)


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
