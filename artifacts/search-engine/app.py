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

from flask import Flask, jsonify, redirect, render_template, request, send_from_directory, url_for

sys.path.insert(0, os.path.dirname(__file__))

from database.db import get_connection, init_db
from indexing.indexer import build_index, index_new_documents, compute_idf
from query.retrieval import (
    fetch_postings, fetch_doc_meta, fetch_contents,
    term_doc_freqs, corpus_stats, load_vocabulary, doc_terms,
)
from query.query_processor import (
    get_click_scores, get_suggestions,
    log_click, log_query, process_query,
)
from query.ranker import get_snippet, rank, explain_rank
from evaluation.logger  import (get_recent_queries, get_query_history, get_stats,
                                get_top_queries, get_zero_result_queries)
from evaluation.metrics import (add_relevant_doc, evaluate_query, run_batch_evaluation,
                                precision_recall_curve)

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'ir-search-engine-dev')

# ─────────────────────────────────────────────────────────────
# Lightweight, memory-safe state
# ─────────────────────────────────────────────────────────────
# We no longer keep the whole inverted index or every document's text resident
# in RAM (that OOMs a 512 MB instance). Only tiny corpus-wide stats + the
# spell-check vocabulary are cached; per-query data is fetched from PostgreSQL
# on demand via query.retrieval (see _retrieve()).
_doc_count        = 0
_avg_doc_len      = 300.0
_vocabulary       = None    # lazily loaded set of indexed (stemmed) terms
_crawl_status     = {'running': False, 'message': ''}

# Cap on candidate docs whose full text we pull for proximity scoring, per query.
_PROXIMITY_CAP    = 1500


def _refresh_stats():
    """Reload only the cheap corpus-wide numbers. Called after any indexing."""
    global _doc_count, _avg_doc_len, _vocabulary
    _doc_count, _avg_doc_len = corpus_stats()
    _vocabulary = None        # force lazy reload of the vocabulary on next use
    print(f"[App] Stats refreshed: {_doc_count} docs, avg_len={_avg_doc_len:.0f} tokens.")


def _get_vocab() -> set:
    """Lazily load + cache the spell-correct vocabulary (set of stemmed terms)."""
    global _vocabulary
    if _vocabulary is None:
        _vocabulary = load_vocabulary()
    return _vocabulary


def _retrieve(processed: dict) -> dict:
    """
    Fetch ONLY what this query needs from PostgreSQL: postings for the query's
    terms, plus doc_length / stemmed_title (and, for multi-term queries, full
    content) for the candidate documents. Returns a context dict shaped like the
    keyword arguments the ranker expects. This replaces the old always-resident
    in-memory index and is what keeps the process inside 512 MB.
    """
    ctx = {'index': {}, 'idf': {}, 'doc_lengths': {}, 'title_terms': {}, 'content_map': {}}
    query_terms = processed.get('terms') or []
    if not query_terms:
        return ctx

    # Every term we might touch = query terms + tokens inside quoted phrases
    all_terms = set(query_terms)
    for phrase in processed.get('phrases') or []:
        all_terms.update(phrase)

    mini_index = fetch_postings(all_terms)
    if not mini_index:
        return ctx
    ctx['index'] = mini_index
    ctx['idf']   = compute_idf(mini_index, _doc_count)

    # Candidate docs = union of the query terms' posting lists
    candidates: set = set()
    for term in query_terms:
        if term in mini_index:
            candidates.update(mini_index[term].keys())

    if candidates:
        doc_lengths, title_terms = fetch_doc_meta(candidates)
        ctx['doc_lengths'] = doc_lengths
        ctx['title_terms'] = title_terms
        # Proximity needs full text, but only for multi-term queries and only
        # when the candidate set is small enough to stay memory-safe.
        if len(query_terms) > 1 and len(candidates) <= _PROXIMITY_CAP:
            ctx['content_map'] = fetch_contents(candidates)
    return ctx


def _rank_processed(processed: dict, raw_query: str, top_k: int = 20,
                    weights=None, click_scores=None):
    """Retrieve + rank an already-processed query. Returns (ranked, ctx)."""
    ctx = _retrieve(processed)
    if not ctx['index']:
        return [], ctx
    kwargs = dict(
        top_k=top_k,
        doc_lengths=ctx['doc_lengths'],
        avg_doc_len=_avg_doc_len,
        raw_query=raw_query,
        doc_content_map=ctx['content_map'],
        title_terms_map=ctx['title_terms'],
        click_scores=click_scores,
        phrase_terms=processed.get('phrases'),
        total_docs=_doc_count,
        base_query_terms=processed.get('base_terms'),
        entity_expansions=processed.get('entity_expansions', []),
    )
    if weights is not None:
        kwargs['weights'] = weights
    ranked = rank(processed['terms'], ctx['index'], ctx['idf'], **kwargs)
    return ranked, ctx


def _explain_processed(processed: dict, raw_query: str, top_k: int = 10,
                       click_scores=None):
    """Like _rank_processed but returns (ranked, signals, ctx) via explain_rank."""
    ctx = _retrieve(processed)
    if not ctx['index']:
        return [], {}, ctx
    ranked, signals = explain_rank(
        processed['terms'], ctx['index'], ctx['idf'],
        top_k=top_k,
        doc_lengths=ctx['doc_lengths'],
        avg_doc_len=_avg_doc_len,
        doc_content_map=ctx['content_map'],
        title_terms_map=ctx['title_terms'],
        click_scores=click_scores,
        phrase_terms=processed.get('phrases'),
        total_docs=_doc_count,
        base_query_terms=processed.get('base_terms'),
        entity_expansions=processed.get('entity_expansions', []),
    )
    return ranked, signals, ctx


def _index_incremental() -> int:
    """
    Index only newly-added (unindexed) documents. `index_new_documents()`
    persists the new postings + per-doc metadata to PostgreSQL; we then refresh
    only the cheap corpus stats (there is no in-memory index to merge any more).
    Returns the number of documents newly indexed.
    """
    result = index_new_documents()
    _refresh_stats()
    print(f"[App] Incremental index: +{result['count']} docs, now {_doc_count} docs.")
    return result['count']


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
        _refresh_stats()
        print(f"[App] Seeded {len(docs_inserted)} sample IR docs.")


# ─────────────────────────────────────────────────────────────
# Background crawl
# ─────────────────────────────────────────────────────────────
RANK_PRESETS = {
    'balanced': {
        'name': 'Balanced (Default)',
        'weights': (0.50, 0.15, 0.25, 0.10),
        'desc': 'BM25 0.50 · Cosine 0.15 · Title 0.25 · Phrase 0.10',
        'color': '#4285f4',
    },
    'bm25': {
        'name': 'BM25-Heavy',
        'weights': (0.75, 0.05, 0.15, 0.05),
        'desc': 'BM25 0.75 · Cosine 0.05 · Title 0.15 · Phrase 0.05',
        'color': '#34a853',
    },
    'title': {
        'name': 'Title-Heavy',
        'weights': (0.25, 0.10, 0.55, 0.10),
        'desc': 'BM25 0.25 · Cosine 0.10 · Title 0.55 · Phrase 0.10',
        'color': '#fbbc05',
    },
    'cosine': {
        'name': 'Vector Space',
        'weights': (0.25, 0.55, 0.15, 0.05),
        'desc': 'BM25 0.25 · Cosine 0.55 · Title 0.15 · Phrase 0.05',
        'color': '#ea4335',
    },
    'phrase': {
        'name': 'Phrase-Focused',
        'weights': (0.40, 0.10, 0.20, 0.30),
        'desc': 'BM25 0.40 · Cosine 0.10 · Title 0.20 · Phrase 0.30',
        'color': '#9c27b0',
    },
}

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
        _crawl_status['message'] = f'Crawled {len(docs)} pages. Indexing new docs…'
        # Incremental: index only the newly crawled pages. Avoids the full
        # `DELETE FROM inverted_index` + rebuild that used to wipe the DB index
        # on every startup (leaving it empty if the rebuild was interrupted).
        _index_incremental()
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

    conn = get_connection()
    c    = conn.cursor()
    c.execute('SELECT COUNT(*) AS n FROM documents')
    _existing = c.fetchone()['n']
    conn.close()

    if _existing == 0:
        # Empty DB: seed a few docs and kick off a one-time starter crawl.
        _seed_sample_docs()
        t = threading.Thread(target=_background_crawl, daemon=True)
        t.start()
    # If docs already exist (e.g. a populated Neon DB in production), skip the
    # auto-crawl so restarts stay fast and memory-light.

    _refresh_stats()


# ─────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────
@app.route('/favicon.ico')
def favicon():
    return send_from_directory(app.static_folder, 'favicon.svg', mimetype='image/svg+xml')

@app.route('/')
def index():
    return render_template('index.html', stats=get_stats(), crawl_status=_crawl_status)


def _get_related_queries(current_query: str, limit: int = 6) -> list:
    """
    Return popular past queries to suggest on the no-results page.
    Prefers queries that share a token with the current query.
    Falls back to a curated list of index-friendly IR/ML queries.
    """
    _FALLBACK = [
        'machine learning', 'information retrieval', 'inverted index',
        'pagerank algorithm', 'natural language processing', 'neural network',
        'deep learning', 'tf-idf', 'web crawler', 'search engine',
    ]
    try:
        conn = get_connection()
        c    = conn.cursor()
        c.execute(
            '''SELECT query, COUNT(*) AS cnt
               FROM query_log
               WHERE result_count > 0
                 AND LOWER(query) != LOWER(%s)
               GROUP BY query
               ORDER BY cnt DESC, MAX(created_at) DESC
               LIMIT 40''',
            (current_query,),
        )
        rows = c.fetchall()
        conn.close()
        if not rows:
            return _FALLBACK[:limit]
        cur_words = set(current_query.lower().split())
        scored = sorted(
            rows,
            key=lambda r: (
                len(cur_words & set(r['query'].lower().split())),
                r['cnt'],
            ),
            reverse=True,
        )
        return [r['query'] for r in scored[:limit]]
    except Exception:
        return _FALLBACK[:limit]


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
        vocabulary=_get_vocab(),
        df_lookup=term_doc_freqs,
        correct_spelling=not no_correct,
        use_synonyms=True,
    )
    query_terms = processed['terms']

    # ── Step 2: Click scores (implicit relevance feedback) ────────────────
    # Boost docs that users previously clicked for similar queries.
    click_scores = get_click_scores(raw_query)

    # ── Step 3: BM25 + field weight + phrase + proximity + click rank ─────
    ranked, _ctx = _rank_processed(
        processed, raw_query, top_k=20, click_scores=click_scores,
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
                in_title    = bool(_ctx['title_terms'].get(doc_id, set()) & set(query_terms))
                click_boost = doc_id in clicked_set
                results.append({
                    'doc_id':      row['doc_id'],
                    'url':         row['url'],
                    'title':       row['title'],
                    'snippet':     get_snippet(row['content'], processed['base_terms'] or processed.get('terms', [])),
                    'score':       round(score, 4),
                    'in_title':    in_title,
                    'click_boost': click_boost,
                })
                doc_ids.append(doc_id)
        conn.close()

    query_id     = log_query(raw_query, len(results))
    eval_metrics = evaluate_query(raw_query, doc_ids)

    # Only fetch related queries when nothing was found (avoid extra DB hit normally)
    related_queries = _get_related_queries(raw_query) if not results else []

    return render_template(
        'results.html',
        query=raw_query,
        corrected=processed.get('corrected'),
        was_corrected=processed.get('was_corrected', False),
        was_auto_phrased=processed.get('was_auto_phrased', False),
        auto_phrased=processed.get('auto_phrased', raw_query),
        results=results,
        query_id=query_id,
        eval_metrics=eval_metrics,
        query_terms=processed['base_terms'],
        all_terms=processed.get('terms', []),
        expanded_terms=processed.get('expanded', []),
        raw_phrases=processed.get('raw_phrases', []),
        is_phrase_mode=processed.get('is_phrase_mode', False),
        related_queries=related_queries,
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
    _index_incremental()   # index only the newly crawled docs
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

        # Index only the newly imported articles (incremental — no full rebuild)
        if result['imported'] > 0:
            _index_incremental()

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
    """Full rebuild — re-tokenises the entire corpus. Use after edits/deletes."""
    build_index()
    _refresh_stats()
    return redirect(url_for('admin'))


@app.route('/reindex/new', methods=['POST'])
def reindex_new():
    """
    Incremental index — indexes only documents added since the last index
    (doc_length IS NULL). Fast; use this after crawls / bulk ingests.
    Returns JSON so scripts can call it: {"indexed": N, "documents": total}.
    """
    count = _index_incremental()
    return jsonify({'indexed': count, 'documents': _doc_count})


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
@app.route('/docs')
def docs():
    import math as _math
    page          = max(1, int(request.args.get('page', 1)))
    per_page      = 20
    domain_filter = request.args.get('domain', '').strip()
    sort_by       = request.args.get('sort', 'date')

    conn = get_connection()
    c    = conn.cursor()

    where  = 'WHERE url LIKE %s' if domain_filter else ''
    params = [f'%{domain_filter}%'] if domain_filter else []

    c.execute(f'SELECT COUNT(*) AS n FROM documents {where}', params)
    total = c.fetchone()['n']

    order = {
        'title':  'title ASC',
        'length': 'length(content) DESC',
        'date':   'doc_id DESC',
    }.get(sort_by, 'doc_id DESC')

    offset = (page - 1) * per_page
    c.execute(f'''
        SELECT doc_id, url, title,
               length(content)                                    AS char_count,
               COALESCE(array_length(string_to_array(TRIM(content), ' '), 1), 0) AS word_count
        FROM   documents {where}
        ORDER  BY {order}
        LIMIT  %s OFFSET %s
    ''', params + [per_page, offset])
    docs_list   = [dict(r) for r in c.fetchall()]
    conn.close()

    total_pages = max(1, _math.ceil(total / per_page))
    return render_template('docs.html',
                           docs=docs_list,
                           total=total,
                           page=page,
                           total_pages=total_pages,
                           domain_filter=domain_filter,
                           sort_by=sort_by)


@app.route('/history')
def history():
    import math as _math
    page     = max(1, int(request.args.get('page', 1)))
    per_page = 50
    search   = request.args.get('q', '').strip()
    offset   = (page - 1) * per_page
    rows, total = get_query_history(limit=per_page, offset=offset, search=search)
    total_pages = max(1, _math.ceil(total / per_page))
    return render_template('history.html',
                           rows=rows,
                           total=total,
                           page=page,
                           total_pages=total_pages,
                           search=search)


@app.route('/compare')
def compare():
    q        = request.args.get('q', '').strip()
    preset_a = request.args.get('a', 'balanced')
    preset_b = request.args.get('b', 'bm25')
    if preset_a not in RANK_PRESETS:
        preset_a = 'balanced'
    if preset_b not in RANK_PRESETS:
        preset_b = 'bm25'

    if not q:
        return render_template('compare.html', presets=RANK_PRESETS,
                               query='', results_a=[], results_b=[],
                               preset_a=preset_a, preset_b=preset_b)

    processed    = process_query(q, vocabulary=_get_vocab(), df_lookup=term_doc_freqs)
    click_scores = get_click_scores(q)
    _NOISE       = ('/w/index.php', 'action=edit', 'action=raw',
                    'action=history', 'Template:', 'Special:')

    def _run_preset(key):
        preset  = RANK_PRESETS[key]
        ranked, _ = _rank_processed(
            processed, q, top_k=10, weights=preset['weights'],
            click_scores=click_scores,
        )
        out  = []
        seen = set()
        if ranked:
            conn = get_connection()
            c    = conn.cursor()
            for doc_id, score in ranked:
                if score <= 0:
                    continue
                c.execute('SELECT doc_id, url, title FROM documents WHERE doc_id = %s', (doc_id,))
                row = c.fetchone()
                if not row:
                    continue
                url = row['url']
                if any(p in url for p in _NOISE) or url in seen:
                    continue
                seen.add(url)
                out.append({'doc_id': doc_id, 'url': url,
                            'title': row['title'], 'score': round(score, 4)})
            conn.close()
        return out

    return render_template('compare.html',
                           presets=RANK_PRESETS,
                           query=q,
                           results_a=_run_preset(preset_a),
                           results_b=_run_preset(preset_b),
                           preset_a=preset_a,
                           preset_b=preset_b)


@app.route('/search/export')
def search_export():
    import csv, io as _io
    raw_query = request.args.get('q', '').strip()
    if not raw_query:
        return redirect(url_for('index'))

    processed    = process_query(raw_query, vocabulary=_get_vocab(), df_lookup=term_doc_freqs)
    click_scores = get_click_scores(raw_query)
    ranked, _ = _rank_processed(
        processed, raw_query, top_k=20, click_scores=click_scores,
    )

    _NOISE = ('/w/index.php', 'action=edit', 'action=raw',
              'action=history', 'Template:', 'Special:')
    rows, seen = [], set()
    if ranked:
        conn = get_connection()
        c    = conn.cursor()
        for doc_id, score in ranked:
            if score <= 0:
                continue
            c.execute('SELECT doc_id, url, title, content FROM documents WHERE doc_id=%s', (doc_id,))
            row = c.fetchone()
            if not row or any(p in row['url'] for p in _NOISE) or row['url'] in seen:
                continue
            seen.add(row['url'])
            rows.append({
                'rank':    len(rows) + 1,
                'title':   row['title'],
                'url':     row['url'],
                'score':   round(score, 4),
                'snippet': get_snippet(row['content'], processed['base_terms']),
            })
        conn.close()

    output = _io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['Rank', 'Title', 'URL', 'Score', 'Snippet'])
    for r in rows:
        writer.writerow([r['rank'], r['title'], r['url'], r['score'], r['snippet']])

    safe_name = re.sub(r'[^\w\- ]', '', raw_query)[:40].strip().replace(' ', '_')
    filename  = f'{safe_name}_results.csv'
    return app.response_class(
        output.getvalue(),
        mimetype='text/csv',
        headers={'Content-Disposition': f'attachment; filename="{filename}"'},
    )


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
    processed = process_query(query, vocabulary=_get_vocab(), df_lookup=term_doc_freqs)
    ranked, _ = _rank_processed(processed, query, top_k=20)
    return jsonify(evaluate_query(query, [d for d, _ in ranked]))


@app.route('/api/eval/batch')
def api_eval_batch():
    """MAP across all 10 labeled test queries."""
    return jsonify(run_batch_evaluation(
        rank, _retrieve,
        total_docs=_doc_count, avg_doc_len=_avg_doc_len,
    ))


@app.route('/api/similar')
def api_similar():
    import math as _math
    doc_id = int(request.args.get('doc_id', 0))

    # Fetch this document's own term vector, then pull postings for just those
    # terms (memory-safe more-like-this — no full index resident in RAM).
    src_tf = doc_terms(doc_id)                 # {term: tf}
    mini   = fetch_postings(src_tf.keys())     # {term: {doc_id: {tf, positions}}}
    idf    = compute_idf(mini, _doc_count)

    # Build source doc's TF-IDF weight vector (top 80 terms by weight)
    src_terms = {}
    for term, tf in src_tf.items():
        if term in mini:
            w = tf * idf.get(term, 0)
            if w > 0:
                src_terms[term] = w

    if not src_terms:
        return jsonify({'similar': [], 'source': None})

    top_src = sorted(src_terms.items(), key=lambda x: x[1], reverse=True)[:80]
    src_mag = _math.sqrt(sum(w * w for _, w in top_src)) or 1.0

    # Accumulate unnormalised dot products for candidate docs
    dot: dict = {}
    for term, sw in top_src:
        for other_id, data in mini[term].items():
            if other_id == doc_id:
                continue
            ow = data['tf'] * idf.get(term, 0)
            dot[other_id] = dot.get(other_id, 0.0) + sw * ow

    if not dot:
        return jsonify({'similar': [], 'source': None})

    # Normalise by source magnitude (rough cosine proxy)
    sims      = {d: v / src_mag for d, v in dot.items()}
    top_sims  = sorted(sims.items(), key=lambda x: x[1], reverse=True)[:5]

    similar = []
    conn    = get_connection()
    c       = conn.cursor()
    c.execute('SELECT title, url FROM documents WHERE doc_id = %s', (doc_id,))
    src_row = c.fetchone()
    for other_id, sim in top_sims:
        c.execute('SELECT doc_id, url, title FROM documents WHERE doc_id = %s', (other_id,))
        row = c.fetchone()
        if row:
            similar.append({
                'doc_id':     other_id,
                'title':      row['title'],
                'url':        row['url'],
                'similarity': round(min(sim, 1.0), 4),
            })
    conn.close()
    return jsonify({
        'similar': similar,
        'source': {'doc_id': doc_id,
                   'title': src_row['title'] if src_row else ''} if src_row else None,
    })


@app.route('/api/eval/pr-curve')
def api_pr_curve():
    from evaluation.metrics import precision_recall_curve as pr_curve, get_relevant_docs
    query = request.args.get('q', '').strip()
    if not query:
        return jsonify({'error': 'No query provided'}), 400

    processed = process_query(query, vocabulary=_get_vocab(), df_lookup=term_doc_freqs)
    ranked, _ = _rank_processed(processed, query, top_k=20)
    doc_ids  = [d for d, _ in ranked]
    relevant = get_relevant_docs(query)

    if not relevant:
        return jsonify({
            'error': 'No relevance judgments for this query.',
            'hint':  'Search for it, mark results as relevant, then try again.',
        })

    curve = pr_curve(doc_ids, relevant)
    return jsonify({'query': query, 'curve': curve, 'relevant_total': len(relevant)})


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
        vocabulary=_get_vocab(),
        df_lookup=term_doc_freqs,
        correct_spelling=True,
        use_synonyms=True,
    )
    t_proc = _time.time() - t0

    click_scores = get_click_scores(raw_query)

    t1 = _time.time()
    ranked, signals, _ctx = _explain_processed(
        processed, raw_query, top_k=10, click_scores=click_scores,
    )
    t_rank = _time.time() - t1

    # Count unique candidate docs (before ranking filters)
    candidates: set = set()
    for t in processed['terms']:
        if t in _ctx['index']:
            candidates.update(_ctx['index'][t].keys())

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

    _pos_index = fetch_postings([stemmed])
    if stemmed not in _pos_index:
        return jsonify({
            'term':    raw_term,
            'stemmed': stemmed,
            'found':   False,
            'df':      0,
        })

    posting = _pos_index[stemmed]
    df      = len(posting)
    N       = max(1, _doc_count)
    idf_robertson = max(1e-9, _math.log((N - df + 0.5) / (df + 0.5)))
    idf_smoothed  = compute_idf(_pos_index, _doc_count).get(stemmed, 0.0)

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
