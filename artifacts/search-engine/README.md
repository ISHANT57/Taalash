# IR Search Engine

A toy search engine demonstrating core Information Retrieval concepts from *"Search Engines: Information Retrieval in Practice"*.

## How to Run

```bash
cd artifacts/search-engine
python app.py
```

Open your browser at `http://localhost:5000`.

---

## Architecture

### Indexing Pipeline (offline)

```
Seed URLs → BFS Crawler → Document Store (SQLite) → Tokenizer → Stopword Removal → Porter Stemmer → Inverted Index
```

### Query Pipeline (online)

```
Raw Query → Tokenize → Stopwords → Stem → Inverted Index Lookup → TF-IDF Cosine Ranking → Results
```

---

## IR Concepts Implemented

| Concept | File | Description |
|---|---|---|
| BFS URL Frontier | `crawler/crawler.py` | Queue-based breadth-first crawl |
| Duplicate detection | `crawler/crawler.py` | MD5 checksum deduplication |
| Tokenization | `indexing/tokenizer.py` | Regex-based word splitting |
| Stopword removal | `indexing/preprocessing.py` | 40+ English stopwords |
| Porter stemming | `indexing/preprocessing.py` | Morphological normalization |
| Inverted index | `indexing/indexer.py` | term → [(doc_id, tf, positions)] |
| TF-IDF weighting | `query/ranker.py` | tf × idf per term |
| Cosine similarity | `query/ranker.py` | Vector Space Model scoring |
| Snippet extraction | `query/ranker.py` | Best passage for result summary |
| Spell correction | `indexing/preprocessing.py` | Edit distance 1 candidates |
| Query logging | `query/query_processor.py` | SQLite query log |
| Click logging | `query/query_processor.py` | Implicit relevance signal |
| Precision & Recall | `evaluation/metrics.py` | IR evaluation metrics |
| F1 score | `evaluation/metrics.py` | Harmonic mean P/R |
| Precision@k | `evaluation/metrics.py` | Top-k precision |
| PageRank | `query/ranker.py` | Link-based authority score |
| Query suggestions | `query/query_processor.py` | Log-based autocomplete |

---

## Pages

- `/` — Search home
- `/search?q=...` — Results with TF-IDF ranking
- `/crawl` — BFS web crawler UI
- `/admin` — Analytics, query logs, evaluation
- `/api/suggest?q=...` — Autocomplete suggestions (JSON)
- `/api/eval?q=...` — Precision/recall metrics (JSON)
- `/api/stats` — Index statistics (JSON)

---

## Evaluation Workflow

1. Search for a query (e.g. `information retrieval`)
2. On the results page, click **"Mark relevant"** on truly relevant documents
3. Go to `/admin`, find the query, click **P/R** to compute precision and recall

---

## Dependencies

```
flask>=3.0.0
beautifulsoup4>=4.12.0
requests>=2.31.0
nltk>=3.8.1
```
