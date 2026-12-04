# TAALASH — Information Retrieval Search Engine

A from-scratch **web search engine** that crawls pages, builds an inverted index, and
ranks results with a hybrid of classic IR signals (BM25 + TF-IDF cosine + phrase +
proximity + field weighting + click feedback) — all behind a clean, Google-style
interface with a built-in evaluation dashboard.

> Fast, intelligent, and *explainable* search that pairs classic IR techniques with
> modern query-understanding to return cleaner, more relevant results.

The live application is the Python/Flask app in [artifacts/search-engine/](artifacts/search-engine/).
The rest of this repository is a pnpm/TypeScript monorepo scaffold (see
[Repository layout](#repository-layout)).

---

## Table of contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [The ranking pipeline](#the-ranking-pipeline)
- [Pages & routes](#pages--routes)
- [API endpoints](#api-endpoints)
- [Database schema](#database-schema)
- [Tech stack](#tech-stack)
- [Getting started](#getting-started)
- [Repository layout](#repository-layout)
- [Roadmap](#roadmap)

---

## What it does

| Capability | Detail |
|---|---|
| **Crawl** | BFS web crawler with a URL frontier queue, politeness delay, same-domain option, and MD5 duplicate detection. Auto-seeds from ~20 Wikipedia articles on first boot. |
| **Import** | Bulk-import Wikipedia articles by topic pack or custom title list — no dump files needed. |
| **Index** | Inverted index with per-term posting lists storing normalized TF and token positions; persisted in PostgreSQL and cached to JSON. |
| **Process queries** | Tokenize → stopword removal → Porter stemming, plus synonym/entity expansion, acronym protection, `"quoted phrase"` extraction, and spell correction (edit distance 1). |
| **Rank** | Hybrid multi-signal scoring (see [below](#the-ranking-pipeline)) with tunable presets. |
| **Explain** | A `/visualize` page and `/api/query-trace` expose per-signal scores, tokenization steps, candidate counts, and timing for any query. |
| **Evaluate** | Precision, Recall, F1, P@k, and MAP over a labeled test set; precision–recall curves; mark-as-relevant ground-truth feedback. |
| **Learn** | Click logging acts as implicit relevance feedback and re-ranks documents users engage with. |
| **Analyze** | Admin dashboard with query analytics — top queries, zero-result queries, recent activity, and index stats. |

---

## Architecture

```
User query
   │
   ▼
Query processing ──► tokenize · stopwords · Porter stem
   │                 synonym/entity expansion · acronym guard
   │                 phrase extraction · spell correction
   ▼
Ranking ──────────► BM25 (title 3×) + TF-IDF cosine
   │                 + phrase + proximity + click re-rank
   ▼
Filtering ────────► score threshold · URL/title dedup · noise-page removal
   │
   ▼
Hydrate from DB ──► title · url · snippet · score · signals
   │
   ▼
Results UI  ◄─────► click feedback stored for future ranking
```

- **Frontend** — server-rendered Jinja2 templates, Google-style layout, responsive
  cards; JavaScript handles autocomplete, click logging, and lazy panels.
- **Backend** — Python + Flask ([app.py](artifacts/search-engine/app.py)). Retrieval is
  lazy: for each query it fetches only the postings and candidate-document data it needs
  from PostgreSQL ([query/retrieval.py](artifacts/search-engine/query/retrieval.py)), so the
  full index never has to fit in memory. Only corpus statistics and the spell-check
  vocabulary are cached in the process.
- **Storage** — PostgreSQL (NeonDB) for documents, the inverted index, query/click
  logs, and relevance judgments.

---

## The ranking pipeline

Each result's final score blends five signals; weights are configurable via presets:

```
BM25 (field-weighted, title 3×)  +  TF-IDF cosine  +  Proximity  +  Phrase  +  Click re-rank
```

Preset weight profiles (`BM25 · Cosine · Title · Phrase`), selectable on the
`/compare` page for side-by-side A/B comparison:

| Preset | BM25 | Cosine | Title | Phrase |
|---|---|---|---|---|
| **Balanced** (default) | 0.50 | 0.15 | 0.25 | 0.10 |
| **BM25-Heavy** | 0.75 | 0.05 | 0.15 | 0.05 |
| **Title-Heavy** | 0.25 | 0.10 | 0.55 | 0.10 |
| **Vector Space** | 0.25 | 0.55 | 0.15 | 0.05 |
| **Phrase-Focused** | 0.40 | 0.10 | 0.20 | 0.30 |

Weak matches are pruned by a score threshold, and duplicate/noise pages
(Wikipedia edit, template, history, and special pages) are filtered out before display.

---

## Pages & routes

| Route | Description |
|---|---|
| `/` | Home / search box with live autocomplete |
| `/search?q=` | Ranked results (with corrections, phrases, and eval metrics) |
| `/search/export?q=` | Download results as CSV |
| `/crawl` | BFS crawler UI + Wikipedia importer |
| `/docs` | Browse the indexed document store (paginated, filter by domain, sortable) |
| `/history` | Searchable query history |
| `/compare?q=` | A/B compare two ranking presets side by side |
| `/visualize` | Interactive query-pipeline & inverted-index explorer |
| `/admin` | Analytics dashboard (top / recent / zero-result queries, index stats) |
| `/reindex` | Full rebuild of the inverted index (POST) |
| `/reindex/new` | **Incremental** index — indexes only newly-added docs (POST, JSON) |

## API endpoints

| Endpoint | Purpose |
|---|---|
| `GET /api/suggest?q=` | Autocomplete suggestions |
| `POST /api/click` | Record a result click (implicit feedback) |
| `POST /api/relevant` | Mark a ground-truth relevant document |
| `GET /api/eval?q=` | Precision / Recall / F1 for one query |
| `GET /api/eval/batch` | MAP across the full labeled dataset |
| `GET /api/eval/pr-curve?q=` | Precision–recall curve data |
| `GET /api/similar?doc_id=` | Cosine-similar documents to a given doc |
| `GET /api/query-trace?q=` | Full per-signal pipeline trace + timing |
| `GET /api/term-info?term=` | Inverted-index lookup: DF, IDF, top postings |
| `GET /api/stats` | Engine statistics (JSON) |
| `GET /api/crawl-status` | Background crawl progress (JSON) |

---

## Database schema

PostgreSQL (NeonDB), created automatically on startup by `init_db()`:

- **`documents`** — `doc_id`, `url`, `title`, `content`, `checksum`, `pagerank`,
  `doc_length`, `stemmed_title`
- **`inverted_index`** — `term`, `doc_id`, `tf`, `positions` (indexed on `term`)
- **`query_log`** — logged queries with result counts and timestamps
- **`click_log`** — click events linking queries to documents (implicit feedback)
- **`relevant_docs`** — ground-truth relevance judgments for evaluation

---

## Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.12 |
| Web framework | Flask 3 |
| Templating | Jinja2 (server-rendered HTML) |
| NLP | NLTK (stopwords, Porter stemmer) |
| Crawling / parsing | requests + BeautifulSoup 4 |
| Database | PostgreSQL / NeonDB (`psycopg2-binary`) |
| Serving | Flask dev server locally; gunicorn in production |
| Hosting | Render blueprint (`render.yaml`, `Procfile`) or Replit (`.replit`, port 5000) |

The surrounding monorepo tooling: pnpm workspaces, Node.js 24, TypeScript 5.9,
Express 5, Drizzle ORM, Zod, and esbuild.

---

## Getting started

**Prerequisites:** Python 3.12 and a PostgreSQL database (e.g. a free NeonDB instance).

```bash
cd artifacts/search-engine

# 1. Install dependencies
pip install -r requirements.txt

# 2. Point the app at your database
export NEON_DATABASE_URL="postgresql://user:pass@host/dbname"
#   PowerShell:  $env:NEON_DATABASE_URL = "postgresql://user:pass@host/dbname"

# 3. Run it
python app.py
```

Then open <http://localhost:5000>.

Environment variables (names only; never commit real values):

| Variable | Required | Purpose |
|---|---|---|
| `NEON_DATABASE_URL` | yes | PostgreSQL connection string |
| `SECRET_KEY` | in production | Flask secret key (a development default is used if unset) |
| `PORT` | no | Port for `python app.py` (default `5000`) |

On first launch the app creates its schema, seeds a handful of sample IR documents,
and kicks off a background crawl of ~20 Wikipedia articles to populate the index.
Use the **Crawl** page to add more pages, or **Reindex** from the admin dashboard
after importing content.

To grow the corpus beyond the starter crawl, `ingest_sources.py` crawls extra web sources
(MDN, arXiv, Project Gutenberg) and pulls news datasets from the Hugging Face
datasets-server API. It only inserts documents, so reindex afterwards:

```bash
python ingest_sources.py --all     # or --web / --datasets
```

### Deploying

- **Render:** create a Blueprint from this repo. `render.yaml` installs
  `artifacts/search-engine/requirements.txt`, starts
  `gunicorn --chdir artifacts/search-engine app:app`, asks for `NEON_DATABASE_URL`
  and generates `SECRET_KEY`.
- **Replit:** press **Run** — the `Search Engine` workflow runs
  `cd artifacts/search-engine && python app.py` and waits for port 5000.

---

## Repository layout

```
.
├── artifacts/
│   ├── search-engine/        ← the TAALASH app (Flask IR engine)
│   │   ├── app.py            Flask entry point & routes
│   │   ├── ingest_sources.py bulk corpus ingestion (web sources + datasets)
│   │   ├── crawler/          BFS web crawler
│   │   ├── indexing/         tokenizer, preprocessing, parser, inverted index
│   │   ├── query/            query processor, ranker, synonyms
│   │   ├── evaluation/       metrics, dataset, logger
│   │   ├── importer/         Wikipedia bulk importer
│   │   ├── database/         PostgreSQL connection & schema
│   │   ├── templates/        Jinja2 HTML pages
│   │   ├── static/           CSS + favicon
│   │   └── data/             sample documents, bundled NLTK stopwords, generated index caches (git-ignored)
│   ├── api-server/           Express 5 + TypeScript API scaffold
│   └── mockup-sandbox/       React + shadcn/ui component sandbox
├── lib/ · scripts/           shared TypeScript packages & tooling
├── render.yaml · Procfile    Render / gunicorn deployment
├── index.html · goqii-transcriber.html   standalone GoQii Transcriber page for GitHub Pages (not part of TAALASH)
├── pnpm-workspace.yaml       monorepo definition
└── replit.md                 workspace notes
```

Additional docs live alongside the app:
[search-engine README](artifacts/search-engine/README.md) (full pitch & design notes)
and [INTERVIEW_QA.md](artifacts/search-engine/INTERVIEW_QA.md).

---

## Roadmap

- Semantic ranking with embeddings
- Multi-language support
- User accounts & personalized search
- Real-time / continuous crawling
- Larger-scale distributed indexing
