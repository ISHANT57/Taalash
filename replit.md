# Workspace

## Overview

pnpm workspace monorepo using TypeScript, plus a standalone Python Flask IR Search Engine.

## Stack

- **Monorepo tool**: pnpm workspaces
- **Node.js version**: 24
- **Package manager**: pnpm
- **TypeScript version**: 5.9
- **API framework**: Express 5
- **Database**: PostgreSQL + Drizzle ORM (Node.js), SQLite (Python)
- **Validation**: Zod (`zod/v4`), `drizzle-zod`
- **API codegen**: Orval (from OpenAPI spec)
- **Build**: esbuild (CJS bundle)
- **Python**: 3.12 (Flask search engine)

## Key Commands

- `pnpm run typecheck` — full typecheck across all packages
- `pnpm run build` — typecheck + build all packages
- `pnpm --filter @workspace/api-spec run codegen` — regenerate API hooks and Zod schemas from OpenAPI spec
- `pnpm --filter @workspace/db run push` — push DB schema changes (dev only)
- `pnpm --filter @workspace/api-server run dev` — run API server locally
- `cd artifacts/search-engine && python app.py` — run IR search engine

## Projects

### IR Search Engine (`artifacts/search-engine/`)

Full Information Retrieval search engine in Python/Flask. Runs on port 5000.

**Features:**
- BFS web crawler with URL frontier, politeness delay, duplicate detection
- Text pipeline: tokenization → stopword removal → Porter stemming
- Inverted index with TF-IDF weights and positional data
- Cosine similarity ranking (Vector Space Model)
- Precision, Recall, F1, P@k evaluation metrics
- Query logging, click logging, query suggestions/autocomplete
- Spell correction (edit distance 1)
- PageRank simulation
- Admin dashboard with query analytics

**Pages:** `/` (search), `/search` (results), `/crawl` (BFS crawler UI), `/admin` (analytics)

**Python packages:** flask, beautifulsoup4, requests, nltk

See the `pnpm-workspace` skill for workspace structure, TypeScript setup, and package details.
