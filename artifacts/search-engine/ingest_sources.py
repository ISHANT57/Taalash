"""
ingest_sources.py — bulk corpus expansion from free data sources.

Covers the sources documented in the project README:
  • Web crawl (existing BFS crawler): MDN Web Docs, arXiv abstracts, Project Gutenberg
  • Bulk datasets (HuggingFace datasets-server REST API — no heavy deps): news corpora

Inserts documents into the DB only. Run a reindex afterwards to (re)build the
inverted index over the full corpus:
    POST /reindex   on the running app,  or  python -c "from indexing.indexer import build_index; build_index()"

Usage:
    NEON_DATABASE_URL=... python ingest_sources.py [--web] [--datasets] [--all]
"""

import hashlib
import json
import os
import sys
import time
from urllib.request import Request, urlopen

sys.path.insert(0, os.path.dirname(__file__))

from database.db import get_connection
from crawler.crawler import crawl

UA = "IRSearchBot/1.0 (educational project)"


def _md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


# ─────────────────────────────────────────────────────────────
# 1. Web crawl sources — reuse the project's BFS crawler
#    (name, seed_urls, max_depth, max_docs, same_domain_only)
# ─────────────────────────────────────────────────────────────
WEB_SOURCES = [
    ("MDN Web Docs",
     ["https://developer.mozilla.org/en-US/docs/Web/JavaScript",
      "https://developer.mozilla.org/en-US/docs/Web/HTTP"],
     1, 30, True),
    ("arXiv cs.IR (Information Retrieval)",
     ["https://arxiv.org/list/cs.IR/recent"], 1, 25, True),
    ("arXiv cs.CL (Computation & Language)",
     ["https://arxiv.org/list/cs.CL/recent"], 1, 20, True),
    ("Project Gutenberg",
     ["https://www.gutenberg.org/browse/scores/top"], 1, 15, True),
]


def ingest_web() -> int:
    total = 0
    for name, seeds, depth, max_docs, same_domain in WEB_SOURCES:
        print(f"\n=== Crawling: {name} ===")
        try:
            docs, _ = crawl(seeds, max_depth=depth, max_docs=max_docs,
                            same_domain_only=same_domain)
            print(f"  → {name}: +{len(docs)} new docs")
            total += len(docs)
        except Exception as e:
            print(f"  ! {name} failed: {e}")
    return total


# ─────────────────────────────────────────────────────────────
# 2. HuggingFace datasets-server REST API
#    Pulls rows over HTTP in pages of 100 — no `datasets` package needed.
# ─────────────────────────────────────────────────────────────
# (dataset, config, split, title_field|None, body_field, label, count)
HF_SOURCES = [
    ("SetFit/bbc-news", "default", "train", None, "text", "BBC News", 150),
    ("sh0416/ag_news",  "default", "train", "title", "description", "AG News", 150),
]


def _hf_fetch_page(dataset, config, split, offset, length):
    url = (f"https://datasets-server.huggingface.co/rows?dataset={dataset}"
           f"&config={config}&split={split}&offset={offset}&length={length}")
    req = Request(url, headers={"User-Agent": UA})
    with urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def ingest_datasets() -> int:
    conn = get_connection()
    c = conn.cursor()
    total = 0

    for dataset, config, split, title_field, body_field, label, count in HF_SOURCES:
        print(f"\n=== Dataset: {dataset} ({label}) ===")
        inserted = dupes = 0
        got = 0
        while got < count:
            n = min(100, count - got)
            try:
                data = _hf_fetch_page(dataset, config, split, got, n)
            except Exception as e:
                print(f"  ! fetch error at offset {got}: {e}")
                break
            rows = data.get("rows", [])
            if not rows:
                break
            for r in rows:
                idx = r.get("row_idx", got)
                row = r["row"]
                body = (row.get(body_field) or "").strip()
                if len(body) < 80:
                    continue
                title = (row.get(title_field) if title_field else None) \
                        or f"{label}: {body[:60].strip()}…"
                url = f"https://huggingface.co/datasets/{dataset}?split={split}&row={idx}"
                checksum = _md5(body)

                c.execute(
                    "SELECT doc_id FROM documents WHERE url = %s OR checksum = %s",
                    (url, checksum),
                )
                if c.fetchone():
                    dupes += 1
                    continue
                c.execute(
                    """INSERT INTO documents (url, title, content, checksum)
                       VALUES (%s, %s, %s, %s)
                       ON CONFLICT (url) DO NOTHING
                       RETURNING doc_id""",
                    (url, title[:500], body[:15000], checksum),
                )
                if c.fetchone():
                    inserted += 1
            conn.commit()
            got += len(rows)
            time.sleep(0.2)

        print(f"  → {dataset}: +{inserted} new docs ({dupes} duplicates skipped)")
        total += inserted

    conn.close()
    return total


# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    flags = set(sys.argv[1:]) or {"--all"}
    do_web = "--web" in flags or "--all" in flags
    do_ds = "--datasets" in flags or "--all" in flags

    conn = get_connection(); c = conn.cursor()
    c.execute("SELECT COUNT(*) AS n FROM documents"); before = c.fetchone()["n"]
    conn.close()
    print(f"[Ingest] Documents before: {before}")

    added = 0
    if do_web:
        added += ingest_web()
    if do_ds:
        added += ingest_datasets()

    conn = get_connection(); c = conn.cursor()
    c.execute("SELECT COUNT(*) AS n FROM documents"); after = c.fetchone()["n"]
    conn.close()

    print(f"\n[Ingest] Done. {before} -> {after} docs (+{after - before}).")
    print("[Ingest] Now index the new docs (fast, incremental):")
    print("           curl -X POST http://localhost:5050/reindex/new")
