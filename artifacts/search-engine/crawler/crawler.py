"""
BFS Web Crawler (PostgreSQL version)
IR concept: URL Frontier (BFS queue), politeness, duplicate avoidance via MD5 checksum.
"""

import hashlib
import json
import os
import time
from collections import deque
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from database.db import get_connection

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
DOCUMENTS_JSON = os.path.join(DATA_DIR, 'documents.json')

HEADERS = {'User-Agent': 'IRSearchBot/1.0 (educational project)'}
REQUEST_TIMEOUT = 10
POLITENESS_DELAY = 0.8


def _md5(text: str) -> str:
    return hashlib.md5(text.encode('utf-8')).hexdigest()


def _same_domain(base_url: str, url: str) -> bool:
    return urlparse(base_url).netloc == urlparse(url).netloc


def _fetch_page(url: str):
    try:
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        ct = resp.headers.get('Content-Type', '')
        if 'text/html' not in ct:
            return None, None
        return resp.text, resp.url
    except Exception as e:
        print(f"[Crawler] Failed {url}: {e}")
        return None, None


def _extract(html: str, base_url: str):
    soup = BeautifulSoup(html, 'html.parser')
    for tag in soup(['script', 'style', 'noscript', 'header', 'footer', 'nav']):
        tag.decompose()

    title = soup.title.string.strip() if soup.title and soup.title.string else base_url
    content = ' '.join(soup.get_text(separator=' ').split())

    links = []
    for a in soup.find_all('a', href=True):
        href = urljoin(base_url, a['href'])
        parsed = urlparse(href)
        if parsed.scheme in ('http', 'https'):
            links.append(href.split('#')[0])

    return title, content, links


def crawl(seed_urls: list, max_depth: int = 2, max_docs: int = 50,
          same_domain_only: bool = False) -> tuple:
    """
    BFS crawl from seed_urls.
    Returns (documents_list, link_graph_dict).
    """
    visited = set()
    frontier = deque()
    documents = []
    link_graph = {}

    for url in seed_urls:
        frontier.append((url, 0))

    conn = get_connection()
    c = conn.cursor()

    # URL patterns that indicate non-content pages — skip entirely
    _NOISE = ('/w/index.php', 'action=edit', 'action=raw', 'action=history',
              'action=submit', 'Special:', 'Talk:', 'User:', 'File:',
              'Help:', 'Portal:', 'Wikipedia:', 'Category:')

    while frontier and len(documents) < max_docs:
        url, depth = frontier.popleft()

        if url in visited or depth > max_depth:
            continue
        # Skip meta / edit / template pages
        if any(pat in url for pat in _NOISE):
            continue
        visited.add(url)

        print(f"[Crawler] depth={depth} → {url}")
        html, final_url = _fetch_page(url)
        if not html:
            continue

        title, content, links = _extract(html, final_url)
        if len(content) < 80:
            continue

        checksum = _md5(content)

        # Duplicate detection
        c.execute('SELECT doc_id FROM documents WHERE checksum = %s', (checksum,))
        if c.fetchone():
            print(f"[Crawler] Duplicate skipped: {url}")
            continue

        # Upsert into PostgreSQL
        try:
            c.execute(
                '''INSERT INTO documents (url, title, content, checksum)
                   VALUES (%s, %s, %s, %s)
                   ON CONFLICT (url) DO UPDATE
                     SET title=EXCLUDED.title, content=EXCLUDED.content, checksum=EXCLUDED.checksum
                   RETURNING doc_id''',
                (final_url, title[:500], content, checksum)
            )
            row = c.fetchone()
            conn.commit()
            doc_id = row['doc_id']
        except Exception as e:
            conn.rollback()
            print(f"[Crawler] DB error: {e}")
            continue

        doc = {'doc_id': doc_id, 'url': final_url, 'title': title, 'content': content}
        documents.append(doc)
        link_graph[final_url] = links

        for link in links:
            if link not in visited:
                if not same_domain_only or _same_domain(url, link):
                    frontier.append((link, depth + 1))

        time.sleep(POLITENESS_DELAY)

    conn.close()

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(DOCUMENTS_JSON, 'w', encoding='utf-8') as f:
        json.dump(documents, f, indent=2, ensure_ascii=False)

    print(f"[Crawler] Done. Crawled {len(documents)} documents.")
    return documents, link_graph
