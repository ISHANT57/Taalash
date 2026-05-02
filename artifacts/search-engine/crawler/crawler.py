"""
BFS Web Crawler
IR concept: URL Frontier (queue-based BFS), politeness, duplicate avoidance.
Crawls pages up to a max depth, extracts text + links via BeautifulSoup.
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

HEADERS = {'User-Agent': 'IRSearchBot/1.0 (educational crawler)'}
REQUEST_TIMEOUT = 8
POLITENESS_DELAY = 0.5  # seconds between requests


def _md5(text: str) -> str:
    return hashlib.md5(text.encode('utf-8')).hexdigest()


def _same_domain(base_url: str, url: str) -> bool:
    return urlparse(base_url).netloc == urlparse(url).netloc


def _fetch_page(url: str):
    """Fetch a URL and return (html, final_url) or (None, None) on error."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        if 'text/html' not in resp.headers.get('Content-Type', ''):
            return None, None
        return resp.text, resp.url
    except Exception as e:
        print(f"[Crawler] Failed to fetch {url}: {e}")
        return None, None


def _extract(html: str, base_url: str):
    """
    Extract title, clean text content, and outgoing links from HTML.
    Returns (title, content, links).
    """
    soup = BeautifulSoup(html, 'html.parser')

    # Remove script/style noise
    for tag in soup(['script', 'style', 'noscript', 'header', 'footer', 'nav']):
        tag.decompose()

    title = soup.title.string.strip() if soup.title else base_url
    content = ' '.join(soup.get_text(separator=' ').split())

    links = []
    for a in soup.find_all('a', href=True):
        href = urljoin(base_url, a['href'])
        parsed = urlparse(href)
        if parsed.scheme in ('http', 'https'):
            links.append(href.split('#')[0])  # strip fragments

    return title, content, links


def crawl(seed_urls: list, max_depth: int = 2, max_docs: int = 50, same_domain_only: bool = True):
    """
    BFS crawl starting from seed_urls.
    
    IR concept: URL Frontier implemented as a deque.
    Each entry: (url, depth)
    
    Returns list of crawled document dicts.
    """
    visited = set()
    frontier = deque()         # URL Frontier
    documents = []
    link_graph = {}            # doc_url -> [linked_urls] for PageRank

    for url in seed_urls:
        frontier.append((url, 0))

    conn = get_connection()
    c = conn.cursor()

    while frontier and len(documents) < max_docs:
        url, depth = frontier.popleft()

        if url in visited or depth > max_depth:
            continue
        visited.add(url)

        print(f"[Crawler] Crawling (depth={depth}): {url}")
        html, final_url = _fetch_page(url)
        if not html:
            continue

        title, content, links = _extract(html, final_url)

        if len(content) < 50:
            continue

        checksum = _md5(content)

        # Duplicate detection: skip if same content already stored
        c.execute('SELECT doc_id FROM documents WHERE checksum = ?', (checksum,))
        if c.fetchone():
            print(f"[Crawler] Duplicate skipped: {url}")
            continue

        # Store in SQLite
        try:
            c.execute(
                'INSERT OR IGNORE INTO documents (url, title, content, checksum) VALUES (?,?,?,?)',
                (final_url, title, content, checksum)
            )
            conn.commit()
            doc_id = c.lastrowid
        except Exception as e:
            print(f"[Crawler] DB insert error: {e}")
            continue

        doc = {'doc_id': doc_id, 'url': final_url, 'title': title, 'content': content}
        documents.append(doc)
        link_graph[final_url] = links

        # Enqueue outgoing links (BFS)
        for link in links:
            if link not in visited:
                if not same_domain_only or _same_domain(url, link):
                    frontier.append((link, depth + 1))

        time.sleep(POLITENESS_DELAY)

    conn.close()

    # Persist to JSON (document store)
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(DOCUMENTS_JSON, 'w', encoding='utf-8') as f:
        json.dump(documents, f, indent=2, ensure_ascii=False)

    print(f"[Crawler] Done. Crawled {len(documents)} documents.")
    return documents, link_graph
