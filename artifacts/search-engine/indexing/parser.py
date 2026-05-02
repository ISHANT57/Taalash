"""
HTML Parser
IR concept: Text Acquisition — extracting raw text from HTML documents.
"""

from bs4 import BeautifulSoup


def parse_html(html: str) -> dict:
    """
    Extract structured fields from raw HTML.
    Returns dict with: title, body, headings.
    """
    soup = BeautifulSoup(html, 'html.parser')
    for tag in soup(['script', 'style', 'noscript']):
        tag.decompose()

    title = soup.title.string.strip() if soup.title else ''
    headings = [h.get_text(strip=True) for h in soup.find_all(['h1', 'h2', 'h3'])]
    body = ' '.join(soup.get_text(separator=' ').split())

    return {'title': title, 'headings': headings, 'body': body}
