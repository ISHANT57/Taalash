"""
Controlled Synonym Dictionary for Query Expansion
IR concept: expand query terms with semantically related words to improve recall
            WITHOUT introducing hallucination or AI-generated content.

Rules:
- Only deterministic, hand-curated synonyms (no ML embeddings, no generative AI)
- Expansion is additive: original terms are always kept
- Expansion terms receive a lower IDF weight (discount factor applied in ranker)
- Limited to known domain vocabulary to avoid topic drift
"""

# domain-curated synonym groups (bidirectional)
_SYNONYM_GROUPS = [
    # Information Retrieval core
    {'search', 'retrieval', 'lookup', 'find', 'query'},
    {'index', 'indexing', 'catalog', 'inverted'},
    {'document', 'page', 'article', 'text', 'content', 'web page'},
    {'rank', 'ranking', 'score', 'scoring', 'order', 'sort'},
    {'relevant', 'relevance', 'related', 'pertinent'},
    {'term', 'word', 'token', 'keyword'},
    {'frequency', 'count', 'occurrence'},
    {'similarity', 'cosine', 'distance', 'match'},
    {'precision', 'accuracy', 'correctness'},
    {'recall', 'coverage', 'completeness'},
    {'evaluation', 'assessment', 'metric', 'measure'},
    {'corpus', 'collection', 'dataset', 'database'},

    # Web / crawling
    {'crawl', 'spider', 'scrape', 'fetch', 'harvest'},
    {'url', 'link', 'hyperlink', 'address', 'href'},
    {'webpage', 'website', 'site', 'web page'},

    # ML / AI
    {'machine learning', 'ml', 'artificial intelligence', 'ai'},
    {'neural', 'deep learning', 'neural network'},
    {'model', 'algorithm', 'method', 'approach', 'technique'},
    {'training', 'learning', 'optimisation', 'optimization'},
    {'classification', 'categorisation', 'labeling'},
    {'prediction', 'inference', 'estimation'},
    {'feature', 'attribute', 'variable', 'dimension'},

    # Computer science
    {'algorithm', 'procedure', 'method', 'technique'},
    {'data structure', 'structure', 'storage'},
    {'graph', 'network', 'tree', 'edge', 'node'},
    {'database', 'db', 'sql', 'storage', 'store'},
    {'programming', 'coding', 'software', 'development'},
    {'python', 'code', 'script', 'program'},
    {'performance', 'speed', 'efficiency', 'throughput'},
    {'open source', 'open-source', 'free software'},
    {'api', 'interface', 'endpoint', 'service'},

    # Science / general
    {'study', 'research', 'analysis', 'investigation'},
    {'system', 'framework', 'platform', 'infrastructure'},
    {'language', 'text', 'natural language', 'nlp'},
    {'knowledge', 'information', 'data'},
    {'improve', 'enhance', 'optimise', 'optimize', 'boost'},

    # Sports
    {'cricket', 'ipl', 'bcci', 't20', 'test match', 'batting', 'bowling'},
    {'football', 'soccer', 'fifa', 'premier league', 'goal', 'striker'},
    {'basketball', 'nba', 'playoff', 'slam dunk'},
    {'tennis', 'wimbledon', 'grand slam', 'serve', 'rally'},
    {'baseball', 'mlb', 'home run', 'pitcher'},
    {'sport', 'game', 'match', 'tournament', 'championship', 'league'},
    {'player', 'team', 'squad', 'coach', 'manager'},
    {'win', 'victory', 'defeat', 'score', 'result'},
    {'season', 'fixture', 'schedule', 'standings', 'table'},

    # Geography / countries
    {'india', 'indian', 'bharat', 'hindustan'},
    {'england', 'britain', 'uk', 'united kingdom'},
    {'america', 'usa', 'us', 'united states'},
    {'australia', 'aussie', 'oz'},

    # News / current events
    {'news', 'latest', 'update', 'breaking', 'report'},
    {'election', 'vote', 'poll', 'campaign', 'ballot'},
    {'economy', 'economic', 'financial', 'market', 'trade'},
    {'technology', 'tech', 'innovation', 'digital'},
]

# Build flat lookup: term → set of synonyms
_SYNONYM_MAP: dict = {}

for group in _SYNONYM_GROUPS:
    for term in group:
        others = group - {term}
        _SYNONYM_MAP.setdefault(term, set()).update(others)


def expand_terms(stemmed_terms: list, raw_terms: list, max_extra: int = 4) -> list:
    """
    Return query_terms + up to max_extra synonym expansions.

    IR concept: query expansion increases recall by matching synonym variants
    without changing the original query intent.

    Parameters
    ----------
    stemmed_terms : preprocessed (stemmed/lowered) query terms
    raw_terms     : original lowercased tokens before stemming
    max_extra     : cap on number of extra terms added

    Returns
    -------
    Expanded list; duplicates removed; original terms appear first.
    """
    expansions = []
    seen = set(stemmed_terms)

    for raw in raw_terms:
        syns = _SYNONYM_MAP.get(raw, set())
        for syn in syns:
            # Use single-word synonyms only to avoid phrase-insertion issues
            if ' ' not in syn and syn not in seen:
                expansions.append(syn)
                seen.add(syn)
            if len(expansions) >= max_extra:
                break
        if len(expansions) >= max_extra:
            break

    return stemmed_terms + expansions[:max_extra]


def get_synonyms(term: str) -> set:
    """Return the synonym set for a single term."""
    return _SYNONYM_MAP.get(term.lower(), set())
