# TAALASH — AI-Powered Search Engine

## 1. 🧠 Project Overview

**TAALASH** is a professional-grade information retrieval search engine built on Replit. It crawls web pages, builds an inverted index, ranks results with multiple signals, and presents them in a clean Google-style interface.

**One-line pitch:**
> TAALASH is a fast, intelligent search engine that combines classic IR techniques with modern AI-inspired query understanding to deliver cleaner, more relevant search results.

**Real-world use case:**
- Search academic or technical content quickly
- Explore crawled knowledge bases
- Demonstrate search, ranking, and evaluation concepts in hackathons

## 2. 🚨 Problem Statement

Search is hard when:
- Queries are short and ambiguous
- Exact keyword matching misses context
- Weak ranking returns irrelevant documents
- Users cannot tell why a result appears

Current systems often fail because:
- They rely too much on exact term matching
- They do not understand phrase intent or entity meaning
- They hide ranking logic, making results feel random

This matters because in real search systems, especially on low-resource or noisy datasets, users need results that are both **relevant** and **explainable**.

## 3. 💡 Solution

TAALASH solves this by combining:
- BFS crawling
- Inverted indexing
- TF-IDF / cosine similarity
- BM25 scoring
- Phrase matching
- Proximity scoring
- Field boosting
- Click-based re-ranking
- Query expansion and acronym/entity handling

**Flow:**
`User input → Query processing → Ranking signals → Threshold filtering → Clean results UI`

## 4. 🔥 Unique Selling Points (USP)

- Hybrid ranking instead of a single-score search
- Phrase-aware and entity-aware query handling
- Explainable pipeline shown in UI
- Google-style polished results page
- Built-in evaluation and relevance feedback
- Strong demo value for hackathons and interviews

## 5. 🧱 System Architecture

### Frontend
- Flask-rendered HTML templates
- Clean Google-style layout
- Responsive cards, sidebar, and search bar

### Backend
- Python + Flask
- Routes for search, crawl, analytics, export, and APIs

### AI / Query Intelligence Layer
- Query normalization
- Acronym protection
- Synonym/entity expansion
- Phrase extraction
- Relevance thresholding

### Storage
- PostgreSQL (NeonDB)
- Query logs
- Click feedback
- Evaluation judgments
- Indexed document metadata

### Data Flow
1. User enters query
2. Query is processed and expanded
3. Ranker scores documents
4. Low-quality matches are removed
5. Results are hydrated and displayed
6. Feedback is stored for future ranking

## 6. 📊 Feature Breakdown

### 6.1 AI Case Builder
TAALASH does not diagnose medical cases; instead, its equivalent “case builder” is the **query pipeline** that structures input into ranked search intent.

### 6.2 Prescription Safety Checker
Not applicable in this search engine. The parallel concept is **result safety**:
- duplicate detection
- noise filtering
- low-score pruning

### 6.3 Patient Registry
Equivalent in TAALASH:
- indexed document store
- document metadata and content map
- query logs for behavioral feedback

### 6.4 Dashboard
The admin/evaluation pages show:
- query logs
- precision/recall metrics
- crawl status
- index statistics

### 6.5 History System
Important for:
- autocomplete suggestions
- click re-ranking
- evaluation tracking
- future relevance improvements

## 7. ⚙️ Technical Implementation

### Frontend ↔ Backend
- Flask templates render search results server-side
- JavaScript handles autocomplete, click logging, and lazy-loading panels

### Key API routes
- `/search`
- `/crawl`
- `/admin`
- `/api/suggest`
- `/api/eval/batch`
- `/api/click`
- `/api/relevant`

### JSON design
Structured outputs are used for:
- suggestions
- metrics
- click events
- evaluation responses

### Validation
- empty query redirect
- threshold-based pruning
- deduplication by URL/title
- safe handling of missing content

### Error handling
- graceful empty states
- fallback suggestions
- guarded API calls
- no silent failure in ranking

## 8. 🧠 AI Design Decisions

- **LLM-style reasoning** is emulated through query expansion and ranking heuristics
- **Hallucination control:** only indexed documents are returned
- **Structured output:** results are forced through consistent fields like score, snippet, title, and URL
- **Confidence logic:** weak scores are filtered so irrelevant results do not appear

## 9. 🎨 UI/UX Decisions

- **Green / yellow / red style cues** for evaluation and quality signals
- **Card-based layout** for readability
- **Typography hierarchy:** title > URL > snippet
- **Simple medical-style clarity:** less clutter, more trust

## 10. ⚠️ Challenges Faced

- Cleaning noisy crawled content
- Preventing weak but misleading matches
- Making snippets readable
- Keeping the UI professional and balanced
- Handling ambiguous acronym queries correctly

## 11. 🔧 Trade-offs

- **Simple DB choice** instead of a large distributed system for faster prototyping
- **Rule-based + AI hybrid** because pure AI is less predictable for retrieval
- **Threshold filtering** may hide some borderline results, but improves trust

## 12. 🚀 Future Improvements

- Multi-language support
- Better semantic ranking with embeddings
- User accounts and personalized search
- Mobile app
- Real-time crawling
- Larger-scale distributed indexing
- External dataset support

## 13. 🧪 Testing Strategy

- Search query sanity checks
- No-results validation
- Relevance spot checks
- Query expansion verification
- Ranking threshold testing
- UI smoke checks on desktop and mobile

## 14. 🎤 Hackathon Pitch Section

### 30-second pitch
TAALASH is an intelligent search engine that combines classic information retrieval with modern query understanding. It crawls pages, indexes them, ranks them with BM25, cosine similarity, phrase and proximity scoring, and shows results in a polished Google-style interface.

### 1-minute pitch
TAALASH is a full search engine built from scratch on Replit. It uses BFS crawling, inverted indexing, BM25 ranking, field boosting, phrase matching, click feedback, and acronym-aware query processing. Unlike simple keyword search, it understands query intent better and removes weak irrelevant matches. The UI is clean, responsive, and designed to feel professional and trustworthy.

### Key lines to impress judges
- “We built a hybrid ranking pipeline, not just a keyword matcher.”
- “The engine is entity-aware, phrase-aware, and explainable.”
- “We filter weak matches so users only see relevant results.”
- “The UI follows Google-style visual hierarchy for trust and clarity.”

## 15. 🧠 Interview Q&A Prep

### 1. Why did you use Flask?
Flask is lightweight, easy to iterate with, and perfect for a search engine prototype that needs server-rendered pages and simple API routes.

### 2. How do you handle AI errors?
We reduce reliance on free-form generation. The system uses structured query processing, ranking rules, and thresholds so bad outputs are filtered.

### 3. How is this scalable?
The architecture can be extended with a larger DB, background indexing, and distributed crawling without changing the core retrieval model.

### 4. Why BM25 + cosine together?
BM25 handles term importance well, while cosine similarity helps with vector-style matching. Together they improve ranking robustness.

### 5. Why phrase matching?
Because some queries only make sense when terms appear together, like “ipl 2026” or exact technical phrases.

### 6. How do you reduce irrelevant results?
By applying score thresholds, duplicate removal, field weighting, proximity scoring, and entity coherence checks.

### 7. What makes your UI better?
It follows a clear visual hierarchy, minimal clutter, readable typography, and clean spacing similar to Google Search.

### 8. Why is click feedback useful?
It acts like implicit relevance feedback and helps re-rank pages users actually engage with.

### 9. Why store query logs?
To power autocomplete, analytics, evaluation, and future ranking improvements.

### 10. What is the hardest part of search engines?
Getting relevance right. Retrieval is easy; ranking and trust are the hard parts.

## 16. 📌 Conclusion

TAALASH shows how a complete search engine can be built with strong IR fundamentals, practical ranking logic, and a polished user interface. It is useful, explainable, and demo-ready — exactly what makes a hackathon project memorable.
