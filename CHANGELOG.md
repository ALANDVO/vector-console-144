# Changelog

## 1.1.0 — work-in-progress checkpoint

Partial code published for continued development. Known issues: STATUS.md.

## 1.0.0 — work-in-progress checkpoint

Partial code published for continued development. Known issues: STATUS.md.

# CHANGELOG

## [0.1.0] - 2026-12-20

### Added
- Basic vector search endpoint (`POST /api/v1/search`)
- In-memory vector store with add, get, search, and list operations
- Cosine similarity search returning top-k nearest neighbors
- FastAPI application with search and list-vectors endpoints
- Pydantic request/response models (SearchRequest, SearchResponse)
- Demo vector seeding on startup (10 sample vectors)
- Test suite with 15 tests (5 API tests + 10 VectorStore unit tests)

### Implementation
- `app/store.py`: VectorStore class supporting storage, retrieval, and similarity search
- `app/main.py`: FastAPI app with `/api/v1/search` and `/api/v1/vectors` endpoints
- `tests/test_store.py`: 10 unit tests for VectorStore (store, retrieve, search, similarity, validation)
- `tests/test_search.py`: 5 integration tests for API endpoint

### Notes
- Vector dimension is fixed at 3 for this release
- Similarity is computed using cosine similarity
- All 15 tests pass

---

Alan Vo · [alanvo.net](https://alanvo.net) · [X: @alanvoasi](https://x.com/alanvoasi)
