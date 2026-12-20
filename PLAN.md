# Product development plan

Each round completes one feature or repair. Future items are planned, not implemented claims.

## Current round

vector-search-basic

## Roadmap

### vector-search-basic — Basic vector search endpoint

Status: done

Acceptance:
- POST /api/v1/search returns nearest neighbors
- Response includes vector IDs and similarity scores

Implementation: `app/main.py: search endpoint`

Tests: `tests/test_search.py`

### vector-store-init — In-memory vector store initialization

Status: done

Acceptance:
- Store vectors by ID
- Retrieve vectors by ID

Implementation: `app/store.py: VectorStore class`

Tests: `tests/test_store.py`

---

Alan Vo · [alanvo.net](https://alanvo.net) · [X: @alanvoasi](https://x.com/alanvoasi)
