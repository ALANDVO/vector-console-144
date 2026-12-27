# vector-console-144 — Alan Vo

Current version: `1.1.0`.

> Work in progress. This checkpoint may be incomplete or fail tests. See PLAN.md and STATUS.md before use.


Vector search console for AI/ML developers.

## Description

A console application for managing and searching vectors, inspired by
OpenAI Plugins. Provides a REST API for storing vectors and finding
nearest neighbors using cosine similarity.

## Features

- **Vector storage**: Store vectors by ID with optional names
- **Vector search**: Find nearest neighbors via cosine similarity
- **List vectors**: View all stored vectors
- **Demo data**: 10 sample vectors seeded on startup

## API

### POST /api/v1/search

Search for nearest neighbors to a query vector.

```json
POST /api/v1/search
{
  "query": [0.1, 0.2, 0.3],
  "k": 5
}
```

Response:
```json
{
  "query": [0.1, 0.2, 0.3],
  "k": 5,
  "results": [
    {"id": "vec_008", "similarity": 0.918},
    {"id": "vec_000", "similarity": 0.865},
    {"id": "vec_004", "similarity": 0.794}
  ],
  "total_stored": 10
}
```

### GET /api/v1/vectors

List all stored vectors.

## Installation

```bash
pip install fastapi uvicorn numpy
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Contact

- **Website**: https://alanvo.net
- **X (Twitter)**: https://x.com/alanvoasi

## License

MIT

Maintainer: Alan Vo <alanvo@gmail.com>
