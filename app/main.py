"""
Vector Console API - FastAPI application.

Provides a REST endpoint for searching nearest neighbors
among stored vectors.
"""

from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
import numpy as np

from app.store import VectorStore

# Create vector store with dimension 3 (for simplicity in this demo)
vector_store = VectorStore(dimension=3)

app = FastAPI(
    title="vector-console-144",
    description="Vector search console for AI/ML developers",
    version="0.1.0",
)


# --- Pydantic models ---

class SearchRequest(BaseModel):
    """Request model for vector search."""
    query: List[float] = Field(
        ...,
        description="Query vector as a list of floats",
        example=[0.1, 0.2, 0.3]
    )
    k: int = Field(
        ...,
        description="Number of nearest neighbors to return",
        ge=1,
        le=100
    )

    @field_validator("query")
    @classmethod
    def query_must_have_correct_dimension(cls, v):
        if len(v) != 3:
            raise ValueError("Query vector must have exactly 3 dimensions")
        return v


class SearchResponse(BaseModel):
    """Response model for vector search."""
    query: List[float]
    k: int
    results: List[dict]
    total_stored: int

    model_config = {
        "json_schema_extra": {
            "example": {
                "query": [0.1, 0.2, 0.3],
                "k": 5,
                "results": [
                    {"id": "vec1", "similarity": 0.987654},
                    {"id": "vec2", "similarity": 0.912345},
                ],
                "total_stored": 10,
            }
        }
    }


# --- Startup event ---

@app.on_event("startup")
async def seed_vectors() -> None:
    """Seed the vector store with demo vectors on startup."""
    import numpy as onp

    # Create some evenly spaced vectors on a sphere
    for i in range(10):
        # Generate random-ish vector
        vec = onp.random.RandomState(i).rand(3) - 0.5
        norm = onp.linalg.norm(vec)
        if norm != 0:
            vec = vec / norm
        vector_store.add(f"vec_{i:03d}", vec, name=f"Demo vector {i}")


# --- API endpoints ---

@app.post(
    "/api/v1/search",
    response_model=SearchResponse,
    summary="Search for nearest neighbor vectors",
    description="Given a query vector, return the k nearest neighbors "
                "from the stored vector set using cosine similarity.",
)
def search(request: SearchRequest) -> SearchResponse:
    """Search for nearest neighbors to a query vector.

    Converts the request query list to a numpy array and calls
    the vector store's search method.
    """
    query_array = np.array(request.query, dtype=np.float64)

    # Perform the search
    neighbors = vector_store.search(query_array, k=request.k)

    # Format results
    results = [
        {"id": vid, "similarity": score}
        for vid, score in neighbors
    ]

    return SearchResponse(
        query=request.query,
        k=request.k,
        results=results,
        total_stored=vector_store.count(),
    )


@app.get(
    "/api/v1/vectors",
    summary="List all stored vectors",
    description="Return all vectors currently stored in the vector store.",
)
def list_vectors() -> JSONResponse:
    """List all stored vectors."""
    entries = vector_store.list_all()

    formatted = []
    for vid, vec, name in entries:
        formatted.append({
            "id": vid,
            "vector": vec.tolist(),
            "name": name,
        })

    return JSONResponse({"vectors": formatted})
