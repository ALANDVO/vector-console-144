"""Tests for the /api/v1/search FastAPI endpoint."""

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_search_basic():
    """Test basic search via the API endpoint."""
    # Directly add some vectors to ensure we have data
    from app.store import VectorStore
    import numpy as np
    
    store = VectorStore(dimension=3)
    store.add("test_vec_1", np.array([1.0, 0.0, 0.0]), name="test 1")
    store.add("test_vec_2", np.array([0.0, 1.0, 0.0]), name="test 2")
    store.add("test_vec_3", np.array([0.0, 0.0, 1.0]), name="test 3")
    
    # Override the global store for this test
    from app import main as main_module
    main_module.vector_store = store
    
    response = client.post(
        "/api/v1/search",
        json={"query": [0.1, 0.2, 0.3], "k": 3}
    )
    assert response.status_code == 200
    data = response.json()
    assert "query" in data
    assert "k" in data
    assert "results" in data
    assert "total_stored" in data
    assert len(data["results"]) == 3


def test_search_with_k_1():
    """Test search with k=1."""
    from app.store import VectorStore
    import numpy as np
    
    store = VectorStore(dimension=3)
    store.add("test_vec_1", np.array([1.0, 0.0, 0.0]), name="test 1")
    
    from app import main as main_module
    main_module.vector_store = store
    
    response = client.post(
        "/api/v1/search",
        json={"query": [1.0, 0.0, 0.0], "k": 1}
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["results"]) == 1
    assert data["k"] == 1


def test_search_stored_count():
    """Test that total_stored reflects the number of stored vectors."""
    from app.store import VectorStore
    import numpy as np
    
    store = VectorStore(dimension=3)
    store.add("test_vec", np.array([0.5, 0.5, 0.0]), name="test")
    
    from app import main as main_module
    main_module.vector_store = store
    
    response = client.post(
        "/api/v1/search",
        json={"query": [0.1, 0.2, 0.3], "k": 5}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["total_stored"] == 1


def test_search_invalid_query_dimension():
    """Test that a query with wrong dimension returns 422."""
    response = client.post(
        "/api/v1/search",
        json={"query": [1.0, 2.0], "k": 1}  # 2D instead of 3D
    )
    assert response.status_code == 422


def test_search_k_too_large():
    """Test that k > stored vectors returns available count."""
    from app.store import VectorStore
    import numpy as np
    
    store = VectorStore(dimension=3)
    store.add("test_vec", np.array([1.0, 0.0, 0.0]), name="test")
    
    from app import main as main_module
    main_module.vector_store = store
    
    response = client.post(
        "/api/v1/search",
        json={"query": [0.1, 0.2, 0.3], "k": 100}
    )
    assert response.status_code == 200
    data = response.json()
    # k=100 but only 1 stored, so should return 1
    assert len(data["results"]) <= 1
