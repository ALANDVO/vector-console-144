"""Tests for the VectorStore class."""

import numpy as np
import pytest

from app.store import VectorStore


def test_store_and_retrieve():
    """Test basic store and retrieve operations."""
    store = VectorStore(dimension=3)
    vec = np.array([1.0, 2.0, 3.0])
    store.add("v1", vec, name="test vector")
    
    retrieved = store.get("v1")
    assert retrieved is not None
    np.testing.assert_array_almost_equal(retrieved, vec)


def test_store_retrieves_none_for_missing():
    """Test that getting a missing ID returns None."""
    store = VectorStore(dimension=3)
    assert store.get("nonexistent") is None


def test_search_empty_store():
    """Test searching an empty store returns empty list."""
    store = VectorStore(dimension=3)
    result = store.search(np.array([1.0, 0.0, 0.0]), k=5)
    assert result == []


def test_search_basic():
    """Test basic search functionality with known vectors."""
    store = VectorStore(dimension=3)
    
    # Add orthogonal vectors
    store.add("v1", np.array([1.0, 0.0, 0.0]), name="x axis")
    store.add("v2", np.array([0.0, 1.0, 0.0]), name="y axis")
    store.add("v3", np.array([0.0, 0.0, 1.0]), name="z axis")
    
    # Query along x axis should find v1
    results = store.search(np.array([1.0, 0.0, 0.0]), k=1)
    assert len(results) == 1
    vid, score = results[0]
    assert vid == "v1"
    # Cosine similarity of [1,0,0] with itself is 1.0
    assert abs(score - 1.0) < 1e-10


def test_search_returns_top_k():
    """Test that search returns at most k results."""
    store = VectorStore(dimension=3)
    
    # Add 10 vectors
    for i in range(10):
        vec = np.random.RandomState(i).rand(3)
        store.add(f"v{i}", vec)
    
    results = store.search(np.array([1.0, 0.0, 0.0]), k=3)
    assert len(results) == 3


def test_search_similarity_range():
    """Test that similarity scores are in [-1, 1] range."""
    store = VectorStore(dimension=3)
    store.add("v1", np.array([1.0, 0.0, 0.0]))
    
    results = store.search(np.array([0.5, 0.5, 0.0]), k=1)
    assert len(results) == 1
    vid, score = results[0]
    assert -1.0 <= score <= 1.0


def test_search_identical_vector_max_similarity():
    """Test that a vector has similarity 1.0 with itself."""
    store = VectorStore(dimension=3)
    vec = np.array([0.2, -0.5, 0.85])
    store.add("v1", vec)
    
    results = store.search(vec, k=1)
    assert len(results) == 1
    vid, score = results[0]
    assert vid == "v1"
    # Should be exactly 1.0 for identical unit vectors
    assert abs(score - 1.0) < 1e-10


def test_vector_normalization():
    """Test that store normalizes/validates vector dimensions."""
    store = VectorStore(dimension=3)
    
    # Wrong dimension should fail
    with pytest.raises(ValueError, match="must be 1D array of length 3"):
        store.add("bad", np.array([1.0, 2.0]))  # 2D
    
    with pytest.raises(ValueError, match="must be 1D array of length 3"):
        store.add("bad", np.array([1.0, 2.0, 3.0, 4.0]))  # 4D


def test_duplicate_id_rejected():
    """Test that adding a duplicate ID raises ValueError."""
    store = VectorStore(dimension=3)
    store.add("v1", np.array([1.0, 0.0, 0.0]))
    
    with pytest.raises(ValueError, match="already exists"):
        store.add("v1", np.array([0.0, 1.0, 0.0]))


def test_search_zero_query():
    """Test that zero-norm query raises error."""
    store = VectorStore(dimension=3)
    store.add("v1", np.array([1.0, 0.0, 0.0]))
    
    with pytest.raises(ValueError, match="zero norm"):
        store.search(np.array([0.0, 0.0, 0.0]), k=1)
