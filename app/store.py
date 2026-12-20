"""
In-memory vector store for the vector console.

Supports storing vectors by ID and retrieving them.
Uses numpy for vector operations.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple


class VectorStore:
    """Simple in-memory vector store.
    
    Stores vectors indexed by ID and supports:
    - Adding vectors
    - Finding nearest neighbors via cosine similarity
    - Listing all stored vectors
    """
    
    def __init__(self, dimension: int = 3):
        self.dimension = dimension
        self.vectors: Dict[str, np.ndarray] = {}
        self.names: Dict[str, str] = {}
    
    def add(self, vector_id: str, vector: np.ndarray, name: Optional[str] = None) -> None:
        """Store a vector by ID.
        
        Args:
            vector_id: Unique identifier for the vector
            vector: numpy array of shape (dimension,)
            name: Optional human-readable name
        """
        if vector_id in self.vectors:
            raise ValueError(f"Vector ID '{vector_id}' already exists")
        
        if vector.ndim != 1 or vector.shape[0] != self.dimension:
            raise ValueError(
                f"Vector must be 1D array of length {self.dimension}, "
                f"got shape {vector.shape}"
            )
        
        self.vectors[vector_id] = vector.astype(np.float64)
        if name is not None:
            self.names[vector_id] = name
    
    def get(self, vector_id: str) -> Optional[np.ndarray]:
        """Retrieve a vector by ID.
        
        Args:
            vector_id: The vector ID
            
        Returns:
            numpy array or None if not found
        """
        if vector_id not in self.vectors:
            return None
        return self.vectors[vector_id].copy()
    
    def search(
        self, 
        query: np.ndarray, 
        k: int = 5
    ) -> List[Tuple[str, float]]:
        """Find the k nearest neighbors to a query vector.
        
        Uses cosine similarity.
        
        Args:
            query: query vector of length dimension
            k: number of results to return
            
        Returns:
            List of (vector_id, similarity_score) tuples, sorted by similarity descending
        """
        if query.ndim != 1 or query.shape[0] != self.dimension:
            raise ValueError(
                f"Query must be 1D array of length {self.dimension}, "
                f"got shape {query.shape}"
            )
        
        if not self.vectors:
            return []
        
        # Compute cosine similarity: dot(query, v) / (||query|| * ||v||)
        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            raise ValueError("Query vector has zero norm")
        
        results: List[Tuple[str, float]] = []
        
        for vid, vec in self.vectors.items():
            vec_norm = np.linalg.norm(vec)
            if vec_norm == 0:
                continue
            similarity = float(np.dot(query, vec) / (query_norm * vec_norm))
            results.append((vid, similarity))
        
        # Sort by similarity descending
        results.sort(key=lambda x: x[1], reverse=True)
        
        # Return top k
        return results[:k]
    
    def list_all(self) -> List[Tuple[str, np.ndarray, Optional[str]]]:
        """List all stored vectors.
        
        Returns:
            List of (vector_id, vector, name) tuples
        """
        results = []
        for vid, vec in self.vectors.items():
            name = self.names.get(vid)
            results.append((vid, vec, name))
        return results
    
    def count(self) -> int:
        """Return the number of stored vectors."""
        return len(self.vectors)
