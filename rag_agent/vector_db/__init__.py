"""Vector database package — persistent chunk storage and similarity search."""

from .base import BaseVectorStore, SearchResult
from .factory import get_vector_store

__all__ = ["BaseVectorStore", "SearchResult", "get_vector_store"]
