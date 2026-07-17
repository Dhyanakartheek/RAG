"""
Abstract vector store and the :class:`SearchResult` data model.

Every vector store backend (ChromaDB, FAISS, Pinecone …) implements this
interface so that the rest of the pipeline is completely storage-agnostic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..chunking.base import Chunk


@dataclass
class SearchResult:
    """
    A single result from a similarity search.

    Attributes:
        chunk:  The retrieved :class:`Chunk` (includes text and metadata).
        score:  Similarity score — higher is more similar (1.0 = identical).
                For euclidean distance, this is converted to a similarity value.
    """

    chunk: Chunk
    score: float


class BaseVectorStore(ABC):
    """
    Abstract vector database.

    Implementations must persist data across sessions — that is, after
    calling ``add()`` and ``persist()``, a subsequent call to ``load()``
    must make the data searchable again without re-indexing.
    """

    @abstractmethod
    def add(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None:
        """
        Store chunks and their pre-computed embeddings.

        Args:
            chunks:     List of :class:`Chunk` objects to store.
            embeddings: Parallel list of embedding vectors.

        Raises:
            ValueError: If ``len(chunks) != len(embeddings)``.
        """

    @abstractmethod
    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[SearchResult]:
        """
        Find the ``top_k`` most similar chunks to ``query_embedding``.

        Args:
            query_embedding: Embedding vector of the user's query.
            top_k:           Number of results to return.

        Returns:
            List of :class:`SearchResult` ordered by descending similarity.
        """

    @abstractmethod
    def persist(self) -> None:
        """Persist the store to disk (no-op for databases that auto-persist)."""

    @abstractmethod
    def load(self) -> None:
        """Load a previously persisted store from disk."""

    @abstractmethod
    def count(self) -> int:
        """Return the total number of chunks currently stored."""

    @abstractmethod
    def clear(self) -> None:
        """Delete all stored chunks and embeddings."""
