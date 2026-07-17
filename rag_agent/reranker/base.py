"""
Abstract reranker base class.

Rerankers are second-stage ranking models that re-score a small candidate
set (e.g. top-10 from retrieval) and return the top-N most relevant chunks.
They use cross-encoder models (query + document together) rather than the
bi-encoder approach used in retrieval, so they are slower but more precise.

Pipeline position:
    Question → Retriever (top-10) → Reranker → top-3 → LLM
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..vector_db.base import SearchResult


class BaseReranker(ABC):
    """
    Abstract reranker.

    Args:
        model_name:  Cross-encoder model identifier.
        top_n:       Number of chunks to return after reranking.
    """

    def __init__(self, model_name: str, top_n: int = 3) -> None:
        self.model_name = model_name
        self.top_n = top_n

    @abstractmethod
    def rerank(
        self,
        question: str,
        results: list[SearchResult],
    ) -> list[SearchResult]:
        """
        Re-score and re-rank ``results`` for ``question``.

        Args:
            question: The user's natural language question.
            results:  Candidate chunks from the retriever.

        Returns:
            Top-N :class:`SearchResult` objects, ordered by descending
            reranker score.
        """
