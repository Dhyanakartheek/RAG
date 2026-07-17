"""
Abstract base for all embedding providers.

The embedding module is completely independent of the LLM module —
you can mix and match (e.g. local embeddings + Gemini LLM).

To add a new provider, subclass :class:`BaseEmbedder` and implement
``embed()`` and ``embed_query()``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseEmbedder(ABC):
    """
    Abstract embedding provider.

    Args:
        model_name:  Name / identifier of the embedding model.
        batch_size:  Maximum texts to embed per API call.
    """

    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of texts (document chunks).

        Args:
            texts: List of strings to embed.

        Returns:
            List of embedding vectors, one per input text.
            All vectors must have the same dimension.
        """

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """
        Embed a single query string.

        Some providers use a different model variant / instruction prefix
        for queries vs. documents — this method handles that distinction.

        Args:
            text: The query to embed.

        Returns:
            A single embedding vector.
        """

    # ------------------------------------------------------------------
    # Shared batch helper
    # ------------------------------------------------------------------

    def _embed_in_batches(
        self,
        texts: list[str],
        single_embed_fn,
    ) -> list[list[float]]:
        """
        Split ``texts`` into batches of ``self.batch_size`` and call
        ``single_embed_fn(batch)`` for each batch, concatenating results.

        Args:
            texts:            Full list of texts to embed.
            single_embed_fn:  Callable that accepts a list[str] and returns
                              list[list[float]].

        Returns:
            Combined list of embedding vectors.
        """
        results: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            results.extend(single_embed_fn(batch))
        return results
