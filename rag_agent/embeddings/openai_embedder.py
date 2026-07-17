"""
OpenAI embedding provider.

Requires: ``openai``  (``pip install openai``)
Set env var: ``OPENAI_API_KEY`` or ``EMBEDDING_API_KEY``
"""

from __future__ import annotations

from .base import BaseEmbedder
from ..utils import get_logger

logger = get_logger(__name__)


class OpenAIEmbedder(BaseEmbedder):
    """
    Embed texts using the OpenAI Embeddings API.

    Args:
        model_name:  OpenAI embedding model
                     (default: ``"text-embedding-3-small"``).
                     Other option: ``"text-embedding-3-large"``.
        api_key:     OpenAI API key. Falls back to ``OPENAI_API_KEY`` env var.
        batch_size:  Texts per API call (OpenAI limit: 2048).
    """

    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        api_key: str | None = None,
        batch_size: int = 100,
    ) -> None:
        super().__init__(model_name, batch_size)
        self._api_key = api_key
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI  # noqa: PLC0415
            except ImportError as exc:
                raise ImportError(
                    "openai is required for OpenAI embeddings. "
                    "Install with: pip install openai"
                ) from exc

            import os
            key = self._api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("EMBEDDING_API_KEY")
            if not key:
                raise ValueError(
                    "OpenAI API key not found. Set OPENAI_API_KEY environment variable."
                )
            self._client = OpenAI(api_key=key)
            logger.info("✅ OpenAI embedder configured (model: %s).", self.model_name)
        return self._client

    def embed(self, texts: list[str]) -> list[list[float]]:
        client = self._get_client()
        results: list[list[float]] = []

        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            response = client.embeddings.create(model=self.model_name, input=batch)
            results.extend([item.embedding for item in response.data])

        logger.debug("OpenAIEmbedder: embedded %d texts.", len(texts))
        return results

    def embed_query(self, text: str) -> list[float]:
        client = self._get_client()
        response = client.embeddings.create(model=self.model_name, input=[text])
        return response.data[0].embedding
