"""
Google Gemini embedding provider.

Requires: ``google-generativeai``  (``pip install google-generativeai``)
Set env var: ``GEMINI_API_KEY`` or ``EMBEDDING_API_KEY``
"""

from __future__ import annotations

from .base import BaseEmbedder
from ..utils import get_logger

logger = get_logger(__name__)

_TASK_TYPE_DOC = "RETRIEVAL_DOCUMENT"
_TASK_TYPE_QUERY = "RETRIEVAL_QUERY"


class GeminiEmbedder(BaseEmbedder):
    """
    Embed texts using the Google Gemini Embedding API.

    Args:
        model_name:  Gemini embedding model (default: ``"models/text-embedding-004"``).
        api_key:     Google AI API key. Falls back to ``GEMINI_API_KEY`` env var.
        batch_size:  Texts per API call.
    """

    def __init__(
        self,
        model_name: str = "models/text-embedding-004",
        api_key: str | None = None,
        batch_size: int = 32,
    ) -> None:
        super().__init__(model_name, batch_size)
        self._api_key = api_key
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                import google.generativeai as genai  # noqa: PLC0415
            except ImportError as exc:
                raise ImportError(
                    "google-generativeai is required for Gemini embeddings. "
                    "Install with: pip install google-generativeai"
                ) from exc

            import os
            key = self._api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("EMBEDDING_API_KEY")
            if not key:
                raise ValueError(
                    "Gemini API key not found. Set GEMINI_API_KEY environment variable."
                )
            genai.configure(api_key=key)
            self._client = genai
            logger.info("✅ Gemini embedder configured (model: %s).", self.model_name)
        return self._client

    def embed(self, texts: list[str]) -> list[list[float]]:
        client = self._get_client()

        def _batch_embed(batch: list[str]) -> list[list[float]]:
            result = client.embed_content(
                model=self.model_name,
                content=batch,
                task_type=_TASK_TYPE_DOC,
            )
            return [e for e in result["embedding"]] if len(batch) == 1 else result["embedding"]

        # Gemini API supports batch embedding differently — embed one by one for reliability
        all_vectors: list[list[float]] = []
        for text in texts:
            result = client.embed_content(
                model=self.model_name,
                content=text,
                task_type=_TASK_TYPE_DOC,
            )
            all_vectors.append(result["embedding"])

        logger.debug("GeminiEmbedder: embedded %d texts.", len(texts))
        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        client = self._get_client()
        result = client.embed_content(
            model=self.model_name,
            content=text,
            task_type=_TASK_TYPE_QUERY,
        )
        return result["embedding"]
