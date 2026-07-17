"""
Azure OpenAI embedding provider.

Requires: ``openai``  (``pip install openai``)
Set env vars: ``AZURE_OPENAI_ENDPOINT``, ``AZURE_EMBEDDING_DEPLOYMENT``,
              ``OPENAI_API_KEY`` or ``EMBEDDING_API_KEY``
"""

from __future__ import annotations

from .base import BaseEmbedder
from ..utils import get_logger

logger = get_logger(__name__)


class AzureEmbedder(BaseEmbedder):
    """
    Embed texts using an Azure OpenAI embedding deployment.

    Args:
        model_name:      Deployment name on Azure OpenAI.
        api_key:         Azure OpenAI API key.
        azure_endpoint:  Your Azure OpenAI endpoint URL.
        api_version:     Azure API version string.
        batch_size:      Texts per API call.
    """

    def __init__(
        self,
        model_name: str = "text-embedding-ada-002",
        api_key: str | None = None,
        azure_endpoint: str | None = None,
        api_version: str = "2024-02-01",
        batch_size: int = 100,
    ) -> None:
        super().__init__(model_name, batch_size)
        self._api_key = api_key
        self._azure_endpoint = azure_endpoint
        self._api_version = api_version
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from openai import AzureOpenAI  # noqa: PLC0415
            except ImportError as exc:
                raise ImportError(
                    "openai is required for Azure embeddings. "
                    "Install with: pip install openai"
                ) from exc

            import os
            key = self._api_key or os.environ.get("EMBEDDING_API_KEY") or os.environ.get("OPENAI_API_KEY")
            endpoint = self._azure_endpoint or os.environ.get("AZURE_EMBEDDING_ENDPOINT") or os.environ.get("AZURE_OPENAI_ENDPOINT")

            if not key:
                raise ValueError("Azure OpenAI API key not found. Set EMBEDDING_API_KEY environment variable.")
            if not endpoint:
                raise ValueError("Azure endpoint not found. Set AZURE_OPENAI_ENDPOINT environment variable.")

            self._client = AzureOpenAI(
                api_key=key,
                azure_endpoint=endpoint,
                api_version=self._api_version,
            )
            logger.info(
                "✅ Azure embedder configured (deployment: %s, endpoint: %s).",
                self.model_name, endpoint,
            )
        return self._client

    def embed(self, texts: list[str]) -> list[list[float]]:
        client = self._get_client()
        results: list[list[float]] = []

        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            response = client.embeddings.create(model=self.model_name, input=batch)
            results.extend([item.embedding for item in response.data])

        logger.debug("AzureEmbedder: embedded %d texts.", len(texts))
        return results

    def embed_query(self, text: str) -> list[float]:
        client = self._get_client()
        response = client.embeddings.create(model=self.model_name, input=[text])
        return response.data[0].embedding
