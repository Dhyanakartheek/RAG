"""
Embedder factory — maps provider names to :class:`BaseEmbedder` instances.

Usage::

    from rag_agent.embeddings import get_embedder
    from rag_agent.config import load_settings

    settings = load_settings()
    embedder = get_embedder(settings.embedding)
    vectors = embedder.embed(["Hello world", "RAG is powerful"])
"""

from __future__ import annotations

from ..config.settings import EmbeddingConfig
from ..utils import get_logger
from .base import BaseEmbedder

logger = get_logger(__name__)


def get_embedder(config: EmbeddingConfig) -> BaseEmbedder:
    """
    Instantiate and return the embedder specified by ``config.provider``.

    Args:
        config: An :class:`EmbeddingConfig` instance from the central settings.

    Returns:
        A fully configured :class:`BaseEmbedder` subclass.

    Raises:
        ValueError: If ``config.provider`` is not a recognised value.
    """
    provider = config.provider.lower()
    logger.debug("Building embedder: provider=%s, model=%s", provider, config.model_name)

    if provider == "local":
        from .local_embedder import LocalEmbedder  # noqa: PLC0415
        return LocalEmbedder(
            model_name=config.model_name,
            batch_size=config.batch_size,
        )

    elif provider == "gemini":
        from .gemini_embedder import GeminiEmbedder  # noqa: PLC0415
        return GeminiEmbedder(
            model_name=config.model_name or "models/text-embedding-004",
            api_key=config.api_key,
            batch_size=config.batch_size,
        )

    elif provider == "openai":
        from .openai_embedder import OpenAIEmbedder  # noqa: PLC0415
        return OpenAIEmbedder(
            model_name=config.model_name or "text-embedding-3-small",
            api_key=config.api_key,
            batch_size=config.batch_size,
        )

    elif provider == "azure":
        from .azure_embedder import AzureEmbedder  # noqa: PLC0415
        return AzureEmbedder(
            model_name=config.model_name or config.azure_deployment or "text-embedding-ada-002",
            api_key=config.api_key,
            azure_endpoint=config.azure_endpoint,
            api_version=config.azure_api_version,
            batch_size=config.batch_size,
        )

    else:
        raise ValueError(
            f"Unknown embedding provider: '{provider}'. "
            "Valid options: local, gemini, openai, azure."
        )
