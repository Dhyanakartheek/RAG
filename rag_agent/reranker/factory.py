"""Reranker factory."""

from __future__ import annotations

from ..config.settings import RerankerConfig
from ..utils import get_logger
from .base import BaseReranker

logger = get_logger(__name__)


def get_reranker(config: RerankerConfig) -> BaseReranker:
    """
    Instantiate the reranker specified by ``config.provider``.

    Args:
        config: A :class:`RerankerConfig` from the central settings.

    Returns:
        A fully configured :class:`BaseReranker` subclass.
    """
    provider = config.provider.lower()
    logger.debug("Building reranker: provider=%s, model=%s", provider, config.model_name)

    if provider == "local":
        from .local_reranker import LocalReranker  # noqa: PLC0415
        return LocalReranker(model_name=config.model_name, top_n=config.top_n)

    else:
        raise ValueError(
            f"Unknown reranker provider: '{provider}'. "
            "Valid options: local. "
            "(Add cohere_reranker.py to extend.)"
        )
