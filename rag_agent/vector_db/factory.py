"""Vector store factory."""

from __future__ import annotations

from ..config.settings import VectorDBConfig
from ..utils import get_logger
from .base import BaseVectorStore

logger = get_logger(__name__)


def get_vector_store(config: VectorDBConfig) -> BaseVectorStore:
    """
    Instantiate and return the vector store specified by ``config.backend``.

    Args:
        config: A :class:`VectorDBConfig` instance from the central settings.

    Returns:
        A fully configured :class:`BaseVectorStore` subclass.

    Raises:
        ValueError: If ``config.backend`` is not a recognised value.
    """
    backend = config.backend.lower()
    logger.debug(
        "Building vector store: backend=%s, dir=%s",
        backend, config.persist_directory,
    )

    if backend == "chroma":
        from .chroma_store import ChromaStore  # noqa: PLC0415
        return ChromaStore(
            persist_directory=config.persist_directory,
            collection_name=config.collection_name,
        )

    elif backend == "faiss":
        from .faiss_store import FAISSStore  # noqa: PLC0415
        return FAISSStore(
            persist_directory=config.persist_directory,
            collection_name=config.collection_name,
        )

    else:
        raise ValueError(
            f"Unknown vector store backend: '{backend}'. "
            "Valid options: chroma, faiss."
        )
