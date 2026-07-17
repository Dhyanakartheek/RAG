"""
Chunker factory — maps strategy names to :class:`BaseChunker` instances.

Usage::

    from rag_agent.chunking import get_chunker
    from rag_agent.config import load_settings

    settings = load_settings()
    chunker = get_chunker(settings.chunking)
    chunks = chunker.chunk(text, source="report.pdf")
"""

from __future__ import annotations

from ..config.settings import ChunkingConfig
from ..utils import get_logger
from .base import BaseChunker

logger = get_logger(__name__)


def get_chunker(config: ChunkingConfig) -> BaseChunker:
    """
    Instantiate and return the chunker specified by ``config.strategy``.

    Args:
        config: A :class:`ChunkingConfig` instance from the central settings.

    Returns:
        A fully configured :class:`BaseChunker` subclass.

    Raises:
        ValueError: If ``config.strategy`` is not a recognised value.
    """
    strategy = config.strategy.lower()
    size = config.chunk_size
    overlap = config.chunk_overlap

    logger.debug(
        "Building chunker: strategy=%s, size=%d, overlap=%d",
        strategy, size, overlap,
    )

    if strategy == "character":
        from .character_chunker import CharacterChunker  # noqa: PLC0415
        return CharacterChunker(chunk_size=size, chunk_overlap=overlap)

    elif strategy == "token":
        from .token_chunker import TokenChunker  # noqa: PLC0415
        return TokenChunker(chunk_size=size, chunk_overlap=overlap)

    elif strategy == "sentence":
        from .sentence_chunker import SentenceChunker  # noqa: PLC0415
        # For sentence chunking, chunk_size means number of sentences
        return SentenceChunker(
            chunk_size=max(1, size // 100),   # heuristic: ~100 chars/sentence
            chunk_overlap=max(0, overlap // 100),
        )

    elif strategy == "paragraph":
        from .paragraph_chunker import ParagraphChunker  # noqa: PLC0415
        return ParagraphChunker(chunk_size=size, chunk_overlap=overlap)

    elif strategy == "recursive":
        from .recursive_chunker import RecursiveChunker  # noqa: PLC0415
        return RecursiveChunker(chunk_size=size, chunk_overlap=overlap)

    elif strategy == "semantic":
        from .semantic_chunker import SemanticChunker  # noqa: PLC0415
        return SemanticChunker(chunk_size=size, chunk_overlap=overlap)

    else:
        raise ValueError(
            f"Unknown chunking strategy: '{strategy}'. "
            "Valid options: character, token, sentence, paragraph, recursive, semantic."
        )
