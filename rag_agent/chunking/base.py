"""
Abstract chunker and the :class:`Chunk` data model.

Every chunking strategy (character, token, sentence …) inherits from
:class:`BaseChunker` and implements a single method: ``chunk()``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from ..metadata.base import ChunkMetadata


@dataclass
class Chunk:
    """
    A single text chunk produced by a chunking strategy.

    Attributes:
        id:       Unique chunk identifier (e.g. ``"chunk_3f2a1b4c"``).
        text:     Raw text content of the chunk.
        source:   Path to the originating document.
        metadata: Rich :class:`ChunkMetadata` — always populated when
                  ``use_metadata=True`` is set in :class:`AgentConfig`.
    """

    id: str
    text: str
    source: str
    metadata: Optional[ChunkMetadata] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict for vector DB storage."""
        return {
            "id": self.id,
            "text": self.text,
            "source": self.source,
            "metadata": self.metadata.to_dict() if self.metadata else {},
        }


class BaseChunker(ABC):
    """
    Abstract text chunker.

    All concrete chunkers receive ``chunk_size`` and ``chunk_overlap`` from
    the central :class:`ChunkingConfig` and must implement :meth:`chunk`.

    Args:
        chunk_size:    Target size of each chunk (chars, tokens, or sentences
                       depending on the strategy).
        chunk_overlap: Number of units of overlap between consecutive chunks.
    """

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be less than "
                f"chunk_size ({chunk_size})."
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def chunk(self, text: str, source: str = "") -> list[Chunk]:
        """
        Split ``text`` into a list of :class:`Chunk` objects.

        Args:
            text:   Full document text (already extracted by a loader).
            source: Path / name of the originating document (stored in each chunk).

        Returns:
            Ordered list of :class:`Chunk` objects.
        """

    # ------------------------------------------------------------------
    # Shared helper — used by most subclasses
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_overlap(units: list[str], size: int, overlap: int) -> list[str]:
        """
        Combine a flat list of units (sentences, tokens, etc.) into
        overlapping windows of ``size`` units each.

        Args:
            units:   Ordered list of atomic units (e.g. sentences).
            size:    Window size in units.
            overlap: Number of units shared between adjacent windows.

        Returns:
            List of joined strings.
        """
        if not units:
            return []

        chunks: list[str] = []
        step = max(1, size - overlap)
        start = 0

        while start < len(units):
            window = units[start : start + size]
            chunks.append(" ".join(window))
            start += step

        return chunks
