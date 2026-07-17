"""
Recursive chunker — the recommended default strategy.

Inspired by LangChain's ``RecursiveCharacterTextSplitter``, this chunker
tries a sequence of separators in priority order:

  1. Double newline (paragraph boundary)
  2. Single newline (line boundary)
  3. Period + space (sentence boundary)
  4. Space (word boundary)
  5. Empty string (character-level fallback)

The result is chunks that respect document structure as much as possible,
only falling back to finer granularity when a segment is still too large.
This makes it the best general-purpose chunking strategy for most RAG pipelines.
"""

from __future__ import annotations

from ..utils import generate_id, get_logger
from .base import BaseChunker, Chunk

logger = get_logger(__name__)

# Separator priority list (tried in order)
_DEFAULT_SEPARATORS: list[str] = ["\n\n", "\n", ". ", " ", ""]


class RecursiveChunker(BaseChunker):
    """
    Recursive character-level text splitter.

    Args:
        chunk_size:    Maximum characters per chunk.
        chunk_overlap: Characters repeated between consecutive chunks.
        separators:    Ordered list of separators to try. Defaults to
                       ``["\\n\\n", "\\n", ". ", " ", ""]``.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separators: list[str] | None = None,
    ) -> None:
        super().__init__(chunk_size, chunk_overlap)
        self.separators = separators if separators is not None else _DEFAULT_SEPARATORS

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk(self, text: str, source: str = "") -> list[Chunk]:
        raw_splits = self._split(text, self.separators)
        merged = self._merge(raw_splits)

        chunks = [
            Chunk(id=generate_id("chunk"), text=s, source=source)
            for s in merged
            if s.strip()
        ]

        logger.debug(
            "RecursiveChunker: %d chars → %d chunks (size=%d, overlap=%d)",
            len(text),
            len(chunks),
            self.chunk_size,
            self.chunk_overlap,
        )
        return chunks

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _split(self, text: str, separators: list[str]) -> list[str]:
        """
        Recursively split ``text`` using the first separator that produces
        segments that fit within ``chunk_size``. If any segment is still too
        large, recurse with the remaining separators.
        """
        if not separators:
            # Fallback: character-level split
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size - self.chunk_overlap)]

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            splits = list(text)
        else:
            splits = text.split(sep)

        good: list[str] = []
        for piece in splits:
            piece = piece.strip()
            if not piece:
                continue
            if len(piece) <= self.chunk_size:
                good.append(piece)
            else:
                # Piece still too large — recurse with finer separator
                good.extend(self._split(piece, remaining_seps))

        return good

    def _merge(self, splits: list[str]) -> list[str]:
        """
        Greedily merge small splits into chunks of at most ``chunk_size``
        characters, with ``chunk_overlap`` characters of shared context.
        """
        chunks: list[str] = []
        current_parts: list[str] = []
        current_len = 0

        for piece in splits:
            piece_len = len(piece)
            if current_len + piece_len > self.chunk_size and current_parts:
                # Flush current chunk
                chunks.append(" ".join(current_parts))
                # Keep overlap: drop parts from the front until we're within overlap budget
                while current_parts and current_len > self.chunk_overlap:
                    removed = current_parts.pop(0)
                    current_len -= len(removed) + 1  # +1 for the space

            current_parts.append(piece)
            current_len += piece_len + 1

        if current_parts:
            chunks.append(" ".join(current_parts))

        return chunks
