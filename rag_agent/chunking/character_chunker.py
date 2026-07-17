"""Character-based chunker — splits on raw character count."""

from __future__ import annotations

from ..utils import generate_id
from .base import BaseChunker, Chunk


class CharacterChunker(BaseChunker):
    """
    Split text into fixed-size character windows with overlap.

    This is the simplest strategy: it ignores word/sentence/paragraph
    boundaries and slices the raw character stream at ``chunk_size``
    intervals. Useful as a fast, dependency-free baseline.

    Args:
        chunk_size:    Number of characters per chunk.
        chunk_overlap: Number of characters to repeat at the start of
                       each subsequent chunk.
    """

    def chunk(self, text: str, source: str = "") -> list[Chunk]:
        chunks: list[Chunk] = []
        step = self.chunk_size - self.chunk_overlap
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    Chunk(
                        id=generate_id("chunk"),
                        text=chunk_text,
                        source=source,
                    )
                )
            start += step

        return chunks
