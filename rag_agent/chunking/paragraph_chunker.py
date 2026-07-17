"""
Paragraph-based chunker — splits on blank lines (double newlines).

Paragraph chunking works well for structured documents (reports, articles,
documentation) where each paragraph already represents a coherent idea.
"""

from __future__ import annotations

from ..utils import generate_id, get_logger
from .base import BaseChunker, Chunk

logger = get_logger(__name__)


class ParagraphChunker(BaseChunker):
    """
    Split text at double-newline (paragraph) boundaries.

    Small paragraphs below ``min_paragraph_chars`` are merged with the
    next paragraph so that very short fragments don't become useless chunks.
    Paragraphs that exceed ``chunk_size`` characters are split further using
    a simple character-based fallback.

    Args:
        chunk_size:            Maximum characters per chunk.
        chunk_overlap:         Unused for paragraph chunking (kept for API
                               compatibility — overlap across paragraph boundaries
                               doesn't make linguistic sense).
        min_paragraph_chars:   Paragraphs shorter than this are merged
                               with the next one.
    """

    def __init__(
        self,
        chunk_size: int = 1024,
        chunk_overlap: int = 0,
        min_paragraph_chars: int = 100,
    ) -> None:
        super().__init__(chunk_size, chunk_overlap)
        self.min_paragraph_chars = min_paragraph_chars

    def chunk(self, text: str, source: str = "") -> list[Chunk]:
        import re

        raw_paragraphs = re.split(r"\n\s*\n", text)
        raw_paragraphs = [p.strip() for p in raw_paragraphs if p.strip()]

        # Merge tiny paragraphs with the next one
        merged: list[str] = []
        buffer = ""
        for para in raw_paragraphs:
            if buffer:
                buffer = buffer + "\n\n" + para
            else:
                buffer = para

            if len(buffer) >= self.min_paragraph_chars:
                merged.append(buffer)
                buffer = ""

        if buffer:
            merged.append(buffer)

        # Further split paragraphs that exceed chunk_size
        chunks: list[Chunk] = []
        for para in merged:
            if len(para) <= self.chunk_size:
                chunks.append(
                    Chunk(id=generate_id("chunk"), text=para, source=source)
                )
            else:
                # Character-based fallback for oversized paragraphs
                step = self.chunk_size - self.chunk_overlap
                start = 0
                while start < len(para):
                    piece = para[start : start + self.chunk_size].strip()
                    if piece:
                        chunks.append(
                            Chunk(id=generate_id("chunk"), text=piece, source=source)
                        )
                    start += step

        logger.debug(
            "ParagraphChunker: %d paragraphs → %d chunks",
            len(merged),
            len(chunks),
        )
        return chunks
