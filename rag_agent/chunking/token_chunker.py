"""
Token-based chunker — splits on approximate token count using ``tiktoken``.

Token chunking is more meaningful than character chunking for LLMs because
it aligns with how models actually consume text.
"""

from __future__ import annotations

from ..utils import generate_id, get_logger
from .base import BaseChunker, Chunk

logger = get_logger(__name__)


class TokenChunker(BaseChunker):
    """
    Split text into overlapping windows measured in tokens.

    Uses ``tiktoken`` (OpenAI's tokeniser) with the ``cl100k_base`` encoding
    by default — this is a reasonable approximation for most modern LLMs
    including GPT-4, Claude, and Gemini.

    Requires: ``tiktoken``  (``pip install tiktoken``)

    Args:
        chunk_size:    Maximum number of tokens per chunk.
        chunk_overlap: Number of tokens to repeat between chunks.
        encoding_name: tiktoken encoding to use (default: ``"cl100k_base"``).
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        encoding_name: str = "cl100k_base",
    ) -> None:
        super().__init__(chunk_size, chunk_overlap)
        self.encoding_name = encoding_name
        self._enc = None  # Lazy-load to avoid import cost at module import

    def _get_encoding(self):
        if self._enc is None:
            try:
                import tiktoken  # noqa: PLC0415
                self._enc = tiktoken.get_encoding(self.encoding_name)
            except ImportError as exc:
                raise ImportError(
                    "tiktoken is required for token-based chunking. "
                    "Install it with: pip install tiktoken"
                ) from exc
        return self._enc

    def chunk(self, text: str, source: str = "") -> list[Chunk]:
        enc = self._get_encoding()
        all_tokens = enc.encode(text)
        chunks: list[Chunk] = []
        step = self.chunk_size - self.chunk_overlap
        start = 0

        while start < len(all_tokens):
            token_window = all_tokens[start : start + self.chunk_size]
            chunk_text = enc.decode(token_window).strip()
            if chunk_text:
                chunks.append(
                    Chunk(
                        id=generate_id("chunk"),
                        text=chunk_text,
                        source=source,
                    )
                )
            start += step

        logger.debug(
            "TokenChunker: %d tokens → %d chunks (size=%d, overlap=%d)",
            len(all_tokens),
            len(chunks),
            self.chunk_size,
            self.chunk_overlap,
        )
        return chunks
