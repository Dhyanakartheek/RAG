"""
Sentence-based chunker — groups sentences into chunks of configurable size.

Sentence chunking respects natural language boundaries, producing chunks
that are more coherent and better suited for semantic retrieval than
character-based approaches.
"""

from __future__ import annotations

from ..utils import generate_id, get_logger
from .base import BaseChunker, Chunk

logger = get_logger(__name__)


class SentenceChunker(BaseChunker):
    """
    Split text at sentence boundaries and group them into overlapping windows.

    Sentences are detected using ``nltk.sent_tokenize``.

    Requires: ``nltk``  (``pip install nltk``)

    Args:
        chunk_size:    Number of *sentences* per chunk.
        chunk_overlap: Number of *sentences* to repeat between chunks.
        language:      NLTK language model for sentence tokenisation.
    """

    def __init__(
        self,
        chunk_size: int = 5,
        chunk_overlap: int = 1,
        language: str = "english",
    ) -> None:
        super().__init__(chunk_size, chunk_overlap)
        self.language = language
        self._ensure_nltk_data()

    @staticmethod
    def _ensure_nltk_data() -> None:
        """Download required NLTK data if not already present."""
        try:
            import nltk  # noqa: PLC0415
            try:
                nltk.data.find("tokenizers/punkt_tab")
            except LookupError:
                logger.info("Downloading NLTK punkt_tab tokeniser…")
                nltk.download("punkt_tab", quiet=True)
        except ImportError as exc:
            raise ImportError(
                "nltk is required for sentence-based chunking. "
                "Install it with: pip install nltk"
            ) from exc

    def chunk(self, text: str, source: str = "") -> list[Chunk]:
        import nltk  # noqa: PLC0415

        sentences = nltk.sent_tokenize(text, language=self.language)
        sentences = [s.strip() for s in sentences if s.strip()]

        if not sentences:
            return []

        windows = self._apply_overlap(sentences, self.chunk_size, self.chunk_overlap)

        chunks = [
            Chunk(id=generate_id("chunk"), text=w, source=source)
            for w in windows
            if w.strip()
        ]

        logger.debug(
            "SentenceChunker: %d sentences → %d chunks (size=%d, overlap=%d)",
            len(sentences),
            len(chunks),
            self.chunk_size,
            self.chunk_overlap,
        )
        return chunks
