"""
Semantic chunker — groups semantically similar sentences into chunks.

# TODO (v2): Full implementation
#
# The semantic chunker uses embedding similarity between consecutive sentences
# to decide where to break the text. Sentences that are semantically similar
# stay in the same chunk; a sharp drop in similarity signals a topic boundary.
#
# Planned pipeline:
#   1. Sentence tokenization (NLTK)
#   2. Embed each sentence (uses the configured BaseEmbedder)
#   3. Compute cosine similarity between consecutive sentence embeddings
#   4. Detect "breakpoints" where similarity drops below a threshold
#   5. Group sentences between breakpoints into chunks
#   6. Merge very small groups with neighbours (min_chunk_chars guard)
#
# Why deferred to v2:
#   - Requires the embedding model to be initialised before chunking,
#     which creates a circular dependency in the pipeline boot sequence.
#   - Adds significant latency for large documents (one embedding call
#     per sentence).
#   - Needs careful threshold tuning per domain / embedding model.
#
# References:
#   - Greg Kamradt's "5 Levels of Text Splitting" (YouTube, 2023)
#   - LangChain SemanticChunker implementation

from .base import BaseChunker, Chunk
from ..utils import get_logger

logger = get_logger(__name__)


class SemanticChunker(BaseChunker):
    """
    Semantic chunker (stub — v2 implementation pending).

    Falls back to :class:`RecursiveChunker` behaviour until the full
    semantic implementation is added in v2.
    """

    def chunk(self, text: str, source: str = "") -> list[Chunk]:
        logger.warning(
            "SemanticChunker is not yet implemented. "
            "Falling back to RecursiveChunker. "
            "See chunking/semantic_chunker.py for the v2 roadmap."
        )
        from .recursive_chunker import RecursiveChunker  # noqa: PLC0415

        fallback = RecursiveChunker(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        return fallback.chunk(text, source)
