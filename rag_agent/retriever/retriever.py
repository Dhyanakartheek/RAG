"""
Retriever — the bridge between the user's question and the vector store.

The :class:`Retriever` embeds the user's question, runs a similarity search
against the stored chunk embeddings, and returns the most relevant chunks.

It is completely decoupled from the LLM — retrieval quality depends only
on the embedding model and the vector store.
"""

from __future__ import annotations

from ..config.settings import RetrieverConfig
from ..embeddings.base import BaseEmbedder
from ..vector_db.base import BaseVectorStore, SearchResult
from ..utils import get_logger, timer

logger = get_logger(__name__)


class Retriever:
    """
    Semantic retriever — embeds a query and searches the vector store.

    Args:
        embedder:   The :class:`BaseEmbedder` used to embed the query.
                    Must be the **same model** used to embed the documents.
        vector_store: The :class:`BaseVectorStore` to search.
        config:     :class:`RetrieverConfig` with ``top_k`` and
                    ``similarity_method`` settings.
    """

    def __init__(
        self,
        embedder: BaseEmbedder,
        vector_store: BaseVectorStore,
        config: RetrieverConfig,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.top_k = config.top_k
        self.similarity_method = config.similarity_method

    def retrieve(self, question: str) -> list[SearchResult]:
        """
        Embed ``question`` and return the top-K most relevant chunks.

        Args:
            question: The user's natural language question.

        Returns:
            List of :class:`SearchResult` ordered by descending similarity.
            Empty list if the knowledge base has no documents.
        """
        logger.info("🔍 Retrieving top-%d chunks for query: %s", self.top_k, question[:80])

        with timer("query embedding"):
            query_embedding = self.embedder.embed_query(question)

        with timer("vector search"):
            results = self.vector_store.search(
                query_embedding=query_embedding,
                top_k=self.top_k,
            )

        if not results:
            logger.warning("No chunks retrieved — knowledge base may be empty.")
            return []

        logger.info(
            "✅ Retrieved %d chunks. Top score: %.4f",
            len(results),
            results[0].score if results else 0.0,
        )

        for i, r in enumerate(results, start=1):
            logger.debug(
                "  [%d] score=%.4f | source=%s | %s…",
                i, r.score,
                r.chunk.source,
                r.chunk.text[:80].replace("\n", " "),
            )

        return results

    def retrieve_texts(self, question: str) -> list[str]:
        """
        Convenience wrapper — returns plain text strings instead of
        :class:`SearchResult` objects.

        Args:
            question: The user's natural language question.

        Returns:
            List of chunk text strings, ordered by relevance.
        """
        return [r.chunk.text for r in self.retrieve(question)]
