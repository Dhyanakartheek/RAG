"""
Local cross-encoder reranker using ``sentence-transformers``.

Uses a cross-encoder model (query + document scored jointly) to re-rank
candidate chunks retrieved by the bi-encoder retriever.

Requires: ``sentence-transformers``  (``pip install sentence-transformers``)
"""

from __future__ import annotations

from .base import BaseReranker
from ..vector_db.base import SearchResult
from ..utils import get_logger

logger = get_logger(__name__)


class LocalReranker(BaseReranker):
    """
    Cross-encoder reranker running locally via ``sentence-transformers``.

    Args:
        model_name:  HuggingFace cross-encoder model ID.
                     Default: ``"cross-encoder/ms-marco-MiniLM-L-6-v2"``.
        top_n:       Number of chunks to return after reranking.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_n: int = 3,
    ) -> None:
        super().__init__(model_name, top_n)
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder  # noqa: PLC0415
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for the local reranker. "
                    "Install with: pip install sentence-transformers"
                ) from exc

            logger.info("🔄 Loading reranker model: %s", self.model_name)
            self._model = CrossEncoder(self.model_name)
            logger.info("✅ Reranker model loaded.")
        return self._model

    def rerank(self, question: str, results: list[SearchResult]) -> list[SearchResult]:
        if not results:
            return []

        model = self._get_model()
        pairs = [[question, r.chunk.text] for r in results]
        scores = model.predict(pairs)

        scored = sorted(
            zip(results, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        top_results = [r for r, _ in scored[: self.top_n]]
        # Update scores with cross-encoder scores
        for (r, score) in scored[: self.top_n]:
            r.score = float(score)

        logger.info(
            "🔁 Reranker: %d → %d chunks. Top score: %.4f",
            len(results), len(top_results),
            top_results[0].score if top_results else 0.0,
        )
        return top_results
