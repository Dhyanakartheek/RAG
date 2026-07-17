"""
Local embedding model via ``sentence-transformers``.

This is the **default provider** — it requires no API key and runs entirely
on the local machine (CPU or GPU). Ideal for development, testing, and
air-gapped environments.

Requires: ``sentence-transformers``  (``pip install sentence-transformers``)
"""

from __future__ import annotations

from .base import BaseEmbedder
from ..utils import get_logger

logger = get_logger(__name__)


class LocalEmbedder(BaseEmbedder):
    """
    Embed texts using a local ``sentence-transformers`` model.

    Args:
        model_name:  HuggingFace model ID (default: ``"all-MiniLM-L6-v2"``).
                     Other good options: ``"all-mpnet-base-v2"``,
                     ``"BAAI/bge-small-en-v1.5"``.
        batch_size:  Texts per inference call.
        device:      ``"cpu"`` or ``"cuda"`` (auto-detected if ``None``).
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        super().__init__(model_name, batch_size)
        self._model = None
        self._device = device

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer  # noqa: PLC0415
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for local embeddings. "
                    "Install with: pip install sentence-transformers"
                ) from exc

            logger.info(
                "🔄 Loading local embedding model: %s", self.model_name
            )
            self._model = SentenceTransformer(
                self.model_name,
                device=self._device,
            )
            logger.info("✅ Local embedding model loaded.")
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document chunks in batches."""
        model = self._get_model()
        logger.debug("Embedding %d texts (local)…", len(texts))
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        model = self._get_model()
        vector = model.encode([text], show_progress_bar=False, convert_to_numpy=True)
        return vector[0].tolist()
