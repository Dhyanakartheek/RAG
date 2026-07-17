"""
FAISS vector store — optional high-performance backend.

FAISS (Facebook AI Similarity Search) provides extremely fast similarity
search, especially for large collections (millions of vectors). Unlike
ChromaDB, FAISS is a pure vector index — it doesn't store text, so we
maintain a parallel JSON sidecar file for chunk data.

Requires: ``faiss-cpu``  (``pip install faiss-cpu``)
          or ``faiss-gpu`` for GPU acceleration.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

from .base import BaseVectorStore, SearchResult
from ..chunking.base import Chunk
from ..metadata.base import ChunkMetadata
from ..utils import get_logger, euclidean_similarity, cosine_similarity

logger = get_logger(__name__)


class FAISSStore(BaseVectorStore):
    """
    FAISS flat L2 index with a JSON sidecar for chunk text and metadata.

    Args:
        persist_directory:  Directory to store the FAISS index and sidecar.
        collection_name:    Base name for saved files.
    """

    def __init__(
        self,
        persist_directory: str = "./vector_store",
        collection_name: str = "rag_knowledge_base",
    ) -> None:
        self.persist_directory = Path(persist_directory).resolve()
        self.collection_name = collection_name
        self._index = None
        self._chunks: list[dict[str, Any]] = []  # parallel to FAISS index rows
        self._dim: int | None = None

    @property
    def _index_path(self) -> Path:
        return self.persist_directory / f"{self.collection_name}.faiss"

    @property
    def _sidecar_path(self) -> Path:
        return self.persist_directory / f"{self.collection_name}.json"

    def _get_index(self, dim: int | None = None):
        if self._index is None:
            try:
                import faiss  # noqa: PLC0415
            except ImportError as exc:
                raise ImportError(
                    "faiss-cpu is required for the FAISS vector store. "
                    "Install with: pip install faiss-cpu"
                ) from exc
            if dim is None:
                raise ValueError("FAISS index not initialised and no dimension provided.")
            self._dim = dim
            self._index = faiss.IndexFlatL2(dim)
        return self._index

    # ------------------------------------------------------------------
    # BaseVectorStore implementation
    # ------------------------------------------------------------------

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(f"Mismatch: {len(chunks)} chunks but {len(embeddings)} embeddings.")

        import numpy as np

        dim = len(embeddings[0])
        index = self._get_index(dim)

        vectors = np.array(embeddings, dtype="float32")
        index.add(vectors)

        for chunk, emb in zip(chunks, embeddings):
            self._chunks.append({
                "id": chunk.id,
                "text": chunk.text,
                "source": chunk.source,
                "metadata": chunk.metadata.to_dict() if chunk.metadata else {},
                "embedding": emb,
            })

        logger.info("💾 Added %d chunks to FAISS index (total: %d).", len(chunks), len(self._chunks))

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[SearchResult]:
        import numpy as np

        if self._index is None or self._index.ntotal == 0:
            logger.warning("FAISS index is empty. No results returned.")
            return []

        k = min(top_k, self._index.ntotal)
        query_vec = np.array([query_embedding], dtype="float32")
        distances, indices = self._index.search(query_vec, k)

        results: list[SearchResult] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue

            stored = self._chunks[idx]
            score = 1.0 / (1.0 + float(dist))  # convert L2 distance to similarity

            meta = stored.get("metadata", {})
            chunk_meta = None
            if meta:
                try:
                    chunk_meta = ChunkMetadata.from_dict(meta)
                except Exception:
                    pass

            chunk = Chunk(
                id=stored["id"],
                text=stored["text"],
                source=stored["source"],
                metadata=chunk_meta,
            )
            results.append(SearchResult(chunk=chunk, score=score))

        return results

    def persist(self) -> None:
        try:
            import faiss  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError("faiss-cpu required. Install with: pip install faiss-cpu") from exc

        self.persist_directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self._index_path))

        with open(self._sidecar_path, "w", encoding="utf-8") as fh:
            json.dump(self._chunks, fh, ensure_ascii=False, indent=2)

        logger.info("💾 FAISS index persisted to %s", self.persist_directory)

    def load(self) -> None:
        try:
            import faiss  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError("faiss-cpu required. Install with: pip install faiss-cpu") from exc

        if not self._index_path.exists():
            logger.warning("FAISS index file not found at %s. Starting fresh.", self._index_path)
            return

        self._index = faiss.read_index(str(self._index_path))

        if self._sidecar_path.exists():
            with open(self._sidecar_path, "r", encoding="utf-8") as fh:
                self._chunks = json.load(fh)

        logger.info(
            "✅ FAISS index loaded: %d vectors from %s.",
            self._index.ntotal, self.persist_directory,
        )

    def count(self) -> int:
        return self._index.ntotal if self._index else 0

    def clear(self) -> None:
        self._index = None
        self._chunks = []
        self._dim = None
        if self._index_path.exists():
            self._index_path.unlink()
        if self._sidecar_path.exists():
            self._sidecar_path.unlink()
        logger.info("🗑  FAISS index cleared.")
