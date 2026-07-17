"""
ChromaDB vector store — the default local backend.

ChromaDB is a zero-infrastructure, fully embedded vector database that
persists data to disk automatically. It can be promoted to a production
self-hosted server or ChromaDB Cloud without changing any pipeline code.

Requires: ``chromadb``  (``pip install chromadb``)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import BaseVectorStore, SearchResult
from ..chunking.base import Chunk
from ..metadata.base import ChunkMetadata
from ..utils import get_logger

logger = get_logger(__name__)


class ChromaStore(BaseVectorStore):
    """
    Persist and search chunks using a local ChromaDB collection.

    Args:
        persist_directory:  Directory where ChromaDB stores its data files.
        collection_name:    Name of the ChromaDB collection.
    """

    def __init__(
        self,
        persist_directory: str = "./vector_store",
        collection_name: str = "rag_knowledge_base",
    ) -> None:
        self.persist_directory = str(Path(persist_directory).resolve())
        self.collection_name = collection_name
        self._client = None
        self._collection = None

    # ------------------------------------------------------------------
    # Lazy initialisation
    # ------------------------------------------------------------------

    def _get_collection(self):
        if self._collection is None:
            try:
                import chromadb  # noqa: PLC0415
            except ImportError as exc:
                raise ImportError(
                    "chromadb is required for the default vector store. "
                    "Install with: pip install chromadb"
                ) from exc

            self._client = chromadb.PersistentClient(path=self.persist_directory)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                "✅ ChromaDB collection '%s' ready (path: %s, items: %d).",
                self.collection_name,
                self.persist_directory,
                self._collection.count(),
            )
        return self._collection

    # ------------------------------------------------------------------
    # BaseVectorStore implementation
    # ------------------------------------------------------------------

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks but {len(embeddings)} embeddings."
            )

        collection = self._get_collection()

        ids = [c.id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas: list[dict[str, Any]] = []

        for chunk in chunks:
            if chunk.metadata:
                meta = chunk.metadata.to_dict()
                # ChromaDB requires all metadata values to be str/int/float/bool
                meta = {k: v for k, v in meta.items() if isinstance(v, (str, int, float, bool))}
            else:
                meta = {"source": chunk.source}
            metadatas.append(meta)

        # Upsert — safe for re-indexing
        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        logger.info("💾 Stored %d chunks in ChromaDB.", len(chunks))

    def search(
        self, query_embedding: list[float], top_k: int = 5
    ) -> list[SearchResult]:
        collection = self._get_collection()

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, collection.count() or 1),
            include=["documents", "metadatas", "distances"],
        )

        search_results: list[SearchResult] = []
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        for doc, meta, distance in zip(docs, metas, distances):
            # ChromaDB returns cosine distance [0, 2]; convert to similarity [−1, 1]
            score = 1.0 - distance

            # Reconstruct minimal metadata from stored flat dict
            chunk_meta = None
            if meta:
                try:
                    chunk_meta = ChunkMetadata(
                        chunk_id=meta.get("chunk_id", ""),
                        chunk_index=int(meta.get("chunk_index", 0)),
                        source=meta.get("source", ""),
                        document_name=meta.get("document_name", ""),
                        page_number=meta.get("page_number"),
                        chunk_strategy=meta.get("chunk_strategy", ""),
                        chunk_size=int(meta.get("chunk_size", 0)),
                        char_count=int(meta.get("char_count", 0)),
                        word_count=int(meta.get("word_count", 0)),
                        creation_time=meta.get("creation_time", ""),
                    )
                except Exception:
                    chunk_meta = None

            chunk = Chunk(
                id=meta.get("chunk_id", ""),
                text=doc,
                source=meta.get("source", ""),
                metadata=chunk_meta,
            )
            search_results.append(SearchResult(chunk=chunk, score=score))

        return search_results

    def persist(self) -> None:
        # ChromaDB PersistentClient auto-persists on every write
        logger.debug("ChromaDB: data is auto-persisted (no explicit flush needed).")

    def load(self) -> None:
        # Triggers lazy initialisation which opens the existing on-disk collection
        self._get_collection()

    def count(self) -> int:
        return self._get_collection().count()

    def clear(self) -> None:
        collection = self._get_collection()
        all_ids = collection.get()["ids"]
        if all_ids:
            collection.delete(ids=all_ids)
        logger.info("🗑  ChromaDB collection cleared (%d items removed).", len(all_ids))
