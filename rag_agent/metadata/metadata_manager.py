"""
MetadataManager — builds and enriches chunk metadata throughout the pipeline.

Responsibilities:
  - Create :class:`ChunkMetadata` objects for each chunk after splitting.
  - Enrich metadata with document-level information from the loader.
  - Provide a simple registry of all documents ingested in a session.
"""

from __future__ import annotations

from typing import Any, Optional

from .base import ChunkMetadata, DocumentMetadata
from ..utils import get_logger, generate_id

logger = get_logger(__name__)


class MetadataManager:
    """
    Centralised metadata factory and registry for a RAG pipeline session.

    Usage::

        manager = MetadataManager()

        # Register document metadata from a loader
        doc_meta = manager.register_document(
            document_name="policy.pdf",
            source="/docs/policy.pdf",
            file_type="pdf",
            file_size_bytes=204800,
            total_pages=12,
        )

        # Build chunk metadata after chunking
        chunk_meta = manager.build_chunk_metadata(
            chunk_text="The policy states...",
            chunk_index=0,
            doc_meta=doc_meta,
            chunk_strategy="recursive",
            chunk_size=512,
        )
    """

    def __init__(self) -> None:
        # Registry of all documents processed in this session
        self._documents: list[DocumentMetadata] = []

    # ------------------------------------------------------------------
    # Document registration
    # ------------------------------------------------------------------

    def register_document(
        self,
        document_name: str,
        source: str,
        file_type: str,
        file_size_bytes: int = 0,
        total_pages: Optional[int] = None,
        custom: Optional[dict[str, Any]] = None,
    ) -> DocumentMetadata:
        """
        Register a newly loaded document and return its metadata object.

        Args:
            document_name:  File name (e.g. ``"report.pdf"``).
            source:         Full path to the file.
            file_type:      Extension without dot (``"pdf"``, ``"txt"``).
            file_size_bytes: File size in bytes.
            total_pages:    Page count if known (PDF / DOCX).
            custom:         Extra key-value pairs to attach.

        Returns:
            A :class:`DocumentMetadata` instance stored in the registry.
        """
        doc_meta = DocumentMetadata(
            document_name=document_name,
            source=source,
            file_type=file_type,
            file_size_bytes=file_size_bytes,
            total_pages=total_pages,
            custom=custom or {},
        )
        self._documents.append(doc_meta)
        logger.info(
            "📄 Registered document: %s (%s, %d bytes, pages=%s)",
            document_name,
            file_type,
            file_size_bytes,
            total_pages,
        )
        return doc_meta

    # ------------------------------------------------------------------
    # Chunk metadata construction
    # ------------------------------------------------------------------

    def build_chunk_metadata(
        self,
        chunk_text: str,
        chunk_index: int,
        doc_meta: DocumentMetadata,
        chunk_strategy: str = "unknown",
        chunk_size: int = 0,
        page_number: Optional[int] = None,
        custom: Optional[dict[str, Any]] = None,
    ) -> ChunkMetadata:
        """
        Build a :class:`ChunkMetadata` for a single chunk.

        Args:
            chunk_text:     The raw text content of the chunk.
            chunk_index:    Zero-based position within the document.
            doc_meta:       Parent :class:`DocumentMetadata`.
            chunk_strategy: Name of the chunking strategy used.
            chunk_size:     Configured target chunk size.
            page_number:    Page this chunk came from (if available).
            custom:         Extra fields to attach.

        Returns:
            A populated :class:`ChunkMetadata` instance.
        """
        return ChunkMetadata(
            chunk_id=generate_id("chunk"),
            chunk_index=chunk_index,
            source=doc_meta.source,
            document_name=doc_meta.document_name,
            page_number=page_number,
            chunk_strategy=chunk_strategy,
            chunk_size=chunk_size,
            char_count=len(chunk_text),
            word_count=len(chunk_text.split()),
            custom={**doc_meta.custom, **(custom or {})},
        )

    # ------------------------------------------------------------------
    # Registry queries
    # ------------------------------------------------------------------

    @property
    def documents(self) -> list[DocumentMetadata]:
        """All documents registered in the current session."""
        return list(self._documents)

    def summary(self) -> dict[str, Any]:
        """Return a summary dict of the current session's ingestion stats."""
        return {
            "total_documents": len(self._documents),
            "documents": [d.document_name for d in self._documents],
        }
