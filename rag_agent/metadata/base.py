"""
Metadata data models for chunks and source documents.

These dataclasses are the canonical schema for all metadata flowing through
the pipeline. They are serialised to plain dicts before being stored in the
vector database so that any backend can consume them.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Optional


@dataclass
class DocumentMetadata:
    """
    Metadata captured at the document (file) level during loading.

    Attributes:
        document_name:  Human-readable file name (e.g. ``"policy.pdf"``).
        source:         Absolute or relative path to the source file.
        file_type:      Extension without the dot (e.g. ``"pdf"``, ``"txt"``).
        file_size_bytes: Raw file size in bytes.
        total_pages:    Page count (PDF/DOCX). ``None`` for plain text.
        ingestion_time: UTC timestamp when the document was loaded.
        custom:         Arbitrary extra fields the caller wants to attach.
    """

    document_name: str
    source: str
    file_type: str
    file_size_bytes: int = 0
    total_pages: Optional[int] = None
    ingestion_time: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    custom: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict (safe for JSON / vector DB storage)."""
        return asdict(self)


@dataclass
class ChunkMetadata:
    """
    Metadata attached to every individual chunk.

    Attributes:
        chunk_id:       Unique identifier for this chunk (``"chunk_3f2a1b4c"``).
        chunk_index:    Zero-based position of the chunk within its document.
        source:         Path to the originating source file.
        document_name:  Human-readable file name.
        page_number:    Page the chunk originates from (if known).
        chunk_strategy: The chunking strategy used to produce this chunk.
        chunk_size:     Configured target chunk size at the time of creation.
        char_count:     Actual character count of the chunk text.
        word_count:     Approximate word count.
        creation_time:  UTC timestamp when the chunk was created.
        custom:         Arbitrary extra fields (e.g. section title, author).
    """

    chunk_id: str
    chunk_index: int
    source: str
    document_name: str
    page_number: Optional[int] = None
    chunk_strategy: str = "unknown"
    chunk_size: int = 0
    char_count: int = 0
    word_count: int = 0
    creation_time: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    custom: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """
        Serialise to a flat dict suitable for vector DB storage.

        Note: ``custom`` is JSON-encoded as a string because most vector
        databases do not support nested dict metadata values.
        """
        import json

        d = asdict(self)
        d["custom"] = json.dumps(d["custom"])
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChunkMetadata":
        """Deserialise from a flat dict (as stored in vector DB)."""
        import json

        data = dict(data)
        if isinstance(data.get("custom"), str):
            try:
                data["custom"] = json.loads(data["custom"])
            except (json.JSONDecodeError, TypeError):
                data["custom"] = {}
        return cls(**data)
