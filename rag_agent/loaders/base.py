"""
Abstract base for all document loaders.

Each concrete loader is responsible for:
  1. Reading raw bytes from the file.
  2. Extracting plain text (with best-effort page awareness for PDFs/DOCX).
  3. Returning a :class:`LoadedDocument` that the pipeline uses downstream.

To add a new file type, subclass :class:`BaseLoader` and implement ``load()``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class LoadedDocument:
    """
    The output produced by any :class:`BaseLoader` implementation.

    Attributes:
        text:           Full extracted text of the document (UTF-8).
        source:         Absolute path to the source file.
        document_name:  File name with extension (e.g. ``"report.pdf"``).
        file_type:      Extension without dot (``"pdf"``, ``"txt"`` …).
        file_size_bytes: Raw file size in bytes.
        total_pages:    Page count if the format supports pages; ``None`` otherwise.
        extra:          Loader-specific extras (e.g. author, title from PDF metadata).
    """

    text: str
    source: str
    document_name: str
    file_type: str
    file_size_bytes: int = 0
    total_pages: Optional[int] = None
    extra: dict[str, Any] = field(default_factory=dict)


class BaseLoader(ABC):
    """
    Abstract document loader.

    Subclasses must implement :meth:`load`.

    Args:
        file_path: Path to the document to load.
    """

    def __init__(self, file_path: str) -> None:
        self.file_path = Path(file_path).resolve()
        if not self.file_path.exists():
            raise FileNotFoundError(f"Document not found: {self.file_path}")

    @abstractmethod
    def load(self) -> LoadedDocument:
        """
        Load the document and return extracted text + metadata.

        Returns:
            A :class:`LoadedDocument` instance.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file cannot be parsed.
        """

    # ------------------------------------------------------------------
    # Shared helpers available to all subclasses
    # ------------------------------------------------------------------

    def _file_size(self) -> int:
        """Return the file size in bytes."""
        return self.file_path.stat().st_size

    def _document_name(self) -> str:
        """Return the file's name (base name with extension)."""
        return self.file_path.name

    def _file_type(self) -> str:
        """Return the lowercase extension without the leading dot."""
        return self.file_path.suffix.lstrip(".").lower()
