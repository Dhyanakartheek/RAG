"""Plain-text and Markdown document loader."""

from __future__ import annotations

from .base import BaseLoader, LoadedDocument
from ..utils import get_logger, clean_text

logger = get_logger(__name__)


class TXTLoader(BaseLoader):
    """
    Load plain text (``.txt``) and Markdown (``.md``) files.

    Tries UTF-8 first, then falls back to ``latin-1`` for legacy files.
    """

    def load(self) -> LoadedDocument:
        logger.info("📄 Loading text file: %s", self.file_path.name)

        try:
            text = self.file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            logger.warning(
                "UTF-8 decoding failed for %s — retrying with latin-1.",
                self.file_path.name,
            )
            text = self.file_path.read_text(encoding="latin-1")

        text = clean_text(text)
        logger.info(
            "✅ Text file loaded: %d characters.", len(text)
        )

        return LoadedDocument(
            text=text,
            source=str(self.file_path),
            document_name=self._document_name(),
            file_type=self._file_type(),
            file_size_bytes=self._file_size(),
            total_pages=None,
        )
