"""DOCX document loader — uses ``python-docx`` for text extraction."""

from __future__ import annotations

from .base import BaseLoader, LoadedDocument
from ..utils import get_logger, clean_text

logger = get_logger(__name__)


class DOCXLoader(BaseLoader):
    """
    Load and extract text from Microsoft Word (``.docx``) files.

    Requires: ``python-docx``  (``pip install python-docx``)

    Extracts paragraph text in order. Tables are rendered as
    tab-separated rows so that structured content is not silently lost.
    """

    def load(self) -> LoadedDocument:
        try:
            import docx  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "python-docx is required to load DOCX files. "
                "Install it with: pip install python-docx"
            ) from exc

        logger.info("📄 Loading DOCX: %s", self.file_path.name)

        doc = docx.Document(str(self.file_path))
        parts: list[str] = []

        # Core paragraphs
        for para in doc.paragraphs:
            if para.text.strip():
                parts.append(para.text.strip())

        # Tables — render cells as tab-separated rows
        for table in doc.tables:
            for row in table.rows:
                row_text = "\t".join(
                    cell.text.strip() for cell in row.cells if cell.text.strip()
                )
                if row_text:
                    parts.append(row_text)

        # Core properties (author, title …)
        extra: dict = {}
        try:
            props = doc.core_properties
            if props.title:
                extra["title"] = props.title
            if props.author:
                extra["author"] = props.author
        except Exception:
            pass

        full_text = clean_text("\n\n".join(parts))
        logger.info(
            "✅ DOCX loaded: %d paragraphs, %d characters.",
            len(doc.paragraphs),
            len(full_text),
        )

        return LoadedDocument(
            text=full_text,
            source=str(self.file_path),
            document_name=self._document_name(),
            file_type=self._file_type(),
            file_size_bytes=self._file_size(),
            total_pages=None,
            extra=extra,
        )
