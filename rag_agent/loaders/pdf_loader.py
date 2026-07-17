"""PDF document loader — uses ``pypdf`` for text extraction."""

from __future__ import annotations

from .base import BaseLoader, LoadedDocument
from ..utils import get_logger, clean_text

logger = get_logger(__name__)


class PDFLoader(BaseLoader):
    """
    Load and extract text from PDF files.

    Requires: ``pypdf``  (``pip install pypdf``)

    Page text is joined with ``\\n\\n`` so that paragraph structure is
    preserved as much as possible.
    """

    def load(self) -> LoadedDocument:
        try:
            import pypdf  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "pypdf is required to load PDF files. "
                "Install it with: pip install pypdf"
            ) from exc

        logger.info("📄 Loading PDF: %s", self.file_path.name)

        pages_text: list[str] = []
        pdf_extra: dict = {}

        with open(self.file_path, "rb") as fh:
            reader = pypdf.PdfReader(fh)
            total_pages = len(reader.pages)

            # Capture PDF metadata (title, author, etc.)
            if reader.metadata:
                pdf_extra = {
                    k.lstrip("/"): str(v)
                    for k, v in reader.metadata.items()
                    if v
                }

            for page_num, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                if page_text.strip():
                    pages_text.append(page_text)
                else:
                    logger.debug(
                        "  Page %d/%d has no extractable text (may be scanned).",
                        page_num,
                        total_pages,
                    )

        full_text = clean_text("\n\n".join(pages_text))
        logger.info(
            "✅ PDF loaded: %d pages, %d characters extracted.",
            total_pages,
            len(full_text),
        )

        return LoadedDocument(
            text=full_text,
            source=str(self.file_path),
            document_name=self._document_name(),
            file_type=self._file_type(),
            file_size_bytes=self._file_size(),
            total_pages=total_pages,
            extra=pdf_extra,
        )
