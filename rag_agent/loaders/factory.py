"""
Loader factory — maps file extensions to the correct :class:`BaseLoader`.

Usage::

    from rag_agent.loaders import get_loader

    loader = get_loader("/path/to/contract.pdf")
    doc = loader.load()
"""

from __future__ import annotations

from pathlib import Path

from .base import BaseLoader
from .pdf_loader import PDFLoader
from .txt_loader import TXTLoader
from .docx_loader import DOCXLoader
from .csv_loader import CSVLoader
from ..utils import get_logger

logger = get_logger(__name__)

# Extension → Loader class mapping
# Add new file types here without touching any other code.
_LOADER_REGISTRY: dict[str, type[BaseLoader]] = {
    "pdf":  PDFLoader,
    "txt":  TXTLoader,
    "md":   TXTLoader,   # Markdown treated as plain text
    "rst":  TXTLoader,   # reStructuredText
    "docx": DOCXLoader,
    "csv":  CSVLoader,
    "tsv":  CSVLoader,
}


def get_loader(file_path: str, **kwargs) -> BaseLoader:
    """
    Return the appropriate loader for the given file.

    Args:
        file_path:  Path to the document.
        **kwargs:   Forwarded to the loader's ``__init__`` (e.g. ``delimiter``
                    for :class:`CSVLoader`).

    Returns:
        An instantiated :class:`BaseLoader` subclass.

    Raises:
        ValueError: If the file extension is not supported.
        FileNotFoundError: If the file does not exist.
    """
    ext = Path(file_path).suffix.lstrip(".").lower()
    loader_cls = _LOADER_REGISTRY.get(ext)

    if loader_cls is None:
        supported = ", ".join(sorted(_LOADER_REGISTRY.keys()))
        raise ValueError(
            f"Unsupported file type '.{ext}'. "
            f"Supported types: {supported}. "
            "To add support, register a new loader in loaders/factory.py."
        )

    logger.debug("Using %s for file type '.%s'", loader_cls.__name__, ext)
    return loader_cls(file_path, **kwargs)


def supported_extensions() -> list[str]:
    """Return the list of file extensions currently supported by the factory."""
    return sorted(_LOADER_REGISTRY.keys())
