"""
Document loaders package.

Usage::

    from rag_agent.loaders import get_loader

    loader = get_loader("/path/to/report.pdf")
    result = loader.load()
    print(result.text)
    print(result.metadata)
"""

from .base import BaseLoader, LoadedDocument
from .factory import get_loader

__all__ = ["BaseLoader", "LoadedDocument", "get_loader"]
