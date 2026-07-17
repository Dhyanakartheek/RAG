"""
Metadata package — rich chunk and document metadata management.
"""

from .base import ChunkMetadata, DocumentMetadata
from .metadata_manager import MetadataManager

__all__ = ["ChunkMetadata", "DocumentMetadata", "MetadataManager"]
