"""
Configuration package for the RAG Agent.
Exposes Settings and load_settings for use across all modules.
"""

from .settings import Settings, load_settings

__all__ = ["Settings", "load_settings"]
