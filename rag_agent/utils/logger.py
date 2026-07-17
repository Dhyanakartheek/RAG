"""
Centralised logger for the RAG Agent.

Usage (any module):
    from rag_agent.utils import get_logger
    logger = get_logger(__name__)
    logger.info("Pipeline started")

The root logger "rag_agent" is configured once by the agent.
All child loggers (e.g. "rag_agent.chunking") inherit the root level & handler.
"""

from __future__ import annotations

import logging
import sys
from typing import Literal

_CONFIGURED = False

LOG_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO",
    *,
    force: bool = False,
) -> None:
    """
    Configure the root ``rag_agent`` logger.

    Call this once at application start-up (``RAGAgent.__init__`` does it
    automatically). Subsequent calls are no-ops unless ``force=True``.

    Args:
        level:  Logging level string.
        force:  Re-configure even if already set up.
    """
    global _CONFIGURED
    if _CONFIGURED and not force:
        return

    root_logger = logging.getLogger("rag_agent")
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
        root_logger.addHandler(handler)

    # Suppress noisy third-party loggers
    for noisy in ("httpx", "httpcore", "urllib3", "chromadb"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """
    Return a child logger of the ``rag_agent`` hierarchy.

    Args:
        name: Typically ``__name__`` of the calling module.

    Returns:
        A :class:`logging.Logger` instance.
    """
    # Ensure the name is always under the rag_agent namespace
    if not name.startswith("rag_agent"):
        name = f"rag_agent.{name}"
    return logging.getLogger(name)
