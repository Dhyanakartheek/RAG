"""
Shared utility functions used across the RAG Agent pipeline.
"""

from __future__ import annotations

import math
import time
import uuid
from contextlib import contextmanager
from functools import wraps
from typing import Generator

from .logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# ID generation
# ---------------------------------------------------------------------------

def generate_id(prefix: str = "chunk") -> str:
    """
    Generate a short, URL-safe unique ID.

    Args:
        prefix: A human-readable prefix (e.g. ``"chunk"``, ``"doc"``).

    Returns:
        String of the form ``"chunk_3f2a1b4c"``.
    """
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


# ---------------------------------------------------------------------------
# Maths helpers
# ---------------------------------------------------------------------------

def cosine_similarity(a: list[float], b: list[float]) -> float:
    """
    Compute cosine similarity between two equal-length vectors.

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        Similarity score in [-1, 1].
    """
    if len(a) != len(b):
        raise ValueError(
            f"Vector length mismatch: {len(a)} vs {len(b)}"
        )
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def dot_product(a: list[float], b: list[float]) -> float:
    """Raw dot product between two vectors."""
    return sum(x * y for x, y in zip(a, b))


def euclidean_distance(a: list[float], b: list[float]) -> float:
    """Euclidean distance (lower = more similar)."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def euclidean_similarity(a: list[float], b: list[float]) -> float:
    """Convert euclidean distance to a similarity score (higher = more similar)."""
    dist = euclidean_distance(a, b)
    return 1.0 / (1.0 + dist)


# ---------------------------------------------------------------------------
# Timing utilities
# ---------------------------------------------------------------------------

@contextmanager
def timer(label: str = "operation") -> Generator[None, None, None]:
    """
    Context manager that logs elapsed time.

    Usage::

        with timer("embedding"):
            embeddings = embedder.embed(texts)
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.debug("⏱  %s completed in %.3fs", label, elapsed)


def timed(label: str | None = None):
    """
    Decorator that logs the execution time of a function.

    Args:
        label: Display name (defaults to the function name).
    """
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            name = label or fn.__qualname__
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            elapsed = time.perf_counter() - start
            logger.debug("⏱  %s completed in %.3fs", name, elapsed)
            return result
        return wrapper
    return decorator


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def truncate(text: str, max_chars: int = 120, suffix: str = "…") -> str:
    """Truncate text for display purposes (e.g. logging)."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + suffix


def clean_text(text: str) -> str:
    """
    Normalise whitespace: collapse multiple blank lines to at most two,
    strip leading/trailing whitespace.
    """
    import re
    text = re.sub(r"\r\n", "\n", text)          # normalise line endings
    text = re.sub(r"\n{3,}", "\n\n", text)       # collapse excess blank lines
    text = re.sub(r"[ \t]+", " ", text)          # collapse inline spaces/tabs
    return text.strip()
