"""
Abstract base for all LLM providers.

The LLM module is completely independent of the embedding module —
you can use any LLM with any embedding model.

To add a new provider, subclass :class:`BaseLLM` and implement ``generate()``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseLLM(ABC):
    """
    Abstract language model.

    Args:
        model_name:   Model name / deployment identifier.
        temperature:  Sampling temperature (0.0 = deterministic).
        top_p:        Nucleus sampling probability.
        top_k:        Top-K sampling (not all providers support this).
        max_tokens:   Maximum tokens in the generated response.
    """

    def __init__(
        self,
        model_name: str,
        temperature: float = 0.2,
        top_p: float = 0.95,
        top_k: int = 40,
        max_tokens: int = 2048,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_tokens = max_tokens

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """
        Send ``prompt`` to the LLM and return the generated text.

        Args:
            prompt: Fully assembled prompt string (system + context + question).

        Returns:
            The model's text response.

        Raises:
            RuntimeError: On API errors or generation failures.
        """
