"""
Abstract base for all prompt builders.

A prompt builder assembles the final string that gets sent to the LLM.
Different agents (Ford Agent, HR Agent, Legal Agent …) differ only in their
prompt — the entire pipeline underneath stays unchanged.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class BasePrompt(ABC):
    """
    Abstract prompt builder.

    Subclasses define the structure of the prompt (system instruction,
    context placement, few-shot examples, etc.).
    """

    @abstractmethod
    def build(self, **kwargs) -> str:
        """
        Assemble the final prompt string.

        Keyword arguments vary by implementation but typically include:
          - ``context``:  Retrieved document chunks joined into a string.
          - ``question``: The user's question.
          - ``history``:  Optional conversation history string.

        Returns:
            A complete prompt string ready to send to the LLM.
        """

    def __call__(self, **kwargs) -> str:
        """Allow prompt objects to be called like functions."""
        return self.build(**kwargs)
