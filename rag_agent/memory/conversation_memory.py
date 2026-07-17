"""
Conversation memory — sliding window of recent Q&A turns.

Stores the last N turns of the conversation and injects them into the
prompt so the LLM can resolve references like "it", "that", "the previous
answer", etc.

Usage::

    from rag_agent.memory import ConversationMemory

    memory = ConversationMemory(max_history=10)
    memory.add("What is the F-150 payload?", "The F-150 has a payload of 2,238 lbs.")
    history_str = memory.format()  # used in prompt
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional


@dataclass
class Turn:
    """A single Q&A turn in the conversation."""

    question: str
    answer: str


class ConversationMemory:
    """
    Sliding-window conversation memory.

    Args:
        max_history: Maximum number of turns to retain. Older turns are
                     discarded (FIFO) when the limit is exceeded.
    """

    def __init__(self, max_history: int = 10) -> None:
        self.max_history = max_history
        self._turns: deque[Turn] = deque(maxlen=max_history)

    def add(self, question: str, answer: str) -> None:
        """Record a completed Q&A turn."""
        self._turns.append(Turn(question=question, answer=answer))

    def format(self, separator: str = "\n") -> str:
        """
        Return the conversation history as a human-readable string for
        inclusion in the LLM prompt.

        Args:
            separator: String placed between turns.

        Returns:
            Formatted history string, or empty string if no history.
        """
        if not self._turns:
            return ""
        lines: list[str] = []
        for i, turn in enumerate(self._turns, start=1):
            lines.append(f"[Turn {i}]")
            lines.append(f"User: {turn.question}")
            lines.append(f"Assistant: {turn.answer}")
        return separator.join(lines)

    def clear(self) -> None:
        """Reset conversation history."""
        self._turns.clear()

    @property
    def turns(self) -> list[Turn]:
        """Return all stored turns as a list."""
        return list(self._turns)

    def __len__(self) -> int:
        return len(self._turns)
