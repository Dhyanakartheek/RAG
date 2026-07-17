"""
Summary memory — compresses old conversation turns into a running summary.

Unlike :class:`ConversationMemory` which keeps a fixed window of raw turns,
:class:`SummaryMemory` uses the LLM to periodically compress old turns into
a concise summary. This keeps the prompt size bounded even for very long
conversations.

How it works:
  1. Recent turns are kept verbatim (like ConversationMemory).
  2. When the turn count exceeds ``recent_turns``, older turns are sent
     to the LLM for summarization and compressed into a single summary block.
  3. The prompt gets: [summary of old turns] + [recent verbatim turns].

Usage::

    from rag_agent.memory import SummaryMemory
    from rag_agent.llm import get_llm
    from rag_agent.config import load_settings

    settings = load_settings()
    llm = get_llm(settings.llm)
    memory = SummaryMemory(llm=llm, recent_turns=5)
    memory.add("Question 1", "Answer 1")
    history_str = memory.format()
"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ..llm.base import BaseLLM

from .conversation_memory import ConversationMemory, Turn


_SUMMARIZE_PROMPT = """You are summarizing a conversation between a user and an AI assistant.
Summarize the following conversation turns into a concise paragraph (3-5 sentences).
Focus on the key topics discussed and answers given. Do not add new information.

Conversation:
{turns}

Summary:"""


class SummaryMemory:
    """
    Summary-compressed conversation memory.

    Args:
        llm:          LLM used to generate compression summaries.
        recent_turns: Number of verbatim turns to always keep.
        max_turns_before_summary: Compress older turns when this limit is hit.
    """

    def __init__(
        self,
        llm: "BaseLLM",
        recent_turns: int = 5,
        max_turns_before_summary: int = 10,
    ) -> None:
        self._llm = llm
        self.recent_turns = recent_turns
        self.max_turns_before_summary = max_turns_before_summary
        self._recent: deque[Turn] = deque(maxlen=recent_turns)
        self._summary: str = ""
        self._pending: list[Turn] = []  # turns awaiting compression

    def add(self, question: str, answer: str) -> None:
        """Record a completed turn and trigger compression if needed."""
        turn = Turn(question=question, answer=answer)
        self._pending.append(turn)

        # Keep recent turns (rolling window)
        self._recent.append(turn)

        # Trigger summarization when pending buffer is full
        if len(self._pending) >= self.max_turns_before_summary:
            self._compress()

    def _compress(self) -> None:
        """Summarize pending turns and update the running summary."""
        turns_text = "\n".join(
            f"User: {t.question}\nAssistant: {t.answer}"
            for t in self._pending
        )
        prompt = _SUMMARIZE_PROMPT.format(turns=turns_text)
        try:
            new_summary = self._llm.generate(prompt).strip()
            if self._summary:
                self._summary = (
                    f"{self._summary}\n\n"
                    f"[Later in the conversation]\n{new_summary}"
                )
            else:
                self._summary = new_summary
        except Exception:
            # Fallback: append raw turns if LLM fails
            self._summary += "\n" + turns_text

        self._pending = []

    def format(self) -> str:
        """Return the full history string for prompt injection."""
        parts: list[str] = []
        if self._summary:
            parts.append(f"[Summary of earlier conversation]\n{self._summary}")
        if self._recent:
            recent_text = "\n".join(
                f"User: {t.question}\nAssistant: {t.answer}"
                for t in self._recent
            )
            parts.append(f"[Recent conversation]\n{recent_text}")
        return "\n\n".join(parts)

    def clear(self) -> None:
        """Reset all memory."""
        self._recent.clear()
        self._pending = []
        self._summary = ""
