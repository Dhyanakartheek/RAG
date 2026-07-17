"""
Abstract adapter base class.

ISOLATION NOTICE:
-----------------
This module is part of the adapters/ package, which is COMPLETELY ISOLATED
from the core RAG pipeline. It is never imported by agent.py, any factory,
or any core pipeline module.

Adapters are optional extension points for future framework integrations only.
The core pipeline runs identically with or without any adapter.

---

Adapters allow the RAGAgent to be wrapped and exposed through external
frameworks (LangChain, LlamaIndex, Ford SDK, Copilot, etc.) without
changing any part of the core pipeline.

To add a new adapter:
  1. Create ``adapters/your_framework_adapter.py``
  2. Subclass ``BaseAdapter``
  3. Implement ``create_knowledge_base()`` and ``ask()``
  4. The adapter should delegate all core work to the underlying RAGAgent
     and only handle framework-specific serialisation, tool registration, etc.

The RAGAgent type hint uses a plain string (forward reference) so that this
module never imports from the core pipeline at runtime.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseAdapter(ABC):
    """
    Abstract adapter for integrating RAGAgent into external frameworks.

    This class holds a reference to an already-instantiated RAGAgent.
    It does NOT import RAGAgent at module level — the type is accepted
    as ``Any`` at runtime to preserve full isolation.

    Args:
        agent: An initialised RAGAgent instance.
    """

    def __init__(self, agent: Any) -> None:
        self.agent = agent

    @abstractmethod
    def create_knowledge_base(self, document_paths: list) -> None:
        """
        Adapter-specific knowledge base creation.

        Typically calls ``self.agent.create_knowledge_base(document_paths)``
        and then registers the result with the external framework.
        """

    @abstractmethod
    def ask(self, question: str) -> str:
        """
        Adapter-specific question answering.

        Typically calls ``self.agent.ask(question)`` and wraps the response
        in the framework's expected output format.
        """
