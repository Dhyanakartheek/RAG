"""
Future integrations - template for adding new framework adapters.

ISOLATION NOTICE:
-----------------
This module is part of the adapters/ package, which is COMPLETELY ISOLATED
from the core RAG pipeline. It is never imported by agent.py, any factory,
or any core pipeline module.

Only import specific adapters when a project explicitly requires them.

---

HOW TO ADD A NEW ADAPTER
=========================

Step 1: Create a new file in adapters/
---------------------------------------
    cp rag_agent/adapters/future_integrations.py rag_agent/adapters/my_sdk_adapter.py

Step 2: Subclass BaseAdapter
-----------------------------
    from .base_adapter import BaseAdapter

    class MySDKAdapter(BaseAdapter):
        def create_knowledge_base(self, document_paths: list) -> None:
            # Call the core agent, then do SDK-specific setup
            self.agent.create_knowledge_base(document_paths)
            # e.g. register the knowledge base with My SDK

        def ask(self, question: str) -> str:
            # Call the core agent, then wrap the response
            answer = self.agent.ask(question)
            # e.g. format as My SDK's response object
            return answer

Step 3: Use it in your project
--------------------------------
    from rag_agent.agent import RAGAgent
    from rag_agent.adapters.my_sdk_adapter import MySDKAdapter

    agent = RAGAgent()
    agent.create_knowledge_base(["documents/policy.pdf"])

    adapter = MySDKAdapter(agent)
    answer = adapter.ask("What is the return policy?")

Step 4: Never import from core modules
----------------------------------------
    # DO NOT do this inside any adapter:
    # from rag_agent.chunking import get_chunker  <-- wrong
    # from rag_agent.llm import get_llm           <-- wrong

    # Your adapter should ONLY call:
    # self.agent.create_knowledge_base(...)
    # self.agent.ask(...)
    # self.agent.chunk_count
    # self.agent.knowledge_base_stats
    # self.agent.clear_knowledge_base()
    # self.agent.clear_memory()

---

PLANNED FUTURE ADAPTERS (not yet implemented)
==============================================

Adapter                   | Framework / SDK           | Priority
--------------------------|---------------------------|----------
langchain_adapter.py      | LangChain                 | v2
llamaindex_adapter.py     | LlamaIndex                | v2
ford_sdk_adapter.py       | Ford Internal SDK         | v2
copilot_adapter.py        | Microsoft Copilot         | v3
haystack_adapter.py       | deepset Haystack          | v3
semantic_kernel_adapter.py| Microsoft Semantic Kernel | v3
dspy_adapter.py           | Stanford DSPy             | v3
autogen_adapter.py        | Microsoft AutoGen         | v3
crewai_adapter.py         | CrewAI                    | v3

Each adapter follows the same pattern:
  - Subclass BaseAdapter
  - Implement create_knowledge_base() and ask()
  - Add framework-specific methods as needed
  - Never import from rag_agent core modules
"""

# This file is intentionally a documentation-only template.
# No classes are defined here to avoid confusion with active implementations.
# Copy this file and implement a concrete subclass for new integrations.
