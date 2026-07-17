"""
adapters/ - OPTIONAL EXTENSION POINTS ONLY
===========================================

This package is intentionally ISOLATED from the core RAG pipeline.

The core pipeline is self-contained and runs without any adapter:

    Documents -> Loaders -> Chunking -> Embeddings -> VectorDB
               -> Retriever -> LLM -> Final Answer

Adapters are NEVER imported by:
  - agent.py
  - Any factory (chunking, embeddings, vector_db, llm, loaders, reranker)
  - Any core pipeline module

Adapters are ONLY used when a future project explicitly wants to expose
the RAGAgent through an external framework (LangChain, LlamaIndex, etc.).

HOW TO USE AN ADAPTER (future projects only):
----------------------------------------------
    # 1. Instantiate the core agent as usual
    from rag_agent.agent import RAGAgent
    agent = RAGAgent()
    agent.create_knowledge_base(["documents/policy.pdf"])

    # 2. Wrap it with an adapter ONLY if you need framework integration
    from rag_agent.adapters.langchain_adapter import LangChainAdapter
    adapter = LangChainAdapter(agent)
    answer = adapter.ask("What is the policy?")

Available adapters (stubs - implementation in v2):
  - langchain_adapter.py  -> LangChain integration
  - llamaindex_adapter.py -> LlamaIndex integration
  - future_integrations.py -> Template for new integrations

DO NOT import this package from any core module.
"""

# Intentionally empty — no exports at the package level.
# Import individual adapters directly when needed:
#   from rag_agent.adapters.langchain_adapter import LangChainAdapter
