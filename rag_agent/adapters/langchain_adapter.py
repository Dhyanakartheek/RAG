"""
LangChain adapter - wraps RAGAgent as a LangChain-compatible chain.

ISOLATION NOTICE:
-----------------
This module is part of the adapters/ package, which is COMPLETELY ISOLATED
from the core RAG pipeline. It is never imported by agent.py, any factory,
or any core pipeline module.

Only import this module when you explicitly need LangChain integration.

---

TODO (v2 implementation):

This adapter exposes RAGAgent through the LangChain interface so it can be:
  - Used in LangChain pipelines and agents
  - Combined with LangChain tools (web search, calculator, etc.)
  - Deployed via LangServe as a REST endpoint

Planned implementation (v2):

    from langchain_core.runnables import RunnableLambda
    from langchain_core.documents import Document

    class LangChainAdapter(BaseAdapter):
        def as_retriever(self):
            def retrieve(query):
                results = self.agent._retriever.retrieve(query)
                return [
                    Document(
                        page_content=r.chunk.text,
                        metadata=r.chunk.metadata.to_dict()
                        if r.chunk.metadata else {}
                    )
                    for r in results
                ]
            return RunnableLambda(retrieve)

        def as_chain(self):
            return RunnableLambda(self.agent.ask)

        def as_langserve_app(self):
            from fastapi import FastAPI
            from langserve import add_routes
            app = FastAPI()
            add_routes(app, self.as_chain(), path="/rag")
            return app

To use (once v2 is implemented):
    from rag_agent.agent import RAGAgent
    from rag_agent.adapters.langchain_adapter import LangChainAdapter

    agent = RAGAgent()
    agent.create_knowledge_base(["documents/policy.pdf"])

    adapter = LangChainAdapter(agent)
    chain = adapter.as_chain()
    answer = chain.invoke("What is the return policy?")
"""

from .base_adapter import BaseAdapter


class LangChainAdapter(BaseAdapter):
    """
    LangChain adapter stub.

    Delegates directly to the core RAGAgent. Extend this class with
    LangChain-specific methods (as_retriever, as_chain, as_tool, etc.)
    when implementing v2 integration.

    See module docstring for the full v2 roadmap.
    """

    def create_knowledge_base(self, document_paths: list) -> None:
        """Delegate to the core RAGAgent."""
        self.agent.create_knowledge_base(document_paths)

    def ask(self, question: str) -> str:
        """Delegate to the core RAGAgent."""
        return self.agent.ask(question)
