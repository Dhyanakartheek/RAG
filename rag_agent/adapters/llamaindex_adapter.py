"""
LlamaIndex adapter - wraps RAGAgent as a LlamaIndex QueryEngine.

ISOLATION NOTICE:
-----------------
This module is part of the adapters/ package, which is COMPLETELY ISOLATED
from the core RAG pipeline. It is never imported by agent.py, any factory,
or any core pipeline module.

Only import this module when you explicitly need LlamaIndex integration.

---

TODO (v2 implementation):

This adapter exposes RAGAgent through the LlamaIndex interface so it can be:
  - Used as a custom QueryEngine in LlamaIndex pipelines
  - Combined with LlamaIndex agents and tools
  - Integrated with LlamaIndex's observability (Arize Phoenix, etc.)

Planned implementation (v2):

    from llama_index.core.query_engine import BaseQueryEngine
    from llama_index.core.schema import QueryBundle
    from llama_index.core.base.response.schema import Response

    class LlamaIndexAdapter(BaseAdapter):
        def as_query_engine(self):
            agent = self.agent

            class _RAGQueryEngine(BaseQueryEngine):
                def _query(self, query_bundle: QueryBundle) -> Response:
                    answer = agent.ask(query_bundle.query_str)
                    return Response(response=answer)

                async def _aquery(self, query_bundle: QueryBundle) -> Response:
                    return self._query(query_bundle)

            return _RAGQueryEngine()

        def as_retriever(self):
            from llama_index.core.retrievers import BaseRetriever
            from llama_index.core.schema import NodeWithScore, TextNode

            agent = self.agent

            class _RAGRetriever(BaseRetriever):
                def _retrieve(self, query_bundle: QueryBundle):
                    results = agent._retriever.retrieve(query_bundle.query_str)
                    return [
                        NodeWithScore(
                            node=TextNode(text=r.chunk.text),
                            score=r.score
                        )
                        for r in results
                    ]

            return _RAGRetriever()

To use (once v2 is implemented):
    from rag_agent.agent import RAGAgent
    from rag_agent.adapters.llamaindex_adapter import LlamaIndexAdapter

    agent = RAGAgent()
    agent.create_knowledge_base(["documents/manual.pdf"])

    adapter = LlamaIndexAdapter(agent)
    engine = adapter.as_query_engine()
    response = engine.query("What is the towing capacity?")
"""

from .base_adapter import BaseAdapter


class LlamaIndexAdapter(BaseAdapter):
    """
    LlamaIndex adapter stub.

    Delegates directly to the core RAGAgent. Extend this class with
    LlamaIndex-specific methods (as_query_engine, as_retriever, etc.)
    when implementing v2 integration.

    See module docstring for the full v2 roadmap.
    """

    def create_knowledge_base(self, document_paths: list) -> None:
        """Delegate to the core RAGAgent."""
        self.agent.create_knowledge_base(document_paths)

    def ask(self, question: str) -> str:
        """Delegate to the core RAGAgent."""
        return self.agent.ask(question)
