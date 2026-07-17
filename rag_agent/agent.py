"""
RAGAgent — the public API of the entire pipeline.

This is the ONLY class client code needs to import and use.
Everything else (loaders, chunkers, embedders, vector stores, LLMs) is
wired together internally based on the central configuration.

Public API:
    agent.create_knowledge_base(document_paths)   → indexes documents
    agent.ask(question)                           → returns an answer string

Example::

    from rag_agent.agent import RAGAgent

    agent = RAGAgent()
    agent.create_knowledge_base(["documents/policy.pdf", "documents/manual.docx"])
    answer = agent.ask("What is the return policy?")
    print(answer)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .config import Settings, load_settings
from .utils.logger import configure_logging, get_logger
from .utils.helpers import timer, truncate

# Module-level logger (configured after settings are loaded)
logger = get_logger(__name__)


class RAGAgent:
    """
    Modular, production-ready RAG agent.

    All pipeline components are wired automatically from the central
    configuration. Swap any component by editing ``config/config.yaml``
    or passing a custom :class:`Settings` object.

    Args:
        config_path:    Path to a YAML configuration file.
                        Defaults to ``config/config.yaml`` (relative to the
                        ``config/`` package directory).
        settings:       Pre-built :class:`Settings` object. Takes precedence
                        over ``config_path`` when provided.
        agent_name:     Agent persona for the system prompt
                        (``"default"``, ``"ford"``, ``"hr"``, ``"legal"`` …).
        prompt_template: Prompt template name (``"default"``, ``"conversational"``,
                         ``"cited"``).

    Raises:
        FileNotFoundError: If ``config_path`` is given but does not exist.
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        settings: Optional[Settings] = None,
        agent_name: str = "default",
        prompt_template: str = "default",
    ) -> None:
        # ── 1. Load settings ──────────────────────────────────────────────
        self.settings = settings or load_settings(config_path)

        # ── 2. Configure logging ──────────────────────────────────────────
        configure_logging(self.settings.agent.logging_level)
        logger.info("🚀 Initialising RAGAgent (agent_name=%s)…", agent_name)

        cfg = self.settings

        # ── 3. Instantiate pipeline components (lazy where possible) ──────

        # Embedder (shared between indexing and retrieval)
        from .embeddings.factory import get_embedder
        self._embedder = get_embedder(cfg.embedding)

        # Vector store
        from .vector_db.factory import get_vector_store
        self._vector_store = get_vector_store(cfg.vector_db)

        # Retriever
        from .retriever.retriever import Retriever
        self._retriever = Retriever(
            embedder=self._embedder,
            vector_store=self._vector_store,
            config=cfg.retriever,
        )

        # Chunker
        from .chunking.factory import get_chunker
        self._chunker = get_chunker(cfg.chunking)

        # LLM
        from .llm.factory import get_llm
        self._llm = get_llm(cfg.llm)

        # Prompt template
        from .prompts.templates import get_template
        self._prompt_template = get_template(prompt_template)

        # System prompt
        from .prompts.system_prompt import SystemPrompt
        self._system_prompt = SystemPrompt(agent_name=agent_name)

        # Metadata manager (optional)
        self._metadata_manager = None
        if cfg.agent.use_metadata:
            from .metadata.metadata_manager import MetadataManager
            self._metadata_manager = MetadataManager()

        # Reranker (optional)
        self._reranker = None
        if cfg.agent.use_reranker:
            from .reranker.factory import get_reranker
            self._reranker = get_reranker(cfg.reranker)
            logger.info("✅ Reranker enabled.")

        # Memory (optional)
        self._memory = None
        if cfg.agent.use_memory:
            self._init_memory()

        logger.info("✅ RAGAgent ready.")

    # ------------------------------------------------------------------
    # Memory initialisation
    # ------------------------------------------------------------------

    def _init_memory(self) -> None:
        cfg = self.settings
        if cfg.memory.type == "summary":
            from .memory.summary_memory import SummaryMemory
            self._memory = SummaryMemory(
                llm=self._llm,
                recent_turns=cfg.memory.max_history // 2,
                max_turns_before_summary=cfg.memory.max_history,
            )
            logger.info("✅ Summary memory enabled (max_history=%d).", cfg.memory.max_history)
        else:
            from .memory.conversation_memory import ConversationMemory
            self._memory = ConversationMemory(max_history=cfg.memory.max_history)
            logger.info("✅ Conversation memory enabled (max_history=%d).", cfg.memory.max_history)

    # ------------------------------------------------------------------
    # PUBLIC API — Operation 1: Knowledge Base Creation
    # ------------------------------------------------------------------

    def create_knowledge_base(self, document_paths: list[str]) -> None:
        """
        Index a list of documents into the vector store.

        This operation:
          1. Loads each document using the appropriate loader.
          2. Splits text into chunks using the configured chunking strategy.
          3. Attaches metadata to each chunk (if ``use_metadata=True``).
          4. Embeds all chunks using the configured embedding model.
          5. Stores chunks and embeddings in the vector database.
          6. Persists the vector database to disk.

        Args:
            document_paths: List of file paths to index.
                            Supported formats: PDF, TXT, MD, DOCX, CSV, TSV.

        Raises:
            FileNotFoundError: If a document path does not exist.
            ValueError:        If a file format is not supported.

        Example::

            agent.create_knowledge_base([
                "documents/policy.pdf",
                "documents/faq.txt",
                "documents/manual.docx",
            ])
        """
        if not document_paths:
            logger.warning("create_knowledge_base called with no documents.")
            return

        logger.info(
            "📚 Starting knowledge base creation for %d document(s)…",
            len(document_paths),
        )

        all_chunks = []
        all_embeddings = []

        for doc_path in document_paths:
            doc_path = str(Path(doc_path).resolve())
            logger.info("── Processing: %s", Path(doc_path).name)

            # Step 1: Load document
            with timer(f"load {Path(doc_path).name}"):
                from .loaders.factory import get_loader
                loader = get_loader(doc_path)
                loaded_doc = loader.load()

            # Step 2: Register document metadata
            doc_meta = None
            if self._metadata_manager:
                doc_meta = self._metadata_manager.register_document(
                    document_name=loaded_doc.document_name,
                    source=loaded_doc.source,
                    file_type=loaded_doc.file_type,
                    file_size_bytes=loaded_doc.file_size_bytes,
                    total_pages=loaded_doc.total_pages,
                    custom=loaded_doc.extra,
                )

            # Step 3: Chunk document
            with timer(f"chunk {Path(doc_path).name}"):
                chunks = self._chunker.chunk(
                    text=loaded_doc.text,
                    source=loaded_doc.source,
                )

            logger.info(
                "  ✂  %d chunks produced (strategy=%s, size=%d).",
                len(chunks),
                self.settings.chunking.strategy,
                self.settings.chunking.chunk_size,
            )

            # Step 4: Attach metadata to chunks
            if self._metadata_manager and doc_meta:
                for idx, chunk in enumerate(chunks):
                    chunk.metadata = self._metadata_manager.build_chunk_metadata(
                        chunk_text=chunk.text,
                        chunk_index=idx,
                        doc_meta=doc_meta,
                        chunk_strategy=self.settings.chunking.strategy,
                        chunk_size=self.settings.chunking.chunk_size,
                    )
                    chunk.id = chunk.metadata.chunk_id  # Sync ID

            # Step 5: Embed chunks
            with timer(f"embed {Path(doc_path).name}"):
                texts = [c.text for c in chunks]
                embeddings = self._embedder.embed(texts)

            all_chunks.extend(chunks)
            all_embeddings.extend(embeddings)

        # Step 6: Store in vector DB
        if all_chunks:
            with timer("vector store upsert"):
                self._vector_store.add(all_chunks, all_embeddings)
            self._vector_store.persist()

            logger.info(
                "✅ Knowledge base created: %d total chunks indexed across %d document(s).",
                len(all_chunks),
                len(document_paths),
            )
        else:
            logger.warning("No chunks were produced. Knowledge base is empty.")

    # ------------------------------------------------------------------
    # PUBLIC API — Operation 2: Question Answering
    # ------------------------------------------------------------------

    def ask(self, question: str) -> str:
        """
        Answer a question using the indexed knowledge base.

        This operation:
          1. Embeds the user's question.
          2. Retrieves the top-K most relevant chunks.
          3. Optionally re-ranks the chunks (if ``use_reranker=True``).
          4. Builds the final LLM prompt (system + context + question).
          5. Generates and returns the LLM's answer.
          6. Stores the Q&A turn in memory (if ``use_memory=True``).

        Args:
            question: The user's natural language question.

        Returns:
            The LLM's answer as a plain string.

        Raises:
            RuntimeError: If the knowledge base is empty or LLM call fails.

        Example::

            answer = agent.ask("What is the warranty period for the F-150?")
            print(answer)
        """
        if not question.strip():
            return "Please provide a question."

        logger.info("❓ Question: %s", truncate(question, 120))

        # Step 1 & 2: Retrieve relevant chunks
        with timer("retrieval"):
            results = self._retriever.retrieve(question)

        if not results:
            no_info_msg = (
                "I don't have enough information to answer this question. "
                "The knowledge base may be empty. "
                "Please run create_knowledge_base() first."
            )
            logger.warning(no_info_msg)
            return no_info_msg

        # Step 3: Rerank (optional)
        if self._reranker:
            with timer("reranking"):
                results = self._reranker.rerank(question, results)

        # Step 4: Build context string with source attribution
        context_parts: list[str] = []
        for i, result in enumerate(results, start=1):
            source_name = Path(result.chunk.source).name if result.chunk.source else "unknown"
            context_parts.append(
                f"[Source {i}: {source_name}]\n{result.chunk.text}"
            )
        context = "\n\n".join(context_parts)

        # Step 5: Build prompt
        history_str = ""
        if self._memory:
            history_str = self._memory.format()

        prompt = self._prompt_template.build(
            system_instruction=self._system_prompt.get(),
            context=context,
            question=question,
            history=history_str,
        )

        if self.settings.agent.verbose:
            logger.debug(
                "Prompt preview (first 500 chars):\n%s…", prompt[:500]
            )

        # Step 6: Generate answer
        with timer("LLM generation"):
            answer = self._llm.generate(prompt)

        # Step 7: Store in memory
        if self._memory:
            self._memory.add(question, answer)

        logger.info("💬 Answer: %s", truncate(answer, 120))
        return answer

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    def clear_knowledge_base(self) -> None:
        """Delete all indexed chunks from the vector store."""
        self._vector_store.clear()
        if self._metadata_manager:
            self._metadata_manager = type(self._metadata_manager)()
        logger.info("🗑  Knowledge base cleared.")

    def clear_memory(self) -> None:
        """Reset conversation memory."""
        if self._memory:
            self._memory.clear()
            logger.info("🗑  Conversation memory cleared.")

    @property
    def chunk_count(self) -> int:
        """Return the number of chunks currently in the vector store."""
        return self._vector_store.count()

    @property
    def knowledge_base_stats(self) -> dict:
        """Return a summary of the current knowledge base."""
        stats = {"chunk_count": self.chunk_count}
        if self._metadata_manager:
            stats.update(self._metadata_manager.summary())
        return stats


# ---------------------------------------------------------------------------
# CLI / smoke test entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("RAGAgent — Smoke Test")
    print("=" * 60)

    agent = RAGAgent()

    # Accept document paths as CLI args, otherwise print help
    if len(sys.argv) > 1:
        docs = sys.argv[1:]
        print(f"\nIndexing {len(docs)} document(s): {docs}")
        agent.create_knowledge_base(docs)
        print(f"\nKnowledge base stats: {agent.knowledge_base_stats}")

        print("\nEnter questions (Ctrl+C to quit):")
        while True:
            try:
                q = input("\nQuestion: ").strip()
                if q:
                    print(f"\nAnswer: {agent.ask(q)}")
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
    else:
        print(
            "\nUsage: python -m rag_agent.agent <doc1.pdf> [<doc2.txt> …]"
            "\n\nExample:"
            "\n  python -m rag_agent.agent documents/manual.pdf"
        )
