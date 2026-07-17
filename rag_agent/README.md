# RAG Agent Boilerplate

A **modular, production-ready Retrieval-Augmented Generation (RAG) agent** in Python.
Every component is independently replaceable — swap the embedding model, LLM, vector store,
or chunking strategy by changing a single line in `config/config.yaml`.

> **100% Framework-Independent.** The core pipeline uses only our own Python implementation.
> LangChain, LlamaIndex, and other RAG frameworks are **not required** and are **not imported**
> by any part of the pipeline. The `adapters/` directory exists solely as an optional extension
> point for future integrations.

---

## Architecture

```
Documents
    │
    ▼
┌─────────────┐
│   Loaders   │  PDF · TXT · MD · DOCX · CSV
└──────┬──────┘
       │ LoadedDocument
       ▼
┌─────────────┐
│  Chunking   │  character · token · sentence · paragraph · recursive · semantic*
└──────┬──────┘
       │ Chunk[]
       ▼
┌─────────────┐
│  Metadata   │  chunk_id · source · page_number · creation_time · …
└──────┬──────┘
       │ ChunkMetadata
       ▼
┌─────────────┐
│  Embeddings │  local · gemini · openai · azure
└──────┬──────┘
       │ float[][]
       ▼
┌─────────────┐
│  Vector DB  │  chromadb (default) · faiss
└─────────────┘

      ⬆ Knowledge Base Created

User Question
    │
    ▼
┌─────────────┐
│  Retriever  │  top-K semantic search
└──────┬──────┘
       │
       ▼
┌─────────────┐   (optional, agent.use_reranker: true)
│  Reranker   │  cross-encoder re-scoring
└──────┬──────┘
       │ top-N chunks
       ▼
┌─────────────┐
│   Prompts   │  system prompt + context + question (+ memory history)
└──────┬──────┘
       │
       ▼
┌─────────────┐
│     LLM     │  gemini · openai · azure · local (ollama)
└──────┬──────┘
       │
       ▼
   Final Answer
```

> *Semantic chunking is a v2 stub — falls back to recursive chunking.

---

## Project Structure

```
rag_agent/
├── documents/              ← Drop your source files here
├── config/
│   ├── settings.py         ← Pydantic config models
│   └── config.yaml         ← All knobs and switches
├── loaders/                ← PDF · TXT · DOCX · CSV loaders + factory
├── chunking/               ← 6 chunking strategies + factory
├── embeddings/             ← 4 embedding providers + factory
├── vector_db/              ← ChromaDB · FAISS + factory
├── retriever/              ← Semantic similarity search
├── reranker/               ← Cross-encoder reranker (optional)
├── llm/                    ← 4 LLM providers + factory
├── prompts/                ← System prompts + RAG templates
├── metadata/               ← Rich chunk metadata management
├── memory/                 ← Conversation + summary memory
├── adapters/               ← OPTIONAL: future framework integrations only (isolated)
├── utils/                  ← Logger · helpers
├── agent.py                ← RAGAgent — public API
├── requirements.txt
└── .env.example
```

---

## Quick Start (5 lines)

```python
from rag_agent.agent import RAGAgent

agent = RAGAgent()
agent.create_knowledge_base(["documents/manual.pdf", "documents/faq.txt"])
answer = agent.ask("What is the warranty period?")
print(answer)
```

**Default setup** (zero configuration, no API keys needed):
- Embedding: `all-MiniLM-L6-v2` (local, sentence-transformers)
- Vector DB: ChromaDB (local, auto-persisted)
- LLM: Gemini `gemini-1.5-flash` (set `GEMINI_API_KEY`)
- Chunking: Recursive (best general-purpose strategy)

---

## Installation

```bash
pip install -r rag_agent/requirements.txt
```

For token-based chunking:
```bash
pip install tiktoken nltk
```

For FAISS:
```bash
pip install faiss-cpu numpy
```

---

## Configuration Reference

Edit `config/config.yaml` to customise the pipeline:

### Agent Flags

| Key | Default | Description |
|-----|---------|-------------|
| `agent.use_reranker` | `false` | Enable cross-encoder reranking |
| `agent.use_memory` | `false` | Enable conversation memory |
| `agent.use_metadata` | `true` | Attach rich metadata to chunks |
| `agent.verbose` | `true` | Log pipeline steps |
| `agent.logging_level` | `INFO` | `DEBUG` · `INFO` · `WARNING` · `ERROR` |

### Chunking

| Key | Default | Description |
|-----|---------|-------------|
| `chunking.strategy` | `recursive` | `character` · `token` · `sentence` · `paragraph` · `recursive` · `semantic` |
| `chunking.chunk_size` | `512` | Target chunk size |
| `chunking.chunk_overlap` | `50` | Overlap between chunks |

### Embeddings

| Key | Default | Description |
|-----|---------|-------------|
| `embedding.provider` | `local` | `local` · `gemini` · `openai` · `azure` |
| `embedding.model_name` | `all-MiniLM-L6-v2` | Model name / HuggingFace ID |
| `embedding.batch_size` | `32` | Texts per API call |

### Vector DB

| Key | Default | Description |
|-----|---------|-------------|
| `vector_db.backend` | `chroma` | `chroma` · `faiss` |
| `vector_db.persist_directory` | `./vector_store` | Storage path |
| `vector_db.collection_name` | `rag_knowledge_base` | Collection/index name |

### Retriever

| Key | Default | Description |
|-----|---------|-------------|
| `retriever.top_k` | `5` | Chunks retrieved before reranking |
| `retriever.similarity_method` | `cosine` | `cosine` · `dot` · `euclidean` |

### LLM

| Key | Default | Description |
|-----|---------|-------------|
| `llm.provider` | `gemini` | `gemini` · `openai` · `azure` · `local` |
| `llm.model_name` | `gemini-1.5-flash` | Model identifier |
| `llm.temperature` | `0.2` | Sampling temperature |
| `llm.top_p` | `0.95` | Nucleus sampling |
| `llm.top_k` | `40` | Top-K sampling |
| `llm.max_tokens` | `2048` | Maximum output tokens |
| `llm.base_url` | `http://localhost:11434` | Ollama server URL (local only) |

---

## Swapping Components

### Change Embedding Provider

```yaml
# config/config.yaml
embedding:
  provider: openai
  model_name: text-embedding-3-small
```
Set `OPENAI_API_KEY` environment variable.

### Change LLM

```yaml
llm:
  provider: openai
  model_name: gpt-4o
```

### Use FAISS Instead of ChromaDB

```yaml
vector_db:
  backend: faiss
  persist_directory: ./faiss_index
```

### Enable Reranker

```yaml
agent:
  use_reranker: true
retriever:
  top_k: 10        # retrieve more candidates before reranking
reranker:
  top_n: 3         # keep best 3 after reranking
```

### Enable Memory (Multi-Turn Chat)

```yaml
agent:
  use_memory: true
memory:
  type: conversation   # or: summary
  max_history: 10
```
Also pass `prompt_template="conversational"` to `RAGAgent()`.

---

## Agent Personas (System Prompts)

The system prompt is the **only thing that changes** between different domain agents.
The entire pipeline is identical.

```python
# Ford Agent
agent = RAGAgent(agent_name="ford")

# HR Agent
agent = RAGAgent(agent_name="hr")

# Legal Agent
agent = RAGAgent(agent_name="legal")

# Finance Agent
agent = RAGAgent(agent_name="finance")

# Custom Agent
agent = RAGAgent()
agent._system_prompt._custom = "You are a custom domain expert..."
```

Available built-in personas: `default`, `ford`, `hr`, `legal`, `finance`, `medical`

---

## Prompt Templates

```python
from rag_agent.agent import RAGAgent

# Standard RAG (default)
agent = RAGAgent(prompt_template="default")

# Multi-turn with conversation history
agent = RAGAgent(prompt_template="conversational", agent_name="ford")
agent.settings.agent.use_memory = True

# Force source citations in the answer
agent = RAGAgent(prompt_template="cited")
```

---

## Environment Variables

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp rag_agent/.env.example rag_agent/.env
```

| Variable | Used By |
|----------|---------|
| `GEMINI_API_KEY` | Gemini LLM + Gemini Embedder |
| `OPENAI_API_KEY` | OpenAI LLM + OpenAI Embedder |
| `AZURE_OPENAI_ENDPOINT` | Azure LLM |
| `AZURE_OPENAI_DEPLOYMENT` | Azure LLM |
| `EMBEDDING_API_KEY` | Override embedding key separately |
| `AZURE_EMBEDDING_ENDPOINT` | Azure Embedder (if separate resource) |
| `LLM_API_KEY` | Generic override for any LLM key |

> **Local setup (default):** No API keys needed at all.

---

## Framework Independence

The core pipeline is **100% self-contained** and has **zero dependency** on LangChain,
LlamaIndex, or any other RAG framework.

### What is isolated

The `adapters/` directory is completely decoupled:

```
adapters/
├── __init__.py              ← No exports; isolation notice only
├── base_adapter.py          ← Abstract base; imports nothing from core at runtime
├── langchain_adapter.py     ← Stub; never imported by the pipeline
├── llamaindex_adapter.py    ← Stub; never imported by the pipeline
└── future_integrations.py  ← Template for new integrations
```

**Guaranteed isolation rules (enforced in code):**
- `agent.py` does **not** import any adapter
- No factory (`chunking`, `embeddings`, `llm`, `vector_db`, `loaders`, `reranker`) imports any adapter
- `adapters/__init__.py` exports nothing — preventing accidental wildcard imports
- `BaseAdapter` accepts the agent as `Any` at runtime — no circular imports possible

### Using adapters (future projects only)

Adapters are only useful when you want to expose the RAGAgent through an external framework.
The core agent runs identically whether you use an adapter or not:

```python
# Step 1: Core agent works standalone — no adapter needed
from rag_agent.agent import RAGAgent

agent = RAGAgent()
agent.create_knowledge_base(["documents/policy.pdf"])
answer = agent.ask("What is the return policy?")   # pure pipeline, no framework

# Step 2: Optionally wrap with an adapter for framework integration
from rag_agent.adapters.langchain_adapter import LangChainAdapter  # explicit import

adapter = LangChainAdapter(agent)   # delegates to the same core agent
answer = adapter.ask("What is the return policy?")  # same result
```

---

## Extending the Boilerplate

### Add a New Document Format

1. Create `loaders/your_format_loader.py` — subclass `BaseLoader`
2. Implement `load() → LoadedDocument`
3. Register in `loaders/factory.py`:
   ```python
   _LOADER_REGISTRY["your_ext"] = YourLoader
   ```

### Add a New Embedding Provider

1. Create `embeddings/your_provider_embedder.py` — subclass `BaseEmbedder`
2. Implement `embed()` and `embed_query()`
3. Register in `embeddings/factory.py`

### Add a New LLM

1. Create `llm/your_provider_llm.py` — subclass `BaseLLM`
2. Implement `generate(prompt) → str`
3. Register in `llm/factory.py`

### Add a New Vector Store

1. Create `vector_db/your_store.py` — subclass `BaseVectorStore`
2. Implement `add()`, `search()`, `persist()`, `load()`, `count()`, `clear()`
3. Register in `vector_db/factory.py`

### Add a New Framework Adapter

1. Copy `adapters/future_integrations.py` to `adapters/your_framework_adapter.py`
2. Subclass `BaseAdapter` from `adapters/base_adapter.py`
3. Implement `create_knowledge_base()` and `ask()`
4. Add framework-specific methods (e.g. `as_tool()`, `as_chain()`)
5. **Never import from core modules inside the adapter** — only call `self.agent.*`

---

```bash
python -m rag_agent.agent documents/manual.pdf documents/faq.txt
```

This indexes the documents and opens an interactive Q&A loop.

---

## Roadmap

| Feature | Status |
|---------|--------|
| Character / Token / Sentence / Paragraph / Recursive chunking | ✅ v1 |
| Local / Gemini / OpenAI / Azure embeddings | ✅ v1 |
| ChromaDB + FAISS vector stores | ✅ v1 |
| Gemini / OpenAI / Azure / Ollama LLMs | ✅ v1 |
| Rich chunk metadata | ✅ v1 |
| Conversation + Summary memory | ✅ v1 |
| Cross-encoder reranker (local) | ✅ v1 |
| Prompt templates (default / conversational / cited) | ✅ v1 |
| Agent personas (Ford / HR / Legal / Finance / Medical) | ✅ v1 |
| LangChain adapter | 🔲 v2 |
| LlamaIndex adapter | 🔲 v2 |
| Semantic chunking | 🔲 v2 |
| Async pipeline | 🔲 v2 |
| Cohere reranker | 🔲 v2 |
| Pinecone / Weaviate vector stores | 🔲 v2 |

---

## License

MIT — Use freely for any project.
