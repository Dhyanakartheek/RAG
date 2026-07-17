"""
Central configuration system for the RAG Agent.

All knobs and switches live here. Settings are loaded from:
  1. config/config.yaml  (structural / behavioural settings)
  2. Environment variables (secrets — API keys, endpoints)

Never store secrets in config.yaml. Use .env or shell env vars instead.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Sub-config models
# ---------------------------------------------------------------------------

class ChunkingConfig(BaseModel):
    """Controls how documents are split into chunks."""

    strategy: Literal[
        "character", "token", "sentence", "paragraph", "recursive", "semantic"
    ] = "recursive"
    chunk_size: int = Field(512, ge=64, description="Target chunk size.")
    chunk_overlap: int = Field(
        50, ge=0, description="Overlap between consecutive chunks."
    )


class EmbeddingConfig(BaseModel):
    """Embedding model configuration."""

    model_config = {"protected_namespaces": ()}

    provider: Literal["local", "gemini", "openai", "azure"] = "local"
    model_name: str = "all-MiniLM-L6-v2"
    api_key: Optional[str] = None
    # Azure-specific
    azure_endpoint: Optional[str] = None
    azure_deployment: Optional[str] = None
    azure_api_version: str = "2024-02-01"
    # Batch size for embedding API calls
    batch_size: int = 32


class VectorDBConfig(BaseModel):
    """Vector database configuration."""

    backend: Literal["chroma", "faiss"] = "chroma"
    persist_directory: str = "./vector_store"
    collection_name: str = "rag_knowledge_base"


class RetrieverConfig(BaseModel):
    """Retrieval settings."""

    top_k: int = Field(5, ge=1, description="Number of chunks to retrieve.")
    similarity_method: Literal["cosine", "dot", "euclidean"] = "cosine"


class RerankerConfig(BaseModel):
    """Reranker configuration. Enabled only when agent.use_reranker = true."""

    model_config = {"protected_namespaces": ()}

    provider: Literal["local", "cohere"] = "local"
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_n: int = Field(
        3, ge=1, description="Number of top chunks to keep after reranking."
    )


class LLMConfig(BaseModel):
    """Language model configuration."""

    model_config = {"protected_namespaces": ()}

    provider: Literal["gemini", "openai", "azure", "local"] = "gemini"
    model_name: str = "gemini-1.5-flash"
    api_key: Optional[str] = None
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    top_p: float = Field(0.95, ge=0.0, le=1.0)
    top_k: int = Field(40, ge=1)
    max_tokens: int = Field(2048, ge=64)
    # Azure-specific
    azure_endpoint: Optional[str] = None
    azure_deployment: Optional[str] = None
    azure_api_version: str = "2024-02-01"
    # Local LLM (Ollama) specific
    base_url: str = "http://localhost:11434"


class MemoryConfig(BaseModel):
    """Conversation memory configuration. Used when agent.use_memory = true."""

    type: Literal["conversation", "summary"] = "conversation"
    max_history: int = Field(
        10, ge=1, description="Max turns to keep in conversation memory."
    )
    summary_model: Optional[str] = None  # LLM model for summary memory compression


class AgentConfig(BaseModel):
    """Top-level agent feature flags and observability settings."""

    use_reranker: bool = False
    use_memory: bool = False
    use_metadata: bool = True
    verbose: bool = True
    logging_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


# ---------------------------------------------------------------------------
# Root Settings
# ---------------------------------------------------------------------------

class Settings(BaseModel):
    """Complete RAG Agent configuration."""

    chunking: ChunkingConfig = ChunkingConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    vector_db: VectorDBConfig = VectorDBConfig()
    retriever: RetrieverConfig = RetrieverConfig()
    reranker: RerankerConfig = RerankerConfig()
    llm: LLMConfig = LLMConfig()
    memory: MemoryConfig = MemoryConfig()
    agent: AgentConfig = AgentConfig()


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base (non-None values only)."""
    result = {**base}
    for key, value in override.items():
        if value is None:
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_settings(config_path: Optional[str] = None) -> Settings:
    """
    Load Settings from a YAML file, then overlay secrets from environment vars.

    Resolution order (later wins):
      1. Pydantic model defaults
      2. config/config.yaml  (or ``config_path`` if provided)
      3. Environment variables (see .env.example)

    Args:
        config_path: Explicit path to a YAML config file.
                     Defaults to ``<package_root>/config/config.yaml``.

    Returns:
        A fully populated :class:`Settings` instance.
    """
    config_data: dict = {}

    # Resolve YAML path
    if config_path is None:
        default_path = Path(__file__).parent / "config.yaml"
        if default_path.exists():
            config_path = str(default_path)

    if config_path and Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
            config_data = loaded if isinstance(loaded, dict) else {}

    # Environment variable overrides (secrets only — never put keys in YAML)
    env_overrides: dict = {
        "embedding": {
            "api_key": (
                os.environ.get("EMBEDDING_API_KEY")
                or os.environ.get("GEMINI_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
            ),
            "azure_endpoint": os.environ.get("AZURE_EMBEDDING_ENDPOINT"),
            "azure_deployment": os.environ.get("AZURE_EMBEDDING_DEPLOYMENT"),
        },
        "llm": {
            "api_key": (
                os.environ.get("LLM_API_KEY")
                or os.environ.get("GEMINI_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
            ),
            "azure_endpoint": os.environ.get("AZURE_OPENAI_ENDPOINT"),
            "azure_deployment": os.environ.get("AZURE_OPENAI_DEPLOYMENT"),
        },
    }

    config_data = _deep_merge(config_data, env_overrides)
    return Settings(**config_data)
