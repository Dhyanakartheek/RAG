"""
Local LLM provider via Ollama HTTP API.

Ollama lets you run open-source LLMs (Llama 3, Mistral, Gemma, Phi-3 …)
locally with a simple REST API. Start Ollama before using this provider:
  1. Install: https://ollama.ai/
  2. Pull a model: ``ollama pull llama3``
  3. Run the server: ``ollama serve``

No API key required. Completely offline.
"""

from __future__ import annotations

import json
import urllib.request

from .base import BaseLLM
from ..utils import get_logger

logger = get_logger(__name__)


class LocalLLM(BaseLLM):
    """
    Generate text using a local Ollama model.

    Args:
        model_name:   Ollama model name (e.g. ``"llama3"``, ``"mistral"``).
        base_url:     Ollama server URL (default: ``"http://localhost:11434"``).
        temperature:  Sampling temperature.
        top_p:        Nucleus sampling.
        top_k:        Top-K sampling.
        max_tokens:   Maximum output tokens.
    """

    def __init__(
        self,
        model_name: str = "llama3",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.2,
        top_p: float = 0.95,
        top_k: int = 40,
        max_tokens: int = 2048,
    ) -> None:
        super().__init__(model_name, temperature, top_p, top_k, max_tokens)
        self.base_url = base_url.rstrip("/")
        logger.info(
            "✅ Local LLM configured (model: %s, server: %s).",
            self.model_name, self.base_url,
        )

    def generate(self, prompt: str) -> str:
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "top_k": self.top_k,
                "num_predict": self.max_tokens,
            },
        }

        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = resp.read().decode("utf-8")
                result = json.loads(body)
                return result.get("response", "").strip()

        except Exception as exc:
            raise RuntimeError(
                f"Local LLM (Ollama) generation failed: {exc}\n"
                f"Is Ollama running at {self.base_url}? Try: ollama serve"
            ) from exc
