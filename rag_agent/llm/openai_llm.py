"""
OpenAI LLM provider.

Requires: ``openai``  (``pip install openai``)
Set env var: ``OPENAI_API_KEY`` or ``LLM_API_KEY``
"""

from __future__ import annotations

from .base import BaseLLM
from ..utils import get_logger

logger = get_logger(__name__)


class OpenAILLM(BaseLLM):
    """
    Generate text using the OpenAI Chat Completions API.

    Args:
        model_name:   OpenAI model (default: ``"gpt-4o-mini"``).
        api_key:      OpenAI API key.
        temperature:  Sampling temperature.
        top_p:        Nucleus sampling.
        max_tokens:   Maximum output tokens.
    """

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        api_key: str | None = None,
        temperature: float = 0.2,
        top_p: float = 0.95,
        top_k: int = 40,   # not supported by OpenAI; kept for API parity
        max_tokens: int = 2048,
    ) -> None:
        super().__init__(model_name, temperature, top_p, top_k, max_tokens)
        self._api_key = api_key
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI  # noqa: PLC0415
            except ImportError as exc:
                raise ImportError(
                    "openai is required for OpenAI LLM. "
                    "Install with: pip install openai"
                ) from exc

            import os
            key = self._api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY")
            if not key:
                raise ValueError(
                    "OpenAI API key not found. Set OPENAI_API_KEY environment variable."
                )
            self._client = OpenAI(api_key=key)
            logger.info("✅ OpenAI LLM configured (model: %s).", self.model_name)
        return self._client

    def generate(self, prompt: str) -> str:
        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
            )
            return response.choices[0].message.content.strip()
        except Exception as exc:
            raise RuntimeError(f"OpenAI generation failed: {exc}") from exc
