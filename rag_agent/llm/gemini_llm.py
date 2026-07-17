"""
Google Gemini LLM provider.

Requires: ``google-generativeai``  (``pip install google-generativeai``)
Set env var: ``GEMINI_API_KEY`` or ``LLM_API_KEY``
"""

from __future__ import annotations

from .base import BaseLLM
from ..utils import get_logger

logger = get_logger(__name__)


class GeminiLLM(BaseLLM):
    """
    Generate text using the Google Gemini API.

    Args:
        model_name:   Gemini model (default: ``"gemini-1.5-flash"``).
        api_key:      Google AI API key.
        temperature:  Sampling temperature.
        top_p:        Nucleus sampling.
        top_k:        Top-K sampling.
        max_tokens:   Maximum output tokens.
    """

    def __init__(
        self,
        model_name: str = "gemini-1.5-flash",
        api_key: str | None = None,
        temperature: float = 0.2,
        top_p: float = 0.95,
        top_k: int = 40,
        max_tokens: int = 2048,
    ) -> None:
        super().__init__(model_name, temperature, top_p, top_k, max_tokens)
        self._api_key = api_key
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                import google.generativeai as genai  # noqa: PLC0415
            except ImportError as exc:
                raise ImportError(
                    "google-generativeai is required for Gemini LLM. "
                    "Install with: pip install google-generativeai"
                ) from exc

            import os
            key = self._api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("LLM_API_KEY")
            if not key:
                raise ValueError(
                    "Gemini API key not found. Set GEMINI_API_KEY environment variable."
                )
            genai.configure(api_key=key)

            generation_config = genai.GenerationConfig(
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                max_output_tokens=self.max_tokens,
            )
            self._model = genai.GenerativeModel(
                model_name=self.model_name,
                generation_config=generation_config,
            )
            logger.info("✅ Gemini LLM configured (model: %s).", self.model_name)
        return self._model

    def generate(self, prompt: str) -> str:
        model = self._get_model()
        try:
            response = model.generate_content(prompt)
            return response.text.strip()
        except Exception as exc:
            raise RuntimeError(f"Gemini generation failed: {exc}") from exc
