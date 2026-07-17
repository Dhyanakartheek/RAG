"""
Azure OpenAI LLM provider.

Requires: ``openai``  (``pip install openai``)
Set env vars: ``AZURE_OPENAI_ENDPOINT``, ``AZURE_OPENAI_DEPLOYMENT``,
              ``LLM_API_KEY`` or ``OPENAI_API_KEY``
"""

from __future__ import annotations

from .base import BaseLLM
from ..utils import get_logger

logger = get_logger(__name__)


class AzureLLM(BaseLLM):
    """
    Generate text using an Azure OpenAI chat deployment.

    Args:
        model_name:     Deployment name on Azure OpenAI.
        api_key:        Azure OpenAI API key.
        azure_endpoint: Azure OpenAI resource endpoint URL.
        api_version:    Azure API version string.
        temperature:    Sampling temperature.
        top_p:          Nucleus sampling.
        max_tokens:     Maximum output tokens.
    """

    def __init__(
        self,
        model_name: str = "gpt-4o",
        api_key: str | None = None,
        azure_endpoint: str | None = None,
        api_version: str = "2024-02-01",
        temperature: float = 0.2,
        top_p: float = 0.95,
        top_k: int = 40,
        max_tokens: int = 2048,
    ) -> None:
        super().__init__(model_name, temperature, top_p, top_k, max_tokens)
        self._api_key = api_key
        self._azure_endpoint = azure_endpoint
        self._api_version = api_version
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from openai import AzureOpenAI  # noqa: PLC0415
            except ImportError as exc:
                raise ImportError(
                    "openai is required for Azure LLM. "
                    "Install with: pip install openai"
                ) from exc

            import os
            key = self._api_key or os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
            endpoint = self._azure_endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT")

            if not key:
                raise ValueError("Azure API key not found. Set LLM_API_KEY environment variable.")
            if not endpoint:
                raise ValueError("Azure endpoint not found. Set AZURE_OPENAI_ENDPOINT environment variable.")

            self._client = AzureOpenAI(
                api_key=key,
                azure_endpoint=endpoint,
                api_version=self._api_version,
            )
            logger.info(
                "✅ Azure LLM configured (deployment: %s, endpoint: %s).",
                self.model_name, endpoint,
            )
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
            raise RuntimeError(f"Azure LLM generation failed: {exc}") from exc
