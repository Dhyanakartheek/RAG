"""LLM factory — maps provider names to :class:`BaseLLM` instances."""

from __future__ import annotations

from ..config.settings import LLMConfig
from ..utils import get_logger
from .base import BaseLLM

logger = get_logger(__name__)


def get_llm(config: LLMConfig) -> BaseLLM:
    """
    Instantiate and return the LLM specified by ``config.provider``.

    Args:
        config: An :class:`LLMConfig` instance from the central settings.

    Returns:
        A fully configured :class:`BaseLLM` subclass.

    Raises:
        ValueError: If ``config.provider`` is not a recognised value.
    """
    provider = config.provider.lower()
    logger.debug("Building LLM: provider=%s, model=%s", provider, config.model_name)

    common = dict(
        temperature=config.temperature,
        top_p=config.top_p,
        top_k=config.top_k,
        max_tokens=config.max_tokens,
    )

    if provider == "gemini":
        from .gemini_llm import GeminiLLM  # noqa: PLC0415
        return GeminiLLM(
            model_name=config.model_name or "gemini-1.5-flash",
            api_key=config.api_key,
            **common,
        )

    elif provider == "openai":
        from .openai_llm import OpenAILLM  # noqa: PLC0415
        return OpenAILLM(
            model_name=config.model_name or "gpt-4o-mini",
            api_key=config.api_key,
            **common,
        )

    elif provider == "azure":
        from .azure_llm import AzureLLM  # noqa: PLC0415
        return AzureLLM(
            model_name=config.model_name or config.azure_deployment or "gpt-4o",
            api_key=config.api_key,
            azure_endpoint=config.azure_endpoint,
            api_version=config.azure_api_version,
            **common,
        )

    elif provider == "local":
        from .local_llm import LocalLLM  # noqa: PLC0415
        return LocalLLM(
            model_name=config.model_name or "llama3",
            base_url=config.base_url,
            **common,
        )

    else:
        raise ValueError(
            f"Unknown LLM provider: '{provider}'. "
            "Valid options: gemini, openai, azure, local."
        )
