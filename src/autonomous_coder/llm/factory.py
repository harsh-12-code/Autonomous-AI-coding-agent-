"""Modular LLM provider factory supporting OpenAI and compatible/alternative providers."""

import importlib
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import AzureChatOpenAI, ChatOpenAI

from autonomous_coder.config import Settings, get_settings


class LLMConfigurationError(ValueError):
    """Raised when required provider credentials or packages are missing."""


class LLMProviderFactory:
    """Factory that constructs LangChain BaseChatModel instances across providers."""

    SUPPORTED_PROVIDERS = (
        "openai",
        "openai_compatible",
        "azure_openai",
        "ollama",
        "anthropic",
        "google",
    )

    @classmethod
    def create(
        cls,
        provider: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        settings: Settings | None = None,
        **extra_kwargs: Any,
    ) -> BaseChatModel:
        cfg = settings or get_settings()
        selected_provider = (provider or cfg.llm_provider).lower().strip()
        selected_model = model or cfg.llm_model
        selected_temp = cfg.llm_temperature if temperature is None else temperature

        if selected_provider == "openai":
            if not cfg.openai_api_key:
                raise LLMConfigurationError(
                    "OPENAI_API_KEY is required for provider 'openai'. "
                    "Set it in .env or switch LLM_PROVIDER (e.g., 'ollama' or 'openai_compatible')."
                )
            kwargs: dict[str, Any] = {
                "model": selected_model,
                "temperature": selected_temp,
                "api_key": cfg.openai_api_key,
                "timeout": cfg.llm_request_timeout,
            }
            if cfg.openai_base_url:
                kwargs["base_url"] = cfg.openai_base_url
            kwargs.update(extra_kwargs)
            return ChatOpenAI(**kwargs)

        if selected_provider == "openai_compatible":
            if not cfg.openai_base_url:
                raise LLMConfigurationError(
                    "OPENAI_BASE_URL is required for provider 'openai_compatible'."
                )
            kwargs = {
                "model": selected_model,
                "temperature": selected_temp,
                "api_key": cfg.openai_api_key or "not-needed",
                "base_url": cfg.openai_base_url,
                "timeout": cfg.llm_request_timeout,
            }
            kwargs.update(extra_kwargs)
            return ChatOpenAI(**kwargs)

        if selected_provider == "ollama":
            kwargs = {
                "model": selected_model,
                "temperature": selected_temp,
                "api_key": "ollama",
                "base_url": cfg.ollama_base_url,
                "timeout": cfg.llm_request_timeout,
            }
            kwargs.update(extra_kwargs)
            return ChatOpenAI(**kwargs)

        if selected_provider == "azure_openai":
            if not (cfg.azure_openai_api_key and cfg.azure_openai_endpoint and cfg.azure_openai_deployment):
                raise LLMConfigurationError(
                    "AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, and AZURE_OPENAI_DEPLOYMENT are required."
                )
            return AzureChatOpenAI(
                azure_endpoint=cfg.azure_openai_endpoint,
                api_key=cfg.azure_openai_api_key,
                azure_deployment=cfg.azure_openai_deployment,
                api_version=cfg.azure_openai_api_version,
                temperature=selected_temp,
                timeout=cfg.llm_request_timeout,
                **extra_kwargs,
            )

        if selected_provider == "anthropic":
            if not cfg.anthropic_api_key:
                raise LLMConfigurationError("ANTHROPIC_API_KEY is required for provider 'anthropic'.")
            try:
                mod = importlib.import_module("langchain_anthropic")
            except ImportError as exc:
                raise LLMConfigurationError(
                    "Install 'langchain-anthropic' to use the 'anthropic' provider."
                ) from exc
            return mod.ChatAnthropic(
                model=selected_model,
                temperature=selected_temp,
                api_key=cfg.anthropic_api_key,
                timeout=cfg.llm_request_timeout,
                **extra_kwargs,
            )

        if selected_provider == "google":
            if not cfg.google_api_key:
                raise LLMConfigurationError("GOOGLE_API_KEY is required for provider 'google'.")
            try:
                mod = importlib.import_module("langchain_google_genai")
            except ImportError as exc:
                raise LLMConfigurationError(
                    "Install 'langchain-google-genai' to use the 'google' provider."
                ) from exc
            return mod.ChatGoogleGenerativeAI(
                model=selected_model,
                temperature=selected_temp,
                google_api_key=cfg.google_api_key,
                **extra_kwargs,
            )

        raise LLMConfigurationError(
            f"Unsupported LLM provider '{selected_provider}'. "
            f"Supported providers: {', '.join(cls.SUPPORTED_PROVIDERS)}."
        )


def get_chat_model(
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    settings: Settings | None = None,
    **extra_kwargs: Any,
) -> BaseChatModel:
    """Convenience wrapper around LLMProviderFactory.create."""
    return LLMProviderFactory.create(
        provider=provider,
        model=model,
        temperature=temperature,
        settings=settings,
        **extra_kwargs,
    )
