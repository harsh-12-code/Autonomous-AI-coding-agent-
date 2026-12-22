"""Tests for configuration, modular LLM provider factory, and token/cost accounting."""

from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.messages import AIMessage
import pytest

from autonomous_coder.config import Settings
from autonomous_coder.llm.callbacks import TokenAccountingCallback, estimate_cost_usd
from autonomous_coder.llm.factory import LLMConfigurationError, LLMProviderFactory


def test_estimate_cost_usd() -> None:
    # gpt-4o-mini: $0.15/1M input, $0.60/1M output
    cost = estimate_cost_usd("gpt-4o-mini", prompt_tokens=1_000_000, completion_tokens=1_000_000)
    assert cost == pytest.approx(0.75, abs=1e-6)
    assert estimate_cost_usd("llama3", 10_000, 5_000, provider="ollama") == 0.0


def test_token_accounting_callback() -> None:
    cb = TokenAccountingCallback(provider="openai", model="gpt-4o-mini")
    msg = AIMessage(
        content="ok",
        usage_metadata={"input_tokens": 500, "output_tokens": 250, "total_tokens": 750},
    )
    res = ChatResult(generations=[ChatGeneration(message=msg)])
    cb.on_llm_end(res)
    summary = cb.summary()
    assert summary.prompt_tokens == 500
    assert summary.completion_tokens == 250
    assert summary.total_tokens == 750
    assert summary.estimated_cost_usd > 0.0


def test_llm_factory_modular_providers() -> None:
    cfg_openai = Settings(llm_provider="openai", openai_api_key="sk-test", llm_model="gpt-4o-mini")
    llm_openai = LLMProviderFactory.create(settings=cfg_openai)
    assert llm_openai.model_name == "gpt-4o-mini"

    cfg_compat = Settings(
        llm_provider="openai_compatible",
        openai_base_url="http://localhost:8080/v1",
        llm_model="qwen-2.5-coder",
    )
    llm_compat = LLMProviderFactory.create(settings=cfg_compat)
    assert llm_compat.model_name == "qwen-2.5-coder"

    cfg_ollama = Settings(llm_provider="ollama", llm_model="codellama")
    llm_ollama = LLMProviderFactory.create(settings=cfg_ollama)
    assert llm_ollama.model_name == "codellama"


def test_llm_factory_validation_errors() -> None:
    with pytest.raises(LLMConfigurationError):
        LLMProviderFactory.create(settings=Settings(llm_provider="openai", openai_api_key=None))

    with pytest.raises(LLMConfigurationError):
        LLMProviderFactory.create(settings=Settings(llm_provider="openai_compatible", openai_base_url=None))

    with pytest.raises(LLMConfigurationError):
        LLMProviderFactory.create(settings=Settings(llm_provider="azure_openai"))
