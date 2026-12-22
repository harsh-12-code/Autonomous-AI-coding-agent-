"""LangChain callback and pricing table for real token and API cost tracking."""

from dataclasses import dataclass
from threading import Lock
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from autonomous_coder.models.schemas import TokenUsageSummary

# USD per 1M tokens: (input_per_1m, output_per_1m)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "o3-mini": (1.10, 4.40),
    "o4-mini": (1.10, 4.40),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-7-sonnet-latest": (3.00, 15.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "ollama": (0.0, 0.0),
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int, provider: str = "") -> float:
    """Calculate estimated API cost in USD from observed token counts."""
    if provider == "ollama":
        return 0.0
    normalized = model.lower().strip()
    pricing = MODEL_PRICING_PER_1M.get(normalized)
    if pricing is None:
        # Prefix match for dated model snapshots (e.g. gpt-4o-mini-2024-07-18)
        for key, val in MODEL_PRICING_PER_1M.items():
            if normalized.startswith(key):
                pricing = val
                break
    if pricing is None:
        pricing = (0.50, 1.50)  # Conservative fallback if unknown model
    input_cost = (prompt_tokens / 1_000_000.0) * pricing[0]
    output_cost = (completion_tokens / 1_000_000.0) * pricing[1]
    return round(input_cost + output_cost, 6)


@dataclass
class _Counters:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class TokenAccountingCallback(BaseCallbackHandler):
    """Thread-safe callback capturing actual token counts from LangChain calls."""

    def __init__(self, provider: str = "", model: str = "") -> None:
        super().__init__()
        self.provider = provider
        self.model = model
        self._lock = Lock()
        self._counters = _Counters()

    def record_usage(self, prompt_tokens: int, completion_tokens: int, total_tokens: int | None = None) -> None:
        with self._lock:
            self._counters.prompt_tokens += max(0, int(prompt_tokens))
            self._counters.completion_tokens += max(0, int(completion_tokens))
            if total_tokens is not None and total_tokens > 0:
                self._counters.total_tokens += int(total_tokens)
            else:
                self._counters.total_tokens += max(0, int(prompt_tokens)) + max(0, int(completion_tokens))

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        prompt = 0
        completion = 0
        total = 0

        if response.llm_output:
            usage = response.llm_output.get("token_usage") or response.llm_output.get("usage") or {}
            prompt = usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
            completion = usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
            total = usage.get("total_tokens", 0) or 0

        if prompt == 0 and completion == 0 and response.generations:
            for item in response.generations:
                gens = item if isinstance(item, (list, tuple)) else [item]
                for gen in gens:
                    msg = getattr(gen, "message", None)
                    if msg is None:
                        continue
                    meta = getattr(msg, "usage_metadata", None) or {}
                    if meta:
                        prompt += meta.get("input_tokens", 0) or 0
                        completion += meta.get("output_tokens", 0) or 0
                        total += meta.get("total_tokens", 0) or 0
                    else:
                        rmeta = getattr(msg, "response_metadata", None) or {}
                        tu = rmeta.get("token_usage") or {}
                        prompt += tu.get("prompt_tokens", 0) or 0
                        completion += tu.get("completion_tokens", 0) or 0
                        total += tu.get("total_tokens", 0) or 0

        if prompt or completion or total:
            self.record_usage(prompt, completion, total)

    def summary(self) -> TokenUsageSummary:
        with self._lock:
            p = self._counters.prompt_tokens
            c = self._counters.completion_tokens
            t = self._counters.total_tokens
        return TokenUsageSummary(
            prompt_tokens=p,
            completion_tokens=c,
            total_tokens=t,
            estimated_cost_usd=estimate_cost_usd(self.model, p, c, self.provider),
            provider=self.provider,
            model=self.model,
        )
