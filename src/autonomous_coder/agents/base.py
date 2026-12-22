"""Base agent utilities for structured LLM invocation, code sanitization, and logging."""

import json
import re
from typing import Any, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from autonomous_coder.llm.callbacks import TokenAccountingCallback
from autonomous_coder.models.schemas import AgentLogEntry

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"^```(?:python|py)?\s*\n(.*?)\n```$", re.DOTALL | re.IGNORECASE)
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)


def strip_code_fences(code: str) -> str:
    """Remove accidental markdown code fences from generated Python code."""
    cleaned = code.strip()
    match = _CODE_FENCE_RE.match(cleaned)
    if match:
        return match.group(1).strip() + "\n"
    return cleaned + ("\n" if cleaned and not cleaned.endswith("\n") else "")


def _extract_json_object(raw_text: str) -> str:
    """Extract JSON object string from raw LLM output."""
    text = raw_text.strip()
    match = _JSON_BLOCK_RE.search(text)
    if match:
        return match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


class BaseAgent:
    """Shared base class for all specialized coding agents."""

    agent_name: str = "BaseAgent"

    def __init__(
        self,
        llm: BaseChatModel,
        token_callback: TokenAccountingCallback | None = None,
    ) -> None:
        self.llm = llm
        self.token_callback = token_callback

    def log(
        self,
        message: str,
        level: str = "INFO",
        metadata: dict[str, Any] | None = None,
    ) -> AgentLogEntry:
        return AgentLogEntry(
            agent=self.agent_name,
            level=level,  # type: ignore[arg-type]
            message=message,
            metadata=metadata or {},
        )

    def invoke_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_cls: type[T],
    ) -> T:
        """Invoke the LLM and validate output against a Pydantic schema.

        Uses native structured output when available and falls back to strict
        JSON-schema prompting for providers/models without tool-calling support.
        """
        callbacks = [self.token_callback] if self.token_callback is not None else []
        invoke_config: dict[str, Any] = {"callbacks": callbacks} if callbacks else {}

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        # Attempt 1: Native structured output (supports OpenAI, Anthropic, Gemini, etc.)
        try:
            structured_llm = self.llm.with_structured_output(schema_cls, include_raw=True)
            result = structured_llm.invoke(messages, config=invoke_config)
            if isinstance(result, dict) and "parsed" in result:
                parsed = result["parsed"]
                if isinstance(parsed, schema_cls):
                    return parsed
                if parsed is not None:
                    return schema_cls.model_validate(parsed)
                raw_msg = result.get("raw")
                if raw_msg is not None and hasattr(raw_msg, "content"):
                    json_str = _extract_json_object(str(raw_msg.content))
                    return schema_cls.model_validate_json(json_str)
            elif isinstance(result, schema_cls):
                return result
        except (NotImplementedError, AttributeError, TypeError):
            # Model or provider does not implement with_structured_output
            pass
        except Exception:
            # Fall through to JSON prompt fallback in case provider rejected tool schema
            pass

        # Attempt 2: JSON-schema prompt fallback
        schema_json = json.dumps(schema_cls.model_json_schema(), indent=2)
        fallback_system = (
            f"{system_prompt}\n\n"
            "CRITICAL OUTPUT FORMAT:\n"
            "Respond ONLY with a single valid JSON object matching this JSON Schema. "
            "Do not include commentary outside the JSON.\n"
            f"Schema:\n{schema_json}"
        )
        fallback_messages = [
            SystemMessage(content=fallback_system),
            HumanMessage(content=user_prompt),
        ]
        response = self.llm.invoke(fallback_messages, config=invoke_config)
        content = response.content if hasattr(response, "content") else str(response)
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        json_str = _extract_json_object(str(content))
        return schema_cls.model_validate_json(json_str)
