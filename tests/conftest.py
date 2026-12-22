"""Shared pytest fixtures: ScriptedChatModel, FakeDockerClient, and temp DB settings."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
import pytest

from autonomous_coder.config import Settings


class ScriptedChatModel(BaseChatModel):
    """Deterministic BaseChatModel returning scripted JSON payloads with token metadata."""

    responses: list[str]
    call_index: int = 0
    recorded_prompts: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-test-llm"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.recorded_prompts.append(messages)
        idx = min(self.call_index, len(self.responses) - 1)
        self.call_index += 1
        content = self.responses[idx]
        msg = AIMessage(
            content=content,
            usage_metadata={"input_tokens": 120, "output_tokens": 80, "total_tokens": 200},
        )
        return ChatResult(
            generations=[ChatGeneration(message=msg)],
            llm_output={
                "token_usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 80,
                    "total_tokens": 200,
                }
            },
        )


def make_plan_json(entry: str = "two_sum") -> str:
    return json.dumps(
        {
            "problem_summary": f"Implement `{entry}` efficiently.",
            "problem_category": "arrays",
            "constraints": ["O(n) time preferred", "Do not mutate inputs"],
            "inputs_description": "nums: list[int], target: int",
            "outputs_description": "list[int] of 2 indices",
            "entry_function_signature": f"def {entry}(nums: list[int], target: int) -> list[int]:",
            "selected_algorithms": ["Hash Map One-Pass"],
            "selected_data_structures": ["dict"],
            "edge_cases_to_handle": ["duplicates", "negative numbers", "no solution"],
            "implementation_steps": ["Iterate nums", "Check complement in dict", "Raise ValueError if missing"],
        }
    )


def make_coder_json(
    code: str = (
        "def two_sum(nums: list[int], target: int) -> list[int]:\n"
        "    seen: dict[int, int] = {}\n"
        "    for i, val in enumerate(nums):\n"
        "        comp = target - val\n"
        "        if comp in seen:\n"
        "            return [seen[comp], i]\n"
        "        seen[val] = i\n"
        "    raise ValueError('No solution')\n"
    ),
    brute_force: str = (
        "def two_sum(nums: list[int], target: int) -> list[int]:\n"
        "    for i in range(len(nums)):\n"
        "        for j in range(i + 1, len(nums)):\n"
        "            if nums[i] + nums[j] == target:\n"
        "                return [i, j]\n"
        "    raise ValueError('No solution')\n"
    ),
    entry: str = "two_sum",
) -> str:
    return json.dumps(
        {
            "entry_function": entry,
            "brute_force_code": brute_force,
            "solution_code": code,
            "design_notes": "Clean modular implementation.",
        }
    )


def make_tests_json() -> str:
    return json.dumps(
        {
            "pytest_code": (
                "import pytest\n"
                "from solution import two_sum\n\n"
                "def test_normal():\n"
                "    assert sorted(two_sum([2, 7, 11, 15], 9)) == [0, 1]\n\n"
                "def test_edge_no_solution():\n"
                "    with pytest.raises(ValueError):\n"
                "        two_sum([1, 2], 99)\n"
            ),
            "test_cases": [
                {"name": "test_normal", "category": "normal", "description": "Standard pair"},
                {"name": "test_edge_no_solution", "category": "edge", "description": "No valid pair"},
            ],
        }
    )


def make_debug_json(fixed_code: str) -> str:
    return json.dumps(
        {
            "root_cause": "Off-by-one / missing complement check.",
            "failing_tests_analysis": "test_normal failed due to wrong index lookup.",
            "fix_summary": "Corrected dictionary lookup logic.",
            "fixed_code": fixed_code,
        }
    )


def make_optimizer_json(optimized_code: str, already_optimal: bool = False) -> str:
    return json.dumps(
        {
            "initial_time_complexity": "O(n^2)",
            "initial_space_complexity": "O(1)",
            "bottleneck_analysis": "Nested loop scans all pairs.",
            "already_optimal": already_optimal,
            "optimized_time_complexity": "O(n)",
            "optimized_space_complexity": "O(n)",
            "optimization_strategy": "Single-pass hash map lookup.",
            "optimized_code": optimized_code,
            "comparison_summary": "Reduced quadratic time to linear time using a hash map.",
        }
    )


def make_review_json(approved: bool = True) -> str:
    return json.dumps(
        {
            "approved": approved,
            "correctness_score": 10,
            "code_quality_score": 9,
            "efficiency_score": 10,
            "edge_case_coverage_ok": True,
            "issues_found": [],
            "suggestions": [],
            "summary": "Verified correct, clean, and optimal.",
        }
    )


def make_explanation_json() -> str:
    return json.dumps(
        {
            "overview": "Uses a single-pass hash map for O(n) lookup.",
            "algorithm_explanation": "Stores seen values to indices while scanning once.",
            "data_structures_used": ["dict"],
            "time_complexity": "O(n)",
            "space_complexity": "O(n)",
            "debugging_summary": "Resolved initial test issue cleanly.",
            "optimization_summary": "Improved from O(n^2) brute force to O(n).",
            "step_by_step_walkthrough": ["Initialize dict", "Check target - val", "Return indices"],
        }
    )


class FakeDockerClient:
    """Mock Docker client capturing container security settings and simulating pytest outputs."""

    def __init__(self, outcomes: list[dict[str, Any]] | None = None) -> None:
        self.outcomes = list(outcomes or [])
        self.created_configs: list[dict[str, Any]] = []
        self.removed_ids: list[str] = []
        self.killed_ids: list[str] = []
        self.images = MagicMock()
        self.images.get.return_value = MagicMock()
        self.containers = self

    def ping(self) -> bool:
        return True

    def create(self, **kwargs: Any) -> Any:
        self.created_configs.append(kwargs)
        idx = len(self.created_configs) - 1
        outcome = self.outcomes[min(idx, len(self.outcomes) - 1)] if self.outcomes else {
            "exit_code": 0,
            "stdout": "test_solution.py::test_normal PASSED [50%]\ntest_solution.py::test_edge_no_solution PASSED [100%]\n2 passed in 0.02s\n",
            "stderr": "",
        }
        cid = f"fake_container_{idx:04d}"
        client_ref = self

        class _Container:
            id = cid

            def start(self) -> None:
                pass

            def wait(self, timeout: int = 10) -> dict[str, int]:
                if outcome.get("raise_timeout"):
                    raise TimeoutError("Read timed out")
                return {"StatusCode": outcome.get("exit_code", 0)}

            def kill(self) -> None:
                client_ref.killed_ids.append(cid)

            def logs(self, stdout: bool = True, stderr: bool = False) -> bytes:
                if stdout and not stderr:
                    return outcome.get("stdout", "").encode("utf-8")
                if stderr and not stdout:
                    return outcome.get("stderr", "").encode("utf-8")
                return b""

            def remove(self, force: bool = True) -> None:
                client_ref.removed_ids.append(cid)

        return _Container()


@pytest.fixture
def temp_settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_provider="openai",
        llm_model="gpt-4o-mini",
        openai_api_key="test-key",
        sqlite_db_path=str(tmp_path / "test_agent.db"),
        sandbox_timeout_seconds=5,
    )
