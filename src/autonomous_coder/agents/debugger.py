"""4. Debugging Agent: analyzes test failures/errors, identifies root cause, and fixes code."""

import json

from autonomous_coder.agents.base import BaseAgent, strip_code_fences
from autonomous_coder.models.schemas import (
    DebugIterationRecord,
    DebugOutput,
    ExecutionResult,
)

DEBUGGER_SYSTEM_PROMPT = """You are an Expert Systems & Algorithms Debugger (Debugging Agent).

Your responsibility is to diagnose why the current Python implementation failed in the isolated Docker test execution and produce a clean, complete fix:
1. Analyze the exact pytest failures, tracebacks, edge cases, or timeout errors.
2. Pinpoint the precise root cause (off-by-one error, wrong base case, mutation bug, signature mismatch, integer/float edge case, algorithmic complexity timeout, etc.).
3. Review any previous debugging attempts so you DO NOT repeat an already-failed change.
4. Preserve the required entry function/class signature from `solution.py`.
5. Return the COMPLETE corrected Python source code (not a partial diff) without markdown fences."""


class DebuggingAgent(BaseAgent):
    agent_name = "DebuggingAgent"

    def run(
        self,
        problem_description: str,
        current_code: str,
        pytest_code: str,
        execution_result: ExecutionResult,
        prior_debug_history: list[DebugIterationRecord] | None = None,
    ) -> DebugOutput:
        failed_details = [
            r.model_dump()
            for r in execution_result.test_results
            if r.status in ("failed", "error")
        ]
        prior_summaries = [
            {
                "iteration": item.iteration,
                "root_cause": item.root_cause,
                "fix_summary": item.fix_summary,
            }
            for item in (prior_debug_history or [])
        ]

        user_prompt = (
            f"Original Problem:\n{problem_description}\n\n"
            f"Current Failing `solution.py`:\n{current_code}\n\n"
            f"Test Suite `test_solution.py`:\n{pytest_code}\n\n"
            f"Execution Summary:\n"
            f"- Exit Code: {execution_result.exit_code}\n"
            f"- Timed Out: {execution_result.timed_out}\n"
            f"- Passed: {execution_result.passed_tests}/{execution_result.total_tests}\n"
            f"- Failed Tests: {json.dumps(failed_details, indent=2)}\n"
            f"- Stdout:\n{execution_result.stdout[-2500:]}\n"
            f"- Stderr:\n{execution_result.stderr[-1500:]}\n\n"
            f"Prior Debugging History:\n{json.dumps(prior_summaries, indent=2)}\n\n"
            "Identify the root cause and produce the complete fixed `solution.py`."
        )
        result = self.invoke_structured(
            system_prompt=DEBUGGER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema_cls=DebugOutput,
        )
        result.fixed_code = strip_code_fences(result.fixed_code)
        return result
