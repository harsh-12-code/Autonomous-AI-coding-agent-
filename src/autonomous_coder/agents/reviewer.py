"""6. Code Reviewer Agent: verifies correctness, quality, edge cases, and efficiency."""

import json

from autonomous_coder.agents.base import BaseAgent
from autonomous_coder.models.schemas import (
    ExecutionResult,
    OptimizationOutput,
    PlannerOutput,
    ReviewOutput,
)

REVIEWER_SYSTEM_PROMPT = """You are a Principal Software Engineer conducting a rigorous final Code Review (Code Reviewer Agent).

Evaluate the candidate Python solution across four dimensions:
1. Correctness: Does it satisfy every requirement and constraint in the problem?
2. Edge Cases: Are empty inputs, boundary values, duplicates, negative values, cycles, and large inputs handled safely?
3. Code Quality: Is the code readable, modular, well-typed, well-documented, and free of side effects or anti-patterns?
4. Algorithmic Efficiency: Is the time and space complexity appropriate and aligned with the optimization report?

Only set `approved=true` if the code actually passed sandbox verification AND has no correctness or edge-case defects."""


class CodeReviewerAgent(BaseAgent):
    agent_name = "CodeReviewerAgent"

    def run(
        self,
        problem_description: str,
        final_code: str,
        plan: PlannerOutput | None = None,
        execution_result: ExecutionResult | None = None,
        optimization: OptimizationOutput | None = None,
    ) -> ReviewOutput:
        exec_summary = (
            {
                "success": execution_result.success,
                "passed_tests": execution_result.passed_tests,
                "total_tests": execution_result.total_tests,
                "failed_tests": execution_result.failed_tests,
                "execution_time_ms": execution_result.execution_time_ms,
                "sandbox_error": execution_result.sandbox_error,
            }
            if execution_result
            else {}
        )
        opt_summary = optimization.model_dump(exclude={"optimized_code"}) if optimization else {}

        user_prompt = (
            f"Problem Description:\n{problem_description}\n\n"
            f"Plan Edge Cases:\n{json.dumps(plan.edge_cases_to_handle if plan else [], indent=2)}\n\n"
            f"Candidate Final Code:\n{final_code}\n\n"
            f"Independent Sandbox Test Result:\n{json.dumps(exec_summary, indent=2)}\n\n"
            f"Optimization Analysis:\n{json.dumps(opt_summary, indent=2)}\n\n"
            "Perform a thorough technical code review."
        )
        return self.invoke_structured(
            system_prompt=REVIEWER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema_cls=ReviewOutput,
        )
