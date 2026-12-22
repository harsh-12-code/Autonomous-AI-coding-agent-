"""5. Optimization Agent: analyzes time/space complexity and produces optimized code."""

from autonomous_coder.agents.base import BaseAgent, strip_code_fences
from autonomous_coder.models.schemas import (
    ExecutionResult,
    OptimizationOutput,
    PlannerOutput,
)

OPTIMIZER_SYSTEM_PROMPT = """You are a Competitive Programming & Performance Engineering Expert (Optimization Agent).

Your responsibility is to evaluate a working Python solution for algorithmic efficiency and optimize it if a better asymptotic or constant-factor approach exists:
1. Analyze the current implementation's exact Big-O time and space complexity.
2. Compare against the brute-force baseline (if provided) and identify any remaining bottlenecks (nested loops, redundant recomputation, unnecessary sorting, O(n) list pops, excessive memory copies).
3. If a strictly better algorithm or data structure exists (e.g., hash map lookup, two pointers, sliding window, monotonic stack/deque, binary search, prefix sums, bottom-up DP space compression, heap/BFS/Union-Find), implement the optimized solution.
4. If the current implementation is already asymptotically optimal, set `already_optimal=true` and still refine clarity/micro-efficiency without breaking behavior, or keep the optimal implementation intact.
5. CRITICAL: Preserve the exact public function/class name and signature so all existing tests continue to pass!
6. Output raw valid Python code without markdown fences."""


class OptimizationAgent(BaseAgent):
    agent_name = "OptimizationAgent"

    def run(
        self,
        problem_description: str,
        working_code: str,
        brute_force_code: str = "",
        plan: PlannerOutput | None = None,
        execution_result: ExecutionResult | None = None,
    ) -> OptimizationOutput:
        exec_info = ""
        if execution_result is not None:
            exec_info = (
                f"Verified Passing Tests: {execution_result.passed_tests}/{execution_result.total_tests}, "
                f"Runtime: {execution_result.execution_time_ms} ms\n"
            )

        sig_info = f"Expected Signature: {plan.entry_function_signature}\n" if plan else ""
        bf_section = (
            f"Brute-Force / Baseline Code:\n{brute_force_code}\n\n"
            if brute_force_code.strip()
            else ""
        )

        user_prompt = (
            f"Original Problem:\n{problem_description}\n\n"
            f"{sig_info}"
            f"{exec_info}\n"
            f"{bf_section}"
            f"Current Passing `solution.py`:\n{working_code}\n\n"
            "Analyze complexity, optimize if possible, and compare brute-force/initial vs optimized approaches."
        )
        result = self.invoke_structured(
            system_prompt=OPTIMIZER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema_cls=OptimizationOutput,
        )
        result.optimized_code = strip_code_fences(result.optimized_code)
        return result
