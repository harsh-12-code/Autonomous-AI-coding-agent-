"""3. Testing Agent: independently generates comprehensive pytest test suites and runs them in Docker."""

import json

from autonomous_coder.agents.base import BaseAgent, strip_code_fences
from autonomous_coder.models.schemas import (
    ExecutionResult,
    PlannerOutput,
    TestCaseMeta,
    TestSuiteOutput,
)
from autonomous_coder.sandbox.docker_runner import DockerSandbox

TESTER_SYSTEM_PROMPT = """You are a Principal SDET / Verification Engineer (Testing Agent).

Your responsibility is to INDEPENDENTLY verify a Python solution against the problem specification WITHOUT blindly trusting the Coding Agent's implementation:
1. Generate a comprehensive `pytest` test file (`test_solution.py`) that imports the target symbol(s) from `solution` (e.g., `from solution import ...`).
2. Cover ALL four categories of test cases:
   - `normal`: representative typical inputs and multi-step scenarios.
   - `boundary`: minimum/maximum bounds, single-element, zero, negative values, duplicates.
   - `edge`: empty inputs, disconnected graphs, skewed/single-node trees, cycles, ties, or invalid/trivial cases.
   - `stress`: larger structured inputs (e.g., hundreds or a few thousand elements) that complete well within a few seconds in Python to catch O(n^2)/exponential blowups or recursion depth issues.
3. Compute expected outputs carefully from the mathematical/problem specification. Never import or call the candidate solution inside expected-value computation.
4. If the problem uses Trees or Graphs (e.g., TreeNode/Node classes or adjacency lists), verify helper constructors cleanly inside `test_solution.py` matching the planned signature.
5. Every test function name MUST start with `test_` and match the `test_cases` metadata list."""


class TestingAgent(BaseAgent):
    __test__ = False
    agent_name = "TestingAgent"

    def generate_tests(
        self,
        problem_description: str,
        plan: PlannerOutput,
        entry_function: str,
    ) -> TestSuiteOutput:
        plan_json = json.dumps(plan.model_dump(), indent=2)
        user_prompt = (
            f"Original Problem:\n{problem_description}\n\n"
            f"Planner Specification:\n{plan_json}\n\n"
            f"Primary Entry Symbol in `solution.py`: {entry_function}\n\n"
            "Generate an independent, thorough pytest suite (`from solution import ...`) "
            "covering normal, boundary, edge, and stress cases."
        )
        suite = self.invoke_structured(
            system_prompt=TESTER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema_cls=TestSuiteOutput,
        )
        suite.pytest_code = strip_code_fences(suite.pytest_code)
        return suite

    def execute_in_sandbox(
        self,
        sandbox: DockerSandbox,
        solution_code: str,
        pytest_code: str,
        test_metadata: list[TestCaseMeta] | None = None,
    ) -> ExecutionResult:
        """Execute generated tests against solution_code strictly inside Docker."""
        return sandbox.run_pytest(
            solution_code=solution_code,
            pytest_code=pytest_code,
            test_metadata=test_metadata,
        )
