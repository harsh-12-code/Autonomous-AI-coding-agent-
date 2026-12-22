"""2. Coding Agent: generates clean, modular, executable Python code."""

import json

from autonomous_coder.agents.base import BaseAgent, strip_code_fences
from autonomous_coder.models.schemas import CoderOutput, PlannerOutput

CODER_SYSTEM_PROMPT = """You are a Senior Python Software Engineer (Coding Agent).

Your responsibility is to implement a clean, readable, modular, executable Python solution strictly following the Planner Agent's specification:
1. Use the exact entry function or class signature specified in the plan so independent tests can import it from `solution`.
2. Write self-contained standard-library Python code (no external third-party packages unless explicitly part of Python stdlib).
3. Include clear type hints, concise docstrings, input validation where appropriate, and handle edge cases gracefully.
4. Also provide a straightforward `brute_force_code` baseline implementation (using the same entry function name) when a brute-force/naive baseline makes sense for correctness cross-checking and optimization comparison; if the problem is already inherently O(n) or direct simulation, you may keep `brute_force_code` concise or equivalent.
5. Ensure the code has NO side effects on import (no top-level input(), network calls, or infinite loops).
6. Output raw valid Python source strings without markdown fences."""


class CodingAgent(BaseAgent):
    agent_name = "CodingAgent"

    def run(
        self,
        problem_description: str,
        plan: PlannerOutput,
        language: str = "python",
    ) -> CoderOutput:
        plan_json = json.dumps(plan.model_dump(), indent=2)
        user_prompt = (
            f"Target Language: {language}\n\n"
            f"Original Problem:\n{problem_description}\n\n"
            f"Architect's Plan:\n{plan_json}\n\n"
            "Write the modular Python solution (and brute-force baseline where applicable)."
        )
        result = self.invoke_structured(
            system_prompt=CODER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema_cls=CoderOutput,
        )
        result.solution_code = strip_code_fences(result.solution_code)
        if result.brute_force_code.strip():
            result.brute_force_code = strip_code_fences(result.brute_force_code)
        return result
