"""1. Planner Agent: analyzes requirements, constraints, algorithms, and steps."""

from autonomous_coder.agents.base import BaseAgent
from autonomous_coder.models.schemas import PlannerOutput

PLANNER_SYSTEM_PROMPT = """You are an expert Staff Software Engineer and Algorithms Architect (Planner Agent).

Your responsibility is to thoroughly analyze a natural-language programming problem BEFORE any code is written:
1. Clarify the exact requirements and restate the problem concisely.
2. Identify the algorithmic category (arrays, strings, recursion, dynamic_programming, trees, graphs, or general).
3. Extract all explicit and implicit constraints (input sizes, value bounds, mutability, empty inputs, duplicates, cycles, negative numbers, etc.).
4. Define exact input/output types and a clean, standard Python entry function or class signature.
5. Select the most appropriate algorithms and data structures.
6. Enumerate concrete edge cases that the coding and testing agents must cover.
7. Break the implementation down into clear, modular steps.

Be precise, deterministic, and practical. Do not write the full code implementation yet."""


class PlannerAgent(BaseAgent):
    agent_name = "PlannerAgent"

    def run(self, problem_description: str, language: str = "python") -> PlannerOutput:
        user_prompt = (
            f"Target Language: {language}\n\n"
            f"Programming Problem:\n{problem_description}\n\n"
            "Analyze the problem and produce a complete engineering plan."
        )
        return self.invoke_structured(
            system_prompt=PLANNER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema_cls=PlannerOutput,
        )
