"""7. Explanation Agent: explains algorithm, data structures, complexity, and changes."""

import json

from autonomous_coder.agents.base import BaseAgent
from autonomous_coder.models.schemas import (
    DebugIterationRecord,
    ExplanationOutput,
    OptimizationOutput,
    ReviewOutput,
)

EXPLAINER_SYSTEM_PROMPT = """You are a Senior Technical Educator & Staff Engineer (Explanation Agent).

Produce a crystal-clear, interview-ready technical explanation of the final verified solution:
1. High-level overview of the approach.
2. Detailed explanation of the algorithm and why each data structure was chosen.
3. Exact time and space complexity with clear justification.
4. Concise summary of what bugs were discovered and fixed during debugging (or state if all tests passed on the first run).
5. Summary of optimization improvements (brute-force/initial vs optimized).
6. Concrete step-by-step walkthrough of how the algorithm processes a sample input."""


class ExplanationAgent(BaseAgent):
    agent_name = "ExplanationAgent"

    def run(
        self,
        problem_description: str,
        final_code: str,
        debug_history: list[DebugIterationRecord] | None = None,
        optimization: OptimizationOutput | None = None,
        review: ReviewOutput | None = None,
    ) -> ExplanationOutput:
        debug_notes = [
            {
                "iteration": d.iteration,
                "root_cause": d.root_cause,
                "fix_summary": d.fix_summary,
            }
            for d in (debug_history or [])
        ]
        opt_notes = optimization.model_dump(exclude={"optimized_code"}) if optimization else {}
        review_notes = review.model_dump() if review else {}

        user_prompt = (
            f"Problem Description:\n{problem_description}\n\n"
            f"Final Verified Code:\n{final_code}\n\n"
            f"Debugging History:\n{json.dumps(debug_notes, indent=2)}\n\n"
            f"Optimization Summary:\n{json.dumps(opt_notes, indent=2)}\n\n"
            f"Code Review:\n{json.dumps(review_notes, indent=2)}\n\n"
            "Generate a comprehensive final technical explanation."
        )
        return self.invoke_structured(
            system_prompt=EXPLAINER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema_cls=ExplanationOutput,
        )
