"""Unit tests for all 7 specialized agents and code sanitization."""

from autonomous_coder.agents import (
    CodeReviewerAgent,
    CodingAgent,
    DebuggingAgent,
    ExplanationAgent,
    OptimizationAgent,
    PlannerAgent,
    TestingAgent,
    strip_code_fences,
)
from autonomous_coder.config import Settings
from autonomous_coder.llm.callbacks import TokenAccountingCallback
from autonomous_coder.models.schemas import ExecutionResult, IndividualTestResult
from autonomous_coder.sandbox.docker_runner import DockerSandbox
from tests.conftest import (
    FakeDockerClient,
    ScriptedChatModel,
    make_coder_json,
    make_debug_json,
    make_explanation_json,
    make_optimizer_json,
    make_plan_json,
    make_review_json,
    make_tests_json,
)


def test_strip_code_fences() -> None:
    raw = "```python\ndef f():\n    return 1\n```"
    assert strip_code_fences(raw) == "def f():\n    return 1\n"


def test_all_seven_agents(temp_settings: Settings) -> None:
    cb = TokenAccountingCallback(provider="openai", model="gpt-4o-mini")
    fixed_code = "def two_sum(nums, target):\n    return [0, 1]\n"
    llm = ScriptedChatModel(
        responses=[
            make_plan_json(),
            make_coder_json(),
            make_tests_json(),
            make_debug_json(fixed_code),
            make_optimizer_json(fixed_code),
            make_review_json(approved=True),
            make_explanation_json(),
        ]
    )

    planner = PlannerAgent(llm, cb)
    plan = planner.run("Find two indices summing to target.")
    assert plan.problem_category == "arrays"

    coder = CodingAgent(llm, cb)
    code_out = coder.run("Two sum", plan)
    assert code_out.entry_function == "two_sum"
    assert "def two_sum" in code_out.solution_code

    tester = TestingAgent(llm, cb)
    suite = tester.generate_tests("Two sum", plan, code_out.entry_function)
    assert len(suite.test_cases) == 2

    sandbox = DockerSandbox(temp_settings, client=FakeDockerClient())
    exec_res = tester.execute_in_sandbox(sandbox, code_out.solution_code, suite.pytest_code, suite.test_cases)
    assert exec_res.success is True

    debugger = DebuggingAgent(llm, cb)
    fail_exec = ExecutionResult(
        success=False,
        exit_code=1,
        failed_tests=1,
        total_tests=2,
        passed_tests=1,
        test_results=[IndividualTestResult(test_name="test_normal", status="failed", error_message="AssertionError")],
    )
    debug_out = debugger.run("Two sum", code_out.solution_code, suite.pytest_code, fail_exec)
    assert debug_out.fixed_code.strip() == fixed_code.strip()

    optimizer = OptimizationAgent(llm, cb)
    opt_out = optimizer.run("Two sum", debug_out.fixed_code, code_out.brute_force_code, plan, exec_res)
    assert opt_out.optimized_time_complexity == "O(n)"

    reviewer = CodeReviewerAgent(llm, cb)
    review_out = reviewer.run("Two sum", opt_out.optimized_code, plan, exec_res, opt_out)
    assert review_out.approved is True

    explainer = ExplanationAgent(llm, cb)
    exp_out = explainer.run("Two sum", opt_out.optimized_code, [], opt_out, review_out)
    assert exp_out.time_complexity == "O(n)"
    assert cb.summary().total_tokens > 0
