"""Integration tests for LangGraph workflow routing, debug retries, safety fallback, and approval gates."""

from autonomous_coder.config import Settings
from autonomous_coder.graph.workflow import AutonomousCodingWorkflow
from autonomous_coder.models.schemas import CodeApprovalRequest, TaskStatus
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


def test_workflow_happy_path_with_optimization_verification(temp_settings: Settings) -> None:
    good_code = "def two_sum(nums, target):\n    return [0, 1]\n"
    opt_code = "def two_sum(nums: list[int], target: int) -> list[int]:\n    return [0, 1]\n"
    llm = ScriptedChatModel(
        responses=[
            make_plan_json(),
            make_coder_json(code=good_code),
            make_tests_json(),
            make_optimizer_json(optimized_code=opt_code, already_optimal=False),
            make_review_json(approved=True),
            make_explanation_json(),
        ]
    )
    # 1: initial solution run, 2: brute_force run in optimizer, 3: optimized code verification
    fake_docker = FakeDockerClient()
    sandbox = DockerSandbox(temp_settings, client=fake_docker)
    wf = AutonomousCodingWorkflow(
        llm=llm,
        sandbox=sandbox,
        provider="openai",
        model="gpt-4o-mini",
        settings=temp_settings,
    )

    detail = wf.run("Two sum problem", task_id="task-happy")
    assert detail.status == TaskStatus.COMPLETED
    assert detail.final_code.strip() == opt_code.strip()
    assert detail.debug_iterations == 0
    assert detail.review is not None and detail.review.approved is True
    assert detail.explanation is not None and detail.explanation.time_complexity == "O(n)"
    assert detail.token_usage.total_tokens == 1200  # 6 LLM calls * 200 tokens
    assert len(fake_docker.created_configs) == 3


def test_workflow_fail_debug_then_pass(temp_settings: Settings) -> None:
    buggy = "def two_sum(nums, target): return []\n"
    fixed = "def two_sum(nums, target): return [0, 1]\n"
    llm = ScriptedChatModel(
        responses=[
            make_plan_json(),
            make_coder_json(code=buggy, brute_force=""),
            make_tests_json(),
            make_debug_json(fixed_code=fixed),
            make_optimizer_json(optimized_code=fixed, already_optimal=True),
            make_review_json(approved=True),
            make_explanation_json(),
        ]
    )
    fake_docker = FakeDockerClient(
        outcomes=[
            {
                "exit_code": 1,
                "stdout": "test_solution.py::test_normal FAILED [50%]\ntest_solution.py::test_edge_no_solution PASSED [100%]\n",
                "stderr": "",
            },
            {
                "exit_code": 0,
                "stdout": "test_solution.py::test_normal PASSED [50%]\ntest_solution.py::test_edge_no_solution PASSED [100%]\n",
                "stderr": "",
            },
        ]
    )
    sandbox = DockerSandbox(temp_settings, client=fake_docker)
    wf = AutonomousCodingWorkflow(llm=llm, sandbox=sandbox, settings=temp_settings)

    detail = wf.run("Two sum", max_retries=3, task_id="task-debug")
    assert detail.status == TaskStatus.COMPLETED
    assert detail.debug_iterations == 1
    assert len(detail.debug_history) == 1
    assert detail.final_code.strip() == fixed.strip()


def test_workflow_max_retries_exhausted(temp_settings: Settings) -> None:
    buggy = "def two_sum(nums, target): return []\n"
    llm = ScriptedChatModel(
        responses=[
            make_plan_json(),
            make_coder_json(code=buggy, brute_force=""),
            make_tests_json(),
            make_debug_json(fixed_code=buggy),
            make_debug_json(fixed_code=buggy),
        ]
    )
    always_fail = FakeDockerClient(
        outcomes=[
            {"exit_code": 1, "stdout": "test_solution.py::test_normal FAILED [100%]\n", "stderr": ""},
            {"exit_code": 1, "stdout": "test_solution.py::test_normal FAILED [100%]\n", "stderr": ""},
            {"exit_code": 1, "stdout": "test_solution.py::test_normal FAILED [100%]\n", "stderr": ""},
        ]
    )
    wf = AutonomousCodingWorkflow(
        llm=llm,
        sandbox=DockerSandbox(temp_settings, client=always_fail),
        settings=temp_settings,
    )
    detail = wf.run("Two sum", max_retries=2, task_id="task-fail")
    assert detail.status == TaskStatus.FAILED
    assert detail.debug_iterations == 2
    assert "2/2" in (detail.error_message or "")


def test_workflow_optimization_safety_fallback(temp_settings: Settings) -> None:
    working = "def two_sum(nums, target): return [0, 1]\n"
    broken_opt = "def two_sum(nums, target): return [99, 99]\n"
    llm = ScriptedChatModel(
        responses=[
            make_plan_json(),
            make_coder_json(code=working, brute_force=""),
            make_tests_json(),
            make_optimizer_json(optimized_code=broken_opt, already_optimal=False),
            make_review_json(approved=True),
            make_explanation_json(),
        ]
    )
    fake_docker = FakeDockerClient(
        outcomes=[
            {"exit_code": 0, "stdout": "test_solution.py::test_normal PASSED [100%]\n", "stderr": ""},
            {"exit_code": 1, "stdout": "test_solution.py::test_normal FAILED [100%]\n", "stderr": ""},
        ]
    )
    wf = AutonomousCodingWorkflow(
        llm=llm,
        sandbox=DockerSandbox(temp_settings, client=fake_docker),
        settings=temp_settings,
    )
    detail = wf.run("Two sum", task_id="task-opt-fallback")
    assert detail.status == TaskStatus.COMPLETED
    # Must fall back to verified working code!
    assert detail.final_code.strip() == working.strip()


def test_workflow_human_approval_gate_approve_and_reject(temp_settings: Settings) -> None:
    initial = "def two_sum(nums, target): return [0, 0]\n"
    user_edited = "def two_sum(nums, target): return [0, 1]\n"
    llm = ScriptedChatModel(
        responses=[
            make_plan_json(),
            make_coder_json(code=initial, brute_force=""),
            make_tests_json(),
            make_optimizer_json(optimized_code=user_edited, already_optimal=True),
            make_review_json(approved=True),
            make_explanation_json(),
        ]
    )
    wf = AutonomousCodingWorkflow(
        llm=llm,
        sandbox=DockerSandbox(temp_settings, client=FakeDockerClient()),
        settings=temp_settings,
    )

    paused = wf.run("Two sum", require_approval=True, task_id="task-approve")
    assert paused.status == TaskStatus.AWAITING_APPROVAL
    assert paused.approval_pending is True

    resumed = wf.resume(
        "task-approve",
        CodeApprovalRequest(approved=True, edited_code=user_edited),
    )
    assert resumed.status == TaskStatus.COMPLETED
    assert resumed.final_code.strip() == user_edited.strip()

    # Now test rejection path
    llm_rej = ScriptedChatModel(
        responses=[
            make_plan_json(),
            make_coder_json(code=initial, brute_force=""),
            make_tests_json(),
        ]
    )
    wf_rej = AutonomousCodingWorkflow(
        llm=llm_rej,
        sandbox=DockerSandbox(temp_settings, client=FakeDockerClient()),
        settings=temp_settings,
    )
    paused_rej = wf_rej.run("Two sum", require_approval=True, task_id="task-reject")
    assert paused_rej.status == TaskStatus.AWAITING_APPROVAL
    cancelled = wf_rej.resume("task-reject", CodeApprovalRequest(approved=False, comment="Unsafe"))
    assert cancelled.status == TaskStatus.CANCELLED
