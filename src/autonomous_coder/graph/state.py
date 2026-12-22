"""Shared LangGraph workflow state definition and conversion helpers."""

from typing import TypedDict

from autonomous_coder.models.schemas import (
    AgentLogEntry,
    DebugIterationRecord,
    ExecutionResult,
    ExplanationOutput,
    OptimizationOutput,
    PlannerOutput,
    ReviewOutput,
    TaskDetailResponse,
    TaskStatus,
    TestSuiteOutput,
    TokenUsageSummary,
)


class CodingAgentState(TypedDict, total=False):
    """Shared state passed across all nodes in the LangGraph workflow."""

    task_id: str
    problem_description: str
    language: str
    max_retries: int
    require_approval: bool
    approval_pending: bool
    pending_code_stage: str
    cancelled: bool

    status: str
    current_agent: str
    created_at: str
    updated_at: str

    planner_output: PlannerOutput | None
    entry_function: str
    initial_code: str
    brute_force_code: str
    current_code: str
    final_code: str

    test_suite: TestSuiteOutput | None
    latest_execution: ExecutionResult | None
    optimized_execution: ExecutionResult | None
    brute_force_execution: ExecutionResult | None

    debug_history: list[DebugIterationRecord]
    debug_iterations: int

    optimization: OptimizationOutput | None
    review: ReviewOutput | None
    explanation: ExplanationOutput | None

    token_usage: TokenUsageSummary
    logs: list[AgentLogEntry]
    error_message: str | None


def state_to_task_detail(
    state: CodingAgentState,
    token_usage: TokenUsageSummary | None = None,
) -> TaskDetailResponse:
    """Convert graph state dictionary into a TaskDetailResponse API/DB model."""
    status_raw = state.get("status", TaskStatus.RUNNING.value)
    try:
        status = TaskStatus(status_raw)
    except ValueError:
        status = TaskStatus.RUNNING

    return TaskDetailResponse(
        task_id=state["task_id"],
        status=status,
        current_agent=state.get("current_agent", "PlannerAgent"),
        problem_description=state["problem_description"],
        language=state.get("language", "python"),
        max_retries=state.get("max_retries", 3),
        require_approval=state.get("require_approval", False),
        approval_pending=state.get("approval_pending", False),
        pending_code_stage=state.get("pending_code_stage", ""),
        created_at=state["created_at"],
        updated_at=state.get("updated_at", state["created_at"]),
        planner_output=state.get("planner_output"),
        initial_code=state.get("initial_code", ""),
        brute_force_code=state.get("brute_force_code", ""),
        current_code=state.get("current_code", ""),
        final_code=state.get("final_code", ""),
        test_suite=state.get("test_suite"),
        latest_execution=state.get("latest_execution"),
        optimized_execution=state.get("optimized_execution"),
        brute_force_execution=state.get("brute_force_execution"),
        debug_history=list(state.get("debug_history") or []),
        debug_iterations=state.get("debug_iterations", 0),
        optimization=state.get("optimization"),
        review=state.get("review"),
        explanation=state.get("explanation"),
        token_usage=token_usage or state.get("token_usage") or TokenUsageSummary(),
        logs=list(state.get("logs") or []),
        error_message=state.get("error_message"),
    )
