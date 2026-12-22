"""Structured data models for all agents, sandbox execution, and REST APIs."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class PlannerOutput(BaseModel):
    problem_summary: str = Field(description="Concise restatement of the problem.")
    problem_category: str = Field(
        description="Algorithmic category e.g. arrays, strings, recursion, dynamic_programming, trees, graphs, general."
    )
    constraints: list[str] = Field(default_factory=list, description="Explicit and implicit constraints.")
    inputs_description: str = Field(description="Expected input types, shapes, and ranges.")
    outputs_description: str = Field(description="Expected return value/output format.")
    entry_function_signature: str = Field(
        description="Python function or class signature to implement, e.g. 'def solve(nums: list[int], target: int) -> list[int]:'."
    )
    selected_algorithms: list[str] = Field(default_factory=list)
    selected_data_structures: list[str] = Field(default_factory=list)
    edge_cases_to_handle: list[str] = Field(default_factory=list)
    implementation_steps: list[str] = Field(default_factory=list)


class CoderOutput(BaseModel):
    entry_function: str = Field(description="Name of the primary entry function or class.")
    brute_force_code: str = Field(
        default="",
        description="Simple baseline or brute-force Python implementation for comparison when applicable.",
    )
    solution_code: str = Field(
        description="Clean, modular, executable Python implementation following the planner's instructions."
    )
    design_notes: str = Field(default="", description="Brief notes on implementation choices.")


class TestCaseMeta(BaseModel):
    __test__ = False
    name: str = Field(description="Pytest function name starting with test_.")
    category: Literal["normal", "boundary", "edge", "stress"] = Field(default="normal")
    description: str = Field(description="What scenario this test case verifies.")


class TestSuiteOutput(BaseModel):
    pytest_code: str = Field(
        description="Complete executable pytest file importing from `solution` (e.g. `from solution import ...`)."
    )
    test_cases: list[TestCaseMeta] = Field(default_factory=list)


class IndividualTestResult(BaseModel):
    test_name: str
    category: str = "normal"
    status: Literal["passed", "failed", "error", "skipped"]
    duration_ms: float = 0.0
    error_message: str = ""


class ExecutionResult(BaseModel):
    success: bool
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    execution_time_ms: float = 0.0
    timed_out: bool = False
    container_id: str | None = None
    total_tests: int = 0
    passed_tests: int = 0
    failed_tests: int = 0
    error_tests: int = 0
    test_results: list[IndividualTestResult] = Field(default_factory=list)
    sandbox_error: str | None = None


class DebugOutput(BaseModel):
    root_cause: str = Field(description="Precise technical root cause of the test failures or runtime errors.")
    failing_tests_analysis: str = Field(description="Explanation of why specific test cases failed.")
    fix_summary: str = Field(description="Summary of the code changes made to fix the issue.")
    fixed_code: str = Field(description="Complete updated Python solution code.")


class DebugIterationRecord(BaseModel):
    iteration: int
    error_summary: str
    root_cause: str
    fix_summary: str
    code_before: str
    code_after: str
    test_result: ExecutionResult | None = None
    timestamp: str = Field(default_factory=utc_now_iso)


class OptimizationOutput(BaseModel):
    initial_time_complexity: str = Field(description="Big-O time complexity of initial solution.")
    initial_space_complexity: str = Field(description="Big-O space complexity of initial solution.")
    bottleneck_analysis: str = Field(description="Identified inefficiencies or bottlenecks.")
    already_optimal: bool = Field(
        default=False,
        description="True if the current implementation is already asymptotically optimal.",
    )
    optimized_time_complexity: str = Field(description="Big-O time complexity of optimized solution.")
    optimized_space_complexity: str = Field(description="Big-O space complexity of optimized solution.")
    optimization_strategy: str = Field(description="Algorithmic or data-structure optimization applied.")
    optimized_code: str = Field(description="Complete optimized Python solution code preserving the exact interface.")
    comparison_summary: str = Field(description="Comparison between brute-force/initial and optimized approaches.")


class ReviewOutput(BaseModel):
    approved: bool = Field(description="True if solution passes correctness, edge-case, quality, and efficiency checks.")
    correctness_score: int = Field(ge=1, le=10)
    code_quality_score: int = Field(ge=1, le=10)
    efficiency_score: int = Field(ge=1, le=10)
    edge_case_coverage_ok: bool
    issues_found: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    summary: str = Field(description="Overall technical code review assessment.")


class ExplanationOutput(BaseModel):
    overview: str = Field(description="High-level summary of the verified solution.")
    algorithm_explanation: str = Field(description="Detailed explanation of how the algorithm works.")
    data_structures_used: list[str] = Field(default_factory=list)
    time_complexity: str
    space_complexity: str
    debugging_summary: str = Field(description="Summary of bugs found and fixed during iterative debugging.")
    optimization_summary: str = Field(description="Summary of optimization improvements and trade-offs.")
    step_by_step_walkthrough: list[str] = Field(default_factory=list)


class TokenUsageSummary(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    provider: str = ""
    model: str = ""


class AgentLogEntry(BaseModel):
    timestamp: str = Field(default_factory=utc_now_iso)
    agent: str
    level: Literal["INFO", "WARNING", "ERROR", "SUCCESS"] = "INFO"
    message: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskSubmitRequest(BaseModel):
    problem_description: str = Field(..., min_length=10, description="Natural language programming problem.")
    language: str = Field(default="python", description="Target programming language.")
    max_retries: int = Field(default=3, ge=0, le=10)
    require_approval: bool = Field(
        default=False,
        description="Pause before Docker code execution so user can inspect/edit/approve code.",
    )
    llm_provider: str | None = Field(default=None, description="Optional override for LLM provider.")
    llm_model: str | None = Field(default=None, description="Optional override for LLM model.")


class CodeApprovalRequest(BaseModel):
    approved: bool = Field(description="Whether to proceed with executing the code in the sandbox.")
    edited_code: str | None = Field(
        default=None,
        description="Optional user-modified code to execute instead of the agent-generated code.",
    )
    comment: str = Field(default="")


class TaskSummary(BaseModel):
    task_id: str
    status: TaskStatus
    current_agent: str
    problem_description: str
    language: str
    created_at: str
    updated_at: str
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    passed_tests: int = 0
    total_tests: int = 0


class TaskDetailResponse(BaseModel):
    task_id: str
    status: TaskStatus
    current_agent: str
    problem_description: str
    language: str
    max_retries: int
    require_approval: bool
    approval_pending: bool = False
    pending_code_stage: str = ""
    created_at: str
    updated_at: str
    planner_output: PlannerOutput | None = None
    initial_code: str = ""
    brute_force_code: str = ""
    current_code: str = ""
    final_code: str = ""
    test_suite: TestSuiteOutput | None = None
    latest_execution: ExecutionResult | None = None
    optimized_execution: ExecutionResult | None = None
    brute_force_execution: ExecutionResult | None = None
    debug_history: list[DebugIterationRecord] = Field(default_factory=list)
    debug_iterations: int = 0
    optimization: OptimizationOutput | None = None
    review: ReviewOutput | None = None
    explanation: ExplanationOutput | None = None
    token_usage: TokenUsageSummary = Field(default_factory=TokenUsageSummary)
    logs: list[AgentLogEntry] = Field(default_factory=list)
    error_message: str | None = None
