"""LangGraph multi-agent workflow orchestrating planning, coding, sandbox testing, debugging, optimization, review, and explanation."""

from typing import Any
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from autonomous_coder.agents import (
    CodeReviewerAgent,
    CodingAgent,
    DebuggingAgent,
    ExplanationAgent,
    OptimizationAgent,
    PlannerAgent,
    TestingAgent,
)
from autonomous_coder.config import Settings, get_settings
from autonomous_coder.db.repository import TaskRepository
from autonomous_coder.graph.state import CodingAgentState, state_to_task_detail
from autonomous_coder.llm.callbacks import TokenAccountingCallback
from autonomous_coder.llm.factory import LLMProviderFactory
from autonomous_coder.models.schemas import (
    AgentLogEntry,
    CodeApprovalRequest,
    DebugIterationRecord,
    TaskDetailResponse,
    TaskStatus,
    utc_now_iso,
)
from autonomous_coder.sandbox.docker_runner import DockerSandbox


class AutonomousCodingWorkflow:
    """Compiles and executes the LangGraph multi-agent coding pipeline."""

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        sandbox: DockerSandbox | None = None,
        repository: TaskRepository | None = None,
        provider: str | None = None,
        model: str | None = None,
        settings: Settings | None = None,
        checkpointer: MemorySaver | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.provider = (provider or self.settings.llm_provider).lower().strip()
        self.model = model or self.settings.llm_model
        self.llm = llm or LLMProviderFactory.create(
            provider=self.provider,
            model=self.model,
            settings=self.settings,
        )
        self.sandbox = sandbox or DockerSandbox(settings=self.settings)
        self.repository = repository
        self.checkpointer = checkpointer or MemorySaver()

        self.token_callback = TokenAccountingCallback(provider=self.provider, model=self.model)

        self.planner = PlannerAgent(self.llm, self.token_callback)
        self.coder = CodingAgent(self.llm, self.token_callback)
        self.tester = TestingAgent(self.llm, self.token_callback)
        self.debugger = DebuggingAgent(self.llm, self.token_callback)
        self.optimizer = OptimizationAgent(self.llm, self.token_callback)
        self.reviewer = CodeReviewerAgent(self.llm, self.token_callback)
        self.explainer = ExplanationAgent(self.llm, self.token_callback)

        self.graph = self._build_graph()

    def _persist(self, state: CodingAgentState, updates: dict[str, Any]) -> dict[str, Any]:
        """Merge updates with current state, attach live token usage, and persist to SQLite."""
        merged: CodingAgentState = {**state, **updates}  # type: ignore[assignment]
        token_summary = self.token_callback.summary()
        merged["token_usage"] = token_summary
        updates["token_usage"] = token_summary
        updates["updated_at"] = utc_now_iso()
        merged["updated_at"] = updates["updated_at"]

        if self.repository is not None:
            self.repository.save_task(state_to_task_detail(merged, token_summary))
        return updates

    def _append_log(
        self,
        state: CodingAgentState,
        agent: str,
        message: str,
        level: str = "INFO",
        metadata: dict[str, Any] | None = None,
    ) -> list[AgentLogEntry]:
        logs = list(state.get("logs") or [])
        logs.append(
            AgentLogEntry(
                agent=agent,
                level=level,  # type: ignore[arg-type]
                message=message,
                metadata=metadata or {},
            )
        )
        return logs

    # ---- Graph Nodes ----

    def _plan_node(self, state: CodingAgentState) -> dict[str, Any]:
        logs = self._append_log(
            state,
            "PlannerAgent",
            "Analyzing requirements, constraints, and algorithmic strategy.",
        )
        self._persist(
            state,
            {
                "status": TaskStatus.RUNNING.value,
                "current_agent": "PlannerAgent",
                "logs": logs,
            },
        )
        plan = self.planner.run(
            problem_description=state["problem_description"],
            language=state.get("language", "python"),
        )
        logs = self._append_log(
            {**state, "logs": logs},
            "PlannerAgent",
            f"Plan complete: category={plan.problem_category}, algorithms={', '.join(plan.selected_algorithms) or 'general'}.",
            level="SUCCESS",
            metadata={"signature": plan.entry_function_signature},
        )
        return self._persist(
            state,
            {
                "planner_output": plan,
                "current_agent": "CodingAgent",
                "logs": logs,
            },
        )

    def _code_node(self, state: CodingAgentState) -> dict[str, Any]:
        plan = state["planner_output"]
        assert plan is not None
        logs = self._append_log(state, "CodingAgent", "Generating clean, modular Python implementation and baseline.")
        self._persist(state, {"current_agent": "CodingAgent", "logs": logs})

        coder_out = self.coder.run(
            problem_description=state["problem_description"],
            plan=plan,
            language=state.get("language", "python"),
        )
        logs = self._append_log(
            {**state, "logs": logs},
            "CodingAgent",
            f"Generated implementation for `{coder_out.entry_function}`.",
            level="SUCCESS",
            metadata={"has_brute_force": bool(coder_out.brute_force_code.strip())},
        )
        return self._persist(
            state,
            {
                "entry_function": coder_out.entry_function,
                "initial_code": coder_out.solution_code,
                "brute_force_code": coder_out.brute_force_code,
                "current_code": coder_out.solution_code,
                "pending_code_stage": "initial",
                "current_agent": "TestingAgent",
                "logs": logs,
            },
        )

    def _generate_tests_node(self, state: CodingAgentState) -> dict[str, Any]:
        plan = state["planner_output"]
        assert plan is not None
        logs = self._append_log(
            state,
            "TestingAgent",
            "Independently generating pytest suite (normal, boundary, edge, and stress cases).",
        )
        self._persist(state, {"current_agent": "TestingAgent", "logs": logs})

        suite = self.tester.generate_tests(
            problem_description=state["problem_description"],
            plan=plan,
            entry_function=state.get("entry_function", "solve"),
        )
        logs = self._append_log(
            {**state, "logs": logs},
            "TestingAgent",
            f"Generated {len(suite.test_cases) or 'independent'} test cases for Docker verification.",
            level="SUCCESS",
        )
        return self._persist(
            state,
            {
                "test_suite": suite,
                "logs": logs,
            },
        )

    def _approval_gate_node(self, state: CodingAgentState) -> dict[str, Any]:
        if not state.get("require_approval", False):
            return {"approval_pending": False, "cancelled": False}

        stage = state.get("pending_code_stage", "initial")
        logs = self._append_log(
            state,
            "ApprovalGate",
            f"Paused before Docker execution ({stage}) awaiting user inspection and approval.",
            level="WARNING",
        )
        self._persist(
            state,
            {
                "status": TaskStatus.AWAITING_APPROVAL.value,
                "approval_pending": True,
                "current_agent": "AwaitingApproval",
                "logs": logs,
            },
        )

        decision: dict[str, Any] = interrupt(
            {
                "task_id": state["task_id"],
                "stage": stage,
                "code": state.get("current_code", ""),
            }
        )

        approved = bool(decision.get("approved", False))
        edited_code = decision.get("edited_code")
        comment = str(decision.get("comment") or "").strip()

        if not approved:
            cancel_logs = self._append_log(
                {**state, "logs": logs},
                "ApprovalGate",
                f"Execution rejected by user.{f' Note: {comment}' if comment else ''}",
                level="WARNING",
            )
            return self._persist(
                state,
                {
                    "approval_pending": False,
                    "cancelled": True,
                    "status": TaskStatus.CANCELLED.value,
                    "current_agent": "Cancelled",
                    "error_message": comment or "Code execution cancelled by user.",
                    "logs": cancel_logs,
                },
            )

        updated_code = state.get("current_code", "")
        msg = f"User approved code execution for stage '{stage}'."
        if edited_code and edited_code.strip() and edited_code.strip() != updated_code.strip():
            updated_code = edited_code if edited_code.endswith("\n") else edited_code + "\n"
            msg = f"User edited and approved code for stage '{stage}'."
        if comment:
            msg += f" Comment: {comment}"

        resume_logs = self._append_log(
            {**state, "logs": logs},
            "ApprovalGate",
            msg,
            level="SUCCESS",
        )
        return self._persist(
            state,
            {
                "approval_pending": False,
                "cancelled": False,
                "current_code": updated_code,
                "status": TaskStatus.RUNNING.value,
                "current_agent": "TestingAgent",
                "logs": resume_logs,
            },
        )

    def _sandbox_execute_node(self, state: CodingAgentState) -> dict[str, Any]:
        suite = state["test_suite"]
        assert suite is not None
        logs = self._append_log(
            state,
            "TestingAgent",
            "Executing candidate solution inside isolated Docker sandbox...",
        )
        self._persist(state, {"current_agent": "TestingAgent", "logs": logs})

        exec_result = self.tester.execute_in_sandbox(
            sandbox=self.sandbox,
            solution_code=state["current_code"],
            pytest_code=suite.pytest_code,
            test_metadata=suite.test_cases,
        )

        if exec_result.sandbox_error:
            logs = self._append_log(
                {**state, "logs": logs},
                "TestingAgent",
                f"Docker sandbox unavailable: {exec_result.sandbox_error}",
                level="ERROR",
            )
        elif exec_result.success:
            logs = self._append_log(
                {**state, "logs": logs},
                "TestingAgent",
                f"All {exec_result.passed_tests}/{exec_result.total_tests} tests passed in {exec_result.execution_time_ms:.1f} ms (container {exec_result.container_id or 'ephemeral'}).",
                level="SUCCESS",
            )
        else:
            logs = self._append_log(
                {**state, "logs": logs},
                "TestingAgent",
                f"Tests failed: {exec_result.passed_tests}/{exec_result.total_tests} passed, {exec_result.failed_tests} failed, {exec_result.error_tests} errors.",
                level="WARNING",
            )

        return self._persist(
            state,
            {
                "latest_execution": exec_result,
                "logs": logs,
            },
        )

    def _debug_node(self, state: CodingAgentState) -> dict[str, Any]:
        suite = state["test_suite"]
        exec_result = state["latest_execution"]
        assert suite is not None and exec_result is not None

        next_iter = int(state.get("debug_iterations", 0)) + 1
        logs = self._append_log(
            state,
            "DebuggingAgent",
            f"Debug iteration {next_iter}/{state.get('max_retries', 3)}: diagnosing root cause.",
        )
        self._persist(state, {"current_agent": "DebuggingAgent", "logs": logs})

        prior_history = list(state.get("debug_history") or [])
        code_before = state["current_code"]

        debug_out = self.debugger.run(
            problem_description=state["problem_description"],
            current_code=code_before,
            pytest_code=suite.pytest_code,
            execution_result=exec_result,
            prior_debug_history=prior_history,
        )

        error_summary = (
            f"exit={exec_result.exit_code}, passed={exec_result.passed_tests}/{exec_result.total_tests}, "
            f"failed={exec_result.failed_tests}, errors={exec_result.error_tests}"
        )
        record = DebugIterationRecord(
            iteration=next_iter,
            error_summary=error_summary,
            root_cause=debug_out.root_cause,
            fix_summary=debug_out.fix_summary,
            code_before=code_before,
            code_after=debug_out.fixed_code,
            test_result=exec_result,
        )
        updated_history = [*prior_history, record]

        logs = self._append_log(
            {**state, "logs": logs},
            "DebuggingAgent",
            f"Iteration {next_iter} fix applied: {debug_out.fix_summary}",
            level="INFO",
            metadata={"root_cause": debug_out.root_cause},
        )
        return self._persist(
            state,
            {
                "current_code": debug_out.fixed_code,
                "debug_history": updated_history,
                "debug_iterations": next_iter,
                "pending_code_stage": f"debug_{next_iter}",
                "logs": logs,
            },
        )

    def _optimize_node(self, state: CodingAgentState) -> dict[str, Any]:
        suite = state["test_suite"]
        assert suite is not None

        logs = self._append_log(
            state,
            "OptimizationAgent",
            "Analyzing Big-O complexity and evaluating optimization opportunities.",
        )
        self._persist(state, {"current_agent": "OptimizationAgent", "logs": logs})

        brute_force_code = state.get("brute_force_code", "")
        brute_force_exec = state.get("brute_force_execution")

        # Measure brute-force baseline in Docker when distinct from current working code
        if brute_force_code.strip() and brute_force_code.strip() != state["current_code"].strip():
            brute_force_exec = self.tester.execute_in_sandbox(
                sandbox=self.sandbox,
                solution_code=brute_force_code,
                pytest_code=suite.pytest_code,
                test_metadata=suite.test_cases,
            )
            logs = self._append_log(
                {**state, "logs": logs},
                "OptimizationAgent",
                f"Brute-force baseline sandbox run: passed={brute_force_exec.passed_tests}/{brute_force_exec.total_tests} in {brute_force_exec.execution_time_ms:.1f} ms.",
            )

        opt_out = self.optimizer.run(
            problem_description=state["problem_description"],
            working_code=state["current_code"],
            brute_force_code=brute_force_code,
            plan=state.get("planner_output"),
            execution_result=state.get("latest_execution"),
        )

        final_code = state["current_code"]
        optimized_exec = state.get("latest_execution")

        if (
            not opt_out.already_optimal
            and opt_out.optimized_code.strip()
            and opt_out.optimized_code.strip() != state["current_code"].strip()
        ):
            candidate_exec = self.tester.execute_in_sandbox(
                sandbox=self.sandbox,
                solution_code=opt_out.optimized_code,
                pytest_code=suite.pytest_code,
                test_metadata=suite.test_cases,
            )
            if candidate_exec.success:
                final_code = opt_out.optimized_code
                optimized_exec = candidate_exec
                logs = self._append_log(
                    {**state, "logs": logs},
                    "OptimizationAgent",
                    f"Optimized solution verified ({candidate_exec.passed_tests}/{candidate_exec.total_tests} passed in {candidate_exec.execution_time_ms:.1f} ms): "
                    f"{opt_out.initial_time_complexity} -> {opt_out.optimized_time_complexity}.",
                    level="SUCCESS",
                )
            else:
                logs = self._append_log(
                    {**state, "logs": logs},
                    "OptimizationAgent",
                    "Optimized candidate failed sandbox verification; retaining previously verified solution.",
                    level="WARNING",
                )
                opt_out.comparison_summary = (
                    f"{opt_out.comparison_summary}\n\n"
                    "[Verification Guard] Note: The proposed optimized candidate failed sandbox tests, "
                    "so the verified working solution was retained as final code."
                ).strip()
        else:
            logs = self._append_log(
                {**state, "logs": logs},
                "OptimizationAgent",
                f"Solution is already optimal ({opt_out.optimized_time_complexity} time, {opt_out.optimized_space_complexity} space).",
                level="SUCCESS",
            )

        return self._persist(
            state,
            {
                "optimization": opt_out,
                "final_code": final_code,
                "optimized_execution": optimized_exec,
                "brute_force_execution": brute_force_exec,
                "current_agent": "CodeReviewerAgent",
                "logs": logs,
            },
        )

    def _review_node(self, state: CodingAgentState) -> dict[str, Any]:
        logs = self._append_log(
            state,
            "CodeReviewerAgent",
            "Reviewing correctness, edge cases, code quality, and algorithmic efficiency.",
        )
        self._persist(state, {"current_agent": "CodeReviewerAgent", "logs": logs})

        final_code = state.get("final_code") or state.get("current_code", "")
        exec_for_review = state.get("optimized_execution") or state.get("latest_execution")
        review = self.reviewer.run(
            problem_description=state["problem_description"],
            final_code=final_code,
            plan=state.get("planner_output"),
            execution_result=exec_for_review,
            optimization=state.get("optimization"),
        )
        logs = self._append_log(
            {**state, "logs": logs},
            "CodeReviewerAgent",
            f"Review {'approved' if review.approved else 'flagged issues'} "
            f"(correctness={review.correctness_score}/10, quality={review.code_quality_score}/10, efficiency={review.efficiency_score}/10).",
            level="SUCCESS" if review.approved else "WARNING",
        )
        return self._persist(
            state,
            {
                "review": review,
                "current_agent": "ExplanationAgent",
                "logs": logs,
            },
        )

    def _explain_node(self, state: CodingAgentState) -> dict[str, Any]:
        logs = self._append_log(
            state,
            "ExplanationAgent",
            "Generating final technical walkthrough, complexity analysis, and change summary.",
        )
        self._persist(state, {"current_agent": "ExplanationAgent", "logs": logs})

        final_code = state.get("final_code") or state.get("current_code", "")
        explanation = self.explainer.run(
            problem_description=state["problem_description"],
            final_code=final_code,
            debug_history=state.get("debug_history"),
            optimization=state.get("optimization"),
            review=state.get("review"),
        )
        logs = self._append_log(
            {**state, "logs": logs},
            "ExplanationAgent",
            "Workflow complete. Final verified solution and explanation are ready.",
            level="SUCCESS",
        )
        return self._persist(
            state,
            {
                "explanation": explanation,
                "status": TaskStatus.COMPLETED.value,
                "current_agent": "Completed",
                "logs": logs,
            },
        )

    def _finalize_failure_node(self, state: CodingAgentState) -> dict[str, Any]:
        exec_result = state.get("latest_execution")
        if exec_result and exec_result.sandbox_error:
            err_msg = exec_result.sandbox_error
        else:
            max_retries = state.get("max_retries", 3)
            passed = exec_result.passed_tests if exec_result else 0
            total = exec_result.total_tests if exec_result else 0
            err_msg = (
                f"Solution failed verification after {state.get('debug_iterations', 0)}/{max_retries} "
                f"debugging iterations ({passed}/{total} tests passed)."
            )

        logs = self._append_log(state, "Workflow", err_msg, level="ERROR")
        return self._persist(
            state,
            {
                "status": TaskStatus.FAILED.value,
                "current_agent": "Failed",
                "error_message": err_msg,
                "logs": logs,
            },
        )

    # ---- Conditional Routers ----

    @staticmethod
    def _route_after_approval(state: CodingAgentState) -> str:
        if state.get("cancelled", False):
            return END
        return "sandbox_execute"

    @staticmethod
    def _route_after_execution(state: CodingAgentState) -> str:
        exec_result = state.get("latest_execution")
        if exec_result is not None and exec_result.success:
            return "optimizer"
        if exec_result is not None and exec_result.sandbox_error:
            return "finalize_failure"
        if int(state.get("debug_iterations", 0)) < int(state.get("max_retries", 3)):
            return "debugger"
        return "finalize_failure"

    # ---- Graph Compilation & Invocation ----

    def _build_graph(self) -> Any:
        builder = StateGraph(CodingAgentState)

        builder.add_node("planner", self._plan_node)
        builder.add_node("coder", self._code_node)
        builder.add_node("generate_tests", self._generate_tests_node)
        builder.add_node("approval_gate", self._approval_gate_node)
        builder.add_node("sandbox_execute", self._sandbox_execute_node)
        builder.add_node("debugger", self._debug_node)
        builder.add_node("optimizer", self._optimize_node)
        builder.add_node("reviewer", self._review_node)
        builder.add_node("explainer", self._explain_node)
        builder.add_node("finalize_failure", self._finalize_failure_node)

        builder.add_edge(START, "planner")
        builder.add_edge("planner", "coder")
        builder.add_edge("coder", "generate_tests")
        builder.add_edge("generate_tests", "approval_gate")

        builder.add_conditional_edges(
            "approval_gate",
            self._route_after_approval,
            {"sandbox_execute": "sandbox_execute", END: END},
        )
        builder.add_conditional_edges(
            "sandbox_execute",
            self._route_after_execution,
            {
                "optimizer": "optimizer",
                "debugger": "debugger",
                "finalize_failure": "finalize_failure",
            },
        )
        builder.add_edge("debugger", "approval_gate")
        builder.add_edge("optimizer", "reviewer")
        builder.add_edge("reviewer", "explainer")
        builder.add_edge("explainer", END)
        builder.add_edge("finalize_failure", END)

        return builder.compile(checkpointer=self.checkpointer)

    def run(
        self,
        problem_description: str,
        language: str = "python",
        max_retries: int | None = None,
        require_approval: bool = False,
        task_id: str | None = None,
    ) -> TaskDetailResponse:
        """Start a new autonomous coding workflow execution."""
        resolved_task_id = task_id or str(uuid4())
        now = utc_now_iso()
        initial_state: CodingAgentState = {
            "task_id": resolved_task_id,
            "problem_description": problem_description,
            "language": language,
            "max_retries": self.settings.default_max_debug_retries if max_retries is None else max_retries,
            "require_approval": require_approval,
            "approval_pending": False,
            "pending_code_stage": "",
            "cancelled": False,
            "status": TaskStatus.RUNNING.value,
            "current_agent": "PlannerAgent",
            "created_at": now,
            "updated_at": now,
            "debug_history": [],
            "debug_iterations": 0,
            "logs": [],
            "token_usage": self.token_callback.summary(),
        }

        if self.repository is not None:
            self.repository.save_task(state_to_task_detail(initial_state, self.token_callback.summary()))

        config = {"configurable": {"thread_id": resolved_task_id}}
        try:
            final_state = self.graph.invoke(initial_state, config=config)
            return self._finalize_returned_state(final_state)
        except Exception as exc:
            return self._handle_fatal_error(resolved_task_id, initial_state, exc)

    def resume(self, task_id: str, approval: CodeApprovalRequest) -> TaskDetailResponse:
        """Resume a paused workflow awaiting human code inspection/approval."""
        config = {"configurable": {"thread_id": task_id}}
        payload = {
            "approved": approval.approved,
            "edited_code": approval.edited_code,
            "comment": approval.comment,
        }
        try:
            final_state = self.graph.invoke(Command(resume=payload), config=config)
            return self._finalize_returned_state(final_state)
        except Exception as exc:
            existing = self.repository.get_task(task_id) if self.repository else None
            base_state: CodingAgentState = (
                {
                    "task_id": existing.task_id,
                    "problem_description": existing.problem_description,
                    "language": existing.language,
                    "max_retries": existing.max_retries,
                    "require_approval": existing.require_approval,
                    "created_at": existing.created_at,
                    "logs": existing.logs,
                }
                if existing
                else {
                    "task_id": task_id,
                    "problem_description": "",
                    "created_at": utc_now_iso(),
                    "logs": [],
                }
            )
            return self._handle_fatal_error(task_id, base_state, exc)

    def _finalize_returned_state(self, final_state: dict[str, Any]) -> TaskDetailResponse:
        """Normalize LangGraph invoke output, including paused interrupt states."""
        if "__interrupt__" in final_state:
            merged: CodingAgentState = {
                **final_state,  # type: ignore[typeddict-item]
                "status": TaskStatus.AWAITING_APPROVAL.value,
                "approval_pending": True,
                "current_agent": "AwaitingApproval",
                "updated_at": utc_now_iso(),
            }
            detail = state_to_task_detail(merged, self.token_callback.summary())
            if self.repository is not None:
                self.repository.save_task(detail)
            return detail
        return state_to_task_detail(final_state, self.token_callback.summary())  # type: ignore[arg-type]

    def _handle_fatal_error(
        self,
        task_id: str,
        fallback_state: CodingAgentState,
        exc: Exception,
    ) -> TaskDetailResponse:
        existing = self.repository.get_task(task_id) if self.repository else None
        if existing is not None:
            existing.status = TaskStatus.FAILED
            existing.current_agent = "Failed"
            existing.approval_pending = False
            existing.error_message = str(exc)
            existing.token_usage = self.token_callback.summary()
            existing.logs.append(
                AgentLogEntry(agent="Workflow", level="ERROR", message=f"Workflow failed: {exc}")
            )
            if self.repository is not None:
                self.repository.save_task(existing)
            return existing

        logs = list(fallback_state.get("logs") or [])
        logs.append(AgentLogEntry(agent="Workflow", level="ERROR", message=f"Workflow failed: {exc}"))
        detail = state_to_task_detail(
            {
                **fallback_state,
                "status": TaskStatus.FAILED.value,
                "current_agent": "Failed",
                "approval_pending": False,
                "error_message": str(exc),
                "logs": logs,
            },
            self.token_callback.summary(),
        )
        if self.repository is not None:
            self.repository.save_task(detail)
        return detail
