"""FastAPI REST API for submitting, monitoring, approving, and downloading agent coding tasks."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, Callable
import uuid

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver

from autonomous_coder.config import Settings, get_settings
from autonomous_coder.db.repository import TaskRepository
from autonomous_coder.graph.workflow import AutonomousCodingWorkflow
from autonomous_coder.llm.factory import LLMConfigurationError, LLMProviderFactory
from autonomous_coder.models.schemas import (
    CodeApprovalRequest,
    TaskDetailResponse,
    TaskStatus,
    TaskSubmitRequest,
    TaskSummary,
    TokenUsageSummary,
    utc_now_iso,
)
from autonomous_coder.sandbox.docker_runner import DockerSandbox


class TaskManager:
    """Coordinates workflow execution, checkpointers, and SQLite persistence."""

    def __init__(
        self,
        settings: Settings | None = None,
        repository: TaskRepository | None = None,
        sandbox: DockerSandbox | None = None,
        llm_factory: Callable[[str | None, str | None], BaseChatModel] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.repository = repository or TaskRepository(self.settings.resolved_db_path)
        self.sandbox = sandbox or DockerSandbox(self.settings)
        self._llm_factory = llm_factory
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="aca-worker")
        self._active_workflows: dict[str, AutonomousCodingWorkflow] = {}

    def _create_llm(self, provider: str | None, model: str | None) -> tuple[BaseChatModel, str, str]:
        chosen_provider = (provider or self.settings.llm_provider).lower().strip()
        chosen_model = model or self.settings.llm_model
        if self._llm_factory is not None:
            return self._llm_factory(chosen_provider, chosen_model), chosen_provider, chosen_model
        llm = LLMProviderFactory.create(
            provider=chosen_provider,
            model=chosen_model,
            settings=self.settings,
        )
        return llm, chosen_provider, chosen_model

    def submit_task(self, req: TaskSubmitRequest, run_async: bool = True) -> TaskDetailResponse:
        task_id = str(uuid.uuid4())
        try:
            llm, provider, model = self._create_llm(req.llm_provider, req.llm_model)
        except LLMConfigurationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        now = utc_now_iso()
        initial_detail = TaskDetailResponse(
            task_id=task_id,
            status=TaskStatus.PENDING,
            current_agent="Queued",
            problem_description=req.problem_description,
            language=req.language,
            max_retries=req.max_retries,
            require_approval=req.require_approval,
            created_at=now,
            updated_at=now,
            token_usage=TokenUsageSummary(provider=provider, model=model),
        )
        self.repository.save_task(initial_detail)

        workflow = AutonomousCodingWorkflow(
            llm=llm,
            sandbox=self.sandbox,
            repository=self.repository,
            provider=provider,
            model=model,
            settings=self.settings,
            checkpointer=MemorySaver(),
        )
        self._active_workflows[task_id] = workflow

        def _execute() -> None:
            workflow.run(
                problem_description=req.problem_description,
                language=req.language,
                max_retries=req.max_retries,
                require_approval=req.require_approval,
                task_id=task_id,
            )

        if run_async:
            self._executor.submit(_execute)
        else:
            _execute()

        latest = self.repository.get_task(task_id)
        return latest or initial_detail

    def approve_task(self, task_id: str, req: CodeApprovalRequest, run_async: bool = True) -> TaskDetailResponse:
        task = self.repository.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
        if task.status != TaskStatus.AWAITING_APPROVAL:
            raise HTTPException(
                status_code=409,
                detail=f"Task '{task_id}' is not awaiting approval (current status: {task.status.value}).",
            )
        workflow = self._active_workflows.get(task_id)
        if workflow is None:
            raise HTTPException(
                status_code=410,
                detail="Workflow checkpoint is no longer active in memory (server may have restarted).",
            )

        task.approval_pending = False
        task.status = TaskStatus.RUNNING if req.approved else TaskStatus.CANCELLED
        task.current_agent = "TestingAgent" if req.approved else "Cancelled"
        self.repository.save_task(task)

        def _resume() -> None:
            workflow.resume(task_id=task_id, approval=req)

        if run_async:
            self._executor.submit(_resume)
        else:
            _resume()

        updated = self.repository.get_task(task_id)
        assert updated is not None
        return updated


def create_app(task_manager: TaskManager | None = None) -> FastAPI:
    """Create configured FastAPI application instance."""
    settings = get_settings()
    manager = task_manager or TaskManager(settings=settings)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        fastapi_app.state.manager = manager
        yield

    fastapi_app = FastAPI(
        title="Autonomous AI Coding Agent API",
        version="1.0.0",
        description="Multi-agent LangGraph coding system with isolated Docker execution.",
        lifespan=lifespan,
    )
    fastapi_app.state.manager = manager

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @fastapi_app.get("/health")
    def health() -> dict[str, Any]:
        sandbox_ok, sandbox_msg = manager.sandbox.health_check()
        return {
            "status": "ok",
            "llm_provider": manager.settings.llm_provider,
            "llm_model": manager.settings.llm_model,
            "docker_sandbox_ready": sandbox_ok,
            "docker_sandbox_message": sandbox_msg,
        }

    @fastapi_app.get("/providers")
    def list_providers() -> dict[str, Any]:
        return {
            "default_provider": manager.settings.llm_provider,
            "default_model": manager.settings.llm_model,
            "supported_providers": list(LLMProviderFactory.SUPPORTED_PROVIDERS),
        }

    @fastapi_app.post("/tasks", response_model=TaskDetailResponse)
    def submit_task(req: TaskSubmitRequest, sync: bool = False) -> TaskDetailResponse:
        return manager.submit_task(req, run_async=not sync)

    @fastapi_app.get("/tasks", response_model=list[TaskSummary])
    def list_tasks(limit: int = 50, offset: int = 0) -> list[TaskSummary]:
        return manager.repository.list_tasks(limit=limit, offset=offset)

    @fastapi_app.get("/tasks/{task_id}", response_model=TaskDetailResponse)
    def get_task(task_id: str) -> TaskDetailResponse:
        task = manager.repository.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
        return task

    @fastapi_app.delete("/tasks/{task_id}")
    def delete_task(task_id: str) -> dict[str, Any]:
        deleted = manager.repository.delete_task(task_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
        return {"deleted": True, "task_id": task_id}

    @fastapi_app.post("/tasks/{task_id}/approve", response_model=TaskDetailResponse)
    def approve_task(task_id: str, req: CodeApprovalRequest, sync: bool = False) -> TaskDetailResponse:
        return manager.approve_task(task_id, req, run_async=not sync)

    @fastapi_app.get("/tasks/{task_id}/download")
    def download_code(task_id: str) -> Response:
        task = manager.repository.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
        code = task.final_code or task.current_code or task.initial_code
        if not code.strip():
            raise HTTPException(status_code=404, detail="No generated code available for this task.")
        return Response(
            content=code,
            media_type="text/x-python",
            headers={"Content-Disposition": f'attachment; filename="solution_{task_id[:8]}.py"'},
        )

    @fastapi_app.get("/benchmarks")
    def list_benchmarks(limit: int = 20) -> list[dict[str, Any]]:
        return manager.repository.list_benchmark_runs(limit=limit)

    return fastapi_app


app = create_app()
