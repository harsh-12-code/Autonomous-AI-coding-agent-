"""Tests for SQLite database persistence and repository operations."""

from autonomous_coder.config import Settings
from autonomous_coder.db.repository import TaskRepository
from autonomous_coder.models.schemas import (
    AgentLogEntry,
    DebugIterationRecord,
    ExecutionResult,
    TaskDetailResponse,
    TaskStatus,
    TokenUsageSummary,
    utc_now_iso,
)


def test_sqlite_task_and_benchmark_persistence(temp_settings: Settings) -> None:
    repo = TaskRepository(temp_settings.resolved_db_path)
    now = utc_now_iso()

    task = TaskDetailResponse(
        task_id="t-1",
        status=TaskStatus.COMPLETED,
        current_agent="Completed",
        problem_description="Implement two sum",
        language="python",
        max_retries=3,
        require_approval=False,
        created_at=now,
        updated_at=now,
        final_code="def two_sum(nums, target): return [0, 1]\n",
        latest_execution=ExecutionResult(success=True, exit_code=0, passed_tests=2, total_tests=2),
        debug_iterations=1,
        debug_history=[
            DebugIterationRecord(
                iteration=1,
                error_summary="1 failed",
                root_cause="Wrong return",
                fix_summary="Fixed return",
                code_before="return []",
                code_after="return [0, 1]",
            )
        ],
        logs=[AgentLogEntry(agent="PlannerAgent", level="INFO", message="Planned")],
        token_usage=TokenUsageSummary(
            prompt_tokens=100, completion_tokens=50, total_tokens=150, estimated_cost_usd=0.0001
        ),
    )
    repo.save_task(task)

    loaded = repo.get_task("t-1")
    assert loaded is not None
    assert loaded.status == TaskStatus.COMPLETED
    assert loaded.debug_iterations == 1
    assert len(loaded.debug_history) == 1
    assert len(loaded.logs) == 1
    assert loaded.token_usage.total_tokens == 150

    history = repo.list_tasks()
    assert len(history) == 1
    assert history[0].task_id == "t-1"
    assert history[0].passed_tests == 2

    repo.save_benchmark_run(
        {
            "run_id": "bench-1",
            "status": "completed",
            "provider": "openai",
            "model": "gpt-4o-mini",
            "total_problems": 22,
            "completed_problems": 22,
            "solved_problems": 20,
            "summary": {"success_rate": 90.91},
            "results": [{"problem_id": "arr_01_two_sum", "solved": True}],
        }
    )
    benches = repo.list_benchmark_runs()
    assert len(benches) == 1
    assert benches[0]["solved_problems"] == 20
    assert repo.get_benchmark_run("bench-1") is not None

    assert repo.delete_task("t-1") is True
    assert repo.get_task("t-1") is None
