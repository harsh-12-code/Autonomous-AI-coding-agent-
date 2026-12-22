"""Thread-safe SQLite repository for autonomous coding tasks and benchmark runs."""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from threading import RLock
from typing import Any, Iterator

from autonomous_coder.config import get_settings
from autonomous_coder.models.schemas import TaskDetailResponse, TaskSummary, utc_now_iso


class TaskRepository:
    """Persists full TaskDetailResponse objects, task history summaries, and benchmark runs in SQLite."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        if db_path is None:
            resolved = get_settings().resolved_db_path
        else:
            resolved = Path(db_path)
            resolved.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = resolved
        self._lock = RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA foreign_keys=ON;")
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    current_agent TEXT NOT NULL,
                    problem_description TEXT NOT NULL,
                    language TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                    passed_tests INTEGER NOT NULL DEFAULT 0,
                    total_tests INTEGER NOT NULL DEFAULT 0,
                    payload_json TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tasks_created_at
                ON tasks (created_at DESC);
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS benchmark_runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    total_problems INTEGER NOT NULL DEFAULT 0,
                    completed_problems INTEGER NOT NULL DEFAULT 0,
                    payload_json TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_benchmark_runs_created_at
                ON benchmark_runs (created_at DESC);
                """
            )

    def save_task(self, task: TaskDetailResponse) -> TaskDetailResponse:
        """Insert or update a task and its indexed metadata."""
        task.updated_at = utc_now_iso()
        execution = task.optimized_execution or task.latest_execution
        passed_tests = execution.passed_tests if execution else 0
        total_tests = execution.total_tests if execution else 0
        payload = task.model_dump_json()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    task_id, status, current_agent, problem_description, language,
                    created_at, updated_at, total_tokens, estimated_cost_usd,
                    passed_tests, total_tests, payload_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    status = excluded.status,
                    current_agent = excluded.current_agent,
                    problem_description = excluded.problem_description,
                    language = excluded.language,
                    updated_at = excluded.updated_at,
                    total_tokens = excluded.total_tokens,
                    estimated_cost_usd = excluded.estimated_cost_usd,
                    passed_tests = excluded.passed_tests,
                    total_tests = excluded.total_tests,
                    payload_json = excluded.payload_json;
                """,
                (
                    task.task_id,
                    task.status.value,
                    task.current_agent,
                    task.problem_description,
                    task.language,
                    task.created_at,
                    task.updated_at,
                    task.token_usage.total_tokens,
                    task.token_usage.estimated_cost_usd,
                    passed_tests,
                    total_tests,
                    payload,
                ),
            )
        return task

    def get_task(self, task_id: str) -> TaskDetailResponse | None:
        """Retrieve a full task record by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM tasks WHERE task_id = ?;",
                (task_id,),
            ).fetchone()
        if row is None:
            return None
        return TaskDetailResponse.model_validate_json(row["payload_json"])

    def list_tasks(self, limit: int = 50, offset: int = 0) -> list[TaskSummary]:
        """List recent tasks ordered newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT task_id, status, current_agent, problem_description, language,
                       created_at, updated_at, total_tokens, estimated_cost_usd,
                       passed_tests, total_tests
                FROM tasks
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?;
                """,
                (limit, offset),
            ).fetchall()
        return [
            TaskSummary(
                task_id=row["task_id"],
                status=row["status"],
                current_agent=row["current_agent"],
                problem_description=row["problem_description"],
                language=row["language"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                total_tokens=row["total_tokens"],
                estimated_cost_usd=row["estimated_cost_usd"],
                passed_tests=row["passed_tests"],
                total_tests=row["total_tests"],
            )
            for row in rows
        ]

    def delete_task(self, task_id: str) -> bool:
        """Delete a task by ID. Returns True if a row was deleted."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM tasks WHERE task_id = ?;", (task_id,))
            return cursor.rowcount > 0

    def save_benchmark_run(self, run_data: dict[str, Any]) -> None:
        """Insert or update a benchmark run summary."""
        now = utc_now_iso()
        run_data.setdefault("created_at", now)
        run_data["updated_at"] = now
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO benchmark_runs (
                    run_id, created_at, updated_at, status, provider, model,
                    total_problems, completed_problems, payload_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    status = excluded.status,
                    completed_problems = excluded.completed_problems,
                    payload_json = excluded.payload_json;
                """,
                (
                    run_data["run_id"],
                    run_data["created_at"],
                    run_data["updated_at"],
                    run_data.get("status", "running"),
                    run_data.get("provider", ""),
                    run_data.get("model", ""),
                    int(run_data.get("total_problems", 0)),
                    int(run_data.get("completed_problems", 0)),
                    json.dumps(run_data),
                ),
            )

    def get_benchmark_run(self, run_id: str) -> dict[str, Any] | None:
        """Fetch a benchmark run by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM benchmark_runs WHERE run_id = ?;",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["payload_json"])

    def list_benchmark_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent benchmark runs."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT payload_json
                FROM benchmark_runs
                ORDER BY created_at DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]
