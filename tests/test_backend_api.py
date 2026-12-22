"""Tests for FastAPI backend endpoints and Streamlit dashboard module import."""

from fastapi.testclient import TestClient

from autonomous_coder.backend.app import TaskManager, create_app
from autonomous_coder.config import Settings
from autonomous_coder.db.repository import TaskRepository
from autonomous_coder.frontend import dashboard
from autonomous_coder.sandbox.docker_runner import DockerSandbox
from tests.conftest import (
    FakeDockerClient,
    ScriptedChatModel,
    make_coder_json,
    make_explanation_json,
    make_optimizer_json,
    make_plan_json,
    make_review_json,
    make_tests_json,
)


def test_fastapi_endpoints_end_to_end(temp_settings: Settings) -> None:
    code = "def two_sum(nums, target): return [0, 1]\n"

    def _factory(_provider, _model):
        return ScriptedChatModel(
            responses=[
                make_plan_json(),
                make_coder_json(code=code, brute_force=""),
                make_tests_json(),
                make_optimizer_json(optimized_code=code, already_optimal=True),
                make_review_json(approved=True),
                make_explanation_json(),
            ]
        )

    manager = TaskManager(
        settings=temp_settings,
        repository=TaskRepository(temp_settings.resolved_db_path),
        sandbox=DockerSandbox(temp_settings, client=FakeDockerClient()),
        llm_factory=_factory,
    )
    app = create_app(task_manager=manager)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["docker_sandbox_ready"] is True

    providers = client.get("/providers")
    assert providers.status_code == 200
    assert "openai" in providers.json()["supported_providers"]

    # Submit task synchronously for deterministic API test
    created = client.post(
        "/tasks?sync=true",
        json={"problem_description": "Implement two_sum returning two indices.", "language": "python"},
    )
    assert created.status_code == 200
    task_data = created.json()
    task_id = task_data["task_id"]
    assert task_data["status"] == "completed"
    assert task_data["final_code"].strip() == code.strip()

    listed = client.get("/tasks")
    assert listed.status_code == 200
    assert any(t["task_id"] == task_id for t in listed.json())

    detail = client.get(f"/tasks/{task_id}")
    assert detail.status_code == 200
    assert detail.json()["review"]["approved"] is True

    dl = client.get(f"/tasks/{task_id}/download")
    assert dl.status_code == 200
    assert "def two_sum" in dl.text


def test_fastapi_approval_workflow_endpoint(temp_settings: Settings) -> None:
    code = "def two_sum(nums, target): return [0, 1]\n"

    def _factory(_provider, _model):
        return ScriptedChatModel(
            responses=[
                make_plan_json(),
                make_coder_json(code=code, brute_force=""),
                make_tests_json(),
                make_optimizer_json(optimized_code=code, already_optimal=True),
                make_review_json(approved=True),
                make_explanation_json(),
            ]
        )

    manager = TaskManager(
        settings=temp_settings,
        repository=TaskRepository(temp_settings.resolved_db_path),
        sandbox=DockerSandbox(temp_settings, client=FakeDockerClient()),
        llm_factory=_factory,
    )
    app = create_app(task_manager=manager)
    client = TestClient(app)

    created = client.post(
        "/tasks?sync=true",
        json={
            "problem_description": "Implement two_sum returning two indices.",
            "require_approval": True,
        },
    )
    assert created.status_code == 200
    tid = created.json()["task_id"]
    assert created.json()["status"] == "awaiting_approval"

    resumed = client.post(
        f"/tasks/{tid}/approve?sync=true",
        json={"approved": True, "edited_code": code},
    )
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "completed"


def test_streamlit_dashboard_imports_cleanly() -> None:
    assert callable(dashboard.main)
    assert len(dashboard.SAMPLE_PROBLEMS) >= 6
