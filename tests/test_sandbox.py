"""Tests for isolated Docker sandbox security controls, timeout cleanup, and pytest parser."""

from docker.errors import DockerException

from autonomous_coder.config import Settings
from autonomous_coder.models.schemas import TestCaseMeta
from autonomous_coder.sandbox.docker_runner import DockerSandbox
from autonomous_coder.sandbox.parser import parse_pytest_output
from tests.conftest import FakeDockerClient


def test_docker_sandbox_enforces_security_controls(temp_settings: Settings) -> None:
    fake_client = FakeDockerClient()
    sandbox = DockerSandbox(settings=temp_settings, client=fake_client)

    result = sandbox.run_pytest(
        solution_code="def two_sum(nums, target): return [0, 1]\n",
        pytest_code="def test_normal(): assert True\n",
        test_metadata=[TestCaseMeta(name="test_normal", category="normal", description="ok")],
    )

    assert result.success is True
    assert result.passed_tests == 2
    assert len(fake_client.created_configs) == 1
    cfg = fake_client.created_configs[0]

    # Verify strict security isolation flags
    assert cfg["network_disabled"] is True
    assert cfg["read_only"] is True
    assert cfg["user"] == "1000:1000"
    assert cfg["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in cfg["security_opt"]
    assert cfg["mem_limit"] == temp_settings.sandbox_memory_limit
    assert cfg["memswap_limit"] == temp_settings.sandbox_memory_limit
    assert cfg["pids_limit"] == temp_settings.sandbox_pids_limit
    assert "/tmp" in cfg["tmpfs"]
    assert "noexec" in cfg["tmpfs"]["/tmp"]
    # Bind mount must be read-only
    mount_spec = next(iter(cfg["volumes"].values()))
    assert mount_spec["mode"] == "ro"
    # Automatic container cleanup
    assert fake_client.removed_ids == ["fake_container_0000"]


def test_docker_sandbox_timeout_kills_and_cleans_up(temp_settings: Settings) -> None:
    fake_client = FakeDockerClient(outcomes=[{"raise_timeout": True}])
    sandbox = DockerSandbox(settings=temp_settings, client=fake_client)

    result = sandbox.run_pytest("while True: pass\n", "def test_x(): pass\n")
    assert result.success is False
    assert result.timed_out is True
    assert result.exit_code == 124
    assert fake_client.killed_ids == ["fake_container_0000"]
    assert fake_client.removed_ids == ["fake_container_0000"]


def test_docker_sandbox_never_falls_back_to_host_execution(temp_settings: Settings, monkeypatch) -> None:
    def _broken_from_env():
        raise DockerException("Docker daemon not running")

    monkeypatch.setattr("autonomous_coder.sandbox.docker_runner.docker.from_env", _broken_from_env)
    sandbox = DockerSandbox(settings=temp_settings)

    ok, msg = sandbox.health_check()
    assert ok is False
    assert "Docker daemon" in msg

    # Even if solution code attempts to create a file on host, it must NOT execute on host!
    marker_file = temp_settings.resolved_db_path.parent / "should_not_exist.txt"
    evil_code = f"open({str(marker_file)!r}, 'w').write('pwned')\n"
    result = sandbox.run_pytest(evil_code, "def test_evil(): pass\n")
    assert result.success is False
    assert result.sandbox_error is not None
    assert not marker_file.exists()


def test_parse_pytest_output_failures() -> None:
    stdout = (
        "test_solution.py::test_a PASSED [50%]\n"
        "test_solution.py::test_b FAILED [100%]\n"
        "___________________________________ test_b ____________________________________\n"
        "AssertionError: assert 1 == 2\n"
        "=========================== 1 failed, 1 passed in 0.03s ===========================\n"
    )
    meta = [
        TestCaseMeta(name="test_a", category="normal", description="a"),
        TestCaseMeta(name="test_b", category="edge", description="b"),
    ]
    results, total, passed, failed, errors = parse_pytest_output(stdout, "", 1, meta)
    assert total == 2
    assert passed == 1
    assert failed == 1
    assert errors == 0
    assert results[1].category == "edge"
    assert "AssertionError" in results[1].error_message
