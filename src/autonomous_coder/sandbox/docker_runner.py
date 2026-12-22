"""Hardened Docker-only code execution sandbox.

SECURITY GUARANTEE:
Generated code is NEVER executed directly on the host machine. Every execution
runs inside an ephemeral, isolated Docker container with strict resource caps,
disabled networking, read-only root filesystem, dropped capabilities, non-root
user execution, timeout enforcement, and guaranteed cleanup.
"""

from pathlib import Path
import tempfile
import time
from typing import Any

import docker
from docker.errors import ContainerError, DockerException, ImageNotFound

from autonomous_coder.config import Settings, get_settings
from autonomous_coder.models.schemas import ExecutionResult, TestCaseMeta
from autonomous_coder.sandbox.parser import parse_pytest_output


class SandboxUnavailableError(RuntimeError):
    """Raised when Docker daemon or sandbox image is unavailable.

    By design, this never falls back to host execution.
    """


class DockerSandbox:
    """Executes untrusted Python solutions and pytest suites inside isolated Docker containers."""

    def __init__(self, settings: Settings | None = None, client: Any | None = None) -> None:
        self.settings = settings or get_settings()
        self._injected_client = client

    def _get_client(self) -> Any:
        if self._injected_client is not None:
            return self._injected_client
        try:
            client = docker.from_env()
            client.ping()
            return client
        except DockerException as exc:
            raise SandboxUnavailableError(
                "Docker daemon is not reachable. Generated code can only execute inside "
                "isolated Docker containers (host execution is strictly prohibited)."
            ) from exc

    def _ensure_image_available(self, client: Any) -> None:
        try:
            client.images.get(self.settings.docker_sandbox_image)
        except ImageNotFound as exc:
            raise SandboxUnavailableError(
                f"Docker sandbox image '{self.settings.docker_sandbox_image}' was not found. "
                "Build it with: docker build -f docker/Dockerfile.sandbox -t "
                f"{self.settings.docker_sandbox_image} ."
            ) from exc
        except DockerException as exc:
            raise SandboxUnavailableError(f"Failed to inspect Docker image: {exc}") from exc

    def health_check(self) -> tuple[bool, str]:
        """Verify Docker daemon connectivity and sandbox image availability."""
        try:
            client = self._get_client()
            self._ensure_image_available(client)
            return True, f"Docker sandbox ready ({self.settings.docker_sandbox_image})."
        except SandboxUnavailableError as exc:
            return False, str(exc)

    def _build_container_kwargs(self, workspace_dir: str, command: list[str]) -> dict[str, Any]:
        """Build hardened container configuration."""
        return {
            "image": self.settings.docker_sandbox_image,
            "command": command,
            "working_dir": "/workspace",
            "user": self.settings.sandbox_user,
            "network_disabled": True,
            "read_only": True,
            "mem_limit": self.settings.sandbox_memory_limit,
            "memswap_limit": self.settings.sandbox_memory_limit,
            "cpu_period": self.settings.sandbox_cpu_period,
            "cpu_quota": self.settings.sandbox_cpu_quota,
            "pids_limit": self.settings.sandbox_pids_limit,
            "cap_drop": ["ALL"],
            "security_opt": ["no-new-privileges:true"],
            "tmpfs": {
                "/tmp": f"rw,noexec,nosuid,nodev,size={self.settings.sandbox_tmpfs_size}",
            },
            "volumes": {
                workspace_dir: {"bind": "/workspace", "mode": "ro"},
            },
            "environment": {
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUNBUFFERED": "1",
                "HOME": "/tmp",
                "TMPDIR": "/tmp",
            },
            "detach": True,
            "stdin_open": False,
            "tty": False,
        }

    def _run_container(
        self,
        files: dict[str, str],
        command: list[str],
        timeout_seconds: int | None = None,
    ) -> tuple[int, str, str, float, bool, str | None]:
        """Execute a command inside an ephemeral Docker container with guaranteed cleanup."""
        client = self._get_client()
        self._ensure_image_available(client)

        timeout = timeout_seconds or self.settings.sandbox_timeout_seconds
        container = None
        container_id: str | None = None
        timed_out = False
        exit_code = -1
        stdout = ""
        stderr = ""

        with tempfile.TemporaryDirectory(prefix="aca_sandbox_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            for filename, content in files.items():
                safe_name = Path(filename).name
                (tmp_path / safe_name).write_text(content, encoding="utf-8")

            container_kwargs = self._build_container_kwargs(str(tmp_path.resolve()), command)
            start = time.perf_counter()

            try:
                container = client.containers.create(**container_kwargs)
                container_id = getattr(container, "id", None)
                container.start()

                try:
                    wait_result = container.wait(timeout=timeout)
                    exit_code = int(wait_result.get("StatusCode", -1))
                except Exception as wait_exc:
                    # Handle read/timeout errors from docker-py / requests / urllib3
                    timed_out = True
                    exit_code = 124
                    stderr = f"Execution timed out after {timeout}s ({wait_exc})."
                    try:
                        container.kill()
                    except DockerException:
                        pass

                try:
                    stdout_bytes = container.logs(stdout=True, stderr=False) or b""
                    stderr_bytes = container.logs(stdout=False, stderr=True) or b""
                    stdout = stdout_bytes.decode("utf-8", errors="replace") if isinstance(stdout_bytes, bytes) else str(stdout_bytes)
                    raw_err = stderr_bytes.decode("utf-8", errors="replace") if isinstance(stderr_bytes, bytes) else str(stderr_bytes)
                    stderr = f"{stderr}\n{raw_err}".strip() if stderr else raw_err
                except DockerException as log_exc:
                    stderr = f"{stderr}\nFailed to retrieve logs: {log_exc}".strip()

            except ContainerError as exc:
                exit_code = exc.exit_status
                stderr = str(exc)
            except DockerException as exc:
                raise SandboxUnavailableError(f"Docker execution error: {exc}") from exc
            finally:
                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                if container is not None:
                    try:
                        container.remove(force=True)
                    except DockerException:
                        pass

        return exit_code, stdout, stderr, elapsed_ms, timed_out, container_id

    def run_pytest(
        self,
        solution_code: str,
        pytest_code: str,
        test_metadata: list[TestCaseMeta] | None = None,
        timeout_seconds: int | None = None,
    ) -> ExecutionResult:
        """Run a pytest suite against solution.py inside an isolated Docker container."""
        files = {
            "solution.py": solution_code,
            "test_solution.py": pytest_code,
        }
        command = [
            "pytest",
            "test_solution.py",
            "-v",
            "--tb=short",
            "-p",
            "no:cacheprovider",
            "-o",
            "cache_dir=/tmp/pytest_cache",
        ]

        try:
            exit_code, stdout, stderr, elapsed_ms, timed_out, container_id = self._run_container(
                files=files,
                command=command,
                timeout_seconds=timeout_seconds,
            )
        except SandboxUnavailableError as exc:
            return ExecutionResult(
                success=False,
                exit_code=-1,
                stderr=str(exc),
                sandbox_error=str(exc),
            )

        results, total, passed, failed, errors = parse_pytest_output(
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            test_metadata=test_metadata,
        )

        success = (exit_code == 0) and (not timed_out) and (failed == 0) and (errors == 0) and (total > 0)

        return ExecutionResult(
            success=success,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            execution_time_ms=elapsed_ms,
            timed_out=timed_out,
            container_id=container_id[:12] if container_id else None,
            total_tests=total,
            passed_tests=passed,
            failed_tests=failed,
            error_tests=errors,
            test_results=results,
        )

    def run_script(
        self,
        solution_code: str,
        driver_code: str = "",
        timeout_seconds: int | None = None,
    ) -> ExecutionResult:
        """Run a standalone Python script (e.g. smoke check or timing harness) inside Docker."""
        files = {"solution.py": solution_code}
        if driver_code.strip():
            files["driver.py"] = driver_code
            command = ["python", "driver.py"]
        else:
            command = ["python", "solution.py"]

        try:
            exit_code, stdout, stderr, elapsed_ms, timed_out, container_id = self._run_container(
                files=files,
                command=command,
                timeout_seconds=timeout_seconds,
            )
        except SandboxUnavailableError as exc:
            return ExecutionResult(
                success=False,
                exit_code=-1,
                stderr=str(exc),
                sandbox_error=str(exc),
            )

        return ExecutionResult(
            success=(exit_code == 0 and not timed_out),
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            execution_time_ms=elapsed_ms,
            timed_out=timed_out,
            container_id=container_id[:12] if container_id else None,
        )
