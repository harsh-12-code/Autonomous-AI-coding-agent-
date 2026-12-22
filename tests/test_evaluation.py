"""Tests for the 22-problem benchmark suite and evaluation metrics runner."""

import ast
from pathlib import Path

import pytest

from autonomous_coder.config import Settings
from autonomous_coder.db.repository import TaskRepository
from autonomous_coder.evaluation.benchmark_problems import BENCHMARK_PROBLEMS
from autonomous_coder.evaluation.runner import BenchmarkRunner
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


def test_benchmark_suite_coverage_and_syntax() -> None:
    assert len(BENCHMARK_PROBLEMS) >= 20
    categories = {p.category for p in BENCHMARK_PROBLEMS}
    assert categories == {
        "arrays",
        "strings",
        "recursion",
        "dynamic_programming",
        "trees",
        "graphs",
    }
    ids = [p.id for p in BENCHMARK_PROBLEMS]
    assert len(ids) == len(set(ids))

    # Every reference pytest must parse cleanly as valid Python
    for problem in BENCHMARK_PROBLEMS:
        ast.parse(problem.reference_pytest)
        assert f"from solution import" in problem.reference_pytest


def test_benchmark_runner_computes_real_metrics(temp_settings: Settings, tmp_path: Path) -> None:
    code = "def two_sum(nums, target): return [0, 1]\n"

    def _llm_factory():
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

    fake_docker = FakeDockerClient()
    runner = BenchmarkRunner(
        settings=temp_settings,
        sandbox=DockerSandbox(temp_settings, client=fake_docker),
        repository=TaskRepository(temp_settings.resolved_db_path),
        llm_factory=_llm_factory,
    )

    subset = BENCHMARK_PROBLEMS[:2]
    metrics, results = runner.run(problems=subset, output_dir=tmp_path / "bench_out")

    assert metrics.total_problems == 2
    assert metrics.solved_problems == 2
    assert metrics.problem_solving_success_rate == 100.0
    assert metrics.test_case_pass_rate == 100.0
    assert metrics.total_tokens == 2 * 1200
    assert metrics.total_estimated_cost_usd > 0.0
    assert len(results) == 2
    assert (tmp_path / "bench_out" / f"{metrics.run_id}.json").exists()


def test_benchmark_runner_aborts_if_docker_unavailable(temp_settings: Settings, monkeypatch) -> None:
    from docker.errors import DockerException

    monkeypatch.setattr(
        "autonomous_coder.sandbox.docker_runner.docker.from_env",
        lambda: (_ for _ in ()).throw(DockerException("No Docker")),
    )
    runner = BenchmarkRunner(settings=temp_settings)
    with pytest.raises(RuntimeError, match="Benchmark aborted"):
        runner.run(problems=BENCHMARK_PROBLEMS[:1])
