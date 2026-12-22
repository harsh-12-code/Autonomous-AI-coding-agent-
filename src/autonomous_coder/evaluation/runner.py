"""Real benchmark evaluation runner measuring pass rate, success rate, debug iters, latency, tokens, and cost."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Callable
import uuid

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver

from autonomous_coder.config import Settings, get_settings
from autonomous_coder.db.repository import TaskRepository
from autonomous_coder.evaluation.benchmark_problems import BENCHMARK_PROBLEMS, BenchmarkProblem
from autonomous_coder.graph.workflow import AutonomousCodingWorkflow
from autonomous_coder.llm.factory import LLMProviderFactory
from autonomous_coder.models.schemas import TaskStatus
from autonomous_coder.sandbox.docker_runner import DockerSandbox


@dataclass
class BenchmarkProblemResult:
    problem_id: str
    title: str
    category: str
    difficulty: str
    workflow_status: str
    solved: bool
    reference_passed_tests: int
    reference_total_tests: int
    agent_passed_tests: int
    agent_total_tests: int
    debug_iterations: int
    execution_time_ms: float
    wall_time_seconds: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    error_message: str | None = None


@dataclass
class BenchmarkMetrics:
    run_id: str
    provider: str
    model: str
    total_problems: int
    solved_problems: int
    problem_solving_success_rate: float
    test_case_pass_rate: float
    average_debug_iterations: float
    average_execution_time_ms: float
    total_wall_time_seconds: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    total_estimated_cost_usd: float


class BenchmarkRunner:
    """Runs the 22-problem benchmark against an LLM + DockerSandbox without fabricating metrics."""

    def __init__(
        self,
        settings: Settings | None = None,
        sandbox: DockerSandbox | None = None,
        repository: TaskRepository | None = None,
        llm_factory: Callable[[], BaseChatModel] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.sandbox = sandbox or DockerSandbox(self.settings)
        self.repository = repository or TaskRepository(self.settings.resolved_db_path)
        self._llm_factory = llm_factory

    def _make_llm(self) -> BaseChatModel:
        if self._llm_factory is not None:
            return self._llm_factory()
        return LLMProviderFactory.create(settings=self.settings)

    def run(
        self,
        problems: list[BenchmarkProblem] | None = None,
        max_retries: int | None = None,
        output_dir: Path | None = None,
    ) -> tuple[BenchmarkMetrics, list[BenchmarkProblemResult]]:
        suite = problems if problems is not None else BENCHMARK_PROBLEMS
        retries = self.settings.default_max_debug_retries if max_retries is None else max_retries
        run_id = f"bench_{uuid.uuid4().hex[:10]}"

        sandbox_ok, sandbox_msg = self.sandbox.health_check()
        if not sandbox_ok:
            raise RuntimeError(f"Benchmark aborted: {sandbox_msg}")

        results: list[BenchmarkProblemResult] = []
        total_start = time.perf_counter()

        for problem in suite:
            prob_start = time.perf_counter()
            llm = self._make_llm()
            workflow = AutonomousCodingWorkflow(
                llm=llm,
                sandbox=self.sandbox,
                provider=self.settings.llm_provider,
                model=self.settings.llm_model,
                settings=self.settings,
                checkpointer=MemorySaver(),
            )
            task_id = f"{run_id}_{problem.id}"
            detail = workflow.run(
                problem_description=problem.prompt,
                language="python",
                max_retries=retries,
                require_approval=False,
                task_id=task_id,
            )

            final_code = detail.final_code or detail.current_code or ""
            ref_exec = (
                self.sandbox.run_pytest(final_code, problem.reference_pytest)
                if final_code.strip()
                else None
            )
            wall = round(time.perf_counter() - prob_start, 3)
            agent_exec = detail.optimized_execution or detail.latest_execution
            ref_passed = ref_exec.passed_tests if ref_exec else 0
            ref_total = ref_exec.total_tests if ref_exec else 0
            solved = bool(ref_exec and ref_exec.success and ref_total > 0)

            results.append(
                BenchmarkProblemResult(
                    problem_id=problem.id,
                    title=problem.title,
                    category=problem.category,
                    difficulty=problem.difficulty,
                    workflow_status=detail.status.value,
                    solved=solved,
                    reference_passed_tests=ref_passed,
                    reference_total_tests=ref_total,
                    agent_passed_tests=agent_exec.passed_tests if agent_exec else 0,
                    agent_total_tests=agent_exec.total_tests if agent_exec else 0,
                    debug_iterations=detail.debug_iterations,
                    execution_time_ms=ref_exec.execution_time_ms if ref_exec else 0.0,
                    wall_time_seconds=wall,
                    prompt_tokens=detail.token_usage.prompt_tokens,
                    completion_tokens=detail.token_usage.completion_tokens,
                    total_tokens=detail.token_usage.total_tokens,
                    estimated_cost_usd=detail.token_usage.estimated_cost_usd,
                    error_message=detail.error_message,
                )
            )

        total_wall = round(time.perf_counter() - total_start, 3)
        metrics = self.compute_metrics(
            run_id=run_id,
            provider=self.settings.llm_provider,
            model=self.settings.llm_model,
            results=results,
            total_wall_time_seconds=total_wall,
        )

        self.repository.save_benchmark_run(
            {
                "run_id": run_id,
                "status": "completed",
                "provider": metrics.provider,
                "model": metrics.model,
                "total_problems": metrics.total_problems,
                "completed_problems": metrics.total_problems,
                "solved_problems": metrics.solved_problems,
                "summary": asdict(metrics),
                "results": [asdict(r) for r in results],
            }
        )

        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            out_file = output_dir / f"{run_id}.json"
            out_file.write_text(
                json.dumps(
                    {"metrics": asdict(metrics), "results": [asdict(r) for r in results]},
                    indent=2,
                ),
                encoding="utf-8",
            )

        return metrics, results

    @staticmethod
    def compute_metrics(
        run_id: str,
        provider: str,
        model: str,
        results: list[BenchmarkProblemResult],
        total_wall_time_seconds: float,
    ) -> BenchmarkMetrics:
        total_problems = len(results)
        solved_problems = sum(1 for r in results if r.solved)
        total_ref_tests = sum(r.reference_total_tests for r in results)
        total_ref_passed = sum(r.reference_passed_tests for r in results)

        success_rate = round((solved_problems / total_problems) * 100.0, 2) if total_problems else 0.0
        pass_rate = round((total_ref_passed / total_ref_tests) * 100.0, 2) if total_ref_tests else 0.0
        avg_debug = round(sum(r.debug_iterations for r in results) / total_problems, 3) if total_problems else 0.0
        avg_exec_ms = round(sum(r.execution_time_ms for r in results) / total_problems, 2) if total_problems else 0.0

        return BenchmarkMetrics(
            run_id=run_id,
            provider=provider,
            model=model,
            total_problems=total_problems,
            solved_problems=solved_problems,
            problem_solving_success_rate=success_rate,
            test_case_pass_rate=pass_rate,
            average_debug_iterations=avg_debug,
            average_execution_time_ms=avg_exec_ms,
            total_wall_time_seconds=total_wall_time_seconds,
            total_prompt_tokens=sum(r.prompt_tokens for r in results),
            total_completion_tokens=sum(r.completion_tokens for r in results),
            total_tokens=sum(r.total_tokens for r in results),
            total_estimated_cost_usd=round(sum(r.estimated_cost_usd for r in results), 6),
        )


def main() -> None:
    runner = BenchmarkRunner()
    metrics, _ = runner.run(output_dir=Path("benchmark_results"))
    print(json.dumps(asdict(metrics), indent=2))


if __name__ == "__main__":
    main()
