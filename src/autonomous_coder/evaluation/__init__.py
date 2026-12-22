"""Benchmark dataset (22 algorithmic problems) and real evaluation runner."""

from .benchmark_problems import BENCHMARK_PROBLEMS, BenchmarkProblem
from .runner import BenchmarkMetrics, BenchmarkProblemResult, BenchmarkRunner

__all__ = [
    "BENCHMARK_PROBLEMS",
    "BenchmarkMetrics",
    "BenchmarkProblem",
    "BenchmarkProblemResult",
    "BenchmarkRunner",
]
