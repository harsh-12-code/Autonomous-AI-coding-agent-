"""Parser for pytest verbose output into structured per-test results."""

import re

from autonomous_coder.models.schemas import IndividualTestResult, TestCaseMeta

# Matches lines like:
# test_solution.py::test_normal_case PASSED                                [ 25%]
# test_solution.py::test_edge_empty FAILED                                [ 50%]
_PYTEST_LINE_RE = re.compile(
    r"^(?P<nodeid>\S+::(?P<name>test_[^\s\[]+(?:\[[^\]]+\])?))\s+(?P<status>PASSED|FAILED|ERROR|SKIPPED)\b",
    re.MULTILINE,
)

# Matches summary counts like: "3 passed, 1 failed in 0.04s"
_SUMMARY_COUNT_RE = re.compile(r"(\d+)\s+(passed|failed|error|errors|skipped)\b")


def _extract_failure_details(stdout: str, test_name: str) -> str:
    """Extract the failure traceback snippet for a specific test function."""
    marker = f"_{test_name} "
    alt_marker = f" {test_name} "
    lines = stdout.splitlines()
    capturing = False
    captured: list[str] = []

    for line in lines:
        if line.startswith("___") and (test_name in line or marker in line or alt_marker in line):
            capturing = True
            captured.append(line)
            continue
        if capturing:
            if line.startswith("___") or line.startswith("==="):
                break
            captured.append(line)
            if len(captured) >= 25:
                break

    return "\n".join(captured).strip()


def parse_pytest_output(
    stdout: str,
    stderr: str,
    exit_code: int,
    test_metadata: list[TestCaseMeta] | None = None,
) -> tuple[list[IndividualTestResult], int, int, int, int]:
    """Parse pytest stdout/stderr into (results, total, passed, failed, errors)."""
    category_map: dict[str, str] = {}
    if test_metadata:
        for meta in test_metadata:
            category_map[meta.name] = meta.category

    results: list[IndividualTestResult] = []
    seen_names: set[str] = set()

    for match in _PYTEST_LINE_RE.finditer(stdout):
        raw_name = match.group("name")
        base_name = raw_name.split("[", 1)[0]
        raw_status = match.group("status").lower()
        status = "error" if raw_status == "error" else raw_status  # type: ignore[assignment]
        error_msg = ""
        if status in ("failed", "error"):
            error_msg = _extract_failure_details(stdout, raw_name) or _extract_failure_details(stdout, base_name)

        results.append(
            IndividualTestResult(
                test_name=raw_name,
                category=category_map.get(base_name, "normal"),
                status=status,  # type: ignore[arg-type]
                error_message=error_msg,
            )
        )
        seen_names.add(raw_name)

    passed = sum(1 for r in results if r.status == "passed")
    failed = sum(1 for r in results if r.status == "failed")
    errors = sum(1 for r in results if r.status == "error")
    total = len(results)

    # Fallback if pytest failed during collection (e.g., SyntaxError / ImportError) before individual tests ran
    if total == 0:
        counts: dict[str, int] = {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
        for num_str, kind in _SUMMARY_COUNT_RE.findall(stdout + "\n" + stderr):
            norm = "error" if kind == "errors" else kind
            counts[norm] = counts.get(norm, 0) + int(num_str)
        passed = counts["passed"]
        failed = counts["failed"]
        errors = counts["error"]
        total = passed + failed + errors + counts["skipped"]

        if total == 0 and exit_code != 0:
            errors = 1
            total = 1
            results.append(
                IndividualTestResult(
                    test_name="pytest_collection",
                    category="error",
                    status="error",
                    error_message=(stderr or stdout).strip()[:1200],
                )
            )

    return results, total, passed, failed, errors
