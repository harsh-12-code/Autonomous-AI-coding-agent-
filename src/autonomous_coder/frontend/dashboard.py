"""Professional Streamlit Developer Dashboard for the Autonomous AI Coding Agent."""

import os
import time
from typing import Any

from dotenv import load_dotenv
import httpx
import streamlit as st

load_dotenv()
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

SAMPLE_PROBLEMS: dict[str, str] = {
    "Custom Problem": "",
    "Arrays — Two Sum": (
        "Implement `two_sum(nums: list[int], target: int) -> list[int]` that returns the "
        "0-based indices [i, j] (i != j) of two integers in `nums` that add up to `target`. "
        "Raise ValueError if no valid pair exists."
    ),
    "Strings — Longest Unique Substring": (
        "Implement `length_of_longest_substring(s: str) -> int` returning the length of the "
        "longest substring of `s` without repeating characters."
    ),
    "Recursion — Generate Parentheses": (
        "Implement `generate_parentheses(n: int) -> list[str]` returning all combinations of "
        "`n` pairs of well-formed parentheses. Return [] if n <= 0."
    ),
    "Dynamic Programming — Coin Change": (
        "Implement `coin_change(coins: list[int], amount: int) -> int` returning the minimum "
        "number of coins needed to form `amount`, or -1 if impossible."
    ),
    "Trees — Validate BST": (
        "Define `class TreeNode` (`val`, `left`, `right`) and implement "
        "`is_valid_bst(root: TreeNode | None) -> bool` checking whether the binary tree is a valid strict BST."
    ),
    "Graphs — Network Delay Time (Dijkstra)": (
        "Implement `network_delay_time(times: list[list[int]], n: int, k: int) -> int` where edges "
        "are [u, v, w] (1-indexed). Return minimum time for all n nodes to receive signal from k, or -1."
    ),
}

PIPELINE_STAGES = [
    "PlannerAgent",
    "CodingAgent",
    "ApprovalGate",
    "TestingAgent",
    "DebuggingAgent",
    "OptimizationAgent",
    "CodeReviewerAgent",
    "ExplanationAgent",
    "Completed",
]


def _api_get(path: str) -> Any:
    with httpx.Client(base_url=BACKEND_URL, timeout=15.0) as client:
        resp = client.get(path)
        resp.raise_for_status()
        return resp.json()


def _api_post(path: str, payload: dict[str, Any]) -> Any:
    with httpx.Client(base_url=BACKEND_URL, timeout=30.0) as client:
        resp = client.post(path, json=payload)
        resp.raise_for_status()
        return resp.json()


def _render_pipeline_status(task: dict[str, Any]) -> None:
    status = task["status"]
    current = task["current_agent"]
    status_colors = {
        "pending": "🟡",
        "running": "🔵",
        "awaiting_approval": "🟠",
        "completed": "🟢",
        "failed": "🔴",
        "cancelled": "⚪",
    }
    badge = status_colors.get(status, "⚪")
    st.markdown(f"### {badge} Live Status: `{status.upper()}` — Active Agent: `{current}`")

    cols = st.columns(len(PIPELINE_STAGES))
    current_idx = PIPELINE_STAGES.index(current) if current in PIPELINE_STAGES else -1
    for i, stage in enumerate(PIPELINE_STAGES):
        with cols[i]:
            if status == "completed":
                icon = "✅"
            elif i < current_idx:
                icon = "✅"
            elif i == current_idx:
                icon = "⏳" if status in ("running", "awaiting_approval") else "❌"
            else:
                icon = "⬜"
            short = stage.replace("Agent", "")
            st.caption(f"{icon} {short}")


def main() -> None:
    st.set_page_config(
        page_title="Autonomous AI Coding Agent",
        page_icon="🤖",
        layout="wide",
    )

    st.title("🤖 Autonomous AI Coding Agent")
    st.caption(
        "LangGraph Multi-Agent Software Engineer • Isolated Docker Execution • "
        "Automated Testing, Debugging, Optimization & Code Review"
    )

    # Sidebar: Health, Configuration & Task History
    with st.sidebar:
        st.header("System Health")
        try:
            health = _api_get("/health")
            st.success(f"Backend Online ({health['llm_provider']} / {health['llm_model']})")
            if health["docker_sandbox_ready"]:
                st.success(health["docker_sandbox_message"])
            else:
                st.error(health["docker_sandbox_message"])
        except Exception as exc:
            st.error(f"Backend unreachable at {BACKEND_URL}: {exc}")
            health = None

        st.divider()
        st.header("Execution Settings")
        language = st.selectbox("Language", ["python"], index=0)
        max_retries = st.slider("Max Debugging Retries", min_value=0, max_value=10, value=3)
        require_approval = st.checkbox(
            "Inspect & approve code before Docker execution",
            value=False,
        )

        provider_options = ["(default)"]
        if health:
            try:
                prov_data = _api_get("/providers")
                provider_options.extend(prov_data.get("supported_providers", []))
            except Exception:
                pass
        selected_provider = st.selectbox("LLM Provider Override", provider_options)
        custom_model = st.text_input("LLM Model Override (optional)", value="")

        st.divider()
        st.header("Previous Task History")
        if st.button("Refresh History", use_container_width=True):
            st.rerun()

        try:
            history = _api_get("/tasks?limit=25")
            for item in history:
                label = (
                    f"[{item['status'].upper()}] "
                    f"{item['problem_description'][:36].strip()}..."
                )
                if st.button(label, key=f"hist_{item['task_id']}", use_container_width=True):
                    st.session_state["active_task_id"] = item["task_id"]
                    st.rerun()
        except Exception:
            st.caption("No task history available yet.")

    # Main Tabs: Workspace & Benchmark Evaluation
    tab_workspace, tab_benchmark = st.tabs(["🛠️ Agent Workspace", "📊 Benchmark Results"])

    with tab_workspace:
        preset = st.selectbox("Load Sample Algorithmic Problem", list(SAMPLE_PROBLEMS.keys()))
        default_text = SAMPLE_PROBLEMS[preset] if preset != "Custom Problem" else st.session_state.get("problem_input", "")
        problem_input = st.text_area(
            "Programming Problem (Natural Language)",
            value=default_text,
            height=130,
            placeholder="Describe the function signature, constraints, and expected behavior...",
        )
        st.session_state["problem_input"] = problem_input

        col_run, col_refresh = st.columns([1, 1])
        with col_run:
            run_clicked = st.button("🚀 Run Autonomous Agent", type="primary", use_container_width=True)
        with col_refresh:
            refresh_clicked = st.button("🔄 Refresh Active Task", use_container_width=True)

        if run_clicked:
            if len(problem_input.strip()) < 10:
                st.warning("Please enter a programming problem of at least 10 characters.")
            else:
                payload: dict[str, Any] = {
                    "problem_description": problem_input.strip(),
                    "language": language,
                    "max_retries": max_retries,
                    "require_approval": require_approval,
                }
                if selected_provider != "(default)":
                    payload["llm_provider"] = selected_provider
                if custom_model.strip():
                    payload["llm_model"] = custom_model.strip()
                try:
                    created = _api_post("/tasks", payload)
                    st.session_state["active_task_id"] = created["task_id"]
                    st.rerun()
                except httpx.HTTPStatusError as exc:
                    st.error(f"Failed to start task: {exc.response.text}")
                except Exception as exc:
                    st.error(f"Failed to connect to backend: {exc}")

        if refresh_clicked:
            st.rerun()

        active_task_id = st.session_state.get("active_task_id")
        if active_task_id:
            try:
                task = _api_get(f"/tasks/{active_task_id}")
            except Exception as exc:
                st.error(f"Could not load task {active_task_id}: {exc}")
                task = None

            if task:
                st.divider()
                _render_pipeline_status(task)

                if task.get("error_message"):
                    st.error(f"Error: {task['error_message']}")

                # Top KPIs
                tu = task.get("token_usage") or {}
                latest_exec = task.get("optimized_execution") or task.get("latest_execution") or {}
                opt = task.get("optimization") or {}
                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("Tests Passed", f"{latest_exec.get('passed_tests', 0)}/{latest_exec.get('total_tests', 0)}")
                k2.metric("Debug Iterations", task.get("debug_iterations", 0))
                k3.metric("Time Complexity", opt.get("optimized_time_complexity", "—"))
                k4.metric("Space Complexity", opt.get("optimized_space_complexity", "—"))
                k5.metric("Tokens / Cost", f"{tu.get('total_tokens', 0)} (${tu.get('estimated_cost_usd', 0.0):.5f})")

                # Human-in-the-loop Approval Panel
                if task["status"] == "awaiting_approval":
                    st.warning(
                        f"⏸️ Execution paused at `{task.get('pending_code_stage', 'initial')}` stage. "
                        "Inspect or edit the generated code below before executing it inside Docker."
                    )
                    edited_code = st.text_area(
                        "Inspect / Edit Code Before Sandbox Execution",
                        value=task.get("current_code", ""),
                        height=280,
                        key=f"approve_edit_{active_task_id}_{task.get('pending_code_stage')}",
                    )
                    a_col1, a_col2 = st.columns(2)
                    with a_col1:
                        if st.button("✅ Approve & Execute in Docker", type="primary", use_container_width=True):
                            try:
                                _api_post(
                                    f"/tasks/{active_task_id}/approve",
                                    {"approved": True, "edited_code": edited_code},
                                )
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Approval request failed: {exc}")
                    with a_col2:
                        if st.button("❌ Reject Execution", use_container_width=True):
                            try:
                                _api_post(
                                    f"/tasks/{active_task_id}/approve",
                                    {"approved": False},
                                )
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Rejection request failed: {exc}")

                # Detailed Inspection Tabs
                t_code, t_tests, t_debug, t_opt, t_explain, t_logs = st.tabs(
                    [
                        "💻 Code & Plan",
                        "🧪 Test Results",
                        "🐞 Debugging History",
                        "⚡ Optimization & Review",
                        "📘 Explanation",
                        "📜 Activity Logs",
                    ]
                )

                with t_code:
                    final_or_current = task.get("final_code") or task.get("current_code") or ""
                    st.subheader("Generated Solution Code")
                    if final_or_current:
                        st.download_button(
                            label="⬇️ Download solution.py",
                            data=final_or_current,
                            file_name=f"solution_{active_task_id[:8]}.py",
                            mime="text/x-python",
                        )
                        st.text_area("Code Editor / Viewer", value=final_or_current, height=340, disabled=True)
                    else:
                        st.info("Waiting for Coding Agent...")

                    if task.get("planner_output"):
                        with st.expander("Planner Agent Specification", expanded=False):
                            st.json(task["planner_output"])

                with t_tests:
                    if latest_exec:
                        st.write(
                            f"**Container ID:** `{latest_exec.get('container_id') or 'N/A'}` | "
                            f"**Execution Time:** `{latest_exec.get('execution_time_ms', 0)} ms` | "
                            f"**Timed Out:** `{latest_exec.get('timed_out', False)}`"
                        )
                        if latest_exec.get("test_results"):
                            st.dataframe(latest_exec["test_results"], use_container_width=True)
                        with st.expander("Raw Pytest Output (stdout / stderr)"):
                            st.code(latest_exec.get("stdout", "") + "\n" + latest_exec.get("stderr", ""))
                    else:
                        st.info("No test execution results yet.")

                    if task.get("test_suite"):
                        with st.expander("Generated Pytest Suite (`test_solution.py`)"):
                            st.code(task["test_suite"].get("pytest_code", ""), language="python")

                with t_debug:
                    history_items = task.get("debug_history") or []
                    if not history_items:
                        st.info("No debugging iterations needed (or debugging not yet triggered).")
                    for item in history_items:
                        with st.expander(f"Iteration {item['iteration']} — {item['error_summary']}", expanded=True):
                            st.markdown(f"**Root Cause:** {item['root_cause']}")
                            st.markdown(f"**Fix Summary:** {item['fix_summary']}")
                            c1, c2 = st.columns(2)
                            with c1:
                                st.caption("Before Fix")
                                st.code(item["code_before"], language="python")
                            with c2:
                                st.caption("After Fix")
                                st.code(item["code_after"], language="python")

                with t_opt:
                    if opt:
                        st.markdown(f"**Strategy:** {opt.get('optimization_strategy', '')}")
                        st.markdown(f"**Comparison:** {opt.get('comparison_summary', '')}")
                        c_init, c_opt = st.columns(2)
                        with c_init:
                            st.markdown(
                                f"**Initial / Brute-Force** (`{opt.get('initial_time_complexity')}` time, "
                                f"`{opt.get('initial_space_complexity')}` space)"
                            )
                            bf_exec = task.get("brute_force_execution")
                            if bf_exec:
                                st.caption(f"Sandbox runtime: {bf_exec.get('execution_time_ms')} ms")
                            baseline_code = task.get("brute_force_code") or task.get("initial_code") or ""
                            st.code(baseline_code, language="python")
                        with c_opt:
                            st.markdown(
                                f"**Optimized** (`{opt.get('optimized_time_complexity')}` time, "
                                f"`{opt.get('optimized_space_complexity')}` space)"
                            )
                            opt_exec = task.get("optimized_execution")
                            if opt_exec:
                                st.caption(f"Sandbox runtime: {opt_exec.get('execution_time_ms')} ms")
                            st.code(opt.get("optimized_code", ""), language="python")
                    else:
                        st.info("Optimization report will appear after tests pass.")

                    if task.get("review"):
                        st.subheader("Code Reviewer Assessment")
                        st.json(task["review"])

                with t_explain:
                    exp = task.get("explanation")
                    if exp:
                        st.markdown(f"### Overview\n{exp['overview']}")
                        st.markdown(f"### Algorithm & Data Structures\n{exp['algorithm_explanation']}")
                        st.write("**Data Structures Used:**", ", ".join(exp.get("data_structures_used", [])))
                        st.markdown(
                            f"**Complexity:** Time `{exp['time_complexity']}` | Space `{exp['space_complexity']}`"
                        )
                        st.markdown(f"### Debugging Summary\n{exp['debugging_summary']}")
                        st.markdown(f"### Optimization Summary\n{exp['optimization_summary']}")
                        st.markdown("### Step-by-Step Walkthrough")
                        for idx, step in enumerate(exp.get("step_by_step_walkthrough", []), start=1):
                            st.markdown(f"{idx}. {step}")
                    else:
                        st.info("Explanation will appear once the solution is verified.")

                with t_logs:
                    logs = task.get("logs") or []
                    if logs:
                        st.dataframe(logs, use_container_width=True)
                    else:
                        st.info("No agent logs recorded yet.")

                # Auto-poll while task is actively running
                if task["status"] in ("pending", "running"):
                    time.sleep(1.5)
                    st.rerun()

    with tab_benchmark:
        st.subheader("Recorded Benchmark Evaluation Runs")
        st.caption(
            "Only actual measured runs executed against the 22-problem benchmark suite "
            "inside Docker containers are displayed here."
        )
        try:
            runs = _api_get("/benchmarks")
            if not runs:
                st.info(
                    "No benchmark runs recorded yet. Run the real benchmark via:\n"
                    "`python -m autonomous_coder.evaluation.runner`"
                )
            for run in runs:
                solved_cnt = run.get("solved_problems", run.get("summary", {}).get("solved_problems", 0))
                total_cnt = run.get("total_problems", 0)
                with st.expander(
                    f"Run `{run['run_id']}` — {run['provider']}/{run['model']} "
                    f"({solved_cnt}/{total_cnt} solved)",
                    expanded=True,
                ):
                    st.json(run.get("summary", {}))
                    st.dataframe(run.get("results", []), use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not fetch benchmark runs: {exc}")


if __name__ == "__main__":
    main()
