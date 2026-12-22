# Autonomous AI Coding Agent

An end-to-end **Autonomous Software Engineering Multi-Agent System** built with **LangGraph**, **LangChain**, **FastAPI**, **Streamlit**, **Docker**, **SQLite**, and **Pytest**.

Given a natural-language programming problem, the system autonomously plans, implements, generates independent tests, executes code inside hardened ephemeral Docker containers, debugs failures iteratively, optimizes algorithmic complexity, reviews code quality, and explains the verified solution.

---

## Architecture & Workflow

```mermaid
flowchart TD
    U[User Problem] --> P[1. Planner Agent]
    P --> C[2. Coding Agent]
    C --> G{Human Approval Gate}
    G -->|Approved / Auto| T[3. Testing Agent + Docker Sandbox]
    G -->|Rejected| X[Cancelled]
    T --> E{All Tests Pass?}
    E -->|No & retries < max| D[4. Debugging Agent]
    D --> G
    E -->|No & retries exhausted| F[Failed with Diagnostics]
    E -->|Yes| O[5. Optimization Agent]
    O --> OV[Independent Docker Re-Verification]
    OV --> R[6. Code Reviewer Agent]
    R --> EX[7. Explanation Agent]
    EX --> S[Final Verified Solution]
```

### Specialized Agents

| Agent | Responsibility |
| --- | --- |
| **1. Planner Agent** | Extracts constraints, inputs/outputs, algorithmic category, data structures, edge cases, and step-by-step plan. |
| **2. Coding Agent** | Produces clean, modular, type-annotated Python code plus an optional brute-force baseline. |
| **3. Testing Agent** | Independently generates `normal`, `boundary`, `edge`, and `stress` `pytest` suites and runs them in Docker. |
| **4. Debugging Agent** | Diagnoses tracebacks and failing tests, identifies root cause, and applies targeted fixes without repeating prior attempts. |
| **5. Optimization Agent** | Analyzes Big-O time/space complexity, eliminates bottlenecks, compares brute-force vs. optimized code, and verifies optimized code in Docker. |
| **6. Code Reviewer Agent** | Audits correctness, edge-case coverage, code quality, and efficiency before final approval. |
| **7. Explanation Agent** | Produces an interview-ready walkthrough covering algorithm, data structures, complexity, debugging fixes, and optimizations. |

---

## Security Isolation (Docker Sandbox)

Generated code is **never** executed directly on the host machine. Every test run executes inside an ephemeral Docker container configured with:

- `--network none` (`network_disabled=True`)
- Read-only root filesystem (`read_only=True`) and read-only `/workspace` mount (`ro`)
- Bounded non-executable `/tmp` (`tmpfs` with `noexec,nosuid,nodev,size=64m`)
- Non-root user (`1000:1000`, `sandboxuser`)
- Dropped Linux capabilities (`cap_drop=["ALL"]`) and `no-new-privileges:true`
- Strict memory (`256m`, swap disabled), CPU quota (`0.5` core), PID limit (`64`), and execution timeout (`10s`)
- Guaranteed container removal (`container.remove(force=True)`) in `finally`

---

## Project Structure

```text
autonomous_coding_agent/
├── docker/
│   ├── Dockerfile.sandbox        # Hardened non-root Python 3.12 + pytest image
│   ├── Dockerfile.app            # Containerized backend/frontend image
│   └── docker-compose.yml        # Full-stack deployment
├── src/autonomous_coder/
│   ├── config.py                 # Pydantic settings & env configuration
│   ├── llm/                      # Modular LLM factory (OpenAI, compatible, Ollama, Azure, Anthropic, Google) + token/cost tracker
│   ├── models/                   # Structured Pydantic schemas
│   ├── sandbox/                  # Hardened Docker runner & pytest output parser
│   ├── agents/                   # 7 specialized agents + BaseAgent
│   ├── graph/                    # LangGraph StateGraph, shared state, conditional routing, human approval interrupt
│   ├── db/                       # SQLite persistence (tasks, logs, debug history, benchmark runs)
│   ├── backend/                  # FastAPI REST service
│   ├── frontend/                 # Streamlit Developer Dashboard
│   └── evaluation/               # 22-problem benchmark suite & evaluation runner
└── tests/                        # Pytest unit & integration test suite
```

---

## Quickstart

### 1. Environment Setup

```bash
cd autonomous_coding_agent
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-build-isolation --no-deps
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY (or configure Ollama / OpenAI-compatible provider)
```

### 2. Build the Hardened Docker Sandbox Image

```bash
docker build -f docker/Dockerfile.sandbox -t autonomous-coder-sandbox:latest .
```

### 3. Run FastAPI Backend & Streamlit Dashboard

Terminal 1 (Backend):
```bash
uvicorn autonomous_coder.backend.app:app --host 127.0.0.1 --port 8000 --reload
```

Terminal 2 (Frontend):
```bash
streamlit run src/autonomous_coder/frontend/dashboard.py
```

### 4. Run Automated Tests

```bash
pytest
```

### 5. Run the 22-Problem Evaluation Benchmark

Requires a running Docker daemon (with `autonomous-coder-sandbox:latest` built) and a configured LLM provider key in `.env`:

```bash
python -m autonomous_coder.evaluation.runner
```

Measured metrics saved to SQLite (`benchmark_runs`) and `benchmark_results/`:
- Test-case pass rate (against independent reference `pytest` suites)
- Problem-solving success rate
- Average debugging iterations
- Sandbox execution time & total wall time
- Prompt/completion/total token consumption
- Estimated API cost (USD)
