# Nexus AI

Nexus AI is a free, local-first AI workflow project. Its workflow engine models task dependencies as a directed acyclic graph (DAG), and its graph tools include topological scheduling and weighted shortest-path planning. It uses local Ollama models for answers, task planning, multi-agent execution, and output verification.

## Project phases

- **Phase 1 — Environment and project setup: complete.** Local Python project, backend, frontend, and setup guide are in place.
- **Phase 2 — DAG engine and graph algorithms: implemented.** The engine validates dependency graphs, reports cycles, computes a stable topological order and dependency layers, executes workflows sequentially, and provides Dijkstra shortest paths. The dashboard can analyze a DAG.
- **Phase 3 — Local LLM integration with Ollama: implemented.** The backend lists installed models and sends generation requests only to a local Ollama server. The dashboard can select a local model and generate an answer.
- **Phase 4 — AI planning and task generation: implemented.** A local Ollama model turns a goal into task descriptions and dependencies. Nexus validates task IDs, references, and DAG cycles, then returns a topological order and independent execution layers. Plans can be loaded into the DAG analyzer and sent to the agent executor.
- **Phase 5 — Multi-agent execution: implemented.** Researcher, analyst, creator, and reviewer agents execute planned tasks through the local Ollama model. Dependency layers control ordering, independent tasks run concurrently with a bounded worker pool, and prerequisite outputs are passed to dependent tasks. Failed tasks are reported and dependent tasks are skipped while independent branches continue.
- **Phase 6 — Dijkstra-based execution optimization: implemented.** Nexus builds a weighted assignment graph for each task and uses Dijkstra to select a specialist based on role fit, estimated task effort, and current estimated role workload. The dashboard can preview assignment routes and work-unit costs; multi-agent execution uses the same optimized assignments.
- **Phase 7 — Failure handling and verification: implemented.** Tasks receive bounded retries for transient local Ollama failures. An independent local verifier checks each result; rejected results get one revision attempt. Failed or unverified tasks are reported, dependent tasks are skipped, and independent branches continue.
- **Phase 8 onward:** Dashboard expansion, benchmarks, and final portfolio work remain future phases.

The current system needs no paid services, AI API keys, or cloud hosting. Its sample answer pipeline is deterministic and does not yet use a language model.

## Run the demo

Requires Python 3.10 or newer.

```powershell
python -m nexus_ai demo
```

The demo runs a question through collect, clean, retrieve, draft, and review steps, then plans a route through a weighted knowledge graph.

## Start the local app

Follow [WORKSPACE_GUIDE.md](WORKSPACE_GUIDE.md) to create and activate a virtual environment and install the free backend packages. Then start the app from the project root:

```powershell
python -m uvicorn app.main:app --reload --app-dir backend
```

Open `http://127.0.0.1:8000` for the dashboard or `http://127.0.0.1:8000/docs` for the API reference. The frontend uses plain HTML, CSS, and JavaScript and is served by the same local backend.

## API endpoints

- `GET /health` — local backend status.
- `POST /graph/dag/analyze` — validate a DAG and return order, layers, and edges.
- `POST /graph/shortest-path` — find a lowest-cost route using Dijkstra.
- `POST /workflow/demo` — execute the deterministic five-step example.
- `GET /ollama/models` — list models installed in local Ollama.
- `POST /ollama/generate` — generate an answer with a local Ollama model.
- `POST /planning/generate` — generate and validate a task DAG with a local Ollama model.
- `POST /agents/execute` — execute and locally verify a task DAG with specialized agents.
- `POST /execution/optimize` — find least-cost specialist assignment routes with Dijkstra.

If Ollama or a model is unavailable, the deterministic workflow and graph features continue to work. The local LLM panel reports the missing service/model and can refresh the installed-model list.

See [ARCHITECTURE.md](ARCHITECTURE.md) for algorithm details and current boundaries.
