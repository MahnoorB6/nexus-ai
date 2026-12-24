# Phase 2 architecture

## Workflow data flow

```text
workflow inputs
  -> collect -> clean -> retrieve -> draft -> review
       \
        task outputs are stored by task name and passed as run context
```

`DagAnalysis` validates node names, unknown prerequisites, self-dependencies, and cycles. It computes a stable topological order and groups tasks into dependency layers. Tasks in the same layer do not depend on each other, which exposes future parallelism without starting parallel or multi-agent execution in this phase.

`Workflow` uses the validated DAG order to execute tasks sequentially. Each task receives a mapping with initial `inputs` and completed task outputs under `tasks`. A task failure stops execution and is wrapped in `WorkflowRunError` with its task name.

## Graph algorithms

- **Topological order:** Kahn's algorithm with an adjacency list, `O(V + E)` time.
- **Dependency layers:** longest prerequisite depth, computed during the topological pass, `O(V + E)` time.
- **Cycle reporting:** iterative depth-first search over the remaining subgraph returns one concrete cycle path without recursive stack growth.
- **Shortest path:** Dijkstra's algorithm with a min-heap, `O((V + E) log V)` for sparse graphs. Edge weights must be finite and non-negative.

Workflow dependencies and weighted routes are separate graph problems, though both use graph structures.

## Local application

The FastAPI service exposes `GET /health`, `POST /graph/dag/analyze`, `POST /graph/shortest-path`, and `POST /workflow/demo`. The dashboard is static HTML, CSS, and JavaScript served from `frontend/` on the same origin. It needs no separate frontend server, CORS configuration, paid service, or model key.

## Local language model

`OllamaClient` uses Python's standard-library HTTP stack and restricts its configured URL to loopback hosts. It calls `GET /api/tags` to list installed local models and `POST /api/generate` with streaming disabled to generate a response. The backend never sends prompts to Ollama Cloud. If local Ollama is unavailable, the model endpoint reports the problem while the deterministic workflow remains usable.

## Current boundaries

- Workflow execution is sequential; dependency layers prepare for future parallel scheduling.
- The demo uses deterministic local functions; it does not call a language model.
- Run state and task output remain in process memory.
- Route weights are supplied by the caller and are illustrative in the demo.
