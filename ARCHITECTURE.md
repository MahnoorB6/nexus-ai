# Nexus AI architecture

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

The FastAPI service exposes health, graph analysis, shortest path, demo workflow, local Ollama generation, and AI planning endpoints. The dashboard is static HTML, CSS, and JavaScript served from `frontend/` on the same origin. It needs no separate frontend server, CORS configuration, paid service, or model key.

## Local language model

`OllamaClient` uses Python's standard-library HTTP stack and restricts its configured URL to loopback hosts. It calls `GET /api/tags` to list installed local models and `POST /api/generate` with streaming disabled to generate a response. The backend never sends prompts to Ollama Cloud. If local Ollama is unavailable, the model endpoint reports the problem while the deterministic workflow remains usable.

## AI planning and task generation

`POST /planning/generate` sends the user's goal to the selected local Ollama model with a JSON-only task schema. `nexus_ai.planner` parses and validates the model response: plans contain 2–12 uniquely identified tasks, bounded titles and descriptions, valid prerequisite references, and no dependency cycles. The existing `DagAnalysis` computes a stable topological order and dependency layers. Invalid model output is reported as a planning error; it is not silently repaired or executed. The dashboard renders tasks and schedule layers and can copy the dependency structure into the DAG analyzer.

## Multi-agent execution

`POST /agents/execute` accepts a validated plan and invokes the local Ollama model with a specialist role for each task. The researcher, analyst, creator, and reviewer profiles are selected with deterministic keyword routing, and each task result identifies the assigned profile. Tasks execute one dependency layer at a time; independent tasks inside a layer use a bounded pool of at most three workers. Each task receives only its direct prerequisite outputs. A failed task is reported, its dependent tasks are skipped, and independent branches continue. Results are returned in stable topological order with run status and per-task duration. No external tools or hosted model APIs are used.

## Dijkstra-based execution optimization

`POST /execution/optimize` builds a small weighted graph per task. The task node connects to each specialist agent; each agent node connects to a completion node. Dijkstra selects the lowest-cost route. Edge cost adds a semantic skill mismatch penalty, a bounded effort estimate from task text length, and estimated workload already assigned to that agent. Assignments are processed in topological order so workload costs reflect earlier tasks. Costs are local work units, not measured seconds or money. The optimizer is deterministic, and `/agents/execute` uses its assignments before running each dependency layer. The dashboard can show each route and the cost components before execution.

## Failure handling and verification

Each agent task gets at most two attempts by default. Only transient local Ollama connection failures, timeouts, and retryable HTTP responses trigger a transport retry. After a result is generated, an independent local verifier checks task relevance, completeness, and consistency with prerequisite outputs using a constrained JSON response. If verification rejects the result, its actionable notes are passed to the agent for one revision and the revised result is checked again. Invalid or unavailable verifier responses are reported as failures. A task becomes succeeded only after verification; failed and unverified tasks cause dependent tasks to be skipped, while independent branches continue. Run results include attempt count, verification state, notes, and task errors.

Verification is a local model review, not proof that factual claims are true or that external actions occurred. Run state remains in process memory and is returned to the caller; it is not persisted.

## Current boundaries

- The deterministic demo workflow is sequential; the multi-agent executor can run independent tasks in a dependency layer concurrently.
- The demo uses deterministic local functions; it does not call a language model.
- AI-generated plans and verification require a local model and remain in process memory; run history is not persisted.
- Assignment effort and workload costs are estimates; actual model latency can differ.
- Run state and task output remain in process memory.
- Route weights are supplied by the caller and are illustrative in the demo.
