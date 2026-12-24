"""Local API entry point for Nexus AI's graph and workflow engines."""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.staticfiles import StaticFiles

from nexus_ai.agents import AgentTask, MultiAgentExecutor
from nexus_ai.graph import DagAnalysis, GraphError, shortest_path
from nexus_ai.ollama import OllamaClient, OllamaError
from nexus_ai.optimizer import optimize_assignments
from nexus_ai.planner import PlanGenerationError, generate_plan
from nexus_ai.tasks import clean, collect, draft, retrieve, review
from nexus_ai.workflow import Task, Workflow, WorkflowRunError

app = FastAPI(
    title="Nexus AI API",
    description="Free, local-first workflow and graph planning backend.",
    version="0.1.0",
)


class RouteRequest(BaseModel):
    graph: dict[str, dict[str, float]]
    start: str = Field(min_length=1)
    goal: str = Field(min_length=1)


class DagRequest(BaseModel):
    nodes: list[str]
    dependencies: dict[str, list[str]] = Field(default_factory=dict)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "nexus-ai"}


@app.post("/graph/shortest-path")
def find_shortest_path(request: RouteRequest) -> dict[str, object]:
    try:
        route = shortest_path(request.graph, request.start, request.goal)
    except GraphError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if route is None:
        return {"found": False, "nodes": [], "cost": None}
    return {"found": True, "nodes": list(route.nodes), "cost": route.cost}


@app.post("/graph/dag/analyze")
def analyze_dag(request: DagRequest) -> dict[str, object]:
    try:
        analysis = DagAnalysis.build(request.nodes, request.dependencies)
    except GraphError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "nodes": list(analysis.nodes),
        "order": list(analysis.order),
        "layers": [list(layer) for layer in analysis.layers],
        "edges": [
            {"from": prerequisite, "to": node}
            for node in analysis.nodes
            for prerequisite in analysis.dependencies[node]
        ],
    }


class WorkflowRequest(BaseModel):
    question: str = Field(default="How do DAGs help AI systems?", min_length=1, max_length=500)


class LocalGenerationRequest(BaseModel):
    model: str = Field(min_length=1, max_length=200)
    question: str = Field(min_length=1, max_length=2000)


class PlanRequest(BaseModel):
    model: str = Field(min_length=1, max_length=200)
    goal: str = Field(min_length=1, max_length=2000)


class AgentTaskRequest(BaseModel):
    id: str = Field(min_length=1, max_length=40)
    title: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=500)
    depends_on: list[str] = Field(default_factory=list, max_items=12)


class AgentExecutionRequest(BaseModel):
    model: str = Field(min_length=1, max_length=200)
    goal: str = Field(min_length=1, max_length=2000)
    tasks: list[AgentTaskRequest] = Field(min_items=2, max_items=12)


class ExecutionOptimizationRequest(BaseModel):
    tasks: list[AgentTaskRequest] = Field(min_items=2, max_items=12)


@app.post("/workflow/demo")
def run_demo_workflow(request: WorkflowRequest) -> dict[str, object]:
    workflow = Workflow(
        "local-knowledge-assistant",
        [
            Task("collect", collect),
            Task("clean", clean, ("collect",)),
            Task("retrieve", retrieve, ("clean",)),
            Task("draft", draft, ("retrieve",)),
            Task("review", review, ("draft",)),
        ],
    )
    try:
        run = workflow.run({"question": request.question})
    except WorkflowRunError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "workflow": run.workflow,
        "started_at": run.started_at,
        "execution_order": list(workflow.execution_order),
        "execution_layers": [list(layer) for layer in workflow.execution_layers],
        "results": [
            {
                "task": result.task,
                "status": result.status,
                "duration_ms": round(result.duration_ms, 3),
                "output": result.output,
                "error": result.error,
            }
            for result in run.results
        ],
    }


@app.get("/ollama/models")
def list_local_models() -> dict[str, object]:
    try:
        models = OllamaClient(timeout=5).list_models()
    except (OllamaError, ValueError) as exc:
        return {"available": False, "models": [], "message": str(exc)}
    return {"available": True, "models": models, "message": "Local Ollama is ready" if models else "Ollama is running; install a local model to generate answers"}


@app.post("/ollama/generate")
def generate_local_answer(request: LocalGenerationRequest) -> dict[str, object]:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be blank")
    prompt = (
        "You are Nexus AI, a helpful technical assistant. Answer the user's question accurately and clearly. "
        "If you are uncertain, say so. Keep the answer focused.\n\n"
        f"Question: {question}\n\nAnswer:"
    )
    try:
        answer = OllamaClient(timeout=180).generate(request.model, prompt, max_tokens=400)
    except (OllamaError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"model": request.model, "answer": answer, "provider": "ollama-local"}


@app.post("/planning/generate")
def generate_workflow_plan(request: PlanRequest) -> dict[str, object]:
    try:
        plan = generate_plan(request.goal, request.model)
    except PlanGenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return plan.as_dict()


@app.post("/agents/execute")
def execute_with_local_agents(request: AgentExecutionRequest) -> dict[str, object]:
    tasks = [AgentTask(task.id, task.title, task.description, tuple(task.depends_on)) for task in request.tasks]
    try:
        run = MultiAgentExecutor().execute(request.goal, request.model, tasks)
    except GraphError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return run.as_dict()


@app.post("/execution/optimize")
def optimize_agent_execution(request: ExecutionOptimizationRequest) -> dict[str, object]:
    tasks = [AgentTask(task.id, task.title, task.description, tuple(task.depends_on)) for task in request.tasks]
    try:
        return optimize_assignments(tasks).as_dict()
    except GraphError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


frontend_dir = Path(__file__).resolve().parents[2] / "frontend"
app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
