"""Example workflow and route used by the Phase 1 CLI."""

from .graph import shortest_path, topological_order
from .tasks import clean, collect, draft, retrieve, review
from .workflow import Task, Workflow


def run_demo() -> str:
    steps = ["collect", "clean", "retrieve", "draft", "review"]
    dependencies = {
        "collect": [],
        "clean": ["collect"],
        "retrieve": ["clean"],
        "draft": ["retrieve"],
        "review": ["draft"],
    }
    order = topological_order(steps, dependencies)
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
    run = workflow.run({"question": "How do DAGs help AI systems?"})

    # A toy knowledge graph: edge weights represent estimated traversal cost.
    knowledge_graph = {
        "question": {"docs": 2, "faq": 5},
        "docs": {"guide": 2, "answer": 7},
        "faq": {"answer": 2},
        "guide": {"answer": 1},
        "answer": {},
    }
    route = shortest_path(knowledge_graph, "question", "answer")
    assert route is not None
    return (
        "Nexus AI graph foundation demo\n"
        f"Workflow order: {' -> '.join(order)}\n"
        f"Task statuses: {', '.join(f'{result.task}={result.status}' for result in run.results)}\n"
        f"Demo answer: {run.outputs['review']['answer']}\n"
        f"Lowest-cost knowledge route: {' -> '.join(route.nodes)} (cost {route.cost:g})"
    )
