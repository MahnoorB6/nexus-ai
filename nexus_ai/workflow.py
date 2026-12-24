"""Validated, sequential execution of dependency-ordered workflow tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from time import perf_counter
from typing import Any, Callable, Iterable, Mapping

from .graph import DagAnalysis

TaskFunction = Callable[[Mapping[str, Any]], Any]


class WorkflowRunError(RuntimeError):
    """A task failed while a workflow was running."""

    def __init__(self, task_name: str, cause: Exception):
        super().__init__(f"Task {task_name!r} failed: {cause}")
        self.task_name = task_name
        self.__cause__ = cause


@dataclass(frozen=True)
class Task:
    name: str
    function: TaskFunction
    dependencies: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskResult:
    task: str
    status: str
    duration_ms: float
    output: Any = None
    error: str | None = None


@dataclass
class WorkflowRun:
    workflow: str
    started_at: str
    results: list[TaskResult] = field(default_factory=list)

    @property
    def outputs(self) -> dict[str, Any]:
        return {result.task: result.output for result in self.results if result.status == "succeeded"}


class Workflow:
    """A simple workflow whose tasks receive initial inputs and prior outputs."""

    def __init__(self, name: str, tasks: Iterable[Task]):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Workflow name cannot be blank")
        self.name = name
        self.tasks = list(tasks)
        if any(not isinstance(task.name, str) or not task.name.strip() for task in self.tasks):
            raise ValueError("Task names must be non-empty strings")
        if any(not callable(task.function) for task in self.tasks):
            raise ValueError("Each task must have a callable function")
        names = [task.name for task in self.tasks]
        if len(set(names)) != len(names):
            raise ValueError("Task names must be unique")
        self.graph = DagAnalysis.build(names, {task.name: task.dependencies for task in self.tasks})
        self._by_name = {task.name: task for task in self.tasks}

    @property
    def execution_order(self) -> tuple[str, ...]:
        return self.graph.order

    @property
    def execution_layers(self) -> tuple[tuple[str, ...], ...]:
        """Groups of tasks that could run at the same time in a future scheduler."""
        return self.graph.layers

    def run(self, inputs: Mapping[str, Any] | None = None) -> WorkflowRun:
        run = WorkflowRun(
            workflow=self.name,
            started_at=datetime.now(timezone.utc).isoformat(),
        )
        context: dict[str, Any] = {"inputs": dict(inputs or {}), "tasks": {}}
        for name in self.graph.order:
            task = self._by_name[name]
            start = perf_counter()
            try:
                output = task.function(context)
            except Exception as exc:
                run.results.append(TaskResult(name, "failed", (perf_counter() - start) * 1000, error=str(exc)))
                raise WorkflowRunError(name, exc) from exc
            run.results.append(TaskResult(name, "succeeded", (perf_counter() - start) * 1000, output=output))
            context["tasks"][name] = output
        return run
