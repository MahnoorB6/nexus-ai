"""Dijkstra-based specialist assignment and estimated workload balancing."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any, Iterable, Protocol

from .agent_profiles import AGENTS, AgentProfile, preferred_agent
from .graph import DagAnalysis, shortest_path


class OptimizableTask(Protocol):
    id: str
    title: str
    description: str
    depends_on: Iterable[str]


@dataclass(frozen=True)
class AgentAssignment:
    task_id: str
    task_title: str
    agent: AgentProfile
    route: tuple[str, ...]
    skill_cost: int
    effort_cost: int
    workload_cost: int
    total_cost: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_title": self.task_title,
            "agent_id": self.agent.id,
            "agent_name": self.agent.name,
            "route": list(self.route),
            "skill_cost": self.skill_cost,
            "effort_cost": self.effort_cost,
            "workload_cost": self.workload_cost,
            "total_cost": self.total_cost,
        }


@dataclass(frozen=True)
class ExecutionOptimization:
    assignments: tuple[AgentAssignment, ...]
    execution_order: tuple[str, ...]
    layers: tuple[tuple[str, ...], ...]

    @property
    def total_cost(self) -> float:
        return sum(assignment.total_cost for assignment in self.assignments)

    def as_dict(self) -> dict[str, Any]:
        return {
            "algorithm": "Dijkstra",
            "cost_unit": "estimated work units (not time or money)",
            "total_cost": self.total_cost,
            "execution_order": list(self.execution_order),
            "layers": [list(layer) for layer in self.layers],
            "assignments": [assignment.as_dict() for assignment in self.assignments],
        }


def _effort_cost(task: OptimizableTask) -> int:
    text_size = len(task.title.strip()) + len(task.description.strip())
    return max(1, min(10, ceil(text_size / 120)))


def optimize_assignments(tasks: Iterable[OptimizableTask]) -> ExecutionOptimization:
    """Choose the lowest-cost role for every required task using Dijkstra.

    A small weighted graph is built per task: the task node connects to each
    available specialist, and each specialist connects to a completion node.
    Edge weights represent skill mismatch, estimated task effort, and the
    estimated workload already assigned to that role. Dijkstra picks the
    cheapest route. Tasks are considered in validated topological order so
    workload estimates respect dependency ordering.
    """
    task_list = tuple(tasks)
    if not 2 <= len(task_list) <= 12:
        raise ValueError("Optimization needs between 2 and 12 workflow tasks.")
    dag = DagAnalysis.build(
        [task.id for task in task_list],
        {task.id: task.depends_on for task in task_list},
    )
    by_id = {task.id: task for task in task_list}
    estimated_load = {agent.id: 0 for agent in AGENTS}
    assignments: list[AgentAssignment] = []

    for task_id in dag.order:
        task = by_id[task_id]
        preferred = preferred_agent(task)
        effort = _effort_cost(task)
        start = f"task:{task_id}"
        finish = f"complete:{task_id}"
        graph: dict[str, dict[str, float]] = {start: {}}
        skill_costs: dict[str, int] = {}
        workload_costs: dict[str, int] = {}
        for agent in AGENTS:
            skill_cost = 0 if agent.id == preferred.id else 8
            workload_cost = estimated_load[agent.id]
            node = f"agent:{agent.id}"
            graph[start][node] = effort + skill_cost + workload_cost
            graph[node] = {finish: 0}
            skill_costs[agent.id] = skill_cost
            workload_costs[agent.id] = workload_cost
        graph[finish] = {}
        route = shortest_path(graph, start, finish)
        if route is None:
            raise RuntimeError(f"No specialist assignment route found for task {task_id!r}")
        selected_id = route.nodes[1].removeprefix("agent:")
        agent = next(profile for profile in AGENTS if profile.id == selected_id)
        assignment = AgentAssignment(
            task_id=task_id,
            task_title=task.title,
            agent=agent,
            route=route.nodes,
            skill_cost=skill_costs[agent.id],
            effort_cost=effort,
            workload_cost=workload_costs[agent.id],
            total_cost=route.cost,
        )
        assignments.append(assignment)
        estimated_load[agent.id] += effort

    return ExecutionOptimization(tuple(assignments), dag.order, dag.layers)
