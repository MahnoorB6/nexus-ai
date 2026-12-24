"""Dependency-free DAG and shortest-path algorithms for Nexus AI."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from math import inf, isfinite
from typing import Iterable, Mapping


class GraphError(ValueError):
    """Raised when a graph is malformed or a DAG contains a dependency cycle."""


@dataclass(frozen=True)
class Route:
    nodes: tuple[str, ...]
    cost: float


@dataclass(frozen=True)
class DagAnalysis:
    """Immutable, validated structure and schedule for a dependency graph."""

    nodes: tuple[str, ...]
    dependencies: Mapping[str, tuple[str, ...]]
    order: tuple[str, ...]
    layers: tuple[tuple[str, ...], ...]

    @classmethod
    def build(
        cls,
        nodes: Iterable[str],
        dependencies: Mapping[str, Iterable[str]] | None = None,
    ) -> "DagAnalysis":
        node_list = tuple(nodes)
        if any(not isinstance(node, str) or not node.strip() for node in node_list):
            raise GraphError("Node names must be non-empty strings")
        if len(set(node_list)) != len(node_list):
            raise GraphError("Node names must be unique")
        dependency_input = {} if dependencies is None else dependencies
        if not isinstance(dependency_input, Mapping):
            raise GraphError("Dependencies must map node names to prerequisite lists")
        invalid_owners = [owner for owner in dependency_input if not isinstance(owner, str)]
        if invalid_owners:
            raise GraphError("Dependency keys must be node names")
        unknown_owners = set(dependency_input) - set(node_list)
        if unknown_owners:
            raise GraphError(f"Dependencies were supplied for unknown node(s): {', '.join(sorted(unknown_owners))}")

        prerequisites: dict[str, tuple[str, ...]] = {}
        successors: dict[str, list[str]] = {node: [] for node in node_list}
        indegree: dict[str, int] = {}
        for node in node_list:
            raw_required = dependency_input.get(node, ())
            if isinstance(raw_required, (str, bytes)):
                raise GraphError(f"Dependencies of {node!r} must be a list of node names")
            try:
                required = tuple(dict.fromkeys(raw_required))
            except TypeError as exc:
                raise GraphError(f"Dependencies of {node!r} must be an iterable of node names") from exc
            if any(not isinstance(item, str) for item in required):
                raise GraphError(f"Dependencies of {node!r} must be node names")
            unknown = set(required) - set(node_list)
            if unknown:
                raise GraphError(f"Node {node!r} depends on unknown node(s): {', '.join(sorted(unknown))}")
            if node in required:
                raise GraphError(f"Node {node!r} cannot depend on itself")
            prerequisites[node] = required
            indegree[node] = len(required)
            for prerequisite in required:
                successors[prerequisite].append(node)

        ready = deque(node for node in node_list if indegree[node] == 0)
        order: list[str] = []
        depth = {node: 0 for node in node_list}
        while ready:
            current = ready.popleft()
            order.append(current)
            for child in successors[current]:
                depth[child] = max(depth[child], depth[current] + 1)
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)

        if len(order) != len(node_list):
            remaining = {node for node in node_list if indegree[node] > 0}
            cycle = cls._find_cycle(node_list, successors, remaining)
            raise GraphError(f"Dependency cycle detected: {' -> '.join(cycle)}")

        layer_lists: list[list[str]] = [[] for _ in range(max(depth.values(), default=-1) + 1)]
        for node in node_list:
            layer_lists[depth[node]].append(node)
        return cls(
            nodes=node_list,
            dependencies=prerequisites,
            order=tuple(order),
            layers=tuple(tuple(layer) for layer in layer_lists),
        )

    @staticmethod
    def _find_cycle(
        nodes: tuple[str, ...],
        successors: Mapping[str, list[str]],
        remaining: set[str],
    ) -> tuple[str, ...]:
        """Return one concrete cycle using iterative depth-first search."""
        state: dict[str, int] = {}
        for root in nodes:
            if root not in remaining or state.get(root, 0):
                continue
            path = [root]
            path_index = {root: 0}
            state[root] = 1
            stack: list[tuple[str, object]] = [(root, iter(child for child in successors[root] if child in remaining))]
            while stack:
                node, child_iter = stack[-1]
                try:
                    child = next(child_iter)  # type: ignore[arg-type]
                except StopIteration:
                    stack.pop()
                    state[node] = 2
                    path_index.pop(node, None)
                    path.pop()
                    continue
                child_state = state.get(child, 0)
                if child_state == 1:
                    start = path_index[child]
                    return tuple(path[start:] + [child])
                if child_state == 0:
                    state[child] = 1
                    path_index[child] = len(path)
                    path.append(child)
                    stack.append((child, iter(grandchild for grandchild in successors[child] if grandchild in remaining)))
        return tuple(node for node in nodes if node in remaining)


def topological_order(nodes: Iterable[str], dependencies: Mapping[str, Iterable[str]]) -> list[str]:
    """Return a stable topological order, where each node lists its prerequisites."""
    return list(DagAnalysis.build(nodes, dependencies).order)


def shortest_path(graph: Mapping[str, Mapping[str, float]], start: str, goal: str) -> Route | None:
    """Find a least-cost route with Dijkstra's algorithm; return None if unreachable."""
    if not isinstance(graph, Mapping):
        raise GraphError("Graph must be a mapping of node names to edge maps")
    if any(not isinstance(node, str) or not node.strip() for node in graph):
        raise GraphError("Graph node names must be non-empty strings")
    if start not in graph or goal not in graph:
        raise GraphError("Start and goal must both be graph nodes")
    for source, edges in graph.items():
        if not isinstance(edges, Mapping):
            raise GraphError(f"Outgoing edges for node {source!r} must be a mapping")
        for target, weight in edges.items():
            if not isinstance(target, str) or not target.strip():
                raise GraphError(f"Outgoing edge targets for node {source!r} must be non-empty node names")
            if target not in graph:
                raise GraphError(f"Edge {source!r} -> {target!r} points to an unknown node")
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise GraphError("Dijkstra requires finite, non-negative numeric edge weights")
            try:
                numeric_weight = float(weight)
            except OverflowError as exc:
                raise GraphError("Dijkstra edge weights must fit in a finite floating-point number") from exc
            if not isfinite(numeric_weight) or numeric_weight < 0:
                raise GraphError("Dijkstra requires finite, non-negative numeric edge weights")

    distances = {node: inf for node in graph}
    previous: dict[str, str] = {}
    distances[start] = 0.0
    sequence = count()
    queue: list[tuple[float, int, str]] = [(0.0, next(sequence), start)]
    while queue:
        distance, _, node = heappop(queue)
        if distance != distances[node]:
            continue
        if node == goal:
            break
        for neighbor, weight in graph[node].items():
            candidate = distance + float(weight)
            if not isfinite(candidate):
                continue
            if candidate < distances[neighbor]:
                distances[neighbor] = candidate
                previous[neighbor] = node
                heappush(queue, (candidate, next(sequence), neighbor))
    if distances[goal] == inf:
        return None
    path = [goal]
    while path[-1] != start:
        path.append(previous[path[-1]])
    path.reverse()
    return Route(tuple(path), distances[goal])
