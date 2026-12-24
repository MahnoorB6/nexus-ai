import math
import unittest

from nexus_ai.graph import DagAnalysis, GraphError, shortest_path, topological_order


class DagAnalysisTests(unittest.TestCase):
    def test_order_and_layers_with_parallel_branches(self):
        graph = DagAnalysis.build(
            ["start", "left", "right", "finish"],
            {"left": ["start"], "right": ["start"], "finish": ["left", "right"]},
        )
        self.assertEqual(graph.order, ("start", "left", "right", "finish"))
        self.assertEqual(graph.layers, (("start",), ("left", "right"), ("finish",)))

    def test_topological_order_is_stable(self):
        self.assertEqual(topological_order(["a", "b", "c"], {"c": ["a"]}), ["a", "b", "c"])

    def test_duplicate_prerequisites_are_deduplicated(self):
        graph = DagAnalysis.build(["a", "b"], {"b": ["a", "a"]})
        self.assertEqual(graph.dependencies["b"], ("a",))
        self.assertEqual(graph.order, ("a", "b"))

    def test_empty_graph(self):
        graph = DagAnalysis.build([])
        self.assertEqual(graph.order, ())
        self.assertEqual(graph.layers, ())

    def test_unknown_dependency_is_rejected(self):
        with self.assertRaisesRegex(GraphError, "unknown node"):
            DagAnalysis.build(["a"], {"a": ["missing"]})

    def test_self_dependency_is_rejected(self):
        with self.assertRaisesRegex(GraphError, "cannot depend on itself"):
            DagAnalysis.build(["a"], {"a": ["a"]})

    def test_cycle_error_contains_a_closed_cycle(self):
        with self.assertRaises(GraphError) as raised:
            DagAnalysis.build(["a", "b", "c"], {"a": ["b"], "b": ["c"], "c": ["a"]})
        cycle = str(raised.exception).split(": ", 1)[1].split(" -> ")
        self.assertEqual(cycle[0], cycle[-1])

    def test_string_dependency_is_not_treated_as_characters(self):
        with self.assertRaisesRegex(GraphError, "list of node names"):
            DagAnalysis.build(["a", "b"], {"b": "a"})

    def test_long_cycle_uses_iterative_detection(self):
        nodes = [f"n{index}" for index in range(1200)]
        dependencies = {nodes[index]: [nodes[index - 1]] for index in range(1, len(nodes))}
        dependencies[nodes[0]] = [nodes[-1]]
        with self.assertRaisesRegex(GraphError, "Dependency cycle detected"):
            DagAnalysis.build(nodes, dependencies)


class ShortestPathTests(unittest.TestCase):
    def test_finds_lowest_cost_route(self):
        route = shortest_path({"s": {"a": 1, "b": 4}, "a": {"g": 3}, "b": {"g": 1}, "g": {}}, "s", "g")
        self.assertIsNotNone(route)
        self.assertEqual(route.nodes, ("s", "a", "g"))
        self.assertEqual(route.cost, 4)

    def test_zero_cost_and_same_node_route(self):
        self.assertEqual(shortest_path({"s": {"g": 0}, "g": {}}, "s", "g").cost, 0)
        self.assertEqual(shortest_path({"s": {}}, "s", "s").nodes, ("s",))

    def test_unreachable_goal_returns_none(self):
        self.assertIsNone(shortest_path({"s": {}, "g": {}}, "s", "g"))

    def test_negative_non_finite_and_boolean_weights_are_rejected(self):
        for weight in (-1, math.inf, math.nan, True):
            with self.subTest(weight=weight), self.assertRaises(GraphError):
                shortest_path({"s": {"g": weight}, "g": {}}, "s", "g")

    def test_unknown_edge_target_is_rejected(self):
        with self.assertRaisesRegex(GraphError, "unknown node"):
            shortest_path({"s": {"missing": 1}}, "s", "s")


if __name__ == "__main__":
    unittest.main()
