import unittest

from fastapi import HTTPException

from app.main import ExecutionOptimizationRequest, optimize_agent_execution
from nexus_ai.agents import AgentTask, MultiAgentExecutor
from nexus_ai.graph import GraphError
from nexus_ai.optimizer import optimize_assignments


class ExecutionOptimizerTests(unittest.TestCase):
    def test_dijkstra_selects_semantic_specialists_and_returns_weighted_routes(self):
        tasks = [
            AgentTask("research", "Research the topic", "Gather background information"),
            AgentTask("outline", "Create an outline", "Structure the material"),
            AgentTask("draft", "Write the deliverable", "Prepare the main content"),
            AgentTask("review", "Review the result", "Check the work for quality"),
        ]

        optimization = optimize_assignments(tasks)

        self.assertEqual(
            [assignment.agent.id for assignment in optimization.assignments],
            ["researcher", "analyst", "creator", "reviewer"],
        )
        for assignment in optimization.assignments:
            self.assertEqual(assignment.route[1], f"agent:{assignment.agent.id}")
            self.assertEqual(assignment.route[2], f"complete:{assignment.task_id}")
            self.assertEqual(assignment.total_cost, assignment.skill_cost + assignment.effort_cost + assignment.workload_cost)
        self.assertEqual(optimization.as_dict()["algorithm"], "Dijkstra")

    def test_prior_workload_is_included_in_assignment_cost(self):
        tasks = [
            AgentTask("draft-a", "Write a draft", "Create report content"),
            AgentTask("draft-b", "Write another draft", "Create a second report"),
        ]

        assignments = optimize_assignments(tasks).assignments

        self.assertEqual(assignments[0].agent.id, "creator")
        self.assertEqual(assignments[1].workload_cost, assignments[0].effort_cost)
        self.assertEqual(assignments[1].total_cost, assignments[1].effort_cost + assignments[1].skill_cost + assignments[1].workload_cost)

    def test_optimizer_validates_task_dag(self):
        tasks = [
            AgentTask("research", "Research", "Gather material", ("draft",)),
            AgentTask("draft", "Draft", "Write the result", ("research",)),
        ]
        with self.assertRaises(GraphError):
            optimize_assignments(tasks)

    def test_api_exposes_assignment_routes(self):
        request = ExecutionOptimizationRequest(
            tasks=[
                {"id": "research", "title": "Research", "description": "Gather background"},
                {"id": "review", "title": "Review", "description": "Check the result", "depends_on": ["research"]},
            ]
        )

        response = optimize_agent_execution(request)

        self.assertEqual(response["algorithm"], "Dijkstra")
        self.assertEqual(response["execution_order"], ["research", "review"])
        self.assertEqual(response["assignments"][0]["agent_id"], "researcher")
        self.assertEqual(response["assignments"][1]["agent_id"], "reviewer")

    def test_agent_execution_includes_optimizer_assignments(self):
        class FakeClient:
            def generate(self, model, prompt, *, max_tokens, response_format=None):
                if "You are Nexus AI's independent local verifier." in prompt:
                    return '{"verified": true, "notes": []}'
                return "done"

        tasks = [
            AgentTask("research", "Research", "Gather material"),
            AgentTask("review", "Review", "Check the result", ("research",)),
        ]
        run = MultiAgentExecutor(lambda: FakeClient()).execute("goal", "local:1b", tasks)

        self.assertEqual(run.optimization.assignments[0].agent.id, "researcher")
        self.assertEqual(run.results[0].assignment_route[1], "agent:researcher")
        self.assertEqual(run.as_dict()["optimization"]["algorithm"], "Dijkstra")


if __name__ == "__main__":
    unittest.main()
