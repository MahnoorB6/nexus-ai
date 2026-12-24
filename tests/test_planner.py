import json
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException

from app.main import PlanRequest, generate_workflow_plan
from nexus_ai.ollama import OllamaError
from nexus_ai.planner import PlanGenerationError, generate_plan, validate_plan


VALID_TASKS = [
    {"id": "research", "title": "Research", "description": "Gather useful material.", "depends_on": []},
    {"id": "outline", "title": "Create outline", "description": "Organize the material.", "depends_on": ["research"]},
    {"id": "draft", "title": "Write draft", "description": "Prepare the first version.", "depends_on": ["outline"]},
    {"id": "review", "title": "Review", "description": "Check the result.", "depends_on": ["draft"]},
]


class PlannerTests(unittest.TestCase):
    def test_valid_plan_derives_order_and_layers(self):
        plan = validate_plan("Prepare a report", "local:1b", json.dumps({"tasks": VALID_TASKS}))

        self.assertEqual(plan.order, ("research", "outline", "draft", "review"))
        self.assertEqual(plan.layers, (("research",), ("outline",), ("draft",), ("review",)))
        self.assertEqual(plan.as_dict()["model"], "local:1b")

    def test_accepts_fenced_json(self):
        response = "```json\n" + json.dumps({"tasks": VALID_TASKS}) + "\n```"
        self.assertEqual(len(validate_plan("goal", "model", response).tasks), 4)

    def test_rejects_invalid_json(self):
        with self.assertRaisesRegex(PlanGenerationError, "valid JSON"):
            validate_plan("goal", "model", "not json")

    def test_rejects_duplicate_ids(self):
        tasks = VALID_TASKS + [{**VALID_TASKS[0], "title": "Duplicate"}]
        with self.assertRaisesRegex(PlanGenerationError, "duplicated"):
            validate_plan("goal", "model", json.dumps({"tasks": tasks}))

    def test_rejects_unknown_dependencies(self):
        tasks = [{**VALID_TASKS[0], "depends_on": ["missing"]}, VALID_TASKS[1]]
        with self.assertRaisesRegex(PlanGenerationError, "unknown node"):
            validate_plan("goal", "model", json.dumps({"tasks": tasks}))

    def test_rejects_dependency_cycle(self):
        tasks = [
            {**VALID_TASKS[0], "depends_on": ["outline"]},
            {**VALID_TASKS[1], "depends_on": ["research"]},
        ]
        with self.assertRaisesRegex(PlanGenerationError, "cycle"):
            validate_plan("goal", "model", json.dumps({"tasks": tasks}))

    def test_generate_plan_uses_selected_local_model_and_validates_response(self):
        client = Mock()
        client.generate.return_value = json.dumps({"tasks": VALID_TASKS})

        plan = generate_plan("  Prepare a report  ", "  local:1b  ", client)

        self.assertEqual(plan.goal, "Prepare a report")
        self.assertEqual(plan.model, "local:1b")
        client.generate.assert_called_once()
        self.assertEqual(client.generate.call_args.args[0], "local:1b")
        self.assertEqual(client.generate.call_args.kwargs["max_tokens"], 1100)
        self.assertEqual(client.generate.call_args.kwargs["response_format"]["type"], "object")

    def test_generate_plan_retries_an_invalid_dependency_graph(self):
        invalid_tasks = [
            {**VALID_TASKS[0], "depends_on": ["missing"]},
            VALID_TASKS[1],
        ]
        client = Mock()
        client.generate.side_effect = [json.dumps({"tasks": invalid_tasks}), json.dumps({"tasks": VALID_TASKS})]

        plan = generate_plan("Prepare a report", "local:1b", client)

        self.assertEqual(plan.order, ("research", "outline", "draft", "review"))
        self.assertEqual(client.generate.call_count, 2)
        self.assertIn("exactly match an id", client.generate.call_args.args[1])

    def test_rejects_blank_goal_before_calling_model(self):
        client = Mock()
        with self.assertRaisesRegex(ValueError, "Describe the goal"):
            generate_plan("   ", "local:1b", client)
        client.generate.assert_not_called()

    def test_api_returns_plan(self):
        with patch("app.main.generate_plan") as generate:
            generate.return_value = validate_plan("goal", "local:1b", json.dumps({"tasks": VALID_TASKS}))
            result = generate_workflow_plan(PlanRequest(model="local:1b", goal="goal"))
        self.assertEqual(result["order"], ["research", "outline", "draft", "review"])

    def test_api_maps_model_unavailable_to_service_unavailable(self):
        with patch("app.main.generate_plan", side_effect=OllamaError("offline")):
            with self.assertRaises(HTTPException) as raised:
                generate_workflow_plan(PlanRequest(model="local:1b", goal="goal"))
        self.assertEqual(raised.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()
