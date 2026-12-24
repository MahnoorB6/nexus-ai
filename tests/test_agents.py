import re
import threading
import unittest

from fastapi import HTTPException

from app.main import AgentExecutionRequest, execute_with_local_agents
from nexus_ai.agents import AGENTS, AgentTask, MultiAgentExecutor, assign_agent
from nexus_ai.graph import GraphError
from nexus_ai.ollama import OllamaError


class FakeAgentClient:
    def __init__(self, *, fail_ids=(), barrier=None, barrier_ids=()):
        self.fail_ids = set(fail_ids)
        self.barrier = barrier
        self.barrier_ids = set(barrier_ids)
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.prompts = []

    def generate(self, model, prompt, *, max_tokens, response_format=None):
        if "You are an independent reviewer." in prompt:
            return '{"verified": true, "notes": []}'
        match = re.search(r"\(ID: ([^)]+)\)", prompt)
        task_id = match.group(1)
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.prompts.append(prompt)
        try:
            if self.barrier is not None and task_id in self.barrier_ids:
                self.barrier.wait(timeout=3)
            if task_id in self.fail_ids:
                raise OllamaError(f"{task_id} unavailable")
            return f"result for {task_id}"
        finally:
            with self.lock:
                self.active -= 1


class MultiAgentExecutorTests(unittest.TestCase):
    def test_assigns_specialist_profiles(self):
        tasks = [
            AgentTask("research", "Gather sources", "Research background information"),
            AgentTask("outline", "Create an outline", "Structure the content"),
            AgentTask("draft", "Write a draft", "Create the deliverable"),
            AgentTask("review", "Review the draft", "Check quality"),
        ]
        self.assertEqual([assign_agent(task).id for task in tasks], ["researcher", "analyst", "creator", "reviewer"])
        self.assertEqual(len(AGENTS), 4)

    def test_runs_dependency_layers_and_passes_prerequisite_output(self):
        barrier = threading.Barrier(2)
        client = FakeAgentClient(barrier=barrier, barrier_ids={"research", "outline"})
        tasks = [
            AgentTask("research", "Research", "Gather material"),
            AgentTask("outline", "Outline", "Structure the material"),
            AgentTask("draft", "Draft", "Write the result", ("research", "outline")),
        ]

        run = MultiAgentExecutor(lambda: client, max_workers=2).execute("Prepare a report", "local:1b", tasks)

        self.assertEqual(run.status, "succeeded")
        self.assertEqual(run.execution_order, ("research", "outline", "draft"))
        self.assertEqual(run.layers, (("research", "outline"), ("draft",)))
        self.assertEqual(client.max_active, 2)
        draft_prompt = next(prompt for prompt in client.prompts if "(ID: draft)" in prompt)
        self.assertIn('"research": "result for research"', draft_prompt)
        self.assertIn('"outline": "result for outline"', draft_prompt)

    def test_failure_skips_dependents_and_keeps_independent_branch_running(self):
        client = FakeAgentClient(fail_ids={"research"})
        tasks = [
            AgentTask("research", "Research", "Gather material"),
            AgentTask("draft", "Draft", "Write the result", ("research",)),
            AgentTask("independent", "Create summary", "Prepare a separate summary"),
        ]

        run = MultiAgentExecutor(lambda: client, max_workers=2).execute("Prepare a report", "local:1b", tasks)

        self.assertEqual(run.status, "partial")
        self.assertEqual([result.status for result in run.results], ["failed", "succeeded", "skipped"])
        self.assertIn("prerequisite", run.results[2].error)
        self.assertEqual(sum("(ID: draft)" in prompt for prompt in client.prompts), 0)

    def test_rejects_invalid_dag_before_starting_agents(self):
        client = FakeAgentClient()
        tasks = [
            AgentTask("research", "Research", "Gather material", ("draft",)),
            AgentTask("draft", "Draft", "Write", ("research",)),
        ]
        with self.assertRaises(GraphError):
            MultiAgentExecutor(lambda: client).execute("goal", "local:1b", tasks)
        self.assertEqual(client.prompts, [])

    def test_retries_transient_local_model_failure_once(self):
        class TransientClient:
            failed_root = False

            def generate(self, model, prompt, *, max_tokens, response_format=None):
                if "You are an independent reviewer." in prompt:
                    return '{"verified": true, "notes": []}'
                if "(ID: research)" in prompt and not self.failed_root:
                    self.failed_root = True
                    raise OllamaError("temporary local timeout", retryable=True)
                return "verified work"

        client = TransientClient()
        run = MultiAgentExecutor(lambda: client).execute(
            "Prepare a report",
            "local:1b",
            [
                AgentTask("research", "Research", "Gather material"),
                AgentTask("review", "Review", "Check the report", ("research",)),
            ],
        )

        self.assertEqual(run.status, "succeeded")
        self.assertEqual(run.results[0].attempts, 2)
        self.assertEqual(run.results[0].verification_status, "verified")

    def test_retries_agent_after_verifier_feedback(self):
        class RevisingClient:
            root_drafts = 0
            root_reviews = 0

            def generate(self, model, prompt, *, max_tokens, response_format=None):
                if "You are an independent reviewer." in prompt:
                    if "Task: research —" in prompt:
                        self.root_reviews += 1
                        if self.root_reviews == 1:
                            return '{"verified": false, "notes": ["Add a clear conclusion."]}'
                    return '{"verified": true, "notes": []}'
                if "(ID: research)" in prompt:
                    self.root_drafts += 1
                    if self.root_drafts == 2:
                        self.assert_feedback = "Add a clear conclusion." in prompt
                    return f"draft {self.root_drafts}"
                return "review output"

        client = RevisingClient()
        run = MultiAgentExecutor(lambda: client).execute(
            "Prepare a report",
            "local:1b",
            [
                AgentTask("research", "Research", "Gather material"),
                AgentTask("review", "Review", "Check the report", ("research",)),
            ],
        )

        self.assertEqual(run.status, "succeeded")
        self.assertEqual(run.results[0].attempts, 2)
        self.assertEqual(run.results[0].output, "draft 2")
        self.assertTrue(client.assert_feedback)
        self.assertEqual(run.as_dict()["verification"]["verified_tasks"], 2)

    def test_api_returns_agent_run(self):
        client = FakeAgentClient()
        request = AgentExecutionRequest(
            model="local:1b",
            goal="Prepare a report",
            tasks=[
                {"id": "research", "title": "Research", "description": "Gather material"},
                {"id": "draft", "title": "Draft", "description": "Write the result", "depends_on": ["research"]},
            ],
        )

        from unittest.mock import patch

        with patch("app.main.MultiAgentExecutor", return_value=MultiAgentExecutor(lambda: client)):
            response = execute_with_local_agents(request)

        self.assertEqual(response["status"], "succeeded")
        self.assertEqual([item["status"] for item in response["results"]], ["succeeded", "succeeded"])

    def test_api_rejects_dependency_cycle(self):
        request = AgentExecutionRequest(
            model="local:1b",
            goal="Prepare a report",
            tasks=[
                {"id": "research", "title": "Research", "description": "Gather material", "depends_on": ["draft"]},
                {"id": "draft", "title": "Draft", "description": "Write the result", "depends_on": ["research"]},
            ],
        )
        with self.assertRaises(HTTPException) as raised:
            execute_with_local_agents(request)
        self.assertEqual(raised.exception.status_code, 422)


if __name__ == "__main__":
    unittest.main()
