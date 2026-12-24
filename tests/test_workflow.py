import unittest

from nexus_ai.workflow import Task, Workflow, WorkflowRunError


class WorkflowTests(unittest.TestCase):
    def test_runs_tasks_in_dependency_order(self):
        workflow = Workflow(
            "example",
            [
                Task("finish", lambda context: context["tasks"]["start"] + 1, ("start",)),
                Task("start", lambda context: context["inputs"]["value"]),
            ],
        )
        run = workflow.run({"value": 4})
        self.assertEqual(workflow.execution_order, ("start", "finish"))
        self.assertEqual(run.outputs, {"start": 4, "finish": 5})
        self.assertTrue(all(result.status == "succeeded" for result in run.results))

    def test_failing_task_names_failure(self):
        def fail(_context):
            raise RuntimeError("example failure")

        workflow = Workflow("example", [Task("broken", fail)])
        with self.assertRaises(WorkflowRunError) as raised:
            workflow.run()
        self.assertEqual(raised.exception.task_name, "broken")
        self.assertIn("example failure", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
