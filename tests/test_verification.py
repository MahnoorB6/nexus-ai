import unittest

from nexus_ai.verification import VerificationError, verify_task_output


class ScriptedClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def generate(self, model, prompt, *, max_tokens, response_format=None):
        self.calls.append((model, prompt, max_tokens, response_format))
        return self.response


class VerificationTests(unittest.TestCase):
    def test_rejects_exact_task_instruction_echo_without_calling_verifier(self):
        client = ScriptedClient('{"verified": true, "notes": []}')

        report = verify_task_output(
            client,
            "local:1b",
            goal="Summarize wind power",
            task_id="summary",
            title="Write one-sentence summary",
            description="Summarize wind power in one clear sentence",
            prerequisites={},
            output="Summarize wind power in one clear sentence.",
        )

        self.assertFalse(report.verified)
        self.assertIn("repeats the task", report.notes[0])
        self.assertEqual(client.calls, [])

    def test_accepts_constrained_positive_review(self):
        client = ScriptedClient('{"verified": true, "notes": ["Clear and complete."]}')

        report = verify_task_output(
            client,
            "local:1b",
            goal="Prepare a report",
            task_id="draft",
            title="Write a draft",
            description="Write the report body",
            prerequisites={"research": "Background gathered."},
            output="The draft uses the research output.",
        )

        self.assertTrue(report.verified)
        self.assertEqual(report.notes, ("Clear and complete.",))
        self.assertEqual(client.calls[0][0], "local:1b")
        self.assertIsInstance(client.calls[0][3], dict)

    def test_rejects_empty_output_without_calling_verifier(self):
        client = ScriptedClient('{"verified": true, "notes": []}')

        report = verify_task_output(
            client,
            "local:1b",
            goal="goal",
            task_id="draft",
            title="Draft",
            description="Write the result",
            prerequisites={},
            output="  ",
        )

        self.assertFalse(report.verified)
        self.assertIn("empty", report.notes[0])
        self.assertEqual(client.calls, [])

    def test_rejects_malformed_verifier_response(self):
        client = ScriptedClient("not json")
        with self.assertRaisesRegex(VerificationError, "invalid JSON"):
            verify_task_output(
                client,
                "local:1b",
                goal="goal",
                task_id="draft",
                title="Draft",
                description="Write the result",
                prerequisites={},
                output="Some result",
            )

    def test_rejection_without_notes_gets_actionable_fallback(self):
        client = ScriptedClient('{"verified": false, "notes": []}')
        report = verify_task_output(
            client,
            "local:1b",
            goal="goal",
            task_id="draft",
            title="Draft",
            description="Write the result",
            prerequisites={},
            output="Some result",
        )
        self.assertFalse(report.verified)
        self.assertTrue(report.notes)


if __name__ == "__main__":
    unittest.main()
