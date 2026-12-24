import unittest
from io import BytesIO
from urllib.error import HTTPError, URLError
from unittest.mock import patch

from nexus_ai.ollama import OllamaClient, OllamaError


class OllamaClientTests(unittest.TestCase):
    def test_rejects_remote_service_url(self):
        with self.assertRaisesRegex(ValueError, "only connects to Ollama on this computer"):
            OllamaClient("https://ollama.com")

    def test_lists_installed_models(self):
        client = OllamaClient()
        with patch.object(client, "_request_json", return_value={"models": [{"name": "local:1b", "size": 123}]}):
            models = client.list_models()
        self.assertEqual(models, [{"name": "local:1b", "size": 123, "modified_at": None}])

    def test_generate_requests_non_streaming_local_output(self):
        client = OllamaClient()
        with patch.object(client, "_request_json", return_value={"response": "  hello  "}) as request:
            result = client.generate("local:1b", "say hello")
        self.assertEqual(result, "hello")
        request.assert_called_once_with(
            "/api/generate",
            {
                "model": "local:1b",
                "prompt": "say hello",
                "stream": False,
                "options": {"num_predict": 300},
            },
        )

    def test_empty_model_response_raises(self):
        client = OllamaClient()
        with patch.object(client, "_request_json", return_value={"response": " "}):
            with self.assertRaisesRegex(OllamaError, "empty response"):
                client.generate("local:1b", "hello")

    def test_network_errors_are_retryable(self):
        client = OllamaClient()
        with patch.object(client._opener, "open", side_effect=URLError("connection reset")):
            with self.assertRaises(OllamaError) as raised:
                client._request_json("/api/generate", {"model": "local:1b"})
        self.assertTrue(raised.exception.retryable)

    def test_server_errors_are_retryable_but_bad_requests_are_not(self):
        client = OllamaClient()
        server_error = HTTPError("http://127.0.0.1", 503, "unavailable", {}, BytesIO(b"offline"))
        with patch.object(client._opener, "open", side_effect=server_error):
            with self.assertRaises(OllamaError) as raised:
                client._request_json("/api/generate", {"model": "local:1b"})
        self.assertTrue(raised.exception.retryable)

        bad_request = HTTPError("http://127.0.0.1", 400, "bad request", {}, BytesIO(b"invalid"))
        with patch.object(client._opener, "open", side_effect=bad_request):
            with self.assertRaises(OllamaError) as raised:
                client._request_json("/api/generate", {"model": "local:1b"})
        self.assertFalse(raised.exception.retryable)


if __name__ == "__main__":
    unittest.main()
