"""Small local-only client for the Ollama HTTP API."""

from __future__ import annotations

import json
import os
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import ProxyHandler, Request, build_opener


class OllamaError(RuntimeError):
    """Raised when the local Ollama service cannot fulfill a request."""

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


class OllamaClient:
    """Talk to a local Ollama server without third-party Python packages."""

    def __init__(self, base_url: str | None = None, timeout: float = 120.0):
        self.base_url = (base_url or os.getenv("NEXUS_OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
        parsed = urlparse(self.base_url)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Nexus AI only connects to Ollama on this computer")
        if parsed.path not in {"", "/"} or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Ollama URL must be a local server origin without credentials, path, or query")
        if timeout <= 0:
            raise ValueError("Ollama timeout must be greater than zero")
        self.timeout = timeout
        self._opener = build_opener(ProxyHandler({}))

    def _request_json(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="GET" if body is None else "POST",
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            retryable = exc.code in {408, 425, 429} or exc.code >= 500
            raise OllamaError(f"Ollama returned HTTP {exc.code}: {detail or exc.reason}", retryable=retryable) from exc
        except (URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise OllamaError(f"Cannot reach local Ollama at {self.base_url}: {reason}", retryable=True) from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OllamaError("Ollama returned an invalid JSON response") from exc
        if not isinstance(result, dict):
            raise OllamaError("Ollama returned an unexpected response shape")
        return result

    def list_models(self) -> list[dict[str, Any]]:
        """Return installed local models with just UI-safe metadata."""
        result = self._request_json("/api/tags")
        models = result.get("models", [])
        if not isinstance(models, list):
            raise OllamaError("Ollama model list had an unexpected response shape")
        return [
            {
                "name": model["name"],
                "size": model.get("size"),
                "modified_at": model.get("modified_at"),
            }
            for model in models
            if isinstance(model, dict) and isinstance(model.get("name"), str)
        ]

    def generate(
        self,
        model: str,
        prompt: str,
        *,
        max_tokens: int = 300,
        response_format: str | dict[str, Any] | None = None,
    ) -> str:
        """Generate a non-streaming answer from an installed local model."""
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Choose an installed Ollama model")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be blank")
        if response_format is not None and response_format != "json" and not isinstance(response_format, dict):
            raise ValueError("Response format must be 'json' or a JSON schema")
        payload: dict[str, Any] = {
            "model": model.strip(),
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": max_tokens},
        }
        if response_format is not None:
            payload["format"] = response_format
        result = self._request_json(
            "/api/generate",
            payload,
        )
        response = result.get("response")
        if not isinstance(response, str) or not response.strip():
            raise OllamaError("Ollama returned an empty response")
        return response.strip()
