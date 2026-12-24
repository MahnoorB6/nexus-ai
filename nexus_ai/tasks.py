"""Small built-in tasks used by the self-contained demonstration."""

from typing import Any, Mapping


def collect(context: Mapping[str, Any]) -> list[str]:
    """Collect a user's question from workflow inputs."""
    question = context["inputs"].get("question", "How do DAGs help AI systems?")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Input 'question' must be a non-empty string")
    return [question.strip()]


def clean(context: Mapping[str, Any]) -> list[str]:
    """Normalize collected questions."""
    return [" ".join(item.split()) for item in context["tasks"]["collect"]]


def retrieve(context: Mapping[str, Any]) -> dict[str, Any]:
    """Return a small local knowledge result (no network or paid service)."""
    question = context["tasks"]["clean"][0]
    return {"query": question, "source": "local-demo", "snippets": ["DAGs encode task dependencies." ]}


def draft(context: Mapping[str, Any]) -> str:
    """Build a deterministic answer draft from retrieved local context."""
    item = context["tasks"]["retrieve"]
    return f"Question: {item['query']}\nFinding: {item['snippets'][0]}"


def review(context: Mapping[str, Any]) -> dict[str, str]:
    """Apply a basic deterministic review pass."""
    draft_text = context["tasks"]["draft"]
    if not draft_text.strip():
        raise ValueError("Draft cannot be empty")
    return {"answer": draft_text, "review": "passed"}
