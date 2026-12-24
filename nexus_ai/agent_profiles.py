"""Local specialist profiles and transparent task-intent matching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class AgentProfile:
    id: str
    name: str
    instructions: str


AGENTS: tuple[AgentProfile, ...] = (
    AgentProfile(
        "researcher",
        "Researcher",
        "Gather and organize relevant background knowledge. Do not claim to browse the web or cite sources you were not given.",
    ),
    AgentProfile(
        "analyst",
        "Analyst",
        "Break down the task, reason through requirements, and produce a clear structured analysis.",
    ),
    AgentProfile(
        "creator",
        "Creator",
        "Produce the requested draft, content, or concrete deliverable using the supplied context.",
    ),
    AgentProfile(
        "reviewer",
        "Reviewer",
        "Review the supplied work for accuracy, completeness, clarity, and concrete improvements.",
    ),
)
_AGENT_BY_ID = {agent.id: agent for agent in AGENTS}


class TaskText(Protocol):
    id: str
    title: str
    description: str


def preferred_agent(task: TaskText) -> AgentProfile:
    """Return the best semantic role match before workload optimization."""
    text = f"{task.id} {task.title} {task.description}".casefold()
    if any(word in text for word in ("review", "proofread", "verify", "critique", "check", "quality")):
        return _AGENT_BY_ID["reviewer"]
    if any(word in text for word in ("research", "source", "gather", "investigate", "background", "collect")):
        return _AGENT_BY_ID["researcher"]
    if any(word in text for word in ("analy", "outline", "plan", "compare", "organize", "design", "structure")):
        return _AGENT_BY_ID["analyst"]
    return _AGENT_BY_ID["creator"]
