"""Data models shared by the agent, the API and the evaluation."""

from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["Application", "Integration", "Database", "Access", "Infrastructure"]
Priority = Literal["P1", "P2", "P3", "P4"]


class IncidentIn(BaseModel):
    text: str = Field(..., min_length=5, description="The incident as reported by the user.")
    reporter: str | None = Field(None, description="Who reported it, e.g. an email address.")


class Triage(BaseModel):
    """The agent's final answer. Its JSON schema is also the 'submit_triage' tool the model must call."""

    service: str = Field(..., description="Affected service, one of the known service names, or 'unknown'.")
    category: Category
    priority: Priority
    assigned_team: str = Field(..., description="Team that should handle it, taken from get_service_info.")
    likely_root_cause: str = Field(..., description="Most likely cause, based on the evidence found.")
    next_steps: list[str] = Field(..., min_length=1, description="Concrete actions for the assigned team.")
    evidence: list[str] = Field(
        default_factory=list,
        description="Facts that support the decision: log lines, similar past incident IDs.",
    )
    similar_incidents: list[str] = Field(default_factory=list, description="IDs of similar past incidents.")
    confidence: float = Field(..., ge=0, le=1, description="0-1. Below 0.6 means a person should review it.")
    clarifying_question: str | None = Field(
        None, description="Question to ask the reporter when the report is too vague."
    )


class TriageResult(BaseModel):
    """What the API returns: the triage plus what the agent did with it."""

    triage: Triage
    status: Literal["ticket_created", "needs_human_review"]
    ticket_id: str | None = None
    steps: list[str] = Field(default_factory=list, description="Tool calls the agent made, in order.")
