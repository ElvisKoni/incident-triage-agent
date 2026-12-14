"""The triage agent: a tool-calling loop around an LLM.

The model investigates with read-only tools (past incidents, logs, service owners), then must call
`submit_triage` with a decision that matches the Triage schema. The agent, not the model, decides
what happens next: a confident decision becomes a ticket, a low-confidence one goes to a person.
"""

import os
from pathlib import Path

from pydantic import ValidationError

from . import llm
from .schema import IncidentIn, Triage, TriageResult
from .tools import SERVICES, TOOLS, create_ticket, run_tool

ROOT = Path(__file__).resolve().parent.parent
SUBMIT = "submit_triage"
MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "8"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.6"))


def load_prompt(version: str | None = None) -> str:
    version = version or os.getenv("PROMPT_VERSION", "v1")
    return (ROOT / "prompts" / f"{version}.md").read_text(encoding="utf-8")


def tool_declarations() -> list[dict]:
    decls = [{"name": n, "description": d, "parameters": p} for n, (_, d, p) in TOOLS.items()]
    schema = Triage.model_json_schema()
    schema.pop("title", None)
    decls.append({
        "name": SUBMIT,
        "description": "Submit the final triage decision. Call this exactly once, at the end.",
        "parameters": schema,
    })
    return decls


def _fallback(reason: str) -> Triage:
    return Triage(
        service="unknown", category="Application", priority="P3", assigned_team="Service Desk",
        likely_root_cause=f"Not determined: {reason}",
        next_steps=["Service desk to review the report manually and contact the reporter."],
        confidence=0.0,
    )


def triage(incident: IncidentIn, conversation=None) -> TriageResult:
    """Run the agent on one incident. `conversation` can be injected for tests."""
    conv = conversation or llm.new_conversation(load_prompt(), tool_declarations(), incident.text)
    steps: list[str] = []
    decision: Triage | None = None

    for _ in range(MAX_STEPS):
        turn = conv.next()
        if not turn.calls:
            steps.append("model answered in text; asked it to use submit_triage")
            conv.add_user_text(f"Use the tools, then call {SUBMIT}. Do not answer in plain text.")
            continue

        results = []
        for call in turn.calls:
            if call.name == SUBMIT:
                try:
                    decision = Triage.model_validate(call.args)
                    steps.append(SUBMIT)
                    results.append((call, {"status": "received"}))
                except ValidationError as e:
                    steps.append(f"{SUBMIT} rejected: invalid fields")
                    results.append((call, {"error": "Invalid triage, fix these fields and call again.",
                                           "details": e.errors(include_url=False, include_context=False)}))
            else:
                result = run_tool(call.name, call.args)
                steps.append(f"{call.name}({_short(call.args)})")
                results.append((call, result))
        if decision:
            break
        conv.add_results(results)

    if decision is None:
        decision = _fallback(f"agent did not submit a valid triage within {MAX_STEPS} steps")

    needs_review = (
        decision.confidence < CONFIDENCE_THRESHOLD
        or decision.service not in SERVICES
    )
    if needs_review:
        return TriageResult(triage=decision, status="needs_human_review", steps=steps)

    ticket_id = create_ticket(decision.model_dump(), incident.text, incident.reporter)
    steps.append(f"create_ticket -> {ticket_id}")
    return TriageResult(triage=decision, status="ticket_created", ticket_id=ticket_id, steps=steps)


def _short(args: dict) -> str:
    return ", ".join(f"{k}={str(v)[:40]!r}" for k, v in (args or {}).items())
