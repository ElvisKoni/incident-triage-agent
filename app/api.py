"""HTTP API for the agent. Run with: uvicorn app.api:app --reload"""

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException  # noqa: E402

from . import llm  # noqa: E402
from .agent import triage  # noqa: E402
from .schema import IncidentIn, TriageResult  # noqa: E402
from .tools import list_tickets  # noqa: E402

app = FastAPI(
    title="IT Incident Triage Agent",
    description="Classifies and prioritises IT incidents, finds the likely root cause and creates a ticket.",
    version="1.0.0",
)


@app.get("/health")
def health():
    return {"status": "ok", "provider": llm.current_provider(), "model": llm.current_model()}


@app.post("/triage", response_model=TriageResult)
def triage_incident(incident: IncidentIn):
    try:
        return triage(incident)
    except Exception as e:  # model/provider errors -> 502, so callers like n8n can retry
        raise HTTPException(status_code=502, detail=f"Agent failed: {type(e).__name__}: {e}") from e


@app.get("/tickets")
def tickets():
    return list_tickets()
