"""Tools the agent can call. All data is fictional and read from app/data/."""

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path(__file__).resolve().parent / "data"
TICKETS_FILE = Path(os.getenv("TICKETS_FILE", DATA / "tickets.json"))

SERVICES: dict = json.loads((DATA / "services.json").read_text(encoding="utf-8"))
PAST_INCIDENTS: list[dict] = json.loads((DATA / "past_incidents.json").read_text(encoding="utf-8"))
LOGS: list[dict] = [json.loads(line) for line in (DATA / "logs.jsonl").read_text(encoding="utf-8").splitlines() if line]


# ---------- retrieval over past incidents (RAG) ----------
def _doc(inc: dict) -> str:
    return " ".join([inc["summary"], inc["symptoms"], inc["service"], inc["root_cause"]])


_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
_matrix = _vectorizer.fit_transform([_doc(i) for i in PAST_INCIDENTS])


def search_past_incidents(query: str, top_k: int = 3) -> list[dict]:
    """Return the past incidents most similar to the query, with their root cause and resolution."""
    top_k = int(top_k)  # models sometimes send numbers as strings
    scores = cosine_similarity(_vectorizer.transform([query]), _matrix)[0]
    ranked = sorted(zip(scores, PAST_INCIDENTS), key=lambda x: x[0], reverse=True)[: max(1, min(top_k, 5))]
    return [
        {
            "id": inc["id"],
            "similarity": round(float(score), 2),
            "service": inc["service"],
            "category": inc["category"],
            "priority": inc["priority"],
            "summary": inc["summary"],
            "root_cause": inc["root_cause"],
            "resolution": inc["resolution"],
        }
        for score, inc in ranked
        if score > 0
    ]


# ---------- logs ----------
def search_logs(service: str | None = None, keyword: str | None = None, level: str | None = None, limit: int = 20) -> list[dict]:
    """Return log lines filtered by service, keyword (case-insensitive) and level (INFO, WARN, ERROR)."""
    limit = int(limit)
    out = []
    for line in LOGS:
        if service and line["service"] != service:
            continue
        if level and line["level"] != level.upper():
            continue
        if keyword and keyword.lower() not in line["message"].lower():
            continue
        out.append(line)
    return out[-max(1, min(limit, 50)):]


# ---------- services and owners ----------
def get_service_info(service: str) -> dict:
    """Return description, owning team, on-call contact and dependencies of a service."""
    if service not in SERVICES:
        return {"error": f"Unknown service '{service}'", "known_services": sorted(SERVICES)}
    return {"service": service, **SERVICES[service]}


def list_services() -> dict:
    """Return all known services with a one-line description."""
    return {name: s["description"] for name, s in SERVICES.items()}


# ---------- tickets (mock Jira) ----------
_lock = threading.Lock()


def create_ticket(triage: dict, incident_text: str, reporter: str | None = None) -> str:
    """Store a ticket in tickets.json and return its ID. Stands in for Jira."""
    with _lock:
        tickets = json.loads(TICKETS_FILE.read_text(encoding="utf-8")) if TICKETS_FILE.exists() else []
        ticket_id = f"OPS-{len(tickets) + 1:04d}"
        tickets.append({
            "id": ticket_id,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "reporter": reporter,
            "incident": incident_text,
            **triage,
        })
        TICKETS_FILE.parent.mkdir(parents=True, exist_ok=True)
        TICKETS_FILE.write_text(json.dumps(tickets, indent=2, ensure_ascii=False), encoding="utf-8")
    return ticket_id


def list_tickets() -> list[dict]:
    return json.loads(TICKETS_FILE.read_text(encoding="utf-8")) if TICKETS_FILE.exists() else []


# ---------- tool declarations for the model ----------
TOOLS = {
    "list_services": (list_services, "List all known services with a short description.", {
        "type": "object", "properties": {}}),
    "search_past_incidents": (search_past_incidents,
        "Search the knowledge base of past incidents for similar cases, with root cause and resolution.", {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Symptoms or error text to search for."},
            "top_k": {"type": "integer", "description": "How many results, 1-5. Default 3."},
        },
        "required": ["query"]}),
    "search_logs": (search_logs,
        "Search today's application logs. Filter by service, a keyword in the message, and/or level.", {
        "type": "object",
        "properties": {
            "service": {"type": "string", "description": "Service name from list_services."},
            "keyword": {"type": "string", "description": "Word or error code to look for, e.g. 'timeout' or 'ORA-'."},
            "level": {"type": "string", "enum": ["INFO", "WARN", "ERROR"]},
            "limit": {"type": "integer", "description": "Max lines, default 20."},
        }}),
    "get_service_info": (get_service_info,
        "Get the owning team, on-call contact and dependencies of a service.", {
        "type": "object",
        "properties": {"service": {"type": "string", "description": "Service name from list_services."}},
        "required": ["service"]}),
}


def run_tool(name: str, args: dict):
    if name not in TOOLS:
        return {"error": f"Unknown tool '{name}'"}
    fn = TOOLS[name][0]
    try:
        return fn(**(args or {}))
    except (TypeError, ValueError) as e:  # wrong or missing arguments from the model
        return {"error": f"Bad arguments for {name}: {e}"}
