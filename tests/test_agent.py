import json

import pytest
from fastapi.testclient import TestClient

from app import agent, tools
from app.llm import Turn
from app.schema import IncidentIn

from .fakes import GOOD_TRIAGE, FakeConversation, call


@pytest.fixture(autouse=True)
def temp_tickets(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "TICKETS_FILE", tmp_path / "tickets.json")


INCIDENT = IncidentIn(text="Since 10:05 no branch gets a credit decision, all loans stay Pending decision.")


# ---------- tools ----------
def test_rag_finds_the_similar_past_incident():
    hits = tools.search_past_incidents("loan applications stuck pending decision no credit decision")
    assert hits[0]["id"] == "INC-1001"


def test_search_logs_filters_by_service_and_keyword():
    lines = tools.search_logs(service="credit-scoring-api", keyword="certificate")
    assert lines and all(line["service"] == "credit-scoring-api" for line in lines)
    assert any("expired" in line["message"] for line in lines)


def test_unknown_service_returns_the_known_list():
    info = tools.get_service_info("does-not-exist")
    assert "error" in info and "loan-origination" in info["known_services"]


def test_bad_tool_arguments_become_an_error_not_a_crash():
    assert "error" in tools.run_tool("search_logs", {"nonsense": 1})


# ---------- agent loop ----------
def test_confident_triage_creates_a_ticket():
    conv = FakeConversation([
        Turn(calls=[call("search_past_incidents", query="pending decision")]),
        Turn(calls=[call("search_logs", service="credit-scoring-api", level="ERROR")]),
        Turn(calls=[call("submit_triage", **GOOD_TRIAGE)]),
    ])
    result = agent.triage(INCIDENT, conversation=conv)
    assert result.status == "ticket_created"
    assert result.ticket_id == "OPS-0001"
    assert result.steps[0].startswith("search_past_incidents")
    saved = json.loads(tools.TICKETS_FILE.read_text())
    assert saved[0]["assigned_team"] == "Decisioning Team"
    # tool results were sent back to the model
    assert conv.results[0][0][1][0]["id"] == "INC-1001"


def test_low_confidence_goes_to_a_person_and_creates_no_ticket():
    vague = {**GOOD_TRIAGE, "service": "unknown", "confidence": 0.3,
             "clarifying_question": "Which application are you using?"}
    conv = FakeConversation([Turn(calls=[call("submit_triage", **vague)])])
    result = agent.triage(IncidentIn(text="nothing works properly"), conversation=conv)
    assert result.status == "needs_human_review"
    assert result.ticket_id is None
    assert not tools.TICKETS_FILE.exists()


def test_invalid_triage_is_sent_back_for_correction():
    bad = {**GOOD_TRIAGE, "priority": "URGENT"}
    conv = FakeConversation([
        Turn(calls=[call("submit_triage", **bad)]),
        Turn(calls=[call("submit_triage", **GOOD_TRIAGE)]),
    ])
    result = agent.triage(INCIDENT, conversation=conv)
    assert result.status == "ticket_created"
    assert "error" in conv.results[0][0][1]


def test_text_answer_is_nudged_back_to_tools():
    conv = FakeConversation([Turn(text="It is probably the network."), Turn(calls=[call("submit_triage", **GOOD_TRIAGE)])])
    result = agent.triage(INCIDENT, conversation=conv)
    assert result.status == "ticket_created"
    assert conv.user_texts


def test_agent_that_never_submits_falls_back_to_human_review(monkeypatch):
    monkeypatch.setattr(agent, "MAX_STEPS", 3)
    conv = FakeConversation([Turn(calls=[call("list_services")])] * 3)
    result = agent.triage(INCIDENT, conversation=conv)
    assert result.status == "needs_human_review"
    assert result.triage.confidence == 0


def test_submit_tool_schema_is_declared():
    names = [d["name"] for d in agent.tool_declarations()]
    assert names[-1] == "submit_triage" and "search_logs" in names


# ---------- API ----------
def test_api_triage_endpoint(monkeypatch):
    from app import api

    def fake_triage(incident):
        return agent.triage(incident, conversation=FakeConversation([Turn(calls=[call("submit_triage", **GOOD_TRIAGE)])]))

    monkeypatch.setattr(api, "triage", fake_triage)
    client = TestClient(api.app)
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/triage", json={"text": INCIDENT.text, "reporter": "branch@democorp.example"})
    assert r.status_code == 200 and r.json()["status"] == "ticket_created"
    assert client.get("/tickets").json()[0]["reporter"] == "branch@democorp.example"


def test_numbers_sent_as_strings_are_accepted():
    assert len(tools.run_tool("search_past_incidents", {"query": "certificate expired", "top_k": "2"})) == 2
    assert isinstance(tools.run_tool("search_logs", {"service": "reporting", "limit": "1"}), list)


def test_ollama_conversation_parses_tool_calls(monkeypatch):
    import httpx

    from app.llm import OllamaConversation

    def handler(request):
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "search_logs", "arguments": {"service": "reporting"}}},
            {"function": {"name": "list_services", "arguments": "{}"}}]}})

    conv = OllamaConversation("sys", agent.tool_declarations(), "incident", "qwen3:8b")
    conv.http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://ollama")
    turn = conv.next()
    assert [c.name for c in turn.calls] == ["search_logs", "list_services"]
    conv.add_results([(turn.calls[0], [])])
    assert conv.messages[-1]["role"] == "tool"
