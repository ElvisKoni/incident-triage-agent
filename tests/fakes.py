"""A scripted conversation that stands in for the LLM, so the agent loop can be tested offline."""

from app.llm import ToolCall, Turn


class FakeConversation:
    def __init__(self, turns: list[Turn]):
        self.turns = list(turns)
        self.results = []
        self.user_texts = []

    def next(self) -> Turn:
        return self.turns.pop(0) if self.turns else Turn(text="I am done.")

    def add_results(self, results):
        self.results.append(results)

    def add_user_text(self, text):
        self.user_texts.append(text)


def call(name, **args):
    return ToolCall(name=name, args=args, id=name)


GOOD_TRIAGE = {
    "service": "credit-scoring-api",
    "category": "Integration",
    "priority": "P1",
    "assigned_team": "Decisioning Team",
    "likely_root_cause": "Expired TLS certificate on credit-scoring-api.",
    "next_steps": ["Renew the certificate", "Restart the Pega connector", "Resubmit queued applications"],
    "evidence": ["SSL handshake failed ... certificate has expired", "INC-1001"],
    "similar_incidents": ["INC-1001"],
    "confidence": 0.9,
}
