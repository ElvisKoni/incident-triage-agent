from app.schema import Triage, TriageResult
from evals.run_eval import score_case

from .fakes import GOOD_TRIAGE


def _result(status="ticket_created", **over):
    return TriageResult(triage=Triage(**{**GOOD_TRIAGE, **over}), status=status)


def test_score_all_correct():
    case = {"category": "Integration", "priority": "P1", "teams": ["Decisioning Team"], "human_review": False}
    assert all(score_case(case, _result()).values())


def test_vague_case_only_scored_on_escalation():
    case = {"category": None, "priority": None, "teams": None, "human_review": True}
    assert score_case(case, _result(status="needs_human_review")) == {"human_review": True}
    assert score_case(case, _result()) == {"human_review": False}
