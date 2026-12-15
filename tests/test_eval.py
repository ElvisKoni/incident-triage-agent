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


def test_summarize_combines_saved_outputs(tmp_path, monkeypatch, capsys):
    from evals import summarize

    out = tmp_path / "outputs" / "model-a"
    out.mkdir(parents=True)
    (out / "E01.json").write_text(_result().model_dump_json())
    (tmp_path / "cases.json").write_text((summarize.HERE / "cases.json").read_text())
    monkeypatch.setattr(summarize, "HERE", tmp_path)
    summarize.main()
    text = capsys.readouterr().out
    assert "E01: OK" in text and "Cases run: 1/15" in text and "Cases fully correct: 1/1" in text
