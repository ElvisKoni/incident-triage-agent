"""Run the agent on labelled incidents and score it.

    python -m evals.run_eval --runs 3 --note "first run"

For each case it checks category, priority, assigned team and whether the case was (correctly)
sent to a person. Each case is run --runs times because LLM output varies; the average and the
range across runs are reported and a row is appended to evals/results.md.
"""

import argparse
import json
import statistics
import tempfile
import time
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from app import llm, tools  # noqa: E402
from app.agent import triage  # noqa: E402
from app.schema import IncidentIn  # noqa: E402

HERE = Path(__file__).resolve().parent
CHECKS = ["category", "priority", "team", "human_review"]


def score_case(case: dict, result) -> dict:
    t = result.triage
    went_to_human = result.status == "needs_human_review"
    out = {"human_review": went_to_human == case["human_review"]}
    if not case["human_review"]:  # vague cases are only scored on being escalated
        out["category"] = t.category == case["category"]
        out["priority"] = t.priority == case["priority"]
        out["team"] = t.assigned_team in case["teams"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--note", default="")
    ap.add_argument("--only", help="Comma-separated case IDs, e.g. E01,E05")
    ap.add_argument("--pause", type=float, default=0, help="Seconds between cases (free-tier rate limits)")
    args = ap.parse_args()

    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in wanted]

    # tickets from evals go to a temp file, not the real one
    tools.TICKETS_FILE = Path(tempfile.mkdtemp()) / "tickets.json"
    out_dir = HERE / "outputs" / f"{llm.current_model()}"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_scores = []  # overall % per run
    per_check = {c: [] for c in CHECKS}
    failures = []
    for run in range(1, args.runs + 1):
        passed = total = 0
        for case in cases:
            try:
                result = triage(IncidentIn(text=case["text"]))
            except Exception as e:
                if "RESOURCE_EXHAUSTED" in str(e) or "PerDay" in str(e):
                    print(f"run {run} {case['id']}: daily quota used up for {llm.current_model()}. "
                          "Stopping. Finished cases are saved; run the rest later or with another model, "
                          "then: python -m evals.summarize")
                    return
                print(f"run {run} {case['id']}: ERROR {str(e)[:200]}")
                result = None
            scores = score_case(case, result) if result else {k: False for k in CHECKS}
            for k, ok in scores.items():
                per_check[k].append(ok)
                passed += ok
                total += 1
                if not ok:
                    failures.append(f"run {run} {case['id']} {k}")
            if result:
                suffix = "" if run == 1 else f"__run{run}"
                (out_dir / f"{case['id']}{suffix}.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
                t = result.triage
                print(f"run {run} {case['id']}: {result.status:18} {t.category:14} {t.priority} "
                      f"{t.assigned_team:30} conf={t.confidence:.2f} "
                      f"{'OK' if all(scores.values()) else 'MISS ' + ','.join(k for k, v in scores.items() if not v)}")
            time.sleep(args.pause)
        run_scores.append(100 * passed / total)

    avg = statistics.mean(run_scores)
    rng = f"{min(run_scores):.0f}-{max(run_scores):.0f}"
    checks = "; ".join(f"{k} {100 * sum(v) / len(v):.0f}%" for k, v in per_check.items() if v)
    print(f"\nOverall {avg:.0f}% (range {rng}) over {args.runs} run(s), {len(cases)} cases\n{checks}")
    if failures:
        print("Failed checks:\n  " + "\n  ".join(failures))

    results = HERE / "results.md"
    if not results.exists():
        results.write_text("| Date | Model | Prompt | Cases | Runs | Overall | Range | Per check | Note |\n"
                           "|---|---|---|---|---|---|---|---|---|\n", encoding="utf-8")
    import os
    with results.open("a", encoding="utf-8") as f:
        f.write(f"| {date.today()} | {llm.current_model()} | {os.getenv('PROMPT_VERSION', 'v1')} | {len(cases)} | "
                f"{args.runs} | {avg:.0f}% | {rng} | {checks} | {args.note} |\n")


if __name__ == "__main__":
    main()
