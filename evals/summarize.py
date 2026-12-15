"""Score every saved eval output, whichever model or day produced it.

    python -m evals.summarize

Free-tier quotas allow only a few cases per model per day, so the eval can be run in parts
(--only ...). Each finished case is saved under evals/outputs/<model>/. This script takes the
newest saved result for each case and reports the scores, so partial runs add up to one result.
"""

import json
from collections import defaultdict
from pathlib import Path

from app.schema import TriageResult
from evals.run_eval import CHECKS, HERE, score_case


def main():
    cases = {c["id"]: c for c in json.loads((HERE / "cases.json").read_text(encoding="utf-8"))}
    latest = {}
    for f in (HERE / "outputs").glob("*/*.json"):
        case_id = f.stem.split("__")[0]
        if case_id in cases and (case_id not in latest or f.stat().st_mtime > latest[case_id][0].stat().st_mtime):
            latest[case_id] = (f, f.parent.name)

    per_check = defaultdict(list)
    lines = []
    for case_id in sorted(cases):
        if case_id not in latest:
            lines.append(f"{case_id}: not run yet")
            continue
        f, model = latest[case_id]
        result = TriageResult.model_validate_json(f.read_text(encoding="utf-8"))
        scores = score_case(cases[case_id], result)
        for k, ok in scores.items():
            per_check[k].append(ok)
        misses = [k for k, ok in scores.items() if not ok]
        t = result.triage
        lines.append(f"{case_id}: {'OK  ' if not misses else 'MISS'} {t.category:14} {t.priority} "
                     f"{t.assigned_team:30} [{model}]{'  missed: ' + ','.join(misses) if misses else ''}")

    print("\n".join(lines))
    done = len(latest)
    all_ok = sum(all(score_case(cases[c], TriageResult.model_validate_json(latest[c][0].read_text(encoding="utf-8"))).values())
                 for c in latest)
    checks = [ok for v in per_check.values() for ok in v]
    print(f"\nCases run: {done}/{len(cases)}")
    if checks:
        print(f"Cases fully correct: {all_ok}/{done}")
        print(f"Checks passed: {100 * sum(checks) / len(checks):.0f}% ({sum(checks)}/{len(checks)})")
        print("; ".join(f"{k} {100 * sum(v) / len(v):.0f}%" for k in CHECKS if (v := per_check[k])))


if __name__ == "__main__":
    main()
