"""Replay the current validator over saved evaluation outputs, with no model calls.

    python scripts/revalidate.py results/kept-merged.json
    python scripts/revalidate.py results/gate2-workflow/20261212-134500.json --samples samples

Needs a result file made with `evaluate --keep-outputs`. Run this before shipping any validator change: it shows how
many real outputs the new rule would have rejected and which ones, so false positives are found before they block
legitimate CVs (a first version of the unsupported-skill rule flagged 33 of 80 live outputs, mostly wrongly).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evidence_grounded_resume_generator.evaluation.matrix import build_scenario_context, load_scenario  # noqa: E402
from evidence_grounded_resume_generator.evidence.triage import Triage  # noqa: E402
from evidence_grounded_resume_generator.validation.gate import validate_output  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--samples", type=Path, default=Path("samples"))
    args = parser.parse_args()

    data = json.loads(args.results.read_text(encoding="utf-8"))
    violations: Counter[tuple[str, str]] = Counter()
    first_violations: Counter[tuple[str, str]] = Counter()
    warnings: Counter[tuple[str, str]] = Counter()
    flagged: list[str] = []
    checked = skipped = first_checked = 0
    for record in data["records"]:
        if record["status"] != "ok" or not record.get("output"):
            continue
        if not record.get("triage"):
            skipped += 1
            continue
        checked += 1
        scenario = record["scenario"]
        ctx = build_scenario_context(args.samples / f"{scenario}.activity.json",
                                     load_scenario(args.samples / f"{scenario}.scenario.json"))
        ctx = ctx.with_triage(Triage.from_dict(record["triage"]))
        report = validate_output(record["output"], ctx)
        for issue in report.violations:
            violations[(record["strategy"], issue.code)] += 1
            flagged.append(f"{record['strategy']} {scenario} run {record['run']}: {issue}")
        for issue in report.warnings:
            warnings[(record["strategy"], issue.code)] += 1
        if record.get("firstDraft"):
            first_checked += 1
            for issue in validate_output(record["firstDraft"], ctx).violations:
                first_violations[(record["strategy"], issue.code)] += 1
    print(f"replayed {checked} outputs" + (f"; skipped {skipped} without a saved triage (older result file)" if skipped else ""))
    print("violations:", dict(violations) or "none")
    print("warnings:", dict(warnings) or "none")
    if first_checked:
        print(f"first drafts replayed: {first_checked}; first-pass violations:", dict(first_violations) or "none")
    print(*flagged, sep="\n")
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
