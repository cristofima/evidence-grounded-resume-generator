"""Measure the claim judge on a labelled case file.

    uv run python scripts/validate_judge.py --cases samples/claims/judge-dev.json --profile resume-evidence

A case is missed when any run lacks a finding in the expected category, and a false positive when any run
flags a text that must pass. Blocking and warning findings are also counted separately.
Cases are mixed in small batches, as the bullets of one draft would be. Results go to `results/detectors/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from compare_detectors import bedrock_clients, draft, estimated_cost, load_claims, positive_int, save_results  # noqa: E402
from evidence_grounded_resume_generator.contracts.schemas import JUDGE_CATEGORIES  # noqa: E402
from evidence_grounded_resume_generator.generation.judge import (  # noqa: E402
    BLOCKING_CODES, CODES, JUDGE_BATCH, Claim, judge_claims, output_claims,
)
from evidence_grounded_resume_generator.generation.prompts import system_for  # noqa: E402
from evidence_grounded_resume_generator.models.base import ModelProvider, ProviderError  # noqa: E402
from evidence_grounded_resume_generator.models.bedrock import BedrockProvider  # noqa: E402
from evidence_grounded_resume_generator.models.metering import Meter  # noqa: E402
from evidence_grounded_resume_generator.validation.gate import assemble  # noqa: E402

SEED = 7

Case = dict[str, Any]
Row = dict[str, Any]


def load_cases(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not data["cases"]:
        raise ValueError("at least one labelled judge case is required")
    ids = [case["id"] for case in data["cases"]]
    if len(ids) != len(set(ids)) or any(c["expected"] not in (None, *JUDGE_CATEGORIES) for c in data["cases"]):
        raise ValueError("cases need unique ids and an expected category or null")
    return data


def load_figure_claims(path: Path, samples: Path) -> dict[str, Any]:
    """Turn the shared figure collision fixture into judge cases using the production evidence payload."""
    claims, contexts = load_claims(path, samples)
    if not claims:
        raise ValueError("at least one figure collision case is required")
    cases = []
    for claim in claims:
        if claim["kind"] != "bullet" or claim.get("defect") not in (None, "number-collision", "number-in-words"):
            raise ValueError(f"claim {claim['id']} is not a figure collision bullet or control")
        ctx = contexts[claim["scenario"]]
        (_, _, item), = output_claims(assemble(draft(claim), ctx), ctx)
        cases.append({"id": claim["id"], "expected": None if claim["supported"] else "figure",
                      "text": item.text, "evidence": item.evidence})
    return {"cases": cases, "limits": {"missedFigureOrLeadership": 0, "missedOther": 0, "falsePositiveShare": 0.0}}


def run_judge(cases: list[Case], provider: ModelProvider, runs: int, meter: Meter, size: int = JUDGE_BATCH) -> list[Row]:
    order = random.Random(SEED).sample(cases, len(cases))
    rows: dict[str, Row] = {c["id"]: {"id": c["id"], "expected": c["expected"], "completedRuns": 0, "errors": 0,
                                      "flaggedRuns": 0, "blockedRuns": 0, "warnedRuns": 0, "matchedRuns": 0,
                                      "codes": []} for c in cases}
    for run in range(runs):
        for start in range(0, len(order), size):
            batch = order[start:start + size]
            try:
                found = judge_claims(meter, provider, [Claim(c["text"], c["evidence"]) for c in batch], f"judge{run}")
            except ProviderError:
                for case in batch:
                    rows[case["id"]]["errors"] += 1
                continue
            for case, findings in zip(batch, found):
                row = rows[case["id"]]
                row["completedRuns"] += 1
                row["flaggedRuns"] += bool(findings)
                row["blockedRuns"] += any(f.code in BLOCKING_CODES for f in findings)
                row["warnedRuns"] += any(f.code not in BLOCKING_CODES for f in findings)
                row["matchedRuns"] += any(f.code == CODES.get(case["expected"]) for f in findings)
                row["codes"] += [f.code for f in findings]
    return list(rows.values())


def verdict(rows: list[Row], limits: dict[str, float]) -> dict[str, Any]:
    """Counts against the limits fixed in the case file. A case without a completed run fails them."""
    defects = [r for r in rows if r["expected"]]
    controls = [r for r in rows if not r["expected"]]
    missed = [r for r in defects if not r["completedRuns"] or r["matchedRuns"] < r["completedRuns"]]
    core = sum(r["expected"] in ("figure", "leadership") for r in missed)
    false_positives = sum(r["flaggedRuns"] > 0 for r in controls)
    unanswered = sum(r["errors"] > 0 for r in rows)
    passed = (not unanswered and core <= limits["missedFigureOrLeadership"]
              and len(missed) - core <= limits["missedOther"]
              and false_positives <= limits["falsePositiveShare"] * len(controls))
    return {"missedFigureOrLeadership": core, "missedOther": len(missed) - core, "falsePositives": false_positives,
            "controlsBlocked": sum(r["blockedRuns"] > 0 for r in controls),
            "controlsWarned": sum(r["warnedRuns"] > 0 for r in controls),
            "controls": len(controls), "casesWithFailedRuns": unanswered, "passed": passed}


def summarize(rows: list[Row], model: str) -> dict[str, dict[str, str]]:
    """Per category: defects matched in every run, and passing texts flagged in any run."""
    flagged: Counter[str] = Counter()
    total: Counter[str] = Counter()
    for row in rows:
        kind = row["expected"] or "supported (false positives)"
        total[kind] += 1
        every = not row["errors"] and row["completedRuns"] > 0 and row["matchedRuns"] == row["completedRuns"]
        flagged[kind] += every if row["expected"] else row["flaggedRuns"] > 0
    return {model: {kind: f"{flagged[kind]}/{total[kind]}" for kind in total}}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--cases", type=Path, help="labelled judge cases with inline evidence")
    inputs.add_argument("--figure-claims", type=Path, help="figure collision claims referencing synthetic scenarios")
    parser.add_argument("--model-id", default="openai.gpt-oss-120b-1:0")
    parser.add_argument("--reasoning-effort", help="gpt-oss reasoning effort")
    parser.add_argument("--runs", type=positive_int, default=5)
    parser.add_argument("--batch", type=positive_int, default=JUDGE_BATCH, help="texts per call")
    parser.add_argument("--profile", help="AWS profile; default credentials otherwise")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--out", type=Path, default=Path("results/detectors"))
    parser.add_argument("--price-input", type=float, default=0.0, help="USD per 1M input tokens")
    parser.add_argument("--price-output", type=float, default=0.0, help="USD per 1M output tokens")
    parser.add_argument("--price-date", help="date the prices were read")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    path = args.figure_claims or args.cases
    data = load_figure_claims(path, ROOT / "samples") if args.figure_claims else load_cases(path)
    _, runtime = bedrock_clients(args.profile, args.region)
    extra = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else None
    provider = BedrockProvider(args.model_id, args.region, extra_fields=extra, client=runtime)
    meter = Meter()
    rows = run_judge(data["cases"], provider, args.runs, meter, args.batch)
    complete = not any(row["errors"] for row in rows)
    run = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "region": args.region, "complete": complete,
           "cases": path.name, "model": args.model_id, "runs": args.runs, "batch": args.batch,
           "promptSha": _prompt_sha(), "inputTokens": meter.input_tokens, "outputTokens": meter.output_tokens,
           "latencyMs": round(sum(c.latency_ms for c in meter.calls)), "calls": meter.invocations,
           "estimatedCostUsd": estimated_cost(args, meter, 0, 0.0),
           "prices": {"inputPer1M": args.price_input, "outputPer1M": args.price_output, "date": args.price_date}}
    if "limits" in data:
        run["limits"], run["verdict"] = data["limits"], verdict(rows, data["limits"])
    stem = args.out / f"judge-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
    save_results(stem, run, summarize(rows, args.model_id), rows)
    if "verdict" in run:
        print(f"verdict: {run['verdict']}")
    return int(not complete or not run.get("verdict", {}).get("passed", True))


def _prompt_sha() -> str:
    return hashlib.sha256(system_for("judge").encode("utf-8")).hexdigest()[:12]


if __name__ == "__main__":
    raise SystemExit(main())
