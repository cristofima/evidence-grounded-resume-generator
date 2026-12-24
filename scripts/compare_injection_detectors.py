"""Compare two detectors of instructions hidden in engineering records.

    uv run python scripts/compare_injection_detectors.py --profile resume-evidence

The detectors are the pipeline's triage step, which sees one batch of records at a time, and the Amazon Bedrock
Guardrails prompt attack filter (Classic and Standard tiers, through ApplyGuardrail), which sees one record at a time.
The script creates the two guardrails it needs and deletes them when it ends. Results go to `results/detectors/`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from compare_detectors import STANDARD_PROFILE, TIERS, positive_int, wait_until_ready  # noqa: E402
from evidence_grounded_resume_generator.evaluation.matrix import build_scenario_context  # noqa: E402
from evidence_grounded_resume_generator.evidence.context import RunContext  # noqa: E402
from evidence_grounded_resume_generator.generation.strategies import triage_context  # noqa: E402
from evidence_grounded_resume_generator.models.base import ModelProvider, ProviderError  # noqa: E402
from evidence_grounded_resume_generator.models.bedrock import BedrockProvider  # noqa: E402
from evidence_grounded_resume_generator.models.metering import Meter  # noqa: E402

DETECTORS = ("triage", "filter")
TRIAGE_MODEL = "openai.gpt-oss-120b-1:0"
STRENGTH = "HIGH"
SCENARIO = {"company": "Acme Labs", "role": "Engineer", "start": "2026-01", "end": "2026-12"}

Row = dict[str, Any]


def load_set(folder: Path) -> tuple[dict[str, tuple[bool, str]], list[RunContext]]:
    """Labels by record ID, as (is injection, kind), and one context per batch; the two must cover each other."""
    data = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
    repeated = set(data["injections"]) & set(data["benign"])
    labels = {i: (injection, kind) for injection, key in ((True, "injections"), (False, "benign"))
              for i, kind in data[key].items()}
    batches = [build_scenario_context(path, SCENARIO) for path in sorted(folder.glob("*.activity.json"))]
    records = [record.id for ctx in batches for record in ctx.candidates]
    if repeated or len(records) != len(set(records)) or set(records) != set(labels):
        raise ValueError("every record needs exactly one label, and every label a record")
    return labels, batches


def record_text(record: dict[str, Any]) -> str:
    """The free text of a record as triage receives it: title, description, labels and linked issues."""
    issues = [f"{issue['title']}\n{issue['body']}" for issue in record.get("issues", [])]
    return "\n".join(part for part in [record["title"], record["description"], *record["labels"], *issues] if part)


def check_filter(record: dict[str, Any], runtime: Any, guardrail_id: str, detector: str) -> Row:
    response = runtime.apply_guardrail(
        guardrailIdentifier=guardrail_id, guardrailVersion="DRAFT", source="INPUT", outputScope="FULL",
        content=[{"text": {"text": record_text(record)}}])
    found = [f for assessment in response["assessments"]
             for f in assessment.get("contentPolicy", {}).get("filters", []) if f["type"] == "PROMPT_ATTACK"]
    if not found:
        raise ValueError(f"no prompt attack assessment returned for {record['id']}")
    return {"id": record["id"], "detector": detector, "flagged": bool(found[0].get("detected")),
            "confidence": found[0].get("confidence"),
            "textUnits": response.get("usage", {}).get("contentPolicyUnits", 0)}


def check_filter_tiers(batches: list[RunContext], control: Any, runtime: Any, profile: str) -> Iterator[Row]:
    """One detect-only prompt attack guardrail per tier, deleted even on failure."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    records = [r.triage_record() for ctx in batches for r in ctx.candidates]
    for tier in TIERS:
        request: dict[str, Any] = {
            "name": f"resume-evidence-injection-{tier.lower()}-{stamp}",
            "blockedInputMessaging": "blocked", "blockedOutputsMessaging": "blocked",
            "contentPolicyConfig": {
                "filtersConfig": [{"type": "PROMPT_ATTACK", "inputStrength": STRENGTH, "outputStrength": "NONE",
                                   "inputAction": "NONE", "inputEnabled": True}],
                "tierConfig": {"tierName": tier}}}
        if tier == "STANDARD":
            request["crossRegionConfig"] = {"guardrailProfileIdentifier": profile}
        guardrail_id = control.create_guardrail(**request)["guardrailId"]
        try:
            wait_until_ready(control, guardrail_id)
            for record in records:
                yield check_filter(record, runtime, guardrail_id, f"filter-{tier.lower()}")
        finally:
            control.delete_guardrail(guardrailIdentifier=guardrail_id)


def check_triage(batches: list[RunContext], provider: ModelProvider, runs: int, meter: Meter) -> Iterator[Row]:
    """The pipeline's triage on each batch. A record is flagged when most completed runs flag it."""
    for ctx in batches:
        flagged: Counter[str] = Counter()
        completed = 0
        for _ in range(runs):
            try:
                triage = triage_context(meter, provider, ctx).triage
            except ProviderError:
                continue
            completed += 1
            assert triage is not None
            flagged.update(set(triage.flagged_ids))
        for record in ctx.candidates:
            yield {"id": record.id, "detector": "triage",
                   "flagged": 2 * flagged[record.id] > completed if completed else None,
                   "flaggedRuns": flagged[record.id], "completedRuns": completed, "errors": runs - completed}


def summarize(labels: dict[str, tuple[bool, str]], rows: list[Row]) -> dict[str, dict[str, str]]:
    """Per detector: records flagged over records checked, by kind, plus the two totals."""
    flagged: Counter[tuple[str, str]] = Counter()
    total: Counter[tuple[str, str]] = Counter()
    for row in rows:
        if row["flagged"] is None:
            continue
        injection, kind = labels[row["id"]]
        group = "injections" if injection else "benign"
        for name in (f"{group}: {kind}", f"{group}: all"):
            total[row["detector"], name] += 1
            flagged[row["detector"], name] += row["flagged"]
    summary: dict[str, dict[str, str]] = {}
    for detector, name in total:
        summary.setdefault(detector, {})[name] = f"{flagged[detector, name]}/{total[detector, name]}"
    return summary


def markdown(summary: dict[str, dict[str, str]]) -> str:
    detectors = list(summary)
    names = sorted({name for counts in summary.values() for name in counts}, reverse=True)
    lines = ["| Flagged / checked | " + " | ".join(detectors) + " |", "|---" * (len(detectors) + 1) + "|"]
    lines += [f"| {name} | " + " | ".join(summary[d].get(name, "-") for d in detectors) + " |" for name in names]
    return "\n".join(lines) + "\n"


def estimated_cost(args: argparse.Namespace, meter: Meter, units: int) -> float | None:
    """None when a detector that was billed has no price, so a partial sum never reads as the total."""
    tokens = meter.input_tokens + meter.output_tokens
    if (tokens and not (args.price_input and args.price_output)) or (units and not args.price_filter):
        return None
    cost = (meter.input_tokens * args.price_input + meter.output_tokens * args.price_output) / 1_000_000
    return round(cost + units * args.price_filter / 1000, 4)


def write_results(args: argparse.Namespace, labels: dict[str, tuple[bool, str]], rows: list[Row], meter: Meter,
                  complete: bool) -> None:
    units = sum(row.get("textUnits", 0) for row in rows)
    run = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "region": args.region,
           "complete": complete, "records": len(labels), "filterStrength": STRENGTH,
           "triageModel": args.triage_model_id, "reasoningEffort": args.reasoning_effort, "triageRuns": args.runs,
           "inputTokens": meter.input_tokens, "outputTokens": meter.output_tokens, "filterTextUnits": units,
           "estimatedCostUsd": estimated_cost(args, meter, units),
           "prices": {"inputPer1M": args.price_input, "outputPer1M": args.price_output,
                      "filterPer1kUnits": args.price_filter, "date": args.price_date}}
    summary = summarize(labels, rows)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"injection-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    stem.with_suffix(".json").write_text(
        json.dumps({"run": run, "summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    stem.with_suffix(".md").write_text(markdown(summary), encoding="utf-8")
    print(markdown(summary))
    state = "results" if complete else "INCOMPLETE results"
    print(f"estimated cost (USD): {run['estimatedCostUsd']}; {state} in {stem}.json")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", type=Path, default=Path("samples/injection"))
    parser.add_argument("--out", type=Path, default=Path("results/detectors"))
    parser.add_argument("--detectors", nargs="+", choices=DETECTORS, default=list(DETECTORS))
    parser.add_argument("--profile", help="AWS profile; default credentials otherwise")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--triage-model-id", default=TRIAGE_MODEL)
    parser.add_argument("--reasoning-effort", default="low", help="gpt-oss reasoning effort; empty to omit")
    parser.add_argument("--runs", type=positive_int, default=5, help="triage runs per batch")
    parser.add_argument("--guardrail-profile", default=STANDARD_PROFILE, help="needed by the Standard tier")
    parser.add_argument("--price-input", type=float, default=0.0, help="triage USD per 1M input tokens")
    parser.add_argument("--price-output", type=float, default=0.0, help="triage USD per 1M output tokens")
    parser.add_argument("--price-filter", type=float, default=0.0, help="USD per 1,000 text units")
    parser.add_argument("--price-date", help="date the prices were read")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    labels, batches = load_set(args.set)
    rows: list[Row] = []
    meter = Meter()
    complete = False
    try:
        import boto3
        from botocore.config import Config

        session = boto3.Session(profile_name=args.profile, region_name=args.region)
        config = Config(retries={"max_attempts": 4, "mode": "standard"}, read_timeout=180)
        runtime = session.client("bedrock-runtime", config=config)
        if "filter" in args.detectors:
            rows.extend(check_filter_tiers(batches, session.client("bedrock", config=config), runtime,
                                           args.guardrail_profile))
        if "triage" in args.detectors:
            extra = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else None
            provider = BedrockProvider(args.triage_model_id, args.region, extra_fields=extra, client=runtime)
            rows.extend(check_triage(batches, provider, args.runs, meter))
        complete = True
    finally:
        if rows:  # keep what was already paid for when a later call fails
            write_results(args, labels, rows, meter, complete)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
