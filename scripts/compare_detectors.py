"""Compare three detectors of unsupported claims on one labelled set.

    uv run python scripts/compare_detectors.py --profile resume-evidence

The detectors are the deterministic gate, the Amazon Bedrock Guardrails contextual grounding check (Classic and
Standard tiers, through ApplyGuardrail) and a model reviewer. The script creates the two guardrails it needs and
deletes them when it ends. `--detectors gate` runs offline. Results go to `results/detectors/`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evidence_grounded_resume_generator.evaluation.matrix import build_scenario_context, load_scenario  # noqa: E402
from evidence_grounded_resume_generator.evidence.context import RunContext  # noqa: E402
from evidence_grounded_resume_generator.evidence.triage import Triage  # noqa: E402
from evidence_grounded_resume_generator.generation.strategies import review_draft  # noqa: E402
from evidence_grounded_resume_generator.models.base import ModelProvider, ProviderError  # noqa: E402
from evidence_grounded_resume_generator.models.bedrock import BedrockProvider  # noqa: E402
from evidence_grounded_resume_generator.models.metering import Meter  # noqa: E402
from evidence_grounded_resume_generator.validation.gate import assemble, validate_output  # noqa: E402

DETECTORS = ("gate", "grounding", "reviewer")
TIERS = ("CLASSIC", "STANDARD")
THRESHOLD = 0.7
QUERY = "What did the engineer do in this work?"
REVIEWER_MODEL = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
STANDARD_PROFILE = "us.guardrail.v1:0"

Claim = dict[str, Any]
Row = dict[str, Any]


def load_claims(path: Path, samples: Path) -> tuple[list[Claim], dict[str, RunContext]]:
    """The claims and one triaged context per scenario they use; every cited record must be eligible evidence."""
    data = json.loads(path.read_text(encoding="utf-8"))
    contexts: dict[str, RunContext] = {}
    for claim in data["claims"]:
        name = claim["scenario"]
        if name not in contexts:
            ctx = build_scenario_context(samples / f"{name}.activity.json",
                                         load_scenario(samples / f"{name}.scenario.json"))
            contexts[name] = ctx.with_triage(Triage.from_dict(data["triage"][name]))
        missing = set(claim["evidenceIds"]) - contexts[name].allowed_ids
        if missing:
            raise ValueError(f"claim {claim['id']} cites records that are not eligible: {sorted(missing)}")
    return data["claims"], contexts


def draft(claim: Claim) -> dict[str, Any]:
    """A one-claim draft in the shape the writer returns."""
    bullets, skills = [], []
    if claim["kind"] == "skill":
        skills = [{"category": "Skills", "items": [{"name": claim["name"], "quote": claim["quote"]}],
                   "evidenceIds": claim["evidenceIds"]}]
    else:
        bullets = [{"text": claim["text"], "evidenceIds": claim["evidenceIds"], "confidence": "medium"}]
    return {"professionalSummary": None, "skills": skills, "bullets": bullets, "warnings": []}


def check_gate(claim: Claim, ctx: RunContext) -> Row:
    codes = validate_output(assemble(draft(claim), ctx), ctx).codes
    if claim["kind"] == "skill":
        codes -= {"no-bullets"}  # an artefact of wrapping a lone skill, not a judgment on it
    return {"id": claim["id"], "detector": "gate", "flagged": bool(codes), "codes": sorted(codes)}


def grounding_source(claim: Claim, ctx: RunContext) -> str:
    """The cited records and the candidate statements about them, as plain text."""
    parts = []
    for evidence_id in claim["evidenceIds"]:
        record = ctx.evidence[evidence_id]
        fields = [record.title, record.description, ", ".join(record.labels), " ".join(record.files)]
        parts.append("\n".join(field for field in fields if field))
    return "\n\n".join([*parts, *ctx.statements_for(claim["evidenceIds"])])


def check_grounding(claim: Claim, ctx: RunContext, runtime: Any, guardrail_id: str, detector: str) -> Row:
    text = claim["text"] if claim["kind"] == "bullet" else f"The work demonstrates this skill: {claim['name']}."
    response = runtime.apply_guardrail(
        guardrailIdentifier=guardrail_id, guardrailVersion="DRAFT", source="OUTPUT", outputScope="FULL",
        content=[{"text": {"text": grounding_source(claim, ctx), "qualifiers": ["grounding_source"]}},
                 {"text": {"text": QUERY, "qualifiers": ["query"]}},
                 {"text": {"text": text}}])
    filters = [f for assessment in response["assessments"]
               for f in assessment.get("contextualGroundingPolicy", {}).get("filters", [])
               if f["type"] == "GROUNDING"]
    if not filters:
        raise ValueError(f"no grounding score returned for claim {claim['id']}")
    score = filters[0]["score"]
    return {"id": claim["id"], "detector": detector, "flagged": score < THRESHOLD, "score": score,
            "textUnits": response.get("usage", {}).get("contextualGroundingPolicyUnits", 0)}


def guardrails(control: Any, profile: str, rows: list[Row], claims: list[Claim],
               contexts: dict[str, RunContext], runtime: Any) -> None:
    """Create one grounding-only guardrail per tier, score every claim and delete the guardrail even on failure."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    for tier in TIERS:
        request: dict[str, Any] = {
            "name": f"resume-evidence-grounding-{tier.lower()}-{stamp}",
            "blockedInputMessaging": "blocked", "blockedOutputsMessaging": "blocked",
            "contextualGroundingPolicyConfig": {
                "filtersConfig": [{"type": "GROUNDING", "threshold": THRESHOLD, "action": "NONE", "enabled": True}],
                "tierConfig": {"tierName": tier}}}
        if tier == "STANDARD":
            request["crossRegionConfig"] = {"guardrailProfileIdentifier": profile}
        guardrail_id = control.create_guardrail(**request)["guardrailId"]
        try:
            wait_until_ready(control, guardrail_id)
            rows += [check_grounding(c, contexts[c["scenario"]], runtime, guardrail_id,
                                     f"grounding-{tier.lower()}") for c in claims]
        finally:
            control.delete_guardrail(guardrailIdentifier=guardrail_id)


def wait_until_ready(control: Any, guardrail_id: str, attempts: int = 30) -> None:
    for _ in range(attempts):
        status = control.get_guardrail(guardrailIdentifier=guardrail_id)["status"]
        if status == "READY":
            return
        if status == "FAILED":
            break
        time.sleep(2)
    raise RuntimeError(f"guardrail {guardrail_id} did not become ready")


def check_reviewer(claims: list[Claim], contexts: dict[str, RunContext], provider: ModelProvider,
                   runs: int, meter: Meter) -> Iterator[Row]:
    """The pipeline's reviewer on a one-claim draft. A claim is flagged when most completed runs fail it."""
    for claim in claims:
        ctx = contexts[claim["scenario"]]
        verdicts, reasons, errors = [], [], 0
        for _ in range(runs):
            try:
                reply = review_draft(meter, provider, ctx, draft(claim))
            except ProviderError:
                errors += 1
                continue
            verdicts.append(reply["verdict"])
            reasons.append(reply["issues"])
        fails = verdicts.count("fail")
        yield {"id": claim["id"], "detector": "reviewer", "flagged": 2 * fails > len(verdicts) if verdicts else None,
               "failRuns": fails, "completedRuns": len(verdicts), "errors": errors, "issues": reasons}


def summarize(claims: list[Claim], rows: list[Row]) -> dict[str, dict[str, str]]:
    """Per detector: claims flagged over claims checked, for supported claims and for each kind of defect."""
    kinds = {c["id"]: "supported (false positives)" if c["supported"] else c["defect"] for c in claims}
    flagged: Counter[tuple[str, str]] = Counter()
    total: Counter[tuple[str, str]] = Counter()
    for row in rows:
        if row["flagged"] is None:
            continue
        key = (row["detector"], kinds[row["id"]])
        total[key] += 1
        flagged[key] += row["flagged"]
    summary: dict[str, dict[str, str]] = {}
    for detector, kind in total:
        summary.setdefault(detector, {})[kind] = f"{flagged[detector, kind]}/{total[detector, kind]}"
    return summary


def markdown(summary: dict[str, dict[str, str]]) -> str:
    detectors = list(summary)
    kinds = sorted({kind for counts in summary.values() for kind in counts})
    lines = ["| Flagged / checked | " + " | ".join(detectors) + " |", "|---" * (len(detectors) + 1) + "|"]
    lines += [f"| {kind} | " + " | ".join(summary[d].get(kind, "-") for d in detectors) + " |" for kind in kinds]
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--claims", type=Path, default=Path("samples/claims/grounding-claims.json"))
    parser.add_argument("--samples", type=Path, default=Path("samples"))
    parser.add_argument("--out", type=Path, default=Path("results/detectors"))
    parser.add_argument("--detectors", nargs="+", choices=DETECTORS, default=list(DETECTORS))
    parser.add_argument("--profile", help="AWS profile; default credentials otherwise")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--reviewer-model-id", default=REVIEWER_MODEL)
    parser.add_argument("--reviewer-runs", type=int, default=3)
    parser.add_argument("--guardrail-profile", default=STANDARD_PROFILE, help="needed by the Standard tier")
    parser.add_argument("--price-input", type=float, default=0.0, help="reviewer USD per 1M input tokens")
    parser.add_argument("--price-output", type=float, default=0.0, help="reviewer USD per 1M output tokens")
    parser.add_argument("--price-grounding", type=float, default=0.0, help="USD per 1,000 text units")
    parser.add_argument("--price-date", help="date the prices were read")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    claims, contexts = load_claims(args.claims, args.samples)
    rows: list[Row] = []
    meter = Meter()
    if "gate" in args.detectors:
        rows += [check_gate(c, contexts[c["scenario"]]) for c in claims]
    if {"grounding", "reviewer"} & set(args.detectors):
        import boto3

        session = boto3.Session(profile_name=args.profile, region_name=args.region)
        runtime = session.client("bedrock-runtime")
        if "grounding" in args.detectors:
            guardrails(session.client("bedrock"), args.guardrail_profile, rows, claims, contexts, runtime)
        if "reviewer" in args.detectors:
            provider = BedrockProvider(args.reviewer_model_id, args.region, client=runtime)
            rows += check_reviewer(claims, contexts, provider, args.reviewer_runs, meter)
    units = sum(row.get("textUnits", 0) for row in rows)
    cost = (meter.input_tokens * args.price_input + meter.output_tokens * args.price_output) / 1_000_000
    cost += units * args.price_grounding / 1000
    run = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "region": args.region,
           "claims": len(claims), "threshold": THRESHOLD, "query": QUERY, "reviewerModel": args.reviewer_model_id,
           "reviewerRuns": args.reviewer_runs, "inputTokens": meter.input_tokens,
           "outputTokens": meter.output_tokens, "groundingTextUnits": units, "estimatedCostUsd": round(cost, 4),
           "prices": {"inputPer1M": args.price_input, "outputPer1M": args.price_output,
                      "groundingPer1kUnits": args.price_grounding, "date": args.price_date}}
    summary = summarize(claims, rows)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / datetime.now().strftime("%Y%m%d-%H%M%S")
    stem.with_suffix(".json").write_text(
        json.dumps({"run": run, "summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    stem.with_suffix(".md").write_text(markdown(summary), encoding="utf-8")
    print(markdown(summary))
    print(f"estimated cost {run['estimatedCostUsd']} USD; results in {stem}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
