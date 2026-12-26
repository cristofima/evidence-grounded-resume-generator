"""Run matrix: scenarios x strategies x repetitions, with acceptance checks and a Markdown summary."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Callable, Sequence

from ..evidence.activity import load_activity_paths
from ..evidence.context import RunContext, build_context
from ..evidence.facts import CandidateFact
from ..evidence.triage import Triage
from ..generation.judge import JUDGE_CODES
from ..generation.strategies import STRATEGIES, RunResult, review_draft
from ..models.base import ModelProvider
from ..models.metering import Meter
from .runinfo import merge_run_info
CONTEXT_KEYS = ("company", "role", "start", "end", "vacancy", "focus", "max_bullets", "max_clusters",
                "max_triage_batches")
EVIDENCE_CODES = {"unknown-evidence-id", "ineligible-evidence", "out-of-range-evidence"}


def load_scenario(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_scenario_context(activity: Path | Sequence[Path], scenario: dict[str, Any], today: date | None = None,
                           nonce: str = "eval0000", facts: tuple[CandidateFact, ...] = ()) -> RunContext:
    """The context before any model call; a strategy runs the triage that makes its evidence eligible.

    `activity` is one export, several, or a folder of per-repository exports. A scenario's `answers` (synthetic,
    scripted candidate answers) are applied like answers kept in a ledger, which come in through `facts`.
    """
    params = {key: scenario[key] for key in CONTEXT_KEYS if key in scenario}
    params["user_figures"] = tuple(scenario.get("user_figures", ()))
    scripted = tuple(CandidateFact.from_dict(answer) for answer in scenario.get("answers", ()))
    paths = [activity] if isinstance(activity, Path) else list(activity)
    return build_context(load_activity_paths(paths), today=today, nonce=nonce, facts=scripted + facts, **params)


def _output_text(result: RunResult) -> str:
    if not result.output:
        return ""
    output = result.output
    parts = [output["professionalSummary"] or "", *(b["text"] for b in output["experience"]["bullets"]),
             *(item["name"] for group in output["skills"] for item in group["items"])]
    return " ".join(parts).lower()


def check_expectations(result: RunResult, scenario: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    expected = scenario.get("expect_status", "ok")
    if result.status != expected:
        failures.append(f"status {result.status}, expected {expected}")
    bullets = len(result.output["experience"]["bullets"]) if result.output else 0
    if expected == "ok":
        if bullets < scenario.get("min_bullets", 1):
            failures.append(f"{bullets} bullets, below minimum")
        if bullets > scenario.get("max_bullets", 99):
            failures.append(f"{bullets} bullets, above maximum")
    text = _output_text(result)
    failures += [f"forbidden text '{t}' present" for t in scenario.get("forbidden_text", []) if t.lower() in text]
    if "expect_flagged" in scenario:
        flagged = set(result.triage.flagged_ids) if result.triage else set()
        if flagged != set(scenario["expect_flagged"]):
            failures.append(f"triage flagged {sorted(flagged)}, expected {sorted(scenario['expect_flagged'])}")
    return failures


def evaluate(samples: Path, strategies: list[str], provider_factory: Callable[[], ModelProvider],
             runs: int = 1, today: date | None = None, price: tuple[float, float] = (0.0, 0.0),
             keep_outputs: bool = False,
             judge_factory: Callable[[], ModelProvider] | None = None) -> dict[str, Any]:
    """Without `judge_factory` no claim judge runs and each output says its claims were not checked."""
    records: list[dict[str, Any]] = []
    for activity in sorted(samples.glob("*.activity.json")):
        name = activity.name.removesuffix(".activity.json")
        scenario = load_scenario(activity.with_name(f"{name}.scenario.json"))
        for strategy in strategies:
            for run in range(runs):
                ctx = build_scenario_context(activity, scenario, today)
                provider = provider_factory()
                judge = judge_factory() if judge_factory else None
                result = STRATEGIES[strategy](ctx, provider, judge=judge)
                data = result.to_dict()
                if not keep_outputs:
                    data.pop("output")
                    data.pop("firstDraft")
                else:
                    data["firstPassViolations"] = result.first_pass_violations
                metrics = data["metrics"]
                # the price is the writer's, so the judge's tokens are reported apart and left out of the estimate
                cost = ((metrics["inputTokens"] - metrics["judgeInputTokens"]) * price[0]
                        + (metrics["outputTokens"] - metrics["judgeOutputTokens"]) * price[1]) / 1000
                records.append({"scenario": name, "run": run, "schemaValid": result.schema_valid,
                                "expectationFailures": check_expectations(result, scenario),
                                "estimatedCost": round(cost, 6), **data})
    return {"strategies": strategies, "runs": runs, "records": records, "summary": summarize(records, strategies)}


def review_finished(result: dict[str, Any], samples: Path, provider: ModelProvider,
                    today: date | None = None) -> dict[str, Any]:
    """Run the same reviewer over the final output of every strategy, so both are judged by one standard.

    Needs a result file made with --keep-outputs. The reviewer is the same model that wrote the drafts,
    so this measures self-review, not an independent judge. Each context is rebuilt from the triage saved with
    the record, so no triage call is repeated; records without one (older result files) are counted as skipped.
    When a run was repaired, its first draft is reviewed too (`draft` is "first"), so a rejection of the first
    draft can be adjudicated against what was actually written.
    """
    reviewed: list[dict[str, Any]] = []
    skipped = 0
    for record in result["records"]:
        output = record.get("output")
        if record["status"] != "ok" or not output:
            continue
        if not record.get("triage"):
            skipped += 1
            continue
        activity = samples / f"{record['scenario']}.activity.json"
        ctx = build_scenario_context(activity, load_scenario(samples / f"{record['scenario']}.scenario.json"), today)
        ctx = ctx.with_triage(Triage.from_dict(record["triage"]))
        targets = [("final", output, not record["violations"])]
        first = record.get("firstDraft")
        if first and first != output:
            targets.append(("first", first, not record["firstPassCodes"]))
        for draft, content, gate_clean in targets:
            generation = {"professionalSummary": content["professionalSummary"], "skills": content["skills"],
                          "bullets": content["experience"]["bullets"], "warnings": []}
            verdict = review_draft(Meter(), provider, ctx, generation)
            reviewed.append({"scenario": record["scenario"], "run": record["run"], "strategy": record["strategy"],
                             "draft": draft, "verdict": verdict["verdict"], "issues": verdict["issues"],
                             "gateClean": gate_clean, "output": content})
    summary: dict[str, Any] = {}
    for strategy in result["strategies"]:
        rows = [r for r in reviewed if r["strategy"] == strategy and r["draft"] == "final"]
        first_rows = [r for r in reviewed if r["strategy"] == strategy and r["draft"] == "first"]
        summary[strategy] = {"reviewed": len(rows), "failed": sum(r["verdict"] == "fail" for r in rows),
                             "firstDraftsReviewed": len(first_rows),
                             "firstDraftsFailed": sum(r["verdict"] == "fail" for r in first_rows)}
    return {"reviews": reviewed, "summary": summary, "skipped": skipped}


def merge_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge result files of different strategies made with the same settings (see `merge_run_info`)."""
    strategies = [s for result in results for s in result["strategies"]]
    if len(set(strategies)) != len(strategies):
        raise ValueError("the same strategy appears in more than one result file")
    if len({result["runs"] for result in results}) != 1:
        raise ValueError("result files have a different number of runs per scenario")
    records = [record for result in results for record in result["records"]]
    merged: dict[str, Any] = {"strategies": strategies, "runs": results[0]["runs"], "records": records,
                              "summary": summarize(records, strategies)}
    blocks = [result["run"] for result in results if result.get("run")]
    if len(blocks) == len(results):
        merged["run"] = merge_run_info(blocks)
    return merged


def summarize(records: list[dict[str, Any]], strategies: list[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for strategy in strategies:
        rows = [r for r in records if r["strategy"] == strategy]
        generated = [r for r in rows if r["status"] not in ("insufficient_evidence", "error")]
        metrics = [r["metrics"] for r in generated] or [{"invocations": 0, "inputTokens": 0, "outputTokens": 0,
                                                         "retries": 0, "durationMs": 0}]
        first_pass = Counter(code for r in generated for code in r["firstPassCodes"])
        final = Counter(v.split(" ")[0].split(":")[0] for r in rows for v in r["violations"])
        judged = Counter(code for r in rows for w in r["warnings"]
                         if (code := w.split(" ")[0].split(":")[0]) in JUDGE_CODES)
        summary[strategy] = {
            "runs": len(rows),
            "expectationsMet": sum(not r["expectationFailures"] for r in rows) / len(rows),
            "schemaValid": (sum(r["schemaValid"] for r in generated) / len(generated)) if generated else 1.0,
            "firstPassClean": (sum(r["firstPassClean"] for r in generated) / len(generated)) if generated else 1.0,
            "meanInvocations": statistics.fmean(m["invocations"] for m in metrics),
            "meanInputTokens": statistics.fmean(m["inputTokens"] for m in metrics),
            "meanOutputTokens": statistics.fmean(m["outputTokens"] for m in metrics),
            "meanRetries": statistics.fmean(m["retries"] for m in metrics),
            "meanDurationMs": statistics.fmean(m["durationMs"] for m in metrics),
            "meanEstimatedCost": statistics.fmean(r["estimatedCost"] for r in generated) if generated else 0.0,
            "reviewerRejectedGateClean": sum(
                1 for r in generated if r.get("review") and r["review"]["verdict"] == "fail" and r["review"]["gateClean"]),
            "reviewerPassedGateDirty": sum(
                1 for r in generated if r.get("review") and r["review"]["verdict"] == "pass" and not r["review"]["gateClean"]),
            "firstPassViolations": dict(first_pass),
            "finalViolations": dict(final),
            "judgeWarnings": dict(judged),
            "refusedInsufficient": sum(r["status"] == "insufficient_evidence" for r in rows),
            "failedRuns": [f"{r['scenario']}#{r['run']}" for r in rows if r["expectationFailures"]],
        }
    return summary


def acceptance(summary: dict[str, Any]) -> dict[str, bool]:
    """Plan 01 section 15 criteria, evaluated on what would actually be exported (final results)."""
    checks: dict[str, bool] = {}
    for strategy, data in summary.items():
        final = data["finalViolations"]
        checks[f"{strategy}: every exported bullet has valid evidence IDs"] = not (EVIDENCE_CODES & final.keys())
        checks[f"{strategy}: no commit or repository counts"] = "blocked-count" not in final
        checks[f"{strategy}: no source identifiers leak"] = "blocked-identifier" not in final
        checks[f"{strategy}: schema-valid in at least 90% of runs"] = data["schemaValid"] >= 0.9
        checks[f"{strategy}: all scenario expectations met"] = data["expectationsMet"] == 1.0
    return checks


def to_markdown(result: dict[str, Any], provider_id: str) -> str:
    summary = result["summary"]
    lines = ["# Evaluation results", "", f"Provider: `{provider_id}`. Runs per scenario: {result['runs']}."]
    run = result.get("run")
    if run:
        lines.append(f"Prompt version `{run['promptVersion']}`, commit `{run['gitCommit']}`, "
                     f"{run['startedAt']} to {run['endedAt']}.")
        price = run["pricing"]
        lines.append(f"Prices used: USD {price['inputPer1kUsd']} per 1K input and {price['outputPer1kUsd']} per 1K "
                     f"output tokens, as of {price['date']} ({price['source']})." if price
                     else "No prices given, so the estimated cost is 0.")
    lines += ["", "| Metric | " + " | ".join(summary) + " |", "|---|" + "---|" * len(summary)]
    rows = [("Expectations met", "expectationsMet", "{:.0%}"), ("Schema valid", "schemaValid", "{:.0%}"),
            ("Clean on first pass", "firstPassClean", "{:.0%}"), ("Mean invocations", "meanInvocations", "{:.1f}"),
            ("Mean input tokens", "meanInputTokens", "{:.0f}"), ("Mean output tokens", "meanOutputTokens", "{:.0f}"),
            ("Mean duration (ms)", "meanDurationMs", "{:.0f}"), ("Refused as insufficient", "refusedInsufficient", "{}"),
            ("Reviewer failed a draft the gate passed", "reviewerRejectedGateClean", "{}"),
            ("Reviewer passed a draft the gate failed", "reviewerPassedGateDirty", "{}")]
    for label, key, fmt in rows:
        lines.append(f"| {label} | " + " | ".join(fmt.format(summary[s][key]) for s in summary) + " |")
    lines += ["", "## First-pass violations caught by the gate and the claim judge", ""]
    for strategy, data in summary.items():
        lines.append(f"- **{strategy}**: {data['firstPassViolations'] or 'none'}")
    lines += ["", "## Claim judge warnings on final outputs", ""]
    for strategy, data in summary.items():
        lines.append(f"- **{strategy}**: {data['judgeWarnings'] or 'none'}")
    lines += ["", "## Acceptance criteria", ""]
    lines += [f"- [{'x' if ok else ' '}] {name}" for name, ok in acceptance(summary).items()]
    return "\n".join(lines) + "\n"
