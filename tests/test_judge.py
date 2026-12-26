from __future__ import annotations

import json
from typing import Any

import pytest

from conftest import SAMPLES, context, raw_context
from evidence_grounded_resume_generator.generation.judge import (MAX_EVIDENCE_CHARS, Claim, Finding, check_output,
                                                               judge_claims, output_claims)
from evidence_grounded_resume_generator.generation.strategies import run_single, run_workflow
from evidence_grounded_resume_generator.models.base import ModelResponse, ProviderError
from evidence_grounded_resume_generator.models.metering import Meter
from evidence_grounded_resume_generator.models.simulated import SimulatedProvider
from evidence_grounded_resume_generator.validation.gate import assemble
from scripts.validate_judge import load_cases, verdict

EVIDENCE = "Adds 26 conversation cases; rows_total: **14 of 60** results."


class Replying:
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.reply = json.dumps({"items": items})

    def invoke(self, **_: Any) -> ModelResponse:
        return ModelResponse(self.reply, 1, 1, 1.0, "end_turn")


def claim(category: str, quote: str = "", supported: bool = False) -> dict[str, Any]:
    return {"category": category, "phrase": "x", "quote": quote, "supported": supported}


def judged(*claims: dict[str, Any]) -> list[Finding]:
    provider = Replying([{"item": 1, "claims": list(claims)}])
    return judge_claims(Meter(), provider, [Claim("text", EVIDENCE)], "n")[0]


@pytest.mark.parametrize("quote, passes", [
    ("14 of 60 results", True),  # markup and punctuation differ from the evidence
    ("15 of 60 results", False),  # invented
    ("60 of 14", False),  # right words, wrong order
    ("", False),
])
def test_support_needs_a_quote_that_is_really_in_the_evidence(quote, passes):
    assert bool(judged(claim("figure", quote, supported=True))) is not passes


def test_the_model_can_reject_a_literal_quote_and_some_categories_are_never_allowed():
    assert judged(claim("figure", "26 conversation cases")) == [Finding("unsupported-figure", "x")]
    assert judged(claim("record-count", "26 conversation cases", supported=True)) == [Finding("blocked-count", "x")]


@pytest.mark.parametrize("items", [[], [{"item": 2, "claims": []}],
                                   [{"item": 1, "claims": []}, {"item": 1, "claims": []}]])
def test_a_reply_that_does_not_answer_each_item_once_blocks(items):
    with pytest.raises(ProviderError):
        judge_claims(Meter(), Replying(items), [Claim("text", EVIDENCE)], "n")


def draft(ids: list[str], summary: str | None = None) -> dict[str, Any]:
    return {"professionalSummary": summary, "skills": [], "warnings": [],
            "experience": {"bullets": [{"text": "Built it", "evidenceIds": ids, "confidence": "high"}]}}


def test_each_bullet_is_judged_against_its_own_records_with_labelled_diff_stats():
    ctx = context("d13-adr-diff-stats", user_figures=["40%"])
    (_, _, own), = output_claims(draft(["pr-601"]), ctx)
    (_, _, other), = output_claims(draft(["pr-612"]), ctx)
    assert "lines removed: 1240" in own.evidence and "lines removed: 1240" not in other.evidence
    assert "The user confirmed the figure: 40%" in own.evidence


@pytest.mark.parametrize("run", [run_single, run_workflow])
def test_a_failing_judge_leaves_nothing_exportable(run):
    result = run(raw_context("d1-clear-initiative"), SimulatedProvider(), judge=Replying([]))
    assert result.status == "error" and "judge" in result.error


def test_a_run_without_a_judge_says_its_claims_were_not_checked():
    result = run_single(raw_context("d1-clear-initiative"), SimulatedProvider())
    assert result.status == "ok" and any(w.code == "not-judged" for w in result.report.warnings)


def test_figures_block_and_scope_only_warns():
    ctx = context("d1-clear-initiative")
    reply = [{"item": 1, "claims": [claim("figure"), claim("scope"), claim("cliche")]}]
    report = check_output(Meter(), Replying(reply), assemble(
        {"professionalSummary": None, "skills": [], "warnings": [],
         "bullets": [{"text": "Built a retrieval pipeline", "evidenceIds": ["pr-171"], "confidence": "high"}]}, ctx), ctx)
    assert report.codes == {"unsupported-figure"}
    assert {"unsupported-scope", "style-cliche"} <= {w.code for w in report.warnings}


def test_a_long_history_does_not_grow_the_evidence_sent_to_the_judge_without_limit():
    ctx = context("d1-clear-initiative")
    ctx.evidence["pr-171"].description = "word " * 40_000
    (_, _, claim), = output_claims(draft(["pr-171"]), ctx)
    assert len(claim.evidence) == MAX_EVIDENCE_CHARS


def test_a_summary_the_judge_still_rejects_is_left_out_instead_of_blocking_the_resume():
    class FlagsSummary(SimulatedProvider):
        def _judge(self, payload):
            return {"items": [{"item": e["item"], "claims": [claim("figure")] if "Engineer with" in e["text"] else []}
                              for e in payload["items"]]}

    result = run_single(raw_context("d1-clear-initiative"), SimulatedProvider(), judge=FlagsSummary())
    assert result.status == "ok" and result.output["professionalSummary"] is None
    assert result.output["experience"]["bullets"] and any("summary was left out" in w for w in result.output["warnings"])
    assert "unsupported-figure" in {w.code for w in result.report.warnings}


def test_the_held_out_cases_repeat_no_development_text():
    dev, holdout = (load_cases(SAMPLES / "claims" / f"judge-{name}.json")["cases"] for name in ("dev", "holdout"))
    assert not {c["text"] for c in dev} & {c["text"] for c in holdout}


def test_a_miss_in_any_run_counts_and_failed_runs_never_pass():
    limits = {"missedFigureOrLeadership": 0, "missedOther": 1, "falsePositiveShare": 0.1}
    row = {"expected": "figure", "completedRuns": 5, "flaggedRuns": 4, "errors": 0}
    assert verdict([row], limits)["missedFigureOrLeadership"] == 1
    assert not verdict([{**row, "flaggedRuns": 0, "completedRuns": 0, "errors": 5}], limits)["passed"]
    assert verdict([{**row, "flaggedRuns": 5}], limits)["passed"]
