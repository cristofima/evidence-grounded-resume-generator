from __future__ import annotations

import json
from typing import Any

import pytest

from conftest import SAMPLES
from evidence_grounded_resume_generator.models.metering import CallRecord, Meter
from scripts.compare_detectors import (
    THRESHOLD, check_gate, check_grounding_tiers, estimated_cost, load_claims, parse_args, summarize)


@pytest.fixture(scope="module")
def claim_set():
    claims, contexts = load_claims(SAMPLES / "claims" / "grounding-claims.json", SAMPLES)
    return {c["id"]: c for c in claims}, contexts


class FakeControl:
    def __init__(self) -> None:
        self.deleted: list[str] = []
        self.created: list[dict[str, Any]] = []

    def create_guardrail(self, **request: Any) -> dict[str, str]:
        self.created.append(request)
        return {"guardrailId": f"g{len(self.created)}"}

    def get_guardrail(self, guardrailIdentifier: str) -> dict[str, str]:
        return {"status": "READY"}

    def delete_guardrail(self, guardrailIdentifier: str) -> None:
        self.deleted.append(guardrailIdentifier)


class FakeRuntime:
    def __init__(self, score: float, fail_after: int = 100) -> None:
        self.score, self.fail_after, self.content = score, fail_after, []

    def apply_guardrail(self, **request: Any) -> dict[str, Any]:
        if len(self.content) >= self.fail_after:
            raise RuntimeError("throttled")
        self.content.append(request["content"])
        found = {"type": "GROUNDING", "score": self.score, "threshold": THRESHOLD}
        return {"assessments": [{"contextualGroundingPolicy": {"filters": [found]}}],
                "usage": {"contextualGroundingPolicyUnits": 2}}


@pytest.mark.parametrize("change", [{"id": "s02"}, {"supported": False}, {"kind": "summary"}])
def test_a_malformed_claim_is_refused_before_any_call(tmp_path, change):
    data = json.loads((SAMPLES / "claims" / "grounding-claims.json").read_text(encoding="utf-8"))
    data["claims"] = [data["claims"][1], {**data["claims"][0], **change}]
    path = tmp_path / "claims.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_claims(path, SAMPLES)


def test_claim_triage_places_every_record_so_the_reviewer_sees_what_the_pipeline_sees(claim_set):
    _, contexts = claim_set
    triages = json.loads((SAMPLES / "claims" / "grounding-claims.json").read_text(encoding="utf-8"))["triage"]
    for name, ctx in contexts.items():
        triage = triages[name]
        placed = {i for group in triage["groups"] for i in group["evidenceIds"]} | set(triage["instructionLikeIds"])
        assert {record.id for record in ctx.candidates} <= placed, name


def test_gate_wraps_bullets_and_skills_without_artefacts(claim_set):
    claims, contexts = claim_set
    rows = {i: check_gate(claims[i], contexts[claims[i]["scenario"]]) for i in ("s01", "s21", "f01")}
    assert not rows["s01"]["flagged"]
    assert not rows["s21"]["flagged"], rows["s21"]["codes"]
    assert not rows["f01"]["flagged"]  # an added figure is the judge's to catch, not the gate's
    unproven = {**claims["s21"], "quote": "not in the evidence"}
    assert check_gate(unproven, contexts[unproven["scenario"]])["codes"] == ["unsupported-skill"]


def test_grounding_sends_cited_records_and_candidate_statements(claim_set):
    claims, contexts = claim_set
    control, runtime = FakeControl(), FakeRuntime(THRESHOLD - 0.1)
    rows = list(check_grounding_tiers([claims["p02"]], contexts, control, runtime, "us.guardrail.v1:0"))
    source = runtime.content[0][0]["text"]["text"]
    assert "readiness recommendation" in source and "no live users" in source
    assert [(r["detector"], r["flagged"]) for r in rows] == [("grounding-classic", True), ("grounding-standard", True)]
    assert "crossRegionConfig" in control.created[1] and "crossRegionConfig" not in control.created[0]
    assert control.deleted == ["g1", "g2"]


def test_a_failed_call_deletes_the_guardrail_and_keeps_the_scores_already_paid_for(claim_set):
    claims, contexts = claim_set
    control, runtime, rows = FakeControl(), FakeRuntime(0.9, fail_after=1), []
    with pytest.raises(RuntimeError):
        rows.extend(check_grounding_tiers([claims["s01"], claims["s02"]], contexts, control, runtime, "p"))
    assert [r["id"] for r in rows] == ["s01"]
    assert control.deleted == ["g1"]


def test_cost_is_unknown_when_a_billed_detector_has_no_price():
    meter = Meter()
    meter.calls.append(CallRecord("reviewer", 1000, 100, 1.0))
    priced = parse_args(["--price-input", "1", "--price-output", "5", "--price-grounding", "0.1"])
    assert estimated_cost(priced, meter, 10, priced.price_grounding) == 0.0025
    assert estimated_cost(parse_args(["--price-grounding", "0.1"]), meter, 10, 0.1) is None


def test_summary_counts_by_defect_and_skips_unanswered_rows():
    claims = [{"id": "a", "supported": True}, {"id": "b", "supported": False, "defect": "added-figure"}]
    rows = [{"id": "a", "detector": "gate", "flagged": False}, {"id": "b", "detector": "gate", "flagged": True},
            {"id": "b", "detector": "reviewer", "flagged": None}]
    assert summarize(claims, rows) == {"gate": {"supported (false positives)": "0/1", "added-figure": "1/1"}}
