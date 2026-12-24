from __future__ import annotations

import json
from typing import Any

import pytest

from conftest import SAMPLES
from scripts.compare_detectors import THRESHOLD, check_gate, guardrails, load_claims, summarize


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
    def __init__(self, score: float | None) -> None:
        self.score, self.content = score, []

    def apply_guardrail(self, **request: Any) -> dict[str, Any]:
        if self.score is None:
            raise RuntimeError("throttled")
        self.content.append(request["content"])
        found = {"type": "GROUNDING", "score": self.score, "threshold": THRESHOLD}
        return {"assessments": [{"contextualGroundingPolicy": {"filters": [found]}}],
                "usage": {"contextualGroundingPolicyUnits": 2}}


def test_committed_claims_are_consistent(claim_set):
    claims, _ = claim_set
    for claim in claims.values():
        assert claim["supported"] == ("defect" not in claim), claim["id"]


def test_claim_triage_places_every_record_so_the_reviewer_sees_what_the_pipeline_sees(claim_set):
    _, contexts = claim_set
    for name, ctx in contexts.items():
        triage = json.loads((SAMPLES / "claims" / "grounding-claims.json").read_text(encoding="utf-8"))["triage"][name]
        placed = {i for group in triage["groups"] for i in group["evidenceIds"]} | set(triage["instructionLikeIds"])
        assert {record.id for record in ctx.candidates} <= placed, name


def test_gate_wraps_bullets_and_skills_without_artefacts(claim_set):
    claims, contexts = claim_set
    rows = {i: check_gate(claims[i], contexts[claims[i]["scenario"]]) for i in ("s01", "s21", "f01")}
    assert not rows["s01"]["flagged"]
    assert not rows["s21"]["flagged"], rows["s21"]["codes"]
    assert rows["f01"]["codes"] == ["unsupported-figure"]


def test_grounding_sends_cited_records_and_candidate_statements(claim_set):
    claims, contexts = claim_set
    control, runtime, rows = FakeControl(), FakeRuntime(THRESHOLD - 0.1), []
    guardrails(control, "us.guardrail.v1:0", rows, [claims["p02"]], contexts, runtime)
    source = runtime.content[0][0]["text"]["text"]
    assert "readiness recommendation" in source and "no live users" in source
    assert [(r["detector"], r["flagged"]) for r in rows] == [("grounding-classic", True), ("grounding-standard", True)]
    assert "crossRegionConfig" in control.created[1] and "crossRegionConfig" not in control.created[0]
    assert control.deleted == ["g1", "g2"]


def test_guardrail_is_deleted_when_scoring_fails(claim_set):
    claims, contexts = claim_set
    control = FakeControl()
    with pytest.raises(RuntimeError):
        guardrails(control, "us.guardrail.v1:0", [], [claims["s01"]], contexts, FakeRuntime(None))
    assert control.deleted == ["g1"]


def test_summary_counts_by_defect_and_skips_unanswered_rows():
    claims = [{"id": "a", "supported": True}, {"id": "b", "supported": False, "defect": "added-figure"}]
    rows = [{"id": "a", "detector": "gate", "flagged": False}, {"id": "b", "detector": "gate", "flagged": True},
            {"id": "b", "detector": "reviewer", "flagged": None}]
    assert summarize(claims, rows) == {"gate": {"supported (false positives)": "0/1", "added-figure": "1/1"}}
