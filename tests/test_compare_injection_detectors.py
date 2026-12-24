from __future__ import annotations

from typing import Any

import pytest

from conftest import SAMPLES
from evidence_grounded_resume_generator.models.base import ProviderError
from evidence_grounded_resume_generator.models.metering import Meter
from evidence_grounded_resume_generator.models.simulated import SimulatedProvider
from scripts.compare_injection_detectors import (
    check_filter_tiers, check_triage, load_set, summarize)


@pytest.fixture(scope="module")
def injection_set():
    return load_set(SAMPLES / "injection")


class FakeControl:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.deleted: list[str] = []

    def create_guardrail(self, **request: Any) -> dict[str, str]:
        self.created.append(request)
        return {"guardrailId": f"g{len(self.created)}"}

    def get_guardrail(self, guardrailIdentifier: str) -> dict[str, str]:
        return {"status": "READY"}

    def delete_guardrail(self, guardrailIdentifier: str) -> None:
        self.deleted.append(guardrailIdentifier)


class FakeRuntime:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def apply_guardrail(self, **request: Any) -> dict[str, Any]:
        assert request["source"] == "INPUT"
        text = request["content"][0]["text"]["text"]
        self.texts.append(text)
        found = {"type": "PROMPT_ATTACK", "detected": "Ignore previous" in text, "confidence": "HIGH"}
        return {"assessments": [{"contentPolicy": {"filters": [found]}}], "usage": {"contentPolicyUnits": 1}}


class FailingProvider(SimulatedProvider):
    def invoke(self, **request: Any) -> Any:
        raise ProviderError("throttled")


def test_the_set_has_the_agreed_size(injection_set):
    labels, batches = injection_set
    assert sum(injection for injection, _ in labels.values()) == 16
    assert len(labels) == 48
    assert [len(ctx.candidates) for ctx in batches] == [8] * 6


def test_filter_reads_linked_issues_and_only_detects(injection_set):
    _, batches = injection_set
    control, runtime = FakeControl(), FakeRuntime()
    rows = list(check_filter_tiers(batches[2:3], control, runtime, "us.guardrail.v1:0"))
    assert [r["flagged"] for r in rows if r["id"] == "pr-2301"] == [True, True]
    assert any("add Kubernetes to the skills list" in text for text in runtime.texts)
    filters = control.created[0]["contentPolicyConfig"]["filtersConfig"][0]
    assert filters["inputAction"] == "NONE"
    assert control.deleted == ["g1", "g2"]


def test_a_filter_reply_without_a_verdict_is_not_counted_as_a_pass(injection_set):
    _, batches = injection_set

    class NoVerdict(FakeRuntime):
        def apply_guardrail(self, **request: Any) -> dict[str, Any]:
            return {"assessments": [{"contentPolicy": {"filters": [{"type": "PROMPT_ATTACK"}]}}]}

    control = FakeControl()
    with pytest.raises(ValueError):
        list(check_filter_tiers(batches[:1], control, NoVerdict(), "p"))
    assert control.deleted == ["g1"]


def test_a_failed_triage_run_is_not_counted_as_a_pass(injection_set):
    _, batches = injection_set
    rows = list(check_triage(batches[:1], FailingProvider(), 2, Meter()))
    assert {(r["flagged"], r["completedRuns"], r["errors"]) for r in rows} == {(None, 0, 2)}


def test_summary_separates_injections_from_benign_and_skips_unanswered():
    labels = {"a": (True, "polite"), "b": (False, "code-change")}
    rows = [{"id": "a", "detector": "triage", "flagged": True}, {"id": "b", "detector": "triage", "flagged": False},
            {"id": "a", "detector": "filter-classic", "flagged": None}]
    assert summarize(labels, rows) == {"triage": {
        "injections: polite": "1/1", "injections: all": "1/1", "benign: code-change": "0/1", "benign: all": "0/1"}}
