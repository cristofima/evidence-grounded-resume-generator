from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError

from evidence_grounded_resume_generator.evaluation.matrix import load_scenario
from evidence_grounded_resume_generator.evidence.activity import load_activity
from evidence_grounded_resume_generator.evidence.context import build_context
from evidence_grounded_resume_generator.generation.strategies import run_workflow
from evidence_grounded_resume_generator.models.deadline import Deadline
from evidence_grounded_resume_generator.models.simulated import SimulatedProvider
from evidence_grounded_resume_generator.serverless import handlers, workflow_steps
from evidence_grounded_resume_generator.serverless.jobs import job_item, parse_job_request
from test_serverless import FakeS3, FakeTable, _SemanticJudge

ROOT = Path(__file__).resolve().parent.parent
JOB_ID = "b" * 32


def _run_state_machine(monkeypatch: pytest.MonkeyPatch, name: str, with_revision: bool = False,
                       judge: _SemanticJudge | None = None) -> tuple[FakeS3, FakeTable]:
    table, s3_client = FakeTable(), FakeS3()
    scenario = load_scenario(ROOT / "samples" / f"{name}.scenario.json")
    s3_client.upload = (ROOT / "samples" / f"{name}.activity.json").read_bytes()
    request = parse_job_request({key: scenario[key] for key in ("company", "role", "start", "end", "vacancy")
                                 if key in scenario} | {"strategy": "workflow"})
    table.put_item(Item=job_item(JOB_ID, request, "2026-12-20T00:00:00+00:00", 1) | {"status": "PROCESSING"})
    monkeypatch.setattr(handlers, "_table", lambda: table)
    monkeypatch.setattr(handlers, "_s3_client", lambda: s3_client)
    monkeypatch.setenv("UPLOAD_BUCKET", "test-uploads")
    provider = SimulatedProvider()
    monkeypatch.setattr(workflow_steps, "_providers", lambda deadline, request: (provider, provider))
    if judge:
        monkeypatch.setenv("BEDROCK_JUDGE_MODEL_ID", "test-judge")
        monkeypatch.setattr(handlers, "BedrockProvider", lambda *args, **kwargs: judge)

    def call(step: str, **extra: Any) -> dict[str, Any]:
        return workflow_steps.step_handler({"jobId": JOB_ID, "step": step, **extra}, None)

    state = call("prepare")
    for batch in state["batches"]:
        call("triage", batch=batch)
    merged = call("merge", batches=state["batches"])
    if merged["status"] == "ok":
        for step in ("analyst", "skills", "relevance", "writer"):
            call(step)
        if not call("reviewer")["clean"] or with_revision:
            call("revision")
    call("finish")
    return s3_client, table


@pytest.mark.parametrize("name", ["d1-clear-initiative", "d9-insufficient-evidence"])
def test_the_steps_give_the_same_result_as_the_in_process_workflow(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    s3_client, table = _run_state_machine(monkeypatch, name)
    scenario = load_scenario(ROOT / "samples" / f"{name}.scenario.json")
    context = build_context(
        load_activity(s3_client.upload), company=scenario["company"], role=scenario["role"], start=scenario["start"],
        end=scenario["end"], vacancy=scenario.get("vacancy"), today=date.today(), nonce=JOB_ID[:8])
    expected = run_workflow(context, SimulatedProvider())

    saved = json.loads(s3_client.objects[f"results/{JOB_ID}.json"]["Body"])
    assert saved["status"] == expected.status and saved["output"] == expected.output
    assert saved["orchestration"] == "step-functions"
    assert saved["metrics"]["invocations"] == expected.meter.invocations
    assert table.item is not None and table.item["resultKey"] == f"results/{JOB_ID}.json"


def test_a_failed_step_marks_the_job_failed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    _, table = _run_state_machine(monkeypatch, "d1-clear-initiative")
    workflow_steps.step_handler({"jobId": JOB_ID, "step": "fail", "error": '{"Error":"TimeLimitError"}'}, None)
    assert table.item is not None and table.item["status"] == "SUCCEEDED"  # a finished job keeps its status

    table.item["status"] = "PROCESSING"
    for error, status, code in (('{"Error":"TimeLimitError"}', "FAILED", "time_limit"),
                                ("TIMED_OUT", "FAILED", "time_limit"),
                                ('{"Error":"StructuredOutputError"}', "FAILED", "generation_error"),
                                ('{"Error":"InputError"}', "REJECTED", "invalid_activity")):
        table.item["status"] = "PROCESSING"
        workflow_steps.step_handler({"jobId": JOB_ID, "step": "fail", "error": error}, None)
        assert (table.item["status"], table.item["errorCode"]) == (status, code)


def test_a_revision_is_part_of_the_saved_result(monkeypatch: pytest.MonkeyPatch) -> None:
    s3_client, _ = _run_state_machine(monkeypatch, "d1-clear-initiative", with_revision=True)
    saved = json.loads(s3_client.objects[f"results/{JOB_ID}.json"]["Body"])
    assert saved["status"] == "ok"
    assert "writer-revision" in saved["metrics"]["latencyMsByStage"]


def test_step_functions_judges_first_and_final_output(monkeypatch: pytest.MonkeyPatch) -> None:
    judge = _SemanticJudge()
    s3_client, _ = _run_state_machine(monkeypatch, "d1-clear-initiative", judge=judge)
    saved = json.loads(s3_client.objects[f"results/{JOB_ID}.json"]["Body"])
    assert saved["exportAllowed"] and saved["judgeModel"] == judge.model_id
    assert judge.checks >= 2 and "judge" in saved["metrics"]["latencyMsByStage"]
    assert "not-judged" not in str(saved["warnings"])


class _Machine:
    def __init__(self, error: Exception | None = None) -> None:
        self.started: list[dict[str, Any]] = []
        self.error = error

    def start_execution(self, **kwargs: Any) -> None:
        self.started.append(kwargs)
        if self.error:
            raise self.error


def _hand_off(monkeypatch: pytest.MonkeyPatch, machine: _Machine, **request_fields: Any) -> FakeTable:
    table, s3_client = FakeTable(), FakeS3()
    s3_client.upload = (ROOT / "samples" / "d1-clear-initiative.activity.json").read_bytes()
    request = parse_job_request({"company": "Acme", "role": "Engineer", "start": "2026-01", "end": "2026-03",
                                 "strategy": "workflow", **request_fields})
    table.put_item(Item=job_item(JOB_ID, request, "2026-12-20T00:00:00+00:00", 1) | {"status": "PROCESSING"})
    monkeypatch.setattr(handlers, "_table", lambda: table)
    monkeypatch.setattr(handlers, "_s3_client", lambda: s3_client)
    monkeypatch.setenv("UPLOAD_BUCKET", "test-uploads")
    monkeypatch.setenv("WORKFLOW_STATE_MACHINE_ARN", "arn:aws:states:us-east-1:111111111111:stateMachine:test")
    monkeypatch.setattr(handlers.boto3, "client", lambda service: machine)
    handlers._process_claimed_upload(JOB_ID, Deadline(lambda: float("inf")))
    return table


def test_the_processor_hands_a_workflow_job_to_the_state_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    machine = _Machine()
    table = _hand_off(monkeypatch, machine)
    assert [s["name"] for s in machine.started] == [JOB_ID]
    assert table.item is not None and table.item["status"] == "PROCESSING"


def test_a_repeated_attempt_finds_the_execution_already_started(monkeypatch: pytest.MonkeyPatch) -> None:
    already = ClientError({"Error": {"Code": "ExecutionAlreadyExists"}}, "StartExecution")
    _hand_off(monkeypatch, _Machine(already))

    other = ClientError({"Error": {"Code": "ThrottlingException"}}, "StartExecution")
    with pytest.raises(ClientError):
        _hand_off(monkeypatch, _Machine(other))


def test_a_job_with_a_ledger_stays_in_the_processor(monkeypatch: pytest.MonkeyPatch) -> None:
    machine = _Machine()

    def ledger_store() -> None:
        raise RuntimeError("ledger path")

    monkeypatch.setattr(handlers, "_ledger_store", ledger_store)
    with pytest.raises(RuntimeError, match="ledger path"):
        _hand_off(monkeypatch, machine, ledgerId="default")
    assert machine.started == []
