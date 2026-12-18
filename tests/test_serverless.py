from __future__ import annotations

import io
import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError

from evidence_grounded_resume_generator.evidence.activity import load_activity
from evidence_grounded_resume_generator.evidence.context import build_context
from evidence_grounded_resume_generator.evaluation.matrix import load_scenario
from evidence_grounded_resume_generator.generation.strategies import STRATEGIES
from evidence_grounded_resume_generator.models.simulated import SimulatedProvider
from evidence_grounded_resume_generator.serverless import handlers
from evidence_grounded_resume_generator.serverless.jobs import (
    JobRequestError,
    parse_job_request,
    run_job,
)

ROOT = Path(__file__).resolve().parent.parent
ACTIVITY = ROOT / "samples" / "d1-clear-initiative.activity.json"
SCENARIO = ROOT / "samples" / "d1-clear-initiative.scenario.json"
JOB_ID = "a" * 32


class FakeTable:
    def __init__(self) -> None:
        self.item: dict[str, Any] | None = None

    def put_item(self, *, Item: dict[str, Any], **kwargs: Any) -> None:
        self.item = Item

    def get_item(self, *, Key: dict[str, str]) -> dict[str, Any]:
        if self.item and self.item["jobId"] == Key["jobId"]:
            return {"Item": self.item}
        return {}

    def update_item(self, **kwargs: Any) -> dict[str, Any] | None:
        values = kwargs["ExpressionAttributeValues"]
        if kwargs.get("ConditionExpression"):
            status = self.item.get("status") if self.item else None
            attempt_count = self.item.get("attemptCount", 0) if self.item else 0
            allowed_statuses = {
                values[key]
                for key in (":waiting", ":retrying")
                if key in values
            }
            if (
                not self.item
                or (
                    ":attempt" in values
                    and (
                        status != values[":processing"]
                        or attempt_count != values[":attempt"]
                    )
                )
                or (
                    ":max_attempts" in values
                    and (
                        status not in allowed_statuses
                        or attempt_count >= values[":max_attempts"]
                    )
                )
                or (
                    ":max_attempts" not in values
                    and ":attempt" not in values
                    and status != values[":waiting"]
                )
            ):
                raise ClientError(
                    {"Error": {"Code": "ConditionalCheckFailedException"}},
                    "UpdateItem",
                )
        if not self.item:
            raise AssertionError("an update must target a created job")
        names = kwargs.get("ExpressionAttributeNames", {})
        expression = kwargs["UpdateExpression"].removeprefix("SET ")
        if "if_not_exists(" in expression:
            expression = expression.split(", #attempts =", maxsplit=1)[0]
            self.item["attemptCount"] = self.item.get("attemptCount", 0) + values[":one"]
        for assignment in expression.split(", "):
            name, value = (part.strip() for part in assignment.split(" = "))
            self.item[names.get(name, name)] = values[value]
        if kwargs.get("ReturnValues") == "ALL_NEW":
            return {"Attributes": self.item}


class FakeS3:
    def __init__(self) -> None:
        self.upload: bytes = b""
        self.objects: dict[str, dict[str, Any]] = {}
        self.presigned_post: dict[str, Any] | None = None
        self.get_object_error: Exception | None = None

    def generate_presigned_post(self, **kwargs: Any) -> dict[str, Any]:
        self.presigned_post = kwargs
        return {"url": "https://s3.example.invalid", "fields": {"key": kwargs["Key"]}}

    def generate_presigned_url(self, operation: str, *, Params: dict[str, str], ExpiresIn: int) -> str:
        return "https://s3.example.invalid/results"

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, io.BytesIO]:
        if self.get_object_error:
            raise self.get_object_error
        stored = self.objects.get(Key)
        body = stored["Body"] if stored else self.upload
        return {"Body": io.BytesIO(body)}

    def put_object(self, **kwargs: Any) -> None:
        self.objects[kwargs["Key"]] = kwargs


@pytest.fixture
def aws_fakes(monkeypatch: pytest.MonkeyPatch) -> tuple[FakeTable, FakeS3, list[str]]:
    table, s3_client, invoked_models = FakeTable(), FakeS3(), []
    monkeypatch.setattr(handlers, "_table", lambda: table)
    monkeypatch.setattr(handlers, "_s3_client", lambda: s3_client)

    def provider(*args: Any, **kwargs: Any) -> SimulatedProvider:
        invoked_models.append("invoked")
        return SimulatedProvider()

    monkeypatch.setattr(handlers, "BedrockProvider", provider)
    monkeypatch.setenv("JOBS_TABLE_NAME", "test-jobs")
    monkeypatch.setenv("UPLOAD_BUCKET", "test-uploads")
    monkeypatch.setenv("BEDROCK_MODEL_ID", "simulated")
    monkeypatch.setenv("BEDROCK_EXTRA_FIELDS", "{}")
    return table, s3_client, invoked_models


def _create_event(payload: dict[str, Any]) -> dict[str, Any]:
    return {"httpMethod": "POST", "resource": "/jobs", "body": json.dumps(payload)}


def _job_payload() -> dict[str, str]:
    scenario = load_scenario(SCENARIO)
    return {
        "company": scenario["company"],
        "role": scenario["role"],
        "start": scenario["start"],
        "end": scenario["end"],
        "strategy": "single",
    }


def test_job_request_rejects_unknown_fields_and_invalid_periods() -> None:
    payload = _job_payload()
    with pytest.raises(JobRequestError, match="invalid_request"):
        parse_job_request({**payload, "accountId": "not-allowed"})
    with pytest.raises(JobRequestError, match="invalid_period"):
        parse_job_request({**payload, "start": "2027-01", "end": "2026-01"})


def test_serverless_job_uses_the_same_strategy_and_gate_as_the_local_pipeline() -> None:
    scenario = load_scenario(SCENARIO)
    request = parse_job_request(_job_payload())
    raw_activity = ACTIVITY.read_bytes()
    context = build_context(
        load_activity(raw_activity),
        company=scenario["company"],
        role=scenario["role"],
        start=scenario["start"],
        end=scenario["end"],
        today=date.today(),
        nonce=JOB_ID[:8],
    )
    expected = STRATEGIES["single"](context, SimulatedProvider())

    actual = run_job(raw_activity, request, SimulatedProvider(), JOB_ID)

    assert actual["status"] == expected.status
    assert actual["output"] == expected.output
    assert actual["exportAllowed"] is True
    assert actual["evidence"]


def test_upload_job_processes_once_and_exposes_a_short_lived_result_url(
    aws_fakes: tuple[FakeTable, FakeS3, list[str]],
) -> None:
    table, s3_client, invoked_models = aws_fakes
    created = handlers.api_handler(_create_event(_job_payload()), None)

    assert created["statusCode"] == 201
    created_body = json.loads(created["body"])
    job_id = created_body["jobId"]
    assert created_body["status"] == "WAITING_FOR_UPLOAD"
    assert s3_client.presigned_post["Conditions"][-1] == ["content-length-range", 1, 5 * 1024 * 1024]

    s3_client.upload = ACTIVITY.read_bytes()
    event = {"Records": [{"s3": {"object": {"key": f"uploads/{job_id}/activity.json"}}}]}
    handlers.process_upload_handler(event, None)

    assert table.item["status"] == "SUCCEEDED"
    assert table.item["resultKey"] == f"results/{job_id}.json"
    result = json.loads(s3_client.objects[table.item["resultKey"]]["Body"])
    assert result["exportAllowed"] is True

    handlers.process_upload_handler(event, None)
    assert invoked_models == ["invoked"]

    status = handlers.api_handler(
        {"httpMethod": "GET", "resource": "/jobs/{jobId}", "pathParameters": {"jobId": job_id}},
        None,
    )
    assert status["statusCode"] == 200
    assert json.loads(status["body"])["resultUrl"] == "https://s3.example.invalid/results"


def test_invalid_upload_is_rejected_without_persisting_its_content(
    aws_fakes: tuple[FakeTable, FakeS3, list[str]],
) -> None:
    table, s3_client, _ = aws_fakes
    created = handlers.api_handler(_create_event(_job_payload()), None)
    job_id = json.loads(created["body"])["jobId"]
    s3_client.upload = b"not-json"

    handlers.process_upload_handler(
        {"Records": [{"s3": {"object": {"key": f"uploads/{job_id}/activity.json"}}}]},
        None,
    )

    assert table.item["status"] == "REJECTED"
    assert table.item["errorCode"] == "invalid_activity"
    assert not s3_client.objects


def test_unexpected_processor_failure_marks_job_failed_and_still_surfaces_error(
    aws_fakes: tuple[FakeTable, FakeS3, list[str]],
) -> None:
    table, s3_client, _ = aws_fakes
    created = handlers.api_handler(_create_event(_job_payload()), None)
    job_id = json.loads(created["body"])["jobId"]
    s3_client.get_object_error = RuntimeError("storage unavailable")

    event = {"Records": [{"s3": {"object": {"key": f"uploads/{job_id}/activity.json"}}}]}
    for attempt in range(3):
        with pytest.raises(RuntimeError, match="storage unavailable"):
            handlers.process_upload_handler(event, None)
        expected_status = "FAILED" if attempt == 2 else "RETRYING"
        assert table.item["status"] == expected_status

    assert table.item["errorCode"] == "processing_failed"


def test_export_route_revalidates_edits_and_uses_confirmed_experience_facts(
    aws_fakes: tuple[FakeTable, FakeS3, list[str]],
) -> None:
    table, s3_client, _ = aws_fakes
    created = handlers.api_handler(_create_event(_job_payload()), None)
    job_id = json.loads(created["body"])["jobId"]
    s3_client.upload = ACTIVITY.read_bytes()
    handlers.process_upload_handler(
        {"Records": [{"s3": {"object": {"key": f"uploads/{job_id}/activity.json"}}}]},
        None,
    )
    saved = json.loads(s3_client.objects[table.item["resultKey"]]["Body"])
    edited = saved["output"]
    edited["experience"]["company"] = "Unconfirmed company"

    response = handlers.api_handler(
        {
            "httpMethod": "POST",
            "resource": "/jobs/{jobId}/export",
            "pathParameters": {"jobId": job_id},
            "body": json.dumps({"output": edited}),
        },
        None,
    )

    body = json.loads(response["body"])
    assert response["statusCode"] == 200
    assert body["exportAllowed"] is True
    assert "Unconfirmed company" not in body["markdown"]
    assert _job_payload()["company"] in body["markdown"]
    assert not any(token in body["markdown"] for token in ("pr-171", "repo-alpha", "http://", "https://"))
    assert body["violations"] == []


def test_export_route_withholds_markdown_when_edited_content_fails_the_gate(
    aws_fakes: tuple[FakeTable, FakeS3, list[str]],
) -> None:
    table, s3_client, _ = aws_fakes
    created = handlers.api_handler(_create_event(_job_payload()), None)
    job_id = json.loads(created["body"])["jobId"]
    s3_client.upload = ACTIVITY.read_bytes()
    handlers.process_upload_handler(
        {"Records": [{"s3": {"object": {"key": f"uploads/{job_id}/activity.json"}}}]},
        None,
    )
    saved = json.loads(s3_client.objects[table.item["resultKey"]]["Body"])
    edited = saved["output"]
    edited["experience"]["bullets"][0]["text"] += " improving results by 40%"

    response = handlers.api_handler(
        {
            "httpMethod": "POST",
            "resource": "/jobs/{jobId}/export",
            "pathParameters": {"jobId": job_id},
            "body": json.dumps({"output": edited}),
        },
        None,
    )

    body = json.loads(response["body"])
    assert response["statusCode"] == 422
    assert body["exportAllowed"] is False
    assert any("unsupported-figure" in issue for issue in body["violations"])
    assert "markdown" not in body
