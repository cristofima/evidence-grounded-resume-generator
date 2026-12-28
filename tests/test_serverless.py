from __future__ import annotations

import io
import json
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError

from conftest import raw_context
from evidence_grounded_resume_generator.evidence.activity import InputError, load_activity
from evidence_grounded_resume_generator.evidence.context import build_context
from evidence_grounded_resume_generator.evaluation.matrix import load_scenario
from evidence_grounded_resume_generator.evidence.ledger import Ledger
from evidence_grounded_resume_generator.generation.strategies import STRATEGIES, run_workflow
from evidence_grounded_resume_generator.models.base import ModelResponse, ProviderError
from evidence_grounded_resume_generator.models.deadline import Deadline, TimeLimitError
from evidence_grounded_resume_generator.models.simulated import SimulatedProvider
from evidence_grounded_resume_generator.serverless import export_checks, handlers
from evidence_grounded_resume_generator.serverless import ledger_store
from evidence_grounded_resume_generator.serverless.jobs import (
    JobRequestError,
    job_item,
    parse_job_request,
    request_from_item,
    run_job,
)
from evidence_grounded_resume_generator.serverless.ledger_store import (LedgerConflict, LedgerStore, LedgerStoreError,
                                                                         StoredLedger)

ROOT = Path(__file__).resolve().parent.parent
ACTIVITY = ROOT / "samples" / "d1-clear-initiative.activity.json"
SCENARIO = ROOT / "samples" / "d1-clear-initiative.scenario.json"
JOB_ID = "a" * 32


class FakeTable:
    def __init__(self) -> None:
        self.item: dict[str, Any] | None = None
        self.export_claims: set[str] = set()

    def put_item(self, *, Item: dict[str, Any], **kwargs: Any) -> None:
        if Item["jobId"].startswith("export#"):
            if Item["jobId"] in self.export_claims:
                raise ClientError({"Error": {"Code": "ConditionalCheckFailedException"}}, "PutItem")
            self.export_claims.add(Item["jobId"])
            return
        self.item = Item

    def get_item(self, *, Key: dict[str, str], ConsistentRead: bool = False) -> dict[str, Any]:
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

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if self.get_object_error:
            raise self.get_object_error
        stored = self.objects.get(Key)
        body = stored["Body"] if stored else self.upload
        return {"Body": io.BytesIO(body), "LastModified": self.head_object(Bucket=Bucket, Key=Key)["LastModified"]}

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        return {"LastModified": self.objects.get(Key, {}).get("LastModified", datetime.now(timezone.utc))}

    def put_object(self, **kwargs: Any) -> None:
        if kwargs.get("IfNoneMatch") == "*" and kwargs["Key"] in self.objects:
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
        kwargs["LastModified"] = datetime.now(timezone.utc)
        self.objects[kwargs["Key"]] = kwargs

    def list_objects_v2(self, *, Bucket: str, Prefix: str, MaxKeys: int = 1000) -> dict[str, Any]:
        keys = sorted(key for key in self.objects if key.startswith(Prefix))[:MaxKeys]
        return {"KeyCount": len(keys), "Contents": [
            {"Key": key, "LastModified": self.objects[key]["LastModified"]} for key in keys]}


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


class _SemanticJudge(SimulatedProvider):
    def __init__(self) -> None:
        super().__init__()
        self.checks = 0
        self.error: Exception | None = None

    def _judge(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.checks += 1
        if self.error:
            raise self.error
        claims = [("figure", "by 30%"), ("scope", "in production")]
        return {"items": [{"item": item["item"], "claims": [
            {"category": category, "phrase": phrase, "quote": "", "supported": False}
            for category, phrase in claims if phrase in item["text"]]} for item in payload["items"]]}


@pytest.mark.parametrize("strategy", ["single", "workflow"])
def test_serverless_generation_judges_first_and_final_output(strategy: str) -> None:
    judge = _SemanticJudge()
    result = run_job(ACTIVITY.read_bytes(), parse_job_request({**_job_payload(), "strategy": strategy}),
                     SimulatedProvider(), JOB_ID, judge=judge)
    assert result["exportAllowed"] and result["judgeModel"] == judge.model_id
    assert judge.checks >= 2
    assert "not-judged" not in str(result["warnings"])


def test_async_export_blocks_an_edited_summary_then_validates_exact_correction(
    aws_fakes: tuple[FakeTable, FakeS3, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    table, s3, _ = aws_fakes
    judge = _SemanticJudge()
    monkeypatch.setenv("BEDROCK_JUDGE_MODEL_ID", "test-judge")
    monkeypatch.setattr(handlers, "BedrockProvider", lambda *args, **kwargs: judge)
    owner = {"identity": {"userArn": "owner"}}
    created = handlers.api_handler({**_create_event(_job_payload()), "requestContext": owner}, None)
    job_id = json.loads(created["body"])["jobId"]
    s3.upload = ACTIVITY.read_bytes()
    s3.put_object(Key=f"uploads/{job_id}/activity.json", Body=s3.upload)
    handlers._process_claimed_upload(job_id, Deadline(lambda: float("inf")))
    output = json.loads(s3.objects[f"results/{job_id}.json"]["Body"])["output"]

    def submit(text: str) -> str:
        result = handlers.api_handler({"httpMethod": "POST", "resource": "/jobs/{jobId}/export",
            "pathParameters": {"jobId": job_id}, "requestContext": owner,
            "body": json.dumps({"output": {**output, "professionalSummary": text}})}, None)
        assert result["statusCode"] == 202 and "markdown" not in result["body"]
        return json.loads(result["body"])["validationId"]

    def read(validation_id: str, identity: dict[str, Any] = owner) -> tuple[int, dict[str, Any]]:
        result = handlers.api_handler({"httpMethod": "GET", "resource": "/jobs/{jobId}/export/{validationId}",
            "pathParameters": {"jobId": job_id, "validationId": validation_id}, "requestContext": identity}, None)
        return result["statusCode"], json.loads(result["body"])

    def process(validation_id: str) -> None:
        key = f"export-checks/{job_id}/{validation_id}/edit.json"
        handlers.process_upload_handler({"Records": [{"s3": {"object": {"key": key}}}]}, None)

    invalid = submit("Improved release throughput by 30%.")
    assert read(invalid) == (200, {"status": "PENDING"})
    assert read(invalid, {"identity": {"userArn": "other"}})[0] == 404
    process(invalid)
    _, rejected = read(invalid)
    assert rejected["status"] == "REJECTED" and "unsupported-figure" in str(rejected["violations"])
    assert rejected["bulletFindings"] == []
    assert "markdown" not in rejected
    checks = judge.checks
    assert submit("Improved release throughput by 30%.") == invalid
    process(invalid)  # duplicate S3 delivery must not repeat a paid call
    assert judge.checks == checks

    bullet = output["experience"]["bullets"][0]
    original_ids = bullet["evidenceIds"]
    bullet["evidenceIds"] = ["commit-99999"]
    invalid_citation = submit("Built automated releases.")
    bullet["evidenceIds"] = original_ids
    process(invalid_citation)
    _, gate_rejected = read(invalid_citation)
    assert gate_rejected["status"] == "REJECTED" and "unknown-evidence-id" in str(gate_rejected["violations"])
    assert "markdown" not in gate_rejected and judge.checks == checks

    near_expiry = submit("Automated release checks.")
    now = datetime.now(timezone.utc).timestamp()
    with monkeypatch.context() as clock:
        clock.setattr(export_checks, "_now", lambda: now + export_checks.WAIT_SECONDS - 10)
        process(near_expiry)
        assert read(near_expiry) == (200, {"status": "FAILED", "error": "time_limit"})
        assert judge.checks == checks

    valid = submit(output["professionalSummary"] or "Built a deployment pipeline.")
    process(valid)
    _, accepted = read(valid)
    assert invalid != valid and accepted["status"] == "SUCCEEDED"
    assert "30%" not in accepted["markdown"] and accepted["metrics"]["invocations"] >= 1

    warning = submit("Built a deployment pipeline in production.")
    process(warning)
    _, warned = read(warning)
    assert warned["status"] == "SUCCEEDED" and "unsupported-scope" in str(warned["warnings"])

    failed = submit("Improved deployment automation.")
    judge.error = ProviderError("fake provider failure")
    process(failed)
    assert read(failed) == (200, {"status": "FAILED", "error": "judge_failed"})

    stale = submit("Improved automated releases.")
    judge.error = None
    s3.put_object(Key=f"uploads/{job_id}/activity.json", Body=s3.upload + b"\n")
    process(stale)
    assert read(stale) == (200, {"status": "FAILED", "error": "regenerate_for_export"})

    expired = submit("Built automated releases.")
    monkeypatch.setattr(export_checks, "_now", lambda: datetime.now(timezone.utc).timestamp() + 1201)
    assert read(expired) == (200, {"status": "FAILED", "error": "time_limit"})


def test_job_request_rejects_unknown_fields_and_invalid_periods() -> None:
    payload = _job_payload()
    with pytest.raises(JobRequestError, match="invalid_request"):
        parse_job_request({**payload, "accountId": "not-allowed"})
    with pytest.raises(JobRequestError, match="invalid_period"):
        parse_job_request({**payload, "start": "2027-01", "end": "2026-01"})


def test_job_options_are_validated_like_the_local_scenario_and_survive_the_stored_item() -> None:
    options = {"focus": "  platform work ", "maxBullets": 5, "maxTriageBatches": 3, "reviewer": True}
    request = parse_job_request({**_job_payload(), "strategy": "workflow", **options})
    assert (request.focus, request.max_bullets, request.max_triage_batches, request.reviewer) == (
        "platform work", 5, 3, True)

    item = job_item(JOB_ID, request, "2026-12-19T00:00:00+00:00", 1)
    item["maxBullets"], item["maxTriageBatches"] = Decimal(5), Decimal(3)  # DynamoDB hands numbers back as Decimal
    assert request_from_item(item) == request

    whole = parse_job_request({**_job_payload(), "maxBullets": 5.0, "maxTriageBatches": 3.0})
    assert (type(whole.max_bullets), type(whole.max_triage_batches)) == (int, int)  # a float cannot be stored in DynamoDB
    with pytest.raises(InputError) as local:
        build_context(load_activity(ACTIVITY.read_bytes()), company="c", role="r", start="2026-01", end="2026-03",
                      max_bullets=13)
    with pytest.raises(JobRequestError) as remote:
        parse_job_request({**_job_payload(), "maxBullets": 13})
    assert remote.value.detail == local.value.problems[0]
    for bad in ({"maxTriageBatches": 0}, {"maxTriageBatches": 21}, {"focus": "x" * 2001}, {"reviewer": "yes"}):
        with pytest.raises(JobRequestError, match="invalid_request"):
            parse_job_request({**_job_payload(), **bad})
    with pytest.raises(JobRequestError, match="invalid_request"):  # the reviewer belongs to the workflow only
        parse_job_request({**_job_payload(), "strategy": "single", "reviewer": True})


def test_a_job_with_focus_a_ceiling_and_a_reviewer_gives_the_local_result() -> None:
    scenario = load_scenario(SCENARIO)
    payload = {**_job_payload(), "strategy": "workflow", "focus": "Reliability of the platform", "maxBullets": 4,
               "reviewer": True}
    raw_activity = ACTIVITY.read_bytes()
    context = build_context(
        load_activity(raw_activity), company=scenario["company"], role=scenario["role"], start=scenario["start"],
        end=scenario["end"], today=date.today(), nonce=JOB_ID[:8], focus=payload["focus"], max_bullets=4)
    expected = run_workflow(context, SimulatedProvider(), SimulatedProvider())

    actual = run_job(raw_activity, parse_job_request(payload), SimulatedProvider(), JOB_ID,
                     reviewer=SimulatedProvider())

    assert actual["status"] == expected.status and actual["output"] == expected.output
    assert actual["options"] == {"focus": payload["focus"], "maxBullets": 4, "maxTriageBatches": 8}
    assert actual["reviewerModel"] == SimulatedProvider().model_id
    assert len(actual["output"]["experience"]["bullets"]) <= 4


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


def test_the_api_names_the_limit_of_an_invalid_option_and_needs_a_configured_reviewer(
    aws_fakes: tuple[FakeTable, FakeS3, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    table, s3_client, invoked = aws_fakes
    refused = handlers.api_handler(_create_event({**_job_payload(), "maxBullets": 13}), None)
    assert refused["statusCode"] == 400
    assert json.loads(refused["body"]) == {"error": "invalid_request", "detail": "max_bullets must be between 1 and 12"}

    workflow = {**_job_payload(), "strategy": "workflow", "reviewer": True, "focus": "Reliability", "maxBullets": 4}
    unconfigured = handlers.api_handler(_create_event(workflow), None)
    assert unconfigured["statusCode"] == 400 and json.loads(unconfigured["body"])["error"] == "reviewer_not_configured"
    assert table.item is None or "reviewer" not in table.item

    monkeypatch.setenv("BEDROCK_REVIEWER_MODEL_ID", "reviewer-model")
    job_id = json.loads(handlers.api_handler(_create_event(workflow), None)["body"])["jobId"]
    s3_client.upload = ACTIVITY.read_bytes()
    handlers.process_upload_handler({"Records": [{"s3": {"object": {"key": f"uploads/{job_id}/activity.json"}}}]}, None)

    result = json.loads(s3_client.objects[table.item["resultKey"]]["Body"])
    assert table.item["status"] == "SUCCEEDED" and invoked == ["invoked", "invoked"]  # the model and the reviewer
    assert result["options"]["maxBullets"] == 4 and result["options"]["focus"] == "Reliability"


class _Clock:
    """A Lambda context whose remaining time drops once `calls` checks have passed."""

    def __init__(self, calls: int) -> None:
        self.checks, self.calls = 0, calls

    def get_remaining_time_in_millis(self) -> int:
        self.checks += 1
        return 900_000 if self.checks <= self.calls else 10_000


def test_a_job_that_runs_out_of_time_ends_as_time_limit_keeps_its_progress_and_is_not_retried(
    ledger_fakes: Any,
) -> None:
    table, s3_client, client, invoked = ledger_fakes
    created = handlers.api_handler(_create_event({**_job_payload(), "strategy": "workflow", "ledgerId": "candidate-1"}),
                                   None)
    job_id = json.loads(created["body"])["jobId"]
    event = {"Records": [{"s3": {"object": {"key": f"uploads/{job_id}/activity.json"}}}]}

    handlers.process_upload_handler(event, _Clock(calls=1))  # the triage runs; the next call finds no time

    assert table.item["status"] == "FAILED" and table.item["errorCode"] == "time_limit"
    assert table.item["attemptCount"] == 1  # a retry would meet the same limit, so the job is not released
    result = json.loads(s3_client.objects[table.item["resultKey"]]["Body"])
    assert result["status"] == "error" and result["triage"] and result["ledger"]["saved"] is True
    assert invoked == ["invoked"]  # the provider was built, and no call was made after the budget ran out

    handlers.process_upload_handler(event, None)  # the same event again does nothing
    assert table.item["status"] == "FAILED"


class _Echo:
    model_id = "echo"

    def invoke(self, *, stage: str, system: str, user: str, schema: dict[str, Any] | None = None,
               max_tokens: int = 4000, temperature: float = 0.0) -> ModelResponse:
        return ModelResponse("{}", 0, 0, 0.0)


def test_the_deadline_stops_every_provider_it_wraps_before_the_call_not_after() -> None:
    remaining = [900_000.0]
    deadline = Deadline(lambda: remaining[0], margin_ms=60_000)
    wrapped, reviewer = deadline.wrap(_Echo()), deadline.wrap(_Echo())
    assert wrapped.model_id == "echo"

    assert wrapped.invoke(stage="triage", system="s", user="{}").text == "{}"  # time left: the call is made
    remaining[0] = 59_999.0
    for provider in (wrapped, reviewer):
        with pytest.raises(TimeLimitError):
            provider.invoke(stage="writer", system="s", user="{}")
    assert deadline.exceeded is True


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
    edited["experience"]["bullets"][0]["text"] += " described at https://example.invalid"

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
    assert any("blocked-identifier" in issue for issue in body["violations"])
    finding = next(item for item in body["bulletFindings"] if item["code"] == "blocked-identifier")
    assert finding["bulletIndex"] == 0 and finding["severity"] == "error"
    assert finding["display"] in body["violations"]
    assert "markdown" not in body


class FakeDynamoClient:
    """The low-level DynamoDB calls the ledger store makes, over typed items kept in memory."""

    def __init__(self, unprocessed_once: int = 0) -> None:
        self.items: dict[tuple[str, str], dict[str, Any]] = {}
        self.unprocessed_once = unprocessed_once
        self.batch_calls = 0
        self.hide_on_query = 0  # items a query leaves out, as when a save deletes them mid-read
        self.fail_writes = False

    @staticmethod
    def _key(key: dict[str, Any]) -> tuple[str, str]:
        return key["ledgerId"]["S"], key["item"]["S"]

    def get_item(self, *, TableName: str, Key: dict[str, Any], ConsistentRead: bool) -> dict[str, Any]:
        item = self.items.get(self._key(Key))
        return {"Item": dict(item)} if item else {}

    def put_item(self, *, TableName: str, Item: dict[str, Any], ConditionExpression: str,
                 ExpressionAttributeNames: dict[str, str] | None = None,
                 ExpressionAttributeValues: dict[str, Any] | None = None) -> None:
        current = self.items.get(self._key(Item))
        if ConditionExpression == "attribute_not_exists(ledgerId)":
            failed = current is not None
        else:
            failed = current is None or current["revision"] != (ExpressionAttributeValues or {})[":read"]
        if failed:
            raise ClientError({"Error": {"Code": "ConditionalCheckFailedException"}}, "PutItem")
        self.items[self._key(Item)] = Item

    def get_paginator(self, name: str) -> Any:
        client = self

        class Paginator:
            def paginate(self, **kwargs: Any) -> list[dict[str, Any]]:
                values = kwargs["ExpressionAttributeValues"]
                found = [item for (pk, sk), item in sorted(client.items.items())
                         if pk == values[":id"]["S"] and sk.startswith(values[":prefix"]["S"])]
                if client.hide_on_query:
                    found, client.hide_on_query = found[1:], client.hide_on_query - 1
                return [{"Items": found[start:start + 2]} for start in range(0, len(found), 2)] or [{"Items": []}]

        return Paginator()

    def batch_write_item(self, *, RequestItems: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        self.batch_calls += 1
        if self.fail_writes:
            raise ClientError({"Error": {"Code": "ProvisionedThroughputExceededException"}}, "BatchWriteItem")
        (table, requests), = RequestItems.items()
        assert len(requests) <= 25
        held, requests = requests[:self.unprocessed_once], requests[self.unprocessed_once:]
        self.unprocessed_once = 0
        for request in requests:
            if "PutRequest" in request:
                item = request["PutRequest"]["Item"]
                self.items[self._key(item)] = item
            else:
                self.items.pop(self._key(request["DeleteRequest"]["Key"]), None)
        return {"UnprocessedItems": {table: held} if held else {}}


def _d1_ledger() -> Ledger:
    ledger = Ledger()
    ctx = ledger.prime(raw_context("d1-clear-initiative"), "simulated|key|vacancy")
    result = STRATEGIES["single"](ctx, SimulatedProvider())
    ledger.record_run(ctx, "simulated|key|vacancy", result.triage, result.questions, result.clarified,
                      result.ledger_themes)
    return ledger


def test_the_ledger_round_trips_through_dynamodb_in_chunks_and_drops_the_old_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ledger_store, "CHUNK_CHARS", 50)
    client, ledger = FakeDynamoClient(), _d1_ledger()
    store = LedgerStore(client, "ledgers", sleep=lambda _: None)
    assert store.load("candidate-1") == StoredLedger(Ledger(), None, False)

    assert store.save("candidate-1", ledger, None, expires_at=1_900_000_000) == 1
    stored = store.load("candidate-1")
    loaded, revision = stored.ledger, stored.revision
    assert revision == 1 and loaded.to_dict() == ledger.to_dict() and stored.kept is False
    assert sum("triage#" in sk for _, sk in client.items) > 1
    assert all(item["expiresAt"] == {"N": "1900000000"} for item in client.items.values())

    loaded.answer(loaded.pending()[0]["id"], skip=True)
    assert store.save("candidate-1", loaded, revision, expires_at=None) == 2
    assert all(sk == "META" or sk.startswith("r00000002-") for _, sk in client.items)
    assert all("expiresAt" not in item for item in client.items.values())
    assert store.load("candidate-1").ledger.to_dict() == loaded.to_dict() and store.load("candidate-1").kept


def test_a_concurrent_ledger_save_is_refused_without_touching_the_winner() -> None:
    client = FakeDynamoClient()
    store = LedgerStore(client, "ledgers", sleep=lambda _: None)
    store.save("candidate-1", _d1_ledger(), None, None)
    revision = store.load("candidate-1").revision
    first, second = store.load("candidate-1").ledger, store.load("candidate-1").ledger
    first.answer(first.pending()[0]["id"], skip=True)
    store.save("candidate-1", first, revision, None)
    winner = {sk for _, sk in client.items}
    with pytest.raises(LedgerConflict):
        store.save("candidate-1", second, revision, None)
    assert {sk for _, sk in client.items} == winner  # the loser removed its own items and no other
    assert store.load("candidate-1").ledger.to_dict() == first.to_dict()


def test_unprocessed_ledger_writes_are_resent_with_backoff() -> None:
    client, waits = FakeDynamoClient(unprocessed_once=3), []
    LedgerStore(client, "ledgers", sleep=waits.append).save("candidate-1", _d1_ledger(), None, None)
    assert waits == [0.05] and client.batch_calls >= 2
    assert LedgerStore(client, "ledgers").load("candidate-1").revision == 1


def test_job_request_accepts_only_a_safe_ledger_id() -> None:
    request = parse_job_request({**_job_payload(), "ledgerId": "candidate-1", "keepLedger": True})
    assert request.ledger_id == "candidate-1" and request.keep_ledger is True
    for bad in ("Candidate", "../x", "", "a" * 65):
        with pytest.raises(JobRequestError, match="invalid_request"):
            parse_job_request({**_job_payload(), "ledgerId": bad})


def test_jobs_with_a_ledger_reuse_the_triage_and_export_with_the_confirmed_answers(
    aws_fakes: tuple[FakeTable, FakeS3, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    table, s3_client, _ = aws_fakes
    client = FakeDynamoClient()
    store = LedgerStore(client, "ledgers", sleep=lambda _: None)
    monkeypatch.setattr(handlers, "_ledger_store", lambda: store)
    s3_client.upload = ACTIVITY.read_bytes()

    def run() -> dict[str, Any]:
        created = handlers.api_handler(_create_event({**_job_payload(), "ledgerId": "candidate-1"}), None)
        job_id = json.loads(created["body"])["jobId"]
        handlers.process_upload_handler(
            {"Records": [{"s3": {"object": {"key": f"uploads/{job_id}/activity.json"}}}]}, None)
        return {"jobId": job_id, **json.loads(s3_client.objects[table.item["resultKey"]]["Body"])}

    first = run()
    assert first["ledger"]["saved"] is True and first["ledger"]["pendingQuestions"]
    assert "triage" in first["metrics"]["latencyMsByStage"]
    assert all("expiresAt" in item for item in client.items.values())

    partition = f"{handlers._caller({})}#candidate-1"
    stored = store.load(partition)
    stored.ledger.answer(stored.ledger.pending()[0]["id"], text="Cut review time from 2 days to 4 hours.")
    store.save(partition, stored.ledger, stored.revision, None)

    second = run()
    assert "triage" not in second["metrics"]["latencyMsByStage"] and second["candidateFacts"]
    assert any("4 hours" in bullet["text"] for bullet in second["output"]["experience"]["bullets"])
    response = handlers.api_handler({
        "httpMethod": "POST", "resource": "/jobs/{jobId}/export", "pathParameters": {"jobId": second["jobId"]},
        "body": json.dumps({"output": second["output"]})}, None)
    assert response["statusCode"] == 200 and "4 hours" in json.loads(response["body"])["markdown"]


def _ledger_job(table: FakeTable, s3_client: FakeS3, extra: dict[str, Any], caller: str = "") -> dict[str, Any]:
    event = _create_event({**_job_payload(), "ledgerId": "candidate-1", **extra})
    if caller:
        event["requestContext"] = {"identity": {"userArn": caller}}
    job_id = json.loads(handlers.api_handler(event, None)["body"])["jobId"]
    handlers.process_upload_handler({"Records": [{"s3": {"object": {"key": f"uploads/{job_id}/activity.json"}}}]}, None)
    result = json.loads(s3_client.objects.get(table.item.get("resultKey", ""), {"Body": "{}"})["Body"])
    return {**result, "jobStatus": table.item["status"], "errorCode": table.item.get("errorCode")}


@pytest.fixture
def ledger_fakes(aws_fakes: tuple[FakeTable, FakeS3, list[str]], monkeypatch: pytest.MonkeyPatch) -> Any:
    table, s3_client, invoked = aws_fakes
    client = FakeDynamoClient()
    monkeypatch.setattr(handlers, "_ledger_store", lambda: LedgerStore(client, "ledgers", sleep=lambda _: None))
    s3_client.upload = ACTIVITY.read_bytes()
    return table, s3_client, client, invoked


def test_a_read_that_races_a_save_is_read_again_and_refused_if_it_keeps_racing() -> None:
    client = FakeDynamoClient()
    store = LedgerStore(client, "ledgers", sleep=lambda _: None)
    store.save("candidate-1", _d1_ledger(), None, None)
    client.hide_on_query = 1
    assert store.load("candidate-1").ledger.to_dict() == _d1_ledger().to_dict()
    client.hide_on_query = 99
    with pytest.raises(LedgerStoreError):
        store.load("candidate-1")


def test_an_expired_ledger_is_read_as_empty_and_replaced() -> None:
    client = FakeDynamoClient()
    LedgerStore(client, "ledgers").save("candidate-1", _d1_ledger(), None, expires_at=100)
    later = LedgerStore(client, "ledgers", now=lambda: 200.0)
    stored = later.load("candidate-1")
    assert stored.ledger == Ledger() and stored.revision == 1 and not stored.kept
    later.save("candidate-1", stored.ledger, stored.revision, None)
    assert later.load("candidate-1").ledger == Ledger()


def test_an_item_too_large_for_dynamodb_is_refused_before_anything_is_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ledger_store, "MAX_ITEM_BYTES", 200)
    client = FakeDynamoClient()
    with pytest.raises(LedgerStoreError):
        LedgerStore(client, "ledgers").save("candidate-1", _d1_ledger(), None, None)
    assert client.items == {}


def test_a_kept_ledger_stays_kept_until_a_job_says_otherwise(ledger_fakes: Any) -> None:
    table, s3_client, client, _ = ledger_fakes
    assert _ledger_job(table, s3_client, {"keepLedger": True})["ledger"]["kept"] is True
    assert _ledger_job(table, s3_client, {})["ledger"]["kept"] is True
    assert all("expiresAt" not in item for item in client.items.values())
    assert _ledger_job(table, s3_client, {"keepLedger": False})["ledger"]["kept"] is False
    assert all("expiresAt" in item for item in client.items.values())


def test_the_same_ledger_id_of_another_caller_names_another_ledger(ledger_fakes: Any) -> None:
    table, s3_client, client, _ = ledger_fakes
    first = _ledger_job(table, s3_client, {}, caller="arn:aws:iam::111111111111:user/one")
    other = _ledger_job(table, s3_client, {}, caller="arn:aws:iam::111111111111:user/two")
    assert "triage" in first["metrics"]["latencyMsByStage"] and "triage" in other["metrics"]["latencyMsByStage"]
    assert other["candidateFacts"] == [] and len({pk for pk, _ in client.items}) == 2


def test_a_ledger_that_cannot_be_stored_is_reported_without_running_the_job_again(ledger_fakes: Any) -> None:
    table, s3_client, client, invoked = ledger_fakes
    client.fail_writes = True
    result = _ledger_job(table, s3_client, {})
    assert result["jobStatus"] == "SUCCEEDED" and result["ledger"] == {"saved": False, "error": "ledger_store_error"}
    assert invoked == ["invoked"]


def test_a_corrupt_stored_ledger_rejects_the_job_as_an_invalid_ledger(ledger_fakes: Any) -> None:
    table, s3_client, client, invoked = ledger_fakes
    partition = f"{handlers._caller({})}#candidate-1"
    for sort_key, data in (("META", None), ("r00000001-abc#triage#000000", "{not json")):
        item = {"ledgerId": {"S": partition}, "item": {"S": sort_key}}
        item |= ({"version": {"N": "2"}, "revision": {"N": "1"}, "token": {"S": "abc"}, "items": {"N": "1"}}
                 if data is None else {"data": {"S": data}})
        client.items[(partition, sort_key)] = item
    result = _ledger_job(table, s3_client, {})
    assert result["jobStatus"] == "REJECTED" and result["errorCode"] == "invalid_ledger" and invoked == []


def _ledger_call(method: str, resource: str, body: Any = None, ledger_id: str = "candidate-1",
                 caller: str = "") -> dict[str, Any]:
    event: dict[str, Any] = {"httpMethod": method, "resource": resource, "pathParameters": {"ledgerId": ledger_id}}
    if body is not None:
        event["body"] = json.dumps(body)
    if caller:
        event["requestContext"] = {"identity": {"userArn": caller}}
    response = handlers.api_handler(event, None)
    return {"status": response["statusCode"], **json.loads(response["body"])}


QUESTIONS, ANSWERS = "/ledgers/{ledgerId}/questions", "/ledgers/{ledgerId}/answers"


def test_questions_are_read_and_answered_through_the_api_and_the_next_job_uses_the_answer(
    ledger_fakes: Any,
) -> None:
    table, s3_client, _, _ = ledger_fakes
    _ledger_job(table, s3_client, {})

    listed = _ledger_call("GET", QUESTIONS)
    assert listed["status"] == 200 and listed["pending"] == len(listed["questions"]) > 0
    assert all("themeId" in question for question in listed["questions"]) and listed["themes"]
    assert all(question["anchor"]["title"] for question in listed["questions"])  # the candidate sees which work
    assert all(theme["evidenceIds"] for theme in listed["themes"])
    first = listed["questions"][0]["id"]

    answered = _ledger_call("POST", ANSWERS, {"answers": [{"id": first, "text": "Cut review time from 2 days to 4 hours."}]})
    assert answered["status"] == 200 and answered["recorded"] == 1 and answered["pending"] == listed["pending"] - 1
    kept = next(q for q in _ledger_call("GET", QUESTIONS)["questions"] if q["id"] == first)
    assert kept["status"] == "answered" and "4 hours" in kept["answer"]["text"]

    second = _ledger_job(table, s3_client, {})
    assert any("4 hours" in bullet["text"] for bullet in second["output"]["experience"]["bullets"])


def test_a_rejected_answer_changes_nothing_and_says_which_one_is_wrong(ledger_fakes: Any) -> None:
    table, s3_client, _, _ = ledger_fakes
    _ledger_job(table, s3_client, {})
    first = _ledger_call("GET", QUESTIONS)["questions"][0]["id"]

    for answers in ([{"id": first, "text": "ok"}, {"id": "q-999", "text": "x"}],
                    [{"id": first, "text": "x" * 301}], [{"text": "no id"}]):
        refused = _ledger_call("POST", ANSWERS, {"answers": answers})
        assert refused["status"] == 422 and refused["error"] == "invalid_answers" and refused["problems"]
    assert _ledger_call("POST", ANSWERS, {"answers": [], "extra": 1})["status"] == 400
    assert _ledger_call("POST", ANSWERS, {"answers": "x"})["status"] == 422
    after = _ledger_call("GET", QUESTIONS)
    assert after["pending"] == len(after["questions"])  # not even the valid first answer was kept


def test_a_ledger_is_only_visible_to_its_caller_and_only_under_a_valid_id(ledger_fakes: Any) -> None:
    table, s3_client, _, _ = ledger_fakes
    _ledger_job(table, s3_client, {}, caller="arn:aws:iam::111111111111:user/one")
    assert _ledger_call("GET", QUESTIONS, caller="arn:aws:iam::111111111111:user/one")["status"] == 200
    for other in (_ledger_call("GET", QUESTIONS, caller="arn:aws:iam::111111111111:user/two"),
                  _ledger_call("GET", QUESTIONS, ledger_id="candidate-2", caller="arn:aws:iam::111111111111:user/one"),
                  _ledger_call("GET", QUESTIONS, ledger_id="../x"),
                  _ledger_call("POST", ANSWERS, {"answers": []}, caller="arn:aws:iam::111111111111:user/two")):
        assert other["status"] == 404 and other["error"] == "ledger_not_found"


def test_a_lost_race_or_a_failing_store_is_reported_and_leaves_the_ledger(
    ledger_fakes: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    table, s3_client, client, _ = ledger_fakes
    _ledger_job(table, s3_client, {})
    first = _ledger_call("GET", QUESTIONS)["questions"][0]["id"]
    real = handlers._ledger_store()

    class Refusing(LedgerStore):
        def __init__(self, error: Exception) -> None:
            super().__init__(client, "ledgers")
            self.error = error

        def save(self, *args: Any, **kwargs: Any) -> int:
            raise self.error

    for failure, status, code in ((LedgerConflict("raced"), 409, "ledger_conflict"),
                                  (LedgerStoreError("down"), 500, "ledger_store_error")):
        monkeypatch.setattr(handlers, "_ledger_store", lambda error=failure: Refusing(error))
        refused = _ledger_call("POST", ANSWERS, {"answers": [{"id": first, "text": "x"}]})
        assert (refused["status"], refused["error"]) == (status, code)
    monkeypatch.setattr(handlers, "_ledger_store", lambda: real)
    after = _ledger_call("GET", QUESTIONS)
    assert after["pending"] == len(after["questions"])