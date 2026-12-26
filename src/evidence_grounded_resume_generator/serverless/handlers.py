"""AWS Lambda entry points for the private job API and asynchronous S3 processor."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any
from urllib.parse import unquote_plus

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from ..evidence.activity import InputError, MAX_BYTES
from ..evidence.facts import CandidateFact
from ..evidence.ledger import Ledger
from ..models.base import ModelProvider
from ..models.bedrock import BedrockProvider
from ..models.deadline import Deadline
from . import export_checks
from .jobs import (
    JOB_TTL_SECONDS,
    LEDGER_ID_PATTERN,
    JobRequestError,
    job_item,
    parse_job_request,
    request_from_item,
    run_job,
    validate_edited_output,
)
from .ledger_store import LedgerConflict, LedgerStore, LedgerStoreError, StoredLedger

MAX_JOB_BODY_BYTES = 16 * 1024
MAX_EXPORT_BODY_BYTES = 64 * 1024
MAX_ANSWERS_BODY_BYTES = 32 * 1024
MAX_RESULT_BYTES = 2 * 1024 * 1024
PRESIGNED_POST_SECONDS = 300
PRESIGNED_GET_SECONDS = 60
MAX_PROCESSING_ATTEMPTS = 3
RESULT_PREFIX = "results"
JOB_STATUS = {"ok": "SUCCEEDED", "insufficient_evidence": "INSUFFICIENT_EVIDENCE",
              "violations": "REJECTED", "error": "FAILED"}
UPLOAD_KEY = re.compile(r"^uploads/([0-9a-f]{32})/activity\.json$")


def _table() -> Any:
    return boto3.resource("dynamodb").Table(os.environ["JOBS_TABLE_NAME"])


@lru_cache(maxsize=1)
def _dynamodb_client() -> Any:
    """One client per Lambda environment, reused by warm invocations; standard retries with backoff."""
    return boto3.client("dynamodb", config=Config(retries={"mode": "standard", "max_attempts": 5}))


def _ledger_store() -> LedgerStore:
    return LedgerStore(_dynamodb_client(), os.environ["LEDGER_TABLE_NAME"])


def _s3_client() -> Any:
    return boto3.client("s3")


def _response(status: int, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json", "Cache-Control": "no-store"},
        "body": json.dumps(payload),
    }


def _request_body(event: dict[str, Any], max_bytes: int = MAX_JOB_BODY_BYTES) -> Any:
    body = event.get("body")
    if not isinstance(body, str):
        raise JobRequestError("invalid_request")
    try:
        raw = base64.b64decode(body, validate=True) if event.get("isBase64Encoded") else body.encode("utf-8")
    except (binascii.Error, ValueError) as error:
        raise JobRequestError("invalid_json") from error
    if len(raw) > max_bytes:
        raise JobRequestError("request_too_large")
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise JobRequestError("invalid_json") from error
    return payload


def _caller(event: dict[str, Any]) -> str:
    """A short, stable name for the IAM caller API Gateway authenticated; it scopes the ledgers a job may use."""
    identity = (event.get("requestContext") or {}).get("identity") or {}
    arn = identity.get("userArn") or identity.get("caller") or "local"
    return hashlib.sha256(str(arn).encode("utf-8")).hexdigest()[:16]


def _claim_judge(deadline: Deadline) -> ModelProvider | None:
    model = os.environ.get("BEDROCK_JUDGE_MODEL_ID")
    return deadline.wrap(BedrockProvider(model, region=os.environ.get("AWS_REGION", "us-east-1"))) if model else None


def _create_job(event: dict[str, Any]) -> dict[str, Any]:
    request = parse_job_request(_request_body(event))
    if request.reviewer and not os.environ.get("BEDROCK_REVIEWER_MODEL_ID"):
        raise JobRequestError("reviewer_not_configured")
    job_id = uuid.uuid4().hex
    bucket = os.environ["UPLOAD_BUCKET"]
    key = f"uploads/{job_id}/activity.json"
    client = _s3_client()
    upload = client.generate_presigned_post(
        Bucket=bucket,
        Key=key,
        Fields={"Content-Type": "application/json"},
        Conditions=[
            {"Content-Type": "application/json"},
            ["content-length-range", 1, MAX_BYTES],
        ],
        ExpiresIn=PRESIGNED_POST_SECONDS,
    )
    now = datetime.now(timezone.utc)
    item = job_item(job_id, request, now.isoformat(), int(now.timestamp()) + JOB_TTL_SECONDS, _caller(event))
    if os.environ.get("BEDROCK_JUDGE_MODEL_ID"):
        item["judgeRequired"] = True
    _table().put_item(Item=item)
    return _response(201, {
        "jobId": job_id,
        "status": "WAITING_FOR_UPLOAD",
        "upload": upload,
    })


def _get_job(event: dict[str, Any]) -> dict[str, Any]:
    job_id = (event.get("pathParameters") or {}).get("jobId", "")
    if not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{32}", job_id):
        return _response(404, {"error": "job_not_found"})
    item = _table().get_item(Key={"jobId": job_id}).get("Item")
    if not item:
        return _response(404, {"error": "job_not_found"})
    if item.get("owner", _caller(event)) != _caller(event):
        return _response(404, {"error": "job_not_found"})
    payload: dict[str, Any] = {
        "jobId": job_id,
        "status": item["status"],
        "createdAt": item["createdAt"],
    }
    if item.get("errorCode"):
        payload["error"] = item["errorCode"]
    if item.get("resultKey") == f"{RESULT_PREFIX}/{job_id}.json":
        payload["resultUrl"] = _s3_client().generate_presigned_url(
            "get_object",
            Params={"Bucket": os.environ["UPLOAD_BUCKET"], "Key": item["resultKey"]},
            ExpiresIn=PRESIGNED_GET_SECONDS,
        )
    return _response(200, payload)


def _export_job(event: dict[str, Any]) -> dict[str, Any]:
    job_id = (event.get("pathParameters") or {}).get("jobId", "")
    if not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{32}", job_id):
        return _response(404, {"error": "job_not_found"})
    payload = _request_body(event, MAX_EXPORT_BODY_BYTES)
    if not isinstance(payload, dict) or set(payload) != {"output"}:
        return _response(400, {"error": "invalid_request"})

    table = _table()
    owner = _caller(event)
    item = table.get_item(Key={"jobId": job_id}, ConsistentRead=True).get("Item")
    if not item or item.get("owner", owner) != owner:
        return _response(404, {"error": "job_not_found"})
    result_key = f"{RESULT_PREFIX}/{job_id}.json"
    if item.get("resultKey") != result_key:
        return _response(409, {"error": "job_not_ready"})
    if os.environ.get("BEDROCK_JUDGE_MODEL_ID"):
        if item.get("owner") != owner:
            return _response(409, {"error": "regenerate_for_export"})
        return _response(202, export_checks.submit(_s3_client(), item, payload["output"]))
    if item.get("judgeRequired"):
        return _response(503, {"error": "judge_unavailable"})

    bucket = os.environ["UPLOAD_BUCKET"]
    client = _s3_client()
    result_body = client.get_object(Bucket=bucket, Key=result_key)["Body"].read(MAX_RESULT_BYTES + 1)
    if len(result_body) > MAX_RESULT_BYTES:
        return _response(500, {"error": "stored_result_too_large"})
    result = json.loads(result_body)
    if result.get("judgeModel"):
        return _response(503, {"error": "judge_unavailable"})
    activity_key = f"uploads/{job_id}/activity.json"
    activity = client.get_object(Bucket=bucket, Key=activity_key)["Body"].read(MAX_BYTES + 1)
    if len(activity) > MAX_BYTES:
        return _response(422, {"error": "invalid_activity"})

    request = request_from_item(item)
    triage = result.get("triage")
    if triage is not None and not isinstance(triage, dict):
        raise ValueError("stored triage must be an object")
    facts = tuple(CandidateFact.from_dict(fact) for fact in result.get("candidateFacts", []))
    validation = validate_edited_output(activity, request, triage, payload["output"], job_id, facts)
    return _response(200 if validation["exportAllowed"] else 422, validation)


def _ledger_partition(event: dict[str, Any]) -> str | None:
    """The caller's partition of the ledger named in the path, or None when the name cannot be a ledger ID."""
    ledger_id = (event.get("pathParameters") or {}).get("ledgerId", "")
    if not isinstance(ledger_id, str) or not re.fullmatch(LEDGER_ID_PATTERN, ledger_id):
        return None
    return f"{_caller(event)}#{ledger_id}"


def _ledger_expiry(kept: bool) -> int | None:
    """A kept ledger never expires; any other one expires with the job data, counted from this save."""
    return None if kept else int(datetime.now(timezone.utc).timestamp()) + JOB_TTL_SECONDS


def _questions_payload(ledger: Ledger, ledger_id: str) -> dict[str, Any]:
    """What the review UI shows: each question with the theme of its record, and the themes that have records."""
    owner = {i: theme.id for theme in ledger.themes for i in theme.evidence_ids}
    return {
        "ledgerId": ledger_id,
        "themes": [{"id": t.id, "name": t.name, "system": t.system, "stage": t.stage,
                    "evidenceIds": list(t.evidence_ids)} for t in ledger.themes if t.evidence_ids],
        "questions": [{**q, "themeId": owner.get(q["anchorId"])} for q in ledger.questions],
        "pending": len(ledger.pending()),
    }


def _stored_ledger(partition: str) -> StoredLedger | dict[str, Any]:
    try:
        stored = _ledger_store().load(partition)
    except InputError:
        return _response(422, {"error": "invalid_ledger"})
    except (LedgerStoreError, ClientError):
        return _response(500, {"error": "ledger_store_error"})
    return stored if stored.revision is not None else _response(404, {"error": "ledger_not_found"})


def _get_questions(event: dict[str, Any]) -> dict[str, Any]:
    partition = _ledger_partition(event)
    if partition is None:
        return _response(404, {"error": "ledger_not_found"})
    stored = _stored_ledger(partition)
    if isinstance(stored, dict):
        return stored
    return _response(200, _questions_payload(stored.ledger, partition.split("#", 1)[1]))


def _answer_questions(event: dict[str, Any]) -> dict[str, Any]:
    partition = _ledger_partition(event)
    if partition is None:
        return _response(404, {"error": "ledger_not_found"})
    payload = _request_body(event, MAX_ANSWERS_BODY_BYTES)
    if not isinstance(payload, dict) or set(payload) != {"answers"}:
        return _response(400, {"error": "invalid_request"})
    stored = _stored_ledger(partition)
    if isinstance(stored, dict):
        return stored
    try:
        recorded = stored.ledger.apply_answers(payload["answers"])
    except InputError as error:
        return _response(422, {"error": "invalid_answers", "problems": error.problems})
    try:
        _ledger_store().save(partition, stored.ledger, stored.revision, _ledger_expiry(stored.kept))
    except LedgerConflict:
        return _response(409, {"error": "ledger_conflict"})
    except (LedgerStoreError, ClientError):
        return _response(500, {"error": "ledger_store_error"})
    return _response(200, {"recorded": recorded, **_questions_payload(stored.ledger, partition.split("#", 1)[1])})


def api_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Dispatch only the job and ledger routes; API Gateway enforces AWS_IAM authorization."""
    method = event.get("httpMethod")
    resource = event.get("resource") or event.get("path", "")
    try:
        if method == "POST" and resource.rstrip("/") == "/jobs":
            return _create_job(event)
        if method == "GET" and resource == "/jobs/{jobId}":
            return _get_job(event)
        if method == "POST" and resource == "/jobs/{jobId}/export":
            return _export_job(event)
        if method == "GET" and resource == "/jobs/{jobId}/export/{validationId}":
            path = event.get("pathParameters") or {}
            status, result = export_checks.get(_table(), _s3_client(), path, _caller(event))
            return _response(status, result)
        if method == "GET" and resource == "/ledgers/{ledgerId}/questions":
            return _get_questions(event)
        if method == "POST" and resource == "/ledgers/{ledgerId}/answers":
            return _answer_questions(event)
        return _response(404, {"error": "route_not_found"})
    except JobRequestError as error:
        status = 413 if error.code == "request_too_large" else 400
        return _response(status, {"error": error.code, **({"detail": error.detail} if error.detail else {})})


def _set_job_status(job_id: str, status: str, *, error_code: str | None = None,
                    result_key: str | None = None) -> None:
    names = {"#status": "status"}
    values: dict[str, Any] = {":status": status, ":finished": datetime.now(timezone.utc).isoformat()}
    expression = "SET #status = :status, finishedAt = :finished"
    if error_code:
        values[":error"] = error_code
        expression += ", errorCode = :error"
    if result_key:
        values[":result"] = result_key
        expression += ", resultKey = :result"
    _table().update_item(
        Key={"jobId": job_id},
        UpdateExpression=expression,
        ExpressionAttributeNames=names,
        ExpressionAttributeValues=values,
    )


def save_result(job_id: str, result: dict[str, Any]) -> str:
    """Store a finished result where the API serves it from, and return its key."""
    key = f"{RESULT_PREFIX}/{job_id}.json"
    _s3_client().put_object(
        Bucket=os.environ["UPLOAD_BUCKET"],
        Key=key,
        Body=json.dumps(result).encode("utf-8"),
        ContentType="application/json",
        CacheControl="private, no-store",
        ServerSideEncryption="AES256",
    )
    return key


def _process_claimed_upload(job_id: str, deadline: Deadline) -> None:
    table = _table()
    bucket = os.environ["UPLOAD_BUCKET"]
    key = f"uploads/{job_id}/activity.json"
    body = _s3_client().get_object(Bucket=bucket, Key=key)["Body"].read(MAX_BYTES + 1)
    if len(body) > MAX_BYTES:
        _set_job_status(job_id, "REJECTED", error_code="activity_too_large")
        return
    item = table.get_item(Key={"jobId": job_id}).get("Item")
    if not item:
        _set_job_status(job_id, "FAILED", error_code="job_not_found")
        return
    request = request_from_item(item)
    if item.get("judgeRequired") and not os.environ.get("BEDROCK_JUDGE_MODEL_ID"):
        _set_job_status(job_id, "FAILED", error_code="judge_unavailable")
        return
    machine = os.environ.get("WORKFLOW_STATE_MACHINE_ARN")
    if machine and request.strategy == "workflow" and not request.ledger_id:
        # The state machine's last step saves the result and sets the final status; a retried attempt finds the
        # execution already named after the job.
        try:
            boto3.client("stepfunctions").start_execution(
                stateMachineArn=machine, name=job_id, input=json.dumps({"jobId": job_id}))
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") != "ExecutionAlreadyExists":
                raise
        return
    # A ledger belongs to the caller who created the job; another caller's identical ID names another ledger.
    store, stored = None, None
    partition = f"{item.get('ledgerOwner', 'local')}#{request.ledger_id}"
    if request.ledger_id:
        store = _ledger_store()
        try:
            stored = store.load(partition)
        except InputError:
            _set_job_status(job_id, "REJECTED", error_code="invalid_ledger")
            return
    region = os.environ.get("AWS_REGION", "us-east-1")
    reviewer_id = os.environ.get("BEDROCK_REVIEWER_MODEL_ID")
    reviewer = deadline.wrap(BedrockProvider(reviewer_id, region=region)) if request.reviewer and reviewer_id else None
    try:
        result = run_job(body, request, deadline.wrap(BedrockProvider(
            os.environ["BEDROCK_MODEL_ID"], region=region,
            extra_fields=json.loads(os.environ.get("BEDROCK_EXTRA_FIELDS", "{}")))), job_id,
            stored.ledger if stored else None, reviewer, _claim_judge(deadline))
    except InputError:
        _set_job_status(job_id, "REJECTED", error_code="invalid_activity")
        return
    if store and stored:
        kept = stored.kept if request.keep_ledger is None else request.keep_ledger
        # The generation is done; a ledger that cannot be stored is reported, never a reason to run it again.
        try:
            store.save(partition, stored.ledger, stored.revision, _ledger_expiry(kept))
            result["ledger"] = {"saved": True, "kept": kept, "themes": len(stored.ledger.themes),
                                "pendingQuestions": len(stored.ledger.pending())}
        except LedgerConflict:
            result["ledger"] = {"saved": False, "error": "ledger_conflict"}
        except (LedgerStoreError, ClientError):
            result["ledger"] = {"saved": False, "error": "ledger_store_error"}

    result_key = save_result(job_id, result)
    status = JOB_STATUS[result["status"]]
    error_code = "generation_error" if status == "FAILED" else None
    if deadline.exceeded:
        # Whatever the strategy made of it, a run that lacked time is not a verdict on the evidence or the draft.
        status, error_code = "FAILED", "time_limit"
    _set_job_status(job_id, status, error_code=error_code, result_key=result_key)


def _release_for_retry(job_id: str, attempt: int) -> None:
    _table().update_item(
        Key={"jobId": job_id},
        UpdateExpression="SET #status = :retrying",
        ConditionExpression="#status = :processing AND #attempts = :attempt",
        ExpressionAttributeNames={"#status": "status", "#attempts": "attemptCount"},
        ExpressionAttributeValues={
            ":retrying": "RETRYING",
            ":processing": "PROCESSING",
            ":attempt": attempt,
        },
    )


def _process_record(record: dict[str, Any], deadline: Deadline) -> None:
    job_id_match = UPLOAD_KEY.fullmatch(unquote_plus(record["s3"]["object"]["key"]))
    if not job_id_match:
        raise ValueError("unexpected S3 upload key")
    job_id = job_id_match.group(1)
    try:
        claim = _table().update_item(
            Key={"jobId": job_id},
            UpdateExpression=(
                "SET #status = :processing, startedAt = :started, "
                "#attempts = if_not_exists(#attempts, :zero) + :one"
            ),
            ConditionExpression=(
                "(#status = :waiting OR #status = :retrying) "
                "AND (attribute_not_exists(#attempts) OR #attempts < :max_attempts)"
            ),
            ExpressionAttributeNames={"#status": "status", "#attempts": "attemptCount"},
            ExpressionAttributeValues={
                ":processing": "PROCESSING",
                ":waiting": "WAITING_FOR_UPLOAD",
                ":retrying": "RETRYING",
                ":zero": 0,
                ":one": 1,
                ":max_attempts": MAX_PROCESSING_ATTEMPTS,
                ":started": datetime.now(timezone.utc).isoformat(),
            },
            ReturnValues="ALL_NEW",
        )
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException":
            return
        raise

    attempt = int(claim["Attributes"]["attemptCount"])
    try:
        _process_claimed_upload(job_id, deadline)
    except Exception:
        if attempt >= MAX_PROCESSING_ATTEMPTS:
            _set_job_status(job_id, "FAILED", error_code="processing_failed")
        else:
            _release_for_retry(job_id, attempt)
        raise


def process_upload_handler(event: dict[str, Any], context: Any) -> dict[str, int]:
    """Process S3 object-created events; no upload, evidence or model text is logged."""
    records = event.get("Records")
    if not isinstance(records, list):
        raise ValueError("S3 event must contain a Records list")
    remaining = context.get_remaining_time_in_millis if context else lambda: float("inf")
    for record in records:
        deadline = Deadline(remaining)
        key = unquote_plus(record["s3"]["object"]["key"])
        if (check := export_checks.REQUEST_KEY.fullmatch(key)) is not None:
            export_checks.process(_table(), _s3_client(), check[1], check[2], _claim_judge(deadline))
        else:
            _process_record(record, deadline)
    return {"processed": len(records)}
