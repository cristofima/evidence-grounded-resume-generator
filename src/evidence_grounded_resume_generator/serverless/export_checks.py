"""Private, asynchronous validation of one exact browser edit against its source job."""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import date, datetime, timezone
from hashlib import sha256
from typing import Any

from botocore.exceptions import BotoCoreError, ClientError

from ..evidence.activity import InputError, MAX_BYTES
from ..evidence.facts import CandidateFact
from ..generation.prompts import PROMPT_VERSION
from ..models.base import ModelProvider, ProviderError
from ..models.deadline import Deadline, TimeLimitError
from .jobs import JOB_ID_PATTERN, JobRequestError, request_from_item, validate_edited_output

REQUEST_KEY = re.compile(r"^export-checks/([0-9a-f]{32})/([0-9a-f]{64})/edit\.json$")
VALIDATION_ID = re.compile(r"[0-9a-f]{64}")
WAIT_SECONDS = 20 * 60
MISSING_OBJECT = {"404", "NoSuchKey", "NotFound"}
LOG = logging.getLogger(__name__)


class SnapshotUnavailable(ValueError):
    """The exact evidence used by generation cannot be recovered."""


def _key(job_id: str, validation_id: str, name: str) -> str:
    return f"export-checks/{job_id}/{validation_id}/{name}.json"


def _put(s3: Any, key: str, body: bytes, **options: Any) -> None:
    s3.put_object(Bucket=os.environ["UPLOAD_BUCKET"], Key=key, Body=body, ContentType="application/json",
                  CacheControl="private, no-store", ServerSideEncryption="AES256", **options)


def _object(s3: Any, key: str) -> Any:
    return s3.get_object(Bucket=os.environ["UPLOAD_BUCKET"], Key=key)


def _exists(s3: Any, key: str) -> bool:
    listing = s3.list_objects_v2(Bucket=os.environ["UPLOAD_BUCKET"], Prefix=key, MaxKeys=1)
    return any(entry["Key"] == key for entry in listing.get("Contents", []))


def _body(obj: Any, limit: int) -> bytes:
    with obj["Body"] as stream:
        body: bytes = stream.read(limit + 1)
    if len(body) > limit:
        raise SnapshotUnavailable("stored input exceeds its size limit")
    return body


def _read_snapshot(s3: Any, key: str, limit: int) -> bytes:
    try:
        return _body(_object(s3, key), limit)
    except ClientError as error:
        if _code(error) in MISSING_OBJECT or (_code(error) in {"403", "AccessDenied"} and not _exists(s3, key)):
            raise SnapshotUnavailable("the job result or original upload is no longer available") from error
        raise


def _code(error: ClientError) -> str:
    return str(error.response.get("Error", {}).get("Code", ""))


def _now() -> float:
    return datetime.now(timezone.utc).timestamp()


def _edition(item: dict[str, Any], body: bytes) -> str:
    version = f"{os.environ.get('BEDROCK_JUDGE_MODEL_ID')}:{PROMPT_VERSION}"
    identity = f"{item['jobId']}:{item['owner']}:{version}:".encode()
    return sha256(identity + body).hexdigest()


def submit(s3: Any, item: dict[str, Any], output: Any) -> dict[str, str]:
    if item["expiresAt"] <= _now():
        raise JobRequestError("regenerate_for_export")
    body = json.dumps(output, sort_keys=True, separators=(",", ":")).encode()
    validation_id = _edition(item, body)
    try:
        _put(s3, _key(item["jobId"], validation_id, "edit"), body, IfNoneMatch="*")
    except ClientError as error:
        if _code(error) not in {"PreconditionFailed", "412"}:
            raise
    return {"validationId": validation_id}


def get(table: Any, s3: Any, path: dict[str, Any], owner: str) -> tuple[int, dict[str, Any]]:
    job_id = path.get("jobId", "")
    validation_id = path.get("validationId", "")
    missing = (404, {"error": "validation_not_found"})
    if (not isinstance(job_id, str) or not JOB_ID_PATTERN.fullmatch(job_id)
            or not isinstance(validation_id, str) or not VALIDATION_ID.fullmatch(validation_id)):
        return missing
    item = table.get_item(Key={"jobId": job_id}, ConsistentRead=True).get("Item")
    if not item or item.get("owner") != owner or item["expiresAt"] <= _now():
        return missing
    result_key = _key(job_id, validation_id, "result")
    edit_key = _key(job_id, validation_id, "edit")
    prefix = edit_key.rsplit("/", 1)[0] + "/"
    listing = s3.list_objects_v2(Bucket=os.environ["UPLOAD_BUCKET"], Prefix=prefix, MaxKeys=2)
    objects = {entry["Key"]: entry["LastModified"] for entry in listing.get("Contents", [])}
    if result_key in objects:
        return 200, json.loads(_body(_object(s3, result_key), 2 * 1024 * 1024))
    if edit_key not in objects:
        return missing
    if _now() >= objects[edit_key].timestamp() + WAIT_SECONDS:
        return 200, {"status": "FAILED", "error": "time_limit"}
    return 200, {"status": "PENDING"}


def _validate(s3: Any, item: dict[str, Any], body: bytes, judge: ModelProvider) -> dict[str, Any]:
    job_id = item["jobId"]
    if item.get("resultKey") != f"results/{job_id}.json":
        raise SnapshotUnavailable("the job result is not available")
    result_key, upload_key = item["resultKey"], f"uploads/{job_id}/activity.json"
    result = json.loads(_read_snapshot(s3, result_key, 2 * 1024 * 1024))
    original = _read_snapshot(s3, upload_key, MAX_BYTES)
    snapshot = result.get("evidenceSnapshot")
    triage = result.get("triage")
    if (not isinstance(snapshot, dict) or snapshot.get("sha256") != sha256(original).hexdigest()
            or not isinstance(triage, dict)):
        raise SnapshotUnavailable("the saved evidence and triage cannot be verified")
    facts = tuple(CandidateFact.from_dict(fact) for fact in result["candidateFacts"])
    return validate_edited_output(original, request_from_item(item), triage, json.loads(body), job_id,
                                  facts, judge=judge, today=date.fromisoformat(snapshot["date"]))


def process(table: Any, s3: Any, job_id: str, validation_id: str, judge: ModelProvider | None) -> None:
    """Claim at most once. Never release a draft if the worker fails or the original snapshot changed."""
    item = table.get_item(Key={"jobId": job_id}, ConsistentRead=True).get("Item")
    if not item or not item.get("owner") or item["expiresAt"] <= _now():
        return
    edit = _object(s3, _key(job_id, validation_id, "edit"))
    expires = edit["LastModified"].timestamp() + WAIT_SECONDS
    output: dict[str, Any]
    try:
        body = _body(edit, 384 * 1024)
        if _now() >= expires:
            raise TimeLimitError("the export validation expired")
        if judge is None or _edition(item, body) != validation_id:
            output = {"status": "FAILED", "error": "judge_unavailable"}
        else:
            try:
                table.put_item(Item={"jobId": f"export#{validation_id}", "expiresAt": item["expiresAt"]},
                               ConditionExpression="attribute_not_exists(jobId)")
            except ClientError as error:
                if _code(error) == "ConditionalCheckFailedException":
                    return
                raise
            export_deadline = Deadline(lambda: (expires - _now()) * 1000)
            validation = _validate(s3, item, body, export_deadline.wrap(judge))
            output = {"status": "SUCCEEDED" if validation["exportAllowed"] else "REJECTED", **validation}
            if _now() >= expires:
                raise TimeLimitError("the export validation expired")
    except TimeLimitError:
        output = {"status": "FAILED", "error": "time_limit"}
    except ProviderError:
        output = {"status": "FAILED", "error": "judge_failed"}
    except (SnapshotUnavailable, InputError, KeyError, ValueError):
        output = {"status": "FAILED", "error": "regenerate_for_export"}
    except (BotoCoreError, ClientError) as error:
        if isinstance(error, ClientError) and _code(error) in MISSING_OBJECT:
            output = {"status": "FAILED", "error": "regenerate_for_export"}
        else:
            LOG.warning("Export validation storage error for %s: %s", validation_id, type(error).__name__)
            output = {"status": "FAILED", "error": "export_unavailable"}
    try:
        _put(s3, _key(job_id, validation_id, "result"), json.dumps(output).encode(), IfNoneMatch="*")
    except ClientError as error:
        if _code(error) not in {"PreconditionFailed", "412"}:
            raise
