"""The specialized workflow as separate steps, for an AWS Step Functions state machine (#17).

Each step is one Lambda invocation that rebuilds the run context from the upload and the job request (the same
deterministic code as the in-process run), reads what earlier steps saved in S3, calls the same functions as
`run_workflow` with the same prompts, and saves its own result. Only small values travel through the state machine;
evidence and drafts travel as S3 keys, because one real history exceeds the 256 KiB state payload limit.
Without a ledger: the comparison with the in-process workflow runs on the same inputs.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from datetime import date
from hashlib import sha256
from typing import Any

from ..evidence.activity import InputError, MAX_BYTES, load_activity
from ..evidence.context import RunContext, build_context
from ..evidence.triage import Triage
from ..generation.prompts import PROMPT_VERSION
from ..generation.strategies import (
    TRIAGE_MAX_TOKENS, RunResult, _call, _finish, _insufficient, prune_analysis, review_and_gate,
    writer_analysis)
from ..models.base import ModelProvider, ProviderError
from ..models.bedrock import BedrockProvider
from ..models.deadline import Deadline
from ..models.metering import CallRecord, Meter
from ..validation.gate import assemble
from . import handlers
from .jobs import JobRequest, context_options, request_from_item, result_payload

# What a failed step's error text says, as the processor would have reported the same cause.
TIME_LIMIT_ERRORS = ("TimeLimitError", "Sandbox.Timedout", "TIMED_OUT")


def _key(job_id: str, name: str) -> str:
    return f"runs/{job_id}/{name}.json"


def _read(job_id: str, name: str) -> Any:
    body = handlers._s3_client().get_object(Bucket=os.environ["UPLOAD_BUCKET"], Key=_key(job_id, name))["Body"]
    return json.loads(body.read())


def _exists(job_id: str, name: str) -> bool:
    listed = handlers._s3_client().list_objects_v2(
        Bucket=os.environ["UPLOAD_BUCKET"], Prefix=_key(job_id, name), MaxKeys=1)
    return listed.get("KeyCount", 0) > 0


def _write(job_id: str, name: str, value: Any) -> None:
    handlers._s3_client().put_object(
        Bucket=os.environ["UPLOAD_BUCKET"], Key=_key(job_id, name), Body=json.dumps(value).encode("utf-8"),
        ContentType="application/json", CacheControl="private, no-store", ServerSideEncryption="AES256")


def _activity(job_id: str) -> bytes:
    upload = handlers._s3_client().get_object(
        Bucket=os.environ["UPLOAD_BUCKET"], Key=f"uploads/{job_id}/activity.json")
    with upload["Body"] as stream:
        body: bytes = stream.read(MAX_BYTES + 1)
    if len(body) > MAX_BYTES:
        raise InputError(["activity_too_large"])
    return body


def _load(job_id: str) -> tuple[JobRequest, RunContext]:
    """The request and the context the in-process run would build, with the saved triage applied once it exists."""
    item = handlers._table().get_item(Key={"jobId": job_id}).get("Item")
    if not item:
        raise InputError(["job_not_found"])
    if item.get("judgeRequired") and not os.environ.get("BEDROCK_JUDGE_MODEL_ID"):
        raise ProviderError("claim judge is unavailable")
    request = request_from_item(item)
    upload = _activity(job_id)
    state = _read(job_id, "state")
    if state.get("activitySha256") != sha256(upload).hexdigest():
        raise InputError(["activity_snapshot_changed"])
    today = date.fromisoformat(state["today"])
    context = build_context(
        load_activity(upload), company=request.company, role=request.role, start=request.start, end=request.end,
        vacancy=request.vacancy, today=today, nonce=job_id[:8], **context_options(request))
    if _exists(job_id, "triage"):
        context = context.with_triage(Triage.from_dict(_read(job_id, "triage")))
    return request, context


def _providers(deadline: Deadline, request: Any) -> tuple[ModelProvider, ModelProvider]:
    region = os.environ.get("AWS_REGION", "us-east-1")
    writer = deadline.wrap(BedrockProvider(
        os.environ["BEDROCK_MODEL_ID"], region=region,
        extra_fields=json.loads(os.environ.get("BEDROCK_EXTRA_FIELDS", "{}"))))
    reviewer_id = os.environ.get("BEDROCK_REVIEWER_MODEL_ID")
    reviewer = deadline.wrap(BedrockProvider(reviewer_id, region=region)) if request.reviewer and reviewer_id else writer
    return writer, reviewer


def _save_metrics(job_id: str, name: str, meter: Meter, started: float) -> None:
    _write(job_id, f"metrics-{name}", {"calls": [asdict(c) for c in meter.calls],
                                       "wallMs": round((time.perf_counter() - started) * 1000, 1)})


def _payload_with_analysis(job_id: str, ctx: RunContext) -> dict[str, Any]:
    payload = {**ctx.payload(), "analysis": writer_analysis(_read(job_id, "analysis")), "skills": _read(job_id, "skills")}
    if ctx.vacancy:
        payload["rankings"] = _read(job_id, "relevance")
    return payload


def prepare(job_id: str, deadline: Deadline) -> dict[str, Any]:
    if not _exists(job_id, "state"):  # a repeated execution keeps the first start, so the date cannot move
        _write(job_id, "state", {"today": date.today().isoformat(), "startedAt": time.time(),
                                  "activitySha256": sha256(_activity(job_id)).hexdigest()})
    _, ctx = _load(job_id)
    return {"jobId": job_id, "batches": list(range(len(ctx.triage_payloads())))}


def triage_batch(job_id: str, index: int, deadline: Deadline) -> dict[str, Any]:
    clock, meter = time.perf_counter(), Meter()
    request, ctx = _load(job_id)
    writer, _ = _providers(deadline, request)
    reply = _call(meter, writer, ctx, "triage", ctx.triage_payloads()[index], max_tokens=TRIAGE_MAX_TOKENS)
    _write(job_id, f"triage-part-{index}", reply)
    _save_metrics(job_id, f"triage-{index}", meter, clock)
    return {"batch": index}


def triage_merge(job_id: str, batches: list[int]) -> dict[str, Any]:
    _, ctx = _load(job_id)
    merged = Triage.merge([Triage.from_dict(_read(job_id, f"triage-part-{i}")) for i in batches])
    _write(job_id, "triage", merged.to_dict())
    return {"status": ctx.with_triage(merged).status}


def analyst(job_id: str, deadline: Deadline) -> dict[str, Any]:
    clock, meter = time.perf_counter(), Meter()
    request, ctx = _load(job_id)
    writer, _ = _providers(deadline, request)
    analysis = prune_analysis(_call(meter, writer, ctx, "analyst", ctx.payload()), ctx)
    _write(job_id, "analysis", analysis)
    _save_metrics(job_id, "analyst", meter, clock)
    return {"clusters": len(analysis["clusters"])}


def skills(job_id: str, deadline: Deadline) -> dict[str, Any]:
    clock, meter = time.perf_counter(), Meter()
    request, ctx = _load(job_id)
    writer, _ = _providers(deadline, request)
    _write(job_id, "skills", _call(meter, writer, ctx, "skills", ctx.payload()))
    _save_metrics(job_id, "skills", meter, clock)
    return {}


def relevance(job_id: str, deadline: Deadline) -> dict[str, Any]:
    clock, meter = time.perf_counter(), Meter()
    request, ctx = _load(job_id)
    if not ctx.vacancy:
        return {"skipped": True}
    writer, _ = _providers(deadline, request)
    _write(job_id, "relevance", _call(meter, writer, ctx, "relevance", ctx.payload()))
    _save_metrics(job_id, "relevance", meter, clock)
    return {}


def writer_step(job_id: str, deadline: Deadline) -> dict[str, Any]:
    clock, meter = time.perf_counter(), Meter()
    request, ctx = _load(job_id)
    writer, _ = _providers(deadline, request)
    _write(job_id, "draft", _call(meter, writer, ctx, "writer", _payload_with_analysis(job_id, ctx)))
    _save_metrics(job_id, "writer", meter, clock)
    return {}


def reviewer_step(job_id: str, deadline: Deadline) -> dict[str, Any]:
    clock, meter = time.perf_counter(), Meter()
    request, ctx = _load(job_id)
    _, reviewer = _providers(deadline, request)
    draft = _read(job_id, "draft")
    review, report, issues = review_and_gate(meter, reviewer, ctx, draft, handlers._claim_judge(deadline))
    clean = report.ok and review["verdict"] == "pass"
    _write(job_id, "review", {
        "review": review, "firstPassClean": clean, "firstPassCodes": sorted(report.codes), "revisionIssues": issues,
        "reviewerModel": reviewer.model_id if request.reviewer and os.environ.get("BEDROCK_REVIEWER_MODEL_ID") else None})
    _save_metrics(job_id, "reviewer", meter, clock)
    return {"clean": clean}


def revision(job_id: str, deadline: Deadline) -> dict[str, Any]:
    clock, meter = time.perf_counter(), Meter()
    request, ctx = _load(job_id)
    writer, _ = _providers(deadline, request)
    payload = {**_payload_with_analysis(job_id, ctx), "revision_issues": _read(job_id, "review")["revisionIssues"],
               "previous": _read(job_id, "draft")}
    _write(job_id, "revised", _call(meter, writer, ctx, "writer-revision", payload, prompt_stage="writer"))
    _save_metrics(job_id, "revision", meter, clock)
    return {}


def finish(job_id: str, deadline: Deadline) -> dict[str, Any]:
    request, ctx = _load(job_id)
    state = _read(job_id, "state")
    result = RunResult("workflow", "error")
    elapsed = time.time() - state["startedAt"]
    started = time.perf_counter() - elapsed
    prefix = f"runs/{job_id}/metrics-"
    listed = handlers._s3_client().list_objects_v2(Bucket=os.environ["UPLOAD_BUCKET"], Prefix=prefix)
    for entry in listed.get("Contents", []):
        name = entry["Key"].rsplit("/", 1)[1].removesuffix(".json")
        result.meter.calls.extend(CallRecord(**c) for c in _read(job_id, name)["calls"])
    result.triage = ctx.triage
    judge = handlers._claim_judge(deadline)
    if ctx.status != "ok":
        result = _insufficient(result, ctx, started)
    else:
        review = _read(job_id, "review")
        draft = _read(job_id, "draft")
        result.themes = _read(job_id, "analysis")
        result.review = review["review"]
        result.first_draft = assemble(draft, ctx)
        result.first_pass_clean = review["firstPassClean"]
        result.first_pass_codes = review["firstPassCodes"]
        result = _finish(result, ctx, started, _read(job_id, "revised") if _exists(job_id, "revised") else draft, judge)
    review = _read(job_id, "review") if ctx.status == "ok" else {}
    data = result_payload(result, ctx, (), review.get("reviewerModel"), context_options(request)["max_triage_batches"])
    data["orchestration"] = "step-functions"
    data["evidenceSnapshot"] = {"sha256": state["activitySha256"], "date": state["today"]}
    if judge:
        data.update(judgeModel=judge.model_id, promptVersion=PROMPT_VERSION)
    result_key = handlers.save_result(job_id, data)
    handlers._set_job_status(job_id, handlers.JOB_STATUS[result.status], result_key=result_key,
                             error_code="generation_error" if result.status == "error" else None)
    return {"status": result.status}


def fail(job_id: str, error: str) -> dict[str, Any]:
    item = handlers._table().get_item(Key={"jobId": job_id}).get("Item")
    if not item or item.get("status") != "PROCESSING":
        return {"skipped": True}  # the failure step or a result already set the final status
    if InputError.__name__ in error:
        handlers._set_job_status(job_id, "REJECTED", error_code="invalid_activity")
        return {"error": "invalid_activity"}
    code = "time_limit" if any(name in error for name in TIME_LIMIT_ERRORS) else "generation_error"
    handlers._set_job_status(job_id, "FAILED", error_code=code)
    return {"error": code}


def step_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Entry point of every state machine task; `event["step"]` names the step. No evidence or model text is logged."""
    job_id, step = event["jobId"], event["step"]
    deadline = Deadline(context.get_remaining_time_in_millis if context else lambda: float("inf"))
    if step == "prepare":
        return prepare(job_id, deadline)
    if step == "triage":
        return triage_batch(job_id, int(event["batch"]), deadline)
    if step == "merge":
        return triage_merge(job_id, [int(i) for i in event["batches"]])
    if step == "fail":
        return fail(job_id, str(event.get("error", "")))
    handler = {"analyst": analyst, "skills": skills, "relevance": relevance, "writer": writer_step,
               "reviewer": reviewer_step, "revision": revision, "finish": finish}[step]
    return handler(job_id, deadline)
