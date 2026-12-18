"""Application boundary for jobs submitted through the private serverless API."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

from jsonschema import Draft202012Validator

from ..evidence.activity import InputError, load_activity, parse_period
from ..evidence.context import build_context
from ..evidence.triage import Triage
from ..generation.strategies import STRATEGIES
from ..models.base import ModelProvider
from ..markdown import to_markdown
from ..validation.gate import validate_output

JOB_REQUEST_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["company", "role", "start", "end"],
    "additionalProperties": False,
    "properties": {
        "company": {"type": "string", "minLength": 1, "maxLength": 120},
        "role": {"type": "string", "minLength": 1, "maxLength": 120},
        "start": {"type": "string", "pattern": r"^\d{4}-(0[1-9]|1[0-2])$"},
        "end": {"type": "string", "pattern": r"^(\d{4}-(0[1-9]|1[0-2])|Present)$"},
        "vacancy": {"type": "string", "maxLength": 10000},
        "strategy": {"enum": list(STRATEGIES)},
    },
}
JOB_TTL_SECONDS = 7 * 24 * 60 * 60
JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


class JobRequestError(ValueError):
    """A client request cannot be used to create or run a job."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class JobRequest:
    company: str
    role: str
    start: str
    end: str
    strategy: str
    vacancy: str | None = None


def parse_job_request(payload: Any, today: date | None = None) -> JobRequest:
    """Validate the small user-controlled job envelope before any storage or model call."""
    if not isinstance(payload, dict) or list(Draft202012Validator(JOB_REQUEST_SCHEMA).iter_errors(payload)):
        raise JobRequestError("invalid_request")
    company, role = payload["company"].strip(), payload["role"].strip()
    if not company or not role:
        raise JobRequestError("invalid_request")
    try:
        parse_period(payload["start"], payload["end"], today or date.today())
    except InputError as error:
        raise JobRequestError("invalid_period") from error
    return JobRequest(company, role, payload["start"], payload["end"],
                      payload.get("strategy", "workflow"), payload.get("vacancy", "").strip() or None)


def run_job(activity_json: bytes, request: JobRequest, provider: ModelProvider, job_id: str) -> dict[str, Any]:
    """Run the existing ingestion, generation and gate for one uploaded job."""
    records = load_activity(activity_json)
    context = build_context(
        records, company=request.company, role=request.role, start=request.start, end=request.end,
        vacancy=request.vacancy, today=date.today(), nonce=job_id[:8])
    result = STRATEGIES[request.strategy](context, provider)
    reviewed_context = context.with_triage(result.triage) if result.triage else context
    data = result.to_dict()
    data["evidence"] = [record.summary() for record in reviewed_context.evidence.values()]
    data["exportAllowed"] = bool(result.status == "ok" and result.report and result.report.ok)
    return data


def validate_edited_output(
    activity_json: bytes,
    request: JobRequest,
    triage_data: dict[str, Any] | None,
    output: Any,
    job_id: str,
) -> dict[str, Any]:
    """Rebuild the evidence context and gate user edits before producing downloadable Markdown."""
    context = build_context(
        load_activity(activity_json),
        company=request.company,
        role=request.role,
        start=request.start,
        end=request.end,
        vacancy=request.vacancy,
        today=date.today(),
        nonce=job_id[:8],
    )
    if triage_data is not None:
        context = context.with_triage(Triage.from_dict(triage_data))

    reviewed = dict(output) if isinstance(output, dict) else {}
    experience = reviewed.get("experience")
    reviewed["experience"] = {
        **(experience if isinstance(experience, dict) else {}),
        **context.experience,
    }
    report = validate_output(reviewed, context)
    result: dict[str, Any] = {
        "exportAllowed": report.ok,
        "violations": [str(issue) for issue in report.violations],
        "warnings": [str(issue) for issue in report.warnings],
    }
    if report.ok:
        result["markdown"] = to_markdown(reviewed)
    return result


def job_item(job_id: str, request: JobRequest, created_at: str, expires_at: int) -> dict[str, Any]:
    """Build the minimal DynamoDB item; activity and generated content stay in S3."""
    if not JOB_ID_PATTERN.fullmatch(job_id):
        raise ValueError("job ID must be a lowercase UUID hex string")
    item = {
        "jobId": job_id,
        "status": "WAITING_FOR_UPLOAD",
        **asdict(request),
        "createdAt": created_at,
        "expiresAt": expires_at,
    }
    if item["vacancy"] is None:
        del item["vacancy"]
    return item

