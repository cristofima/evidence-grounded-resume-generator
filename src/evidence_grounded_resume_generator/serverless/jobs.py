"""Application boundary for jobs submitted through the private serverless API."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any, Sequence

from jsonschema import Draft202012Validator

from ..evidence.activity import InputError, load_activity, parse_period
from ..evidence.context import build_context
from ..evidence.facts import CandidateFact
from ..evidence.ledger import Ledger, triage_key
from ..evidence.triage import Triage
from ..generation.prompts import triage_prompt_hash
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
        "ledgerId": {"type": "string", "pattern": r"^[a-z0-9][a-z0-9-]{0,63}$"},
        "keepLedger": {"type": "boolean"},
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
    ledger_id: str | None = None  # a ledger kept between jobs; None runs without one
    keep_ledger: bool | None = None  # None: as the ledger was last saved; False: it expires with the job data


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
                      payload.get("strategy", "workflow"), payload.get("vacancy", "").strip() or None,
                      payload.get("ledgerId"), payload.get("keepLedger"))


def request_from_item(item: dict[str, Any]) -> JobRequest:
    """The request a stored job item was created from."""
    optional = {key: item[key] for key in ("vacancy", "ledgerId", "keepLedger") if item.get(key) is not None}
    return parse_job_request({key: item[key] for key in ("company", "role", "start", "end", "strategy")} | optional)


def run_job(activity_json: bytes, request: JobRequest, provider: ModelProvider, job_id: str,
            ledger: Ledger | None = None) -> dict[str, Any]:
    """Run the existing ingestion, generation and gate for one uploaded job.

    With a ledger, the run reuses its cached triage, themes and answers like the local CLI, and records what it
    learned in it; the caller stores the ledger. The answers applied are saved with the result, so an export is
    gated with the same confirmed facts.
    """
    records = load_activity(activity_json)
    facts = ledger.facts() if ledger else ()
    context = build_context(
        records, company=request.company, role=request.role, start=request.start, end=request.end,
        vacancy=request.vacancy, today=date.today(), nonce=job_id[:8], facts=facts)
    key = triage_key(provider.model_id, triage_prompt_hash(), context.vacancy) if ledger else ""
    if ledger:
        context = ledger.prime(context, key)
    result = STRATEGIES[request.strategy](context, provider)
    if ledger:
        ledger.record_run(context, key, result.triage, result.questions, result.clarified, result.ledger_themes)
    reviewed_context = context.with_triage(result.triage) if result.triage else context
    data = result.to_dict()
    data["evidence"] = [record.summary() for record in reviewed_context.evidence.values()]
    data["candidateFacts"] = [fact.to_dict() for fact in facts]
    data["exportAllowed"] = bool(result.status == "ok" and result.report and result.report.ok)
    return data


def validate_edited_output(
    activity_json: bytes,
    request: JobRequest,
    triage_data: dict[str, Any] | None,
    output: Any,
    job_id: str,
    facts: Sequence[CandidateFact] = (),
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
        facts=tuple(facts),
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


def job_item(job_id: str, request: JobRequest, created_at: str, expires_at: int,
             ledger_owner: str | None = None) -> dict[str, Any]:
    """Build the minimal DynamoDB item; activity and generated content stay in S3.

    `ledger_owner` names the caller whose ledgers the job may use, so a ledger ID only reaches that caller's ledger.
    """
    if not JOB_ID_PATTERN.fullmatch(job_id):
        raise ValueError("job ID must be a lowercase UUID hex string")
    item = {
        "jobId": job_id,
        "status": "WAITING_FOR_UPLOAD",
        **asdict(request),
        "createdAt": created_at,
        "expiresAt": expires_at,
    }
    item["ledgerId"], item["keepLedger"] = item.pop("ledger_id"), item.pop("keep_ledger")
    if item["ledgerId"] is not None:
        item["ledgerOwner"] = ledger_owner or "local"
    for optional in ("vacancy", "ledgerId", "keepLedger"):
        if item[optional] is None:
            del item[optional]
    return item

