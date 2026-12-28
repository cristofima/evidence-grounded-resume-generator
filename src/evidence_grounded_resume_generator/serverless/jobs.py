"""Application boundary for jobs submitted through the private serverless API."""

from __future__ import annotations

import re
from hashlib import sha256
from dataclasses import dataclass
from datetime import date
from typing import Any, Sequence

from jsonschema import Draft202012Validator

from ..evidence.activity import InputError, load_activity, parse_period
from ..evidence.context import MAX_TRIAGE_BATCHES, RunContext, build_context, bullet_ceiling_problem
from ..evidence.facts import CandidateFact
from ..evidence.ledger import Ledger, triage_key
from ..evidence.triage import Triage
from ..generation.judge import check_output
from ..generation.prompts import PROMPT_VERSION, triage_prompt_hash
from ..generation.strategies import STRATEGIES, RunResult, run_single, run_workflow
from ..models.base import ModelProvider
from ..models.metering import Meter
from ..markdown import to_markdown

MAX_FOCUS_CHARS = 2000
LEDGER_ID_PATTERN = r"^[a-z0-9][a-z0-9-]{0,63}$"
MAX_JOB_TRIAGE_BATCHES = 20  # the largest value a request may ask for; each batch is a model call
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
        "focus": {"type": "string", "maxLength": MAX_FOCUS_CHARS},
        "maxBullets": {"type": "integer"},
        "maxTriageBatches": {"type": "integer", "minimum": 1, "maximum": MAX_JOB_TRIAGE_BATCHES},
        "reviewer": {"type": "boolean"},
        "strategy": {"enum": list(STRATEGIES)},
        "ledgerId": {"type": "string", "pattern": LEDGER_ID_PATTERN},
        "keepLedger": {"type": "boolean"},
    },
}
JOB_TTL_SECONDS = 7 * 24 * 60 * 60
JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
# JobRequest field to the key of the request and of the stored job item
OPTIONAL_FIELDS = {"vacancy": "vacancy", "focus": "focus", "max_bullets": "maxBullets",
                   "max_triage_batches": "maxTriageBatches", "reviewer": "reviewer",
                   "ledger_id": "ledgerId", "keep_ledger": "keepLedger"}


class JobRequestError(ValueError):
    """A client request cannot be used to create or run a job."""

    def __init__(self, code: str, detail: str | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail  # a message safe to show: it only names a field and its limit, never request content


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
    focus: str | None = None
    max_bullets: int | None = None  # None: the ceiling the period gives
    max_triage_batches: int | None = None  # None: the default of the local CLI
    reviewer: bool = False  # the workflow reviewer is the model the stack configures for it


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
    strategy = payload.get("strategy", "workflow")
    if payload.get("reviewer") and strategy != "workflow":
        raise JobRequestError("invalid_request", "reviewer needs strategy workflow")
    # 5.0 is a valid JSON integer, and DynamoDB refuses a float, so the counts are stored as int.
    counts = {key: int(payload[key]) for key in ("maxBullets", "maxTriageBatches") if key in payload}
    if "maxBullets" in counts and (problem := bullet_ceiling_problem(counts["maxBullets"])):
        raise JobRequestError("invalid_request", problem)
    return JobRequest(company, role, payload["start"], payload["end"], strategy,
                      payload.get("vacancy", "").strip() or None,
                      payload.get("ledgerId"), payload.get("keepLedger"),
                      payload.get("focus", "").strip() or None, counts.get("maxBullets"),
                      counts.get("maxTriageBatches"), bool(payload.get("reviewer")))


def request_from_item(item: dict[str, Any]) -> JobRequest:
    """The request a stored job item was created from."""
    optional = {key: item[key] for key in OPTIONAL_FIELDS.values() if item.get(key) is not None}
    for key in ("maxBullets", "maxTriageBatches"):
        if key in optional:
            optional[key] = int(optional[key])  # DynamoDB returns numbers as Decimal
    return parse_job_request({key: item[key] for key in ("company", "role", "start", "end", "strategy")} | optional)


def context_options(request: JobRequest) -> dict[str, Any]:
    """The scenario fields of a request, as `build_context` takes them."""
    return {"focus": request.focus, "max_bullets": request.max_bullets,
            "max_triage_batches": request.max_triage_batches or MAX_TRIAGE_BATCHES}


def run_job(activity_json: bytes, request: JobRequest, provider: ModelProvider, job_id: str,
            ledger: Ledger | None = None, reviewer: ModelProvider | None = None,
            judge: ModelProvider | None = None) -> dict[str, Any]:
    """Run the existing ingestion, generation and gate for one uploaded job.

    With a ledger, the run reuses its cached triage, themes and answers like the local CLI, and records what it
    learned in it; the caller stores the ledger. The answers applied are saved with the result, so an export is
    gated with the same confirmed facts.
    """
    records = load_activity(activity_json)
    today = date.today()
    facts = ledger.facts() if ledger else ()
    options = context_options(request)
    context = build_context(
        records, company=request.company, role=request.role, start=request.start, end=request.end,
        vacancy=request.vacancy, today=today, nonce=job_id[:8], facts=facts, **options)
    key = triage_key(provider.model_id, triage_prompt_hash(), context.vacancy) if ledger else ""
    if ledger:
        context = ledger.prime(context, key)
    result = (run_workflow(context, provider, reviewer, judge) if request.strategy == "workflow"
              else run_single(context, provider, judge))
    if ledger:
        ledger.record_run(context, key, result.triage, result.questions, result.clarified, result.ledger_themes)
    data = result_payload(result, context, facts, reviewer.model_id if reviewer else None, options["max_triage_batches"])
    data["evidenceSnapshot"] = {"sha256": sha256(activity_json).hexdigest(), "date": today.isoformat()}
    if judge:
        data.update(judgeModel=judge.model_id, promptVersion=PROMPT_VERSION)
    return data


def result_payload(result: RunResult, context: RunContext, facts: Sequence[CandidateFact],
                   reviewer_model: str | None, max_triage_batches: int) -> dict[str, Any]:
    """The saved result of a job, shared by the in-process run and the state machine's last step."""
    reviewed_context = context.with_triage(result.triage) if result.triage else context
    data = result.to_dict()
    data["evidence"] = [record.summary() for record in reviewed_context.evidence.values()]
    data["candidateFacts"] = [fact.to_dict() for fact in facts]
    data["options"] = {"focus": context.focus, "maxBullets": context.max_bullets,
                       "maxTriageBatches": max_triage_batches}
    if reviewer_model:
        data["reviewerModel"] = reviewer_model
    data["exportAllowed"] = bool(result.status == "ok" and result.report and result.report.ok)
    return data


def validate_edited_output(
    activity_json: bytes,
    request: JobRequest,
    triage_data: dict[str, Any] | None,
    output: Any,
    job_id: str,
    facts: Sequence[CandidateFact] = (),
    *,
    judge: ModelProvider | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Rebuild the evidence context and gate user edits before producing downloadable Markdown."""
    context = build_context(
        load_activity(activity_json),
        company=request.company,
        role=request.role,
        start=request.start,
        end=request.end,
        vacancy=request.vacancy,
        today=today or date.today(),
        nonce=job_id[:8],
        facts=tuple(facts),
        **context_options(request),
    )
    if triage_data is not None:
        context = context.with_triage(Triage.from_dict(triage_data))

    reviewed = dict(output) if isinstance(output, dict) else {}
    experience = reviewed.get("experience")
    reviewed["experience"] = {
        **(experience if isinstance(experience, dict) else {}),
        **context.experience,
    }
    meter = Meter()
    report = check_output(meter, judge, reviewed, context, require_clean_gate=True)
    result: dict[str, Any] = {
        "exportAllowed": report.ok,
        "violations": [str(issue) for issue in report.violations],
        "warnings": [str(issue) for issue in report.warnings],
        "bulletFindings": [
            {"bulletIndex": issue.bullet, "severity": severity, "code": issue.code,
             "message": issue.message, "display": str(issue)}
            for severity, issues in (("error", report.violations), ("warning", report.warnings))
            for issue in issues if issue.bullet is not None
        ],
    }
    if judge:
        result.update(judgeModel=judge.model_id, promptVersion=PROMPT_VERSION, metrics={
            "invocations": meter.invocations, "inputTokens": meter.input_tokens,
            "outputTokens": meter.output_tokens, "latencyMs": sum(meter.latency_by_stage().values()),
            "retries": meter.retries,
        })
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
    item: dict[str, Any] = {
        "jobId": job_id,
        "status": "WAITING_FOR_UPLOAD",
        "company": request.company,
        "role": request.role,
        "start": request.start,
        "end": request.end,
        "strategy": request.strategy,
        "createdAt": created_at,
        "expiresAt": expires_at,
    }
    for field, key in OPTIONAL_FIELDS.items():
        value = getattr(request, field)
        if value is None or (field == "reviewer" and not value):
            continue
        item[key] = value
    if request.ledger_id is not None:
        item["ledgerOwner"] = ledger_owner or "local"
    if ledger_owner is not None:
        item["owner"] = ledger_owner
    return item

