"""The two architectures under comparison. Both share ingestion, prompts' constraints, schema and validator."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from jsonschema import Draft202012Validator

from ..contracts.schemas import CV_OUTPUT_SCHEMA, STAGE_SCHEMAS, STAGE_THEMES
from ..evidence.context import RunContext
from ..evidence.facts import MAX_QUESTIONS_PER_RUN, accept_questions
from ..evidence.themes import Theme, accept_assignments, apply_assignments, carry_over
from ..evidence.triage import Triage
from ..models.base import ModelProvider, ProviderError
from ..models.metering import Meter
from ..validation.gate import Report, assemble, prune_unknown_citations, prune_unproven_skills
from .judge import check_output, omit_flagged_summary
from .prompts import render_user, system_for


@dataclass
class RunResult:
    strategy: str
    status: str  # ok | violations | insufficient_evidence | error
    output: dict[str, Any] | None = None
    report: Report | None = None
    meter: Meter = field(default_factory=Meter)
    first_pass_clean: bool = False
    first_pass_codes: list[str] = field(default_factory=list)
    first_pass_violations: list[str] = field(default_factory=list)
    review: dict[str, Any] | None = None  # reviewer verdict on the first draft, workflow only
    themes: dict[str, Any] | None = None  # the analyst's thesis, themes and uncovered stages, workflow only
    pruned: list[str] = field(default_factory=list)  # what code removed from the final output (made-up IDs, unproven skills)
    first_draft: dict[str, Any] | None = None  # assembled output of the first generation, before any repair
    triage: Triage | None = None  # shared judgments (IDs and grades only); enough to replay the context offline
    questions: list[dict[str, str]] = field(default_factory=list)  # new questions for the candidate, accepted by code
    clarified: list[str] = field(default_factory=list)  # record IDs the clarify step has now seen
    ledger_themes: tuple[Theme, ...] | None = None  # every theme after this run's themes step; None without a ledger
    bullet_themes: list[list[str]] = field(default_factory=list)  # theme IDs each final bullet cites
    gaps: list[str] = field(default_factory=list)
    error: str | None = None
    duration_ms: float = 0.0

    @property
    def schema_valid(self) -> bool:
        return self.report.schema_valid if self.report else False

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy, "status": self.status, "output": self.output,
                        "firstDraft": self.first_draft,
            "violations": [str(i) for i in self.report.violations] if self.report else [],
            "warnings": [str(i) for i in self.report.warnings] if self.report else [],
            "vacancyGaps": self.gaps, "firstPassClean": self.first_pass_clean,
            "firstPassCodes": self.first_pass_codes, "review": self.review, "themes": self.themes,
            "prunedFinal": self.pruned, "error": self.error,
            "triage": self.triage.to_dict() if self.triage else None, "questions": self.questions,
            "ledgerThemes": [t.to_dict() for t in self.ledger_themes] if self.ledger_themes is not None else None,
            "bulletThemes": self.bullet_themes,
            "metrics": {
                "invocations": self.meter.invocations, "retries": self.meter.retries,
                "inputTokens": self.meter.input_tokens, "outputTokens": self.meter.output_tokens,
                # part of the totals above; the judge may be another model, with another price
                "judgeInputTokens": sum(c.input_tokens for c in self.meter.calls if c.stage == "judge"),
                "judgeOutputTokens": sum(c.output_tokens for c in self.meter.calls if c.stage == "judge"),
                "latencyMsByStage": self.meter.latency_by_stage(), "durationMs": round(self.duration_ms, 1),
            },
        }


GATED_STAGES = frozenset({"single", "writer"})  # the deterministic gate validates these replies, with better feedback
CV_OUTPUT_VALIDATOR = Draft202012Validator(CV_OUTPUT_SCHEMA)
MAX_PARALLEL_TRIAGE = 4
TRIAGE_MAX_TOKENS = 12000  # a reply lists every ID of the batch, and reasoning tokens count against the limit


def _call(meter: Meter, provider: ModelProvider, ctx: RunContext, stage: str, payload: dict[str, Any],
          prompt_stage: str | None = None, max_tokens: int = 4000) -> dict[str, Any]:
    base = prompt_stage or stage
    return meter.call(provider, stage, system_for(base), render_user(stage, payload, ctx.nonce), STAGE_SCHEMAS[base],
                      max_tokens=max_tokens, enforce_schema=base not in GATED_STAGES)


def review_draft(meter: Meter, provider: ModelProvider, ctx: RunContext, generation: dict[str, Any]) -> dict[str, Any]:
    """Reviewer call shared by the workflow and the post-hoc review of finished outputs."""
    payload = ctx.payload()
    review = {"experience": ctx.experience, "clusters": payload["clusters"], "draft": generation,
              "allowed_evidence_ids": payload["allowed_evidence_ids"]}
    if "candidate_scope" in payload:
        review["candidate_scope"] = payload["candidate_scope"]
    return _call(meter, provider, ctx, "reviewer", review)


def prune_analysis(analysis: dict[str, Any], ctx: RunContext) -> dict[str, Any]:
    """Keep only the evidence IDs the analyst may cite, and at most `max_bullets` themes that still cite one.

    The analyst orders themes strongest first, so those beyond the limit are set aside in `leftOut`, which the writer
    never sees and `_theme_notes` reports.
    """
    valid = ctx.allowed_ids
    clusters = [{**c, "evidenceIds": [i for i in c["evidenceIds"] if i in valid]} for c in analysis["clusters"]]
    clusters = [c for c in clusters if c["evidenceIds"]]
    analysis["clusters"], analysis["leftOut"] = clusters[:ctx.max_bullets], clusters[ctx.max_bullets:]
    return analysis


def writer_analysis(analysis: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in analysis.items() if key != "leftOut"}


def _theme_notes(analysis: dict[str, Any], bullets: list[dict[str, Any]], ctx: RunContext) -> list[str]:
    """Warnings derived by code: themes set aside by the limit, and lifecycle stages with a theme but no bullet.

    The writer still sees every evidence group, so a theme set aside counts as left out only if no bullet cites it.
    """
    notes = []
    set_aside = analysis.get("leftOut", [])
    cited = {i for bullet in bullets for i in bullet["evidenceIds"]}
    left_out = [theme for theme in set_aside if not cited.intersection(theme["evidenceIds"])]
    if left_out:
        notes.append(f"{len(left_out)} theme(s) beyond the limit of {ctx.max_bullets} bullets were left out.")
    themes = [*analysis["clusters"], *set_aside]
    covered = {theme["stage"] for theme in themes if cited.intersection(theme["evidenceIds"])}
    missing = [stage for stage in STAGE_THEMES if stage != "other" and stage not in covered
               and any(theme["stage"] == stage for theme in themes)]
    if missing:
        notes.append(f"No bullet covers these lifecycle stages that have evidence: {', '.join(missing)}.")
    return notes


def review_and_gate(meter: Meter, reviewer: ModelProvider, ctx: RunContext, draft: dict[str, Any],
                    judge: ModelProvider | None = None) -> tuple[dict[str, Any], Report, list[str]]:
    """The reviewer's verdict on a draft next to the gate and judge report, and the issues a revision must address."""
    review = review_draft(meter, reviewer, ctx, draft)
    report = check_output(meter, judge, assemble(draft, ctx), ctx)
    issues = [str(i) for i in report.violations] + [i["problem"] for i in review["issues"]]
    return {"verdict": review["verdict"], "issues": review["issues"], "gateClean": report.ok}, report, issues


def triage_context(meter: Meter, provider: ModelProvider, ctx: RunContext) -> RunContext:
    """Shared first step of both architectures: model calls judge the candidate records, code applies the result.

    The candidates go in batches (usually one), run in parallel; the returned context keeps the merged judgments in
    `ctx.triage`, enough to rebuild it offline. Records covered by a cached triage (`ctx.prior_triage`) are not sent
    again, so a run over an unchanged history makes no triage call.
    """
    payloads = ctx.triage_payloads()
    prior = ctx.prior_triage
    if not payloads:
        return ctx.with_triage(prior) if prior is not None else ctx
    with ThreadPoolExecutor(max_workers=min(len(payloads), MAX_PARALLEL_TRIAGE)) as pool:
        replies = list(pool.map(
            lambda payload: _call(meter, provider, ctx, "triage", payload, max_tokens=TRIAGE_MAX_TOKENS), payloads))
    fresh = Triage.merge([Triage.from_dict(reply) for reply in replies])
    return ctx.with_triage(prior.extended(fresh) if prior is not None else fresh)


def ask_candidate(meter: Meter, provider: ModelProvider, ctx: RunContext,
                  payload: dict[str, Any]) -> tuple[RunContext, list[dict[str, str]], list[str]]:
    """Shared step after the triage: questions for the candidate about what the evidence leaves unclear.

    Runs only when the context carries a question round (a ledger), and only over evidence groups with a record it has
    not seen before, so an unchanged history costs no call. Code keeps a question only if it names an eligible record.
    Returns the context, the accepted questions and the record IDs now seen. Asking is auxiliary: if the call fails,
    the run goes on without questions and the context carries a note saying so.
    """
    round_ = ctx.questions
    unseen = [c for c in ctx.clusters
              if round_ is not None and any(m.id not in round_.clarified for m in c.members)]
    if round_ is None or not unseen:
        return ctx, [], []
    wanted = {c.id for c in unseen}
    try:
        reply = _call(meter, provider, ctx, "clarify", {
            "experience": ctx.experience, "focus": ctx.focus, "max_questions": MAX_QUESTIONS_PER_RUN,
            "asked": list(round_.asked), "clusters": [c for c in payload["clusters"] if c["id"] in wanted]})
    except ProviderError:
        note = "The call that asks the candidate about unclear evidence failed, so no questions were asked this run."
        return replace(ctx, notes=[*ctx.notes, note]), [], []
    cluster_of = {i: e.cluster_id for i, e in ctx.evidence.items() if e.cluster_id in wanted}
    return ctx, accept_questions(reply, cluster_of, round_.asked), sorted({m.id for c in unseen for m in c.members})


def assign_themes(meter: Meter, provider: ModelProvider, ctx: RunContext) -> RunContext:
    """Shared step after the triage: give every eligible group a theme whose ID lasts across runs.

    Only with a ledger. Code places each group that has a record of a known theme; one call places the rest, so an
    unchanged history costs no call. The context returned carries the updated themes and the group-to-theme map. If the
    call fails or leaves a group out, that group stays unthemed this run with a note, and is placed in a later run.
    """
    if ctx.themes is None:
        return ctx
    assigned, unplaced = carry_over(ctx.clusters, ctx.themes)
    themes, notes = ctx.themes, list(ctx.notes)
    if unplaced:
        wanted = {c.id for c in unplaced}
        try:
            reply = _call(meter, provider, ctx, "themes", {
                "focus": ctx.focus, "themes": [t.brief() for t in themes if t.evidence_ids],
                "clusters": [c for c in ctx.payload()["clusters"] if c["id"] in wanted]})
            placed, created = accept_assignments(reply, unplaced, themes)
            assigned, themes = assigned | placed, (*themes, *created)
            missing = len(wanted - set(placed))
        except ProviderError:
            missing = len(wanted)
        if missing:
            notes.append(f"{missing} evidence group(s) could not be placed in a theme this run; a later run will "
                         "try again.")
    return replace(ctx, themes=apply_assignments(themes, ctx.clusters, assigned), theme_of=assigned, notes=notes)


def _finish(result: RunResult, ctx: RunContext, started: float, generation: dict[str, Any],
            judge: ModelProvider | None = None) -> RunResult:
    output = assemble(generation, ctx)
    # Pruning reads the draft's structure, so it runs only on a draft that fits the schema; a malformed one goes
    # straight to the gate, which reports it as a schema violation.
    if CV_OUTPUT_VALIDATOR.is_valid(output):
        before = len(output["warnings"])
        output = prune_unproven_skills(prune_unknown_citations(output, ctx), ctx)
        result.pruned = output["warnings"][before:]
        if result.themes:
            notes = _theme_notes(result.themes, output["experience"]["bullets"], ctx)
            output = {**output, "warnings": [*output["warnings"], *notes]}
    result.report = check_output(result.meter, judge, output, ctx)
    result.output = omit_flagged_summary(output, result.report)
    if ctx.themes is not None:
        result.bullet_themes = ctx.bullet_themes(output)
    result.status = "ok" if result.report.ok else "violations"
    result.gaps = list(result.triage.unmet_requirements) if result.triage else []
    result.duration_ms = (time.perf_counter() - started) * 1000
    return result


def _insufficient(result: RunResult, ctx: RunContext, started: float) -> RunResult:
    result.status = "insufficient_evidence"
    result.output = {"professionalSummary": None, "skills": [],
                     "experience": {**ctx.experience, "bullets": []}, "warnings": list(ctx.notes)}
    result.duration_ms = (time.perf_counter() - started) * 1000
    return result


def run_single(ctx: RunContext, provider: ModelProvider, judge: ModelProvider | None = None) -> RunResult:
    """Architecture A: triage, one generation call, the gate and the claim judge, at most one repair call."""
    started, result = time.perf_counter(), RunResult("single", "error")
    try:
        ctx = triage_context(result.meter, provider, ctx)
        result.triage = ctx.triage
        if ctx.status != "ok":
            return _insufficient(result, ctx, started)
        ctx = assign_themes(result.meter, provider, ctx)
        result.ledger_themes = ctx.themes
        payload = ctx.payload()
        ctx, result.questions, result.clarified = ask_candidate(result.meter, provider, ctx, payload)
        generation = _call(result.meter, provider, ctx, "single", payload)
        result.first_draft = assemble(generation, ctx)
        report = check_output(result.meter, judge, result.first_draft, ctx)
        result.first_pass_clean = report.ok
        result.first_pass_codes = sorted(report.codes)
        result.first_pass_violations = [str(i) for i in report.violations]
        if not report.ok:
            repair = {**payload, "violations": [str(i) for i in report.violations], "previous": generation}
            generation = _call(result.meter, provider, ctx, "single-repair", repair, prompt_stage="single")
        return _finish(result, ctx, started, generation, judge)
    except ProviderError as error:
        result.error, result.duration_ms = str(error), (time.perf_counter() - started) * 1000
        return result


def run_workflow(ctx: RunContext, provider: ModelProvider, reviewer: ModelProvider | None = None,
                 judge: ModelProvider | None = None) -> RunResult:
    """Architecture B: triage, analyst, parallel skills and relevance, writer, reviewer, at most one revision.

    A fixed sequence of specialized model calls: a workflow, not autonomous multi-agent delegation. The reviewer may be
    another model than the one that writes, which removes the bias of a model reviewing its own text.
    """
    started, result = time.perf_counter(), RunResult("workflow", "error")
    meter = result.meter
    try:
        ctx = triage_context(meter, provider, ctx)
        result.triage = ctx.triage
        if ctx.status != "ok":
            return _insufficient(result, ctx, started)
        ctx = assign_themes(meter, provider, ctx)
        result.ledger_themes = ctx.themes
        payload = ctx.payload()
        ctx, result.questions, result.clarified = ask_candidate(meter, provider, ctx, payload)
        result.themes = prune_analysis(_call(meter, provider, ctx, "analyst", payload), ctx)

        branches: dict[str, Callable[[], dict[str, Any]]] = {
            "skills": lambda: _call(meter, provider, ctx, "skills", payload)}
        if ctx.vacancy:
            branches["relevance"] = lambda: _call(meter, provider, ctx, "relevance", payload)
        with ThreadPoolExecutor(max_workers=len(branches)) as pool:
            futures = {name: pool.submit(fn) for name, fn in branches.items()}
            parts = {name: future.result() for name, future in futures.items()}

        writer_payload = {**payload, "analysis": writer_analysis(result.themes), "skills": parts["skills"]}
        if "relevance" in parts:
            writer_payload["rankings"] = parts["relevance"]
        draft = _call(meter, provider, ctx, "writer", writer_payload)

        review, report, issues = review_and_gate(meter, reviewer or provider, ctx, draft, judge)
        result.first_draft = assemble(draft, ctx)
        result.review = review
        result.first_pass_clean = report.ok and review["verdict"] == "pass"
        result.first_pass_codes = sorted(report.codes)
        result.first_pass_violations = [str(i) for i in report.violations]
        if not result.first_pass_clean:
            draft = _call(meter, provider, ctx, "writer-revision",
                          {**writer_payload, "revision_issues": issues, "previous": draft}, prompt_stage="writer")
        return _finish(result, ctx, started, draft, judge)
    except ProviderError as error:
        result.error, result.duration_ms = str(error), (time.perf_counter() - started) * 1000
        return result


STRATEGIES: dict[str, Callable[..., RunResult]] = {
    "single": run_single, "workflow": run_workflow}
