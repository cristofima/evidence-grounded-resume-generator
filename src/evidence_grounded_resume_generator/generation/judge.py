"""A model judges the claims that have no fixed format; code only checks that the quoted support is really there.

The judge can add violations and never removes one. Which model passed the held-out cases is recorded in
`docs/claim-judge.md`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..contracts.schemas import JUDGE_SCHEMA
from ..evidence.context import RunContext
from ..models.base import ModelProvider, ProviderError
from ..models.metering import Meter
from ..validation.gate import Issue, Report, validate_output
from .prompts import render_user, system_for

JUDGE_BATCH = 6  # texts per call, the size the held-out cases were run with
JUDGE_MAX_TOKENS = 8000
MAX_EVIDENCE_CHARS = 60_000  # per claim, so a batch fits the model's context on a long history
NOT_JUDGED = ("Figures, leadership, scope, lengths of experience, cliches and record counts were not checked: this "
              "run had no claim judge.")
CODES = {"figure": "unsupported-figure", "leadership": "unsupported-leadership", "scope": "unsupported-scope",
         "experience-length": "blocked-duration", "cliche": "style-cliche", "record-count": "blocked-count"}
# The other categories are not allowed at all, whatever the evidence says
NEEDS_EVIDENCE = frozenset({"figure", "leadership", "scope"})
JUDGE_CODES = frozenset(CODES.values())
# Facts that can be checked block; scope and cliches take more judgment and were too noisy on real output to block
BLOCKING_CODES = frozenset({"unsupported-figure", "unsupported-leadership", "blocked-duration", "blocked-count"})


@dataclass(frozen=True)
class Claim:
    text: str
    evidence: str


@dataclass(frozen=True)
class Finding:
    code: str
    phrase: str


def _words(text: str) -> str:
    words = re.findall(r"[^\W_]+", text.lower())
    return f" {' '.join(words)} "


def _quoted(quote: str, evidence: str) -> bool:
    """The quote's words appear in order in the evidence; punctuation and markup are ignored."""
    needle = _words(quote)
    return bool(needle.strip()) and needle in _words(evidence)


def judge_claims(meter: Meter, provider: ModelProvider, claims: list[Claim], nonce: str) -> list[list[Finding]]:
    """The violations of each claim, in order. A reply that skips an item raises, so nothing passes unread."""
    payload = {"items": [{"item": n, "text": c.text, "evidence": c.evidence} for n, c in enumerate(claims, 1)]}
    reply = meter.call(provider, "judge", system_for("judge"), render_user("judge", payload, nonce), JUDGE_SCHEMA,
                       max_tokens=JUDGE_MAX_TOKENS, enforce_schema=True)
    answered = {entry["item"]: entry["claims"] for entry in reply["items"]}
    if len(answered) != len(reply["items"]) or set(answered) != set(range(1, len(claims) + 1)):
        raise ProviderError("stage 'judge' did not answer every item exactly once")
    return [[Finding(CODES[c["category"]], c["phrase"]) for c in answered[n]
             if c["category"] not in NEEDS_EVIDENCE or not (c["supported"] and _quoted(c["quote"], claim.evidence))]
            for n, claim in enumerate(claims, 1)]


def _evidence(ids: list[str], ctx: RunContext, statements: list[str]) -> str:
    """What the user or the candidate confirmed, then the cited records as text, cut at `MAX_EVIDENCE_CHARS`."""
    parts = [f"The candidate confirmed: {statement}" for statement in statements]
    parts += [f"The user confirmed the figure: {figure}" for figure in ctx.user_figures]
    for record in (ctx.evidence[i] for i in ids if i in ctx.evidence):
        stats = record.diff_stats
        lines = f" lines added: {stats['added']}, lines removed: {stats['removed']}." if stats else ""
        parts.append(record.haystack() + lines)
    return "\n\n".join(parts)[:MAX_EVIDENCE_CHARS]


def output_claims(output: dict[str, Any], ctx: RunContext) -> list[tuple[int | None, str, Claim]]:
    """Every free text of a schema-valid output, as (bullet index, where, claim against the evidence it rests on)."""
    claims: list[tuple[int | None, str, Claim]] = []
    cited: dict[str, None] = {}
    for index, bullet in enumerate(output["experience"]["bullets"]):
        ids = bullet["evidenceIds"]
        cited.update(dict.fromkeys(ids))
        claims.append((index, "bullet", Claim(bullet["text"], _evidence(ids, ctx, ctx.statements_for(ids)))))
    for position, group in enumerate(output["skills"], 1):
        ids = group["evidenceIds"]
        text = f"{group['category']}: {', '.join(item['name'] for item in group['items'])}"
        claims.append((None, f"skill group {position}", Claim(text, _evidence(ids, ctx, []))))
    if output["professionalSummary"]:
        # A figure confirmed for one group belongs to that group's bullets; the summary gets scope statements only
        evidence = _evidence(list(cited), ctx, ctx.scope_statements())
        claims.append((None, "summary", Claim(output["professionalSummary"], evidence)))
    return claims


def check_output(meter: Meter, judge: ModelProvider | None, output: dict[str, Any], ctx: RunContext,
                 *, require_clean_gate: bool = False) -> Report:
    """The gate's report plus the judge's findings, blocking or warning by code (`BLOCKING_CODES`).

    Without a judge the report says so. Export can skip judging a draft the gate already blocked. A failing judge
    raises, so an output is never exported as if it was checked.
    """
    report = validate_output(output, ctx)
    if not report.schema_valid:
        return report
    if judge is None:
        report.warnings.append(Issue("not-judged", NOT_JUDGED))
        return report
    if require_clean_gate and not report.ok:
        return report
    claims = output_claims(output, ctx)
    for start in range(0, len(claims), JUDGE_BATCH):
        batch = claims[start:start + JUDGE_BATCH]
        found = judge_claims(meter, judge, [claim for _, _, claim in batch], ctx.nonce)
        for (index, where, _), findings in zip(batch, found):
            label = "" if where == "bullet" else f"{where}: "
            for f in findings:
                if f.code in BLOCKING_CODES:
                    report.violations.append(Issue(
                        f.code, f"{label}'{f.phrase}' is not supported by the cited evidence; remove it or state only "
                                "what the evidence states", index, where == "summary"))
                else:
                    report.warnings.append(Issue(
                        f.code, f"{label}check '{f.phrase}', the claim judge found no support for it", index))
    return report


def omit_flagged_summary(output: dict[str, Any], report: Report) -> dict[str, Any]:
    """Final output only: leave out a summary that still has a blocking finding, and keep the rest exportable.

    Prefer omission over an unsupported claim. The findings stay as warnings.
    """
    flagged = [issue for issue in report.violations if issue.summary]
    if not flagged:
        return output
    report.violations = [issue for issue in report.violations if not issue.summary]
    report.warnings += flagged
    note = f"The professional summary was left out: {len(flagged)} claim(s) in it had no support in the evidence."
    return {**output, "professionalSummary": None, "warnings": [*output["warnings"], note]}
