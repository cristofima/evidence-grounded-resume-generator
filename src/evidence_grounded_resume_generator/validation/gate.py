"""Deterministic final validator: the gate that decides whether generated content may be exported.

Style rules mirror cv-architect's docs/CV-VARIANT-GUIDE.md (no dash connectors, no cliches, lead-verb
limit, no figure without a source, no leadership verb the evidence does not state).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft202012Validator

from ..contracts.schemas import CV_OUTPUT_SCHEMA
from ..evidence.context import RunContext
from ..evidence.triage import QUALITY_RANK
from .text import figures, first_word

MAX_BULLET_CHARS = 340  # three rendered lines, the most cv-architect allows; the prompt asks for 300 so a repair has room
MAX_LEAD_VERB_USES = 2
MIN_QUOTE_CHARS = 3

COUNT_WORDS = r"(?:\d[\d,.]*|one|two|three|four|five|six|seven|eight|nine|ten|dozens?|hundreds?)"
COUNT_PATTERN = re.compile(
    rf"\b{COUNT_WORDS}\s+(?:[\w-]+\s+){{0,2}}(?:commits?|pull requests?|prs?|repositories|repos?)\b", re.IGNORECASE)
HASH_PATTERN = re.compile(r"\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}\b", re.IGNORECASE)
URL_PATTERN = re.compile(r"https?://|www\.", re.IGNORECASE)
DASH_PATTERN = re.compile(r"\s[-\u2013\u2014]{1,2}\s|--|[\u2013\u2014]")
CLICHES = re.compile(
    r"\b(results-driven|team player|detail-oriented|hardworking|passionate about|proven track record|"
    r"dynamic professional|extensive experience|leverag\w*|synerg\w*|self-starter|responsible for|"
    r"think outside the box)\b", re.IGNORECASE)
DURATION_PATTERN = re.compile(
    r"\b(?:\d+\+?|an?|one|two|three|four|five|six|seven|eight|nine|ten|several|many)\s+(?:\w+\s+)?"
    r"(?:years?|months?)\b|\b(?:years?|months?)\s+of\s+experience\b", re.IGNORECASE)
LEADERSHIP = frozenset("led lead leading managed manage managing mentored spearheaded directed headed supervised owned".split())
# The shape of code rather than a vocabulary: a file name, snake_case, camelCase or PascalCase with several words,
# or text in backticks. Acronyms such as gRPC, mTLS or PostgreSQL do not have that shape.
CODE_IDENTIFIER = re.compile(
    r"`|\b[\w.-]+\.(?:md|py|cs|csproj|sln|json|ya?ml|toml|txt|bicep|tfvars?|xml|sh|ps1|ini|cfg|lock)\b"
    r"|\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b|\b[a-z]+(?:[A-Z][a-z0-9]+){2,}\b|\b(?:[A-Z][a-z0-9]+){4,}\b")


@dataclass(frozen=True)
class Issue:
    code: str
    message: str
    bullet: int | None = None

    def __str__(self) -> str:
        where = f" (bullet {self.bullet + 1})" if self.bullet is not None else ""
        return f"{self.code}{where}: {self.message}"


@dataclass
class Report:
    violations: list[Issue] = field(default_factory=list)
    warnings: list[Issue] = field(default_factory=list)
    schema_valid: bool = True

    @property
    def ok(self) -> bool:
        return not self.violations

    @property
    def codes(self) -> set[str]:
        return {issue.code for issue in self.violations}


def assemble(generation: dict[str, Any], ctx: RunContext) -> dict[str, Any]:
    """Combine model-written sections with the user-confirmed employment facts."""
    model_warnings = generation.get("warnings")
    return {
        "professionalSummary": generation.get("professionalSummary"),
        "skills": generation.get("skills", []),
        "experience": {**ctx.experience, "bullets": generation.get("bullets", [])},
        "warnings": (model_warnings if isinstance(model_warnings, list) else []) + ctx.notes,
    }


def _id_issues(ids: list[str], ctx: RunContext, bullet: int | None) -> list[Issue]:
    issues = []
    for evidence_id in ids:
        if evidence_id in ctx.allowed_ids:
            continue
        if evidence_id in ctx.out_of_range_ids:
            code, why = "out-of-range-evidence", "is outside the confirmed period"
        elif evidence_id in ctx.suspicious_ids or evidence_id in ctx.known_ids:
            code, why = "ineligible-evidence", "was excluded (low confidence or instruction-like text)"
        else:
            code, why = "unknown-evidence-id", "does not exist in the upload"
        issues.append(Issue(code, f"{evidence_id} {why}", bullet))
    return issues


def _identifier_issues(text: str, ctx: RunContext, bullet: int | None) -> list[Issue]:
    issues: list[Issue] = []
    if HASH_PATTERN.search(text) or URL_PATTERN.search(text):
        issues.append(Issue("blocked-identifier", "contains a hash or URL", bullet))
    lowered = text.lower()
    leaked = [a for a in ctx.repo_aliases if re.search(rf"(?<![\w-]){re.escape(a)}(?![\w-])", lowered)]
    leaked += [i for i in ctx.known_ids if len(i) >= 4 and re.search(rf"(?<![\w-]){re.escape(i.lower())}(?![\w-])", lowered)]
    if leaked:
        issues.append(Issue("blocked-identifier", "contains a repository name or evidence ID", bullet))
    return issues


def _text_issues(text: str, haystack: str, ctx: RunContext, bullet: int | None) -> list[Issue]:
    issues: list[Issue] = []
    if COUNT_PATTERN.search(text):
        issues.append(Issue("blocked-count", "mentions a commit, pull request or repository count", bullet))
    issues += _identifier_issues(text, ctx, bullet)
    code = CODE_IDENTIFIER.search(text)
    if code:
        issues.append(Issue("code-identifier", f"'{code.group(0)}' is a file name or code identifier; describe it in plain words",
                            bullet))
    lowered = text.lower()
    allowed = figures(haystack) | figures(" ".join(ctx.user_figures))
    extra = sorted(figures(text) - allowed)
    if extra:
        issues.append(Issue("unsupported-figure", f"figure(s) {', '.join(extra)} not in the cited evidence", bullet))
    # "platform-managed" and "managed identity" are product wording, not a claim of having managed people
    claim_text = re.sub(r"-managed\b|\bmanaged\s+identit", " ", lowered)
    verbs = {w for w in re.findall(r"[a-z]+", claim_text) if w in LEADERSHIP} - set(re.findall(r"[a-z]+", haystack))
    if verbs:
        issues.append(Issue("unsupported-leadership", f"claims '{sorted(verbs)[0]}' without evidence", bullet))
    if DURATION_PATTERN.search(text):
        issues.append(Issue("blocked-duration", "states a length of experience", bullet))
    if DASH_PATTERN.search(text):
        issues.append(Issue("style-dash", "uses a dash as a clause connector", bullet))
    if CLICHES.search(text):
        issues.append(Issue("style-cliche", "contains a banned cliche", bullet))
    return issues


def _clusters_of(ids: list[str], ctx: RunContext) -> set[str]:
    """Initiatives (cluster IDs) the cited eligible records belong to."""
    return {cluster for i in ids if i in ctx.evidence and (cluster := ctx.evidence[i].cluster_id)}


def _haystack(ids: list[str], ctx: RunContext) -> str:
    return " ".join(" ".join(ctx.evidence[i].haystack() for i in ids if i in ctx.evidence).split())


def _claim_haystack(ids: list[str], ctx: RunContext) -> str:
    """What a claim citing `ids` may rest on: the records plus the candidate's statements about their initiatives.

    A figure the candidate confirmed for one initiative is therefore allowed only in bullets that cite it.
    """
    return " ".join([_haystack(ids, ctx), *ctx.statements_for(ids)]).lower()


def _contains(haystack: str, needle: str) -> bool:
    """Literal match of a lower-cased, whitespace-collapsed needle; a word edge is required only where the needle has one."""
    head = r"(?<![a-z0-9])" if needle[:1].isalnum() else ""
    tail = r"(?![a-z0-9])" if needle[-1:].isalnum() else ""
    return bool(needle) and re.search(head + re.escape(needle) + tail, haystack) is not None


def _quote_in(quote: str, haystack: str) -> bool:
    needle = " ".join(quote.lower().split())
    return len(needle) >= MIN_QUOTE_CHARS and _contains(haystack, needle)


def prune_unknown_citations(output: dict[str, Any], ctx: RunContext) -> dict[str, Any]:
    """Drop cited IDs that do not exist in the upload when the bullet or skill group keeps at least one valid ID.

    Final output only. A made-up ID proves nothing, so omitting it loses nothing; every other check (figures, skill
    quotes) still runs against the IDs that remain. Excluded or out-of-period IDs are real records and stay violations.
    """
    removed = 0

    def clean(ids: list[str]) -> list[str]:
        nonlocal removed
        kept = [i for i in ids if i in ctx.known_ids]
        if kept and len(kept) < len(ids):
            removed += len(ids) - len(kept)
            return kept
        return ids

    bullets = [{**b, "evidenceIds": clean(b["evidenceIds"])} for b in output["experience"]["bullets"]]
    skills = [{**g, "evidenceIds": clean(g["evidenceIds"])} for g in output["skills"]]
    if not removed:
        return output
    return {**output, "skills": skills, "experience": {**output["experience"], "bullets": bullets},
            "warnings": [*output["warnings"], f"{removed} cited ID(s) that do not exist in the upload were removed"]}


def prune_unproven_skills(output: dict[str, Any], ctx: RunContext) -> dict[str, Any]:
    """Omit skills whose quote is not literally in the eligible evidence, and say so in the warnings.

    Run on the final output only, after the repair had its chance: an unproven skill is dropped instead of blocking the
    whole resume ("prefer omission over an unsupported claim"). Code verifies the quote; it never invents a replacement.
    """
    everything = _haystack(sorted(ctx.allowed_ids), ctx)
    kept_groups: list[dict[str, Any]] = []
    dropped: list[str] = []
    for group in output["skills"]:
        items = [item for item in group["items"] if _quote_in(item["quote"], everything)]
        dropped += [item["name"] for item in group["items"] if item not in items]
        if items:
            kept_groups.append({**group, "items": items})
    if not dropped:
        return output
    note = f"{len(dropped)} skill(s) were left out because their quote is not in the evidence: {', '.join(dropped)}"
    return {**output, "skills": kept_groups, "warnings": [*output["warnings"], note]}


def _skill_issues(group: dict[str, Any], position: int, everything: str, ctx: RunContext) -> tuple[list[Issue], list[Issue]]:
    """Skills are named freely by the model but must quote the evidence; code only checks the quote is really there.

    Whether the quote shows the named skill is a judgment for the reviewer and the user: a skill can have many names
    (a language shows up as a file extension), so no name-to-quote rule is applied here.
    """
    violations: list[Issue] = []
    warnings: list[Issue] = []
    where = f"skill group {position}"
    texts = [("category", group["category"])] + [(f"item {n}", i["name"]) for n, i in enumerate(group["items"], 1)]
    for label, text in texts:
        violations += [Issue(i.code, f"{where}, {label}: {i.message}") for i in _text_issues(text, everything, ctx, None)]
    cited = _haystack(group["evidenceIds"], ctx)
    vacancy = " ".join((ctx.vacancy or "").lower().split())
    for item in group["items"]:
        name, quote = item["name"], item["quote"]
        violations += [Issue(i.code, f"{where}, quote of '{name}': {i.message}") for i in _identifier_issues(quote, ctx, None)]
        if not _quote_in(quote, everything):
            code = "vacancy-term-without-evidence" if _contains(vacancy, " ".join(name.lower().split())) else "unsupported-skill"
            violations.append(Issue(code, f"skill '{name}': its quote does not appear in the eligible evidence; copy a "
                                          "short literal phrase (at most 40 characters) from a cited record, or remove the skill"))
        elif not _quote_in(quote, cited):
            warnings.append(Issue("weak-skill", f"skill '{name}': its quote is not in the cited evidence"))
    return violations, warnings


def validate_output(output: dict[str, Any], ctx: RunContext) -> Report:
    """Check an assembled CV-output against schema, evidence, period and writing constraints."""
    report = Report()
    schema_errors = list(Draft202012Validator(CV_OUTPUT_SCHEMA).iter_errors(output))
    if schema_errors:
        report.schema_valid = False
        report.violations += [Issue("schema", f"{'/'.join(map(str, e.path))}: {e.message}"[:200]) for e in schema_errors[:5]]
        return report

    bullets = output["experience"]["bullets"]
    if not bullets:
        report.violations.append(Issue("no-bullets", "no experience bullets were produced"))
    if len(bullets) > ctx.max_bullets:
        report.violations.append(Issue("too-many-bullets", f"{len(bullets)} bullets, limit {ctx.max_bullets}"))

    for index, bullet in enumerate(bullets):
        ids = bullet["evidenceIds"]
        id_issues = _id_issues(ids, ctx, index)
        report.violations += id_issues
        cited = [i for i in ids if i in ctx.evidence]
        best = max((QUALITY_RANK[ctx.evidence[i].quality] for i in cited), default=-1)
        if cited and best < QUALITY_RANK["medium"]:
            report.violations.append(Issue("low-evidence-only", "cites only low-confidence evidence", index))
        if len(bullet["text"]) > MAX_BULLET_CHARS:
            report.violations.append(Issue(
                "bullet-too-long", f"{len(bullet['text'])} characters, limit {MAX_BULLET_CHARS}; rewrite it in at most "
                f"{MAX_BULLET_CHARS - 40} by dropping the least important clause and keeping the result", index))
        haystack = _claim_haystack(ids, ctx)
        report.violations += _text_issues(bullet["text"], haystack, ctx, index)
        if bullet["confidence"] == "high" and cited and best < QUALITY_RANK["high"]:
            report.warnings.append(Issue("overconfident", "high confidence on medium evidence", index))

    by_cluster: dict[str, list[int]] = {}
    for index, bullet in enumerate(bullets):
        for cluster in _clusters_of(bullet["evidenceIds"], ctx):
            by_cluster.setdefault(cluster, []).append(index)
    for cluster, indexes in by_cluster.items():
        if len(indexes) > 1:
            report.warnings.append(Issue(
                "split-cluster", f"bullets {', '.join(str(i + 1) for i in indexes)} cite the same initiative"))

    anchors = {c.id: {m.id for m in c.members if m.type == "pull_request"} for c in ctx.clusters}
    for index, bullet in enumerate(bullets):
        cited_ids = set(bullet["evidenceIds"])
        for cluster in sorted(_clusters_of(bullet["evidenceIds"], ctx)):
            if anchors.get(cluster) and not anchors[cluster] & cited_ids:
                report.warnings.append(Issue(
                    "anchor-not-cited", "cites commits of an initiative but not its pull request", index))

    leads = Counter(first_word(b["text"]) for b in bullets)
    for verb, count in leads.items():
        if verb and count > MAX_LEAD_VERB_USES:
            report.violations.append(Issue("lead-verb-repeated", f"'{verb}' opens {count} bullets"))

    everything = _haystack(sorted(ctx.allowed_ids), ctx)
    summary = output["professionalSummary"]
    if summary:
        if len(ctx.clusters) < 2:
            report.violations.append(Issue("summary-without-evidence", "summary needs at least two evidence groups"))
        # A summary may rest on any record and on scope statements; a confirmed figure belongs to its own group's
        # bullets only (constraints rule 15), so figure statements do not count here.
        summary_haystack = " ".join([everything, *ctx.scope_statements()]).lower()
        report.violations += _text_issues(summary, summary_haystack, ctx, None)

    for position, group in enumerate(output["skills"], start=1):
        report.violations += _id_issues(group["evidenceIds"], ctx, None)
        violations, warnings = _skill_issues(group, position, everything, ctx)
        report.violations += violations
        report.warnings += warnings
    return report
