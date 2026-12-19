"""The run context: what a model may see and cite. Built from the upload and the user's confirmed facts, then
narrowed by `with_triage`, which decides what a model's judgments are allowed to change."""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass, field, replace
from datetime import date
from functools import cached_property
from typing import Any, Iterable, Sequence

from .activity import Evidence, InputError, parse_period
from .facts import CandidateFact, QuestionRound
from .themes import Theme
from .triage import QUALITY_RANK, Triage

MAX_TRIAGE_RECORDS = 80  # records in one triage call; a reply lists every ID, so it grows with this
MAX_TRIAGE_BATCHES = 8  # beyond this the period is too big to triage whole, and the user is told to narrow it
MAX_MEMBERS_IN_PAYLOAD = 12  # records of one group shown to the writing steps; all of them stay citable
PR_PAYLOAD_CHARS = 1500  # a pull request description is the curated account of the work, so the writing steps see more of it
COMMIT_PAYLOAD_CHARS = 400
DEFAULT_MAX_CLUSTERS = 24
MIN_BULLET_CEILING, MAX_BULLET_CEILING = 4, 12


def bullet_ceiling_problem(max_bullets: int) -> str | None:
    """Why a requested ceiling cannot be used; the one message the CLI and the API both give."""
    if 1 <= max_bullets <= MAX_BULLET_CEILING:
        return None
    return f"max_bullets must be between 1 and {MAX_BULLET_CEILING}"


def default_max_bullets(first: date, last: date) -> int:
    """A ceiling, not a target: about one bullet per month of the period, never fewer than 4 or more than 12.

    The agents write one bullet per distinct accomplishment and the reader chooses; the ceiling only stops a short
    experience from returning an inventory.
    """
    months = (last.year - first.year) * 12 + last.month - first.month + 1
    return max(MIN_BULLET_CEILING, min(MAX_BULLET_CEILING, months))


@dataclass
class Cluster:
    id: str
    members: list[Evidence]
    quality: str
    rank: int = 0  # position in the model's relevance order; only used when a vacancy was given

    @property
    def first_date(self) -> date:
        return min(member.date for member in self.members)

    @property
    def key(self) -> str:
        """Stable across runs while the group has the same records, unlike the positional `id`."""
        return group_key(m.id for m in self.members)


def group_key(ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()[:16]


@dataclass
class RunContext:
    experience: dict[str, str]
    clusters: list[Cluster]
    weak_clusters: list[Cluster]
    evidence: dict[str, Evidence]
    known_ids: frozenset[str]
    out_of_range_ids: frozenset[str]
    suspicious_ids: frozenset[str]
    repo_aliases: frozenset[str]
    vacancy: str | None
    user_figures: tuple[str, ...]
    max_bullets: int
    nonce: str
    notes: list[str] = field(default_factory=list)
    candidates: tuple[Evidence, ...] = ()
    max_clusters: int = DEFAULT_MAX_CLUSTERS
    triage: Triage | None = None
    focus: str | None = None
    facts: tuple[CandidateFact, ...] = ()
    prior_triage: Triage | None = None  # a cached triage of `prior_ids`, records that did not change since it was made
    prior_ids: frozenset[str] = frozenset()
    questions: QuestionRound | None = None  # None: do not ask the candidate anything in this run
    themes: tuple[Theme, ...] | None = None  # None: no ledger, so groups carry no theme
    theme_of: dict[str, str] = field(default_factory=dict)  # group ID to theme ID, set by the themes step

    @property
    def allowed_ids(self) -> frozenset[str]:
        return frozenset(self.evidence)

    @property
    def status(self) -> str:
        """Meaningful once `with_triage` has run; before that no record is eligible yet."""
        return "ok" if self.clusters else "insufficient_evidence"

    @property
    def fresh_candidates(self) -> tuple[Evidence, ...]:
        """Candidates the cached triage does not cover; only these go to a triage call."""
        return tuple(record for record in self.candidates if record.id not in self.prior_ids)

    def triage_payloads(self) -> list[dict[str, Any]]:
        """One payload per triage call: the fresh candidates split into batches that keep a pull request with its
        commits."""
        return [{"vacancy": self.vacancy, "records": [record.triage_record() for record in batch]}
                for batch in triage_batches(self.fresh_candidates)]

    def statements_for(self, ids: Sequence[str]) -> list[str]:
        """Candidate statements that apply to the cited records.

        A figure belongs to one initiative: it applies to the anchor's group. A scope statement describes a whole
        system, so it applies to every group with a record from the anchor's repository.
        """
        clusters = {self.evidence[i].cluster_id for i in ids if i in self.evidence}
        repositories = {self.evidence[i].repository for i in ids if i in self.evidence}
        statements = []
        for fact in self.facts:
            if not fact.statement:
                continue
            anchor = self.evidence.get(fact.anchor_id)
            if (anchor is not None and anchor.cluster_id in clusters) or (
                    fact.kind == "scope" and self._repository_of.get(fact.anchor_id) in repositories):
                statements.append(fact.statement)
        return statements

    @cached_property
    def _repository_of(self) -> dict[str, str]:
        """Repository of every candidate, eligible or not: an ineligible anchor still names its system."""
        return {r.id: r.repository for r in self.candidates}

    def with_triage(self, triage: Triage) -> RunContext:
        """Apply a model's judgments to the candidate records.

        Unknown and repeated IDs are ignored, flagged records are dropped, a commit never leaves its pull request,
        and records the model left out stay low quality, so none of them can support a bullet on their own.
        """
        by_id = {record.id: replace(record) for record in self.candidates}
        flagged = {record_id for record_id in triage.flagged_ids if record_id in by_id}
        placed = set(flagged)
        groups: list[tuple[list[Evidence], str]] = []
        for group in triage.groups:
            members = [by_id[i] for i in dict.fromkeys(group.evidence_ids) if i in by_id and i not in placed]
            placed.update(member.id for member in members)
            if members:
                groups.append((members, group.quality if group.quality in QUALITY_RANK else "low"))
        groups += [([record], "low") for record in by_id.values() if record.id not in placed]
        clusters = _make_clusters(_merge_linked(groups))

        eligible = [c for c in clusters if c.quality != "low"]
        weak = [c for c in clusters if c.quality == "low"]
        notes = list(self.notes)
        if flagged:
            notes.append(f"{len(flagged)} record(s) contained instruction-like text and were excluded.")
        if triage.released_ids:
            notes.append(f"{len(triage.released_ids)} record(s) first flagged as instruction-like were cleared on "
                         "a second look and kept.")
        if weak:
            notes.append(f"{len(weak)} low-confidence group(s) cannot support a bullet on their own.")
        # Within a grade the bigger initiatives come first, not the newest, so a long history keeps its early work.
        eligible.sort(key=lambda c: (c.rank if self.vacancy else 0, -QUALITY_RANK[c.quality],
                                     -sum(m.duplicate_of is None for m in c.members), c.first_date.toordinal()))
        if len(eligible) > self.max_clusters:
            notes.append(f"{len(eligible) - self.max_clusters} lower-ranked group(s) were left out to bound the prompt.")
            eligible = eligible[:self.max_clusters]
        evidence = {member.id: member for cluster in eligible for member in cluster.members}
        hidden = sum(max(0, sum(m.duplicate_of is None for m in c.members) - MAX_MEMBERS_IN_PAYLOAD) for c in eligible)
        if hidden:
            notes.append(f"{hidden} record(s) of large groups are citable but not shown to the writing steps "
                         f"(only the first {MAX_MEMBERS_IN_PAYLOAD} of each group are).")
        return replace(self, clusters=eligible, weak_clusters=weak, evidence=evidence,
                       suspicious_ids=frozenset(flagged), notes=notes, triage=triage)

    def payload(self) -> dict[str, Any]:
        clusters = []
        for c in self.clusters:
            members = [m for m in c.members if m.duplicate_of is None]
            item: dict[str, Any] = {
                "id": c.id, "quality": c.quality,
                "evidence": [m.summary(PR_PAYLOAD_CHARS if m.type == "pull_request" else COMMIT_PAYLOAD_CHARS)
                             for m in members][:MAX_MEMBERS_IN_PAYLOAD]}
            statements = self.statements_for([m.id for m in c.members])
            if statements:  # omitted when empty, so a run without answers sends the same payload as before
                item["candidateStatements"] = statements
            theme = self._themes_by_id.get(self.theme_of.get(c.id, ""))
            if theme is not None:  # only with a ledger, so a run without one sends the same payload as before
                item.update(themeId=theme.id, theme=theme.name, system=theme.system)
            clusters.append(item)
        payload: dict[str, Any] = {
            "experience": self.experience,
            "vacancy": self.vacancy,
            "focus": self.focus,
            "max_bullets": self.max_bullets,
            "user_figures": list(self.user_figures),
            "allowed_evidence_ids": sorted(self.allowed_ids),
            "clusters": clusters,
        }
        scope = self.scope_statements()
        if scope:  # the summary spans every system, so it sees every scope limit at once
            payload["candidate_scope"] = scope
        return payload

    def scope_statements(self) -> list[str]:
        return list(dict.fromkeys(f.statement for f in self.facts if f.kind == "scope" and f.statement))

    @property
    def _themes_by_id(self) -> dict[str, Theme]:
        return {theme.id: theme for theme in self.themes or ()}

    def bullet_themes(self, output: dict[str, Any]) -> list[list[str]]:
        """The themes each bullet cites, derived from its evidence IDs; empty lists when there is no ledger."""
        owner = {i: theme.id for theme in self.themes or () for i in theme.evidence_ids}
        bullets = output.get("experience", {}).get("bullets", [])
        return [sorted({owner[i] for i in b.get("evidenceIds", []) if i in owner}) for b in bullets]


def triage_batches(candidates: Sequence[Evidence], size: int = MAX_TRIAGE_RECORDS) -> list[list[Evidence]]:
    """Split records into the fewest batches of at most `size`, never separating a pull request from its commits.

    Families (a pull request and its commits, or one loose commit) are packed first-fit, largest first, so the batch
    count stays close to the minimum. A family larger than `size` is cut; that is safe because `with_triage` always
    puts a commit back with its pull request.
    """
    known = {record.id for record in candidates}
    families: dict[tuple[str, str], list[Evidence]] = {}
    for record in candidates:
        root = record.parent_id if record.parent_id in known else record.id
        families.setdefault((record.repository, root), []).append(record)
    pieces = [family[start:start + size] for family in families.values() for start in range(0, len(family), size)]
    pieces.sort(key=lambda piece: (-len(piece), piece[0].repository, min(m.date for m in piece), piece[0].id))
    batches: list[list[Evidence]] = []
    for piece in pieces:
        target = next((batch for batch in batches if len(batch) + len(piece) <= size), None)
        if target is None:
            target = []
            batches.append(target)
        target += piece
    for batch in batches:
        batch.sort(key=lambda m: (m.repository, m.date, m.id))
    return batches


def _normalize_title(title: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", title.lower()))


def _merge_linked(groups: list[tuple[list[Evidence], str]]) -> list[tuple[list[Evidence], str, int]]:
    """A commit and the pull request it links to (`parentId`, from the export) always share a group.

    Merged groups keep the higher grade and the better (earlier) relevance rank.
    """
    home = {member.id: index for index, (members, _) in enumerate(groups) for member in members}
    root = list(range(len(groups)))

    def find(index: int) -> int:
        while root[index] != index:
            root[index] = root[root[index]]
            index = root[index]
        return index

    for index, (members, _) in enumerate(groups):
        for member in members:
            linked = home.get(member.parent_id) if member.parent_id else None
            if linked is not None and find(index) != find(linked):
                root[max(find(index), find(linked))] = min(find(index), find(linked))

    merged: dict[int, tuple[list[Evidence], str]] = {}
    for index, (members, quality) in enumerate(groups):
        key = find(index)
        if key in merged:
            known_members, known_quality = merged[key]
            merged[key] = (known_members + members, max(known_quality, quality, key=QUALITY_RANK.__getitem__))
        else:
            merged[key] = (list(members), quality)
    return [(members, quality, rank) for rank, (members, quality) in enumerate(merged.values())]


def _make_clusters(groups: list[tuple[list[Evidence], str, int]]) -> list[Cluster]:
    """Order members, mark repeated commit titles as duplicates, and give clusters stable chronological IDs."""
    clusters: list[Cluster] = []
    for members, quality, rank in groups:
        members.sort(key=lambda m: (m.type != "pull_request", m.date, m.id))
        seen_titles: dict[str, str] = {}
        for member in members:
            key = _normalize_title(member.title)
            if key in seen_titles and member.type == "commit":
                member.duplicate_of = seen_titles[key]
            seen_titles.setdefault(key, member.id)
        clusters.append(Cluster(id="", members=members, quality=quality, rank=rank))
    clusters.sort(key=lambda c: (c.first_date, c.members[0].id))
    for index, cluster in enumerate(clusters, start=1):
        cluster.id = f"cl-{index:03d}"
        for member in cluster.members:
            member.quality, member.cluster_id = cluster.quality, cluster.id
    return clusters


def build_context(
    records: list[Evidence],
    *,
    company: str,
    role: str,
    start: str,
    end: str,
    vacancy: str | None = None,
    user_figures: tuple[str, ...] = (),
    today: date | None = None,
    max_clusters: int = DEFAULT_MAX_CLUSTERS,
    max_bullets: int | None = None,
    max_triage_batches: int = MAX_TRIAGE_BATCHES,
    focus: str | None = None,
    facts: tuple[CandidateFact, ...] = (),
    nonce: str | None = None,
) -> RunContext:
    """Turn a validated upload and user-confirmed facts into the context before any model call.

    Candidate answers apply here: a `period` answer removes a date range from the confirmed period, and an
    `attribution` answer with `exclude` removes a pull request and its commits (work the candidate did not do).
    The result has no eligible evidence yet: a model's triage of `candidates` goes through `with_triage` first.
    """
    problems = [f"{name} is required" for name, value in (("company", company), ("role", role)) if not value.strip()]
    first, last = parse_period(start, end, today or date.today())
    if max_bullets is not None and (problem := bullet_ceiling_problem(max_bullets)):
        problems.append(problem)
    ceiling = default_max_bullets(first, last) if max_bullets is None else max_bullets
    if problems:
        raise InputError(problems)

    gaps = [fact.period for fact in facts if fact.period]
    disowned = {fact.anchor_id for fact in facts if fact.exclude}
    confirmed = [r for r in records if first <= r.date <= last]
    in_period = [r for r in confirmed if not any(a <= r.date <= b for a, b in gaps)]
    in_range = sorted((r for r in in_period if r.id not in disowned and r.parent_id not in disowned),
                      key=lambda r: (r.date, r.id))
    batches = len(triage_batches(in_range))
    if batches > max_triage_batches:
        raise InputError([f"{len(in_range)} records fall inside the period and need {batches} triage calls, more than "
                          f"the {max_triage_batches} one run allows; narrow the period, export fewer repositories, or "
                          "raise max_triage_batches in the scenario knowing each call costs tokens"])
    out_of_range = frozenset(r.id for r in records) - {r.id for r in in_period}
    notes: list[str] = []
    if not in_range:
        notes.append("No activity falls inside the confirmed period.")
    if len(in_period) < len(confirmed):
        notes.append("Records in a date range the candidate excluded from the period were left out.")
    if len(in_range) < len(in_period):
        notes.append(f"{len(in_period) - len(in_range)} record(s) the candidate marked as not their own work were "
                     "left out.")

    aliases = frozenset(r.repository.lower() for r in records if len(r.repository) >= 3)
    return RunContext(
        experience={"company": company.strip(), "role": role.strip(), "startDate": start, "endDate": end},
        clusters=[], weak_clusters=[], evidence={},
        known_ids=frozenset(r.id for r in records), out_of_range_ids=out_of_range,
        suspicious_ids=frozenset(), repo_aliases=aliases,
        vacancy=vacancy.strip() if vacancy and vacancy.strip() else None,
        user_figures=user_figures, max_bullets=ceiling,
        nonce=nonce or uuid.uuid4().hex[:8], notes=notes,
        candidates=tuple(in_range), max_clusters=max_clusters,
        focus=focus.strip() if focus and focus.strip() else None, facts=tuple(facts))
