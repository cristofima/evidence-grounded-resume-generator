"""The run context: what a model may see and cite. Built from the upload and the user's confirmed facts, then
narrowed by `with_triage`, which decides what a model's judgments are allowed to change."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any, Sequence

from .activity import Evidence, InputError, parse_period
from .triage import QUALITY_RANK, Triage

MAX_TRIAGE_RECORDS = 80  # records in one triage call; a reply lists every ID, so it grows with this
MAX_TRIAGE_BATCHES = 8  # beyond this the period is too big to triage whole, and the user is told to narrow it
MAX_MEMBERS_IN_PAYLOAD = 12  # records of one group shown to the writing steps; all of them stay citable
PR_PAYLOAD_CHARS = 1500  # a pull request description is the curated account of the work, so the writing steps see more of it
COMMIT_PAYLOAD_CHARS = 400
DEFAULT_MAX_CLUSTERS = 24
MIN_BULLET_CEILING, MAX_BULLET_CEILING = 4, 12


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

    @property
    def allowed_ids(self) -> frozenset[str]:
        return frozenset(self.evidence)

    @property
    def status(self) -> str:
        """Meaningful once `with_triage` has run; before that no record is eligible yet."""
        return "ok" if self.clusters else "insufficient_evidence"

    def triage_payloads(self) -> list[dict[str, Any]]:
        """One payload per triage call: the candidates split into batches that keep a pull request with its commits."""
        return [{"vacancy": self.vacancy, "records": [record.triage_record() for record in batch]}
                for batch in triage_batches(self.candidates)]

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
        return {
            "experience": self.experience,
            "vacancy": self.vacancy,
            "focus": self.focus,
            "max_bullets": self.max_bullets,
            "user_figures": list(self.user_figures),
            "allowed_evidence_ids": sorted(self.allowed_ids),
            "clusters": [
                {"id": c.id, "quality": c.quality,
                 "evidence": [m.summary(PR_PAYLOAD_CHARS if m.type == "pull_request" else COMMIT_PAYLOAD_CHARS)
                              for m in c.members if m.duplicate_of is None][:MAX_MEMBERS_IN_PAYLOAD]}
                for c in self.clusters
            ],
        }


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
    nonce: str | None = None,
) -> RunContext:
    """Turn a validated upload and user-confirmed facts into the context before any model call.

    The result has no eligible evidence yet: a model's triage of `candidates` goes through `with_triage` first.
    """
    problems = [f"{name} is required" for name, value in (("company", company), ("role", role)) if not value.strip()]
    first, last = parse_period(start, end, today or date.today())
    if max_bullets is not None and not 1 <= max_bullets <= MAX_BULLET_CEILING:
        problems.append(f"max_bullets must be between 1 and {MAX_BULLET_CEILING}")
    ceiling = default_max_bullets(first, last) if max_bullets is None else max_bullets
    if problems:
        raise InputError(problems)

    in_range = sorted((r for r in records if first <= r.date <= last), key=lambda r: (r.date, r.id))
    batches = len(triage_batches(in_range))
    if batches > max_triage_batches:
        raise InputError([f"{len(in_range)} records fall inside the period and need {batches} triage calls, more than "
                          f"the {max_triage_batches} one run allows; narrow the period, export fewer repositories, or "
                          "raise max_triage_batches in the scenario knowing each call costs tokens"])
    out_of_range = frozenset(r.id for r in records) - {r.id for r in in_range}
    notes: list[str] = []
    if not in_range:
        notes.append("No activity falls inside the confirmed period.")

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
        focus=focus.strip() if focus and focus.strip() else None)
