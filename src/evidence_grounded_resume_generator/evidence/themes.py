"""Themes with stable IDs: one initiative keeps one ID across runs while new work on it arrives.

Code carries a theme over to any group whose records already belong to it; only groups with no known record need the
model's judgment (the shared `themes` step), and its reply reaches the ledger only as IDs code can verify plus a short
name, system and stage per new theme.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Sequence

from ..contracts.schemas import MAX_THEME_TEXT, STAGE_THEMES

if TYPE_CHECKING:
    from .context import Cluster


@dataclass(frozen=True)
class Theme:
    id: str  # t-<number>, never reused
    name: str
    system: str
    stage: str
    evidence_ids: tuple[str, ...] = ()

    @property
    def number(self) -> int:
        return int(self.id.removeprefix("t-"))

    def brief(self) -> dict[str, str]:
        """What a model sees of a known theme: no evidence IDs, so it judges by meaning."""
        return {"id": self.id, "name": self.name, "system": self.system, "stage": self.stage}

    def to_dict(self) -> dict[str, Any]:
        return {**self.brief(), "evidenceIds": list(self.evidence_ids)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Theme:
        return cls(data["id"], data["name"], data["system"], data["stage"], tuple(data["evidenceIds"]))


def carry_over(clusters: Sequence[Cluster], themes: Sequence[Theme]) -> tuple[dict[str, str], list[Cluster]]:
    """Place by code every group with a record that already belongs to a theme.

    The group continues the theme that holds most of its records, the oldest theme on a tie, so a theme keeps its ID
    when the triage regroups records. Returns those assignments and the groups only a model can place.
    """
    owner = {record_id: theme for theme in themes for record_id in theme.evidence_ids}
    number = {theme.id: theme.number for theme in themes}
    assigned: dict[str, str] = {}
    unplaced: list[Cluster] = []
    for cluster in clusters:
        votes = Counter(owner[m.id].id for m in cluster.members if m.id in owner)
        if votes:
            assigned[cluster.id] = min(votes, key=lambda theme_id: (-votes[theme_id], number[theme_id]))
        else:
            unplaced.append(cluster)
    return assigned, unplaced


def _clip(text: Any) -> str:
    """At most MAX_THEME_TEXT characters, cut at a word boundary."""
    words = " ".join(str(text).split())
    if len(words) <= MAX_THEME_TEXT:
        return words
    head = words[:MAX_THEME_TEXT + 1]
    cut = head.rsplit(" ", 1)[0] if " " in head else head[:MAX_THEME_TEXT]
    return cut.rstrip(" ,;:")


def accept_assignments(reply: dict[str, Any], clusters: Sequence[Cluster],
                       themes: Sequence[Theme]) -> tuple[dict[str, str], list[Theme]]:
    """Keep the assignments code can verify: a known group to a known theme, or to a new theme the reply defines.

    Unknown or repeated groups and unknown theme IDs are ignored, so such a group stays unthemed until a later run.
    New themes get the next free numbers, and only when a group was assigned to them.
    """
    known = {theme.id for theme in themes}
    wanted = {cluster.id for cluster in clusters}
    proposed: dict[str, tuple[str, str, str]] = {}
    for item in reply.get("newThemes", []):
        name = _clip(item.get("name", ""))
        if name and item.get("stage") in STAGE_THEMES and item.get("id") not in known:
            proposed.setdefault(str(item.get("id")), (name, _clip(item.get("system", "")), item["stage"]))
    number = max((theme.number for theme in themes), default=0)
    created: dict[str, Theme] = {}
    assigned: dict[str, str] = {}
    for item in reply.get("assignments", []):
        cluster_id, theme_id = item.get("clusterId"), item.get("themeId")
        if cluster_id not in wanted or cluster_id in assigned:
            continue
        if theme_id in known:
            assigned[cluster_id] = theme_id
        elif theme_id in proposed:
            if theme_id not in created:
                number += 1
                created[theme_id] = Theme(f"t-{number}", *proposed[theme_id])
            assigned[cluster_id] = created[theme_id].id
    return assigned, list(created.values())


def apply_assignments(themes: Sequence[Theme], clusters: Sequence[Cluster],
                      assigned: dict[str, str]) -> tuple[Theme, ...]:
    """Records of an assigned group join its theme and leave any other, so a record belongs to one theme only.

    A theme left with no records stays in the ledger, so its number is never given to another theme; the themes step
    does not see it.
    """
    moved = {m.id: assigned[c.id] for c in clusters if c.id in assigned for m in c.members}
    updated = []
    for theme in themes:
        kept = [i for i in theme.evidence_ids if moved.get(i, theme.id) == theme.id]
        added = sorted(i for i, theme_id in moved.items() if theme_id == theme.id and i not in kept)
        updated.append(replace(theme, evidence_ids=(*kept, *added)))
    return tuple(updated)
