"""A model's triage of the candidate records, kept as IDs, grades and short phrases only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

MAX_UNMET_REQUIREMENTS = 10
MAX_UNMET_CHARS = 80
QUALITY_RANK = {"low": 0, "medium": 1, "high": 2}


@dataclass(frozen=True)
class TriageGroup:
    evidence_ids: tuple[str, ...]
    quality: str


@dataclass(frozen=True)
class Triage:
    """A model's judgments about the candidate records: which read like instructions, how they group, and how good
    each group is. Only IDs, grades and short phrases are kept; `RunContext.with_triage` decides what they may do."""

    flagged_ids: tuple[str, ...] = ()
    groups: tuple[TriageGroup, ...] = ()
    unmet_requirements: tuple[str, ...] = ()
    released_ids: tuple[str, ...] = ()  # flagged by the first pass, cleared by the verification (kept for measurement)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Triage:
        """Read a triage reply already validated against the stage schema, or a saved `to_dict` result."""
        unmet = (text.strip()[:MAX_UNMET_CHARS] for text in data["unmetRequirements"])
        return cls(
            flagged_ids=tuple(data["instructionLikeIds"]),
            groups=tuple(TriageGroup(tuple(g["evidenceIds"]), g["quality"]) for g in data["groups"]),
            unmet_requirements=tuple(text for text in unmet if text)[:MAX_UNMET_REQUIREMENTS],
            released_ids=tuple(data.get("releasedIds", ())))

    def to_dict(self) -> dict[str, Any]:
        return {"instructionLikeIds": list(self.flagged_ids),
                "groups": [{"evidenceIds": list(g.evidence_ids), "quality": g.quality} for g in self.groups],
                "unmetRequirements": list(self.unmet_requirements), "releasedIds": list(self.released_ids)}

    @classmethod
    def merge(cls, parts: Sequence[Triage]) -> Triage:
        """Combine the triage of several batches.

        Each batch lists its groups from most to least relevant, so the merged order interleaves batches by relative
        position: the best group of every batch comes before the second best of any.
        """
        if len(parts) == 1:
            return parts[0]
        flagged = tuple(dict.fromkeys(i for part in parts for i in part.flagged_ids))
        ranked = sorted(((position / len(part.groups), batch, group)
                         for batch, part in enumerate(parts) for position, group in enumerate(part.groups)),
                        key=lambda item: item[:2])
        unmet = tuple(dict.fromkeys(r for part in parts for r in part.unmet_requirements))[:MAX_UNMET_REQUIREMENTS]
        return cls(flagged, tuple(group for _, _, group in ranked), unmet)
