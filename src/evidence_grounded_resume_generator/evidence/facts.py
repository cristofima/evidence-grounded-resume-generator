"""What the candidate confirms about the evidence, and which of a model's questions code accepts.

A candidate answer is a fact only the candidate knows (a figure, the scope of a system, who did the work, a gap in
the employment period). Code applies each kind deterministically; a model only reads `figure` and `scope` statements
next to the initiative they belong to.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from ..contracts.schemas import ANSWER_KINDS as KINDS
from ..contracts.schemas import MAX_QUESTION_CHARS
from .activity import InputError, parse_period

MAX_QUESTIONS_PER_CLUSTER = 2
MAX_QUESTIONS_PER_RUN = 12
MAX_STATEMENT_CHARS = 300


@dataclass(frozen=True)
class CandidateFact:
    """One confirmed answer. `exclude` (attribution) drops the anchor and its commits; `period` drops a date range."""

    kind: str
    anchor_id: str
    text: str = ""
    exclude: bool = False
    period: tuple[date, date] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateFact:
        kind, anchor = data.get("kind"), str(data.get("anchorId", "")).strip()
        problems = [] if kind in KINDS else [f"answer kind must be one of {', '.join(KINDS)}, got {kind!r}"]
        text = " ".join(str(data.get("text") or "").split())
        if len(text) > MAX_STATEMENT_CHARS:
            problems.append(f"answer to {anchor or 'a question'} is longer than {MAX_STATEMENT_CHARS} characters")
        if kind != "period" and not anchor:
            problems.append("an answer needs the anchorId of its question")
        span = data.get("range")
        period = None
        if kind == "period":
            if not (isinstance(span, list) and len(span) == 2):
                problems.append("a period answer needs range: [start YYYY-MM, end YYYY-MM]")
            else:
                try:
                    period = parse_period(str(span[0]), str(span[1]), date.max)
                except InputError as error:
                    problems += error.problems
        if problems:
            raise InputError(problems)
        return cls(str(kind), anchor, text, bool(data.get("exclude")) and kind == "attribution", period)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"kind": self.kind, "anchorId": self.anchor_id, "text": self.text}
        if self.exclude:
            data["exclude"] = True
        if self.period:
            data["range"] = [self.period[0].strftime("%Y-%m"), self.period[1].strftime("%Y-%m")]
        return data

    @property
    def statement(self) -> str | None:
        """Text a writer may use next to the anchor's initiative; only figures and scope carry one."""
        return self.text if self.kind in ("figure", "scope") and self.text else None


@dataclass(frozen=True)
class QuestionRound:
    """Questions asked in earlier runs (any status) and the evidence groups already shown to the clarify step."""

    asked: tuple[dict[str, str], ...] = ()
    clarified: frozenset[str] = field(default_factory=frozenset)


def accept_questions(reply: dict[str, Any], cluster_of: dict[str, str], asked: tuple[dict[str, str], ...],
                     limit: int = MAX_QUESTIONS_PER_RUN) -> list[dict[str, str]]:
    """Keep the model's questions code can tie to an eligible record, at most two per group and `limit` in total.

    `cluster_of` maps every eligible evidence ID to its group. A question on a group and kind already asked in an
    earlier run is dropped, so the candidate is never asked the same thing twice.
    """
    seen = {(cluster_of.get(q["anchorId"], q["anchorId"]), q["kind"]) for q in asked}
    per_cluster: dict[str, int] = {}
    accepted: list[dict[str, str]] = []
    for item in reply.get("questions", []):
        anchor, kind = item.get("anchorId"), item.get("kind")
        text = " ".join(str(item.get("question", "")).split())[:MAX_QUESTION_CHARS]
        cluster = cluster_of.get(anchor or "")
        if cluster is None or kind not in KINDS or not text or (cluster, kind) in seen:
            continue
        if per_cluster.get(cluster, 0) >= MAX_QUESTIONS_PER_CLUSTER or len(accepted) >= limit:
            continue
        seen.add((cluster, kind))
        per_cluster[cluster] = per_cluster.get(cluster, 0) + 1
        accepted.append({"anchorId": anchor, "kind": kind, "question": text})
    return accepted
