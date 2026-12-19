"""Upload handling: validate and normalize an activity export, and parse the user's confirmed period."""

from __future__ import annotations

import calendar
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable

from jsonschema import Draft202012Validator

from ..contracts.schemas import ACTIVITY_SCHEMA

MAX_BYTES = 5 * 1024 * 1024


class InputError(ValueError):
    """The upload or the user-supplied context is unusable; every problem is listed."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


@dataclass
class Evidence:
    id: str
    type: str
    title: str
    description: str
    date: date
    repository: str
    labels: tuple[str, ...]
    files: tuple[str, ...]
    parent_id: str | None
    quality: str = "low"
    cluster_id: str | None = None
    duplicate_of: str | None = None
    issues: tuple[dict[str, Any], ...] = ()
    status: str = ""
    diff_stats: dict[str, int] | None = None

    def haystack(self) -> str:
        """Everything a claim may legitimately be derived from."""
        issue_text = [part for issue in self.issues
                      for part in (issue["title"], issue.get("body", ""), *issue.get("labels", []))]
        stats = [f"{count} {count:,}" for count in (self.diff_stats or {}).values()]
        return " ".join([self.title, self.status, self.description, *self.labels, *self.files, *issue_text,
                         *stats]).lower()

    def summary(self, description_chars: int = 600) -> dict[str, Any]:
        """Prompt-safe view: no repository, URL, issue number or date-independent identifiers beyond the ID."""
        view: dict[str, Any] = {"id": self.id, "type": self.type, "title": self.title,
                                "description": self.description[:description_chars], "labels": list(self.labels)}
        if self.files:  # older exports still carry file lists; new ones do not, so the key is omitted to save tokens
            view["files"] = list(self.files[:8])
        if self.status:
            view["status"] = self.status
        if self.diff_stats:  # lines added and removed: the only counts a bullet may state beyond the text
            view["linesAdded"], view["linesRemoved"] = self.diff_stats["added"], self.diff_stats["removed"]
        if self.issues:
            view["issues"] = [{"title": issue["title"], "state": issue.get("state", ""),
                               "labels": issue.get("labels", []), "body": issue.get("body", "")}
                              for issue in self.issues]
        return view

    def triage_record(self) -> dict[str, Any]:
        """What triage sees: the summary plus the exported link to a pull request (an evidence ID, or None)."""
        return {**self.summary(), "parentId": self.parent_id}


def load_activity(source: bytes | str | Path | dict[str, Any], max_bytes: int = MAX_BYTES) -> list[Evidence]:
    """FR-01/02/04: parse an upload and return normalized records, or raise InputError listing all problems.

    A Path is read as a file; a str or bytes value is the JSON text itself.
    """
    if isinstance(source, dict):
        document = source
    else:
        raw = Path(source).read_bytes() if isinstance(source, Path) else (
            source if isinstance(source, bytes) else source.encode("utf-8"))
        if len(raw) > max_bytes:
            raise InputError([f"file exceeds {max_bytes} bytes"])
        try:
            document = json.loads(raw)
        except json.JSONDecodeError as error:
            raise InputError([f"not valid JSON: {error.msg}"]) from error

    errors = sorted(Draft202012Validator(ACTIVITY_SCHEMA).iter_errors(document), key=lambda e: list(e.path))
    if errors:
        raise InputError([f"{'/'.join(map(str, e.path)) or 'document'}: {e.message}" for e in errors[:10]])

    problems: list[str] = []
    seen: set[str] = set()
    records: list[Evidence] = []
    for item in document["activities"]:
        if item["id"] in seen:
            problems.append(f"{item['id']}: duplicate id")
            continue
        seen.add(item["id"])
        try:
            when = date.fromisoformat(item["date"])
        except ValueError:
            problems.append(f"{item['id']}: invalid date {item['date']}")
            continue
        records.append(Evidence(
            id=item["id"], type=item["type"], title=item["title"].strip(),
            description=item.get("description", "").strip(), date=when,
            repository=item.get("repository", ""), labels=tuple(item.get("labels", [])),
            files=tuple(item.get("files", [])), parent_id=item.get("parentId"),
            issues=tuple(item.get("issues", [])), status=item.get("status", ""),
            diff_stats=item.get("diffStats")))
    if problems:
        raise InputError(problems)
    return records


def load_activity_paths(paths: Iterable[Path], max_bytes: int = MAX_BYTES) -> list[Evidence]:
    """Load several exports at once; a folder stands for its `*.activity.json` files, one per repository.

    The size limit applies to each file, so a large history is split across repositories instead of rejected. IDs
    must be unique across all files, and every problem found is reported together.
    """
    files: list[Path] = []
    for path in paths:
        found = sorted(path.glob("*.activity.json")) if path.is_dir() else [path]
        if not found:
            raise InputError([f"{path.name}: no *.activity.json files in this folder"])
        files += found
    records: list[Evidence] = []
    problems: list[str] = []
    owner: dict[str, str] = {}
    for file in files:
        try:
            loaded = load_activity(file, max_bytes)
        except InputError as error:
            problems += [f"{file.name}: {problem}" for problem in error.problems]
            continue
        for record in loaded:
            if record.id in owner:
                problems.append(f"{record.id}: duplicate id in {owner[record.id]} and {file.name}")
                continue
            owner[record.id] = file.name
            records.append(record)
    if problems:
        raise InputError(problems)
    return records


def parse_period(start: str, end: str, today: date) -> tuple[date, date]:
    """FR-03: confirmed months only; 'Present' ends today."""
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", start):
        raise InputError([f"start must be YYYY-MM, got {start!r}"])
    first = date(int(start[:4]), int(start[5:]), 1)
    if end == "Present":
        return first, today
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", end):
        raise InputError([f"end must be YYYY-MM or Present, got {end!r}"])
    year, month = int(end[:4]), int(end[5:])
    last = date(year, month, calendar.monthrange(year, month)[1])
    if last < first:
        raise InputError(["end is before start"])
    return first, last
