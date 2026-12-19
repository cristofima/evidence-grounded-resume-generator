"""The evidence ledger: what one candidate's runs keep between runs, so a run does not start from zero.

It caches the triage per record (a record whose text did not change is not triaged again), keeps the themes with
stable IDs that the evidence groups belong to, and keeps the questions asked to the candidate and their answers. It holds
IDs, grades, short phrases and candidate statements only, plus a cut title, repository alias and date beside each
question so the candidate can tell which work it is about; no other evidence text. It lives in a local file the user
keeps out of version control, or in an expiring DynamoDB table.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

from jsonschema import Draft202012Validator

from ..contracts.schemas import LEDGER_SCHEMA, MAX_ANCHOR_TITLE
from .activity import Evidence, InputError
from .context import RunContext, group_key
from .facts import CandidateFact, QuestionRound
from .themes import Theme
from .triage import Triage

LEDGER_VERSION = 2


def anchor_label(record: Evidence) -> dict[str, str]:
    """What the candidate needs to recognise a record: its title (cut), repository alias and date."""
    return {"title": " ".join(record.title.split())[:MAX_ANCHOR_TITLE], "repository": record.repository[:80],
            "date": record.date.isoformat()}


def record_hash(record: Evidence) -> str:
    """Changes whenever anything the triage reads about the record changes."""
    text = json.dumps(record.triage_record(), sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def triage_key(model_id: str, prompt_hash: str, vacancy: str | None) -> str:
    """A cached triage is valid only for the same model, triage prompts and vacancy (the vacancy orders the groups).

    `prompt_hash` covers the exact triage and verification prompts, so a change to the writing rules keeps the cache.
    """
    vacancy_hash = hashlib.sha256((vacancy or "").encode("utf-8")).hexdigest()[:12]
    return f"{model_id}|{prompt_hash}|{vacancy_hash}"


def _upgrade_v1(data: dict[str, Any]) -> dict[str, Any]:
    """Version 1 kept the clarified groups by key; map them to their records through the cached triage.

    Questions and answers are kept. The cached triage is dropped, because its key format changed; a group the mapping
    cannot resolve is shown to the clarify step again, which never repeats a question already asked.
    """
    cached = data.get("triage")
    groups = cached["result"]["groups"] if isinstance(cached, dict) else []
    by_key = {group_key(g["evidenceIds"]): g["evidenceIds"] for g in groups}
    clarified = sorted({i for key in data["clarified"] if key in by_key for i in by_key[key]})
    return {"version": 2, "triage": None, "themes": [], "clarified": clarified, "questions": data["questions"]}


@dataclass
class Ledger:
    key: str | None = None
    hashes: dict[str, str] = field(default_factory=dict)
    triage: Triage | None = None
    clarified: set[str] = field(default_factory=set)  # record IDs the clarify step has seen
    questions: list[dict[str, Any]] = field(default_factory=list)
    themes: list[Theme] = field(default_factory=list)
    upgraded_from: int | None = None  # set when an older version was read; never saved

    @classmethod
    def from_dict(cls, data: Any, name: str = "ledger") -> Ledger:
        """Validate and read a saved ledger; an older version is upgraded, anything else is refused."""
        upgraded_from = None
        if isinstance(data, dict) and data.get("version") == 1:
            try:
                data, upgraded_from = _upgrade_v1(data), 1
            except (KeyError, TypeError) as error:
                raise InputError([f"{name}: not a valid version 1 ledger"]) from error
        errors = sorted(Draft202012Validator(LEDGER_SCHEMA).iter_errors(data), key=lambda e: list(e.path))
        if errors:
            raise InputError([f"{name}: {'/'.join(map(str, e.path)) or 'ledger'}: {e.message}"[:200]
                              for e in errors[:5]])
        cached = data["triage"]
        return cls(cached["key"] if cached else None, dict(cached["hashes"]) if cached else {},
                   Triage.from_dict(cached["result"]) if cached else None, set(data["clarified"]),
                   list(data["questions"]), [Theme.from_dict(t) for t in data["themes"]], upgraded_from)

    def to_dict(self) -> dict[str, Any]:
        cached = None if self.triage is None or self.key is None else {
            "key": self.key, "hashes": dict(sorted(self.hashes.items())), "result": self.triage.to_dict()}
        return {"version": LEDGER_VERSION, "triage": cached, "themes": [t.to_dict() for t in self.themes],
                "clarified": sorted(self.clarified), "questions": self.questions}

    @classmethod
    def load(cls, path: Path) -> Ledger:
        """A missing file is an empty ledger; a corrupt or foreign one is refused, never silently replaced."""
        if not path.exists():
            return cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise InputError([f"{path.name}: not valid JSON: {error.msg}"]) from error
        return cls.from_dict(data, path.name)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write beside the file, then replace it, so a crash mid-write never leaves the candidate's answers corrupt.
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(self.to_dict(), indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, path)

    def question(self, question_id: str) -> dict[str, Any]:
        found = next((q for q in self.questions if q["id"] == question_id), None)
        if found is None:
            raise InputError([f"no question {question_id} in the ledger"])
        return found

    def facts(self) -> tuple[CandidateFact, ...]:
        """Answers that change something: a statement, an exclusion or an excluded period."""
        facts = (CandidateFact.from_dict(q["answer"]) for q in self.questions if q["status"] == "answered")
        return tuple(f for f in facts if f.statement or f.exclude or f.period)

    def pending(self) -> list[dict[str, Any]]:
        return [q for q in self.questions if q["status"] == "pending"]

    def prime(self, ctx: RunContext, key: str) -> RunContext:
        """Give a context the cached triage of its unchanged records, the known themes and the questions asked."""
        notes = list(ctx.notes)
        prior, ids = None, frozenset[str]()
        if self.triage is not None and self.key == key:
            ids = frozenset(r.id for r in ctx.candidates if self.hashes.get(r.id) == record_hash(r))
            prior = self.triage.restricted(ids) if ids else None
        elif self.triage is not None:
            notes.append("The saved triage was made with another model, triage prompt or vacancy, so every record "
                         "was triaged again.")
        asked = tuple({"anchorId": q["anchorId"], "kind": q["kind"], "question": q["question"]}
                      for q in self.questions)
        questions = QuestionRound(asked, frozenset(self.clarified))
        return replace(ctx, prior_triage=prior, prior_ids=ids, questions=questions, notes=notes,
                       themes=tuple(self.themes))

    def record_run(self, ctx: RunContext, key: str, triage: Triage | None, questions: list[dict[str, str]],
                   clarified: Sequence[str], themes: Sequence[Theme] | None = None) -> None:
        """Keep a run's triage (records outside its period keep their earlier entries), its themes (every theme, not
        only the ones of this period) and its new questions."""
        if triage is not None:
            current = {r.id: record_hash(r) for r in ctx.candidates}
            if self.key == key and self.triage is not None:
                kept = frozenset(self.hashes) - frozenset(current)
                self.hashes = {i: h for i, h in self.hashes.items() if i in kept} | current
                self.triage = self.triage.restricted(kept).extended(triage)
            else:
                self.key, self.hashes, self.triage = key, current, triage
        self.clarified |= set(clarified)
        if themes is not None:
            self.themes = list(themes)
        number = max((int(q["id"][2:]) for q in self.questions), default=0)
        for offset, question in enumerate(questions, start=1):
            self.questions.append({"id": f"q-{number + offset}", **question, "status": "pending", "answer": None})
        # Code names the work each question is about; a question saved before this existed is labeled when its record
        # is next seen.
        labels = {r.id: anchor_label(r) for r in ctx.candidates}
        for saved in self.questions:
            if "anchor" not in saved and saved["anchorId"] in labels:
                saved["anchor"] = labels[saved["anchorId"]]

    def answer(self, question_id: str, *, text: str = "", skip: bool = False, exclude: bool = False,
               period: list[str] | None = None) -> dict[str, Any]:
        """Record an answer; `text=""` on a figure question means "no number". Validates before changing anything."""
        question = self.question(question_id)
        if skip:
            question.update(status="skipped", answer=None)
            return question
        fact = CandidateFact.from_dict({"kind": question["kind"], "anchorId": question["anchorId"], "text": text,
                                        "exclude": exclude, "range": period})
        question.update(status="answered", answer=fact.to_dict())
        return question

    def apply_answers(self, items: Any) -> int:
        """Apply a list of answers, `{id, text | exclude | range | skip}` each, as the CLI file and the API carry them.

        Nothing changes unless every item is valid, so a rejected request leaves the ledger as it was.
        """
        if not isinstance(items, list):
            raise InputError(["expected a list of answers"])
        problems = [f"answer {n} needs a string id" for n, item in enumerate(items, start=1)
                    if not isinstance(item, dict) or not isinstance(item.get("id"), str)]
        if problems:
            raise InputError(problems)
        before = copy.deepcopy(self.questions)
        try:
            for item in items:
                if item.get("skip"):
                    self.answer(item["id"], skip=True)
                else:
                    self.answer(item["id"], text=item.get("text", ""), exclude=bool(item.get("exclude")),
                                period=item.get("range"))
        except InputError:
            self.questions = before
            raise
        return len(items)
