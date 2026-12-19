"""The evidence ledger: what one candidate's runs keep between runs, so a run does not start from zero.

It caches the triage per record (a record whose text did not change is not triaged again), and it keeps the
questions asked to the candidate and their answers. It holds IDs, grades, short phrases and candidate statements only,
never evidence text; it lives in a local file the user keeps out of version control.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from ..contracts.schemas import LEDGER_SCHEMA
from .activity import Evidence, InputError
from .context import RunContext
from .facts import CandidateFact, QuestionRound
from .triage import Triage

LEDGER_VERSION = 1


def record_hash(record: Evidence) -> str:
    """Changes whenever anything the triage reads about the record changes."""
    text = json.dumps(record.triage_record(), sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def triage_key(model_id: str, prompt_version: str, vacancy: str | None) -> str:
    """A cached triage is valid only for the same model, prompts and vacancy (the vacancy orders the groups)."""
    vacancy_hash = hashlib.sha256((vacancy or "").encode("utf-8")).hexdigest()[:12]
    return f"{model_id}|{prompt_version}|{vacancy_hash}"


@dataclass
class Ledger:
    key: str | None = None
    hashes: dict[str, str] = field(default_factory=dict)
    triage: Triage | None = None
    clarified: set[str] = field(default_factory=set)
    questions: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> Ledger:
        """A missing file is an empty ledger; a corrupt or foreign one is refused, never silently replaced."""
        if not path.exists():
            return cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise InputError([f"{path.name}: not valid JSON: {error.msg}"]) from error
        errors = sorted(Draft202012Validator(LEDGER_SCHEMA).iter_errors(data), key=lambda e: list(e.path))
        if errors:
            raise InputError([f"{path.name}: {'/'.join(map(str, e.path)) or 'ledger'}: {e.message}"[:200]
                              for e in errors[:5]])
        cached = data["triage"]
        return cls(cached["key"] if cached else None, dict(cached["hashes"]) if cached else {},
                   Triage.from_dict(cached["result"]) if cached else None, set(data["clarified"]),
                   list(data["questions"]))

    def save(self, path: Path) -> None:
        cached = None if self.triage is None or self.key is None else {
            "key": self.key, "hashes": dict(sorted(self.hashes.items())), "result": self.triage.to_dict()}
        data = {"version": LEDGER_VERSION, "triage": cached, "clarified": sorted(self.clarified),
                "questions": self.questions}
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write beside the file, then replace it, so a crash mid-write never leaves the candidate's answers corrupt.
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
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
        """Give a context the cached triage of its unchanged records and the questions already asked."""
        notes = list(ctx.notes)
        prior, ids = None, frozenset[str]()
        if self.triage is not None and self.key == key:
            ids = frozenset(r.id for r in ctx.candidates if self.hashes.get(r.id) == record_hash(r))
            prior = self.triage.restricted(ids) if ids else None
        elif self.triage is not None:
            notes.append("The saved triage was made with another model, prompt version or vacancy, so every record "
                         "was triaged again.")
        asked = tuple({"anchorId": q["anchorId"], "kind": q["kind"], "question": q["question"]}
                      for q in self.questions)
        questions = QuestionRound(asked, frozenset(self.clarified))
        return replace(ctx, prior_triage=prior, prior_ids=ids, questions=questions, notes=notes)

    def record_run(self, ctx: RunContext, key: str, triage: Triage | None, questions: list[dict[str, str]],
                   clarified: list[str]) -> None:
        """Keep a run's triage (records outside its period keep their earlier entries) and its new questions."""
        if triage is not None:
            current = {r.id: record_hash(r) for r in ctx.candidates}
            if self.key == key and self.triage is not None:
                kept = frozenset(self.hashes) - frozenset(current)
                self.hashes = {i: h for i, h in self.hashes.items() if i in kept} | current
                self.triage = self.triage.restricted(kept).extended(triage)
            else:
                self.key, self.hashes, self.triage = key, current, triage
        self.clarified |= set(clarified)
        number = max((int(q["id"][2:]) for q in self.questions), default=0)
        for offset, question in enumerate(questions, start=1):
            self.questions.append({"id": f"q-{number + offset}", **question, "status": "pending", "answer": None})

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
