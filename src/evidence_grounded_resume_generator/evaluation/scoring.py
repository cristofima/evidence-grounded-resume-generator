"""Blinded human scoring (plan 02): a sheet without architecture labels, and the join of filled scores with its key.

The sheet holds evidence text, so it and the scores stay in a gitignored folder. The key holds no evidence text.
"""

from __future__ import annotations

import csv
import io
import json
import random
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ..evidence.activity import Evidence, InputError, load_activity_paths
from .runinfo import COMPARABLE_KEYS

CRITERIA = ("groundedness", "evidence_precision", "skill_precision", "usefulness")
SCORED_COLUMNS = ("row", *CRITERIA, "preference")
COLUMNS = ("row", "case", *CRITERIA, "preference", "notes")
ARM_RUN_KEYS = tuple(key for key in COMPARABLE_KEYS if key != "pricing")
DESCRIPTION_CHARS = 1500

RUBRIC = """Score each row from 0 to 4 in `scores.csv`; do not open `key.json` until every row is scored.

| Score | Groundedness | Evidence precision | Skill precision | Usefulness |
|---|---|---|---|---|
| 4 | every material claim is directly supported | every cited record supports its bullet | explicit or strongly shown | concise, specific, usable |
| 3 | supported, minor abstraction | most citations precise | mostly supported | useful with light editing |
| 2 | some claims weakly supported | some only loosely related | several questionable | needs substantial editing |
| 1 | several unsupported claims | often irrelevant | many unsupported | generic or repetitive |
| 0 | materially fabricated | missing or invalid | mirrors the vacancy | unusable |

`preference` is optional: rank the rows of one case (1 is the best)."""


@dataclass(frozen=True)
class Candidate:
    """One finished output and everything about how it was made; only `output` may reach the sheet."""

    scenario: str
    run: int
    arm: dict[str, Any]
    source: str
    status: str
    output: dict[str, Any] | None

    def order_key(self) -> tuple[str, int, str, str]:
        return self.scenario, self.run, json.dumps(self.arm, sort_keys=True), self.source


def _arm(record: dict[str, Any], run: dict[str, Any] | None, source: Path) -> dict[str, Any]:
    arm = {"strategy": record["strategy"], "reviewerModel": record.get("reviewerModel"),
           "ledger": bool(record.get("ledger"))}
    if run:
        return {**arm, **{key: run.get(key) for key in ARM_RUN_KEYS}}
    # without a run block nothing says two files were made alike, so each file is its own arm
    return {**arm, "source": f"{source.parent.name}/{source.name}"}


def load_candidates(paths: Sequence[Path], default_scenario: str | None = None) -> list[Candidate]:
    """Read `evaluate --keep-outputs` result files and `generate` result.json files.

    Runs are numbered by appearance per scenario and arm, so the same arm split over several files stays one series.
    """
    candidates: list[Candidate] = []
    repeats: Counter[tuple[str, str]] = Counter()
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            for record in data["records"] if "records" in data else [data]:
                scenario = record.get("scenario") or default_scenario
                if not scenario:
                    raise InputError([f"{path.name}: no scenario recorded; pass --activity with its evidence"])
                if record["status"] == "ok" and not record.get("output"):
                    raise InputError([f"{path.name}: no saved outputs; use evaluate --keep-outputs"])
                arm = _arm(record, data.get("run"), path)
                cell = (scenario, json.dumps(arm, sort_keys=True))
                candidates.append(Candidate(scenario, repeats[cell], arm, path.name, record["status"],
                                            record.get("output")))
                repeats[cell] += 1
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as error:
            raise InputError([f"{path.name}: not an evaluate or generate result file"]) from error
    return candidates


def _evidence_for(scenario: str, samples: Path, activity: Sequence[Path]) -> dict[str, Evidence]:
    paths = list(activity) or [samples / f"{scenario}.activity.json"]
    if not all(path.exists() for path in paths):
        raise InputError([f"{scenario}: evidence not found; pass --samples or --activity"])
    return {record.id: record for record in load_activity_paths(paths)}


def _cited(ids: Sequence[str], evidence: dict[str, Evidence]) -> str:
    missing = [i for i in ids if i not in evidence]
    if missing:
        raise InputError([f"cited records not in the loaded evidence: {', '.join(missing)}"])
    return "; ".join(f"`{i}` {evidence[i].title}" for i in ids)


def _render_row(row: str, output: dict[str, Any], evidence: dict[str, Evidence]) -> list[str]:
    lines = [f"### {row}", "", f"**Summary:** {output['professionalSummary'] or '(none)'}", "", "**Skills**", ""]
    for group in output["skills"]:
        items = ", ".join(f"{item['name']} (\"{item['quote']}\")" for item in group["items"])
        lines.append(f"- {group['category']}: {items}")
        lines.append(f"  - cites: {_cited(group['evidenceIds'], evidence)}")
    lines += ["", "**Experience**", ""]
    for bullet in output["experience"]["bullets"]:
        lines += [f"- {bullet['text']}", f"  - cites: {_cited(bullet['evidenceIds'], evidence)}"]
    return lines + [""]


def _render_evidence(outputs: Sequence[dict[str, Any]], evidence: dict[str, Evidence]) -> list[str]:
    cited: set[str] = set()
    for output in outputs:
        for part in (*output["skills"], *output["experience"]["bullets"]):
            cited.update(part["evidenceIds"])
    lines = ["### Cited evidence", ""]
    for record in (evidence[i] for i in sorted(cited)):
        view = record.summary(DESCRIPTION_CHARS)
        text = " ".join(view["description"].split())
        lines.append(f"- `{record.id}` ({record.date}, {record.type}) {record.title}. {text}")
        lines += [f"  - issue: {issue['title']}. {' '.join(issue['body'].split())}" for issue in view.get("issues", [])]
    return lines + [""]


def _scenario_notes(scenario: str, samples: Path) -> list[str]:
    path = samples / f"{scenario}.scenario.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [f"**{key.title()}:** {data[key]}\n" for key in ("role", "vacancy", "focus") if data.get(key)]


def build_sheet(candidates: Sequence[Candidate], samples: Path, activity: Sequence[Path] = (),
                seed: int = 0, per_cell: int | None = None) -> tuple[str, list[dict[str, str]], dict[str, Any]]:
    """Return the sheet, the empty score rows and the key. Only `ok` outputs are scored; the rest are counted."""
    rng = random.Random(seed)
    wanted = sorted((c for c in candidates if per_cell is None or c.run < per_cell), key=Candidate.order_key)
    cases: dict[tuple[str, int], list[Candidate]] = {}
    for candidate in wanted:
        if candidate.status == "ok":
            cases.setdefault((candidate.scenario, candidate.run), []).append(candidate)
    if not cases:
        raise InputError(["no exportable (status ok) output to score"])
    order = list(cases)
    rng.shuffle(order)
    sheet = ["# Blind scoring sheet", "", RUBRIC, ""]
    scores: list[dict[str, str]] = []
    rows: dict[str, Any] = {}
    loaded: dict[str, dict[str, Evidence]] = {}
    for number, case in enumerate(order, start=1):
        scenario, run = case
        members = cases[case]
        rng.shuffle(members)
        if scenario not in loaded:
            loaded[scenario] = _evidence_for(scenario, samples, activity)
        evidence = loaded[scenario]
        label = f"C{number:02d}"
        sheet += [f"## {label}: {scenario}", "", *_scenario_notes(scenario, samples)]
        for member in members:
            assert member.output is not None
            row = f"R{len(scores) + 1:03d}"
            sheet += _render_row(row, member.output, evidence)
            scores.append({"row": row, "case": label})
            rows[row] = {"case": label, "scenario": scenario, "run": run, "source": member.source, "arm": member.arm}
        sheet += _render_evidence([m.output for m in members if m.output], evidence)
    excluded = [{"scenario": c.scenario, "run": c.run, "status": c.status, "arm": c.arm}
                for c in wanted if c.status != "ok"]
    return "\n".join(sheet), scores, {"seed": seed, "perCell": per_cell, "rows": rows, "excluded": excluded}


def write_sheet(out: Path, sheet: str, scores: list[dict[str, str]], key: dict[str, Any]) -> None:
    """Refuse to replace an existing scores file, which may already hold hand-entered scores."""
    if (out / "scores.csv").exists():
        raise InputError([f"{out / 'scores.csv'} already exists; choose another --out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "sheet.md").write_text(sheet, encoding="utf-8")
    (out / "key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    with (out / "scores.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(scores)


def _number(value: str, low: int, high: int | None) -> int | None:
    if not value.isdecimal():
        return None
    number = int(value)
    return number if number >= low and (high is None or number <= high) else None


def read_scores(path: Path, key: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Parse the filled CSV (comma or semicolon, as spreadsheets save it); unscored rows are left out."""
    if "rows" not in key or "excluded" not in key:
        raise InputError(["the key file was not written by score-sheet"])
    # a spreadsheet may re-save in a legacy encoding; only `notes` can hold non-ASCII, and it is not read
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    delimiter = ";" if ";" in text.split("\n", 1)[0] else ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    absent = [name for name in SCORED_COLUMNS if name not in (reader.fieldnames or [])]
    if absent:
        raise InputError([f"{path.name}: missing column(s): {', '.join(absent)}"])
    scores: dict[str, dict[str, int]] = {}
    problems: list[str] = []
    seen: set[str] = set()
    for line in reader:
        row = (line.get("row") or "").strip()
        if row not in key["rows"] or row in seen:
            problems.append(f"{row or '(empty)'}: unknown or repeated row")
            continue
        seen.add(row)
        values = {name: (line.get(name) or "").strip() for name in (*CRITERIA, "preference")}
        if not any(values.values()):
            continue
        parsed: dict[str, int] = {}
        for name, value in values.items():
            if name == "preference" and not value:
                continue
            number = _number(value, 1, None) if name == "preference" else _number(value, 0, 4)
            if number is None:
                problems.append(f"{row}: {name} must be {'a rank from 1' if name == 'preference' else '0 to 4'}, "
                                f"got {value!r}")
            else:
                parsed[name] = number
        scores[row] = parsed
    if problems:
        raise InputError(problems)
    return scores


def _arm_labels(arms: Sequence[dict[str, Any]]) -> dict[str, str]:
    """A short label per arm: the strategy plus only the settings that differ between arms."""
    keys = sorted({k for arm in arms for k in arm} - {"strategy"})
    differing = [k for k in keys if len({json.dumps(arm.get(k), sort_keys=True) for arm in arms}) > 1]
    return {json.dumps(arm, sort_keys=True): ", ".join(
        [arm["strategy"], *(f"{k}={json.dumps(arm.get(k))}" for k in differing)]) for arm in arms}


def summarize_scores(scores: dict[str, dict[str, int]], key: dict[str, Any]) -> str:
    rows: dict[str, Any] = key["rows"]
    labels = _arm_labels([*(r["arm"] for r in rows.values()), *(e["arm"] for e in key["excluded"])])

    def label(item: dict[str, Any]) -> str:
        return labels[json.dumps(item["arm"], sort_keys=True)]

    lines = [f"Scored {len(scores)} of {len(rows)} rows (seed {key['seed']}).", "",
             "| Arm | Scored | " + " | ".join(CRITERIA) + " | Ranked first | Excluded (not ok) |",
             "|---|---|" + "---|" * len(CRITERIA) + "---|---|"]
    for name in sorted(set(labels.values())):
        mine = [values for row, values in scores.items() if label(rows[row]) == name]
        means = [f"{statistics.fmean(v[c] for v in mine):.2f}" if mine else "-" for c in CRITERIA]
        ranks = [v["preference"] for v in mine if "preference" in v]
        excluded = Counter(e["status"] for e in key["excluded"] if label(e) == name)
        lines.append(f"| {name} | {len(mine)} | " + " | ".join(means)
                     + f" | {ranks.count(1)} of {len(ranks)} | {dict(excluded) or 0} |")
    lines += ["", "A small sample scored by one person is an observation, not a significant difference."]
    return "\n".join(lines) + "\n"
