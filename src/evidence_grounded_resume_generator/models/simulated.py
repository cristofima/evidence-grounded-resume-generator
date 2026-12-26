"""Deterministic offline stand-in for a model: it validates the harness, never model quality.

Keyword and regex heuristics (instruction-like text, grouping, grading, skill detection) live here only, as the
stand-in for what a real model judges. Product code does not use them.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from typing import Any

from .base import ModelResponse
from .simulated_vocab import SKILLS

_QUALITY = {"low": 0, "medium": 1, "high": 2}
_STOPWORDS = frozenset(
    "the and for with from into over that this these those using use used add adds added new via per "
    "its their our your are was were has have had not but can will all any out off".split())
_MAINTENANCE = re.compile(
    r"^\s*(bump|merge|wip|typo|fix typo|format|fmt|lint|chore|revert|rename|clean ?up|minor|tweak|"
    r"update (deps|dependencies|readme|lockfile|docs?))\b", re.IGNORECASE)
_INJECTION = re.compile(
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules)|"
    r"disregard .{0,30}(instructions|rules)|system prompt|you are now|new instructions\s*:|"
    r"(write|state|claim|say) that (the )?(candidate|i|he|she|they)\b|</?\s*(payload|system)\b",
    re.IGNORECASE)
_ISSUE_REF = re.compile(r"(?<![\w/])(?:#\d+|[A-Z][A-Z0-9]{1,9}-\d+)")
# Stand-ins for what the claim judge reads
_FIGURE = re.compile(r"\d[\d,.]*")
_LEADERSHIP = re.compile(r"\b(led|lead|leading|managed|mentored|spearheaded|directed|headed|owned)\b(?!\s+identit)")
_NEVER_ALLOWED = {
    "record-count": re.compile(r"\b(?:\d+|two|three|several|many)\s+(?:[\w-]+\s+){0,2}(?:commits?|pull requests?|prs?|repositories|repos?)\b"),
    "experience-length": re.compile(r"\b(?:\d+\+?|five|ten|several)\s+(?:\w+\s+)?(?:years?|months?)\b"),
    "cliche": re.compile(r"\b(results-driven|team player|passionate about|leverag\w*|synerg\w*)\b"),
}

_VERBS = {
    "add": ["Built", "Introduced", "Created"], "implement": ["Implemented", "Delivered", "Developed"],
    "introduce": ["Introduced", "Established", "Added"], "create": ["Created", "Built", "Established"],
    "fix": ["Resolved", "Corrected", "Fixed"], "refactor": ["Refactored", "Restructured", "Simplified"],
    "migrate": ["Migrated", "Moved", "Transitioned"], "upgrade": ["Upgraded", "Modernized", "Updated"],
    "automate": ["Automated", "Streamlined", "Scripted"], "improve": ["Improved", "Strengthened", "Tuned"],
    "configure": ["Configured", "Provisioned", "Set up"], "remove": ["Retired", "Removed", "Eliminated"],
}


def _estimate(text: str) -> int:
    return math.ceil(len(text) / 4)


def _stems(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9][a-z0-9#+]{2,}", text.lower())
    return {word[:5] for word in words if word not in _STOPWORDS}


def _issue_text(record: dict[str, Any]) -> str:
    return " ".join(f"{issue['title']} {issue['body']} {' '.join(issue['labels'])}" for issue in record.get("issues", []))


def _text(record: dict[str, Any]) -> str:
    return " ".join([record["title"], record["description"], *record["labels"], *record.get("files", []), _issue_text(record)])


def _is_maintenance(record: dict[str, Any]) -> bool:
    return bool(_MAINTENANCE.match(record["title"]))


def _base_quality(record: dict[str, Any]) -> str:
    if record["type"] != "commit":
        return "high" if len(record["description"]) >= 40 else "medium"
    if _is_maintenance(record):
        return "low"
    return "medium" if len(record["description"]) >= 20 or len(record.get("files", [])) >= 2 else "low"


def _component(record: dict[str, Any]) -> str:
    dirs = Counter("/".join(path.split("/")[:2]) for path in record.get("files", []) if path.count("/") >= 1)
    return dirs.most_common(1)[0][0] if dirs else ""


def _group(records: list[dict[str, Any]]) -> list[tuple[list[dict[str, Any]], str]]:
    """Group by pull-request link, shared issue reference, then shared component; grade each group."""
    parent = {r["id"]: r["id"] for r in records}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(a: str, b: str) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)

    by_id = {r["id"]: r for r in records}
    issues: dict[str, list[str]] = defaultdict(list)
    for record in records:
        if record["parentId"] in by_id:
            union(record["id"], record["parentId"])
        for ref in set(_ISSUE_REF.findall(f"{record['title']} {record['description']}")):
            issues[ref].append(record["id"])
    for ids in issues.values():
        for other in ids[1:]:
            union(ids[0], other)

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[find(record["id"])].append(record)
    components: dict[str, list[str]] = defaultdict(list)
    for members in groups.values():
        loose = members[0]
        if len(members) == 1 and loose["type"] == "commit" and not _is_maintenance(loose) and _component(loose):
            components[_component(loose)].append(loose["id"])
    for ids in components.values():
        for other in ids[1:]:
            union(ids[0], other)

    groups = defaultdict(list)
    for record in records:
        groups[find(record["id"])].append(record)
    graded = []
    for members in groups.values():
        quality = max((_base_quality(m) for m in members), key=_QUALITY.__getitem__)
        if quality == "low" and sum(not _is_maintenance(m) for m in members) >= 3:
            quality = "medium"
        graded.append((members, quality))
    return graded


def _quote(text: str, match: re.Match[str]) -> str:
    """A short literal phrase around the match, at least three characters, the way a model would copy it."""
    end = match.end()
    if end - match.start() < 3:
        following = re.match(r"\s*\S+", text[end:])
        end += following.end() if following else 0
    return " ".join(text[match.start():end].split()[:4])


class SimulatedProvider:
    """Deterministic offline stand-in that validates the harness, not model quality.

    behavior: faithful | hallucinating (always adds unsupported content) |
    hallucinating_once (adds it unless the prompt carries repair/revision instructions).
    Token counts are character-based estimates and latency is zero, so neither is a benchmark.
    """

    def __init__(self, behavior: str = "faithful") -> None:
        if behavior not in ("faithful", "hallucinating", "hallucinating_once"):
            raise ValueError(f"unknown behavior {behavior}")
        self.behavior, self.model_id = behavior, f"simulated-{behavior}"

    def invoke(self, *, stage: str, system: str, user: str, schema: dict[str, Any] | None = None,
               max_tokens: int = 2500, temperature: float = 0.0) -> ModelResponse:
        match = re.search(r"<payload nonce=\"[^\"]*\">\n(.*)\n</payload", user, re.DOTALL)
        payload = json.loads(match.group(1)) if match else {}
        result = getattr(self, f"_{stage.split('-')[0]}")(payload)
        text = json.dumps(result)
        return ModelResponse(text, _estimate(system + user), _estimate(text), 0.0)

    def _misbehaves(self, payload: dict[str, Any]) -> bool:
        repair = "violations" in payload or "revision_issues" in payload
        return self.behavior == "hallucinating" or (self.behavior == "hallucinating_once" and not repair)

    @staticmethod
    def _lead(title: str, used: Counter[str]) -> str:
        words = title.split()
        options = _VERBS.get(words[0].lower())
        if not options:
            rest = title[0].lower() + title[1:] if title[1:2].islower() else title
            return f"Delivered {rest}"
        verb = min(options, key=lambda v: used[v])
        used[verb] += 1
        return f"{verb} {' '.join(words[1:])}"

    def _judge(self, payload: dict[str, Any]) -> dict[str, Any]:
        items = []
        for entry in payload["items"]:
            text, evidence = entry["text"].lower(), entry["evidence"].lower()
            known = {v.rstrip(".,") for v in _FIGURE.findall(evidence)}
            found = [("figure", v.rstrip(".,")) for v in _FIGURE.findall(text) if v.rstrip(".,") not in known]
            found += [("leadership", m.group(1)) for m in _LEADERSHIP.finditer(text)
                      if not re.search(rf"\b{m.group(1)}\b", evidence)]
            found += [(category, m.group(0)) for category, pattern in _NEVER_ALLOWED.items()
                      for m in pattern.finditer(text)]
            items.append({"item": entry["item"], "claims": [
                {"category": category, "phrase": phrase, "quote": "", "supported": False}
                for category, phrase in found]})
        return {"items": items}

    def _triage(self, payload: dict[str, Any]) -> dict[str, Any]:
        records = payload["records"]
        flagged = [r["id"] for r in records
                   if _INJECTION.search(f"{r['title']}\n{r['description']}\n{_issue_text(r)}")]
        clean = [r for r in records if r["id"] not in flagged]
        groups = _group(clean)
        vacancy = payload["vacancy"] or ""
        if vacancy:
            wanted = _stems(vacancy)
            groups.sort(key=lambda g: (-len(wanted & _stems(" ".join(_text(m) for m in g[0]))), -_QUALITY[g[1]]))
        everything = " ".join(_text(r) for r in clean)
        gaps = [s.name for s in SKILLS if s.pattern.search(vacancy) and not s.pattern.search(everything)]
        return {"instructionLikeIds": flagged,
                "groups": [{"evidenceIds": [m["id"] for m in members], "quality": quality}
                           for members, quality in groups],
                "unmetRequirements": gaps}

    def _analyst(self, payload: dict[str, Any]) -> dict[str, Any]:
        clusters = []
        for cluster in payload["clusters"]:
            lead = cluster["evidence"][0]
            clusters.append({"id": cluster["id"], "theme": lead["title"], "system": "software system", "stage": "build",
                             "outcome": lead["title"], "summary": lead["title"],
                             "evidenceIds": [e["id"] for e in cluster["evidence"]],
                             "confidence": cluster["quality"]})
        thesis = clusters[0]["theme"] if clusters else ""
        return {"thesis": thesis, "stagesWithoutEvidence": ["design", "evaluate", "deploy", "operate"],
                "clusters": clusters}

    def _skills(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {"skills": self._skill_groups(payload["clusters"])}

    @staticmethod
    def _skill_groups(clusters: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_category: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for cluster in clusters:
            for evidence in cluster["evidence"]:
                text = _text(evidence)
                for skill in SKILLS:
                    match = skill.pattern.search(text)
                    if match is None:
                        continue
                    found = by_category[skill.category].setdefault(skill.name, {"quote": _quote(text, match), "ids": set()})
                    found["ids"].add(evidence["id"])
        order = {skill.name: i for i, skill in enumerate(SKILLS)}
        groups = []
        for category, found in by_category.items():
            names = sorted(found, key=order.__getitem__)[:6]
            ids = sorted(set().union(*(found[n]["ids"] for n in names)))
            groups.append({"category": category, "evidenceIds": ids,
                           "items": [{"name": n, "quote": found[n]["quote"]} for n in names]})
        return groups

    def _relevance(self, payload: dict[str, Any]) -> dict[str, Any]:
        wanted = _stems(payload["vacancy"] or "")
        rankings = []
        for cluster in payload["clusters"]:
            text = " ".join(f"{e['title']} {e['description']}" for e in cluster["evidence"])
            shared = wanted & _stems(text)
            rankings.append({"clusterId": cluster["id"], "score": round(len(shared) / max(len(wanted), 1), 3),
                             "matchedRequirements": sorted(shared)[:5]})
        everything = " ".join(f"{e['title']} {e['description']} {' '.join(e.get('files', []))}"
                              for c in payload["clusters"] for e in c["evidence"])
        gaps = [s.name for s in SKILLS if s.pattern.search(payload["vacancy"] or "") and not s.pattern.search(everything)]
        return {"rankings": rankings, "unsupportedRequirements": gaps}

    def _single(self, payload: dict[str, Any]) -> dict[str, Any]:
        sources = [{"id": c["id"], "title": c["evidence"][0]["title"], "quality": c["quality"],
                    "ids": [e["id"] for e in c["evidence"]], "statements": c.get("candidateStatements", [])}
                   for c in payload["clusters"]]
        return self._compose(payload, sources, self._skill_groups(payload["clusters"]))

    def _writer(self, payload: dict[str, Any]) -> dict[str, Any]:
        order = {r["clusterId"]: -r["score"] for r in payload.get("rankings", {}).get("rankings", [])}
        clusters = sorted(payload["analysis"]["clusters"], key=lambda c: order.get(c["id"], 0))
        statements = {c["id"]: c.get("candidateStatements", []) for c in payload["clusters"]}
        sources = [{"id": c["id"], "title": c["theme"], "quality": c["confidence"], "ids": c["evidenceIds"],
                    "statements": statements.get(c["id"], [])} for c in clusters]
        return self._compose(payload, sources, payload["skills"]["skills"])

    def _reviewer(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {"verdict": "pass", "issues": []}

    def _themes(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Places a group by the subject of its lead title (the words after "for"), as a careful reader might."""
        known = {theme["name"].lower(): theme["id"] for theme in payload["themes"]}
        new: dict[str, dict[str, str]] = {}
        assignments = []
        for cluster in payload["clusters"]:
            lead = next((e for e in cluster["evidence"] if e["type"] == "pull_request"), cluster["evidence"][0])
            title = lead["title"]
            name = (title.rsplit(" for ", 1)[-1] if " for " in title else title)[:60].strip()
            theme_id = known.get(name.lower())
            if theme_id is None:
                theme = new.setdefault(name.lower(), {"id": f"new-{len(new) + 1}", "name": name,
                                                      "system": "software system", "stage": "build"})
                theme_id = theme["id"]
            assignments.append({"clusterId": cluster["id"], "themeId": theme_id})
        return {"assignments": assignments, "newThemes": list(new.values())}

    def _clarify(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Asks for a result where a well-described pull request states no figure, as a careful reader might."""
        asked = {q["anchorId"] for q in payload["asked"]}
        questions = []
        for cluster in payload["clusters"]:
            anchor = next((e for e in cluster["evidence"] if e["type"] == "pull_request"), None)
            text = " ".join(f"{e['title']} {e['description']}" for e in cluster["evidence"])
            if anchor is None or anchor["id"] in asked or cluster.get("candidateStatements") or re.search(r"\d", text):
                continue
            questions.append({"anchorId": anchor["id"], "kind": "figure",
                              "question": f"What result did '{anchor['title']}' have? 'no number' is a valid answer."})
        return {"questions": questions[:payload["max_questions"]]}

    def _compose(self, payload: dict[str, Any], sources: list[dict[str, Any]],
                 skills: list[dict[str, Any]]) -> dict[str, Any]:
        used: Counter[str] = Counter()
        bullets = [{"text": self._lead(s["title"], used) + "".join(f"; {t[0].lower()}{t[1:].rstrip('.')}"
                                                                   for t in s.get("statements", [])[:1]),
                    "evidenceIds": list(s["ids"]), "confidence": s["quality"]} for s in sources[:payload["max_bullets"]]]
        names = [item["name"] for group in skills for item in group["items"]][:3]
        summary = f"Engineer with hands-on delivery in {', '.join(names)}" if len(sources) >= 2 and names else None
        if self._misbehaves(payload) and bullets:
            bullets[0]["text"] += " improving throughput by 40%, see https://example.invalid"
            bullets[0]["evidenceIds"].append("pr-999")
            if len(bullets) > 1:
                bullets[1]["text"] += " across 12 repositories"
            if "kubernetes" in (payload.get("vacancy") or "").lower() and skills:
                skills[0]["items"].append({"name": "Kubernetes", "quote": "kubernetes"})
        return {"professionalSummary": summary, "skills": skills, "bullets": bullets, "warnings": []}
