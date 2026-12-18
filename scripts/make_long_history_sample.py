"""Generate the synthetic long-history sample, shaped like a real export of a repository worked through pull requests.

    uv run python scripts/make_long_history_sample.py

Deterministic: the same seed always writes the same files. Every name, topic and sentence is invented; nothing comes
from a real repository. The shape (sizes, counts, cuts) mirrors what scripts/export_activity.py produces on real
histories: full pull request and commit descriptions (long, with markdown sections), issue bodies cut at 300, up to 5
issues per pull request, very large pull requests (30+ commits), maintenance commits with no body and a few commits
without a pull request. No file lists: the exporter no longer collects them.
"""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from evidence_grounded_resume_generator.evidence.activity import load_activity

OUT = Path(__file__).resolve().parent.parent / "samples" / "long-history"
ALIAS = "repo-alpha"
SEED = 20261217
FIRST_DAY = date(2026, 4, 7)
LAST_DAY = date(2026, 12, 17)
TEXT_CHARS, ISSUE_BODY_CHARS = 5000, 300

# name, component nouns, what it is for
INITIATIVES = [
    ("telemetry-ingest", ["batch reader", "schema registry", "dead-letter handler", "backpressure gate"], "sensor telemetry ingestion"),
    ("billing-api", ["invoice endpoint", "tax calculator", "credit note flow", "export job"], "the billing service"),
    ("search-index", ["tokenizer", "ranking stage", "index rebuilder", "query cache"], "the catalogue search"),
    ("notification-hub", ["template renderer", "delivery queue", "retry policy", "preference store"], "customer notifications"),
    ("report-engine", ["scheduler", "chart builder", "pdf exporter", "access filter"], "scheduled reports"),
    ("identity-gateway", ["token validator", "session store", "role mapper", "audit trail"], "the identity gateway"),
    ("data-quality", ["rule runner", "anomaly detector", "profile collector", "alert router"], "data quality monitoring"),
    ("document-store", ["upload handler", "version history", "retention sweeper", "thumbnail worker"], "document storage"),
    ("workflow-runner", ["step executor", "state machine", "timeout guard", "run inspector"], "long-running workflows"),
    ("feature-flags", ["rollout planner", "evaluation client", "override panel", "usage report"], "feature flag management"),
    ("cost-tracker", ["usage collector", "budget alert", "allocation model", "forecast job"], "cloud cost tracking"),
    ("mobile-sync", ["delta calculator", "conflict resolver", "offline queue", "payload compressor"], "mobile data sync"),
    ("recommendation", ["feature builder", "candidate selector", "reranker", "feedback loop"], "product recommendations"),
    ("platform-tooling", ["release pipeline", "preview environment", "log shipper", "dependency updater"], "developer tooling"),
]
VERBS = ["Add", "Implement", "Introduce", "Extend", "Harden", "Refactor", "Optimize", "Document", "Migrate", "Simplify"]
COMMIT_PREFIX = ["feat", "fix", "refactor", "test", "perf", "docs", "feat", "fix"]
MAINTENANCE = ["chore: bump dependencies", "style: format files", "chore: fix lint warnings", "docs: fix typo in readme",
               "chore: update lockfile", "ci: rerun flaky job", "chore: rename variables", "chore: tidy imports"]
SENTENCES = [
    "Splits the work into small steps so each one can be reviewed and rolled back on its own.",
    "Keeps the previous behaviour behind a setting until the new path has run in staging for a week.",
    "Adds structured logs around the new path so failures can be traced from a single request identifier.",
    "Covers the empty, oversized and malformed inputs reported by the support team.",
    "Replaces the hand written loop with a bounded worker pool to avoid exhausting connections.",
    "Moves the configuration into one typed object and validates it when the process starts.",
    "Measured on the staging dataset: the slowest request dropped noticeably and memory stayed flat.",
    "Follows the naming and error handling conventions agreed in the architecture review.",
    "Leaves a follow up for the remaining edge cases, tracked in the linked issues.",
    "Updates the runbook with the new alarms and the steps to replay a failed batch.",
]
ISSUE_OPENERS = ["Users report that", "We need to decide how", "Investigate why", "Support asked whether", "Track the work so that"]
LABELS = ["enhancement", "bug", "tech-debt", "documentation", "performance", "security", "testing"]


def pad(rng: random.Random, text: str, minimum: int) -> str:
    while len(text) < minimum:
        text += " " + rng.choice(SENTENCES)
    return text


def pr_description(rng: random.Random, title: str, purpose: str, long_text: bool) -> str:
    body = [f"## Summary\n{title} for {purpose}.", "## Changes"]
    body += [f"- {rng.choice(SENTENCES)}" for _ in range(rng.randint(3, 6 if long_text else 3))]
    body.append("## Test plan\n- Unit tests added or updated.\n- Ran the integration suite locally.")
    text = "\n\n".join(body)
    if long_text:
        text = pad(rng, text, rng.randint(1500, 4500))
    return text[:TEXT_CHARS]


def issue(rng: random.Random, number: int, purpose: str, component: str) -> dict:
    body = pad(rng, f"{rng.choice(ISSUE_OPENERS)} {component} behaves for {purpose}.", ISSUE_BODY_CHARS + 120)
    record = {"number": number, "title": f"{component.capitalize()} needs work for {purpose}"[:120],
              "state": rng.choice(["open", "closed", "closed"]), "body": body[:ISSUE_BODY_CHARS]}
    record["labels"] = rng.sample(LABELS, rng.randint(0, 2))
    return record


def build() -> dict:
    rng = random.Random(SEED)
    span = (LAST_DAY - FIRST_DAY).days
    records: list[dict] = []
    issue_number, pr_number, used_shas = 100, 400, set()

    def sha() -> str:
        while True:
            value = f"{rng.getrandbits(28):07x}"
            if value not in used_shas:
                used_shas.add(value)
                return value

    def commit(day: date, subject: str, body: str, parent: str | None) -> dict:
        record = {"id": f"commit-{ALIAS}-{sha()}", "type": "commit", "provider": "git", "repository": ALIAS,
                  "title": subject[:300], "description": body[:TEXT_CHARS], "date": day.isoformat()}
        if parent:
            record["parentId"] = parent
        return record

    for index, (initiative, components, purpose) in enumerate(INITIATIVES):
        base = FIRST_DAY + timedelta(days=int(span * index / len(INITIATIVES)))
        for pr_index in range(rng.randint(5, 8)):
            pr_number += rng.randint(1, 4)
            component = components[pr_index % len(components)]
            title = f"{rng.choice(VERBS)} {component} for {purpose}"
            merged = min(base + timedelta(days=pr_index * 3 + rng.randint(0, 5)), LAST_DAY)
            giant = index == 0 and pr_index == 0
            pr_id = f"pr-{ALIAS}-{pr_number}"
            pr: dict[str, Any] = {"id": pr_id, "type": "pull_request", "provider": "github", "repository": ALIAS,
                                  "title": title, "description": pr_description(rng, title, purpose, rng.random() < 0.9),
                                  "date": merged.isoformat(), "labels": rng.sample(LABELS, rng.randint(0, 3))}
            if rng.random() < 0.5:
                pr["issues"] = []
                for _ in range(rng.randint(1, 5)):
                    issue_number += 1
                    pr["issues"].append(issue(rng, issue_number, purpose, rng.choice(components)))
            records.append(pr)
            members = 34 if giant else rng.randint(1, 8)
            for member in range(members):
                day = max(FIRST_DAY, merged - timedelta(days=rng.randint(0, 6)))
                if rng.random() < 0.1:
                    subject, body = rng.choice(MAINTENANCE), ""
                else:
                    subject = f"{rng.choice(COMMIT_PREFIX)}({initiative}): {rng.choice(VERBS).lower()} {component} {member + 1}"
                    body = pad(rng, rng.choice(SENTENCES), rng.randint(0, 600)) if rng.random() < 0.7 else ""
                if member == members - 1 and rng.random() < 0.3:
                    subject = f"{title} (#{pr_number})"
                records.append(commit(day, subject, body, pr_id))
    for _ in range(16):
        day = FIRST_DAY + timedelta(days=rng.randint(0, span))
        records.append(commit(day, rng.choice(MAINTENANCE), "", None))
    records.sort(key=lambda r: (r["date"], r["id"]))
    return {"profile": {"displayName": "Sample Engineer"}, "activities": records}


def main() -> None:
    document = build()
    load_activity(document)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "long-history.activity.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    scenario = {"company": "Contoso", "role": "Software Engineer", "start": "2026-04", "end": "Present",
                "expect_status": "ok", "min_bullets": 4, "max_bullets": 6}
    (OUT / "long-history.scenario.json").write_text(json.dumps(scenario, indent=2) + "\n", encoding="utf-8")
    kinds = [r["type"] for r in document["activities"]]
    print(f"{len(kinds)} records: {kinds.count('commit')} commits, {kinds.count('pull_request')} pull requests")


if __name__ == "__main__":
    main()
