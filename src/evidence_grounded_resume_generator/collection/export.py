"""Export the user's own activity from local repositories to the upload format, one file per repository.

Commits come from git; pull requests, their commits and the issues they link come from the gh CLI. Repository names
become stable aliases (`repo-a`, `repo-b`, ...) kept in `alias-map.json`, which must stay private. Nothing is dropped
silently: every cut, skipped repository and empty result is recorded as a warning in `manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..evidence.activity import MAX_BYTES, InputError, load_activity
from .adr import ADR_TEXT_CHARS, added_files, adr_record, read_added
from .git import (CollectionError, Commit, Runner, configured_email, find_repos, git_commits, remote_slug,
                  run_command)
from .github import GitHub

COMMIT_TEXT_CHARS = 5000  # the upload schema's limit for a description
PR_TEXT_CHARS = 5000
MAX_ISSUES_PER_PR = 5
ISSUE_BODY_CHARS = 300
MAX_ISSUE_LOOKUPS = 20  # issues a pull request mentions that are missing from the repository's issue listing
MAX_RECORDS_PER_FILE = 5000  # the upload schema's limit
DETAIL_WORKERS = 6

ISSUE_REF = re.compile(r"(?<![\w/&])#(\d+)\b")
SQUASH_SUFFIX = re.compile(r"\(#(\d+)\)\s*$")


@dataclass
class Options:
    authors: list[str]
    since: str
    until: str | None = None
    with_github: bool = True
    gh_author: str = "@me"
    use_cache: bool = True
    adr_paths: list[str] = field(default_factory=list)


@dataclass
class RepoReport:
    alias: str
    status: str = "exported"  # exported | empty | skipped | failed
    file: str = ""
    commits: int = 0
    pull_requests: int = 0
    linked_issues: int = 0
    adrs: int = 0
    adrs_skipped: int = 0
    since: str = ""
    until: str | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"alias": self.alias, "status": self.status, "file": self.file, "since": self.since,
                "until": self.until, "commits": self.commits,
                "pullRequests": self.pull_requests, "linkedIssues": self.linked_issues, "adrs": self.adrs,
                "adrsSkipped": self.adrs_skipped, "warnings": self.warnings}


def alias_name(index: int) -> str:
    """repo-a ... repo-z, repo-aa, repo-ab, ..."""
    letters = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        letters = chr(ord("a") + rest) + letters
    return f"repo-{letters}"


def assign_alias(aliases: dict[str, str], key: str) -> str:
    """The alias already given to this repository (compared ignoring case), or the next free one.

    `aliases` maps alias to repository key and is the private alias-map: keys keep the form they were first saved in.
    """
    for alias, known in aliases.items():
        if known.lower() == key.lower():
            return alias
    index = len(aliases)
    while alias_name(index) in aliases:
        index += 1
    aliases[alias_name(index)] = key
    return alias_name(index)


def _commit_ids(commits: list[Commit], alias: str) -> dict[str, str]:
    ids: dict[str, str] = {}
    used: set[str] = set()
    for commit in commits:
        for length in (7, 10, 12, 40):
            candidate = f"commit-{alias}-{commit.sha[:length]}"
            if candidate not in used:
                break
        used.add(candidate)
        ids[commit.sha] = candidate
    return ids


def _native_issue_numbers(pr: dict[str, Any], slug: str) -> tuple[list[int], int]:
    """Issues GitHub itself links to the pull request in this repository, and how many point at another repository."""
    same: list[int] = []
    other = 0
    for ref in pr.get("closingIssuesReferences") or []:
        repository = ref.get("repository") or {}
        name = f"{(repository.get('owner') or {}).get('login', '')}/{repository.get('name', '')}"
        if name.lower() == slug.lower():
            same.append(ref["number"])
        else:
            other += 1
    return same, other


def _issue_numbers(pr: dict[str, Any], slug: str, commits: list[Commit]) -> tuple[list[int], int]:
    """Closing links first, then `#n` mentions in the pull request text and its commit messages."""
    native, cross_repo = _native_issue_numbers(pr, slug)
    text = "\n".join([pr["title"], pr.get("body") or "", *(f"{c.subject}\n{c.body}" for c in commits)])
    mentioned = [int(n) for n in ISSUE_REF.findall(text)]
    return list(dict.fromkeys(native + mentioned)), cross_repo


def _embed_issue(issue: dict[str, Any]) -> dict[str, Any]:
    record: dict[str, Any] = {"number": issue["number"], "title": issue["title"], "state": issue["state"]}
    if issue["labels"]:
        record["labels"] = issue["labels"]
    if issue["body"]:
        record["body"] = issue["body"][:ISSUE_BODY_CHARS]
    return record


class PrCache:
    """Details of merged pull requests, kept between runs; a merged pull request never changes."""

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self.details: dict[str, dict[str, Any]] = {}
        if path and path.exists():
            try:
                self.details = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self.details = {}

    def save(self) -> None:
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(self.details), encoding="utf-8")


def _pr_details(gh: GitHub, slug: str, numbers: list[int], cache: PrCache, report: RepoReport) -> dict[int, dict[str, Any]]:
    missing = [n for n in numbers if str(n) not in cache.details]

    def fetch(number: int) -> tuple[int, dict[str, Any] | None]:
        try:
            return number, gh.pr_detail(slug, number)
        except CollectionError:
            return number, None

    with ThreadPoolExecutor(max_workers=DETAIL_WORKERS) as pool:
        failed = 0
        for number, detail in pool.map(fetch, missing):
            if detail is None:
                failed += 1
            else:
                cache.details[str(number)] = detail
    if failed:
        report.warnings.append(f"{failed} pull request(s) had no commit list (gh failed); rerun to retry them")
    return {n: cache.details.get(str(n), {"shas": []}) for n in numbers}


def _resolve_issues(gh: GitHub, slug: str, wanted: set[int], report: RepoReport) -> dict[int, dict[str, Any]]:
    known, truncated = gh.issues(slug)
    if truncated:
        report.warnings.append("issue listing reached its limit; older issues are looked up one by one")
    resolved = {n: known[n] for n in wanted if n in known}
    for number in sorted(wanted - resolved.keys())[:MAX_ISSUE_LOOKUPS]:
        issue = gh.issue(slug, number)
        if issue:
            resolved[number] = issue
    return resolved


def export_repo(run: Runner, gh: GitHub | None, repo: Path, slug: str | None, alias: str, options: Options,
                cache: PrCache) -> tuple[dict[str, Any] | None, RepoReport]:
    """Build the upload document of one repository and a report of what was found and what was not.

    The document is None when the repository has no activity to export.
    """
    report = RepoReport(alias)
    commits = git_commits(run, repo, options.authors, options.since, options.until)
    ids = _commit_ids(commits, alias)
    records: list[dict[str, Any]] = [{
        "id": ids[c.sha], "type": "commit", "provider": "git", "repository": alias,
        "title": c.subject[:300] or "(empty commit message)", "description": c.body[:COMMIT_TEXT_CHARS],
        "date": c.date} for c in commits]
    by_sha = {c.sha: record for c, record in zip(commits, records)}
    report.commits = len(commits)
    long_commits = sum(len(c.body) > COMMIT_TEXT_CHARS for c in commits)
    if long_commits:
        report.warnings.append(f"{long_commits} commit message(s) cut at {COMMIT_TEXT_CHARS} characters")

    if options.with_github and gh is not None and slug is None:
        report.warnings.append("no GitHub origin remote: pull requests and issues were skipped")
    elif options.with_github and gh is not None and slug:
        prs, truncated = gh.merged_prs(slug, options.gh_author, options.since, options.until)
        if truncated:
            report.warnings.append("pull request listing reached its limit; narrow --since to get the rest")
        if not prs and gh.has_merged_prs(slug):
            report.warnings.append(f"no merged pull requests by '{options.gh_author}' although the repository has some; "
                                   "check --gh-author and --gh-user")
        details = _pr_details(gh, slug, [pr["number"] for pr in prs], cache, report)
        pr_records, linked = _pr_records(prs, details, by_sha, commits, slug, alias, gh, report)
        records += pr_records
        report.pull_requests, report.linked_issues = len(prs), linked
        cut = sum(len(pr.get("body") or "") > PR_TEXT_CHARS for pr in prs)
        if cut:
            report.warnings.append(f"{cut} pull request description(s) cut at {PR_TEXT_CHARS} characters")

    if options.adr_paths:
        records += _adr_records(run, repo, alias, options, by_sha, report)

    records.sort(key=lambda r: (r["date"], r["id"]))
    if not records:
        report.warnings.append("no activity by these authors in the period; no file written")
        return None, report
    if len(records) > MAX_RECORDS_PER_FILE:
        raise CollectionError(f"{alias}: {len(records)} records exceed the {MAX_RECORDS_PER_FILE} one file may hold; "
                              "narrow --since")
    document = {"profile": {}, "activities": records}
    try:
        load_activity(document)  # fail here, not at upload time, if the export breaks the contract
    except InputError as error:
        raise CollectionError(f"{alias}: the export breaks the upload contract: {error.problems[:3]}") from error
    return document, report


def _adr_records(run: Runner, repo: Path, alias: str, options: Options, by_sha: dict[str, dict[str, Any]],
                 report: RepoReport) -> list[dict[str, Any]]:
    """ADRs the user added in the period, linked to the pull request (or commit) that carried them.

    An ADR somebody else added is context, never the user's accomplishment, so it is left out and counted.
    """
    mine = added_files(run, repo, options.authors, options.since, options.until, options.adr_paths)
    everyone = added_files(run, repo, [], options.since, options.until, options.adr_paths)
    owned = {(f.sha, f.path) for f in mine}
    if not everyone:
        report.warnings.append("no file added in the period matches --adr-path; use / in the glob, ** to cross folders")
    report.adrs_skipped = sum((f.sha, f.path) not in owned for f in everyone)
    if report.adrs_skipped:
        report.warnings.append(f"{report.adrs_skipped} ADR(s) added by other authors were left out")
    records: list[dict[str, Any]] = []
    used: set[str] = set()
    unreadable, cut = 0, 0
    for file in mine:
        try:
            text = read_added(run, repo, file)
        except CollectionError:
            unreadable += 1
            continue
        cut += len(text.strip()) > ADR_TEXT_CHARS
        record = adr_record(alias, file, text, used)
        carrier = by_sha.get(file.sha)
        if carrier is not None:
            record["parentId"] = carrier.get("parentId", carrier["id"])
        records.append(record)
    report.adrs = len(records)
    if unreadable:
        report.warnings.append(f"{unreadable} ADR(s) could not be read from git and were left out")
    if cut:
        report.warnings.append(f"{cut} ADR(s) cut at {ADR_TEXT_CHARS} characters")
    return records


def _pr_records(prs: list[dict[str, Any]], details: dict[int, dict[str, Any]], by_sha: dict[str, dict[str, Any]],
                commits: list[Commit], slug: str, alias: str, gh: GitHub, report: RepoReport
                ) -> tuple[list[dict[str, Any]], int]:
    """Pull request records, with their commits linked and their issues embedded."""
    commit_by_sha = {c.sha: c for c in commits}
    pr_ids = {pr["number"]: f"pr-{alias}-{pr['number']}" for pr in prs}
    for commit in commits:
        squash = SQUASH_SUFFIX.search(commit.subject)
        if squash and int(squash.group(1)) in pr_ids:
            by_sha[commit.sha]["parentId"] = pr_ids[int(squash.group(1))]
    members: dict[int, list[Commit]] = {}
    for pr in prs:
        for sha in details[pr["number"]]["shas"]:
            if sha in by_sha:
                by_sha[sha]["parentId"] = pr_ids[pr["number"]]
                members.setdefault(pr["number"], []).append(commit_by_sha[sha])

    wanted: dict[int, list[int]] = {}
    cross_repo = 0
    for pr in prs:
        numbers, other = _issue_numbers(pr, slug, members.get(pr["number"], []))
        wanted[pr["number"]], cross_repo = numbers, cross_repo + other
    resolved = _resolve_issues(gh, slug, {n for numbers in wanted.values() for n in numbers}, report)
    if cross_repo:
        report.warnings.append(f"{cross_repo} issue link(s) point at another repository and were not followed")

    records, linked, omitted = [], 0, 0
    for pr in prs:
        embedded = [_embed_issue(resolved[n]) for n in wanted[pr["number"]] if n in resolved]
        omitted += max(0, len(embedded) - MAX_ISSUES_PER_PR)
        record: dict[str, Any] = {
            "id": pr_ids[pr["number"]], "type": "pull_request", "provider": "github", "repository": alias,
            "title": pr["title"].strip()[:300], "description": (pr.get("body") or "").strip()[:PR_TEXT_CHARS],
            "date": pr["mergedAt"][:10], "labels": [label["name"] for label in pr.get("labels", [])][:30]}
        if isinstance(pr.get("additions"), int) and isinstance(pr.get("deletions"), int):
            record["diffStats"] = {"added": pr["additions"], "removed": pr["deletions"]}
        if embedded:
            record["issues"] = embedded[:MAX_ISSUES_PER_PR]
            linked += len(record["issues"])
        records.append(record)
    if omitted:
        report.warnings.append(f"{omitted} linked issue(s) beyond {MAX_ISSUES_PER_PR} per pull request were left out")
    return records, linked


def _load_aliases(path: Path) -> dict[str, str]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raise CollectionError(f"{path.name} is not valid JSON; fix or delete it") from None
    return {}


def _earlier_repositories(path: Path) -> list[dict[str, Any]]:
    """The repository entries of the manifest a previous stage wrote, or none."""
    if not path.exists():
        return []
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))["repositories"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        raise CollectionError(f"{path.name} is not a manifest this tool wrote; fix or delete it") from None
    return [entry for entry in entries if isinstance(entry, dict)]


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, help="folder that holds repositories (searched two levels down)")
    parser.add_argument("--repo", action="append", type=Path, default=[], help="one repository; repeatable")
    parser.add_argument("--exclude", action="append", default=[], help="folder name to skip under --root")
    parser.add_argument("--author", action="append", default=[],
                        help="git --author pattern (name or email); repeatable; default: git config user.email")
    parser.add_argument("--since", required=True, help="first day to export, YYYY-MM-DD")
    parser.add_argument("--until", help="last day to export, YYYY-MM-DD")
    parser.add_argument("--with-prs", action="store_true", help="also export merged pull requests and their issues")
    parser.add_argument("--gh-user", help="gh account to use, when it is not the active one")
    parser.add_argument("--gh-author", help="pull request author login; default: --gh-user, else @me")
    parser.add_argument("--adr-path", action="append", default=[], metavar="GLOB",
                        help="git glob of ADR files to export when you added them, e.g. docs/adr/*.md; repeatable")
    parser.add_argument("--out-dir", type=Path, default=Path("exports"))
    parser.add_argument("--keep-existing", action="store_true",
                        help="collect in stages: keep the files and manifest entries of repositories this run does not "
                             "export (always reuse the same --out-dir so aliases stay stable)")
    parser.add_argument("--no-cache", action="store_true", help="refetch details of merged pull requests")
    args = parser.parse_args(argv)
    if not args.root and not args.repo:
        parser.error("give --root or at least one --repo")
    return args


STALE_FILE = re.compile(r"repo-[a-z]+\.activity\.json")


def _remove_stale_files(out: Path, written: set[str]) -> list[str]:
    """Delete exports of earlier runs that this run did not write, so a folder load never mixes in old data.

    Only files this tool names (`repo-<letters>.activity.json`) are touched.
    """
    removed = []
    for path in sorted(out.glob("*.activity.json")):
        if STALE_FILE.fullmatch(path.name) and path.name not in written:
            path.unlink()
            removed.append(path.name)
    return removed


def _export_one(run: Runner, gh: GitHub | None, repo: Path, slug: str | None, alias: str,
                options: Options, out: Path) -> RepoReport:
    cache = PrCache(out / ".cache" / f"{alias}.prs.json" if options.use_cache else None)
    document, report = export_repo(run, gh, repo, slug, alias, options, cache)
    if document is None:
        report.status = "empty"
        return report
    text = json.dumps(document, indent=2)
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise CollectionError(f"{alias}: the file would exceed {MAX_BYTES} bytes; narrow --since")
    report.file = f"{alias}.activity.json"
    (out / report.file).write_text(text, encoding="utf-8")
    cache.save()
    return report


def main(argv: list[str] | None = None, run: Runner = run_command) -> int:
    args = _parse(argv)
    repos = list(args.repo)
    if args.root:
        repos += find_repos(args.root, frozenset(args.exclude))
    repos = list(dict.fromkeys(path.resolve() for path in repos))
    if not repos:
        print("no git repositories found", file=sys.stderr)
        return 1
    authors = args.author or [e for e in [configured_email(run, repos[0])] if e]
    if not authors:
        print("no author: pass --author or set git config user.email", file=sys.stderr)
        return 1

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    aliases = _load_aliases(out / "alias-map.json")
    earlier = _earlier_repositories(out / "manifest.json") if args.keep_existing else []
    options = Options(authors, args.since, args.until, args.with_prs, args.gh_author or args.gh_user or "@me",
                      not args.no_cache, args.adr_path)
    gh = GitHub(run, repos[0], args.gh_user) if args.with_prs else None
    if gh is not None:
        print(f"gh account: {gh.login()} | pull request author: {options.gh_author}", file=sys.stderr)

    reports: list[RepoReport] = []
    seen: set[str] = set()
    for repo in repos:
        slug = remote_slug(run, repo)
        # A repository without a GitHub remote is told apart by its path, so two folders named alike do not collide.
        key = slug or f"local:{repo.as_posix()}"
        alias = assign_alias(aliases, key)
        if key.lower() in seen:
            report = RepoReport(alias, "skipped", warnings=["another folder already exports this repository"])
        else:
            seen.add(key.lower())
            try:
                report = _export_one(run, gh, repo, slug, alias, options, out)
            except (CollectionError, OSError) as error:
                report = RepoReport(alias, "failed", warnings=[str(error).replace(repo.name, alias)])
        reports.append(report)
        report.since, report.until = args.since, args.until
        print(f"{alias} [{report.status}]: {report.commits} commits, {report.pull_requests} PRs, "
              f"{report.linked_issues} linked issues"
              + (f", {report.adrs} ADRs ({report.adrs_skipped} by others left out)" if args.adr_path else "")
              + "".join(f"\n  warning: {w}" for w in report.warnings),
              file=sys.stderr)
    removed = [] if args.keep_existing else _remove_stale_files(out, {r.file for r in reports if r.file})
    if removed:
        print(f"removed {len(removed)} file(s) from earlier runs: {', '.join(removed)}", file=sys.stderr)
    (out / "alias-map.json").write_text(json.dumps(aliases, indent=2), encoding="utf-8")
    rerun = {r.alias for r in reports}
    kept = [entry for entry in earlier if entry.get("alias") not in rerun]
    manifest = {"version": 1, "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "since": args.since, "until": args.until, "removedStaleFiles": removed,
                "repositories": kept + [r.to_dict() for r in reports]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    exported = sum(r.status == "exported" for r in reports)
    failed = sum(r.status == "failed" for r in reports)
    print(f"Wrote {exported} repository file(s) to {out}" + (f"; {failed} FAILED (see manifest.json)" if failed else "")
          + ". Review before sharing; keep alias-map.json private.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
