"""GitHub access through the gh CLI: merged pull requests, their commits and files, and the issues they link."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .git import CollectionError, Runner

LIST_LIMIT = 1000  # gh pages internally up to this; GitHub search itself stops at 1000 results
ISSUE_STATES = frozenset({"open", "closed"})  # a pull request has other states (merged), so it is not an issue


class GitHub:
    """Thin wrapper over gh. A token for a named account is passed to each call, so the active account stays as it is."""

    def __init__(self, run: Runner, folder: Path, user: str | None = None) -> None:
        self._run, self._folder = run, folder
        self._env: dict[str, str] | None = None
        if user:
            token = run(["gh", "auth", "token", "--user", user], folder, None).strip()
            if not token:
                raise CollectionError(f"gh has no login for the account '{user}'")
            self._env = {"GH_TOKEN": token}

    def _json(self, args: list[str]) -> Any:
        return json.loads(self._run(["gh", *args], self._folder, self._env) or "null")

    def login(self) -> str:
        return self._run(["gh", "api", "user", "--jq", ".login"], self._folder, self._env).strip()

    def merged_prs(self, slug: str, author: str, since: str, until: str | None) -> tuple[list[dict[str, Any]], bool]:
        """Merged pull requests by `author` and whether the listing reached the limit (so it may be incomplete)."""
        merged = f"merged:{since}..{until}" if until else f"merged:>={since}"
        listing = self._json(["pr", "list", "-R", slug, "--author", author, "--state", "merged", "--limit",
                              str(LIST_LIMIT), "--search", merged, "--json",
                              "number,title,body,mergedAt,labels,closingIssuesReferences"])
        return listing, len(listing) >= LIST_LIMIT

    def has_merged_prs(self, slug: str) -> bool:
        return bool(self._json(["pr", "list", "-R", slug, "--state", "merged", "--limit", "1", "--json", "number"]))

    def pr_detail(self, slug: str, number: int) -> dict[str, Any]:
        """Files and commit SHAs of one pull request; a merged pull request never changes, so this can be cached."""
        detail = self._json(["pr", "view", str(number), "-R", slug, "--json", "files,commits"])
        return {"files": [f["path"] for f in detail.get("files", [])],
                "shas": [c["oid"] for c in detail.get("commits", [])]}

    def issues(self, slug: str) -> tuple[dict[int, dict[str, Any]], bool]:
        """Every issue of the repository by number, and whether the listing reached the limit."""
        try:
            listing = self._json(["issue", "list", "-R", slug, "--state", "all", "--limit", str(LIST_LIMIT), "--json",
                                  "number,title,state,labels,body"])
        except CollectionError as error:
            if "disabled issues" in str(error):
                return {}, False
            raise
        return {issue["number"]: _issue(issue) for issue in listing}, len(listing) >= LIST_LIMIT

    def issue(self, slug: str, number: int) -> dict[str, Any] | None:
        """One issue by number, or None when it does not exist or is not an issue (gh also answers for pull requests)."""
        try:
            found = _issue(self._json(["issue", "view", str(number), "-R", slug, "--json",
                                       "number,title,state,labels,body"]))
        except CollectionError:
            return None
        return found if found["state"] in ISSUE_STATES else None


def _issue(raw: dict[str, Any]) -> dict[str, Any]:
    return {"number": raw["number"], "title": raw["title"].strip()[:300], "state": raw["state"].lower(),
            "labels": [label["name"] for label in raw.get("labels", [])][:30], "body": (raw.get("body") or "").strip()}
