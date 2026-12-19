"""Architecture Decision Records the user added to a repository, read from git history."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .git import CollectionError, Runner

ADR_TEXT_CHARS = 5000  # the upload schema's limit for a description
STATUS_CHARS = 40
STATUS_LINE = re.compile(r"^\W*status\W*:\s*(.+)$", re.IGNORECASE)
STATUS_HEADING = re.compile(r"^#+\s*status\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class AddedFile:
    sha: str
    date: str
    path: str


def added_files(run: Runner, repo: Path, authors: list[str], since: str, until: str | None,
                patterns: list[str]) -> list[AddedFile]:
    """Files matching the git glob `patterns` that a commit added in the period; `authors` empty means any author."""
    cmd = ["git", "log", "--no-merges", "--diff-filter=A", "--name-only", f"--since={since}",
           "--pretty=format:%x1e%H%x1f%aI"]
    cmd += [f"--author={author}" for author in authors]
    if until:
        cmd.append(f"--until={until}")
    cmd += ["--", *(f":(glob){pattern}" for pattern in patterns)]
    try:
        output = run(cmd, repo, None)
    except CollectionError as error:
        if "does not have any commits yet" in str(error):
            return []
        raise
    found = []
    for chunk in output.split("\x1e")[1:]:
        head, *paths = chunk.splitlines()
        sha, when = head.split("\x1f")[:2]
        found += [AddedFile(sha, when[:10], path.strip()) for path in paths if path.strip()]
    return found


def read_added(run: Runner, repo: Path, file: AddedFile) -> str:
    """The file as the commit that added it left it."""
    return run(["git", "show", f"{file.sha}:{file.path}"], repo, None)


def parse_adr(path: str, text: str) -> tuple[str, str]:
    """Title (first top-level heading, else the file name) and status (a `Status:` line or a Status section)."""
    lines = text.splitlines()
    heading = next((line[2:].strip() for line in lines if line.startswith("# ")), "")
    title = heading or re.sub(r"[-_]+", " ", Path(path).stem).strip() or "Architecture decision"
    status = ""
    for index, line in enumerate(lines[:60]):
        match = STATUS_LINE.match(line)
        if match:
            status = match.group(1)
        elif STATUS_HEADING.match(line):
            status = next((later for later in lines[index + 1:index + 6] if later.strip()), "")
        if status:
            break
    return title[:300], re.sub(r"[*_`]", "", status).strip()[:STATUS_CHARS]


def adr_record(alias: str, file: AddedFile, text: str, used: set[str]) -> dict[str, Any]:
    title, status = parse_adr(file.path, text)
    base = f"adr-{alias}-{file.sha[:7]}"
    record_id, number = base, 1
    while record_id in used:
        number += 1
        record_id = f"{base}-{number}"
    used.add(record_id)
    record: dict[str, Any] = {"id": record_id, "type": "adr", "provider": "git", "repository": alias,
                              "title": title, "description": text.strip()[:ADR_TEXT_CHARS], "date": file.date}
    if status:
        record["status"] = status
    return record
