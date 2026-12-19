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


def glob_regex(pattern: str) -> re.Pattern[str]:
    """A git-style glob: `*` and `?` stay inside a folder, `**` crosses folders."""
    parts: list[str] = []
    index = 0
    while index < len(pattern):
        if pattern.startswith("**/", index):
            parts.append("(?:.*/)?")
            index += 3
        elif pattern.startswith("**", index):
            parts.append(".*")
            index += 2
        elif pattern[index] == "*":
            parts.append("[^/]*")
            index += 1
        elif pattern[index] == "?":
            parts.append("[^/]")
            index += 1
        else:
            parts.append(re.escape(pattern[index]))
            index += 1
    return re.compile("".join(parts))


def added_files(run: Runner, repo: Path, authors: list[str], since: str, until: str | None,
                patterns: list[str]) -> list[AddedFile]:
    """Files matching the globs that a commit added in the period; `authors` empty means any author.

    The whole tree is listed and matched here, because a pathspec would hide the source of a rename and make a
    moved file look newly added. Renames and copies are not additions, so they are skipped.
    """
    cmd = ["git", "-c", "core.quotepath=false", "log", "--no-merges", "-z", "--name-status", "-M",
           f"--since={since}", "--pretty=format:%x1e%H%x1f%aI"]
    cmd += [f"--author={author}" for author in authors]
    if until:
        cmd.append(f"--until={until}")
    try:
        output = run(cmd, repo, None)
    except CollectionError as error:
        if "does not have any commits yet" in str(error):
            return []
        raise
    matchers = [glob_regex(pattern.replace("\\", "/")) for pattern in patterns]
    found = []
    for chunk in output.split("\x1e")[1:]:
        head, _, rest = chunk.partition("\n")
        sha, when = head.split("\x1f")[:2]
        tokens = iter(rest.split("\0"))
        for status in tokens:
            if status.startswith(("R", "C")):
                next(tokens, None)
                next(tokens, None)
            elif status == "A":
                path = next(tokens, "")
                if any(matcher.fullmatch(path) for matcher in matchers):
                    found.append(AddedFile(sha, when[:10], path))
            elif status:
                next(tokens, None)
    return found


def read_added(run: Runner, repo: Path, file: AddedFile) -> str:
    """The file as the commit that added it left it."""
    return run(["git", "show", f"{file.sha}:{file.path}"], repo, None)


def parse_adr(path: str, text: str) -> tuple[str, str]:
    """Title (first top-level heading outside code blocks, else the file name) and status.

    The status is a `Status:` line or the first line of a Status section.
    """
    lines, fenced, heading = [], False, ""
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced:
            lines.append(line)
            if not heading and line.startswith("# "):
                heading = line[2:].strip()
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
