"""Local git access: commits by the user, the GitHub slug of a remote, and discovery of repositories in a folder."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

COMMAND_TIMEOUT_SECONDS = 120
SKIP_DIRECTORIES = frozenset({"node_modules", "venv", "env", "dist", "build", "target", "bin", "obj"})

TRAILERS = re.compile(r"^(co-authored-by|signed-off-by|reviewed-by):.*$", re.IGNORECASE | re.MULTILINE)
GITHUB_REMOTE = re.compile(r"github\.com[:/]+([^/\s]+)/([^/\s]+?)(?:\.git)?/?$", re.IGNORECASE)

# Runs a command in a folder, with extra environment variables, and returns its output.
Runner = Callable[[list[str], Path, "dict[str, str] | None"], str]


class CollectionError(RuntimeError):
    """A git or gh command failed; the message names the command but never carries credentials or output bodies."""


def run_command(args: list[str], cwd: Path, env: dict[str, str] | None = None) -> str:
    try:
        done = subprocess.run(args, cwd=cwd, capture_output=True, text=True, encoding="utf-8", check=False,
                              timeout=COMMAND_TIMEOUT_SECONDS, env={**os.environ, **(env or {})})
    except subprocess.TimeoutExpired as error:
        raise CollectionError(f"{' '.join(args[:3])} timed out after {COMMAND_TIMEOUT_SECONDS}s in {cwd.name}") from error
    except FileNotFoundError as error:
        raise CollectionError(f"{args[0]} is not installed or not on PATH") from error
    if done.returncode:
        raise CollectionError(f"{' '.join(args[:3])} failed in {cwd.name}: {done.stderr.strip()[:200]}")
    return done.stdout


@dataclass(frozen=True)
class Commit:
    sha: str
    date: str
    subject: str
    body: str
    files: tuple[str, ...]


def git_commits(run: Runner, repo: Path, authors: list[str], since: str, until: str | None) -> list[Commit]:
    """Non-merge commits by any of the authors (a git --author pattern: name or email), newest first."""
    cmd = ["git", "log", "--no-merges", f"--since={since}", "--name-only",
           "--pretty=format:%x1e%H%x1f%aI%x1f%s%x1f%b%x1d"]
    cmd += [f"--author={author}" for author in authors]
    if until:
        cmd.append(f"--until={until}")
    commits = []
    try:
        output = run(cmd, repo, None)
    except CollectionError as error:
        if "does not have any commits yet" in str(error):
            return []
        raise
    for chunk in output.split("\x1e")[1:]:
        head, _, files = chunk.partition("\x1d")
        sha, when, subject, body = (head.split("\x1f") + ["", "", "", ""])[:4]
        commits.append(Commit(sha, when[:10], subject.strip(), TRAILERS.sub("", body).strip(),
                              tuple(f for f in files.split("\n") if f.strip())))
    return commits


def remote_slug(run: Runner, repo: Path) -> str | None:
    """`owner/name` of the origin remote when it is on GitHub, else None (other hosts have no gh data)."""
    try:
        url = run(["git", "remote", "get-url", "origin"], repo, None).strip()
    except CollectionError:
        return None
    match = GITHUB_REMOTE.search(url)
    return f"{match.group(1)}/{match.group(2)}" if match else None


def configured_email(run: Runner, folder: Path) -> str | None:
    try:
        return run(["git", "config", "user.email"], folder, None).strip() or None
    except CollectionError:
        return None


def find_repos(root: Path, exclude: frozenset[str] = frozenset(), depth: int = 2) -> list[Path]:
    """Git repositories under `root`, down to `depth` levels; a repository is never searched for nested ones."""
    if (root / ".git").exists():
        return [root]
    found: list[Path] = []
    for child in sorted(p for p in root.iterdir() if p.is_dir()):
        name = child.name.lower()
        if child.name.startswith(".") or name in SKIP_DIRECTORIES or child.name in exclude:
            continue
        if (child / ".git").exists():
            found.append(child)
        elif depth > 1:
            found += find_repos(child, exclude, depth - 1)
    return found
