"""The `run` block of a result or review file: what produced it, so results are comparable and traceable.

It holds settings only. It never records an AWS account ID, a profile name or credentials.
"""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..generation.prompts import PROMPT_VERSION

COMPARABLE_KEYS = ("modelId", "region", "structured", "effort", "extraFields", "promptVersion", "gitCommit",
                   "gitDirty", "pricing", "judgeModel")
CODE_DIR = Path(__file__).resolve().parent


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, timeout=10, cwd=CODE_DIR)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def git_commit() -> str | None:
    return (_git("rev-parse", "HEAD") or "").strip() or None


def git_dirty() -> bool | None:
    """True when tracked or untracked code differs from the commit, so the commit alone does not identify it."""
    status = _git("status", "--porcelain", "--", str(CODE_DIR.parent.parent))
    return None if status is None else bool(status.strip())


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_run_info(model_id: str, region: str | None, structured: str | None, effort: str | None,
                   extra_fields: dict[str, Any] | None, price: tuple[float, float], price_date: str | None,
                   price_source: str | None, started: str, ended: str) -> dict[str, Any]:
    """`price` is USD per 1K input and output tokens; a non-zero price needs its date and source."""
    priced = any(price)
    if priced and not (price_date and price_source):
        raise ValueError("--price-date and --price-source are required when a price is given")
    return {
        "modelId": model_id, "region": region, "structured": structured, "effort": effort,
        "extraFields": extra_fields or {}, "promptVersion": PROMPT_VERSION, "gitCommit": git_commit(),
        "gitDirty": git_dirty(),
        "startedAt": started, "endedAt": ended,
        "pricing": {"inputPer1kUsd": price[0], "outputPer1kUsd": price[1], "date": price_date,
                    "source": price_source} if priced else None,
    }


def merge_run_info(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge the blocks of result files that may be compared; refuse when any setting differs."""
    first = blocks[0]
    for block in blocks[1:]:
        differing = [key for key in COMPARABLE_KEYS if block.get(key) != first.get(key)]
        if differing:
            raise ValueError("result files were made with different settings: " + ", ".join(differing))
    return {**first, "startedAt": min(b["startedAt"] for b in blocks), "endedAt": max(b["endedAt"] for b in blocks)}
