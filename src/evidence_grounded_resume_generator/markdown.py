"""Markdown export of an accepted result. Evidence IDs stay in the review UI, never in the exported CV."""

from __future__ import annotations

from typing import Any


def to_markdown(output: dict[str, Any]) -> str:
    experience = output["experience"]
    lines: list[str] = []
    if output["professionalSummary"]:
        lines += ["## Professional Summary", "", output["professionalSummary"], ""]
    if output["skills"]:
        lines += ["## Technical Skills", ""]
        lines += [f"- **{group['category']}:** {', '.join(item['name'] for item in group['items'])}"
                  for group in output["skills"]]
        lines.append("")
    lines += ["## Professional Experience", "",
              f"### {experience['role']}, {experience['company']}",
              f"{experience['startDate']} to {experience['endDate']}", ""]
    lines += [f"- {bullet['text']}" for bullet in experience["bullets"]]
    return "\n".join(lines) + "\n"
