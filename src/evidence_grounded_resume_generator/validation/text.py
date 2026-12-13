"""Small text helpers shared by the validator and the offline provider."""

from __future__ import annotations

import re


def figures(text: str) -> set[str]:
    """Numbers in a text; a bullet may only contain figures its evidence also contains.

    Same rule as cv-architect's scripts/validate_workflows.py: no figure without a source.
    """
    return {value.rstrip(".,") for value in re.findall(r"\d[\d,.]*", text)}


def first_word(text: str) -> str:
    match = re.match(r"\s*([A-Za-z]+)", text)
    return match.group(1).lower() if match else ""
