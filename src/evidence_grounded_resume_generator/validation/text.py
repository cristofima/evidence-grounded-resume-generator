"""Small text helpers shared by the validator and the offline provider."""

from __future__ import annotations

import re


def first_word(text: str) -> str:
    match = re.match(r"\s*([A-Za-z]+)", text)
    return match.group(1).lower() if match else ""
