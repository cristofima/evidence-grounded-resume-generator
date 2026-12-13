"""What both architectures share around a model call: tolerant JSON parsing, the stage-schema check, and a meter
that records every invocation so strategies can be compared on tokens, latency and retries."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft202012Validator

from .base import ModelProvider, StructuredOutputError

MAX_RETRY_TOKENS = 32000  # a retry after a cut-off reply gets a larger budget, up to this


@dataclass
class CallRecord:
    stage: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    retry: bool = False


def parse_json(text: str) -> dict[str, Any]:
    """Tolerate code fences and surrounding prose; reject anything that is not a JSON object."""
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object")
    value = json.loads(cleaned[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("not an object")
    return _normalize(value)


_TRANSLATION = str.maketrans({"\u2010": "-", "\u2011": "-", "\u00a0": " ", "\u202f": " "})


def _normalize(value: Any) -> Any:
    """Map look-alike hyphens and spaces some models emit to ASCII; en and em dashes stay so the validator sees them."""
    if isinstance(value, str):
        return value.translate(_TRANSLATION)
    if isinstance(value, list):
        return [_normalize(item) for item in value]
    if isinstance(value, dict):
        return {key: _normalize(item) for key, item in value.items()}
    return value


def _schema_mismatch(reply: dict[str, Any], schema: dict[str, Any] | None) -> str | None:
    """First schema error as 'path: message', or None when the reply fits (or there is no schema)."""
    error = next(iter(Draft202012Validator(schema).iter_errors(reply)), None) if schema else None
    return None if error is None else f"{'/'.join(map(str, error.path)) or 'root'}: {error.message[:120]}"


@dataclass
class Meter:
    """Records every model invocation so strategies can be compared on tokens, latency and retries."""

    calls: list[CallRecord] = field(default_factory=list)

    def call(self, provider: ModelProvider, stage: str, system: str, user: str,
             schema: dict[str, Any] | None, max_tokens: int = 4000,
             enforce_schema: bool = False) -> dict[str, Any]:
        """One call plus at most one corrective retry when the reply is not JSON, or (with enforce_schema) not
        valid against `schema`. Stages whose reply the final gate already validates leave enforce_schema off."""
        truncated, failure = False, ""
        for attempt in range(2):
            response = provider.invoke(stage=stage, system=system, user=user, schema=schema, max_tokens=max_tokens)
            self.calls.append(CallRecord(stage, response.input_tokens, response.output_tokens,
                                         response.latency_ms, retry=attempt > 0))
            truncated = response.stop_reason == "max_tokens"
            if truncated:
                max_tokens = min(max_tokens * 2, MAX_RETRY_TOKENS)
            try:
                reply = parse_json(response.text)
            except ValueError:
                failure = "returned invalid JSON"
                user += "\n\nYour previous reply was not valid JSON. Return only the JSON object."
                continue
            mismatch = _schema_mismatch(reply, schema) if enforce_schema else None
            if mismatch is None:
                return reply
            failure = "returned JSON that does not match its schema"
            user += f"\n\nYour previous reply did not match the required schema ({mismatch}). Return only the corrected JSON object."
        why = "was cut off at max_tokens (reasoning tokens count against it)" if truncated else f"{failure} twice"
        raise StructuredOutputError(f"stage '{stage}' {why}")

    @property
    def invocations(self) -> int:
        return len(self.calls)

    @property
    def retries(self) -> int:
        return sum(call.retry for call in self.calls)

    @property
    def input_tokens(self) -> int:
        return sum(call.input_tokens for call in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(call.output_tokens for call in self.calls)

    def latency_by_stage(self) -> dict[str, float]:
        totals: dict[str, float] = defaultdict(float)
        for call in self.calls:
            totals[call.stage] += call.latency_ms
        return dict(totals)
