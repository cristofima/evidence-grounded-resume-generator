"""The provider contract every model backend implements, plus the errors a call can raise."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class ProviderError(RuntimeError):
    """A model call failed in a way a retry inside the pipeline cannot fix."""


class StructuredOutputError(ProviderError):
    """The model did not return parseable JSON, even after one corrective retry."""


@dataclass
class ModelResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    stop_reason: str = ""


class ModelProvider(Protocol):
    model_id: str

    def invoke(self, *, stage: str, system: str, user: str, schema: dict[str, Any] | None = None,
               max_tokens: int = 4000, temperature: float = 0.0) -> ModelResponse: ...
