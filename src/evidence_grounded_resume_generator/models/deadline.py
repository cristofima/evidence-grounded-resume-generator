"""A time budget for a run, so a job that cannot finish ends with a clear reason instead of being killed."""

from __future__ import annotations

from typing import Any, Callable

from .base import ModelProvider, ModelResponse, ProviderError

# Enough for the slowest call to end (the Bedrock read timeout is 180 s) and for the result to be saved.
DEFAULT_MARGIN_MS = 200_000


class TimeLimitError(ProviderError):
    """The run is out of time; no further model call is started."""


class Deadline:
    """Shared by every provider of one run, including the reviewer, and by its parallel branches."""

    def __init__(self, remaining_ms: Callable[[], float], margin_ms: float = DEFAULT_MARGIN_MS) -> None:
        self._remaining_ms, self._margin_ms = remaining_ms, margin_ms
        self.exceeded = False

    def check(self) -> None:
        if self._remaining_ms() < self._margin_ms:
            self.exceeded = True
            raise TimeLimitError("the run ran out of time before it could finish")

    def wrap(self, provider: ModelProvider) -> ModelProvider:
        return _DeadlineProvider(provider, self)


class _DeadlineProvider:
    def __init__(self, inner: ModelProvider, deadline: Deadline) -> None:
        self._inner, self._deadline = inner, deadline
        self.model_id = inner.model_id

    def invoke(self, *, stage: str, system: str, user: str, schema: dict[str, Any] | None = None,
               max_tokens: int = 4000, temperature: float = 0.0) -> ModelResponse:
        self._deadline.check()
        return self._inner.invoke(stage=stage, system=system, user=user, schema=schema,
                                  max_tokens=max_tokens, temperature=temperature)
