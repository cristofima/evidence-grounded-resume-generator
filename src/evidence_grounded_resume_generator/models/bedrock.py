"""Amazon Bedrock provider (Converse API). The shared contract is in base.py, the offline stand-in in simulated.py."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from ..contracts.schemas import strict_schema
from .base import ModelResponse, ProviderError


def default_structured_mode(model_id: str) -> str:
    """Native structured output corrupts gpt-oss JSON (observed live), so those models get the prompt mode."""
    return "prompt" if "gpt-oss" in model_id else "schema"


class BedrockProvider:
    """Amazon Bedrock Converse API.

    structured="auto" (default): "prompt" for gpt-oss models, otherwise "schema".
    structured="schema": native structured outputs (outputConfig.textFormat), needs boto3 >= 1.44.
    structured="tool": forced tool call; fails on models that only allow tool_choice auto/none (Claude 5.5).
    structured="prompt": schema in the prompt, parsed afterwards.
    extra_fields go to additionalModelRequestFields, e.g. {"thinking": {"type": "disabled"}} for Claude or
    {"reasoning_effort": "low"} for gpt-oss.
    """

    def __init__(self, model_id: str, region: str = "us-east-1", *, structured: str = "auto",
                 effort: str | None = None, extra_fields: dict[str, Any] | None = None,
                 client: Any = None) -> None:
        if structured not in ("auto", "schema", "tool", "prompt"):
            raise ValueError("structured must be 'auto', 'schema', 'tool' or 'prompt'")
        if structured == "auto":
            structured = default_structured_mode(model_id)
        self.model_id, self.region, self.structured = model_id, region, structured
        self.effort, self.extra_fields = effort, extra_fields
        self._send_temperature = True
        if client is None:
            import boto3
            from botocore.config import Config
            # The first request with a new schema can spend about 90 s compiling its grammar.
            client = boto3.client("bedrock-runtime", region_name=region,
                                  config=Config(retries={"max_attempts": 4, "mode": "standard"}, read_timeout=180))
        self._client = client

    def invoke(self, *, stage: str, system: str, user: str, schema: dict[str, Any] | None = None,
               max_tokens: int = 4000, temperature: float = 0.0) -> ModelResponse:
        request: dict[str, Any] = {
            "modelId": self.model_id,
            "system": [{"text": system}],
            "inferenceConfig": {"maxTokens": max_tokens},
        }
        if self._send_temperature:
            request["inferenceConfig"]["temperature"] = temperature
        output_config: dict[str, Any] = {}
        if self.effort:
            output_config["effort"] = self.effort
        if schema and self.structured == "schema":
            output_config["textFormat"] = {"type": "json_schema", "structure": {"jsonSchema": {
                "schema": json.dumps(strict_schema(schema)), "name": re.sub(r"[^A-Za-z0-9_-]", "_", stage),
                "description": "Resume content grounded in the supplied evidence."}}}
        elif schema and self.structured == "tool":
            request["toolConfig"] = {
                "tools": [{"toolSpec": {"name": "emit_result", "description": "Return the structured result.",
                                        "inputSchema": {"json": schema}}}],
                "toolChoice": {"tool": {"name": "emit_result"}},
            }
        elif schema:
            user += f"\n\nReturn only JSON matching this schema:\n{json.dumps(schema)}"
        if output_config:
            request["outputConfig"] = output_config
        if self.extra_fields:
            request["additionalModelRequestFields"] = self.extra_fields
        request["messages"] = [{"role": "user", "content": [{"text": user}]}]

        started = time.perf_counter()
        try:
            try:
                response = self._client.converse(**request)
            except Exception as error:
                # Some models (Amazon Ergo) reject the temperature field; retry once without it and remember.
                code = getattr(error, "response", {}).get("Error", {}).get("Code", "")
                if code == "ValidationException" and "temperature" in str(error).lower() and self._send_temperature:
                    self._send_temperature = False
                    request["inferenceConfig"] = {"maxTokens": max_tokens}
                    response = self._client.converse(**request)
                else:
                    raise
        except Exception as error:  # botocore ClientError and friends; never log the prompt
            code = getattr(error, "response", {}).get("Error", {}).get("Code", type(error).__name__)
            raise ProviderError(f"Bedrock call failed in stage '{stage}': {code}") from error
        elapsed = (time.perf_counter() - started) * 1000

        text = ""
        for part in response["output"]["message"]["content"]:
            if "toolUse" in part:
                text = json.dumps(part["toolUse"]["input"])
                break
            text += part.get("text", "")
        usage = response.get("usage", {})
        return ModelResponse(text, usage.get("inputTokens", 0), usage.get("outputTokens", 0),
                             response.get("metrics", {}).get("latencyMs", elapsed), response.get("stopReason", ""))
