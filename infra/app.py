from __future__ import annotations

import json
import os
from pathlib import Path

from aws_cdk import App, Environment

from stack import ResumeEvidenceStack

app = App()
model_id = app.node.try_get_context("bedrockModelId") or "openai.gpt-oss-120b-1:0"
extra_fields = app.node.try_get_context("bedrockExtraFields") or {"reasoning_effort": "low"}
reviewer_model_id = app.node.try_get_context("bedrockReviewerModelId") or None
judge_model_id = app.node.try_get_context("bedrockJudgeModelId") or None
routed = app.node.try_get_context("bedrockRoutedRegions") or ""
if isinstance(routed, str):
    routed = [region.strip() for region in routed.split(",") if region.strip()]
if not routed and any(configured.startswith("us.") for configured in (model_id, reviewer_model_id or "", judge_model_id or "")):
    routed = ["us-east-1", "us-east-2", "us-west-2"]
allowed_origin = app.node.try_get_context("allowedOrigin") or "http://localhost:5173"
account = os.environ.get("CDK_DEFAULT_ACCOUNT")
region = os.environ.get("CDK_DEFAULT_REGION", "us-east-1")
build_path = Path(__file__).parent / "build"
asset_pointer = build_path / "lambda-asset.json"
if not asset_pointer.is_file():
    raise ValueError("Build the Lambda asset first with `uv run python scripts/package_lambda.py`")
asset_name = json.loads(asset_pointer.read_text(encoding="utf-8"))["directory"]
if not isinstance(asset_name, str) or not asset_name.startswith("lambda-") or Path(asset_name).name != asset_name:
    raise ValueError("Invalid generated Lambda asset path")

ResumeEvidenceStack(
    app,
    "ResumeEvidenceStack",
    model_id=model_id,
    extra_fields=extra_fields,
    reviewer_model_id=reviewer_model_id,
    judge_model_id=judge_model_id,
    routed_regions=routed,
    step_functions=str(app.node.try_get_context("stepFunctions")).lower() == "true",
    allowed_origin=allowed_origin,
    lambda_asset_path=build_path / asset_name,
    env=Environment(account=account, region=region),
)

app.synth()
