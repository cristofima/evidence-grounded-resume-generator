from __future__ import annotations

import json
from typing import Any

import pytest
from aws_cdk import App, assertions

from infra.stack import ResumeEvidenceStack


def _synth(tmp_path_factory: pytest.TempPathFactory, **settings: Any) -> dict[str, Any]:
    tmp_path = tmp_path_factory.mktemp("cdk-stack")
    asset_path = tmp_path / "lambda"
    asset_path.mkdir()
    app = App(outdir=str(tmp_path / "cdk.out"))
    stack = ResumeEvidenceStack(
        app,
        "TestResumeEvidenceStack",
        **{"model_id": "openai.gpt-oss-120b-1:0", **settings},
        extra_fields={"reasoning_effort": "low"},
        allowed_origin="https://app.example.invalid",
        lambda_asset_path=asset_path,
    )
    return assertions.Template.from_stack(stack).to_json()


def _bedrock_statements(template: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        statement
        for resource in template["Resources"].values()
        if resource["Type"] == "AWS::IAM::Policy"
        for statement in resource["Properties"]["PolicyDocument"]["Statement"]
        if "bedrock:InvokeModel" in statement.get("Action", [])
    ]


@pytest.fixture(scope="module")
def stack_template(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return _synth(tmp_path_factory)


def test_stack_requires_iam_api_methods_and_ephemeral_private_storage(
    stack_template: dict[str, Any],
) -> None:
    resources = stack_template["Resources"]
    methods = [
        resource["Properties"]
        for resource in resources.values()
        if resource["Type"] == "AWS::ApiGateway::Method"
    ]
    assert [method["HttpMethod"] for method in methods].count("GET") == 2
    assert [method["HttpMethod"] for method in methods].count("POST") == 3
    assert [method["HttpMethod"] for method in methods].count("OPTIONS") == 8
    assert all(
        method["AuthorizationType"] == "AWS_IAM"
        for method in methods
        if method["HttpMethod"] in {"GET", "POST"}
    )

    bucket = next(resource for resource in resources.values() if resource["Type"] == "AWS::S3::Bucket")
    bucket_properties = bucket["Properties"]
    assert bucket_properties["PublicAccessBlockConfiguration"] == {
        "BlockPublicAcls": True,
        "BlockPublicPolicy": True,
        "IgnorePublicAcls": True,
        "RestrictPublicBuckets": True,
    }
    assert bucket_properties["BucketEncryption"]["ServerSideEncryptionConfiguration"][0][
        "ServerSideEncryptionByDefault"
    ]["SSEAlgorithm"] == "AES256"
    assert bucket_properties["CorsConfiguration"]["CorsRules"][0]["AllowedMethods"] == ["GET", "POST"]

    table = next(resource for resource in resources.values() if resource["Type"] == "AWS::DynamoDB::Table")
    assert table["Properties"]["TimeToLiveSpecification"] == {
        "AttributeName": "expiresAt",
        "Enabled": True,
    }


def test_bedrock_invoke_permission_is_scoped_to_the_configured_model(
    stack_template: dict[str, Any],
) -> None:
    bedrock = _bedrock_statements(stack_template)

    assert len(bedrock) == 1
    assert "foundation-model/openai.gpt-oss-120b-1:0" in json.dumps(bedrock[0]["Resource"])


def test_inference_profile_permission_is_the_profile_and_the_models_it_routes_to(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    template = _synth(
        tmp_path_factory,
        model_id="us.anthropic.claude-sonnet-4-6",
        reviewer_model_id="us.anthropic.claude-haiku-4-5-20251001-v1:0",
        routed_regions=["us-east-1", "us-east-2", "us-west-2"],
    )
    statements = _bedrock_statements(template)

    assert len(statements) == 4  # a profile statement and a routed-model statement for each of the two profiles
    assert all(statement["Action"] == "bedrock:InvokeModel" for statement in statements)
    text = json.dumps(statements)
    assert '"Resource": "*"' not in text and "foundation-model/*" not in text
    profile, models = statements[0], statements[1]
    assert "inference-profile/us.anthropic.claude-sonnet-4-6" in json.dumps(profile["Resource"])
    assert "Condition" not in profile
    routed = [json.dumps(arn) for arn in models["Resource"]]
    assert len(routed) == 3 and all("foundation-model/anthropic.claude-sonnet-4-6" in arn for arn in routed)
    assert [region in arn for region, arn in zip(["us-east-1", "us-east-2", "us-west-2"], routed)] == [True] * 3
    assert "inference-profile/us.anthropic.claude-sonnet-4-6" in json.dumps(
        models["Condition"]["StringLike"]["bedrock:InferenceProfileArn"])
    assert "foundation-model/anthropic.claude-haiku-4-5-20251001-v1:0" in json.dumps(statements[3]["Resource"])
    for handler in ("process_upload_handler", "api_handler"):  # the API checks it before it accepts `reviewer: true`
        variables = next(
            resource["Properties"]["Environment"]["Variables"]
            for resource in template["Resources"].values()
            if resource["Type"] == "AWS::Lambda::Function" and resource["Properties"]["Handler"].endswith(handler)
        )
        assert variables["BEDROCK_REVIEWER_MODEL_ID"] == "us.anthropic.claude-haiku-4-5-20251001-v1:0"


@pytest.mark.parametrize("step_functions", [False, True])
def test_judge_is_invoked_only_by_workers_and_has_an_iam_export_status_route(
    tmp_path_factory: pytest.TempPathFactory, step_functions: bool,
) -> None:
    model = "us.anthropic.claude-sonnet-4-6"
    template = _synth(tmp_path_factory, judge_model_id=model, step_functions=step_functions,
                      routed_regions=["us-east-1", "us-east-2", "us-west-2"])
    resources = template["Resources"]
    policies = [entry["Properties"] for entry in resources.values() if entry["Type"] == "AWS::IAM::Policy"]
    judge_roles = [json.dumps(policy["Roles"]) for policy in policies
                   if f"inference-profile/{model}" in json.dumps(policy["PolicyDocument"])]
    assert len(judge_roles) == (2 if step_functions else 1)
    assert all("UploadProcessor" in role or "WorkflowSteps" in role for role in judge_roles)
    validation_resource = next(name for name, entry in resources.items()
                               if entry["Type"] == "AWS::ApiGateway::Resource"
                               and entry["Properties"]["PathPart"] == "{validationId}")
    assert any(entry["Type"] == "AWS::ApiGateway::Method"
               and entry["Properties"]["ResourceId"] == {"Ref": validation_resource}
               and entry["Properties"]["HttpMethod"] == "GET"
               and entry["Properties"]["AuthorizationType"] == "AWS_IAM" for entry in resources.values())


def test_global_profile_adds_the_regionless_model_arn_and_a_regional_profile_needs_its_regions(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    statements = _bedrock_statements(_synth(tmp_path_factory, model_id="global.anthropic.claude-sonnet-4-6"))

    assert len(statements) == 2
    assert any("bedrock:::foundation-model/anthropic.claude-sonnet-4-6" in json.dumps(arn)
               for arn in [statements[1]["Resource"]])
    with pytest.raises(ValueError, match="routes to"):
        _synth(tmp_path_factory, model_id="us.anthropic.claude-sonnet-4-6")


def test_ledger_table_expires_items_and_only_the_two_ledger_functions_can_use_it(
    stack_template: dict[str, Any],
) -> None:
    resources = stack_template["Resources"]
    ledgers = [name for name, resource in resources.items() if resource["Type"] == "AWS::DynamoDB::GlobalTable"]
    assert len(ledgers) == 1
    table = resources[ledgers[0]]["Properties"]
    assert table["KeySchema"] == [
        {"AttributeName": "ledgerId", "KeyType": "HASH"},
        {"AttributeName": "item", "KeyType": "RANGE"},
    ]
    assert table["TimeToLiveSpecification"] == {"AttributeName": "expiresAt", "Enabled": True}
    assert table["BillingMode"] == "PAY_PER_REQUEST"

    granted = [
        statement
        for resource in resources.values()
        if resource["Type"] == "AWS::IAM::Policy"
        for statement in resource["Properties"]["PolicyDocument"]["Statement"]
        if ledgers[0] in json.dumps(statement["Resource"])
    ]
    assert len(granted) == 2  # the API Lambda that answers questions and the processor that learns them
    for statement in granted:
        assert sorted(statement["Action"]) == [
            "dynamodb:BatchWriteItem", "dynamodb:GetItem", "dynamodb:PutItem", "dynamodb:Query"]
    functions = {
        resource["Properties"]["Handler"].rsplit(".", 1)[1]: resource["Properties"]["Environment"]["Variables"]
        for resource in resources.values()
        if resource["Type"] == "AWS::Lambda::Function" and "Handler" in resource["Properties"]
        and "Environment" in resource["Properties"]
    }
    assert {name for name, variables in functions.items() if "LEDGER_TABLE_NAME" in variables} == {
        "api_handler", "process_upload_handler"}


def test_ledger_routes_are_iam_authorized_and_the_api_lambda_gets_no_bedrock_access(
    stack_template: dict[str, Any],
) -> None:
    resources = stack_template["Resources"]
    paths = {name: resource["Properties"]["PathPart"] for name, resource in resources.items()
             if resource["Type"] == "AWS::ApiGateway::Resource"}
    assert {"ledgers", "{ledgerId}", "questions", "answers"} <= set(paths.values())
    assert all(method["Properties"]["AuthorizationType"] == "AWS_IAM"
               for method in resources.values()
               if method["Type"] == "AWS::ApiGateway::Method" and method["Properties"]["HttpMethod"] != "OPTIONS")
    assert not any("bedrock" in json.dumps(statement)
                   for resource in resources.values() if resource["Type"] == "AWS::IAM::Policy"
                   and "JobApi" in json.dumps(resource["Properties"]["Roles"])
                   for statement in resource["Properties"]["PolicyDocument"]["Statement"])
