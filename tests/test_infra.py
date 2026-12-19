from __future__ import annotations

import json
from typing import Any

import pytest
from aws_cdk import App, assertions

from infra.stack import ResumeEvidenceStack


@pytest.fixture(scope="module")
def stack_template(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    tmp_path = tmp_path_factory.mktemp("cdk-stack")
    asset_path = tmp_path / "lambda"
    asset_path.mkdir()
    app = App(outdir=str(tmp_path / "cdk.out"))
    stack = ResumeEvidenceStack(
        app,
        "TestResumeEvidenceStack",
        model_id="openai.gpt-oss-120b-1:0",
        extra_fields={"reasoning_effort": "low"},
        allowed_origin="https://app.example.invalid",
        lambda_asset_path=asset_path,
    )
    return assertions.Template.from_stack(stack).to_json()


def test_stack_requires_iam_api_methods_and_ephemeral_private_storage(
    stack_template: dict[str, Any],
) -> None:
    resources = stack_template["Resources"]
    methods = [
        resource["Properties"]
        for resource in resources.values()
        if resource["Type"] == "AWS::ApiGateway::Method"
    ]
    assert [method["HttpMethod"] for method in methods].count("GET") == 1
    assert [method["HttpMethod"] for method in methods].count("POST") == 2
    assert [method["HttpMethod"] for method in methods].count("OPTIONS") == 4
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
    resources = stack_template["Resources"]
    statements = [
        statement
        for resource in resources.values()
        if resource["Type"] == "AWS::IAM::Policy"
        for statement in resource["Properties"]["PolicyDocument"]["Statement"]
    ]
    bedrock = [
        statement
        for statement in statements
        if "bedrock:InvokeModel" in statement.get("Action", [])
    ]

    assert len(bedrock) == 1
    assert "foundation-model/openai.gpt-oss-120b-1:0" in json.dumps(bedrock[0]["Resource"])


def test_ledger_table_expires_items_and_only_the_processor_can_use_it(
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
    assert len(granted) == 1
    assert sorted(granted[0]["Action"]) == [
        "dynamodb:BatchWriteItem", "dynamodb:GetItem", "dynamodb:PutItem", "dynamodb:Query"]
    processor = next(
        resource["Properties"]
        for resource in resources.values()
        if resource["Type"] == "AWS::Lambda::Function"
        and resource["Properties"]["Handler"].endswith("process_upload_handler")
    )
    assert "LEDGER_TABLE_NAME" in processor["Environment"]["Variables"]
