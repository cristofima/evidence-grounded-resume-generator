from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from aws_cdk import (
    Aws,
    CfnOutput,
    Duration,
    Fn,
    RemovalPolicy,
    Stack,
)
from aws_cdk import (
    aws_apigateway as apigateway,
    aws_dynamodb as dynamodb,
    aws_events as events,
    aws_events_targets as targets,
    aws_iam as iam,
    aws_lambda as lambda_,
    aws_logs as logs,
    aws_s3 as s3,
    aws_s3_notifications as s3_notifications,
    aws_stepfunctions as sfn,
    aws_stepfunctions_tasks as tasks,
)
from constructs import Construct

PROFILE_GEOS = ("us", "eu", "apac", "global")  # first segment of a cross-Region inference profile ID


def _geo(model_id: str) -> str | None:
    geo, _, rest = model_id.partition(".")
    return geo if geo in PROFILE_GEOS and rest else None


def bedrock_invoke_statements(model_id: str, routed_regions: Sequence[str]) -> list[iam.PolicyStatement]:
    """Least-privilege `InvokeModel` for one model or one cross-Region inference profile.

    A profile needs its own ARN and, only when called through it, the foundation model in every Region it routes to.
    """
    arn = Fn.join("", ["arn:", Aws.PARTITION, ":bedrock:"])
    geo = _geo(model_id)
    if geo is None:
        return [iam.PolicyStatement(
            actions=["bedrock:InvokeModel"],
            resources=[Fn.join("", [arn, Aws.REGION, "::foundation-model/", model_id])])]
    base = model_id.partition(".")[2]
    profile = Fn.join("", [arn, Aws.REGION, ":", Aws.ACCOUNT_ID, ":inference-profile/", model_id])
    regions = [Aws.REGION, ""] if geo == "global" else list(routed_regions)  # "" is the Regionless global ARN
    return [
        iam.PolicyStatement(actions=["bedrock:InvokeModel"], resources=[profile]),
        iam.PolicyStatement(
            actions=["bedrock:InvokeModel"],
            resources=[Fn.join("", [arn, region, "::foundation-model/", base]) for region in regions],
            conditions={"StringLike": {"bedrock:InferenceProfileArn": profile}}),
    ]


class ResumeEvidenceStack(Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        model_id: str,
        extra_fields: dict[str, Any],
        allowed_origin: str,
        lambda_asset_path: Path,
        reviewer_model_id: str | None = None,
        judge_model_id: str | None = None,
        routed_regions: Sequence[str] = (),
        step_functions: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        for configured in (model_id, reviewer_model_id, judge_model_id):
            if configured and _geo(configured) not in (None, "global") and not routed_regions:
                raise ValueError("An inference profile needs the Regions it routes to (bedrockRoutedRegions)")
        if not lambda_asset_path.is_dir():
            raise ValueError("Build the Lambda asset first with `uv run python scripts/package_lambda.py`")

        jobs = dynamodb.Table(
            self,
            "Jobs",
            partition_key=dynamodb.Attribute(name="jobId", type=dynamodb.AttributeType.STRING),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            encryption=dynamodb.TableEncryption.AWS_MANAGED,
            time_to_live_attribute="expiresAt",
            removal_policy=RemovalPolicy.DESTROY,
        )
        # TableV2 is AWS's recommendation for new tables; the jobs table above predates this one.
        ledgers = dynamodb.TableV2(
            self,
            "Ledgers",
            partition_key=dynamodb.Attribute(name="ledgerId", type=dynamodb.AttributeType.STRING),
            sort_key=dynamodb.Attribute(name="item", type=dynamodb.AttributeType.STRING),
            billing=dynamodb.Billing.on_demand(),
            encryption=dynamodb.TableEncryptionV2.aws_managed_key(),
            time_to_live_attribute="expiresAt",
            removal_policy=RemovalPolicy.DESTROY,
        )
        uploads = s3.Bucket(
            self,
            "Uploads",
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
            enforce_ssl=True,
            cors=[
                s3.CorsRule(
                    allowed_methods=[s3.HttpMethods.GET, s3.HttpMethods.POST],
                    allowed_origins=[allowed_origin],
                    allowed_headers=["*"],
                    max_age=300,
                )
            ],
            lifecycle_rules=[
                s3.LifecycleRule(prefix="uploads/", expiration=Duration.days(7)),
                s3.LifecycleRule(prefix="results/", expiration=Duration.days(7)),
                s3.LifecycleRule(prefix="runs/", expiration=Duration.days(7)),
                s3.LifecycleRule(prefix="export-checks/", expiration=Duration.days(7)),
                s3.LifecycleRule(abort_incomplete_multipart_upload_after=Duration.days(1)),
            ],
            auto_delete_objects=True,
            removal_policy=RemovalPolicy.DESTROY,
        )

        api_log = logs.LogGroup(
            self,
            "ApiAccessLogs",
            retention=logs.RetentionDays.ONE_WEEK,
            removal_policy=RemovalPolicy.DESTROY,
        )
        reviewer_environment = {"BEDROCK_REVIEWER_MODEL_ID": reviewer_model_id} if reviewer_model_id else {}
        judge_environment = {"BEDROCK_JUDGE_MODEL_ID": judge_model_id} if judge_model_id else {}
        api_function = lambda_.Function(
            self,
            "JobApi",
            runtime=lambda_.Runtime.PYTHON_3_11,
            handler="evidence_grounded_resume_generator.serverless.handlers.api_handler",
            code=lambda_.Code.from_asset(str(lambda_asset_path)),
            timeout=Duration.seconds(15),
            memory_size=512,
            environment={
                "JOBS_TABLE_NAME": jobs.table_name,
                "LEDGER_TABLE_NAME": ledgers.table_name,
                "UPLOAD_BUCKET": uploads.bucket_name,
                **reviewer_environment,  # the API refuses `reviewer: true` when no reviewer is configured
                **judge_environment,
            },
            log_group=logs.LogGroup(
                self,
                "JobApiLogs",
                retention=logs.RetentionDays.ONE_WEEK,
                removal_policy=RemovalPolicy.DESTROY,
            ),
        )
        processor = lambda_.Function(
            self,
            "UploadProcessor",
            runtime=lambda_.Runtime.PYTHON_3_11,
            handler="evidence_grounded_resume_generator.serverless.handlers.process_upload_handler",
            code=lambda_.Code.from_asset(str(lambda_asset_path)),
            timeout=Duration.minutes(15),
            memory_size=1024,
            reserved_concurrent_executions=2,
            environment={
                "JOBS_TABLE_NAME": jobs.table_name,
                "LEDGER_TABLE_NAME": ledgers.table_name,
                "UPLOAD_BUCKET": uploads.bucket_name,
                "BEDROCK_MODEL_ID": model_id,
                "BEDROCK_EXTRA_FIELDS": json.dumps(extra_fields),
                **reviewer_environment,
                **judge_environment,
            },
            max_event_age=Duration.hours(1),
            retry_attempts=2,
            log_group=logs.LogGroup(
                self,
                "ProcessorLogs",
                retention=logs.RetentionDays.ONE_WEEK,
                removal_policy=RemovalPolicy.DESTROY,
            ),
        )

        api_function.add_to_role_policy(
            iam.PolicyStatement(
                actions=["dynamodb:GetItem", "dynamodb:PutItem"],
                resources=[jobs.table_arn],
            )
        )
        api_function.add_to_role_policy(
            iam.PolicyStatement(
                actions=["s3:PutObject", "s3:GetObject"],
                resources=[uploads.arn_for_objects("uploads/*"), uploads.arn_for_objects("results/*")],
            )
        )
        processor.add_to_role_policy(
            iam.PolicyStatement(
                actions=["dynamodb:GetItem", "dynamodb:UpdateItem"],
                resources=[jobs.table_arn],
            )
        )
        for ledger_user in (api_function, processor):  # the API answers questions, the processor learns them
            ledger_user.add_to_role_policy(
                iam.PolicyStatement(
                    actions=["dynamodb:GetItem", "dynamodb:Query", "dynamodb:PutItem", "dynamodb:BatchWriteItem"],
                    resources=[ledgers.table_arn],
                )
            )
        processor.add_to_role_policy(
            iam.PolicyStatement(
                actions=["s3:GetObject"],
                resources=[uploads.arn_for_objects("uploads/*"), uploads.arn_for_objects("results/*")],
            )
        )
        processor.add_to_role_policy(
            iam.PolicyStatement(
                actions=["s3:PutObject"],
                resources=[uploads.arn_for_objects("results/*")],
            )
        )
        for invoked in dict.fromkeys(filter(None, (model_id, reviewer_model_id, judge_model_id))):
            for statement in bedrock_invoke_statements(invoked, routed_regions):
                processor.add_to_role_policy(statement)
        uploads.add_event_notification(
            s3.EventType.OBJECT_CREATED,
            s3_notifications.LambdaDestination(processor),
            s3.NotificationKeyFilter(prefix="uploads/", suffix="/activity.json"),
        )
        if judge_model_id:
            edit_objects = uploads.arn_for_objects("export-checks/*/edit.json")
            validation_objects = uploads.arn_for_objects("export-checks/*/result.json")
            for function, reads, writes in ((api_function, [edit_objects, validation_objects], edit_objects),
                                             (processor, [edit_objects], validation_objects)):
                function.add_to_role_policy(iam.PolicyStatement(
                    actions=["s3:GetObject"], resources=reads))
                function.add_to_role_policy(iam.PolicyStatement(actions=["s3:PutObject"], resources=[writes]))
            api_function.add_to_role_policy(iam.PolicyStatement(
                actions=["s3:ListBucket"], resources=[uploads.bucket_arn],
                conditions={"StringLike": {"s3:prefix": ["export-checks/*"]}}))
            processor.add_to_role_policy(iam.PolicyStatement(
                actions=["s3:ListBucket"], resources=[uploads.bucket_arn],
                conditions={"StringLike": {"s3:prefix": ["uploads/*", "results/*"]}}))
            processor.add_to_role_policy(iam.PolicyStatement(actions=["dynamodb:PutItem"], resources=[jobs.table_arn],
                conditions={"ForAllValues:StringLike": {"dynamodb:LeadingKeys": ["export#*"]}}))
            uploads.add_event_notification(
                s3.EventType.OBJECT_CREATED, s3_notifications.LambdaDestination(processor),
                s3.NotificationKeyFilter(prefix="export-checks/", suffix="/edit.json"))
        if step_functions:
            self._workflow_state_machine(
                jobs=jobs, uploads=uploads, processor=processor, model_id=model_id, extra_fields=extra_fields,
                reviewer_model_id=reviewer_model_id, judge_model_id=judge_model_id, routed_regions=routed_regions,
                asset=lambda_.Code.from_asset(str(lambda_asset_path)))

        api = apigateway.RestApi(
            self,
            "JobsApi",
            rest_api_name="Resume evidence jobs",
            cloud_watch_role=True,
            endpoint_types=[apigateway.EndpointType.REGIONAL],
            deploy_options=apigateway.StageOptions(
                stage_name="prod",
                throttling_rate_limit=2,
                throttling_burst_limit=4,
                access_log_destination=apigateway.LogGroupLogDestination(api_log),
                access_log_format=apigateway.AccessLogFormat.custom(
                    '{"requestId":"$context.requestId","resourcePath":"$context.resourcePath",'
                    '"status":"$context.status","latency":"$context.responseLatency"}'
                ),
            ),
            default_cors_preflight_options=apigateway.CorsOptions(
                allow_origins=[allowed_origin],
                allow_methods=["GET", "POST", "OPTIONS"],
                allow_headers=[
                    "Content-Type",
                    "Authorization",
                    "X-Amz-Date",
                    "X-Amz-Security-Token",
                    "X-Amz-Content-Sha256",
                ],
            ),
        )
        jobs_resource = api.root.add_resource("jobs")
        jobs_resource.add_method(
            "POST",
            apigateway.LambdaIntegration(api_function),
            authorization_type=apigateway.AuthorizationType.IAM,
        )
        job_resource = jobs_resource.add_resource("{jobId}")
        job_resource.add_method(
            "GET",
            apigateway.LambdaIntegration(api_function),
            authorization_type=apigateway.AuthorizationType.IAM,
        )
        export_resource = job_resource.add_resource("export")
        export_resource.add_method(
            "POST",
            apigateway.LambdaIntegration(api_function),
            authorization_type=apigateway.AuthorizationType.IAM,
        )
        if judge_model_id:
            export_resource.add_resource("{validationId}").add_method(
                "GET", apigateway.LambdaIntegration(api_function), authorization_type=apigateway.AuthorizationType.IAM)
        ledger_resource = api.root.add_resource("ledgers").add_resource("{ledgerId}")
        ledger_resource.add_resource("questions").add_method(
            "GET",
            apigateway.LambdaIntegration(api_function),
            authorization_type=apigateway.AuthorizationType.IAM,
        )
        ledger_resource.add_resource("answers").add_method(
            "POST",
            apigateway.LambdaIntegration(api_function),
            authorization_type=apigateway.AuthorizationType.IAM,
        )

        CfnOutput(self, "ApiUrl", value=api.url)
        CfnOutput(self, "JobsTableName", value=jobs.table_name)
        CfnOutput(self, "LedgersTableName", value=ledgers.table_name)
        CfnOutput(self, "UploadBucketName", value=uploads.bucket_name)

    def _workflow_state_machine(
        self,
        *,
        jobs: dynamodb.Table,
        uploads: s3.Bucket,
        processor: lambda_.Function,
        model_id: str,
        extra_fields: dict[str, Any],
        reviewer_model_id: str | None,
        judge_model_id: str | None,
        routed_regions: Sequence[str],
        asset: lambda_.Code,
    ) -> None:
        """The specialized workflow as a state machine (#17): one Lambda step per model stage, evidence in S3."""
        environment = {
            "JOBS_TABLE_NAME": jobs.table_name,
            "UPLOAD_BUCKET": uploads.bucket_name,
            "BEDROCK_MODEL_ID": model_id,
            "BEDROCK_EXTRA_FIELDS": json.dumps(extra_fields),
            **({"BEDROCK_REVIEWER_MODEL_ID": reviewer_model_id} if reviewer_model_id else {}),
            **({"BEDROCK_JUDGE_MODEL_ID": judge_model_id} if judge_model_id else {}),
        }
        step_function = lambda_.Function(
            self,
            "WorkflowSteps",
            runtime=lambda_.Runtime.PYTHON_3_11,
            handler="evidence_grounded_resume_generator.serverless.workflow_steps.step_handler",
            code=asset,
            timeout=Duration.minutes(10),
            memory_size=1024,
            environment=environment,
            log_group=logs.LogGroup(
                self, "WorkflowStepsLogs", retention=logs.RetentionDays.ONE_WEEK, removal_policy=RemovalPolicy.DESTROY),
        )
        step_function.add_to_role_policy(iam.PolicyStatement(
            actions=["dynamodb:GetItem", "dynamodb:UpdateItem"], resources=[jobs.table_arn]))
        step_function.add_to_role_policy(iam.PolicyStatement(
            actions=["s3:GetObject"], resources=[uploads.arn_for_objects("uploads/*")]))
        step_function.add_to_role_policy(iam.PolicyStatement(
            actions=["s3:GetObject", "s3:PutObject"], resources=[uploads.arn_for_objects("runs/*")]))
        step_function.add_to_role_policy(iam.PolicyStatement(
            actions=["s3:PutObject"], resources=[uploads.arn_for_objects("results/*")]))
        step_function.add_to_role_policy(iam.PolicyStatement(
            actions=["s3:ListBucket"], resources=[uploads.bucket_arn],
            conditions={"StringLike": {"s3:prefix": ["runs/*"]}}))
        for invoked in dict.fromkeys(filter(None, (model_id, reviewer_model_id, judge_model_id))):
            for statement in bedrock_invoke_statements(invoked, routed_regions):
                step_function.add_to_role_policy(statement)

        job = sfn.JsonPath.string_at("$.jobId")

        def task(name: str, step: str, result_path: str | None = None, **extra: Any) -> tasks.LambdaInvoke:
            invoke = tasks.LambdaInvoke(
                self, name, lambda_function=step_function, payload_response_only=True,
                payload=sfn.TaskInput.from_object({"jobId": job, "step": step, **extra}),
                result_path=result_path or sfn.JsonPath.DISCARD)
            # A model or service failure may not repeat; a time limit or an invalid upload always would.
            invoke.add_retry(
                errors=["Lambda.ServiceException", "Lambda.AWSLambdaException", "Lambda.SdkClientException",
                        "Lambda.TooManyRequestsException", "ProviderError", "StructuredOutputError"],
                max_attempts=1, interval=Duration.seconds(10))
            return invoke

        failed = tasks.LambdaInvoke(
            self, "RecordFailure", lambda_function=step_function, payload_response_only=True,
            result_path=sfn.JsonPath.DISCARD,
            payload=sfn.TaskInput.from_object({
                "jobId": job, "step": "fail",
                "error": sfn.JsonPath.json_to_string(sfn.JsonPath.object_at("$.errorInfo"))}),
        ).next(sfn.Fail(self, "WorkflowFailed", error="WorkflowFailed"))

        def guarded(state: Any) -> Any:
            state.add_catch(failed, result_path="$.errorInfo")
            return state

        triage = sfn.Map(
            self, "TriageBatches", items_path="$.batches", max_concurrency=4, result_path=sfn.JsonPath.DISCARD,
            item_selector={"jobId": job, "step": "triage", "batch": sfn.JsonPath.string_at("$$.Map.Item.Value")},
        ).item_processor(tasks.LambdaInvoke(
            self, "TriageBatch", lambda_function=step_function, payload_response_only=True,
            payload=sfn.TaskInput.from_object({
                "jobId": job, "step": "triage", "batch": sfn.JsonPath.string_at("$.batch")}),
            result_path=sfn.JsonPath.DISCARD))
        finish = guarded(task("Finish", "finish"))
        writing = sfn.Parallel(self, "SkillsAndRelevance", result_path=sfn.JsonPath.DISCARD)
        writing.branch(task("Skills", "skills"))
        writing.branch(task("Relevance", "relevance"))

        review = guarded(task("Reviewer", "reviewer", "$.review"))
        definition = (
            guarded(task("Prepare", "prepare", "$"))
            .next(guarded(triage))
            .next(guarded(task("TriageMerge", "merge", "$.merge", batches=sfn.JsonPath.list_at("$.batches"))))
            .next(sfn.Choice(self, "EnoughEvidence")
                  .when(sfn.Condition.string_equals("$.merge.status", "ok"),
                        guarded(task("Analyst", "analyst"))
                        .next(guarded(writing))
                        .next(guarded(task("Writer", "writer")))
                        .next(review)
                        .next(sfn.Choice(self, "NeedsRevision")
                              .when(sfn.Condition.boolean_equals("$.review.clean", True), finish)
                              .otherwise(guarded(task("Revision", "revision")).next(finish))))
                  .otherwise(finish)))
        machine = sfn.StateMachine(
            self, "WorkflowStateMachine", definition_body=sfn.DefinitionBody.from_chainable(definition),
            timeout=Duration.hours(1))
        # An execution that ends without reaching its failure step (timeout, abort) would leave the job processing.
        events.Rule(
            self, "WorkflowEnded",
            event_pattern=events.EventPattern(
                source=["aws.states"], detail_type=["Step Functions Execution Status Change"],
                detail={"stateMachineArn": [machine.state_machine_arn], "status": ["FAILED", "TIMED_OUT", "ABORTED"]}),
            targets=[targets.LambdaFunction(step_function, event=events.RuleTargetInput.from_object({
                "jobId": events.EventField.from_path("$.detail.name"), "step": "fail",
                "error": events.EventField.from_path("$.detail.status")}))])
        processor.add_environment("WORKFLOW_STATE_MACHINE_ARN", machine.state_machine_arn)
        machine.grant_start_execution(processor)
        CfnOutput(self, "WorkflowStateMachineArn", value=machine.state_machine_arn)
