# Deploy and clean up the AWS application

This guide deploys the CDK stack in `infra/`, runs the review UI against it and removes everything afterwards. Use synthetic
data only (`samples/`); do not upload a real export to a stack you are testing.

> **Status.** The stack synthesizes and its offline tests pass. It has been deployed to a real account, destroyed and deployed
> again from scratch, and the API journey and the browser journey ran with synthetic files (job, result, evidence drawer,
> answered question, Markdown export, ledger questions kept across sessions, a `single` job with a ledger and a `workflow`
> job through Step Functions). That verification predates the asynchronous claim-judge export. The judge path has
> offline checks; it still needs the AWS smoke below. An inference-profile model and the Lambda time limit have not
> been verified yet.
> On Windows, if `npm run deploy` fails with EPERM while staging assets, run
> `npx cdk deploy -o $env:TEMP\cdk-out ...` instead.

## What gets created

One CloudFormation stack, `ResumeEvidenceStack`:

- an S3 bucket for uploads and results (public access blocked, AWS-managed encryption, objects expire after 7 days);
- two DynamoDB tables, jobs and ledgers (items expire after 7 days);
- an API Gateway REST API with IAM authorization on every route, stage `prod`;
- two Lambda functions (API and processor), with three CloudWatch log groups (API access logs and one per Lambda, kept
  seven days);
- IAM roles scoped to that bucket, those tables and the configured Bedrock model.

Every resource has the `DESTROY` removal policy and the bucket empties itself on deletion, so `cdk destroy` leaves nothing of
the stack behind except the shared CDK bootstrap resources.

## Prerequisites

- An AWS account and an IAM user or role that is **not** the root user.
- Node.js 20 or later, `uv`, and the AWS CLI configured with that identity (`$env:AWS_PROFILE = "<profile>"`).
- A Bedrock model or inference profile that this account can invoke. Check it first:
  `uv run python scripts\probe_models.py --profile <profile> <model-id>`. See "IAM for the Bedrock provider" in the
  [README](../README.md) and [iam-policy.example.json](iam-policy.example.json).
- The account bootstrapped for CDK in the target Region (once per account and Region, by an administrator):
  `npx cdk bootstrap aws://<ACCOUNT_ID>/us-east-1`. The bootstrap stack (`CDKToolkit`) is shared by every CDK app and is not
  removed by the cleanup below.
- Permission for the deploying identity to use the bootstrap roles instead of broad service permissions:
  [iam-deploy-policy.example.json](iam-deploy-policy.example.json) (fill `<ACCOUNT_ID>`, attach to the user or role). It
  grants `sts:AssumeRole` on the `cdk-*` bootstrap roles, reading the stack status and invoking the API.

## Deploy

```powershell
Set-Location infra
npm ci
npm run synth        # builds the Lambda asset and renders the template; creates no resources
npm run deploy -- -c bedrockJudgeModelId=us.anthropic.claude-sonnet-4-6 -c stepFunctions=true
Set-Location ..
```

Context values: `bedrockModelId` (default `openai.gpt-oss-120b-1:0`), `bedrockReviewerModelId` (optional, the workflow
reviewer), `bedrockJudgeModelId` (optional; enables the shared claim judge and asynchronous edit validation),
`bedrockRoutedRegions` (Regions an inference profile routes to; `us.*` defaults to `us-east-1`, `us-east-2` and
`us-west-2`), `allowedOrigin` (the CORS origin of the UI, default `http://localhost:5173`) and `stepFunctions=true` (runs
workflow jobs without a ledger as a Step Functions state machine, one Lambda per model step, evidence in S3 under `runs/`;
the default keeps the in-process workflow). Run `npm run deploy` or build the asset first with
`uv run python scripts\package_lambda.py`: `npx cdk deploy` alone ships the last built asset. CDK asks you to approve the IAM
changes before it deploys.

The deploy prints the outputs `ApiUrl`, `UploadBucketName`, `JobsTableName` and `LedgersTableName`.

## Verify the journey

```powershell
$env:AWS_PROFILE = "<profile>"
$env:RESUME_EVIDENCE_API_URL = "<ApiUrl output, without a trailing slash>"
$env:RESUME_EVIDENCE_REGION = "us-east-1"
uv run python scripts\dev_server.py
```

Open `http://localhost:5173` and, with a synthetic file such as `samples\d12-candidate-answers.activity.json`:

1. Enter company, role and confirmed dates, upload the file and wait for the job to finish.
2. Open a statement and check that its evidence drawer shows the supporting records.
3. Answer a pending question, reload the page and confirm it is gone from the list and appears in the drawer of its theme.
4. Generate again. Edit the summary to assert a synthetic metric not supported by the associated records and submit it
   for export validation. The pending state must not offer a download. On rejection, the edited text must remain visible
   and no Markdown must be returned. Correct or remove it, validate again, and check the downloaded revision.
5. Try both browser strategies. Use the API without `ledgerId` to check the opt-in Step Functions route separately; the
   browser supplies a ledger, so its workflow stays in the processor. Record the tested revision, judge and writer IDs,
   time to draft and export, token usage and error status. A failed judge must not return Markdown.

### Export API

With a judge configured, `POST /jobs/{jobId}/export` accepts `{"output": ...}` and returns `202` with `validationId`.
The same revision for the same job and judge configuration reuses that ID. Poll the IAM-authorized
`GET /jobs/{jobId}/export/{validationId}` as the job owner. `PENDING` has no output; `REJECTED` returns findings;
`FAILED` returns an error code; only `SUCCEEDED` contains Markdown. If the activity snapshot is
unavailable or differs from the one used for generation, regenerate. Without a judge, the legacy route checks only the
gate and returns `200` or `422` synchronously with `not-judged`; it does not downgrade a job that required a judge.
An edited draft with a blocking deterministic finding is returned for correction without spending a judge call.

Edited-draft validation results may include `bulletFindings`: objects with a zero-based `bulletIndex`, `severity`
(`error` or `warning`), `code`, `message`, and `display` matching the corresponding entry in `violations` or
`warnings`. The original arrays remain available for older clients and for findings without a bullet location.

What to expect when using synthetic data against a deployed stack:

![Start screen with the form for company, role, dates and the activity file](images/review-ui-start.png)

![An answered question shown in the drawer of its theme](images/review-ui-answer-in-drawer.png)

An unsupported figure leaves the bullet editable and shows the finding next to it. No Markdown is available for that revision.

![An editable bullet with an inline finding that the cited evidence does not support a 97% improvement](images/review-ui-export-blocked.png)

After removing the unsupported claim and validating again, the corrected revision is ready to download.

![The corrected bullet, confirmation that the revision is ready, and the Download Markdown link](images/review-ui-export.png)

The browser never receives AWS credentials: the local server signs each request with your profile.

## Clean up

```powershell
Set-Location infra
npm run destroy -- --force
Set-Location ..
aws cloudformation describe-stacks --stack-name ResumeEvidenceStack   # expect: "does not exist"
```

Then confirm nothing is left: the stack no longer exists, the bucket named in `UploadBucketName` is gone (`aws s3api
head-bucket --bucket <name>` fails), and so are the two tables (`aws dynamodb list-tables`) and the three log groups
(`aws logs describe-log-groups --query "logGroups[?contains(logGroupName, 'ResumeEvidence')].logGroupName"`). Uploads, jobs and
ledgers would also expire on their own after seven days, but the stack itself and its logs stay until destroyed.

The CDK bootstrap stack and its staging bucket are shared and remain. Remove them only if no other CDK app uses the account.
Delete local files you no longer need: `results\` and any real export under `private-exports\`.

## Troubleshooting

- `npm run destroy` fails with `DELETE_FAILED` on `AWS::Lambda::Permission` and "could not be updated due to a concurrent update
  operation" (HTTP 409): several permissions of one function were deleted at once and Lambda refused some. Nothing is wrong
  with the stack; run the same destroy command again and it completes.
- A redeploy gives the API a new URL: update `RESUME_EVIDENCE_API_URL` before starting the local server.
- `... is not available for this account` from a job: the model is not enabled for the account; probe it again and pick another.
- `AccessDenied` from `cdk deploy`: the identity cannot assume the bootstrap roles; see the deploy policy above.
- A job ends as `time_limit`: the history needs more than the 15-minute processor limit; narrow the period or lower
  `maxTriageBatches` (see the README).
- The deploy fails on the processor's reserved concurrency (2): a new account can have too little unreserved Lambda
  concurrency; request a quota increase or lower the value in `infra/stack.py`.
