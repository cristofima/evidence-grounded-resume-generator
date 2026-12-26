# Architecture

This is the map of the repository: where each responsibility lives and where to make a change. It does not explain how
each step works internally; the module docstrings, the [README](README.md) and [docs/end-to-end.md](docs/end-to-end.md) do.

## Idea

A model writes skills, a summary and experience bullets from a person's own commits and pull requests. The deterministic
gate checks schemas, limits, the confirmed period, IDs, identifiers and literal skill quotes. In the CLI and evaluation
matrix and judge-enabled AWS stack, the [claim judge](docs/claim-judge.md) can also block unsupported figures and other
specified claims, but cannot override the gate. A stack without the judge marks its legacy path `not-judged`.

## Pipeline

![Pipeline: validate, triage, apply judgments, generate, gate and export, with the repair loop and the candidate answers; model steps in violet, code steps in green](docs/images/pipeline-model-vs-code.png)

*The pipeline before the claim judge was added. The gate still applies in every path.*

What the figure leaves to the text:

- Activity files are one per repository. The triage runs in batches of at most 80 records; flagged records are excluded
  and listed by ID in the warnings.
- With a ledger, a shared step after the triage places each group in a stable theme and asks the candidate what the evidence
  leaves unclear; the answers are the "Your answers" box in the figure.
- Generation output goes through `assemble`, which takes employer, role and dates from the user, whatever the model wrote.
- Gate violations and blocking judge findings can trigger one repair (`single`) or one revision (`workflow`). A final
  summary with a blocking judge finding is omitted; remaining violations prevent export.

Both architectures share the triage, the constraints prompt, the schema, the gate and the repair budget. The only independent
variable in the comparison is the architecture: `single` is one writing call, `workflow` is a fixed sequence of specialized
calls (theme analyst, skills and relevance in parallel, writer, optional reviewer). It is not a set of autonomous agents.

## Where things live (`src/evidence_grounded_resume_generator/`)

| Module | Responsibility | Change it when |
|---|---|---|
| `contracts/` | The public JSON schemas (activity input, CV output) and the per-stage schemas | the input or output format changes |
| `collection/` | The local exporter behind `scripts/export_activity.py`: git, gh, ADRs, diff statistics, aliases, manifest | you collect new evidence |
| `evidence/` | Validation of uploads, `Triage`, `RunContext`, themes, candidate facts and the ledger | evidence handling or memory between runs changes |
| `generation/` | The two strategies, the claim judge, the versioned prompts and `prompt_files/` | prompts or the step sequence change |
| `models/` | The provider contract, the Bedrock Converse provider, metering, the offline simulated provider | you add or tune a model integration |
| `validation/` | The deterministic gate and its text helpers | what may be exported changes |
| `evaluation/` | The scenario matrix, acceptance criteria, post-hoc review, run metadata, blinded scoring sheet | you measure |
| `serverless/` | Job validation, API and processor handlers, the DynamoDB ledger store, the time-limit wrapper | the AWS backend behaviour changes |
| `cli.py`, `markdown.py` | The command line and the Markdown export | |

Outside the package: `samples/` (synthetic scenarios, `d1` to `d14`), `scripts/` (exporter entry, model probe, validator
replay, Lambda packaging, the local UI server and proxy), `frontend/` (the static review UI), `infra/` (AWS CDK in Python),
`tests/` (offline suite) and `docs/`.

## AWS application (optional)

The same package runs behind an IAM-authorized API. The review UI never receives AWS credentials: a loopback server
(`scripts/dev_server.py`) signs requests on its behalf.

![Architecture: the review UI and its SigV4 proxy on the user's machine, and inside AWS an API Gateway, an API Lambda, S3, a processor Lambda, DynamoDB, Amazon Bedrock and an opt-in Step Functions state machine](docs/images/architecture-aws.png)

*The browser reaches AWS only through signed requests and presigned URLs. Model calls come from the processor Lambda, or from step Lambdas when the Step Functions variant is enabled. Icons are from the official AWS architecture icon set.*

The API Lambda reads and writes job state and the ledger in DynamoDB and signs the presigned S3 URLs; the processor reads the
upload, writes the result and keeps the ledger. Objects and items expire after seven days.

The API Lambda has no Bedrock access. The processor and optional workflow-step Lambda call Bedrock, and no call starts
with less than 200 seconds of the Lambda budget left. A judge-enabled export stores the candidate's edited revision
under `export-checks/` and lets the processor validate it asynchronously. The API exposes the result only to the job
owner. Every resource expires or is removed by `cdk destroy`. See the [threat model](docs/threat-model.md) for the
trust boundaries.

## Design decisions worth knowing

- Memory between runs is a structured evidence ledger (local JSON, DynamoDB items of the same shape), not a vector database
  or a managed memory service, because entries must be auditable and tied to stable record IDs.
- Candidate answers are facts the user confirmed and are applied by code: exclusions before any call, statements only next to
  their own group.
- The reviewer in the workflow may be another model, but it never overrides the gate.
