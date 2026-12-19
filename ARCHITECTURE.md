# Architecture

This is the map of the repository: where each responsibility lives and where to make a change. It does not explain how
each step works internally; the module docstrings, the [README](README.md) and [docs/end-to-end.md](docs/end-to-end.md) do.

## Idea

A model writes skills, a summary and experience bullets from a person's own commits and pull requests. Deterministic code
then proves every claim against that evidence, and only a result that passes the gate is exported as Markdown. The model does
the judgment with many valid forms (what reads like an instruction, which records belong together, which skill a text
shows). Code does what it can verify (schemas, limits, the confirmed period, which IDs exist, figures, identifiers, style).

## Pipeline

```mermaid
flowchart LR
    A[Activity files<br/>one per repository] --> B[Validate and filter<br/>by confirmed period]
    B --> C[Triage: flag, group, grade<br/>batches of at most 80 records]
    C --> D[Verification of flagged records]
    D --> E{Ledger?}
    E -- yes --> F[Themes and candidate questions]
    E -- no --> G
    F --> G[Generation<br/>single call or workflow]
    G --> H[Assemble<br/>employer, role, dates from the user]
    H --> I[Deterministic gate]
    I -- passes --> J[Markdown export]
    I -- violations --> K[One repair or revision, then refused]
```

Both architectures share the triage, the constraints prompt, the schema, the gate and the repair budget. The only independent
variable in the comparison is the architecture: `single` is one writing call, `workflow` is a fixed sequence of specialized
calls (theme analyst, skills and relevance in parallel, writer, optional reviewer). It is not a set of autonomous agents.

## Where things live (`src/evidence_grounded_resume_generator/`)

| Module | Responsibility | Change it when |
|---|---|---|
| `contracts/` | The public JSON schemas (activity input, CV output) and the per-stage schemas | the input or output format changes |
| `collection/` | The local exporter behind `scripts/export_activity.py`: git, gh, ADRs, diff statistics, aliases, manifest | you collect new evidence |
| `evidence/` | Validation of uploads, `Triage`, `RunContext`, themes, candidate facts and the ledger | evidence handling or memory between runs changes |
| `generation/` | The two strategies, the versioned prompts and `prompt_files/` | prompts or the step sequence change |
| `models/` | The provider contract, the Bedrock Converse provider, metering, the offline simulated provider | you add or tune a model integration |
| `validation/` | The deterministic gate and its text helpers | what may be exported changes |
| `evaluation/` | The scenario matrix, acceptance criteria, post-hoc review, run metadata | you measure |
| `serverless/` | Job validation, API and processor handlers, the DynamoDB ledger store, the time-limit wrapper | the AWS backend behaviour changes |
| `cli.py`, `markdown.py` | The command line and the Markdown export | |

Outside the package: `samples/` (synthetic scenarios, `d1` to `d13`), `scripts/` (exporter entry, model probe, validator
replay, Lambda packaging, the local UI server and proxy), `frontend/` (the static review UI), `infra/` (AWS CDK in Python),
`tests/` (offline suite) and `docs/`.

## AWS application (optional)

The same package runs behind an IAM-authorized API. The review UI never receives AWS credentials: a loopback server
(`scripts/dev_server.py`) signs requests on its behalf.

```mermaid
flowchart LR
    UI[Review UI<br/>static files] --> P[Loopback proxy<br/>signs requests with SigV4]
    P --> API[API Gateway<br/>IAM authorization]
    API --> L1[API Lambda<br/>jobs, export, ledger questions]
    L1 --> S3[(S3 uploads<br/>presigned, 7-day expiry)]
    L1 --> J[(DynamoDB jobs and results<br/>7-day expiry)]
    L1 --> LD[(DynamoDB ledgers)]
    S3 -- object created --> L2[Processor Lambda<br/>15 minutes, 2 retries]
    L2 --> BR[Amazon Bedrock<br/>model or inference profile]
    L2 --> S3
    L2 --> J
    L2 --> LD
```

The API Lambda has no Bedrock access. Only the processor calls Bedrock, and a call never starts with less than 200 seconds of
the Lambda budget left. Every resource expires or is removed by `cdk destroy`. See the [threat model](docs/threat-model.md) for
the trust boundaries.

## Design decisions worth knowing

- Memory between runs is a structured evidence ledger (local JSON, DynamoDB items of the same shape), not a vector database
  or a managed memory service, because entries must be auditable and tied to stable record IDs.
- Candidate answers are facts the user confirmed and are applied by code: exclusions before any call, statements only next to
  their own group.
- The reviewer in the workflow may be another model, but it never overrides the gate.
