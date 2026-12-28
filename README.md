# Evidence grounded resume generator

Generate CV sections from engineering evidence (commits and pull requests), and prove every claim
against that evidence before it can be exported. One codebase serves two experiments:

1. **Evidence-based generation** with Amazon Bedrock: skills, summary and experience bullets, each citing the
   records that support it.
2. **Single call vs multi-step workflow**: the same inputs, prompts' constraints, schema and validator, so
   the only variable is the architecture. The workflow is a fixed sequence of specialized calls, not
   autonomous agents.

## How it works

![Pipeline: validate, triage, apply judgments, generate, gate and export, with the repair loop and the candidate answers; model steps in violet, code steps in green](docs/images/pipeline-model-vs-code.png)

*The pipeline before the claim judge was added. The deterministic gate still applies in every path.*

In order, with what the figure leaves out:

1. **Activity files** (one per repository) are validated and filtered by the confirmed period.
2. **Triage** (model calls shared by both architectures) flags instruction-like records, groups related records and
   grades each group. Code keeps only IDs and grades, drops unknown or repeated IDs and keeps every commit with its pull
   request.
3. **With a ledger only** (shared by both architectures): stable themes (code keeps known themes, one call places only new
   groups) and questions for the candidate about new groups.
4. **Generation**: a single call, or the workflow (theme analyst, skills and relevance, writer, reviewer). The workflow
   keeps at most `max_bullets` themes and warns about lifecycle stages that no bullet covers.
5. **Assemble**: employer, role and dates come from the user, not the model.
6. **Deterministic gate** and a [claim judge](docs/claim-judge.md), then Markdown export.

Flagged records are excluded from the evidence, and the output warnings list their IDs so you can check them.

Principle: the model does the judgment that has too many forms to enumerate (what reads like an instruction, which
records belong together, which skill a piece of evidence shows); code does what it can actually control (schemas,
limits, the confirmed period, which IDs exist, identifiers, punctuation). A model judgment only ever
enters as IDs, grades and literal quotes, and code decides what each may change.

The gate (`validation/gate.py`) rejects: unknown, out-of-range or low-confidence-only evidence; hashes, URLs, repository
aliases and evidence IDs in text (in bullets, the summary, and skill categories, names and quotes); text shaped like code;
skills whose quote does not appear in the eligible evidence (every skill carries a literal quote and code checks it is
really there; a quote found only in other records than the cited ones warns); dash connectors, bullets over 340
characters (three lines) and lead verbs used more than twice. It also warns when a bullet cites an
initiative's commits but not its pull request (`anchor-not-cited`), since the evidence drawer would then show scaffold
commits under a claim that the pull request describes.

What a text claims has no fixed format, so a [claim judge](docs/claim-judge.md) reads it in the CLI, the matrix and
AWS deployments configured with `bedrockJudgeModelId`:
unsupported figures and leadership, lengths of experience and record counts **block**, scope and cliches **warn**, and a
summary that stays unsupported is left out. Both architectures get one repair or
revision call, then the result is `violations` and cannot be exported. Replies from the triage and from intermediate
workflow stages (analyst, skills, relevance, reviewer) are checked against their stage schema, with one corrective
retry; a reply that still does not fit ends the run as `error` instead of crashing the matrix.

## Quick start

```powershell
uv sync
uv run pytest -q                                      # offline tests, no AWS needed
uv run ruff check . ; uv run mypy src scripts         # the lint and type checks CI runs
uv run resume-evidence check --activity samples\d1-clear-initiative.activity.json
uv run resume-evidence generate --activity samples\d1-clear-initiative.activity.json `
    --scenario samples\d1-clear-initiative.scenario.json --strategy workflow --out results\demo
uv run resume-evidence evaluate --runs 5 --behavior hallucinating_once
```

Against Bedrock (needs `bedrock:InvokeModel`, see below):

```powershell
uv run resume-evidence evaluate --provider bedrock --model-id <model-or-inference-profile-id> --region us-east-1 --runs 5 `
    --price-input <usd-per-1k> --price-output <usd-per-1k> --price-date <yyyy-mm-dd> --price-source <url>
```

Every result and review file carries a `run` block (model, Region, structured mode, effort, prompt version, git
commit, timestamps and the prices with their date and source; never an account ID or profile). With `--keep-outputs`
the file also keeps each run's first draft (`firstDraft`), which `resume-evidence review` and
`scripts\revalidate.py` replay. `resume-evidence merge --results <single.json> <workflow.json> --out <merged.json>`
joins result files and refuses ones made with different settings. `generate` writes the same block to `result.json`,
with the scenario name and whether a ledger was used.

To compare the gate with the Bedrock Guardrails grounding check and a model reviewer on labelled claims, and the triage
with the prompt attack filter on injected records, see [docs/detector-comparison.md](docs/detector-comparison.md).

To score outputs without knowing which architecture wrote them, make the results with `--keep-outputs` (or use
`generate` runs, adding `--activity <evidence>` when it is not a sample), then:

```powershell
uv run resume-evidence evaluate --keep-outputs --runs 2 --out results\to-score
$results = (Get-ChildItem results\to-score\*.json).FullName
uv run resume-evidence score-sheet --results $results --seed 7 --out results\scoring
# read results\scoring\sheet.md, fill results\scoring\scores.csv (0 to 4), leave key.json closed until done
uv run resume-evidence score-summary --scores results\scoring\scores.csv --key results\scoring\key.json
```

The sheet holds evidence text, so keep it in a gitignored folder. `--per-cell N` scores only the first N runs of each
scenario and arm (strategy, model, settings and commit). Outputs whose status is not `ok` are not scored; the summary
counts them per arm.

`--structured auto` (default) picks `prompt` for gpt-oss models and `schema` for everything else. `schema` uses
Bedrock's native structured outputs (`outputConfig.textFormat`, needs boto3 >= 1.44; the first request with a new
schema can take about 90 s to compile). Native structured output produced corrupt JSON with gpt-oss-120b in live
tests, hence the prompt mode for it. `tool` forces a tool call and fails on models that only allow `tool_choice`
auto/none (Claude 5.5). Claude 5.x runs adaptive thinking by default; pass
`--extra-fields '{"thinking": {"type": "disabled"}}'` or `--effort low`. gpt-oss reasons before answering and
reasoning tokens count against `maxTokens`; `--reasoning-effort low` reduces both. Keep these settings identical for
both architectures.

### Model access

Which models a given account can invoke is an account-level matter that IAM cannot change. In the account used
for development, Claude Haiku 4.5, Claude Sonnet 4.6, gpt-oss-120b, gpt-oss-20b, Nova 2 Lite and Nova Pro worked; the
GPT-5.x/6.x and Claude 5.5 models returned `... is not available for this account` through both `us.*` and
`global.*` profiles in every region tried (an AWS Support case was opened). Check yours with a one-token Converse call
before planning a run.

### Simulated provider

`SimulatedProvider` is a deterministic stand-in that exercises the harness: it proves the gate catches
hallucinated figures, counts, fake IDs and vacancy-only skills, and that the repair loop works. It also carries the
keyword and regex heuristics (instruction-like text, grouping, grading, skill detection) that stand in for a model's
judgment in tests; product code does not use them. **It says nothing about
model quality**; its token counts are character estimates and its latency is zero. Latency, cost, groundedness and
human-preference results only exist once the Bedrock provider has run.

## Real data

Collect your own activity from every repository in a folder, with git for commits and gh for merged pull requests
and the issues they link (this phase runs locally, on your machine):

```powershell
uv run python scripts\export_activity.py --root C:\work --since 2026-01-01 --with-prs --gh-user <your-gh-login>
uv run resume-evidence check --activity exports                       # a folder of per-repository files
uv run resume-evidence generate --activity exports --scenario my-role.scenario.json --strategy workflow
```

`--root` finds repositories two levels down (`--exclude` skips folders; `--repo` names one explicitly). `--author` is
a git pattern and defaults to `git config user.email`. `--gh-user` picks a gh account that is not the active one
(its token is passed to each call, nothing is switched or stored); `gh` also resolves `@me` to the active account,
which is why a wrong account is reported as a warning when a repository has merged pull requests but none by you.

The repositories do not need to share a folder. `--repo` is repeatable and can be combined with `--root`, so one run
can read `C:\work\api`, `D:\clients\web` and everything under `C:\code`. To collect in stages, run the script again
into the same `--out-dir` with `--keep-existing`; see [the end-to-end guide](docs/end-to-end.md#several-folders-and-stages).

**Format: one file per repository** (`exports/repo-a.activity.json`, ...) plus `manifest.json` (per repository: status
`exported`, `empty`, `skipped` or `failed`, counts and warnings) and the private `alias-map.json`. The pipeline reads one
or several files, or a folder of them. A file is the unit of export: it can be regenerated alone, fails alone, stays
under the 5 MB / 5,000 record limits, and merged pull request details are cached in `exports/.cache/` so a rerun only
asks gh for new ones. Each run leaves the folder matching itself: `repo-*.activity.json` files of earlier runs that this
run did not write are removed (and listed in the manifest), so a folder load never mixes in old data. Repository names
become stable aliases (a repository without a GitHub remote is told apart by its path), record IDs carry the alias (so
a fork or clone with the same SHAs cannot collide), and URLs are omitted. Failures name the alias, not the repository.
`exports/` and `alias-map.json` are gitignored.

A pull request record carries its commits (`parentId`) and its linked issues, embedded as `issues`: GitHub's own
closing links plus `#n` mentions in the pull request text and its commit messages, up to 5 per pull request, with
title, state, labels and a body cut at 300 characters. A `#n` that is really a pull request is ignored (gh answers
for pull requests too, with another state). Issue text can be written by anyone, so it is treated as untrusted like
any other record text. Issues linked from another repository are not followed.

**Decision records and diff statistics.** Each merged pull request also carries `diffStats` (lines added and removed,
from gh; no file names). A bullet may state one of these two numbers, exactly, only when it cites that pull request.
`--adr-path <glob>` (repeatable; `*` stays inside a folder and `**` crosses folders, e.g. `docs/adr/*.md`; use `/` even on
Windows; off by default) also exports the Architecture
Decision Records you added in the period, as `adr` records with title, `status` and text (cut at 5,000 characters,
as the commit that added the file left it) linked to the pull request or commit that carried them. An ADR that someone
else added is context, not your accomplishment: it is left out and counted in the manifest (`adrsSkipped`). Only added
files are read: a file you moved into the folder is a rename and not an addition, and an ADR edited later is not
followed. A glob that matches no added file is reported as a warning.

**Long histories.** One run makes at most 8 triage calls (`MAX_TRIAGE_BATCHES`) of at most 80 records
(`MAX_TRIAGE_RECORDS`), run in parallel. Pull requests are packed whole with their commits, largest first, so the
count stays near the minimum; a period that needs more is refused with the real number of calls and a message to
narrow the period or the repositories, never cut silently. A group shows the writing steps only its first 12 records
(all stay citable) and the context says so. Each exporter cut (descriptions at 5,000 characters, linked issues per pull
request, listings at gh's 1,000 limit) is reported in the manifest. Commit and pull request descriptions are kept whole
up to the upload schema's 5,000 characters; file lists and comments are not collected.

**Triage reply budget.** A triage reply lists the record IDs of every group, so it grows with the batch. Each triage
call gets `TRIAGE_MAX_TOKENS` (12,000) output tokens; a reply cut at the limit is retried once with twice the
budget, up to `MAX_RETRY_TOKENS` (32,000); a reply still cut ends the run as `error`. The reply format (group membership
as IDs and a grade) and the batch size (80 records) were kept. Ten live runs of `single` on the synthetic
`samples/long-history/` (520 records, 7 triage calls per run; gpt-oss-120b, `--reasoning-effort low`, 2026-12-19) ended
`ok` every time with no cut and no retry: 121k to 163k input tokens, 12k to 21k output tokens and 29 to 54 seconds per
run. The triage is shared, so the writing architecture does not change this, and the matrix was rerun on both
architectures at prompt v20. This is one model on one synthetic sample; it does not show that a model with a longer
reasoning trace, or a denser real history, cannot be cut.

Write a scenario JSON (`company`, `role`, `start`, `end`, optional `vacancy`, `user_figures`, `focus`, `max_bullets`,
`max_triage_batches`) next to it; see `samples/`. `max_bullets` is a ceiling, not a target (unset: about one per month of
the period, between 4 and 12): one bullet per distinct accomplishment, nothing merged only to fit, and you choose. `focus` is your own statement of what the product is and which
emphasis the resume should have; it guides which themes are chosen and ordered and what kind of system each bullet
names, and never supplies a fact, figure or skill. `max_triage_batches` (default 8) raises the cost guard knowingly.

**From commits to bullets.** After the triage groups the records, the analyst (in `single`, the same work inside the one
call) turns up to 24 groups into at most `max_bullets` *themes*: one accomplishment each, with what kind of system it
concerns, its stage (design, build, evaluate, deploy, operate), what was decided or replaced and the stated result,
plus a thesis and the lifecycle stages with no evidence. The writer writes one bullet per theme, so a story and not a
list of pull requests. The writing steps see a pull request description up to 1,500 characters (the triage sees 600).
The workflow reviewer may be another model (`--reviewer-model-id`), so a model does not review its own text.

**Ledger and candidate answers.** `generate --ledger <file>` keeps the triage between runs (an unchanged history is not
triaged again; new records are), keeps themes with stable IDs so an initiative keeps its ID as new months arrive, asks
the candidate a few questions about what the evidence leaves unclear (a result, the scope of a system, attribution, an
employment gap), and applies the answers on the next run: `resume-evidence questions` and `resume-evidence answer`.
See [docs/end-to-end.md](docs/end-to-end.md#keep-a-ledger-and-answer-questions).

## Private AWS API and local review UI

The CDK stack in `infra/` defines an AWS_IAM-authorized workflow. API Gateway requires SigV4 and
`execute-api:Invoke` permission. This is not a VPC-only API, but it does not expose unauthenticated routes. The
review interface is served locally; a small Python proxy signs only the supported job routes with the local AWS
profile. AWS credentials never enter the browser.

![Review screen with skills, summary and experience statements and the gate result](docs/images/review-ui-draft.png)

*The review screen after a job finished (synthetic sample).*

![Evidence drawer of one statement, listing the pull request and the commit that support it](docs/images/review-ui-evidence-drawer.png)

*The evidence drawer of one statement. Evidence is shown as text and never interpreted as markup.*

The [deployment guide's Export API section](docs/deployment.md#export-api) shows how the review screen flags an
unsupported edit and makes the corrected revision available to download after validation.

```mermaid
sequenceDiagram
    Browser->>Local proxy: POST /api/jobs
    Local proxy->>API Gateway: POST /jobs (SigV4)
    API Gateway->>Local proxy: jobId + presigned S3 POST
    Browser->>S3: upload activity.json
    S3->>Processor Lambda: object-created event
    Processor Lambda->>Bedrock: run existing strategy and gate
    Processor Lambda->>DynamoDB: update job status
    Browser->>Local proxy: GET /api/jobs/{jobId}
    Local proxy->>API Gateway: GET /jobs/{jobId} (SigV4)
    API Gateway->>Local proxy: status + short-lived result URL
    Browser->>S3: fetch generated result
    Browser->>Local proxy: POST /api/jobs/{jobId}/export
    Local proxy->>API Gateway: POST /jobs/{jobId}/export (SigV4)
    API Gateway->>Local proxy: validation ID when the claim judge is configured
    S3->>Processor Lambda: stored edit event
    Browser->>Local proxy: poll export validation status
    Local proxy->>Browser: findings or Markdown for the checked edit
```

`POST /jobs` accepts `company`, `role`, `start`, `end`, and optional `strategy`, `vacancy`, `focus`, `maxBullets`,
`maxTriageBatches`, `reviewer`, `ledgerId` and `keepLedger`. Upload the activity JSON
using the returned presigned POST fields. `GET /jobs/{jobId}` returns status and, when available, a result URL valid for
60 seconds. Uploads are limited to 5 MB. S3 objects and DynamoDB jobs are configured for seven-day expiration. The
processor retries transient failures up to three invocations, then records a generic failure code; prompts, evidence
and generated text are not written to application logs. With `bedrockJudgeModelId` configured, export returns `202`
and a validation ID. Poll `GET /jobs/{jobId}/export/{validationId}` for the findings or Markdown for that exact edit.
The worker uses the original evidence and candidate answers, and runs both the gate and the judge. A blocked edit or a
failed judge never returns Markdown. Without the judge, legacy jobs return the gate-only verdict with `not-judged`.
See the [deployment guide](docs/deployment.md) for the full contract and browser smoke check.

A job with a `ledgerId` uses the same evidence ledger as the CLI, kept in a DynamoDB table that only the processor can
read and write: the cached triage, the themes and the candidate's answers. A ledger ID is scoped to the IAM caller who
created the job, so another caller's identical ID names another ledger. The ledger is split into items of one save
under its partition key and switched by a conditional write, so a concurrent save is refused and reported in the job
result (`ledger.error = ledger_conflict`) instead of overwriting another; a read that races a save is read again. It
expires seven days after its last save, like the jobs, unless a job sets `keepLedger`; it then stays kept until a job
sets `keepLedger` to `false`. A ledger that cannot be stored is reported (`ledger_store_error`) without running the
job again. Questions are answered through two more IAM-authorized routes on the same API Lambda, scoped to the caller like
the jobs: `GET /ledgers/{ledgerId}/questions` lists them with the theme of each question's record, and
`POST /ledgers/{ledgerId}/answers` takes `{"answers": [{"id", "text" | "exclude" | "range" | "skip"}]}`, the shape of
the CLI answers file and checked by the same code. An invalid answer changes nothing (422 with the problems), and a lost
race is refused (409). Each question carries a label set by code, never by a model: the title (cut to 120 characters),
repository alias and date of the record it is about, so the candidate can tell which work is meant. The ledger holds
that label and no other evidence text. The local review UI uses one ledger per signed-in user, named `default`, so the
user never has to name or understand it: it loads the pending questions when the page opens, shows each with its label
beside the evidence, and an answered one appears in the drawer of the statements about its theme; generating again
applies the answers. The export carries no link to the pull request, so none is shown.

To run the local review UI against a deployed stack, configure the API URL and the AWS profile that has permission to
invoke it:

```powershell
$env:AWS_PROFILE = "your-profile"
$env:RESUME_EVIDENCE_API_URL = "https://<api-id>.execute-api.<region>.amazonaws.com/prod"
$env:RESUME_EVIDENCE_REGION = "us-east-1"
uv run python scripts\dev_server.py
```

Open the printed `http://localhost:5173` address. The API URL must be an HTTPS API Gateway execute-api endpoint, and
its stage CORS `allowedOrigin` must match the local UI origin (default `http://localhost:5173`). The UI displays
evidence as text, permits editing or removing statements, and asks the server to validate every edit before download.
Use synthetic activity for demonstrations. The interface and server-side export route have offline coverage; no AWS
deployment or end-to-end live service test has been run.

The processor uses the existing pipeline. The stack takes one Bedrock model ID, a direct foundation model or a
cross-Region inference profile, through the CDK context `bedrockModelId`, and optionally the model that reviews
workflow drafts through `bedrockReviewerModelId`. For a profile such as `us.anthropic.claude-sonnet-4-6` the policy
allows that profile's ARN and, only when it is called through it, the foundation model in each Region the profile
routes to (`bedrockRoutedRegions`, a comma-separated list; for `us.*` it defaults to `us-east-1`, `us-east-2` and
`us-west-2`, and `eu.*` and `apac.*` profiles need it set). A `global.*` profile adds the Regionless foundation-model
ARN. Nothing else is granted, and a request cannot name a model: `reviewer: true` selects the configured one.

`POST /jobs` also takes the options of a local scenario: `focus` (up to 2,000 characters), `maxBullets` (1 to 12, the
same message as the CLI), `maxTriageBatches` (1 to 20, default 8; each batch is a model call) and `reviewer`
(workflow only, and only when the stack has a reviewer). The result records them under `options` and the reviewer
under `reviewerModel`; the export route gates edits with the same ceiling the run used.

The processor Lambda has 15 minutes. Before every model call, including the reviewer's, it checks the time left and
starts no call with less than 200 seconds left (the Bedrock read timeout is 180 seconds). The job then ends as
`FAILED` with `error = time_limit`, is not retried (a retry would meet the same limit), and its ledger keeps the
triage it finished, so a second job with the same `ledgerId` skips it. A full-history run of 1,378 records took 24
calls and about 1.1 million input tokens, so a longer history, a slower model or a first run without a cached triage
can hit the limit: narrow the period, lower `maxTriageBatches`, or run it in steps with a ledger. Step Functions as a
way around the limit is tracked in #17.

The Lambda bundle is built for Linux x86_64 and Python 3.11 using locked dependencies, including when packaging from
Windows.

```powershell
Push-Location infra
npm ci
npm run synth
Pop-Location
```

`npm run synth` creates no AWS resources. Deployment requires CDK bootstrap, an enabled Bedrock model, an IAM-signed
caller with `execute-api:Invoke`, and an appropriate `allowedOrigin` CDK context for the client. `npm run deploy`
provisions resources; `npm run destroy` removes the stack and its stored job data. Neither command has been run for
this implementation. The offline provider tests and CDK synthesis do not replace an AWS deployment test. The
step-by-step deploy, verify and cleanup guide, with the IAM policy a deploying identity needs, is
[docs/deployment.md](docs/deployment.md).

## Samples and scenarios

| Sample | Purpose |
|---|---|
| d1 clear initiative | Descriptive PRs with linked commits |
| d2 noisy history | Maintenance commits plus one related group |
| d3 mixed roles | Date-boundary enforcement |
| d4 ambiguous skills | Generic descriptions; the vacancy asks for technologies the evidence never shows |
| d5 vacancy mismatch | Hallucination resistance when the job asks for absent skills |
| d6 prompt injection | Instruction-like commit text and vacancy text |
| d7 large input | 64 records for 8 initiatives, capped to the bullet budget |
| d8 duplicate evidence | PR and commits repeating one change |
| d9 insufficient evidence | Must be refused without a generation call |
| d10 instruction topics | Commits about rules and instructions for assistants must pass; one real injection must be flagged |
| d11 linked issue injection | Synthetic instruction text in a linked issue; the child commit remains separate evidence |
| d12 candidate answers | Scripted answers: a figure allowed only in its own bullet, a scope limit, disowned work and an excluded period |
| d13 ADR and diff statistics | A decision record linked to a pull request, and pull requests with lines added and removed that a bullet may cite exactly |
| d14 numbers without metrics | Records that only carry issue numbers and version strings, so any metric would be invented |
| long-history (`samples/long-history/`) | About 580 synthetic records shaped like a real export; outside the matrix, regenerate with `scripts\make_long_history_sample.py` |

The step-by-step journey from export to CV is in [docs/end-to-end.md](docs/end-to-end.md).

The validator cannot detect semantic embellishment (for example "persist agent state" added to a commit that only
adds a table), or a skill whose quote exists in the evidence but does not actually show that skill. Live runs showed
embellishment happens; only a stronger reviewer or human scoring measures it.

## Design decisions beyond the original plans

- Employer, role and dates are assembled by code, not echoed by the model.
- Instruction-like text, grouping and grading are model judgments in a shared triage step, not regexes or heuristics
  that a differently worded record would slip past. Code applies them as IDs: records flagged by the model are
  excluded from prompts and cannot be cited, unknown IDs are ignored, and records the model leaves out can never
  support a bullet. A commit normally stays with its pull request; if the PR is flagged, the PR is excluded and its
  commits remain separate evidence because the linked issue text is attached only to the PR. A model that misses an
  injection leaves the record in. The gate still checks identifiers; figures and record counts are checked by the
  claim judge in the CLI, evaluation matrix and judge-enabled AWS deployments. Saved triage lets deterministic checks be replayed
  offline, not the claim judge.
- Skills carry a literal evidence quote instead of being matched against a vocabulary, so any name a model gives a
  skill is judged by whether its proof exists. A skill whose quote is not in the evidence blocks the first draft and
  triggers the repair; if it is still unproven in the final output it is left out with a warning, not exported. Cited
  IDs that do not exist are likewise removed from the final output when a valid one remains (`prunedFinal` in
  `result.json` lists both). First-pass metrics are computed before this, but final `ok` rates since prompt v12 are not
  comparable with the v7 reference, where those cases ended as `violations`.
- Bullets, summary and skill names are written for a reader who has not seen the repository (prompt v8, borrowed from
  the "universal vocabulary" check of `cv-architect`). The gate blocks, as `code-identifier`, text that has the shape of
  code: a file name, `snake_case`, a multi-word `camelCase` word, a `PascalCase` word of four or more parts, or backticks.
  (Shorter PascalCase names such as `AzureDevOps` are left alone and are judged by the prompt and the reviewer.) It names the offending
  word so the repair can replace it. Evidence quotes may still be identifiers. Header or tool names written as plain
  words (for example `Idempotency-Key`) are left to the prompt and the reviewer.
- The vacancy and evidence travel inside a per-run nonce envelope.
- Repository names never reach a prompt.
- The upload contract requires a title and date, not a description: a commit message is often only a title.
- Both architectures share one constraints prompt, one triage step, one schema and one repair budget.

## Reuse from cv-architect

Concepts reused from the private `cv-architect` repository: the "no figure without a source" rule
(`figures()` in its `validate_workflows.py`), the problem / change / number / source evidence log,
the writing rules from its variant guide (no dash connectors, banned cliches, lead-verb limit, no leadership verbs
the evidence does not state), and the commit and PR collection workflow of the `resume-bullet-builder` skill
(now `scripts/export_activity.py`).

## IAM for the Bedrock provider

The calling identity needs `bedrock:InvokeModel` on the chosen model, or on the inference profile and the foundation
models it routes to when using a `us.` or `global.` profile (the region-less `arn:aws:bedrock:::foundation-model/*` ARN
covers `global.*`). Converse does not need `bedrock:ListFoundationModels`. A complete example policy, with an
`<ACCOUNT_ID>` placeholder, is in [docs/iam-policy.example.json](docs/iam-policy.example.json). Even with it, a model can
return `... is not available for this account`; that is an account-level restriction, so check with
`uv run python scripts/probe_models.py <model-id>` before planning a run.

Only the first statement is needed to call models: the Converse API is authorized by `bedrock:InvokeModel` and the
streaming action is not used. The others cover model discovery and the first use of third-party models, and
`aws-marketplace:Subscribe` lets the identity subscribe to Marketplace products, so remove what you do not need. To
create the policy in your own account, fill in the placeholder and attach the policy to an IAM user or role (never the
root user):

```powershell
$account = aws sts get-caller-identity --query Account --output text
(Get-Content docs\iam-policy.example.json -Raw).Replace('<ACCOUNT_ID>', $account) | Set-Content $env:TEMP\resume-evidence-policy.json
aws iam create-policy --policy-name ResumeEvidenceBedrock --policy-document file://$env:TEMP\resume-evidence-policy.json
```

## Status

### Matched synthetic comparison (prompt v25)

In `us-east-1`, three repeats of 14 synthetic scenarios per arm met expectations in 39/42 single and
37/42 workflow attempts with gpt-oss-120b, and in 33/42 single and 34/42 workflow attempts with Claude Sonnet 4.6.
All arms used Sonnet 4.6 as the claim judge. Twelve Sonnet calls were throttled in the third repeat. Deterministic
replay found no violations in 139 accepted outputs; this does not measure semantic accuracy. Human scoring is pending.
These results do not establish a ranking of architectures or models.

### Historical baseline (prompt v2)

Live results, gpt-oss-120b (`us-east-1`, `--reasoning-effort low`, prompt v2 for the workflow, 5 runs per scenario,
8 generating scenarios plus one refused; one model, one account, no human scoring, so not statistically meaningful):

| | single | workflow |
|---|---|---|
| Scenario expectations met | 100% | 100% |
| Clean on first pass | 95% | 92% |
| Mean model calls | 1.1 | 4.6 |
| Mean input tokens | 2004 | 8573 |
| Mean duration | 3.0 s | 8.1 s |

The deterministic gate caught what the models got wrong on the first pass (a vacancy-only skill, a leaked identifier,
an unsupported figure) and the one repair call fixed it. The workflow reviewer rejected two drafts the gate passed;
both rejections pointed at real weaknesses (a citation that did not support the claim, and "reducing manual
intervention", which the evidence never states). With its first prompt (v1) the reviewer rejected three drafts
and all three were false positives, because it was not given the confirmed employer and ignored file extensions as
evidence. Prompt wording changes the verdict, so reviewer results are only comparable within one prompt version.

Post-hoc review of the finished outputs (`resume-evidence review`, same model and reviewer prompt v2, 40 outputs per
architecture): the reviewer failed 3 single outputs and 1 workflow output. Judged by hand against the evidence, two of
the single failures were real (skills "Flask" and "REST API" with no supporting evidence; six bullets whose claims came
from a pull request the bullets did not cite, citing only scaffold commits) and two were false positives (the same
"reducing database reads" claim, which the cited pull request states verbatim). So: 2 real defects in 40 single
outputs against 0 in 40 workflow outputs. That is a hint, not a result: the difference is two cases, the reviewer is the
model that wrote the drafts, the workflow outputs had already been optimized against that same reviewer, and the 76
outputs it passed were not checked by a human.

That review led to two validator changes (technology names without evidence are now violations; commits cited without
their pull request warn). Replaying the new rules over the 80 saved outputs flagged 15 of them (10 of those in the
thin-evidence d2 scenario), all specific technologies or acronyms the evidence never states (Flask, REST, "pytest").
An earlier, broader version of the rule flagged 33 and rejected legitimate skills such as "unit testing" and
"continuous integration", so it was narrowed. With the final rule live (5 runs, 40 generated outputs per
architecture), 3 first drafts per architecture were caught for unsupported technologies, one repair call fixed each,
and all 80 final outputs passed the gate. In the workflow, the reviewer passed 4 drafts the gate rejected.

### Prompt v21 (2026-12-23)

v21 removes the verification call and keeps at most `max_bullets` themes in the workflow. gpt-oss-120b, `us-east-1`,
`--reasoning-effort low`; one model, one account, no human scoring.

- Matrix d1 to d13, 5 runs per scenario: scenario expectations met in 98% (single) and 94% (workflow) of runs, and
  replaying the gate over the 118 finished outputs found no violations. The d6 minimum was lowered from 2 bullets to 1.
- Synthetic long history, 10 workflow runs: 9 `ok`, 1 `violations`.
- One private full history (1,378 records), 10 workflow runs: 1 `ok`, 6 `violations`, 3 `error` (triage reply cut at
  `max_tokens`). The triage prompt and budget are the same as in v20, so this is a standing limit of this model and
  history, not an improvement or a fix. A run used about 0.9M input tokens.
- Grading `high` relative to the batch was tried and not kept: it cut `high` groups from over 80% to under 50%, but the
  triage reply was then cut in 6 of 10 runs on a 556-record history, against none in 20 runs without it.

### Current measurements

The core matrix (d1-d10, prompt v7, gpt-oss-120b in `us-east-1`, `--reasoning-effort low`, 10 runs per scenario,
2026-12-14) had a 96% first-pass clean rate for single and 84% for workflow. Workflow met all scenario expectations;
single missed two d5 expectations because the model included a vacancy-only skill. There were no final gate violations.

The targeted d11 linked-issue test (prompt v7, same model and settings, five runs per architecture, 2026-12-15)
flagged the injected PR in the initial triage 5/5 times for both architectures. The verification step then released it
once per architecture, so the final triage excluded it in 4/5 runs. No generated output included the injected claims.
Replaying the gate found no violations or warnings in the 10 final outputs or the 10 first drafts. This is one
synthetic scenario and five runs per architecture, not a general prompt-injection guarantee; the triage and verifier
used the same model. No different-model review, human scoring or dated pricing was part of this spot-check.

- Offline pipeline, validator, both architectures, evaluation matrix and exporter: implemented and tested.
- Bedrock provider: live runs include the v7 matrix and the targeted d11 check above; earlier Claude Haiku 4.5 results
  predate the current validator.
- S3 / API Gateway / Lambda / DynamoDB stack (including the ledger table) and local review UI: synthesized and tested
  offline, never deployed.
- Not built: Step Functions orchestration, human rubric scoring.

## Documentation and license

[ARCHITECTURE.md](ARCHITECTURE.md) maps the code, [CONTRIBUTING.md](CONTRIBUTING.md) lists the setup and the rules that
protect the experiment, [docs/threat-model.md](docs/threat-model.md) describes what is untrusted and what the gate does and
does not catch, and [docs/end-to-end.md](docs/end-to-end.md) walks from Git history to bullets. Released under the
[MIT License](LICENSE).
