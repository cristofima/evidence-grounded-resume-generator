# The claim judge

The gate (`validation/gate.py`) checks what code can verify exactly. What a text claims has no fixed format, so a model
reads it: **figures, leadership, scope, lengths of experience, cliches and record counts**. The judge replaces the word
lists and the number match the gate had before.

## Current baseline: v25

PR #56 merged into `main` on 2026-12-26 (`15ade6d`). The merged version uses the v23 judge prompt and the v25
theme analyst prompt. In the latest full synthetic matrix, single met **70/70** expectations and workflow met
**66/70**. No final output was blocked by the judge, and deterministic replay found no violations in the 127
accepted outputs. Those results do not establish semantic accuracy or satisfy the all-expectations criterion.
Issues #53 and #55 remain open. The measurements below retain the earlier versions for comparison.

## What it does

- It checks schema-valid first drafts and final outputs in CLI and judge-enabled AWS generation and in evaluation: each bullet, skill group,
  and the summary. It uses cited records and applicable confirmed facts, capped at 60,000 evidence characters per
  item. The summary uses the bullets' citations and cannot borrow a figure confirmed for just one evidence group.
- The model judges whether evidence supports a figure, leadership claim, or statement of scope. Code checks that the
  supporting quote's words occur in sequence in the evidence, ignoring case and punctuation. That check does not
  prove that the quote supports the claim.
- **Unsupported figures and leadership claims block.** Lengths of experience and record counts block regardless of
  support. First-draft blockers feed the one repair or revision call.
- **Unsupported scope and cliches only warn**: review the `warning:` lines of `generate` or the `warnings` of `result.json`.
- A professional summary that still has a blocking finding is **left out** with a warning, so a doubtful summary is not
  exported and does not stop the rest of the CV. A bullet or skill group with one ends the run as `violations`
- If its call fails, the run ends as `error` and nothing is exported
- The default model is Claude Sonnet 4.6 (`--judge-model-id` changes it), so `generate` and `evaluate` on Bedrock call
  it even when another model writes
- AWS deployments with `bedrockJudgeModelId` apply the same judge to `single`, in-process `workflow`, and ledger-free
  Step Functions jobs. The export worker also checks browser edits against the original job snapshot. A candidate-edited
  summary with a blocking finding must be corrected or removed; only generated summaries may be omitted automatically.
  Legacy gate-only jobs carry `not-judged`. The CLI measurements below do not measure the web path.

## Historical measurements (2026-12-24 to 26, us-east-1)

### Development runs (December 24 and 25)

Synthetic cases, five runs each. The holdout limits were fixed before the first run: no missed figure or leadership
claim, at most one other miss, and at most 10% false positives.

| Set | Model | Missed defects | Passing texts blocked |
|---|---|---|---|
| 40 short technical cases | gpt-oss-120b, reasoning effort medium | 7 of 22 | not measured (4 of 18 flagged) |
| 40 short technical cases | Claude Sonnet 4.6, final prompt | 0 of 22 | 1 of 18 |
| 16 cases in the writer's style | Claude Sonnet 4.6, final prompt | 0 of 6 | 0 of 10 |
| 12 collision claims (`collision-claims.json`), 5 runs | Claude Sonnet 4.6, final prompt | 0 of 8 | 0 of 4 |

The collision claims are not blind: several are also development cases. Across five repeats, the judge blocked all 40
defect attempts and none of the 20 control attempts. The saved run used an intermediate case file; the command below
rebuilds the cases from the versioned fixture with the production evidence formatter. This is a regression test set,
not an estimate of how often writers invent a figure. The writer-style set was added after the short set missed what
happened on real writer output. It received scope or cliche warnings on 6 of its 10 passing texts, failing the original
10% limit, which counts warnings. The short set is no longer blind: the prompt changed after it had been run. Both sets
were written by an AI assistant.

Live matrix, d1 to d14, gpt-oss-120b writing:

| Setting | Runs per scenario | Expectations met, single | Expectations met, workflow |
|---|---|---|---|
| Every finding blocks | 1 | 57% | 50% |
| Every finding warns | 1 | 100% | 100% |
| Facts block, scope and cliches warn | 3 | 93% | 86% |
| Same, and a flagged summary is left out | 3 | 98% | 88% |
| Control: word lists in the gate, same hour as the third row | 3 | 98% | 98% |

In the three-repeat development run with summary omission, the judge blocked no final output and omitted 3 of 75
summaries. The remaining workflow failures came from generation (too few bullets, a dash, no bullets) and one invalid
`skills` reply. The cause of the more frequent bullet merging compared with the control is unknown. This does not establish parity against the
control. The run was made on a dirty checkout before the feature commits, and warnings were not adjudicated. The judge cost
about $1.5 for that run of 84 records, at an assumed $3.30 and $16.50 per million tokens.

Offline replay on the feature branch found no deterministic violations in the 75 accepted outputs. Their first drafts
had six deterministic violations. This replay does not validate the judge's semantic findings.

The old matrix retained four blocking phrases from three omitted summaries, but not the full final summaries. None
of the three phrases tagged as figures ("faster releases", "replaced custom components", and "adding observability and
idempotency safeguards") states a quantity. "Managed scheduling" describes the use of a managed scheduler, not
leadership; the cited PR records the migration to EventBridge Scheduler. These are category errors in the saved
findings, not evidence that the full omitted summaries were grounded.

The saved scope warnings also include both kinds of error. In d1, `pr-180` describes CloudWatch dashboards and
alarms but does not establish production use, so the warning on "in production" is supported. The warning on
"serves retrieval-augmented answers" is a false positive: `pr-171` says exactly that. In d12, the warnings on
"no live users yet" identify a phrase absent from both flagged bullets and present in the candidate's scope
statement. These examples are an adjudicated subset, not an error rate for the old matrix.

### Fixed holdout (2026-12-26, us-east-1)

The maintainer reviewed the labels and limits in `samples/claims/judge-holdout-pr56.json` before the first run.
Both judges used the same prompt (`a5b12fed741c`), 24 synthetic cases, five repeats and batches of six. A case counts
as missed if any repeat lacks the expected category. Any warning or block counts against a control.

| Judge | Figure or leadership misses | Other misses | Controls flagged | Verdict |
|---|---:|---:|---:|---|
| Claude Sonnet 4.6 (US profile) | 0 | 1 | 0 of 12 | Pass |
| gpt-oss-120b (medium reasoning) | 1 | 1 | 1 of 12 | Fail |

Both judges blocked the unsupported repository count in every repeat, but Sonnet assigned the expected category
in only one repeat and gpt-oss in four. GPT-OSS never flagged the amount claimed as halved and warned twice on a
supported statement about support staff. There were no provider errors. Sonnet used 29,100 input and 3,740 output
tokens; gpt-oss used 23,440 input and 24,831 output tokens. Each made 20 calls. No verified USD cost was recorded.

The separate v22 collision regression run from the versioned fixture blocked all 40 defect attempts in the expected
category and neither blocked nor warned on the 20 controls. It made 10 Sonnet calls with no provider errors, using
13,905 input and 1,601 output tokens. Neither set measures how often resume drafts contain unsupported claims.

### Matched matrix (2026-12-26, us-east-1)

Both arms used gpt-oss-120b as writer (`prompt` structured mode, low reasoning), the same 14 synthetic scenarios,
and five runs per scenario and architecture. The clean checkouts were `e884b3d` (v21 control) and `833b0a2`
(v22 with the Sonnet 4.6 judge).

| Arm | Single expectations met | Workflow expectations met | Single first-pass clean | Workflow first-pass clean |
|---|---:|---:|---:|---:|
| v21 control | 69/70 | 63/70 | 88% | 71% |
| v22 with judge | 69/70 | 64/70 | 88% | 69% |

Both arms failed the all-expectations criterion. Similar totals do not mean identical outcomes: in v22 single, the
judge blocked a d10 bullet for an unsupported figure ("multi-path escalation"), even though the cited
`commit-8022` explicitly describes three escalation paths. The v22 d12 summary omission is different: the candidate
confirmed the release time for `pr-501`, but the summary is not allowed to reuse a group-specific figure. The other
v22 expectation failures were in workflow: five outputs fell below the bullet minimum, and one run returned an
invalid skills reply after retry. Workflow includes one run with no bullets in those five.

The v22 deterministic replay found no violations in 127 accepted outputs. That is not a semantic replay. A manual
review of all 102 final scope and style warnings found 46 defensible, 54 either grounded or misclassified, and two
that named a phrase absent from the flagged item. This review does not measure missed claims.
The v21 control made 512 calls (1,323,577 input and 265,972 output tokens). V22 made 940 calls (2,004,267 input and
295,863 output tokens), including 654,804 judge input and 28,028 judge output tokens. These runs did not record prices.

### Unspecified plurality (v23)

The shared judge prompt now distinguishes unspecified plurality from a quantity asserted by the resume text. Evidence
that gives an exact count does not turn a phrase like "multiple recovery paths" into a numeric claim. Assertions such
as "three recovery paths" or "halved the recovery time" still need evidence for the stated amount.

Sonnet 4.6 (`us-east-1`, prompt hash `6565b3859da3`) did not block the original d10 bullet in any of five repeats.
It blocked all 10 attempts with unsupported amounts in the regression set and did not flag the other two controls.
The exact d10 bullet still drew a style warning in every repeat, so the focused set failed its unchanged zero-flags
threshold. The separate approved holdout and collision suite both passed under v23 with their original limits.
The holdout rerun is a regression check, not a new blind evaluation.
In the v23 reruns, Sonnet used 29,940 input and 3,975 output tokens for the approved holdout (20 calls), and 14,325
input and 1,492 output tokens for the collision fixture (10 calls). It flagged no controls in either set.

In the d10-only end-to-end run (gpt-oss-120b writer, low reasoning, prompt mode, Sonnet 4.6 judge, five repeats per
architecture), all 10 runs ended `ok` and the deterministic replay found no final violations. Single met the scenario
expectations in 5/5 runs and workflow in 4/5; its remaining miss produced one bullet instead of the required two.
No figure finding was recorded in the d10-only run.

The full v23 matrix used the same writer, judge, settings, scenarios, and run counts as the matched matrix above,
from clean commit `157dedb`. Single met 70/70 expectations and workflow met 64/70, against 69/70 and 63/70 in the
earlier v21 control. The control was not rerun alongside v23. The six workflow misses were all below the bullet
minimum (one in d10 and five in d14). Each architecture had 65 `ok` runs and five expected refusals. No final
output was blocked by the judge, and deterministic replay found no violations in the 130 accepted outputs.

First-pass clean rates were 89% for single and 71% for workflow. Two workflow first drafts had figure findings;
the saved results retain their codes but not the individual findings. A manual review of all 80 final warnings
(51 scope, 29 style) found 35 defensible and 45 grounded or misclassified. This audit does not measure missed claims.
The six short outputs already had too few themes before writing: d10 grouped the response rules with the automated
checks; d14 merged payment timeouts and tax-provider recovery and left out checkout test stabilization. No minimum
was lowered to compensate.

V23 used 937 calls, 2,003,957 input tokens and 294,070 output tokens, including 667,940 judge input and 26,055 judge
output tokens. Estimated token cost: **USD 3.00** (USD 2.63 judge and USD 0.36 writer and workflow reviewer, rounded separately).
Rates checked on 2026-12-26: [AWS Price List, US East (N. Virginia)](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/us-east-1/index.json)
lists gpt-oss-120b at USD 0.15 input and USD 0.60 output per million tokens; [Amazon Bedrock pricing](https://aws.amazon.com/bedrock/pricing/)
lists Claude Sonnet 4.6 US cross-Region inference at USD 3.30 input and USD 16.50 output per million tokens. This is
an estimate from reported token usage and public rates, not an AWS bill.

### Theme selection (v24 and v25)

The analyst prompt distinguishes work that must be combined to deliver one outcome from changes that can ship
independently. A feature stays with its routine tests, but an independently useful verification mechanism can be a
separate theme. This changes the analyst, not the judge or the scenario minimums.

In five repeats each of d10 and d14 per architecture, v24 met 10/10 single and 6/10 workflow expectations. V25
met 10/10 in both architectures. In the v25 focused run, all 20 accepted outputs passed deterministic replay. The
focused scenarios informed the prompt change, so this is a regression check, not a blind result.

The full v25 matrix ran from clean commit `ad924bf` on the same 14 scenarios and settings as v23. Single met
70/70 expectations and workflow met 66/70. D14 passed all five workflow repeats. The remaining workflow misses
were merged themes in one d10 run, two d12 skills replies that failed schema validation after retry, and one d7
run with no bullets after revision. None was a final claim-judge block. Deterministic replay found no violations
in the 127 accepted outputs. The all-expectations criterion remains unmet.

| V25 metric | Single | Workflow |
|---|---:|---:|
| First-pass clean | 89% | 68% |
| Model calls | 342 | 585 |
| Mean duration per generated run | 9.49 s | 17.96 s |
| Input / output tokens (all models) | 626,727 / 87,135 | 1,357,178 / 199,944 |
| Input / output tokens (judge only) | 318,067 / 12,848 | 334,861 / 12,374 |
| Final scope / style warnings | 30 / 24 | 21 / 6 |

The v25 final warnings were not adjudicated. The matrix cost approximately **USD 2.93** at the AWS rates checked
on 2026-12-26 above: USD 2.57 for the judge and USD 0.36 for the writer and workflow reviewer. This is an estimate,
not a bill. The v21 control ran alongside v22, not alongside v25; the comparison does not isolate the judge from
later analyst changes. None of these runs compares different writers or includes blind human scoring.

## Reproduce

Run these commands from the repository root in PowerShell with the `resume-evidence` AWS profile configured.
They use the current checkout; to reproduce a historical prompt, use its corresponding version. The holdout commands
on v25 use the same judge prompt as v23, not the original v22 judge prompt.

```powershell
uv run python scripts\validate_judge.py --cases samples\claims\judge-holdout-pr56.json `
    --profile resume-evidence --model-id us.anthropic.claude-sonnet-4-6 --runs 5
uv run python scripts\validate_judge.py --cases samples\claims\judge-holdout-pr56.json `
    --profile resume-evidence --model-id openai.gpt-oss-120b-1:0 --reasoning-effort medium --runs 5
```

`samples/claims/judge-dev.json` was used to adjust the prompt; `judge-holdout.json` is the original 40-case set and
`judge-holdout-writer.json` is the original writer-style set.

To run the number-collision regression cases from their cited synthetic records:

```powershell
uv run python scripts\validate_judge.py --figure-claims samples\claims\collision-claims.json `
    --profile resume-evidence --model-id us.anthropic.claude-sonnet-4-6 --runs 5
```

A detection must match the expected category. The report counts warning and blocking runs separately, and an evaluation
with failed calls or a missed threshold exits nonzero after saving its results. `scripts/revalidate.py` replays only the
deterministic gate; it does not repeat or adjudicate the judge's semantic findings.
For matrix runs, `--keep-outputs` saves `firstPassViolations` with the first draft, including the text of the
blocking findings rather than just their category codes. Without that flag the detailed first-pass findings are not saved.

To reproduce the focused d10 check, including the strict warnings threshold:

```powershell
uv run python scripts\validate_judge.py --cases samples\claims\judge-d10-regression.json `
    --profile resume-evidence --model-id us.anthropic.claude-sonnet-4-6 --runs 5
```
