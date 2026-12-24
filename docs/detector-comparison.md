# Comparing detectors of unsupported claims

`scripts/compare_detectors.py` runs three detectors over the same labelled claims and counts what each one flags:

| Detector | What it reads | A claim is flagged when |
|---|---|---|
| Deterministic gate | The claim wrapped in a one-claim output | `validate_output` reports a violation |
| Guardrails contextual grounding check, Classic and Standard | The cited records and the candidate statements about them | The grounding score is below 0.7 |
| Model reviewer (Claude Haiku 4.5 by default) | All the scenario's evidence groups and the one-claim draft | Most of the 3 runs return `fail` |

The claims are in [`samples/claims/grounding-claims.json`](../samples/claims/grounding-claims.json): 23 supported and 32
with a labelled defect, over the synthetic scenarios. Each one says whether a saved model run wrote it (`output`,
possibly shortened) or it was written for this test (`constructed`).

## Requirements

- AWS credentials with the actions in [iam-policy.example.json](iam-policy.example.json), including the Guardrails
  statement
- A Region with the Standard tier of the grounding check; the script uses `us-east-1` and the guardrail profile
  `us.guardrail.v1:0`
- Access to the reviewer model (`scripts/probe_models.py`)

## Run it

From the repository root, in PowerShell (adapt the path separators for Linux or macOS):

```powershell
uv sync
uv run python scripts\compare_detectors.py --profile resume-evidence
```

The script creates one guardrail per tier and deletes both when it ends, also when a call fails. It writes a JSON file
with every score, verdict and reviewer reason, and a Markdown table, to `results/detectors/`; after a failed call it
writes what it had, marked `"complete": false`. Pass `--price-input`, `--price-output`, `--price-grounding` and
`--price-date` with rates read from the AWS pricing page to record a cost estimate; without the price of a billed
detector the estimate is `null`. `--detectors gate` runs without AWS.

## Results (2026-12-24, us-east-1)

One run of the gate and of each grounding tier, three of the reviewer per claim. Threshold 0.7, set before the run.

| Flagged / checked | Gate | Grounding, Classic | Grounding, Standard | Reviewer, adjudicated |
|---|---|---|---|---|
| Supported claims (false positives) | 0/23 | 0/23 | 0/23 | 6/23 |
| Wrong citation | 0/5 | 5/5 | 5/5 | 5/5 |
| Technology not shown | 0/5 | 4/5 | 4/5 | 5/5 |
| Unsupported outcome | 0/6 | 4/6 | 0/6 | 1/6 |
| Skill not shown | 0/5 | 3/5 | 5/5 | 5/5 |
| Overstated scope | 0/4 | 2/4 | 2/4 | 4/4 |
| Added figure | 3/4 | 3/4 | 4/4 | 4/4 |
| Unsupported leadership | 2/3 | 1/3 | 1/3 | 3/3 |
| All defects | 5/32 | 22/32 | 21/32 | 27/32 |

- **The raw reviewer verdict was `fail` for all 55 claims.** A one-claim draft breaks its completeness and style rules (no
  summary, one bullet only, no stated result), so the verdict says nothing about support. The reviewer column counts a
  claim only when a reason says the claim, its citation or its quote is not backed by the evidence.
- **Its 6 false positives** were `s04` (a leadership verb that is not one), `s16` (a figure the candidate had confirmed)
  and all four supported skills, `s20` to `s23` (quotes it wrongly called missing or not verbatim).
- **The adjudication was done by an AI assistant** reading every reason, and no person has checked it yet. The labels of
  `e05`, `e06`, `k02` and `s16` are debatable and were kept as first proposed.
- **Classic and Standard differ most on unsupported outcomes** (4/6 against 0/6). Standard tier allows reasonable
  inferences; here that let every added outcome pass.
- **The grounding margin is thin.** The lowest supported claim scored 0.75 in Classic.
- **The grounding source is the text the gate reads**, in lower case. An earlier run with a shorter source, without
  record status, diff stats or linked issues, gave the same counts with different scores.
- **A skill was sent to the grounding check as a sentence**, "The work demonstrates this skill: X". Another wording
  could score differently.

Usage: 110 grounding text units ($0.011 at $0.10 per 1,000, AWS pricing page read 2026-12-24), and 470,667 input and
20,212 output tokens of Claude Haiku 4.5. The Haiku price was not read from an AWS page, so no reviewer cost is stated.

## Reading the results

- The gate and the grounding check see only the cited records; the reviewer sees every evidence group, as in the
  pipeline.
- The reviewer prompt also fails a draft for reasons other than support, such as a bullet that only reports
  maintenance. Read its reasons before counting a flag as a detection.
- Several constructed defects target rules the gate already has, so compare the detectors by kind of defect, not by a
  single total.
- The set is small and synthetic. It shows examples and counts, not a general ranking of the three approaches.
