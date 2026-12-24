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
with every score, verdict and reviewer reason, and a Markdown table, to `results/detectors/`. Pass `--price-input`,
`--price-output`, `--price-grounding` and `--price-date` with rates read from the AWS pricing page to record a cost
estimate. `--detectors gate` runs without AWS.

## Reading the results

- The gate and the grounding check see only the cited records; the reviewer sees every evidence group, as in the
  pipeline.
- The reviewer prompt also fails a draft for reasons other than support, such as a bullet that only reports
  maintenance. Read its reasons before counting a flag as a detection.
- Several constructed defects target rules the gate already has, so compare the detectors by kind of defect, not by a
  single total.
- The set is small and synthetic. It shows examples and counts, not a general ranking of the three approaches.
