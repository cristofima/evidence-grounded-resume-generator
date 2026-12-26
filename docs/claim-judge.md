# The claim judge

The gate (`validation/gate.py`) checks what code can verify exactly. What a text claims has no fixed format, so a model
reads it: **figures, leadership, scope, lengths of experience, cliches and record counts**. The judge replaces the word
lists and the number match the gate had before.

## What it does

- It runs in the CLI and the evaluation matrix, on the first draft and on the final output: each bullet, the summary and
  each skill group, against the records it cites and what the user or the candidate confirmed (at most 60,000 characters
  per claim)
- For each claim it finds, it copies the passage of the evidence that states the same thing; code checks that the quote
  is really there
- **Figures, leadership, lengths of experience and record counts block.** On the first draft they go back to the model
  in the one repair or revision call
- **Scope and cliches only warn**: review the `warning:` lines of `generate`, or the `warnings` of `result.json`
- A professional summary that still has a blocking finding is **left out** with a warning, so a doubtful summary is not
  exported and does not stop the rest of the CV. A bullet or skill group with one ends the run as `violations`
- If its call fails, the run ends as `error` and nothing is exported
- The default model is Claude Sonnet 4.6 (`--judge-model-id` changes it), so `generate` and `evaluate` on Bedrock call
  it even when another model writes
- The serverless path has no judge yet; its results and exports carry a `not-judged` warning

## Measurements (2026-12-24 and 25, us-east-1)

Held-out synthetic cases, 5 runs each. Limits, fixed before the first run: no missed figure or leadership claim, at most
1 other miss, at most 10% false positives.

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

In the last judge run the judge blocked no final output and left out the summary in 3 of 75. The workflow failures left
were the writer's (bullets merged below the scenario minimum, a dash, no bullets) and one invalid `skills` reply; why
the merged bullets appear more often than in the control is not known. This does not establish parity against the
control. The run was made on a dirty checkout before the feature commits, and warnings were not adjudicated. The judge cost
about $1.5 for that run of 84 records, at an assumed $3.30 and $16.50 per million tokens.

Offline replay on the feature branch found no deterministic violations in the 75 accepted outputs. Their first drafts
had six deterministic violations. This replay does not validate the judge's semantic findings.

## Reproduce

```powershell
uv run python scripts\validate_judge.py --cases samples\claims\judge-holdout-writer.json `
    --profile resume-evidence --model-id us.anthropic.claude-sonnet-4-6 --runs 5
```

`samples/claims/judge-dev.json` was used to adjust the prompt; `judge-holdout.json` is the 40-case set.

To run the number-collision regression cases from their cited synthetic records:

```powershell
uv run python scripts\validate_judge.py --figure-claims samples\claims\collision-claims.json `
    --profile resume-evidence --model-id us.anthropic.claude-sonnet-4-6 --runs 5
```

A detection must match the expected category. The report counts warning and blocking runs separately, and an evaluation
with failed calls or a missed threshold exits nonzero after saving its results. `scripts/revalidate.py` replays only the
deterministic gate; it does not repeat or adjudicate the judge's semantic findings.
