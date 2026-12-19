# Contributing

This is a proof of concept for evidence-grounded resume generation on Amazon Bedrock, plus a controlled comparison of a
single call and a fixed multi-step workflow. Issues and pull requests are welcome; please read the rules below first, because
some of them protect the comparison itself.

## Set up

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/). Node.js is needed only for the CDK code in `infra/`.

```powershell
uv sync
uv run pytest -q                  # offline, no AWS credentials; keep it green
uv run ruff check .               # lint, as CI runs it
uv run mypy src scripts           # types, as CI runs it
Set-Location infra; npm ci; npm run synth; Pop-Location   # CDK template, no deployment
```

The offline suite uses a deterministic simulated provider. It proves the harness, never model quality. Live Bedrock runs are
optional and are described in the [README](README.md) and [docs/end-to-end.md](docs/end-to-end.md).

## Synthetic data only

The repository is public. Only synthetic data may be committed: repository aliases such as `repo-alpha`, no real employers,
people, hostnames or URLs (use `example.invalid`). Real exports, `alias-map.json`, `results/`, `private-exports/` and PDFs are
gitignored; never force-add them. Never write an AWS account ID, access key or profile secret into a file (the IAM policy
example uses `<ACCOUNT_ID>` on purpose).

## Rules that protect the experiment

1. **The model never supplies facts.** Employer, role and dates come from the user. A model may not introduce a company, metric,
   percentage, duration, team size, repository name, URL, hash or evidence ID.
2. **Deterministic code decides what is exportable.** A model reviewer may add findings; it never overrides the gate.
3. **Shared prompts and steps change for both architectures or neither.** Both share one constraints prompt, one triage step,
   one schema, one validator and one repair budget. When any prompt text changes, bump `PROMPT_VERSION` in
   `generation/prompts.py` and in the first line of `generation/prompt_files/constraints.txt` (a test checks they match).
4. **A validator rule is replayed before it ships.** Run `scripts/revalidate.py` over saved live outputs and adjudicate every
   flag by hand. Pair each new rule with a test that it fires and a test of a legitimate nearby input that it must not block.
5. **Never log or persist prompts, evidence text or model outputs** beyond the gitignored `results/` folder.
6. **Judgment stays with the model, control stays with code.** Do not rebuild "what reads like an instruction" or "which
   records belong together" as keyword or regex lists in product code.
7. **Report honestly.** State how many runs, which model and what was not measured. Do not present a handful of runs on one
   model as a general finding.

## Adding a scenario

Add `<name>.activity.json` and `<name>.scenario.json` under `samples/` (synthetic data only). Do not edit an existing scenario
casually: saved results and the README refer to them.

## Pull requests

Work on a `feature/*` branch and open a pull request into `main`. CI runs lint and type checks in parallel, then the offline
tests, when `src/`, `tests/`, `scripts/`, `samples/`, `pyproject.toml`, `uv.lock` or the workflow change. Commits follow
[Conventional Commits](https://www.conventionalcommits.org/) (subject at most 72 characters, one commit per scope, a
`Part-of: #n` or `Closes #n` footer naming the issue), and each commit should pass the offline suite on its own.

Do not deploy the AWS stack as part of a pull request.
