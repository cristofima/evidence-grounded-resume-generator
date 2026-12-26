# End-to-end guide: from Git history to CV bullets

This is the whole journey of the proof of concept, in order. Every step says what goes in, what comes out and where it can
stop. Use only your own repositories, and keep real exports in a gitignored folder (`private-exports/`, `exports/` or
`results/`); only synthetic data belongs in `samples/`.

| # | Step | Command | Output |
|---|---|---|---|
| 1 | Collect | `scripts\export_activity.py` | one `repo-*.activity.json` per repository, `manifest.json`, private `alias-map.json` |
| 2 | Read the manifest | open `manifest.json` | warnings: cuts, empty or failed repositories |
| 3 | Check | `resume-evidence check` | record count, date range, records per repository |
| 4 | Write the scenario | a `.scenario.json` file | employer, role and dates, which the model never supplies |
| 5 | Generate | `resume-evidence generate` | `result.json` and, only if the gate passes, `cv.md` |
| 6 | Review | read `result.json` | violations, warnings, triage, cost |

## 1. Collect

Requirements: `git` on the path and, for pull requests and issues, the GitHub CLI signed in (`gh auth login`; check with
`gh auth status`). Without `--with-prs` only commits are exported and `gh` is not needed. Nothing leaves your machine in
this step.

```powershell
uv run python scripts\export_activity.py --repo C:\work\repo-one --repo C:\work\repo-two `
    --author "me@example.com" --since 2026-01-01 --with-prs --gh-user <gh-login> --out-dir private-exports\my-run
```

- `--author` is a git pattern; pass it once per address or name you have committed with (case and display names differ
  between machines). Without it the script uses `git config user.email` of the first repository, and silently misses
  commits made under other addresses.
- `--gh-user` picks the gh account. `--gh-author` is the login of the pull request author when it is not that account.
- A single repository must stay under 640 records for one run (step 5). Export per repository or narrow `--since`.
- Use `--no-cache` to refetch merged pull request details; otherwise they are cached under `<out-dir>\.cache\`.
- `--adr-path docs/adr/*.md` (repeatable) also exports the ADRs you added, with the pull request they came in.

### Several folders and stages

The repositories can live anywhere. Name each one with `--repo`, point `--root` at a folder that holds several (it
searches two levels down, and `--exclude` skips folder names), or mix both; one run reads them all and gives each a
stable alias (`repo-a`, `repo-b`, ...) kept in `alias-map.json`.

To collect in stages, for example one employer's folder today and another's next week, run the script again into the
**same** `--out-dir` with `--keep-existing`:

```powershell
uv run python scripts\export_activity.py --root C:\work\acme --since 2026-01-01 --with-prs --out-dir private-exports\my-run
uv run python scripts\export_activity.py --repo D:\clients\web --since 2026-03-01 --with-prs --out-dir private-exports\my-run --keep-existing
```

- `--keep-existing` leaves the files of the other repositories alone and keeps their entries in `manifest.json`;
  running a repository again replaces only its own file and entry. Each entry records the `since` and `until` it was
  exported with, so stages can use different windows.
- Without it, a run deletes every `repo-*.activity.json` it did not write, so a folder never mixes in old data. A second
  run into the same folder without the flag therefore removes the first stage's files.
- Do not give each stage its own `--out-dir`. Each folder has its own alias map, so two stages both name their first
  repository `repo-a`, and loading the files together merges two repositories under one alias.
- Keep `alias-map.json` between stages: it is what makes the aliases stable. It holds real repository names, so it stays
  private like the exports.

## 2. Read the manifest

`manifest.json` lists each repository with `status` (`exported`, `empty`, `skipped`, `failed`) and warnings. Look for:

- `commit message(s) cut` / `pull request description(s) cut at 5000 characters`: the upload schema's limit; everything
  below it is kept whole. File lists and comments are not collected.
- `linked issue(s) beyond 5 per pull request were left out`: some linked issues are not evidence.
- `ADR(s) added by other authors were left out`: only with `--adr-path`; they are context, not your work.
- `no merged pull requests by '<author>' although the repository has some`: wrong `--gh-author` or `--gh-user`.
- `no GitHub origin remote`: pull requests and issues were skipped for that repository.

## 3. Check

```powershell
uv run resume-evidence check --activity private-exports\my-run\repo-a.activity.json
```

Validates the files against the upload schema without any model call. A folder is accepted too, but see the limit below.

## 4. Write the scenario

```json
{ "company": "Example Corp", "role": "Software Engineer", "start": "2026-04", "end": "Present" }
```

Optional: `vacancy` (text of the job, treated as untrusted), `user_figures` (numbers you confirm are true),
`focus` (your own one-line positioning: what the product is and the emphasis you want; it guides the choice and order
of themes and never supplies a fact), `max_bullets`, `max_clusters` (groups the writing steps see, default 24) and
`max_triage_batches` (raises the 8-call cost guard).
`max_bullets` is a hard maximum, not a target: unset, it is about one bullet per month of the period (at least 4, at
most 12, the largest value allowed). The agents write one bullet per distinct accomplishment, merge only the changes of
one initiative, keep the strongest when there are more, and you choose which to use. The employer, role and dates in
the CV come from this file.

## 5. Generate

```powershell
uv run resume-evidence generate --activity private-exports\my-run\repo-a.activity.json `
    --scenario my-role.scenario.json --strategy single --out private-exports\my-run\cv-a
```

What the app does after the export:

1. **Load and validate** the records and keep those inside the scenario period.
2. **Triage** (one shared model call per batch of at most 80 records, in parallel): flags instruction-like text, groups
   records into initiatives and grades their quality. Pull requests stay whole with their commits. A period that needs
   more than 8 triage calls (about 640 records) is refused with the real count, never cut silently; set
   `max_triage_batches` in the scenario to run a longer history knowingly, or export per repository. Flagged records are
   excluded and their IDs are listed in the output warnings.
3. **Themes and writing**: `single` does everything in one call; `workflow` runs the theme analyst (groups of several
   pull requests become one accomplishment, with its system, stage, decision and result, plus a thesis and the
   lifecycle stages with no evidence), skills, relevance, writer and reviewer as fixed steps (`--reviewer-model-id`
   makes the reviewer another model). The workflow keeps at most `max_bullets` themes and warns about lifecycle stages
   with evidence but no bullet. Both share the constraints prompt and the gate. The analyst's themes are saved in
   `result.json` under `themes`; with `--ledger`, the stable themes of the ledger come first (see below).
4. **Gate** (`validation/gate.py`): deterministic checks. Every bullet and skill must cite real evidence IDs; no URL or
   hash; no dash connectors or repeated lead verbs. The [claim judge](claim-judge.md) also blocks unsupported figures
   and leadership, lengths of experience and record counts, and warns about scope and cliches. One repair attempt is
   allowed; a summary that stays unsupported is left out.
5. **Export** `cv.md` only when the status is `ok`.

For the browser equivalent, see [Verify the journey](deployment.md#verify-the-journey). In a judge-enabled deployment,
validate edits after inspecting the evidence and applying any saved candidate answers with a new generation. If the
judge blocks an edited summary, correct or remove it before exporting. The original draft does not authorize later edits.

Exit code: 0 `ok`, 2 violations or error, 3 insufficient evidence (refused with no generation call).

For a real run, use a Bedrock provider and keep the settings you will compare later:

```powershell
$env:AWS_PROFILE = "resume-evidence"
uv run resume-evidence generate --provider bedrock --model-id openai.gpt-oss-120b-1:0 --reasoning-effort low ...
```

Your records are sent to the model you choose. Do not use a repository you are not allowed to share with that
account (an employer's private repository, for example) without permission.

Without `--provider bedrock` the simulated provider runs. It proves the harness, never quality: its writer repeats one
lead verb, so a simulated run over a large history can end as `violations` even when the harness works.

### Keep a ledger and answer questions

The commits cannot say everything a strong bullet needs: the result you measured, whether a system is in production or
a reference implementation, whether work was really yours, or months you spent elsewhere. Add `--ledger` to keep what
one run learns for the next:

```powershell
uv run resume-evidence generate ... --ledger private-exports\my-run\ledger.json   # run 1: triage, questions
uv run resume-evidence questions --ledger private-exports\my-run\ledger.json      # what is pending
uv run resume-evidence answer --ledger private-exports\my-run\ledger.json         # one line per question
uv run resume-evidence generate ... --ledger private-exports\my-run\ledger.json   # run 2: uses the answers
```

- **Triage cache.** The ledger keeps the triage per record, keyed by a hash of what the triage reads, the model, a
  hash of the exact triage prompt and the vacancy. A rerun over an unchanged history makes no triage
  call; a new or edited record is triaged alone. Records outside the current period keep their entries, so you can add
  one month at a time. A change to the writing rules does not discard the cache: the triage, clarify and
  themes steps receive only the data rules, not the writing constraints.
- **Themes.** Every eligible group gets a theme (`t-1`, `t-2`, ...) that keeps its ID across runs while the initiative
  grows, even months later. Code places a group whose records already belong to a theme, so a new triage that regroups
  records keeps the themes; a shared step (both architectures) asks the model only about groups with no known record,
  to continue a known theme or open a new one. The writing steps see each group's `themeId`, theme name and system as
  context; `result.json` lists every theme under `ledgerThemes` and the themes each bullet cites under `bulletThemes`.
- **Questions.** After the themes a shared step (both architectures) reads only the groups with a record it has not
  seen before and asks only what the evidence leaves unclear: at most two questions per group and 12 per run, each tied
  to a real record and of one kind: `figure`, `scope`, `attribution` or `period`. A question is never asked twice.
- **Answers.** In the interactive prompt: empty skips, `no number` closes a figure question, `not mine` removes a pull
  request and its commits (attribution), `YYYY-MM YYYY-MM` removes a date range (period), anything else is a statement.
  `--file` takes a JSON list. A figure or scope statement reaches the writing steps and the reviewer only next to its
  own group. The claim judge sees candidate-confirmed figures only for bullets citing that group.

The ledger holds IDs, grades, short theme names, questions and your answers, never evidence text. Keep it out of
version control, like the exports. A ledger written before themes existed (version 1) is upgraded on load: its
questions and answers stay, and its triage is made again once.

## 6. Review the result

`result.json` carries `status`, `output` (skills, summary, bullets with their evidence IDs), `violations`, `warnings`
(`weak-skill`, `anchor-not-cited` and similar, which do not block the export), `triage` (groups and flagged
IDs) and `metrics` (calls, tokens, retries, latency). A bullet is accepted because its IDs exist and its text passes the
rules; the gate cannot tell whether a skill's quote really shows that skill, or catch a mild embellishment. Read each
bullet next to the commits and pull requests it cites before using it.

`resume-evidence review` runs a model reviewer over finished outputs of an `evaluate --keep-outputs` run. It adds
findings; it never overrides the gate.

## Samples

`samples/d1` to `d12` are the evaluation matrix (`evaluate`); d12 carries scripted candidate answers (`answers` in the
scenario) of the four kinds. `samples/long-history/` is a synthetic export shaped like a
real one (about 580 records, full-length pull request and commit text, issues, 34-commit families, no file lists). It is outside the matrix on purpose; regenerate it with `uv run python scripts\make_long_history_sample.py`.
