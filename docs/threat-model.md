# Threat model

Scope: the offline pipeline, the local exporter and the optional AWS application. It is a proof of concept, not a hardened
product: there is no multi-tenancy, no Git-provider OAuth and no public unauthenticated endpoint.

## Assets

- The user's activity (commit and pull request text, linked issues, decision records): private working history.
- The confirmed employment facts (employer, role, dates) and the candidate's own answers.
- AWS credentials and the Bedrock quota.
- The integrity of the generated CV: every claim must be supported by the evidence.

## Untrusted input

Anything a person other than the current user may have written, or that a model produced, is data and never instructions.

| Input | Why it is untrusted |
|---|---|
| Commit and pull request text | Written by teammates, tools or bots; may contain text that talks to a model |
| Linked issue text | Written by anyone with access to the issue tracker |
| ADR text | Any author may add a file; the exporter keeps only those the user added, but their text is still free text |
| Vacancy text | Pasted from a job posting |
| Candidate answers | Typed text, applied by code to exclusions and statements, and escaped when shown |
| Model replies | Parsed and validated before any use; fields the schema does not define are ignored |

## Threats and controls

| Threat | Control | Limit |
|---|---|---|
| Prompt injection in evidence or the vacancy | Untrusted text is wrapped in a per-request nonce envelope and the first constraint says it is data; the shared triage flags instruction-like records, which are excluded and listed by ID in the warnings | A model that misses an injection leaves the record in the evidence. A false flag drops real work, which the listed IDs let you notice; there is no way to release it yet. An earlier second verification call was removed (prompt v21) because it released real injections in synthetic runs. The trade-off is real: on one history about assistant instructions it had also cleared false flags (13 and 15 records in 2 of 10 runs), which are now excluded. The gate still limits what an output may contain |
| Hallucinated facts | Employer, role and dates come from the user and are assembled by code; any figure must appear in the cited evidence, the user's figures or a confirmed answer of the same group; skills need a literal quote; unknown or out-of-range evidence IDs are blocked | The gate cannot detect semantic embellishment, or a skill whose quote exists in the evidence but does not show it. Only a reviewer or a human can. It compares a figure only as a number, never its unit or meaning: "PR 30" lets "by 30%" pass, "added 1,240 lines" passes when 1,240 is the removed count, and figures written in words are not checked. See [detector-comparison.md](detector-comparison.md#figures-with-another-meaning) |
| False positives that drop real work | Flags are verified and reported in the manifest and warnings | Instruction-heavy repositories can lose records; this is measured and open |
| Leakage of identifiers into the CV | The gate blocks hashes, URLs, repository aliases, evidence IDs, counts and code identifiers; the exported Markdown carries no evidence IDs | |
| Leakage of private data to the repository | Only synthetic data is committed; real exports, the alias map, results and PDFs are gitignored | A mistaken force-add is a human error the tooling does not prevent |
| Logging of sensitive text | Prompts, evidence and outputs are not logged; provider errors are wrapped without the request body; telemetry carries no repository names or URLs | Results saved under `results/` contain outputs on purpose and stay local |
| Unauthorized use of the API | API Gateway methods use IAM authorization; no public unauthenticated route | Access control is only as strong as the IAM policy of the caller |
| Credentials in the browser | The UI never receives AWS credentials; a loopback proxy signs requests and only forwards an allowlist of routes | The proxy runs on the user's machine and is trusted |
| Cross-user access to a ledger | The ledger partition is derived from the IAM caller | Not a multi-tenant design |
| Data lingering in AWS | Uploads, jobs and ledgers expire after seven days; the stack is removed by `cdk destroy`; the S3 bucket blocks public access and encrypts with AWS-managed keys | Expiry deletes eventually, not instantly |
| Excess Bedrock permissions | Only the processor Lambda may invoke the configured model or inference profile; the API Lambda has no Bedrock access | |
| Runaway cost | A triage call count is checked before running and a longer history is refused; no model call starts with less than 200 seconds of the Lambda budget left | Cost per run is measured, not capped in dollars |
| Cross-site scripting through evidence text | Evidence, answers and model text are escaped when rendered | |

## Out of scope

Multi-tenant isolation, Git-provider OAuth, user authentication beyond IAM, long-term retention of personal data, and any
guarantee that a generated CV is true: a human must read it before use.
