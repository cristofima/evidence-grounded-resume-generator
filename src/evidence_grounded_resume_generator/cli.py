"""Command line: check an upload, generate sections, or run the comparison matrix."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from .evaluation.matrix import (acceptance, build_scenario_context, evaluate, load_scenario, merge_results,
                                review_finished, to_markdown)
from .evaluation.runinfo import build_run_info, now
from .evaluation.scoring import build_sheet, load_candidates, read_scores, summarize_scores, write_sheet
from .evidence.activity import InputError, load_activity_paths
from .evidence.ledger import Ledger, triage_key
from .generation.prompts import triage_prompt_hash
from .generation.strategies import STRATEGIES, run_workflow
from .markdown import to_markdown as cv_markdown
from .models.base import ModelProvider
from .models.bedrock import BedrockProvider
from .models.simulated import SimulatedProvider

JUDGE_MODEL = "us.anthropic.claude-sonnet-4-6"  # the one that passed the held-out cases (docs/claim-judge.md)


def _extra_fields(args: argparse.Namespace) -> dict[str, Any]:
    extra = json.loads(args.extra_fields) if args.extra_fields else {}
    if args.reasoning_effort:
        extra["reasoning_effort"] = args.reasoning_effort
    return extra


def _provider_factory(args: argparse.Namespace):
    if args.provider == "bedrock":
        if not args.model_id:
            raise SystemExit("--model-id is required with --provider bedrock")
        extra = _extra_fields(args)
        provider = BedrockProvider(args.model_id, args.region, structured=args.structured, effort=args.effort,
                                   extra_fields=extra or None)
        return lambda: provider
    return lambda: SimulatedProvider(args.behavior)


def _judge(args: argparse.Namespace) -> ModelProvider:
    """The claim judge is its own model on Bedrock; offline, the simulator stands in for it."""
    if args.provider == "bedrock":
        return BedrockProvider(args.judge_model_id, args.region, structured="auto")
    return SimulatedProvider(args.behavior)


def _run_info(args: argparse.Namespace, started: str, price: tuple[float, float] = (0.0, 0.0)) -> dict[str, Any]:
    bedrock = args.provider == "bedrock"
    return build_run_info(
        args.model_id if bedrock else f"simulated:{args.behavior}", args.region if bedrock else None,
        args.structured if bedrock else None, args.effort, _extra_fields(args), price,
        getattr(args, "price_date", None), getattr(args, "price_source", None), started, now())


def _add_provider_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--provider", choices=["simulated", "bedrock"], default="simulated")
    parser.add_argument("--behavior", default="faithful", help="simulated provider only")
    parser.add_argument("--model-id", help="Bedrock model or inference profile ID")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--structured", choices=["auto", "schema", "tool", "prompt"], default="auto")
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"],
                        help="gpt-oss only: reasoning_effort in additionalModelRequestFields")
    parser.add_argument("--effort", help="Converse outputConfig.effort, e.g. low")
    parser.add_argument("--extra-fields", help='JSON for additionalModelRequestFields, e.g. \'{"thinking": {"type": "disabled"}}\'')


def _add_judge_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--judge-model-id", default=JUDGE_MODEL,
                        help="Bedrock only: the model that judges figures, leadership, scope and other free claims")


def cmd_check(args: argparse.Namespace) -> int:
    records = load_activity_paths([Path(p) for p in args.activity])
    dates = sorted(r.date for r in records)
    by_repo = Counter(r.repository or "(none)" for r in records)
    print(f"OK: {len(records)} records, {dates[0]} to {dates[-1]}")
    print(*(f"  {repo}: {count}" for repo, count in sorted(by_repo.items())), sep="\n")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    scenario = load_scenario(Path(args.scenario))
    ledger = Ledger.load(Path(args.ledger)) if args.ledger else None
    ctx = build_scenario_context([Path(p) for p in args.activity], scenario,
                                 facts=ledger.facts() if ledger else ())
    provider: ModelProvider = _provider_factory(args)()
    key = triage_key(provider.model_id, triage_prompt_hash(), ctx.vacancy) if ledger else ""
    if ledger:
        if ledger.upgraded_from:
            print(f"ledger: upgraded from version {ledger.upgraded_from}; answers kept, the triage is made again")
        ctx = ledger.prime(ctx, key)
    started = now()
    judge = _judge(args)
    if args.reviewer_model_id:
        if args.strategy != "workflow" or args.provider != "bedrock":
            print("error: --reviewer-model-id needs --strategy workflow and --provider bedrock", file=sys.stderr)
            return 1
        reviewer = BedrockProvider(args.reviewer_model_id, args.region, structured="auto")
        result = run_workflow(ctx, provider, reviewer, judge)
    else:
        result = STRATEGIES[args.strategy](ctx, provider, judge=judge)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    saved = {**result.to_dict(), "scenario": Path(args.scenario).name.removesuffix(".json").removesuffix(".scenario"),
             "ledger": bool(ledger), "run": {**_run_info(args, started), "judgeModel": judge.model_id}}
    if args.reviewer_model_id:
        saved["reviewerModel"] = args.reviewer_model_id
    (out / "result.json").write_text(json.dumps(saved, indent=2), encoding="utf-8")
    if result.status == "ok" and result.output:
        (out / "cv.md").write_text(cv_markdown(result.output), encoding="utf-8")
    print(f"status={result.status} invocations={result.meter.invocations} "
          f"tokens={result.meter.input_tokens}+{result.meter.output_tokens}")
    for issue in (result.report.violations if result.report else []):
        print(f"  violation: {issue}")
    for issue in (result.report.warnings if result.report else []):
        print(f"  warning: {issue}")
    if result.error:
        print(f"  error: {result.error}")
    if ledger:
        known = len(ledger.themes)
        ledger.record_run(ctx, key, result.triage, result.questions, result.clarified, result.ledger_themes)
        ledger.save(Path(args.ledger))
        print(f"ledger: {len(ctx.prior_ids)} record(s) reused from the saved triage, "
              f"{len(ledger.themes) - known} new theme(s) of {len(ledger.themes)}, {len(result.questions)} new "
              f"question(s), {len(ledger.pending())} pending; answer with: resume-evidence answer --ledger {args.ledger}")
    return {"ok": 0, "insufficient_evidence": 3}.get(result.status, 2)


def _shown_answer(answer: dict[str, Any] | None) -> str:
    if answer is None:
        return ""
    if answer.get("exclude"):
        return " -> not the candidate's work"
    if answer.get("range"):
        return f" -> excluded {answer['range'][0]} to {answer['range'][1]}"
    return f" -> {answer.get('text') or 'no number'}"


def _print_question(question: dict[str, Any]) -> None:
    anchor = question.get("anchor")
    about = f"{anchor['title']} ({anchor['repository']}, {anchor['date']})" if anchor else question["anchorId"]
    print(f"{question['id']} [{question['kind']}, {question['status']}] about {about}: "
          f"{question['question']}{_shown_answer(question['answer'])}")


def cmd_questions(args: argparse.Namespace) -> int:
    ledger = Ledger.load(Path(args.ledger))
    shown = ledger.questions if args.all else ledger.pending()
    for question in shown:
        _print_question(question)
    print(f"{len(ledger.pending())} pending of {len(ledger.questions)} question(s)")
    return 0


def _answer_interactively(ledger: Ledger) -> int:
    print("Answer in one line. Empty: skip. 'no number': no figure. 'not mine': not your work (attribution). "
          "'YYYY-MM YYYY-MM': a range to exclude (period). 'q': stop.")
    answered = 0
    for question in ledger.pending():
        _print_question(question)
        reply = input("> ").strip()
        if reply.lower() == "q":
            break
        try:
            _apply_answer(ledger, question["id"], reply)
            answered += 1
        except InputError as error:
            print("  not recorded:", *error.problems, sep="\n    ", file=sys.stderr)
    return answered


def _apply_answer(ledger: Ledger, question_id: str, reply: str) -> None:
    kind = ledger.question(question_id)["kind"]
    lowered = reply.lower()
    if not reply:
        ledger.answer(question_id, skip=True)
    elif lowered == "no number":
        ledger.answer(question_id)
    elif kind == "attribution" and lowered == "not mine":
        ledger.answer(question_id, exclude=True)
    elif kind == "period":
        ledger.answer(question_id, period=reply.split()[:2])
    else:
        ledger.answer(question_id, text=reply)


def _answers_file(path: Path) -> Any:
    """The parsed content of an answers file; `Ledger.apply_answers` refuses anything but a list of answers."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise InputError([f"{path.name}: not valid JSON: {error.msg}"]) from error


def cmd_answer(args: argparse.Namespace) -> int:
    path = Path(args.ledger)
    ledger = Ledger.load(path)
    if args.file:
        count = ledger.apply_answers(_answers_file(Path(args.file)))
    elif args.id:
        _apply_answer(ledger, args.id, " ".join(args.text or []))
        count = 1
    else:
        count = _answer_interactively(ledger)
    ledger.save(path)
    print(f"recorded {count} answer(s); {len(ledger.pending())} pending. Rerun generate with --ledger to use them.")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    price = (args.price_input, args.price_output)
    if any(price) and not (args.price_date and args.price_source):
        print("error: --price-date and --price-source are required when a price is given", file=sys.stderr)
        return 1
    started = now()
    judge = _judge(args)
    result = evaluate(Path(args.samples), args.strategies.split(","), _provider_factory(args), args.runs,
                      price=price, keep_outputs=args.keep_outputs, judge_factory=lambda: judge)
    result["run"] = {**_run_info(args, started, price), "judgeModel": judge.model_id}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    provider_id = "bedrock:" + args.model_id if args.provider == "bedrock" else f"simulated:{args.behavior}"
    (out / f"{stamp}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    markdown = to_markdown(result, provider_id)
    (out / f"{stamp}.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0 if all(acceptance(result["summary"]).values()) else 1


def cmd_review(args: argparse.Namespace) -> int:
    result = json.loads(Path(args.results).read_text(encoding="utf-8"))
    started = now()
    review = review_finished(result, Path(args.samples), _provider_factory(args)())
    review["run"] = _run_info(args, started)
    review["evaluated"] = result.get("run")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(review, indent=2), encoding="utf-8")
    for strategy, data in review["summary"].items():
        print(f"{strategy}: reviewer failed {data['failed']} of {data['reviewed']} finished outputs")
        if data["firstDraftsReviewed"]:
            print(f"  first drafts: failed {data['firstDraftsFailed']} of {data['firstDraftsReviewed']}")
    if review["skipped"]:
        print(f"warning: {review['skipped']} output(s) skipped because the result file has no saved triage; "
              "rerun the evaluation to review them", file=sys.stderr)
    if not any(data["reviewed"] for data in review["summary"].values()):
        print("error: nothing was reviewed; use a result file made with evaluate --keep-outputs", file=sys.stderr)
        return 1
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    results = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.results]
    try:
        merged = merge_results(results)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"merged {len(merged['records'])} records into {out}")
    if "run" not in merged:
        print("warning: some inputs have no run block (older result files)", file=sys.stderr)
    return 0


def cmd_score_sheet(args: argparse.Namespace) -> int:
    activity = [Path(p) for p in args.activity or []]
    candidates = load_candidates([Path(p) for p in args.results], "history" if activity else None)
    sheet, scores, key = build_sheet(candidates, Path(args.samples), activity, args.seed, args.per_cell)
    write_sheet(Path(args.out), sheet, scores, key)
    print(f"{len(scores)} row(s) to score in {args.out}: read sheet.md, fill scores.csv, keep key.json closed "
          f"({len(key['excluded'])} output(s) left out because their status is not ok)")
    return 0


def cmd_score_summary(args: argparse.Namespace) -> int:
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    print(summarize_scores(read_scores(Path(args.scores), key), key))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="resume-evidence")
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("check", help="validate an activity upload without any model call")
    check.add_argument("--activity", required=True, nargs="+",
                       help="export file(s) or a folder of per-repository *.activity.json files")
    check.set_defaults(handler=cmd_check)

    generate = commands.add_parser("generate", help="generate CV sections for one upload and scenario")
    generate.add_argument("--activity", required=True, nargs="+",
                          help="export file(s) or a folder of per-repository *.activity.json files")
    generate.add_argument("--scenario", required=True, help="JSON: company, role, start, end, vacancy, ...")
    generate.add_argument("--strategy", choices=list(STRATEGIES), default="single")
    generate.add_argument("--out", default="results/generate")
    generate.add_argument("--reviewer-model-id",
                          help="workflow on Bedrock only: another model for the reviewer, so a model does not review "
                               "its own text (recorded as reviewerModel in result.json)")
    generate.add_argument("--ledger", help="local JSON kept between runs (keep it out of version control): caches the "
                                           "triage, asks the candidate about unclear evidence and applies the answers")
    _add_provider_args(generate)
    _add_judge_arg(generate)
    generate.set_defaults(handler=cmd_generate)

    questions = commands.add_parser("questions", help="list the questions a ledger holds for the candidate")
    questions.add_argument("--ledger", required=True)
    questions.add_argument("--all", action="store_true", help="also show answered and skipped questions")
    questions.set_defaults(handler=cmd_questions)

    answer = commands.add_parser("answer", help="answer pending questions (interactive without --id or --file)")
    answer.add_argument("--ledger", required=True)
    answer.add_argument("--id", help="question ID, e.g. q-3")
    answer.add_argument("--text", nargs="*", help="the answer; empty skips, 'no number', 'not mine' or "
                                                   "'YYYY-MM YYYY-MM' for a period")
    answer.add_argument("--file", help='JSON list: [{"id": "q-1", "text": "..."}, {"id": "q-2", "skip": true}, '
                                       '{"id": "q-3", "exclude": true}, {"id": "q-4", "range": ["2026-05", "2026-07"]}]')
    answer.set_defaults(handler=cmd_answer)

    run = commands.add_parser("evaluate", help="run every sample through every strategy")
    run.add_argument("--samples", default="samples")
    run.add_argument("--strategies", default="single,workflow")
    run.add_argument("--runs", type=int, default=1)
    run.add_argument("--out", default="results")
    run.add_argument("--price-input", type=float, default=0.0, help="USD per 1K input tokens")
    run.add_argument("--price-output", type=float, default=0.0, help="USD per 1K output tokens")
    run.add_argument("--price-date", help="date the prices were read (required with a price)")
    run.add_argument("--price-source", help="where the prices were read, e.g. the AWS pricing page URL")
    run.add_argument("--keep-outputs", action="store_true", help="store each generated CV in the result file")
    _add_provider_args(run)
    _add_judge_arg(run)
    run.set_defaults(handler=cmd_evaluate)

    review = commands.add_parser("review", help="run the reviewer over the finished outputs of an evaluation")
    review.add_argument("--results", required=True, help="result JSON made with evaluate --keep-outputs")
    review.add_argument("--samples", default="samples")
    review.add_argument("--out", default="results/review.json")
    _add_provider_args(review)
    review.set_defaults(handler=cmd_review)

    merge = commands.add_parser("merge", help="merge result files of different strategies made with the same settings")
    merge.add_argument("--results", required=True, nargs="+")
    merge.add_argument("--out", required=True)
    merge.set_defaults(handler=cmd_merge)

    sheet = commands.add_parser("score-sheet", help="write a blinded sheet for human scoring of finished outputs")
    sheet.add_argument("--results", required=True, nargs="+",
                       help="evaluate --keep-outputs result files or generate result.json files")
    sheet.add_argument("--samples", default="samples")
    sheet.add_argument("--activity", nargs="+", help="evidence of the generate runs, when it is not a sample")
    sheet.add_argument("--per-cell", type=int, help="score only the first N runs of each scenario and arm")
    sheet.add_argument("--seed", type=int, default=0, help="row order; the same seed and inputs give the same sheet")
    sheet.add_argument("--out", default="results/scoring")
    sheet.set_defaults(handler=cmd_score_sheet)

    summary = commands.add_parser("score-summary", help="join filled scores with the key and summarize per arm")
    summary.add_argument("--scores", required=True)
    summary.add_argument("--key", required=True)
    summary.set_defaults(handler=cmd_score_summary)

    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except InputError as error:
        print("Input rejected:", *error.problems, sep="\n  - ", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
