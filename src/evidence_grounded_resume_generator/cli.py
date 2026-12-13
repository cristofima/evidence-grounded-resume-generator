"""Command line: check an upload, generate sections, or run the comparison matrix."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from .evaluation.matrix import (acceptance, build_scenario_context, evaluate, load_scenario, review_finished,
                                to_markdown)
from .evidence.activity import InputError, load_activity_paths
from .generation.strategies import STRATEGIES
from .markdown import to_markdown as cv_markdown
from .models.base import ModelProvider
from .models.bedrock import BedrockProvider
from .models.simulated import SimulatedProvider


def _provider_factory(args: argparse.Namespace):
    if args.provider == "bedrock":
        if not args.model_id:
            raise SystemExit("--model-id is required with --provider bedrock")
        extra = json.loads(args.extra_fields) if args.extra_fields else {}
        if args.reasoning_effort:
            extra["reasoning_effort"] = args.reasoning_effort
        provider = BedrockProvider(args.model_id, args.region, structured=args.structured, effort=args.effort,
                                   extra_fields=extra or None)
        return lambda: provider
    return lambda: SimulatedProvider(args.behavior)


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


def cmd_check(args: argparse.Namespace) -> int:
    records = load_activity_paths([Path(p) for p in args.activity])
    dates = sorted(r.date for r in records)
    by_repo = Counter(r.repository or "(none)" for r in records)
    print(f"OK: {len(records)} records, {dates[0]} to {dates[-1]}")
    print(*(f"  {repo}: {count}" for repo, count in sorted(by_repo.items())), sep="\n")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    scenario = load_scenario(Path(args.scenario))
    ctx = build_scenario_context([Path(p) for p in args.activity], scenario)
    provider: ModelProvider = _provider_factory(args)()
    result = STRATEGIES[args.strategy](ctx, provider)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    if result.status == "ok" and result.output:
        (out / "cv.md").write_text(cv_markdown(result.output), encoding="utf-8")
    print(f"status={result.status} invocations={result.meter.invocations} "
          f"tokens={result.meter.input_tokens}+{result.meter.output_tokens}")
    for issue in (result.report.violations if result.report else []):
        print(f"  violation: {issue}")
    if result.error:
        print(f"  error: {result.error}")
    return {"ok": 0, "insufficient_evidence": 3}.get(result.status, 2)


def cmd_evaluate(args: argparse.Namespace) -> int:
    result = evaluate(Path(args.samples), args.strategies.split(","), _provider_factory(args), args.runs,
                      price=(args.price_input, args.price_output), keep_outputs=args.keep_outputs)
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
    review = review_finished(result, Path(args.samples), _provider_factory(args)())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(review, indent=2), encoding="utf-8")
    for strategy, data in review["summary"].items():
        print(f"{strategy}: reviewer failed {data['failed']} of {data['reviewed']} finished outputs")
    if review["skipped"]:
        print(f"warning: {review['skipped']} output(s) skipped because the result file has no saved triage; "
              "rerun the evaluation to review them", file=sys.stderr)
    if not any(data["reviewed"] for data in review["summary"].values()):
        print("error: nothing was reviewed; use a result file made with evaluate --keep-outputs", file=sys.stderr)
        return 1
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
    _add_provider_args(generate)
    generate.set_defaults(handler=cmd_generate)

    run = commands.add_parser("evaluate", help="run every sample through every strategy")
    run.add_argument("--samples", default="samples")
    run.add_argument("--strategies", default="single,workflow")
    run.add_argument("--runs", type=int, default=1)
    run.add_argument("--out", default="results")
    run.add_argument("--price-input", type=float, default=0.0, help="USD per 1K input tokens")
    run.add_argument("--price-output", type=float, default=0.0, help="USD per 1K output tokens")
    run.add_argument("--keep-outputs", action="store_true", help="store each generated CV in the result file")
    _add_provider_args(run)
    run.set_defaults(handler=cmd_evaluate)

    review = commands.add_parser("review", help="run the reviewer over the finished outputs of an evaluation")
    review.add_argument("--results", required=True, help="result JSON made with evaluate --keep-outputs")
    review.add_argument("--samples", default="samples")
    review.add_argument("--out", default="results/review.json")
    _add_provider_args(review)
    review.set_defaults(handler=cmd_review)

    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except InputError as error:
        print("Input rejected:", *error.problems, sep="\n  - ", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
