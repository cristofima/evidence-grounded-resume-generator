"""Check which Bedrock models the current AWS identity can actually invoke, with one tiny Converse call each.

    python scripts/probe_models.py us.anthropic.claude-haiku-4-5-20251001-v1:0 openai.gpt-oss-120b-1:0
    python scripts/probe_models.py --region eu-west-1 --repeat 6 global.openai.gpt-5.4

Model availability is an account-level matter: IAM can allow InvokeModel and the call can still return
"... is not available for this account". Run this before planning an evaluation. A failure prints the AWS request ID,
which AWS Support asks for. Use --repeat to detect intermittent access (global.* profiles route across Regions).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import boto3
from botocore.exceptions import ClientError


def probe(client: Any, model_id: str) -> tuple[bool, str]:
    try:
        client.converse(modelId=model_id, messages=[{"role": "user", "content": [{"text": "Say OK"}]}],
                        inferenceConfig={"maxTokens": 300})
        return True, "OK"
    except ClientError as error:
        meta = error.response["ResponseMetadata"]
        detail = error.response["Error"]
        return False, f"{detail['Code']} {detail['Message'][:80]} (request {meta.get('RequestId', '?')})"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", help="model IDs or inference profile IDs")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--profile", help="AWS profile; defaults to the standard credential chain")
    parser.add_argument("--repeat", type=int, default=1, help="calls per model, to expose intermittent access")
    args = parser.parse_args()

    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    client = session.client("bedrock-runtime")
    identity = session.client("sts").get_caller_identity()["Arn"].split(":", 5)[-1]
    print(f"identity: {identity} | region: {args.region}")

    failures = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for model in args.models:
            results = list(pool.map(lambda _, model=model: probe(client, model), range(args.repeat)))
            ok = sum(passed for passed, _ in results)
            failures += ok == 0
            detail = next((text for passed, text in results if not passed), "OK")
            print(f"{'OK  ' if ok == args.repeat else 'FAIL' if ok == 0 else 'FLAKY'} {model}  "
                  f"{ok}/{args.repeat}  {'' if ok == args.repeat else detail}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
