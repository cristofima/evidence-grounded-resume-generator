"""Keyword table for the offline SimulatedProvider only. Product code never uses it: skills are named by the model
and checked against the evidence by quote (validation/gate.py)."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Skill:
    name: str
    category: str
    pattern: re.Pattern[str]


def _s(name: str, category: str, pattern: str) -> Skill:
    return Skill(name, category, re.compile(pattern, re.IGNORECASE))


SKILLS: tuple[Skill, ...] = (
    _s("Python", "Languages", r"\bpython\b|\.py\b"),
    _s("TypeScript", "Languages", r"\btypescript\b|\.tsx?\b"),
    _s("JavaScript", "Languages", r"\bjavascript\b|\.jsx?\b"),
    _s("C#", "Languages", r"\bc#|\.cs\b|\.csproj\b"),
    _s("Java", "Languages", r"\bjava\b|\.java\b"),
    _s("Go", "Languages", r"\bgolang\b|\.go\b"),
    _s("SQL", "Languages", r"\bsql\b|\.sql\b"),
    _s("Amazon Bedrock", "AI Engineering", r"\bbedrock\b"),
    _s("LLM evaluation", "AI Engineering", r"\bevaluat\w*\b.*\b(llm|agent|model|prompt)\w*\b|\b(llm|agent|model|prompt)\w*\b.*\bevaluat\w*\b"),
    _s("Retrieval-augmented generation", "AI Engineering", r"\brag\b|retrieval[- ]augmented"),
    _s("Agent workflows", "AI Engineering", r"\bagents?\b"),
    _s("Prompt engineering", "AI Engineering", r"\bprompts?\b"),
    _s("Vector search", "AI Engineering", r"\bembeddings?\b|\bvector\b"),
    _s("AWS Lambda", "Cloud and Infrastructure", r"\blambda\b"),
    _s("Amazon S3", "Cloud and Infrastructure", r"\bs3\b"),
    _s("Amazon DynamoDB", "Cloud and Infrastructure", r"\bdynamodb\b"),
    _s("Amazon API Gateway", "Cloud and Infrastructure", r"\bapi gateway\b|\bapigateway\b"),
    _s("AWS Step Functions", "Cloud and Infrastructure", r"\bstep functions\b|\bstatemachine\b"),
    _s("Amazon CloudWatch", "Cloud and Infrastructure", r"\bcloudwatch\b"),
    _s("AWS CDK", "Cloud and Infrastructure", r"\baws[- ]cdk\b|\bcdk\b"),
    _s("AWS CloudFormation", "Cloud and Infrastructure", r"\bcloudformation\b"),
    _s("Terraform", "Cloud and Infrastructure", r"\bterraform\b|\.tf\b"),
    _s("Kubernetes", "Cloud and Infrastructure", r"\bkubernetes\b|\bk8s\b"),
    _s("Docker", "Cloud and Infrastructure", r"\bdocker\w*\b"),
    _s("Azure", "Cloud and Infrastructure", r"\bazure\b"),
    _s("GitHub Actions", "DevOps", r"\.github/workflows|\bgithub actions\b"),
    _s("OpenTelemetry", "DevOps", r"\bopentelemetry\b|\botel\b"),
    _s("pytest", "DevOps", r"\bpytest\b"),
    _s("PostgreSQL", "Data", r"\bpostgres\w*\b"),
    _s("Redis", "Data", r"\bredis\b"),
    _s("React", "Web", r"\breact\b"),
    _s("Angular", "Web", r"\bangular\b"),
    _s("FastAPI", "Web", r"\bfastapi\b"),
    _s("Flask", "Web", r"\bflask\b"),
    _s("Django", "Web", r"\bdjango\b"),
    _s("Spring", "Web", r"\bspring\b"),
    _s("Kafka", "Data", r"\bkafka\b"),
    _s("Spark", "Data", r"\bspark\b"),
    _s("Airflow", "Data", r"\bairflow\b"),
    _s("MongoDB", "Data", r"\bmongo\w*\b"),
    _s("GraphQL", "Web", r"\bgraphql\b"),
    _s("YAML", "DevOps", r"\byaml\b|\.ya?ml\b"),
    _s(".NET", "Web", r"(?<!\w)\.net\b|\bdotnet\b|\basp\.net\b"),
)
