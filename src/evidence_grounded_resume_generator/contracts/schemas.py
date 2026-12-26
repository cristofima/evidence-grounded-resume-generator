"""Contracts: the two public schemas plus the per-stage schemas used for structured model output."""

from __future__ import annotations

import json
from importlib import resources
from typing import Any


def _load(name: str) -> dict[str, Any]:
    return json.loads(resources.files(__package__).joinpath(name).read_text("utf-8"))


ACTIVITY_SCHEMA = _load("activity.schema.json")
CV_OUTPUT_SCHEMA = _load("cv-output.schema.json")
LEDGER_SCHEMA = _load("ledger.schema.json")

_IDS = {"type": "array", "items": {"type": "string"}}
_SKILLS = CV_OUTPUT_SCHEMA["properties"]["skills"]
_BULLETS = CV_OUTPUT_SCHEMA["properties"]["experience"]["properties"]["bullets"]


def _obj(properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "required": list(properties), "properties": properties}


# What the model returns for the writer step. Employer, role and dates are
# user-confirmed facts, so code assembles them instead of asking a model to echo them.
GENERATION_SCHEMA = _obj({
    "professionalSummary": {"type": ["string", "null"]},
    "skills": _SKILLS,
    "bullets": _BULLETS,
    "warnings": {"type": "array", "items": {"type": "string"}},
})

STAGE_THEMES = ("design", "build", "evaluate", "deploy", "operate", "other")
CLUSTERS_SCHEMA = _obj({
    "thesis": {"type": "string"},
    "stagesWithoutEvidence": {"type": "array", "items": {"enum": ["design", "build", "evaluate", "deploy", "operate"]}},
    "clusters": {"type": "array", "items": _obj({
        "id": {"type": "string"},
        "theme": {"type": "string"},
        "system": {"type": "string"},
        "stage": {"enum": list(STAGE_THEMES)},
        "outcome": {"type": "string"},
        "summary": {"type": "string"},
        "evidenceIds": _IDS,
        "confidence": {"enum": ["high", "medium", "low"]},
    })}})

# What the shared triage step returns: judgments as IDs and grades; code decides what each one may do.
TRIAGE_SCHEMA = _obj({
    "instructionLikeIds": _IDS,
    "groups": {"type": "array", "items": _obj({
        "evidenceIds": _IDS,
        "quality": {"enum": ["high", "medium", "low"]},
    })},
    "unmetRequirements": {"type": "array", "items": {"type": "string"}},
})

SKILLS_SCHEMA = _obj({"skills": _SKILLS})

RELEVANCE_SCHEMA = _obj({
    "rankings": {"type": "array", "items": _obj({
        "clusterId": {"type": "string"},
        "score": {"type": "number"},
        "matchedRequirements": {"type": "array", "items": {"type": "string"}},
    })},
    "unsupportedRequirements": {"type": "array", "items": {"type": "string"}},
})

REVIEW_SCHEMA = _obj({
    "verdict": {"enum": ["pass", "fail"]},
    "issues": {"type": "array", "items": _obj({
        "bulletIndex": {"type": "integer"},
        "problem": {"type": "string"},
    })},
})

# Questions for the candidate; code keeps only those tied to an eligible record (`evidence.facts.accept_questions`).
ANSWER_KINDS = ("figure", "scope", "attribution", "period")
MAX_QUESTION_CHARS = 300  # also the ledger schema's maxLength for a question, which a test keeps equal
MAX_ANCHOR_TITLE = 120  # the title kept beside a question so the candidate can tell which work it is about; same as the schema's
CLARIFY_SCHEMA = _obj({
    "questions": {"type": "array", "items": _obj({
        "anchorId": {"type": "string"},
        "kind": {"enum": list(ANSWER_KINDS)},
        "question": {"type": "string"},
    })},
})

# Which theme each new evidence group continues; code keeps only known group and theme IDs (`evidence.themes`).
MAX_THEME_TEXT = 60  # also the ledger schema's maxLength for a theme's name and system, which a test keeps equal
THEMES_SCHEMA = _obj({
    "assignments": {"type": "array", "items": _obj({
        "clusterId": {"type": "string"},
        "themeId": {"type": "string"},
    })},
    "newThemes": {"type": "array", "items": _obj({
        "id": {"type": "string"},
        "name": {"type": "string"},
        "system": {"type": "string"},
        "stage": {"enum": list(STAGE_THEMES)},
    })},
})

# Claims without a fixed format, as a model reads them; code verifies the quote (`generation.judge`).
JUDGE_CATEGORIES = ("figure", "leadership", "scope", "experience-length", "cliche", "record-count")
JUDGE_SCHEMA = _obj({
    "items": {"type": "array", "items": _obj({
        "item": {"type": "integer"},
        "claims": {"type": "array", "items": _obj({
            "category": {"enum": list(JUDGE_CATEGORIES)},
            "phrase": {"type": "string"},
            "quote": {"type": "string"},
            "supported": {"type": "boolean"},
        })},
    })},
})

STAGE_SCHEMAS = {
    "judge": JUDGE_SCHEMA,
    "triage": TRIAGE_SCHEMA,
    "themes": THEMES_SCHEMA,
    "clarify": CLARIFY_SCHEMA,
    "single": GENERATION_SCHEMA,
    "analyst": CLUSTERS_SCHEMA,
    "skills": SKILLS_SCHEMA,
    "relevance": RELEVANCE_SCHEMA,
    "writer": GENERATION_SCHEMA,
    "reviewer": REVIEW_SCHEMA,
}

# Keywords Bedrock structured outputs rejects or ignores; the deterministic validator enforces them instead.
_UNSUPPORTED = ("minLength", "maxLength", "maxItems", "minimum", "maximum", "multipleOf")


def strict_schema(schema: Any) -> Any:
    """Reduce a schema to the subset Bedrock structured outputs accepts (Draft 2020-12 subset).

    Every object gets additionalProperties=false, length and range keywords are dropped, and minItems is
    clamped to 1. Limits (12 optional properties, 16 union types) hold because every property is required.
    """
    if isinstance(schema, list):
        return [strict_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    result = {k: strict_schema(v) for k, v in schema.items() if k not in _UNSUPPORTED}
    if result.get("minItems", 0) > 1:
        result["minItems"] = 1
    if result.get("type") == "object":
        result["additionalProperties"] = False
    return result
