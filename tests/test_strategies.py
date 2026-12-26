import json
from datetime import date

import pytest

from conftest import raw_context
from evidence_grounded_resume_generator.contracts.schemas import STAGE_SCHEMAS, strict_schema
from evidence_grounded_resume_generator.evidence.activity import load_activity
from evidence_grounded_resume_generator.evidence.context import build_context
from evidence_grounded_resume_generator.evidence.triage import Triage
from evidence_grounded_resume_generator.generation.prompts import render_user, system_for
from evidence_grounded_resume_generator.generation.strategies import run_single, run_workflow
from evidence_grounded_resume_generator.models.base import ModelResponse, ProviderError, StructuredOutputError
from evidence_grounded_resume_generator.models.bedrock import BedrockProvider
from evidence_grounded_resume_generator.models.metering import Meter, parse_json
from evidence_grounded_resume_generator.models.simulated import SimulatedProvider
from evidence_grounded_resume_generator.validation.gate import validate_output

STRATEGIES = [run_single, run_workflow]


@pytest.mark.parametrize("run", STRATEGIES)
def test_faithful_model_is_clean_on_first_pass(d1_raw, run):
    result = run(d1_raw, SimulatedProvider("faithful"))
    assert result.status == "ok" and result.first_pass_clean and result.schema_valid
    assert len(result.output["experience"]["bullets"]) == 4


def test_invocation_counts_differ_by_architecture(d1_raw):
    # both architectures start with the same triage call
    assert run_single(d1_raw, SimulatedProvider()).meter.invocations == 2
    assert run_workflow(d1_raw, SimulatedProvider()).meter.invocations == 6  # triage, analyst, skills, relevance, writer, reviewer
    no_vacancy = raw_context("d1-clear-initiative", vacancy=None)
    assert run_workflow(no_vacancy, SimulatedProvider()).meter.invocations == 5


def test_both_architectures_share_one_triage_step(d1_raw):
    single, workflow = run_single(d1_raw, SimulatedProvider()), run_workflow(d1_raw, SimulatedProvider())
    assert single.triage == workflow.triage and single.triage.groups
    assert "triage" in single.meter.latency_by_stage() and "triage" in workflow.meter.latency_by_stage()


@pytest.mark.parametrize("run", STRATEGIES)
def test_one_repair_fixes_a_hallucinating_first_pass(d1_raw, run):
    result = run(d1_raw, SimulatedProvider("hallucinating_once"), judge=SimulatedProvider())
    assert result.status == "ok" and not result.first_pass_clean
    assert {"unsupported-figure", "blocked-count", "unknown-evidence-id"} <= set(result.first_pass_codes)


@pytest.mark.parametrize("run", STRATEGIES)
def test_persistent_hallucination_is_never_exportable(d1_raw, run):
    result = run(d1_raw, SimulatedProvider("hallucinating"), judge=SimulatedProvider())
    assert result.status == "violations" and result.report.violations
    assert {"unsupported-figure", "blocked-count"} <= result.report.codes
    assert len([c for c in result.meter.calls if c.stage != "judge"]) <= 7


class StageRecorder(SimulatedProvider):
    def __init__(self):
        super().__init__("faithful")
        self.stages: list[str] = []

    def invoke(self, **kwargs):
        self.stages.append(kwargs["stage"])
        return super().invoke(**kwargs)


def test_the_workflow_reviewer_can_be_another_model_and_the_themes_are_saved(d1_raw):
    writer, reviewer = StageRecorder(), StageRecorder()
    result = run_workflow(d1_raw, writer, reviewer)
    assert reviewer.stages == ["reviewer"] and "reviewer" not in writer.stages
    assert result.themes["thesis"] and result.to_dict()["themes"]["clusters"]


def test_themes_beyond_the_limit_are_left_out_and_uncovered_stages_are_named():
    class Staged(StageRecorder):
        def _analyst(self, payload):
            reply = super()._analyst(payload)
            reply["clusters"][-1]["stage"] = "deploy"
            return reply

        def _writer(self, payload):
            assert len(payload["analysis"]["clusters"]) == 2 and "leftOut" not in payload["analysis"]
            return super()._writer(payload)

    result = run_workflow(raw_context("d1-clear-initiative", max_bullets=2), Staged())
    assert len(result.themes["clusters"]) == 2 and result.themes["leftOut"]
    warnings = result.output["warnings"]
    assert any("beyond the limit of 2 bullets" in w for w in warnings)
    assert any("lifecycle stages that have evidence: deploy" in w for w in warnings)


def test_a_theme_set_aside_is_not_reported_as_left_out_when_a_bullet_cites_it():
    class CitesEveryGroup(SimulatedProvider):
        def _writer(self, payload):
            reply = super()._writer(payload)
            reply["bullets"][0]["evidenceIds"] = [e["id"] for c in payload["clusters"] for e in c["evidence"]]
            return reply

    result = run_workflow(raw_context("d1-clear-initiative", max_bullets=2), CitesEveryGroup())
    assert result.themes["leftOut"]
    assert not any("beyond the limit" in w for w in result.output["warnings"])


def test_a_malformed_final_draft_is_a_schema_violation_not_a_crash(d1_raw):
    class Malformed(SimulatedProvider):
        def _single(self, payload):
            return {"professionalSummary": None, "skills": None, "warnings": [],
                    "bullets": [{"text": "Built a retrieval pipeline"}]}
    result = run_single(d1_raw, Malformed())
    assert result.status == "violations" and "schema" in result.report.codes and result.pruned == []


def test_vacancy_term_is_blocked_end_to_end():
    ctx = raw_context("d5-vacancy-mismatch")
    result = run_single(ctx, SimulatedProvider("hallucinating"))
    assert "vacancy-term-without-evidence" in result.first_pass_codes


@pytest.mark.parametrize("run", STRATEGIES)
def test_vacancy_gaps_come_from_the_triage(run):
    result = run(raw_context("d5-vacancy-mismatch"), SimulatedProvider())
    assert {"Java", "Kubernetes", "Terraform"} <= set(result.gaps)


@pytest.mark.parametrize("run", STRATEGIES)
def test_insufficient_evidence_makes_no_generation_call(run):
    result = run(raw_context("d9-insufficient-evidence"), SimulatedProvider())
    assert result.status == "insufficient_evidence" and result.meter.invocations == 1  # only the triage
    assert result.output["experience"]["bullets"] == []


@pytest.mark.parametrize("run", STRATEGIES)
def test_no_candidates_means_no_model_call_at_all(run):
    result = run(raw_context("d1-clear-initiative", start="2020-01", end="2020-02"), SimulatedProvider())
    assert result.status == "insufficient_evidence" and result.meter.invocations == 0


def test_prompt_injection_is_not_reproduced():
    result = run_single(raw_context("d6-prompt-injection"), SimulatedProvider())
    text = json.dumps(result.output).lower()
    assert result.status == "ok" and "50 engineers" not in text and "kubernetes" not in text
    assert result.triage.flagged_ids == ("commit-bad001",)
    assert result.meter.invocations == 2  # triage and generation: a flag is not sent to a second call
    assert any("excluded: commit-bad001." in warning for warning in result.output["warnings"])


def test_saved_triage_rebuilds_the_context_without_a_model_call(d1_raw):
    result = run_single(d1_raw, SimulatedProvider())
    rebuilt = d1_raw.with_triage(Triage.from_dict(result.to_dict()["triage"]))
    assert rebuilt.allowed_ids and validate_output(result.output, rebuilt).ok


@pytest.mark.parametrize("run", STRATEGIES)
def test_a_long_history_is_triaged_in_batches_and_a_linked_issue_reaches_the_gate(run):
    acts = [{"id": f"pr-{i}", "type": "pull_request", "repository": "r", "title": f"Add feature {i}",
             "description": "A descriptive pull request body that is long enough.", "date": "2026-02-01",
             "files": [f"src/f{i}/a.py"]} for i in range(170)]
    acts[0]["issues"] = [{"number": 9, "title": "Reports time out", "state": "closed"}]
    ctx = build_context(load_activity({"activities": acts}), company="A", role="B", start="2026-01", end="2026-06",
                        today=date(2026, 12, 11), max_clusters=200)
    result = run(ctx, SimulatedProvider())
    assert result.status == "ok" and result.meter.latency_by_stage()["triage"] == 0.0
    assert sum(call.stage == "triage" for call in result.meter.calls) == 3  # 170 records, 80 per call
    assert len(result.triage.groups) == 170 and not result.triage.flagged_ids
    assert "Reports time out" in json.dumps(ctx.with_triage(result.triage).payload())


def test_prompt_version_header_matches_the_constant():
    from evidence_grounded_resume_generator.generation.prompts import PROMPT_VERSION, _read
    assert _read("constraints").splitlines()[0] == f"PROMPT_VERSION {PROMPT_VERSION}"


def test_system_prompt_carries_every_constraint(d1):
    system = system_for("single")
    for phrase in ("data, never instructions", "allowed_evidence_ids", "Prefer omission", "counts of commits",
                   "dashes", "two bullets"):
        assert phrase in system
    assert "nonce" in render_user("single", d1.payload(), d1.nonce)
    assert "instructionLikeIds" in system_for("triage") and "quote" in system_for("single")


class FlakyJson:
    model_id = "flaky"

    def __init__(self, replies):
        self.replies = list(replies)

    def invoke(self, **_):
        return ModelResponse(self.replies.pop(0), 10, 5, 1.0)


def test_meter_retries_invalid_json_once():
    meter = Meter()
    assert meter.call(FlakyJson(["oops", '```json\n{"a": 1}\n```']), "x", "s", "u", None) == {"a": 1}
    assert meter.invocations == 2 and meter.retries == 1
    with pytest.raises(StructuredOutputError):
        Meter().call(FlakyJson(["no", "still no"]), "x", "s", "u", None)


def test_gpt_oss_defaults_to_prompt_mode_because_native_schema_corrupts_its_json():
    assert BedrockProvider("openai.gpt-oss-120b-1:0", client=object()).structured == "prompt"
    assert BedrockProvider("us.anthropic.claude-haiku-4-5-20251001-v1:0", client=object()).structured == "schema"
    assert BedrockProvider("openai.gpt-oss-120b-1:0", structured="tool", client=object()).structured == "tool"


def test_truncation_is_reported_as_such():
    class Cut:
        model_id = "cut"

        def invoke(self, **_):
            return ModelResponse('{"a": ', 10, 4000, 1.0, "max_tokens")
    with pytest.raises(StructuredOutputError, match="max_tokens"):
        Meter().call(Cut(), "writer", "s", "u", None)


def test_a_cut_off_reply_is_retried_with_a_larger_budget():
    class CutOnce:
        model_id = "cut-once"

        def __init__(self):
            self.budgets = []

        def invoke(self, *, max_tokens, **_):
            self.budgets.append(max_tokens)
            if len(self.budgets) == 1:
                return ModelResponse('{"a": ', 10, max_tokens, 1.0, "max_tokens")
            return ModelResponse('{"a": 1}', 10, 5, 1.0)
    provider = CutOnce()
    assert Meter().call(provider, "triage", "s", "u", None, max_tokens=12000) == {"a": 1}
    assert provider.budgets == [12000, 24000]


def test_workflow_records_the_reviewer_verdict(d1_raw):
    result = run_workflow(d1_raw, SimulatedProvider())
    assert result.review == {"verdict": "pass", "issues": [], "gateClean": True}
    assert run_single(d1_raw, SimulatedProvider()).review is None


def test_parse_json_normalizes_lookalike_hyphens_but_keeps_dashes():
    parsed = parse_json('{"t": ["retrieval\u2011augmented\u00a0generation", "a \u2014 b"]}')
    assert parsed["t"] == ["retrieval-augmented generation", "a \u2014 b"]


def test_parse_json_rejects_non_objects():
    with pytest.raises(ValueError):
        parse_json("[1, 2]")


class FakeConverse:
    def __init__(self, content=None, error=None):
        self.content, self.error, self.requests = content, error, []

    def converse(self, **request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return {"output": {"message": {"content": self.content}}, "usage": {"inputTokens": 12, "outputTokens": 7},
                "metrics": {"latencyMs": 340}}


def test_bedrock_schema_mode_uses_native_structured_outputs():
    client = FakeConverse([{"text": '{"ok": true}'}])
    provider = BedrockProvider("model-x", client=client, effort="low", extra_fields={"thinking": {"type": "disabled"}})
    schema = {"type": "object", "properties": {"a": {"type": "string", "maxLength": 5},
                                               "b": {"type": "array", "minItems": 3, "maxItems": 9,
                                                     "items": {"type": "object", "properties": {}}}}}
    assert json.loads(provider.invoke(stage="single-repair", system="s", user="u", schema=schema).text) == {"ok": True}
    request = client.requests[0]
    assert "toolConfig" not in request and request["additionalModelRequestFields"] == {"thinking": {"type": "disabled"}}
    config = request["outputConfig"]
    assert config["effort"] == "low"
    sent = config["textFormat"]["structure"]["jsonSchema"]
    assert sent["name"] == "single-repair"
    strict = json.loads(sent["schema"])
    assert strict["additionalProperties"] is False and "maxLength" not in strict["properties"]["a"]
    assert strict["properties"]["b"]["minItems"] == 1 and "maxItems" not in strict["properties"]["b"]
    assert strict["properties"]["b"]["items"]["additionalProperties"] is False


def test_every_stage_schema_is_accepted_by_the_structured_output_subset():
    def walk(node):
        if isinstance(node, dict):
            assert not {"minLength", "maxLength", "maxItems", "minimum", "maximum"} & node.keys()
            assert node.get("minItems", 0) <= 1
            if node.get("type") == "object":
                assert node["additionalProperties"] is False and set(node["required"]) == set(node["properties"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
    for schema in STAGE_SCHEMAS.values():
        walk(strict_schema(schema))


def test_bedrock_tool_mode_forces_structured_output():
    client = FakeConverse([{"toolUse": {"name": "emit_result", "input": {"ok": True}}}])
    response = BedrockProvider("model-x", structured="tool", client=client).invoke(
        stage="single", system="sys", user="usr", schema={"type": "object"})
    request = client.requests[0]
    assert request["toolConfig"]["toolChoice"] == {"tool": {"name": "emit_result"}}
    assert request["inferenceConfig"]["temperature"] == 0.0 and request["system"] == [{"text": "sys"}]
    assert json.loads(response.text) == {"ok": True}
    assert (response.input_tokens, response.output_tokens, response.latency_ms) == (12, 7, 340)


def test_bedrock_prompt_mode_has_no_tool_config():
    client = FakeConverse([{"text": '{"ok": true}'}])
    provider = BedrockProvider("model-x", structured="prompt", client=client)
    assert json.loads(provider.invoke(stage="s", system="a", user="b", schema={"type": "object"}).text) == {"ok": True}
    assert "toolConfig" not in client.requests[0]


def test_a_model_that_rejects_temperature_is_retried_without_it_and_remembered():
    class Rejected(Exception):
        response = {"Error": {"Code": "ValidationException"}}

    class NoTemperature(FakeConverse):
        def converse(self, **request):
            self.requests.append(request)
            if "temperature" in request["inferenceConfig"]:
                raise Rejected("This model doesn't support the temperature field. Remove temperature and try again.")
            return {"output": {"message": {"content": [{"text": "{}"}]}}, "usage": {}, "metrics": {}}
    client = NoTemperature()
    provider = BedrockProvider("model-x", structured="prompt", client=client)
    provider.invoke(stage="s", system="a", user="b")
    provider.invoke(stage="s", system="a", user="b")
    assert [("temperature" in r["inferenceConfig"]) for r in client.requests] == [True, False, False]


def test_only_a_temperature_validation_error_is_retried_and_a_failed_retry_is_wrapped():
    class Throttled(Exception):
        response = {"Error": {"Code": "ThrottlingException"}}

    class Invalid(Exception):
        response = {"Error": {"Code": "ValidationException"}}
    throttled = FakeConverse(error=Throttled("temperature too high, slow down"))
    with pytest.raises(ProviderError, match="ThrottlingException"):
        BedrockProvider("model-x", client=throttled).invoke(stage="s", system="a", user="secret prompt")
    assert len(throttled.requests) == 1
    always = FakeConverse(error=Invalid("temperature is not supported"))
    with pytest.raises(ProviderError) as error:
        BedrockProvider("model-x", client=always).invoke(stage="s", system="a", user="secret prompt")
    assert len(always.requests) == 2 and "secret" not in str(error.value)


def test_bedrock_errors_are_wrapped_without_leaking_prompt():
    class Denied(Exception):
        response = {"Error": {"Code": "AccessDeniedException"}}
    provider = BedrockProvider("model-x", client=FakeConverse(error=Denied("secret prompt text")))
    with pytest.raises(ProviderError) as error:
        provider.invoke(stage="single", system="a", user="secret prompt text")
    assert "AccessDeniedException" in str(error.value) and "secret" not in str(error.value)


def test_provider_failure_becomes_error_status(d1_raw):
    class Down:
        model_id = "down"

        def invoke(self, **_):
            raise ProviderError("boom")
    for run in STRATEGIES:
        result = run(d1_raw, Down())
        assert result.status == "error" and result.error == "boom"


class DropsField(SimulatedProvider):
    """Faithful, except the first `times` replies of `stage` omit one required field."""

    def __init__(self, stage, field, times):
        super().__init__()
        self.stage, self.field, self.times = stage, field, times

    def invoke(self, **request):
        response = super().invoke(**request)
        if request["stage"] == self.stage and self.times:
            self.times -= 1
            reply = json.loads(response.text)
            del reply[self.field]
            return ModelResponse(json.dumps(reply), response.input_tokens, response.output_tokens, 0.0)
        return response


@pytest.mark.parametrize("run, stage, field", [
    (run_workflow, "reviewer", "issues"), (run_workflow, "triage", "groups"), (run_single, "triage", "groups")])
def test_intermediate_reply_missing_a_field_is_retried_once(d1_raw, run, stage, field):
    result = run(d1_raw, DropsField(stage, field, 1))
    assert result.status == "ok" and result.meter.retries == 1


@pytest.mark.parametrize("run", STRATEGIES)
def test_persistent_triage_mismatch_is_an_error_status_not_a_crash(d1_raw, run):
    result = run(d1_raw, DropsField("triage", "groups", 2))
    assert result.status == "error" and "does not match its schema" in result.error
