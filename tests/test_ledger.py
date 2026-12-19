import json

import pytest

from conftest import SAMPLES, TODAY, raw_context, triaged
from evidence_grounded_resume_generator.cli import main
from evidence_grounded_resume_generator.contracts.schemas import ANSWER_KINDS, LEDGER_SCHEMA, MAX_QUESTION_CHARS
from evidence_grounded_resume_generator.evaluation.matrix import build_scenario_context, load_scenario
from evidence_grounded_resume_generator.evidence.activity import InputError
from evidence_grounded_resume_generator.evidence.facts import CandidateFact, accept_questions
from evidence_grounded_resume_generator.evidence.ledger import Ledger, record_hash, triage_key
from evidence_grounded_resume_generator.generation.prompts import PROMPT_VERSION
from evidence_grounded_resume_generator.generation.strategies import run_single, run_workflow
from evidence_grounded_resume_generator.models.base import ProviderError
from evidence_grounded_resume_generator.models.simulated import SimulatedProvider
from evidence_grounded_resume_generator.validation.gate import validate_output

STRATEGIES = [run_single, run_workflow]
D12 = "d12-candidate-answers"


class Recorder(SimulatedProvider):
    """Faithful simulator that remembers each stage and the payload it was sent."""

    def __init__(self):
        super().__init__("faithful")
        self.calls: list[tuple[str, str]] = []

    def invoke(self, **kwargs):
        self.calls.append((kwargs["stage"], kwargs["user"]))
        return super().invoke(**kwargs)

    def stages(self) -> list[str]:
        return [stage for stage, _ in self.calls]


def _key(ctx) -> str:
    return triage_key(SimulatedProvider().model_id, PROMPT_VERSION, ctx.vacancy)


def _run_with_ledger(ledger: Ledger, name: str, run=run_single, **overrides):
    ctx = raw_context(name, **overrides)
    ctx = ledger.prime(ctx, _key(ctx))
    provider = Recorder()
    result = run(ctx, provider)
    ledger.record_run(ctx, _key(ctx), result.triage, result.questions, result.clarified)
    return result, provider


def _output(text: str, ids: list[str]) -> dict:
    return {"professionalSummary": None, "skills": [], "warnings": [],
            "experience": {"company": "Acme Labs", "role": "AI Engineer", "startDate": "2026-01", "endDate": "2026-12",
                           "bullets": [{"text": text, "evidenceIds": ids, "confidence": "high"}]}}


def test_candidate_answers_are_validated_before_use():
    with pytest.raises(InputError):
        CandidateFact.from_dict({"kind": "guess", "anchorId": "pr-1", "text": "x"})
    fact = CandidateFact.from_dict({"kind": "period", "anchorId": "pr-1", "range": ["2026-05", "2026-07"]})
    assert CandidateFact.from_dict(fact.to_dict()) == fact


def test_attribution_and_period_answers_remove_records_before_any_model_call():
    ctx = raw_context(D12)
    candidates = {r.id for r in ctx.candidates}
    assert not {"pr-520", "commit-520a1", "pr-530", "commit-530a1"} & candidates
    assert {"pr-501", "pr-512", "pr-540"} <= candidates
    assert {"pr-530", "commit-530a1"} <= ctx.out_of_range_ids


def test_a_confirmed_figure_is_allowed_only_in_bullets_about_its_initiative():
    ctx = triaged(raw_context(D12))
    own = validate_output(_output("Automated agent releases, cutting release time from 30 minutes to under 5",
                                  ["pr-501"]), ctx)
    other = validate_output(_output("Added evaluation cases for prompt injection, cutting review time by 30 minutes",
                                    ["pr-540"]), ctx)
    assert "unsupported-figure" not in own.codes
    assert "unsupported-figure" in other.codes


def test_a_confirmed_figure_cannot_reach_the_summary_but_scope_wording_can():
    ctx = triaged(raw_context(D12))
    bullets = [{"text": "Automated agent releases with a single-command pipeline", "evidenceIds": ["pr-501"],
                "confidence": "high"}]

    def summary(text):
        output = _output("unused", ["pr-501"])
        output["experience"]["bullets"] = bullets
        return validate_output({**output, "professionalSummary": text}, ctx)

    assert "unsupported-figure" in summary("Delivers agents and cuts release time to under 5 minutes.").codes
    assert summary("Builds a reference implementation readiness agent and its release pipeline.").ok


def test_disowned_records_cannot_be_cited():
    ctx = triaged(raw_context(D12))
    report = validate_output(_output("Integrated a shared retry library into the HTTP clients", ["pr-520"]), ctx)
    assert "ineligible-evidence" in report.codes


def test_statements_reach_only_their_group_in_the_payload():
    ctx = triaged(raw_context(D12, answers=[
        {"kind": "figure", "anchorId": "pr-501", "text": "Release time went from 30 minutes to under 5 minutes."}]))
    clusters = {e["id"]: c for c in ctx.payload()["clusters"] for e in c["evidence"]}
    assert "30 minutes" in " ".join(clusters["pr-501"]["candidateStatements"])
    assert "candidateStatements" not in clusters["pr-540"]
    assert all("candidateStatements" not in c for c in triaged(raw_context("d1-clear-initiative")).payload()["clusters"])


def test_a_scope_statement_reaches_every_group_of_its_system():
    ctx = triaged(raw_context(D12))
    clusters = {e["id"]: c for c in ctx.payload()["clusters"] for e in c["evidence"]}
    assert all("reference implementation" in " ".join(clusters[i]["candidateStatements"])
               for i in ("pr-512", "pr-540"))
    assert "30 minutes" not in " ".join(clusters["pr-540"]["candidateStatements"])


def test_a_scope_answer_reaches_the_writer_and_the_reviewer():
    provider = Recorder()
    run_workflow(raw_context(D12), provider)
    payloads = dict(provider.calls)
    assert "reference implementation" in payloads["writer"] and "reference implementation" in payloads["reviewer"]
    assert '"candidate_scope"' in payloads["writer"] and '"candidate_scope"' in payloads["reviewer"]
    assert '"candidate_scope"' not in triaged(raw_context("d1-clear-initiative")).payload()


def test_an_unchanged_history_reuses_the_saved_triage_without_a_call():
    ledger = Ledger()
    first, provider = _run_with_ledger(ledger, "d1-clear-initiative")
    assert "triage" in provider.stages()
    second, provider = _run_with_ledger(ledger, "d1-clear-initiative")
    assert "triage" not in provider.stages() and "clarify" not in provider.stages()
    assert second.triage == first.triage and second.output == first.output


def test_only_new_or_changed_records_are_triaged_again():
    ledger = Ledger()
    _run_with_ledger(ledger, "d1-clear-initiative")
    ledger.hashes["pr-180"] = "changed"
    result, provider = _run_with_ledger(ledger, "d1-clear-initiative")
    triage_payloads = [user for stage, user in provider.calls if stage == "triage"]
    assert len(triage_payloads) == 1 and '"pr-180"' in triage_payloads[0] and '"pr-142"' not in triage_payloads[0]
    assert result.status == "ok" and ledger.hashes["pr-180"] != "changed"


def test_widening_the_period_triages_only_the_new_months():
    ledger = Ledger()
    _run_with_ledger(ledger, "d1-clear-initiative", end="2026-08")
    result, provider = _run_with_ledger(ledger, "d1-clear-initiative")
    triage_payloads = [user for stage, user in provider.calls if stage == "triage"]
    assert len(triage_payloads) == 1 and '"pr-155"' in triage_payloads[0] and '"pr-142"' not in triage_payloads[0]
    assert result.status == "ok" and {"pr-142", "pr-155"} <= set(ledger.hashes)


def test_another_model_or_prompt_version_invalidates_the_saved_triage():
    ledger = Ledger()
    _run_with_ledger(ledger, "d1-clear-initiative")
    ctx = raw_context("d1-clear-initiative")
    primed = ledger.prime(ctx, triage_key("other-model", PROMPT_VERSION, ctx.vacancy))
    assert primed.prior_triage is None and any("triaged again" in note for note in primed.notes)


@pytest.mark.parametrize("run", STRATEGIES)
def test_questions_are_asked_once_per_group_and_tied_to_eligible_records(run):
    ledger = Ledger()
    result, provider = _run_with_ledger(ledger, "d1-clear-initiative", run)
    assert provider.stages().count("clarify") == 1 and result.questions
    eligible = {i for i in raw_context("d1-clear-initiative").known_ids}
    assert all(q["anchorId"] in eligible for q in ledger.pending())
    again, provider = _run_with_ledger(ledger, "d1-clear-initiative", run)
    assert "clarify" not in provider.stages() and again.questions == []


def test_both_architectures_ask_the_same_questions():
    single, _ = _run_with_ledger(Ledger(), "d1-clear-initiative", run_single)
    workflow, _ = _run_with_ledger(Ledger(), "d1-clear-initiative", run_workflow)
    assert single.questions == workflow.questions


def test_without_a_ledger_nothing_is_asked():
    provider = Recorder()
    run_single(raw_context("d1-clear-initiative"), provider)
    assert "clarify" not in provider.stages()


@pytest.mark.parametrize("run", STRATEGIES)
def test_a_failed_clarify_call_is_noted_and_the_run_goes_on(run):
    class FailingClarify(Recorder):
        def invoke(self, **kwargs):
            if kwargs["stage"] == "clarify":
                raise ProviderError("Bedrock call failed in stage 'clarify': ThrottlingException")
            return super().invoke(**kwargs)

    ctx = raw_context("d1-clear-initiative")
    ctx = Ledger().prime(ctx, _key(ctx))
    result = run(ctx, FailingClarify())
    assert result.status == "ok" and result.questions == [] and result.clarified == []
    assert any("no questions were asked" in w for w in result.output["warnings"])


def test_code_keeps_only_questions_it_can_tie_to_a_group():
    cluster_of = {"pr-1": "cl-001", "commit-1": "cl-001", "pr-2": "cl-002"}
    reply = {"questions": [
        {"anchorId": "pr-9", "kind": "figure", "question": "Made-up record?"},
        {"anchorId": "pr-1", "kind": "figure", "question": "What changed?"},
        {"anchorId": "commit-1", "kind": "figure", "question": "Same group and kind again?"},
        {"anchorId": "pr-1", "kind": "scope", "question": "Is it used by other teams?"},
        {"anchorId": "pr-1", "kind": "attribution", "question": "A third one for the same group?"},
        {"anchorId": "pr-2", "kind": "figure", "question": "Asked in an earlier run."},
    ]}
    asked = ({"anchorId": "pr-2", "kind": "figure", "question": "Asked in an earlier run."},)
    accepted = accept_questions(reply, cluster_of, asked)
    assert [(q["anchorId"], q["kind"]) for q in accepted] == [("pr-1", "figure"), ("pr-1", "scope")]


def test_ledger_round_trips_and_refuses_a_corrupt_file(tmp_path):
    ledger = Ledger()
    _run_with_ledger(ledger, "d1-clear-initiative")
    path = tmp_path / "ledger.json"
    ledger.save(path)
    loaded = Ledger.load(path)
    assert loaded.triage == ledger.triage and loaded.questions == ledger.questions and loaded.hashes == ledger.hashes
    path.write_text(json.dumps({"version": 2, "triage": None, "clarified": [], "questions": []}), encoding="utf-8")
    with pytest.raises(InputError):
        Ledger.load(path)
    assert not list(tmp_path.glob("*.tmp"))


def test_the_ledger_schema_matches_the_code_limits():
    item = LEDGER_SCHEMA["properties"]["questions"]["items"]["properties"]
    assert tuple(item["kind"]["enum"]) == ANSWER_KINDS and item["question"]["maxLength"] == MAX_QUESTION_CHARS


@pytest.mark.parametrize("content", ["not json", '{"id": "q-1"}', '[{"text": "no id"}]', '["q-1"]'])
def test_a_malformed_answers_file_is_refused_without_changing_the_ledger(tmp_path, content, capsys):
    ledger = Ledger()
    ledger.record_run(raw_context(D12), "k", None, [{"anchorId": "pr-540", "kind": "figure", "question": "Result?"}], [])
    path, answers = tmp_path / "ledger.json", tmp_path / "answers.json"
    ledger.save(path)
    answers.write_text(content, encoding="utf-8")
    assert main(["answer", "--ledger", str(path), "--file", str(answers)]) == 1
    assert Ledger.load(path).pending() and "Input rejected" in capsys.readouterr().err


def test_answers_are_validated_and_only_effective_ones_become_facts():
    ledger = Ledger()
    ledger.record_run(raw_context(D12), "k", None, [
        {"anchorId": "pr-501", "kind": "figure", "question": "Result?"},
        {"anchorId": "pr-530", "kind": "period", "question": "Another employer?"},
        {"anchorId": "pr-540", "kind": "figure", "question": "Result?"}], [])
    with pytest.raises(InputError):
        ledger.answer("q-2", text="yes")  # a period needs a range
    with pytest.raises(InputError):
        ledger.answer("q-9", text="x")
    ledger.answer("q-1", text="Release time went from 30 minutes to under 5 minutes.")
    ledger.answer("q-2", period=["2026-05", "2026-07"])
    ledger.answer("q-3")  # "no number": closes the question, changes nothing
    assert [f.kind for f in ledger.facts()] == ["figure", "period"] and not ledger.pending()


def test_record_hash_follows_what_the_triage_reads():
    record = raw_context("d1-clear-initiative").candidates[0]
    before = record_hash(record)
    record.title += " (edited)"
    assert record_hash(record) != before


def test_cli_ledger_journey_asks_then_uses_answers_without_triaging_again(tmp_path, capsys):
    ledger_path, out = tmp_path / "ledger.json", tmp_path / "run"
    args = ["generate", "--activity", str(SAMPLES / "d1-clear-initiative.activity.json"),
            "--scenario", str(SAMPLES / "d1-clear-initiative.scenario.json"),
            "--ledger", str(ledger_path), "--out", str(out)]
    assert main(args) == 0
    pending = Ledger.load(ledger_path).pending()
    assert pending
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps([{"id": pending[0]["id"], "text": "Cut review time from 2 days to 4 hours."}]),
                       encoding="utf-8")
    assert main(["answer", "--ledger", str(ledger_path), "--file", str(answers)]) == 0
    assert main(["questions", "--ledger", str(ledger_path), "--all"]) == 0
    assert main(args) == 0
    saved = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert "triage" not in saved["metrics"]["latencyMsByStage"] and saved["status"] == "ok"
    assert any("4 hours" in b["text"] for b in saved["output"]["experience"]["bullets"])
    assert "Cut review time" in capsys.readouterr().out


def test_scenario_answers_and_ledger_facts_combine():
    scenario = load_scenario(SAMPLES / f"{D12}.scenario.json")
    extra = (CandidateFact.from_dict({"kind": "attribution", "anchorId": "pr-550", "exclude": True}),)
    ctx = build_scenario_context(SAMPLES / f"{D12}.activity.json", scenario, TODAY, facts=extra)
    assert "pr-550" not in {r.id for r in ctx.candidates} and len(ctx.facts) == 5
