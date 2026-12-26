import json
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import pytest

from conftest import SAMPLES, TODAY, raw_context, triaged
from evidence_grounded_resume_generator.cli import main
from evidence_grounded_resume_generator.contracts.schemas import (ANSWER_KINDS, LEDGER_SCHEMA, MAX_ANCHOR_TITLE,
                                                                  MAX_QUESTION_CHARS, MAX_THEME_TEXT, STAGE_THEMES)
from evidence_grounded_resume_generator.evaluation.matrix import build_scenario_context, load_scenario
from evidence_grounded_resume_generator.evidence.activity import InputError
from evidence_grounded_resume_generator.evidence.context import group_key
from evidence_grounded_resume_generator.evidence.facts import CandidateFact, accept_questions
from evidence_grounded_resume_generator.evidence.ledger import Ledger, record_hash, triage_key
from evidence_grounded_resume_generator.evidence.themes import (Theme, accept_assignments, apply_assignments,
                                                                carry_over)
from evidence_grounded_resume_generator.generation import prompts
from evidence_grounded_resume_generator.generation.judge import check_output
from evidence_grounded_resume_generator.generation.prompts import triage_prompt_hash
from evidence_grounded_resume_generator.generation.strategies import run_single, run_workflow
from evidence_grounded_resume_generator.models.base import ProviderError
from evidence_grounded_resume_generator.models.metering import Meter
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
    return triage_key(SimulatedProvider().model_id, triage_prompt_hash(), ctx.vacancy)


def _run_with_ledger(ledger: Ledger, name: str, run=run_single, **overrides):
    ctx = raw_context(name, **overrides)
    ctx = ledger.prime(ctx, _key(ctx))
    provider = Recorder()
    result = run(ctx, provider)
    ledger.record_run(ctx, _key(ctx), result.triage, result.questions, result.clarified, result.ledger_themes)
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


def judged_report(output, ctx):
    return check_output(Meter(), SimulatedProvider(), output, ctx)


def test_a_confirmed_figure_is_allowed_only_in_bullets_about_its_initiative():
    ctx = triaged(raw_context(D12))
    own = judged_report(_output("Automated agent releases, cutting release time from 30 minutes to under 5",
                                ["pr-501"]), ctx)
    other = judged_report(_output("Added evaluation cases for prompt injection, cutting review time by 30 minutes",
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
        return judged_report({**output, "professionalSummary": text}, ctx)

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
    primed = ledger.prime(ctx, triage_key("other-model", triage_prompt_hash(), ctx.vacancy))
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
    assert "clarify" not in provider.stages() and "themes" not in provider.stages()
    assert all("themeId" not in user for _, user in provider.calls)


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
    assert loaded.themes == ledger.themes and loaded.themes and loaded.clarified == ledger.clarified
    path.write_text(json.dumps({"version": 3, "triage": None, "themes": [], "clarified": [], "questions": []}), encoding="utf-8")
    with pytest.raises(InputError):
        Ledger.load(path)
    assert not list(tmp_path.glob("*.tmp"))


def test_a_ledger_saved_with_released_flags_still_loads():
    ledger = Ledger()
    _run_with_ledger(ledger, "d1-clear-initiative")
    data = ledger.to_dict()
    data["triage"]["result"]["releasedIds"] = ["pr-171"]
    assert Ledger.from_dict(data).triage == ledger.triage


def test_the_ledger_schema_matches_the_code_limits():
    item = LEDGER_SCHEMA["properties"]["questions"]["items"]["properties"]
    assert tuple(item["kind"]["enum"]) == ANSWER_KINDS and item["question"]["maxLength"] == MAX_QUESTION_CHARS
    assert item["anchor"]["properties"]["title"]["maxLength"] == MAX_ANCHOR_TITLE
    theme = LEDGER_SCHEMA["properties"]["themes"]["items"]["properties"]
    assert theme["name"]["maxLength"] == theme["system"]["maxLength"] == MAX_THEME_TEXT
    assert tuple(theme["stage"]["enum"]) == STAGE_THEMES


def test_a_question_carries_the_title_repository_and_date_of_its_record_set_by_code():
    ctx = raw_context(D12)
    record = next(r for r in ctx.candidates if r.id == "pr-540")
    ledger = Ledger()
    ledger.record_run(ctx, "k", None, [{"anchorId": "pr-540", "kind": "figure", "question": "Result?"},
                                       {"anchorId": "pr-unknown", "kind": "scope", "question": "Production?"}], [])
    known, unknown = ledger.questions
    assert known["anchor"] == {"title": record.title[:MAX_ANCHOR_TITLE], "repository": record.repository,
                               "date": record.date.isoformat()}
    assert "anchor" not in unknown  # a record this run did not see is not guessed at
    assert Ledger.from_dict(ledger.to_dict()).questions == ledger.questions


def test_a_question_saved_without_a_label_gets_one_when_its_record_is_next_seen_and_the_title_is_cut():
    ctx = raw_context(D12)
    ledger = Ledger()
    ledger.questions = [{"id": "q-1", "kind": "figure", "anchorId": "pr-540", "question": "Result?",
                         "status": "pending", "answer": None}]
    long_title = replace(next(r for r in ctx.candidates if r.id == "pr-540"), title="word  " * 60)
    ledger.record_run(replace(ctx, candidates=(long_title,)), "k", None, [], [])
    label = ledger.questions[0]["anchor"]
    assert len(label["title"]) == MAX_ANCHOR_TITLE and "  " not in label["title"]
    Ledger.from_dict(ledger.to_dict())  # the labeled ledger still passes the schema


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


LONG = SAMPLES / "long-history"


def _long_history_run(ledger: Ledger, end: str, run):
    scenario = load_scenario(LONG / "long-history.scenario.json")
    scenario["end"] = end
    ctx = build_scenario_context(LONG / "long-history.activity.json", scenario, date(2026, 12, 18))
    ctx = ledger.prime(ctx, _key(ctx))
    provider = Recorder()
    result = run(ctx, provider)
    ledger.record_run(ctx, _key(ctx), result.triage, result.questions, result.clarified, result.ledger_themes)
    return result, provider


@pytest.mark.parametrize("run", STRATEGIES)
def test_a_theme_that_spans_months_keeps_its_id_across_incremental_runs(run):
    ledger = Ledger()
    _long_history_run(ledger, "2026-04", run)
    billing = next(t for t in ledger.themes if t.name == "the billing service")
    assert "pr-repo-alpha-410" in billing.evidence_ids  # opened in April

    result, provider = _long_history_run(ledger, "2026-05", run)
    sent = {stage: [user for s, user in provider.calls if s == stage] for stage in ("triage", "themes")}
    assert sent["triage"] and all('"pr-repo-alpha-410"' not in user for user in sent["triage"])
    assert len(sent["themes"]) == 1 and '"pr-repo-alpha-410"' not in sent["themes"][0]
    after = [t for t in ledger.themes if t.name == "the billing service"]
    assert [t.id for t in after] == [billing.id]
    assert {"pr-repo-alpha-410", "pr-repo-alpha-429"} <= set(after[0].evidence_ids)  # April and May
    writing = [user for stage, user in provider.calls if stage in ("single", "writer")]
    assert f'"themeId": "{billing.id}"' in writing[0]
    # the simulator's wording may trip the gate on this sample (repeated lead verb); the themes are what matter here
    assert result.error is None and len(result.bullet_themes) == len(result.output["experience"]["bullets"])
    assert all(result.bullet_themes)


def test_a_new_triage_keeps_the_themes_without_asking_the_model():
    ledger = Ledger()
    _run_with_ledger(ledger, "d1-clear-initiative")
    before = [t.to_dict() for t in ledger.themes]
    ledger.key = "made-with-older-triage-prompts"
    _, provider = _run_with_ledger(ledger, "d1-clear-initiative")
    assert "triage" in provider.stages() and "themes" not in provider.stages()
    assert [t.to_dict() for t in ledger.themes] == before


def test_code_places_a_regrouped_group_by_most_of_its_records_and_moves_them():
    themes = [Theme("t-1", "Invoices", "a REST API", "build", ("a", "b")),
              Theme("t-2", "Exports", "a REST API", "build", ("c",))]
    regrouped = SimpleNamespace(id="cl-001", members=[SimpleNamespace(id=i) for i in ("a", "b", "c", "d")])
    unknown = SimpleNamespace(id="cl-002", members=[SimpleNamespace(id="e")])
    assigned, unplaced = carry_over([regrouped, unknown], themes)  # type: ignore[list-item]
    assert assigned == {"cl-001": "t-1"} and unplaced == [unknown]
    updated = apply_assignments(themes, [regrouped], assigned)  # type: ignore[list-item]
    assert updated[0].evidence_ids == ("a", "b", "c", "d") and updated[1].evidence_ids == ()
    # the emptied theme keeps its number, so a new theme never reuses it
    reply = {"assignments": [{"clusterId": "cl-002", "themeId": "new-1"}],
             "newThemes": [{"id": "new-1", "name": "Reports", "system": "a REST API", "stage": "build"}]}
    assert accept_assignments(reply, [unknown], updated)[1][0].id == "t-3"  # type: ignore[list-item]


def test_code_keeps_only_theme_assignments_it_can_verify():
    themes = [Theme("t-1", "Invoices", "a REST API", "build"), Theme("t-2", "Exports", "a REST API", "build")]
    clusters = [SimpleNamespace(id=f"cl-00{n}") for n in range(1, 5)]
    reply = {"assignments": [
        {"clusterId": "cl-001", "themeId": "t-1"},
        {"clusterId": "cl-001", "themeId": "new-1"},  # repeated group
        {"clusterId": "cl-002", "themeId": "new-1"},
        {"clusterId": "cl-003", "themeId": "new-1"},
        {"clusterId": "cl-004", "themeId": "t-9"},  # unknown theme
        {"clusterId": "cl-099", "themeId": "t-2"},  # unknown group
    ], "newThemes": [
        {"id": "new-1", "name": "Credit notes " + "x" * 80, "system": "a REST API", "stage": "build"},
        {"id": "new-2", "name": "Never used", "system": "a REST API", "stage": "build"},
        {"id": "t-1", "name": "Clash with a known ID", "system": "", "stage": "build"},
    ]}
    assigned, created = accept_assignments(reply, clusters, themes)  # type: ignore[arg-type]
    assert assigned == {"cl-001": "t-1", "cl-002": "t-3", "cl-003": "t-3"}
    assert [t.id for t in created] == ["t-3"] and created[0].name == "Credit notes"  # cut at a word, within MAX_THEME_TEXT


@pytest.mark.parametrize("run", STRATEGIES)
def test_a_failed_themes_call_is_noted_and_the_run_goes_on(run):
    class FailingThemes(Recorder):
        def invoke(self, **kwargs):
            if kwargs["stage"] == "themes":
                raise ProviderError("Bedrock call failed in stage 'themes': ThrottlingException")
            return super().invoke(**kwargs)

    ledger = Ledger()
    ctx = raw_context("d1-clear-initiative")
    ctx = ledger.prime(ctx, _key(ctx))
    result = run(ctx, FailingThemes())
    ledger.record_run(ctx, _key(ctx), result.triage, result.questions, result.clarified, result.ledger_themes)
    assert result.status == "ok" and ledger.themes == [] and all(ids == [] for ids in result.bullet_themes)
    assert any("could not be placed in a theme" in w for w in result.output["warnings"])


def test_the_triage_cache_survives_a_change_to_the_writing_rules(monkeypatch):
    before = triage_prompt_hash()
    original = prompts._read

    def edited(target: str):
        return lambda name: original(name) + (" One more rule." if name == target else "")

    monkeypatch.setattr(prompts, "_read", edited("constraints"))
    assert triage_prompt_hash() == before and "One more rule." in prompts.system_for("writer")
    monkeypatch.setattr(prompts, "_read", edited("triage"))
    assert triage_prompt_hash() != before


def test_a_version_1_ledger_is_upgraded_keeping_the_answers():
    ledger = Ledger()
    _run_with_ledger(ledger, "d1-clear-initiative")
    ledger.answer(ledger.pending()[0]["id"], text="Cut review time from 2 days to 4 hours.")
    data = ledger.to_dict()
    first = data["triage"]["result"]["groups"][0]["evidenceIds"]
    old = {"version": 1, "triage": data["triage"], "clarified": [group_key(first), "0123456789abcdef"],
           "questions": data["questions"]}
    upgraded = Ledger.from_dict(old)
    assert upgraded.upgraded_from == 1 and upgraded.triage is None and upgraded.themes == []
    assert upgraded.questions == ledger.questions and upgraded.facts() == ledger.facts()
    assert upgraded.clarified == set(first)
    assert Ledger.from_dict(upgraded.to_dict()).upgraded_from is None
    with pytest.raises(InputError):
        Ledger.from_dict({"version": 1})
