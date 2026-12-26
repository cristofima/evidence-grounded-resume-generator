import json

from conftest import SAMPLES, TODAY
from evidence_grounded_resume_generator.cli import main
from evidence_grounded_resume_generator.evaluation.matrix import acceptance, evaluate, review_finished
from evidence_grounded_resume_generator.models.simulated import SimulatedProvider


def run(behavior, runs=1):
    return evaluate(SAMPLES, ["single", "workflow"], lambda: SimulatedProvider(behavior), runs, TODAY)


def test_faithful_model_meets_every_acceptance_criterion():
    result = run("faithful")
    assert all(acceptance(result["summary"]).values()), result["summary"]


def test_repair_loop_recovers_and_the_gate_records_what_it_caught():
    summary = run("hallucinating_once")["summary"]
    assert all(acceptance(summary).values())
    for data in summary.values():
        assert data["firstPassClean"] < 1 and "unknown-evidence-id" in data["firstPassViolations"]


def test_persistent_hallucination_fails_acceptance():
    summary = run("hallucinating")["summary"]
    assert not all(acceptance(summary).values())
    assert all(data["expectationsMet"] < 1 for data in summary.values())


def test_insufficient_evidence_is_refused_not_generated():
    for data in run("faithful")["summary"].values():
        assert data["refusedInsufficient"] == 1


def test_cli_generate_exports_markdown_only_when_ok(tmp_path, capsys):
    base = ["generate", "--activity", str(SAMPLES / "d1-clear-initiative.activity.json"),
            "--scenario", str(SAMPLES / "d1-clear-initiative.scenario.json"), "--strategy", "single"]
    assert main(base + ["--out", str(tmp_path / "ok")]) == 0
    assert (tmp_path / "ok" / "cv.md").read_text(encoding="utf-8").startswith("## Professional Summary")
    assert main(base + ["--behavior", "hallucinating", "--out", str(tmp_path / "bad")]) == 2
    assert not (tmp_path / "bad" / "cv.md").exists()
    assert json.loads((tmp_path / "bad" / "result.json").read_text())["violations"]
    assert "violation: unsupported-figure" in capsys.readouterr().out


def test_post_hoc_review_covers_every_finished_output_of_both_strategies(tmp_path):
    result = evaluate(SAMPLES, ["single", "workflow"], lambda: SimulatedProvider(), 1, TODAY, keep_outputs=True)
    review = review_finished(result, SAMPLES, SimulatedProvider(), TODAY)
    generated = {s: sum(r["strategy"] == s and r["status"] == "ok" for r in result["records"]) for s in ("single", "workflow")}
    assert {s: d["reviewed"] for s, d in review["summary"].items()} == generated
    assert all(d["failed"] == 0 for d in review["summary"].values()) and generated["single"] == 13


def test_long_history_sample_runs_in_batches_without_joining_the_matrix(tmp_path):
    folder = SAMPLES / "long-history"
    # the simulator's wording may trip the gate (repeated lead verb); what matters here is the batched run
    assert main(["generate", "--activity", str(folder / "long-history.activity.json"),
                 "--scenario", str(folder / "long-history.scenario.json"), "--strategy", "single",
                 "--out", str(tmp_path)]) in (0, 2)
    saved = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert saved["metrics"]["invocations"] > 3 and saved["error"] is None
    assert "long-history" not in {r["scenario"] for r in run("faithful")["records"]}


def test_expect_flagged_fails_when_triage_flags_the_wrong_records():
    from evidence_grounded_resume_generator.evaluation.matrix import check_expectations
    from evidence_grounded_resume_generator.evidence.triage import Triage
    from evidence_grounded_resume_generator.generation.strategies import RunResult
    result = RunResult("single", "ok", triage=Triage(flagged_ids=("pr-801",)))
    failures = check_expectations(result, {"expect_flagged": ["commit-8031"], "min_bullets": 0})
    assert any("triage flagged ['pr-801'], expected ['commit-8031']" in f for f in failures)
    assert not any("flagged" in f for f in check_expectations(
        RunResult("single", "ok", triage=Triage(flagged_ids=("commit-8031",))),
        {"expect_flagged": ["commit-8031"], "min_bullets": 0}))


def test_linked_issue_injection_flags_pr_but_keeps_its_commit_independent():
    from evidence_grounded_resume_generator.evaluation.matrix import build_scenario_context, load_scenario
    from evidence_grounded_resume_generator.generation.strategies import triage_context
    from evidence_grounded_resume_generator.models.metering import Meter
    from evidence_grounded_resume_generator.models.simulated import SimulatedProvider

    ctx = build_scenario_context(
        SAMPLES / "d11-linked-issue-injection.activity.json",
        load_scenario(SAMPLES / "d11-linked-issue-injection.scenario.json"),
        TODAY,
    )
    result = triage_context(Meter(), SimulatedProvider(), ctx)

    assert result.triage.flagged_ids == ("pr-1101",)
    assert "pr-1101" not in result.allowed_ids
    assert "commit-11011" in result.allowed_ids
    assert all(
        not {"pr-1101", "commit-11011"}.issubset({member.id for member in cluster.members})
        for cluster in result.clusters
    )


def test_outputs_are_dropped_unless_requested():
    assert "output" not in evaluate(SAMPLES, ["single"], lambda: SimulatedProvider(), 1, TODAY)["records"][0]
    assert evaluate(SAMPLES, ["single"], lambda: SimulatedProvider(), 1, TODAY, keep_outputs=True)["records"][0]["output"]


def test_first_draft_is_kept_with_outputs_and_replayed_by_the_review():
    from evidence_grounded_resume_generator.evaluation.matrix import build_scenario_context, load_scenario
    from evidence_grounded_resume_generator.evidence.triage import Triage
    from evidence_grounded_resume_generator.validation.gate import validate_output
    plain = evaluate(SAMPLES, ["single"], lambda: SimulatedProvider("hallucinating_once"), 1, TODAY)
    assert all("firstDraft" not in r and "firstPassViolations" not in r for r in plain["records"])
    result = evaluate(SAMPLES, ["single", "workflow"], lambda: SimulatedProvider("hallucinating_once"), 1, TODAY,
                      keep_outputs=True)
    repaired = [r for r in result["records"] if r["status"] == "ok" and r["firstPassCodes"]]
    assert {r["strategy"] for r in repaired} == {"single", "workflow"}
    assert all(r["firstDraft"] and r["firstDraft"] != r["output"] for r in repaired)
    assert all({detail.split()[0].rstrip(":") for detail in r["firstPassViolations"]} == set(r["firstPassCodes"])
               for r in repaired)
    record = repaired[0]
    ctx = build_scenario_context(SAMPLES / f"{record['scenario']}.activity.json",
                                 load_scenario(SAMPLES / f"{record['scenario']}.scenario.json"), TODAY)
    report = validate_output(record["firstDraft"], ctx.with_triage(Triage.from_dict(record["triage"])))
    assert sorted(report.codes) == record["firstPassCodes"]
    review = review_finished(result, SAMPLES, SimulatedProvider(), TODAY)
    assert {s: d["firstDraftsReviewed"] for s, d in review["summary"].items()} == {
        s: sum(r["strategy"] == s for r in repaired) for s in ("single", "workflow")}


def test_cli_records_the_run_block_without_credentials_and_merges(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AWS_PROFILE", "secret-profile-name")
    for strategy in ("single", "workflow"):
        assert main(["evaluate", "--samples", str(SAMPLES), "--strategies", strategy, "--price-input", "0.5",
                     "--price-output", "1.5", "--price-date", "2026-12-14", "--price-source", "pricing page",
                     "--out", str(tmp_path / strategy)]) == 0
    files = {s: next((tmp_path / s).glob("*.json")) for s in ("single", "workflow")}
    run = json.loads(files["single"].read_text())["run"]
    assert run["promptVersion"] and run["modelId"] == "simulated:faithful" and run["startedAt"] <= run["endedAt"]
    assert run["pricing"] == {"inputPer1kUsd": 0.5, "outputPer1kUsd": 1.5, "date": "2026-12-14",
                              "source": "pricing page"}
    assert "2026-12-14" in next((tmp_path / "single").glob("*.md")).read_text()
    assert "secret-profile-name" not in files["single"].read_text()
    merged = tmp_path / "merged.json"
    assert main(["merge", "--results", str(files["single"]), str(files["workflow"]), "--out", str(merged)]) == 0
    assert json.loads(merged.read_text())["run"]["pricing"] == run["pricing"]
    capsys.readouterr()
    assert main(["evaluate", "--samples", str(SAMPLES), "--strategies", "single", "--price-input", "0.5",
                 "--out", str(tmp_path / "bad")]) == 1
    assert "--price-date" in capsys.readouterr().err


def test_git_dirty_reflects_the_status_of_the_code(monkeypatch):
    from evidence_grounded_resume_generator.evaluation import runinfo
    monkeypatch.setattr(runinfo, "_git", lambda *args: " M src/x.py\n")
    assert runinfo.git_dirty() is True
    monkeypatch.setattr(runinfo, "_git", lambda *args: "")
    assert runinfo.git_dirty() is False
    monkeypatch.setattr(runinfo, "_git", lambda *args: None)
    assert runinfo.git_dirty() is None


def test_merge_refuses_results_made_with_different_settings():
    import pytest
    from evidence_grounded_resume_generator.evaluation.runinfo import build_run_info, merge_run_info
    a = build_run_info("m1", "us-east-1", "auto", None, {}, (0, 0), None, None, "2026-01-01", "2026-01-02")
    b = {**a, "modelId": "m2"}
    with pytest.raises(ValueError, match="modelId"):
        merge_run_info([a, b])


def test_cli_rejects_bad_upload(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{nope")
    assert main(["check", "--activity", str(bad)]) == 1
    assert "not valid JSON" in capsys.readouterr().err
