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
        assert data["firstPassClean"] < 1 and "unsupported-figure" in data["firstPassViolations"]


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


def test_post_hoc_review_covers_every_finished_output_of_both_strategies(tmp_path):
    result = evaluate(SAMPLES, ["single", "workflow"], lambda: SimulatedProvider(), 1, TODAY, keep_outputs=True)
    review = review_finished(result, SAMPLES, SimulatedProvider(), TODAY)
    generated = {s: sum(r["strategy"] == s and r["status"] == "ok" for r in result["records"]) for s in ("single", "workflow")}
    assert {s: d["reviewed"] for s, d in review["summary"].items()} == generated
    assert all(d["failed"] == 0 for d in review["summary"].values()) and generated["single"] == 9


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


def test_outputs_are_dropped_unless_requested():
    assert "output" not in evaluate(SAMPLES, ["single"], lambda: SimulatedProvider(), 1, TODAY)["records"][0]
    assert evaluate(SAMPLES, ["single"], lambda: SimulatedProvider(), 1, TODAY, keep_outputs=True)["records"][0]["output"]


def test_cli_rejects_bad_upload(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{nope")
    assert main(["check", "--activity", str(bad)]) == 1
    assert "not valid JSON" in capsys.readouterr().err
