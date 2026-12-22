import csv
import json

import pytest

from conftest import SAMPLES, TODAY
from evidence_grounded_resume_generator.cli import main
from evidence_grounded_resume_generator.evaluation.matrix import evaluate
from evidence_grounded_resume_generator.evaluation.scoring import (CRITERIA, build_sheet, load_candidates,
                                                                   read_scores, summarize_scores)
from evidence_grounded_resume_generator.evidence.activity import InputError
from evidence_grounded_resume_generator.generation.prompts import PROMPT_VERSION
from evidence_grounded_resume_generator.models.simulated import SimulatedProvider


@pytest.fixture(scope="module")
def result_file(tmp_path_factory):
    result = evaluate(SAMPLES, ["single", "workflow"], lambda: SimulatedProvider(), 2, TODAY, keep_outputs=True)
    path = tmp_path_factory.mktemp("scoring") / "result.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    return path


def sheet_of(path, **options):
    return build_sheet(load_candidates([path]), SAMPLES, **options)


def test_sheet_hides_the_arm_and_the_order_follows_the_seed(result_file):
    sheet, scores, key = sheet_of(result_file, seed=7)

    lowered = sheet.lower()
    # evidence text may say "workflow", so only headings and arm metadata are checked
    assert not any(word in lowered for word in ("simulated", "faithful", "strategy", "invocations", PROMPT_VERSION))
    assert not any(word in line for line in lowered.splitlines() if line.startswith("#")
                   for word in ("single", "workflow"))
    assert "### Cited evidence" in sheet and "cites: `" in sheet
    assert sheet_of(result_file, seed=7)[0] == sheet and sheet_of(result_file, seed=8)[0] != sheet
    first_arms = {next(r for r in key["rows"].values() if r["case"] == case)["arm"]["strategy"]
                  for case in {r["case"] for r in key["rows"].values()}}
    assert first_arms == {"single", "workflow"}
    assert {e["status"] for e in key["excluded"]} == {"insufficient_evidence"}
    assert len(scores) == len(key["rows"])


def test_per_cell_limits_the_runs_scored(result_file):
    assert {r["run"] for r in sheet_of(result_file, per_cell=1)[2]["rows"].values()} == {0}


def test_runs_are_numbered_per_arm_across_files_and_a_new_commit_is_a_new_arm(result_file, tmp_path):
    data = json.loads(result_file.read_text(encoding="utf-8"))
    data["run"] = {"gitCommit": "aaa"}
    first, second, third = (tmp_path / name for name in ("a.json", "b.json", "c.json"))
    first.write_text(json.dumps(data))
    second.write_text(json.dumps(data))
    third.write_text(json.dumps({**data, "run": {"gitCommit": "bbb"}}))

    same = build_sheet(load_candidates([first, second]), SAMPLES, per_cell=1)[2]
    other = build_sheet(load_candidates([first, third]), SAMPLES, per_cell=1)[2]

    assert len(other["rows"]) == 2 * len(same["rows"])


def test_a_file_that_is_not_a_result_is_refused(tmp_path):
    path = tmp_path / "review.json"
    path.write_text(json.dumps({"reviews": [], "summary": {}}))
    with pytest.raises(InputError, match="not an evaluate or generate result"):
        load_candidates([path], "d1-clear-initiative")


def test_a_scores_file_saved_in_a_legacy_encoding_is_read_but_a_lost_column_is_refused(result_file, tmp_path):
    key = sheet_of(result_file, per_cell=1)[2]
    path = tmp_path / "scores.csv"
    header = "row;groundedness;evidence_precision;skill_precision;usefulness;preference;notes\n"
    path.write_bytes((header + "R001;4;3;2;1;;revisión\n").encode("cp1252"))
    assert read_scores(path, key) == {"R001": dict(zip(CRITERIA, (4, 3, 2, 1)))}

    path.write_text("row;groundedness\nR001;4\n", encoding="utf-8")
    with pytest.raises(InputError, match="missing column"):
        read_scores(path, key)


def test_results_without_outputs_are_refused(tmp_path):
    path = tmp_path / "result.json"
    path.write_text(json.dumps(evaluate(SAMPLES, ["single"], lambda: SimulatedProvider(), 1, TODAY)))
    with pytest.raises(InputError, match="keep-outputs"):
        load_candidates([path])


def test_filled_semicolon_sheet_is_joined_per_arm(result_file, tmp_path):
    _, scores, key = sheet_of(result_file, per_cell=1)
    filled = tmp_path / "scores.csv"
    with filled.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["row", "case", *CRITERIA, "preference"], delimiter=";")
        writer.writeheader()
        for row in scores:
            single = key["rows"][row["row"]]["arm"]["strategy"] == "single"
            writer.writerow({**row, **dict.fromkeys(CRITERIA, 4 if single else 2), "preference": 1 if single else 2})

    summary = summarize_scores(read_scores(filled, key), key)

    cases = len({r["case"] for r in key["rows"].values()})
    assert f"Scored {len(scores)} of {len(scores)} rows" in summary
    assert f"| single | {cases} | 4.00 | 4.00 | 4.00 | 4.00 | {cases} of {cases} |" in summary
    assert f"| workflow | {cases} | 2.00 | 2.00 | 2.00 | 2.00 | 0 of {cases} |" in summary


def test_scores_out_of_range_or_half_filled_are_rejected(result_file, tmp_path):
    key = sheet_of(result_file, per_cell=1)[2]
    bad = tmp_path / "scores.csv"
    bad.write_text("row,groundedness,evidence_precision,skill_precision,usefulness,preference\n"
                   "R001,5,4,4,4,\nR002,4,,,,\nR999,1,1,1,1,\n", encoding="utf-8")
    with pytest.raises(InputError) as error:
        read_scores(bad, key)
    text = "; ".join(error.value.problems)
    assert "R001: groundedness" in text and "R002: evidence_precision" in text and "R999" in text


def test_cli_scores_generate_runs_and_keeps_filled_scores(tmp_path, capsys):
    files = []
    for strategy in ("single", "workflow"):
        out = tmp_path / strategy
        assert main(["generate", "--activity", str(SAMPLES / "d1-clear-initiative.activity.json"),
                     "--scenario", str(SAMPLES / "d1-clear-initiative.scenario.json"), "--strategy", strategy,
                     "--out", str(out)]) == 0
        files.append(out / "result.json")
    saved = json.loads(files[0].read_text())
    assert saved["scenario"] == "d1-clear-initiative" and saved["ledger"] is False
    assert saved["run"]["modelId"] == "simulated:faithful" and saved["run"]["promptVersion"]

    command = ["score-sheet", "--results", *map(str, files), "--samples", str(SAMPLES), "--out", str(tmp_path / "s")]
    assert main(command) == 0
    assert main(command) == 1
    assert "already exists" in capsys.readouterr().err
    assert main(["score-summary", "--scores", str(tmp_path / "s" / "scores.csv"),
                 "--key", str(tmp_path / "s" / "key.json")]) == 0
    assert "Scored 0 of 2 rows" in capsys.readouterr().out
