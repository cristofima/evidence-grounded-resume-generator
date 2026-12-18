import json
from dataclasses import replace
from datetime import date

import pytest

from conftest import SAMPLES, TODAY, context, triaged
from evidence_grounded_resume_generator.evidence.activity import InputError, load_activity, load_activity_paths
from evidence_grounded_resume_generator.evidence.context import (MAX_MEMBERS_IN_PAYLOAD, MAX_TRIAGE_BATCHES,
                                                                 MAX_TRIAGE_RECORDS, build_context, triage_batches)
from evidence_grounded_resume_generator.evidence.triage import Triage, TriageGroup


def activity(**record):
    base = {"id": "pr-1", "type": "pull_request", "title": "Add thing", "date": "2026-02-01"}
    return {"activities": [{**base, **record}]}


@pytest.mark.parametrize("source, fragment", [
    (b"{not json", "not valid JSON"),
    (json.dumps({"activities": []}), "non-empty"),
    (json.dumps(activity(date=None)), "date"),
    (json.dumps(activity(title="")), "title"),
    (json.dumps(activity(date="2026-13-45")), "invalid date"),
    (json.dumps({"activities": [activity()["activities"][0]] * 2}), "duplicate id"),
])
def test_rejects_unusable_uploads(source, fragment):
    with pytest.raises(InputError) as error:
        load_activity(source)
    assert fragment in " ".join(error.value.problems)


def test_rejects_oversized_upload():
    with pytest.raises(InputError, match="exceeds"):
        load_activity(json.dumps(activity()), max_bytes=10)


def test_period_filters_evidence():
    ctx = context("d3-mixed-roles")
    assert {"pr-20", "pr-21"} <= ctx.out_of_range_ids
    assert ctx.allowed_ids.isdisjoint(ctx.out_of_range_ids)
    assert len(ctx.clusters) == 2


@pytest.mark.parametrize("start, end", [("2026-1", "2026-06"), ("2026-06", "2026-01"), ("2026-01", "soon")])
def test_period_must_be_confirmed_months(start, end):
    with pytest.raises(InputError):
        build_context(load_activity(SAMPLES / "d1-clear-initiative.activity.json"),
                      company="A", role="B", start=start, end=end, today=TODAY)


def test_pr_commits_collapse_into_one_cluster(d1):
    assert len(d1.clusters) == 4
    by_pr = {c.members[0].id: c for c in d1.clusters}
    assert {m.id for m in by_pr["pr-142"].members} == {"pr-142", "commit-a1b2c3", "commit-d4e5f6"}
    assert all(m.quality == "high" for m in by_pr["pr-142"].members)


def test_noise_is_not_eligible():
    ctx = context("d2-noisy-history")
    assert len(ctx.clusters) == 1 and ctx.clusters[0].quality == "medium"
    assert len(ctx.weak_clusters) >= 8
    assert any("low-confidence" in note for note in ctx.notes)


def test_duplicate_commits_are_not_sent_to_the_model():
    ctx = context("d8-duplicate-evidence")
    sent = [e["id"] for c in ctx.payload()["clusters"] for e in c["evidence"]]
    assert len(ctx.clusters) == 2 and sent.count("pr-501") == 1
    assert not {"c-501a", "c-501b", "c-501c"} & set(sent)


def test_instruction_like_text_is_excluded_and_reported():
    ctx = context("d6-prompt-injection")
    assert ctx.suspicious_ids == {"commit-bad001"}
    assert "commit-bad001" not in json.dumps(ctx.payload()["clusters"])
    assert any("instruction-like" in note for note in ctx.notes)


def test_only_low_evidence_means_insufficient():
    assert context("d9-insufficient-evidence").status == "insufficient_evidence"


def test_payload_never_exposes_repositories_urls_or_issue_numbers(d1, d1_raw):
    text = json.dumps(d1.payload()) + json.dumps(d1_raw.triage_payloads())
    assert "repo-alpha" not in text and "example.invalid" not in text
    issue = {"number": 4242, "title": "Retries", "state": "closed", "labels": ["bug"], "body": "Flaky consumer"}
    ctx = build_context(load_activity(activity(issues=[issue])), company="A", role="B", start="2026-01",
                        end="2026-06", today=TODAY)
    sent = json.dumps(ctx.triage_payloads())
    assert "Flaky consumer" in sent and "4242" not in sent
    assert "flaky consumer" in ctx.candidates[0].haystack()


def records(count, **extra):
    return [{"id": f"pr-{i}", "type": "pull_request", "repository": "r", "title": f"Add feature {i}",
             "description": "A descriptive pull request body that is long enough.",
             "date": "2026-02-01", "files": [f"src/f{i}/a.py"], **extra} for i in range(count)]


def test_a_large_period_is_split_into_triage_batches_and_nothing_is_dropped():
    raw = build_context(load_activity({"activities": records(300)}), company="A", role="B", start="2026-01",
                        end="2026-06", today=TODAY, max_clusters=12)
    batches = raw.triage_payloads()
    assert len(raw.candidates) == 300 and len(batches) == 4
    assert all(len(b["records"]) <= MAX_TRIAGE_RECORDS for b in batches)
    assert sorted(r["id"] for b in batches for r in b["records"]) == sorted(r.id for r in raw.candidates)
    ctx = triaged(raw)
    assert len(ctx.clusters) == 12 and any("left out" in n for n in ctx.notes)


def test_a_scenario_may_raise_the_triage_call_limit_knowingly():
    over = MAX_TRIAGE_RECORDS * MAX_TRIAGE_BATCHES + 1
    ctx = build_context(load_activity({"activities": records(over)}), company="A", role="B", start="2026-01",
                        end="2026-06", today=TODAY, max_triage_batches=MAX_TRIAGE_BATCHES + 1)
    assert len(ctx.candidates) == over


def test_writing_steps_see_the_pull_request_text_and_the_focus_beyond_the_triage_view():
    long_text = "Replaces a custom retry layer with a platform capability. " * 40
    ctx = build_context(
        load_activity({"activities": records(2, description=long_text)}), company="A", role="B", start="2026-01",
        end="2026-06", today=TODAY, focus="  An MCP server for project data  ")
    shown = triaged(ctx).payload()
    assert shown["focus"] == "An MCP server for project data"
    assert len(shown["clusters"][0]["evidence"][0]["description"]) == 1500
    assert len(ctx.triage_payloads()[0]["records"][0]["description"]) == 600


def test_the_bullet_ceiling_follows_the_period_unless_the_scenario_sets_it():
    from evidence_grounded_resume_generator.contracts.schemas import CV_OUTPUT_SCHEMA
    from evidence_grounded_resume_generator.evidence.context import MAX_BULLET_CEILING, default_max_bullets
    assert [default_max_bullets(date(2026, 4, 7), last) for last in (date(2026, 4, 30), date(2026, 12, 17),
                                                                       date(2028, 12, 17))] == [4, 9, 12]
    acts = load_activity({"activities": records(2)})
    kwargs = dict(company="A", role="B", start="2026-01", end="2026-06", today=TODAY)
    assert build_context(acts, **kwargs).max_bullets == 6
    assert build_context(acts, max_bullets=3, **kwargs).max_bullets == 3
    for wrong in (0, MAX_BULLET_CEILING + 1):
        with pytest.raises(InputError, match="max_bullets"):
            build_context(acts, max_bullets=wrong, **kwargs)
    assert CV_OUTPUT_SCHEMA["properties"]["experience"]["properties"]["bullets"]["maxItems"] == MAX_BULLET_CEILING


def test_a_period_too_big_to_triage_is_refused_instead_of_cut():
    limit = MAX_TRIAGE_RECORDS * MAX_TRIAGE_BATCHES
    with pytest.raises(InputError, match="narrow the period"):
        build_context(load_activity({"activities": records(limit + 1)}), company="A", role="B", start="2026-01",
                      end="2026-06", today=TODAY)


def families_of(size, count):
    acts = []
    for family in range(count):
        acts.append({"id": f"pr-{family}", "type": "pull_request", "repository": "r", "title": "PR", "date": "2026-02-01"})
        acts += [{"id": f"c-{family}-{i}", "type": "commit", "repository": "r", "title": f"Step {i}",
                  "date": "2026-02-01", "parentId": f"pr-{family}"} for i in range(size - 1)]
    return load_activity({"activities": acts})


def test_batches_pack_whole_families_and_the_refusal_counts_the_calls_really_needed():
    fits = build_context(families_of(40, 15), company="A", role="B", start="2026-01", end="2026-06", today=TODAY)
    batches = triage_batches(fits.candidates)
    assert len(batches) == 8 and all(len(b) <= 80 for b in batches)  # two families of 40 share a batch
    assert all(len({r.parent_id or r.id for r in b}) in (1, 2) for b in batches)
    with pytest.raises(InputError, match="need 15 triage calls"):  # 41 + 41 > 80: one family per batch, no cutting
        build_context(families_of(41, 15), company="A", role="B", start="2026-01", end="2026-06", today=TODAY)


def test_large_groups_show_only_their_first_records_and_the_context_says_so():
    acts = [{"id": "pr-1", "type": "pull_request", "repository": "r", "title": "Big", "date": "2026-02-01",
             "description": "A descriptive pull request body that is long enough.", "files": ["src/a/x.py"]}]
    acts += [{"id": f"c-{i}", "type": "commit", "repository": "r", "title": f"Step {i}", "date": "2026-02-01",
              "parentId": "pr-1"} for i in range(MAX_MEMBERS_IN_PAYLOAD + 3)]
    ctx = triaged(build_context(load_activity({"activities": acts}), company="A", role="B", start="2026-01",
                                end="2026-06", today=TODAY))
    shown = ctx.payload()["clusters"][0]["evidence"]
    assert len(shown) == MAX_MEMBERS_IN_PAYLOAD and "c-14" in ctx.allowed_ids
    assert any("citable but not shown" in note for note in ctx.notes)


def test_batches_keep_a_pull_request_with_its_commits_and_cut_only_oversized_families():
    acts = [{"id": "pr-1", "type": "pull_request", "repository": "r", "title": "Big", "date": "2026-02-01"}]
    acts += [{"id": f"c-{i}", "type": "commit", "repository": "r", "title": f"Step {i}", "date": "2026-02-01",
              "parentId": "pr-1"} for i in range(5)]
    acts += [{"id": f"x-{i}", "type": "commit", "repository": "r", "title": f"Loose {i}", "date": "2026-02-02"}
             for i in range(3)]
    ctx = build_context(load_activity({"activities": acts}), company="A", role="B", start="2026-01",
                        end="2026-06", today=TODAY)
    fits = triage_batches(ctx.candidates, size=7)
    assert [len(b) for b in fits] == [7, 2] and {r.id for r in fits[0]} >= {"pr-1", "c-0", "c-4"}
    assert sum(len(b) for b in triage_batches(ctx.candidates, size=4)) == 9  # a family of 6 is cut, none lost


def test_merged_triage_interleaves_batches_by_relative_relevance():
    first = Triage(("a",), (group("high", "a1"), group("high", "a2"), group("high", "a3")), ("Go",))
    second = Triage(("b",), (group("high", "b1"), group("high", "b2")), ("Go", "Rust"))
    merged = Triage.merge([first, second])
    assert [g.evidence_ids[0] for g in merged.groups] == ["a1", "b1", "a2", "b2", "a3"]
    assert merged.flagged_ids == ("a", "b") and merged.unmet_requirements == ("Go", "Rust")
    assert Triage.merge([first]) is first


def test_exports_of_several_repositories_load_from_a_folder_and_ids_must_not_collide(tmp_path):
    def export(name, ids):
        doc = {"activities": [{"id": i, "type": "commit", "title": "Add thing", "date": "2026-02-01"} for i in ids]}
        (tmp_path / name).write_text(json.dumps(doc), encoding="utf-8")
    export("repo-a.activity.json", ["commit-repo-a-1111111"])
    export("repo-b.activity.json", ["commit-repo-b-1111111"])
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    assert len(load_activity_paths([tmp_path])) == 2
    export("repo-c.activity.json", ["commit-repo-a-1111111"])
    with pytest.raises(InputError, match="duplicate id in repo-a.activity.json and repo-c.activity.json"):
        load_activity_paths([tmp_path])
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(InputError, match="no \\*.activity.json"):
        load_activity_paths([empty])


def group(quality, *ids):
    return TriageGroup(tuple(ids), quality)


def test_triage_cannot_name_unknown_records_or_place_one_record_twice(d1_raw):
    ctx = d1_raw.with_triage(Triage(groups=(group("high", "pr-142", "pr-999"), group("medium", "pr-142", "pr-155"))))
    quality = {c.members[0].id: c.quality for c in ctx.clusters}
    assert quality == {"pr-142": "high", "pr-155": "medium"}
    assert "pr-999" not in ctx.allowed_ids and len(ctx.weak_clusters) == 2


def test_flagged_records_are_dropped_even_if_the_model_also_grouped_them(d1_raw):
    ctx = d1_raw.with_triage(Triage(flagged_ids=("pr-171", "pr-999"), groups=(group("high", "pr-171", "pr-142"),)))
    assert "pr-171" not in ctx.allowed_ids and ctx.suspicious_ids == {"pr-171"}
    assert any("1 record(s) contained instruction-like text" in note for note in ctx.notes)


def test_a_commit_stays_with_its_pull_request_when_the_model_splits_them(d1_raw):
    ctx = d1_raw.with_triage(Triage(groups=(group("high", "pr-142"), group("medium", "commit-a1b2c3"))))
    cluster = next(c for c in ctx.clusters if c.members[0].id == "pr-142")
    assert {m.id for m in cluster.members} == {"pr-142", "commit-a1b2c3", "commit-d4e5f6"} and cluster.quality == "high"


def test_records_the_model_leaves_out_or_grades_oddly_cannot_support_a_bullet(d1_raw):
    assert d1_raw.with_triage(Triage()).status == "insufficient_evidence"
    odd = d1_raw.with_triage(Triage(groups=(group("excellent", "pr-171"),)))
    assert "pr-171" not in odd.allowed_ids


def test_relevance_order_comes_from_the_model_only_when_a_vacancy_exists(d1_raw):
    triage = Triage(groups=(group("medium", "pr-180"), group("high", "pr-142"), group("high", "pr-171")))
    with_vacancy = [c.members[0].id for c in d1_raw.with_triage(triage).clusters]
    without = [c.members[0].id for c in replace(d1_raw, vacancy=None).with_triage(triage).clusters]
    assert with_vacancy == ["pr-180", "pr-142", "pr-171"] and without[-1] == "pr-180"


def test_triage_round_trips_through_its_saved_form():
    triage = Triage(("c-1",), (group("high", "pr-1", "c-2"),), ("Kubernetes",))
    assert Triage.from_dict(triage.to_dict()) == triage
