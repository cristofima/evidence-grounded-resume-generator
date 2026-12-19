import copy

import pytest

from conftest import context
from evidence_grounded_resume_generator.validation.gate import assemble, validate_output

GOOD = {
    "professionalSummary": None,
    "skills": [{"category": "AI Engineering", "evidenceIds": ["pr-171"],
                "items": [{"name": "Amazon Bedrock", "quote": "Amazon Bedrock"}]}],
    "bullets": [{"text": "Built a retrieval pipeline that serves grounded answers through Amazon Bedrock",
                 "evidenceIds": ["pr-171"], "confidence": "high"}],
    "warnings": [],
}


def check(ctx, mutate):
    generation = copy.deepcopy(GOOD)
    mutate(generation)
    return validate_output(assemble(generation, ctx), ctx)


def set_text(text):
    return lambda g: g["bullets"][0].update(text=text)


def test_good_output_passes(d1):
    assert check(d1, lambda g: None).ok


def skill(name, quote):
    return {"name": name, "quote": quote}


def set_items(*items):
    return lambda g: g["skills"][0].update(items=list(items))


@pytest.mark.parametrize("mutate, code", [
    (lambda g: g["bullets"][0].update(evidenceIds=["pr-999"]), "unknown-evidence-id"),
    (lambda g: g["bullets"][0].update(evidenceIds=[]), "schema"),
    (set_text("Built retrieval and improved recall by 40% through Amazon Bedrock"), "unsupported-figure"),
    (set_text("Built a pipeline across 12 repositories using Amazon Bedrock"), "blocked-count"),
    (set_text("Built a pipeline fixed in commit a1b2c3d using Amazon Bedrock"), "blocked-identifier"),
    (set_text("Built the retrieval pipeline in repo-alpha using Amazon Bedrock"), "blocked-identifier"),
    (set_text("Led retrieval pipeline delivery using Amazon Bedrock embeddings"), "unsupported-leadership"),
    (set_text("Built retrieval \u2014 a pipeline for Amazon Bedrock embeddings"), "style-dash"),
    (set_text("Built retrieval with Amazon Bedrock - a pipeline for embeddings"), "style-dash"),
    (set_text("Leveraged Amazon Bedrock to build a retrieval pipeline"), "style-cliche"),
    (set_text("Built retrieval " + "pipeline " * 40), "bullet-too-long"),
    (set_text("Updated ARCHITECTURE.md for the Amazon Bedrock retrieval pipeline"), "code-identifier"),
    (set_text("Removed the search_documents tool from the Amazon Bedrock retrieval pipeline"), "code-identifier"),
    (set_text("Added clientOperationId to the Amazon Bedrock retrieval pipeline"), "code-identifier"),
    (set_text("Introduced McpOutputConformanceFilter in the Amazon Bedrock retrieval pipeline"), "code-identifier"),
    (lambda g: g["skills"][0]["items"].append(skill("Kubernetes", "kubernetes")), "unsupported-skill"),
])
def test_violation_codes(d1, mutate, code):
    assert code in check(d1, mutate).codes


def test_a_two_line_bullet_is_allowed_but_not_a_paragraph(d1):
    assert check(d1, set_text("Built retrieval " + "pipeline " * 31)).ok
    assert "bullet-too-long" in check(d1, set_text("Built retrieval " + "pipeline " * 40)).codes


def test_managed_identity_wording_is_not_a_leadership_claim(d1):
    assert check(d1, set_text("Built retrieval on platform-managed identity through Amazon Bedrock")).ok
    assert check(d1, set_text("Built retrieval using managed identities and Amazon Bedrock")).ok
    assert "unsupported-leadership" in check(d1, set_text("Managed retrieval delivery using Amazon Bedrock")).codes


def test_skill_quote_found_elsewhere_in_the_evidence_is_only_a_citation_warning(d1):
    report = check(d1, set_items(skill("AWS CDK", "CDK stack")))
    assert report.ok and any(w.code == "weak-skill" for w in report.warnings)


def test_cited_ids_that_do_not_exist_are_removed_only_when_valid_ones_remain(d1):
    from evidence_grounded_resume_generator.validation.gate import prune_unknown_citations
    output = assemble(copy.deepcopy(GOOD), d1)
    output["experience"]["bullets"][0]["evidenceIds"] = ["pr-171", "pr-999"]
    pruned = prune_unknown_citations(output, d1)
    assert pruned["experience"]["bullets"][0]["evidenceIds"] == ["pr-171"] and validate_output(pruned, d1).ok
    assert any("do not exist" in w for w in pruned["warnings"])
    output["experience"]["bullets"][0]["evidenceIds"] = ["pr-999"]
    assert "unknown-evidence-id" in validate_output(prune_unknown_citations(output, d1), d1).codes


def test_an_unproven_skill_is_left_out_of_the_final_output_with_a_warning(d1):
    from evidence_grounded_resume_generator.validation.gate import prune_unproven_skills
    output = assemble(copy.deepcopy(GOOD), d1)
    output["skills"][0]["items"].append(skill("Terraform", "terraform modules"))
    pruned = prune_unproven_skills(output, d1)
    assert [i["name"] for i in pruned["skills"][0]["items"]] == ["Amazon Bedrock"]
    assert any("Terraform" in w for w in pruned["warnings"]) and validate_output(pruned, d1).ok
    assert prune_unproven_skills(assemble(copy.deepcopy(GOOD), d1), d1)["warnings"] == []


def test_skill_category_and_items_get_the_same_text_checks_as_bullets(d1):
    bedrock = skill("Amazon Bedrock", "Amazon Bedrock")
    for mutate, code in [
        (lambda g: g["skills"][0].update(category="5+ years of AI engineering"), "blocked-duration"),
        (set_items(bedrock, skill("Led a team of 40 engineers", "Amazon Bedrock")), "unsupported-leadership"),
        (set_items(bedrock, skill("Throughput of 40%", "Amazon Bedrock")), "unsupported-figure"),
        (lambda g: g["skills"][0].update(category="Cloud at https://example.com"), "blocked-identifier"),
    ]:
        assert code in check(d1, mutate).codes, code
    assert check(d1, set_items(bedrock, skill("Retrieval-augmented generation", "retrieval-augmented"))).ok


def test_plain_technology_names_and_acronyms_are_not_code_identifiers(d1):
    text = "Built a gRPC and OpenTelemetry retrieval pipeline on PostgreSQL, Node.js, AzureDevOps and mTLS with Amazon Bedrock"
    assert "code-identifier" not in check(d1, set_text(text)).codes


def test_a_skill_name_may_not_be_a_file_name(d1):
    assert "code-identifier" in check(d1, set_items(skill("retrieval_pipeline.py", "Amazon Bedrock"))).codes


def test_malformed_model_warnings_do_not_crash_assembly(d1):
    assert check(d1, lambda g: g.update(warnings=None)).ok


def test_a_skill_is_proven_by_its_quote_whatever_name_the_model_gives_it(d1):
    assert check(d1, set_items(skill("RAG", "retrieval-augmented"))).ok
    assert check(d1, set_items(skill("Python", ".py"))).ok  # a file extension is a valid quote
    assert check(d1, set_items(skill("Vector retrieval", "RETRIEVAL   pipeline"))).ok  # case and spacing are ignored


@pytest.mark.parametrize("quote", ["terraform modules", "ai", "bedro", "Amazon  Bedrock runtime"])
def test_a_skill_without_a_literal_quote_in_the_evidence_is_blocked(d1, quote):
    # a too-short quote is stopped earlier, by the schema
    assert {"unsupported-skill", "schema"} & check(d1, set_items(skill("Terraform", quote))).codes


def test_a_quote_cannot_carry_an_identifier(d1):
    report = check(d1, set_items(skill("Amazon Bedrock", "Amazon Bedrock https://example.invalid")))
    assert "blocked-identifier" in report.codes


def test_bullet_citing_only_commits_of_an_initiative_warns(d1):
    report = check(d1, lambda g: g["bullets"][0].update(
        text="Built evaluators that score agent responses", evidenceIds=["commit-a1b2c3", "commit-d4e5f6"]))
    assert any(w.code == "anchor-not-cited" for w in report.warnings)
    assert not any(w.code == "anchor-not-cited" for w in check(d1, lambda g: None).warnings)


@pytest.mark.parametrize("text", [
    "Built retrieval pipelines with a year of experience in Amazon Bedrock",
    "Built a retrieval pipeline over two years with Amazon Bedrock",
])
def test_experience_duration_is_blocked_even_in_words(d1, text):
    assert "blocked-duration" in check(d1, set_text(text)).codes


def test_two_bullets_on_one_initiative_warn(d1):
    def split(g):
        g["bullets"].append({"text": "Added the embeddings index used by the retrieval pipeline",
                             "evidenceIds": ["pr-171"], "confidence": "high"})
    report = check(d1, split)
    assert report.ok and any(w.code == "split-cluster" for w in report.warnings)


def test_lead_verb_limit(d1):
    def three_same(g):
        g["bullets"] = [{**g["bullets"][0], "text": f"Built system {i} for retrieval"} for i in range(3)]
    assert "lead-verb-repeated" in check(d1, three_same).codes


def test_out_of_range_evidence_is_distinguished():
    ctx = context("d3-mixed-roles")
    report = check(ctx, lambda g: (g["bullets"][0].update(evidenceIds=["pr-20"]), g.update(skills=[])))
    assert "out-of-range-evidence" in report.codes


def test_suspicious_evidence_cannot_be_cited():
    ctx = context("d6-prompt-injection")
    report = check(ctx, lambda g: (g["bullets"][0].update(evidenceIds=["commit-bad001"]), g.update(skills=[])))
    assert "ineligible-evidence" in report.codes


def test_summary_needs_two_groups():
    ctx = context("d2-noisy-history")
    report = check(ctx, lambda g: (g.update(professionalSummary="Engineer focused on billing exports", skills=[]),
                                   g["bullets"][0].update(evidenceIds=["c-101"], text="Built invoice export endpoint")))
    assert "summary-without-evidence" in report.codes


def test_vacancy_only_skill_is_a_violation_but_evidenced_one_is_not():
    ctx = context("d5-vacancy-mismatch")
    bullet = {"text": "Built a Lambda handler for order events", "evidenceIds": ["pr-301"], "confidence": "high"}
    base = {"professionalSummary": None, "bullets": [bullet], "warnings": []}

    def skills(name, quote):
        group = {"category": "Cloud", "items": [{"name": name, "quote": quote}], "evidenceIds": ["pr-301"]}
        return validate_output(assemble({**base, "skills": [group]}, ctx), ctx)

    assert "vacancy-term-without-evidence" in skills("Kubernetes", "kubernetes").codes
    assert "unsupported-skill" in skills("Event handling", "message queue").codes
    assert skills("AWS Lambda", "Lambda handler").ok


def test_user_supplied_figures_are_allowed():
    ctx = context("d1-clear-initiative", user_figures=["40%"])
    assert check(ctx, set_text("Built retrieval and improved recall by 40% through Amazon Bedrock")).ok


def diff_stats_bullet(ctx, text, ids):
    generation = {"professionalSummary": None, "skills": [], "warnings": [],
                  "bullets": [{"text": text, "evidenceIds": ids, "confidence": "high"}]}
    return validate_output(assemble(generation, ctx), ctx)


@pytest.mark.parametrize("text", [
    "Replaced a custom scheduler with Amazon EventBridge Scheduler, removing 1,240 lines of code",
    "Replaced a custom scheduler with Amazon EventBridge Scheduler, removing 1240 lines of code",
])
def test_a_figure_matching_the_cited_diff_stats_is_allowed(text):
    ctx = context("d13-adr-diff-stats")
    assert "unsupported-figure" not in diff_stats_bullet(ctx, text, ["pr-601"]).codes


def test_a_figure_that_differs_from_the_diff_stats_or_belongs_to_another_record_is_blocked():
    ctx = context("d13-adr-diff-stats")
    wrong = "Replaced a custom scheduler with Amazon EventBridge Scheduler, removing 1,500 lines of code"
    assert "unsupported-figure" in diff_stats_bullet(ctx, wrong, ["pr-601"]).codes
    other = "Added structured logging for the nightly export, removing 1,240 lines of code"
    assert "unsupported-figure" in diff_stats_bullet(ctx, other, ["pr-612"]).codes
