import json
import os
import shutil
import subprocess

import pytest

from evidence_grounded_resume_generator.collection.adr import glob_regex, parse_adr
from evidence_grounded_resume_generator.collection.export import (MAX_ISSUES_PER_PR, alias_name, assign_alias, main)
from evidence_grounded_resume_generator.collection.git import CollectionError, find_repos
from evidence_grounded_resume_generator.evidence.activity import load_activity_paths


def commit(sha, subject, body="", date="2026-03-01T10:00:00+00:00"):
    return {"sha": sha * 40, "date": date, "subject": subject, "body": body}


class FakeShell:
    """Stands in for git and gh, keyed by repository folder name (git) and by slug (gh), and records the calls."""

    def __init__(self, repos):
        self.repos, self.calls, self.tokens = repos, [], []

    def by_slug(self, args):
        slug = args[args.index("-R") + 1]
        return next(r for r in self.repos.values() if r["slug"] == slug)

    def __call__(self, args, cwd, env=None):
        self.calls.append(args)
        if env and "GH_TOKEN" in env:
            self.tokens.append(env["GH_TOKEN"])
        if args[0] == "git":
            return self.git(args, cwd)
        return self.gh(args)

    def git(self, args, cwd):
        repo = self.repos[cwd.name]
        if args[1] == "config":
            return "me@example.invalid\n"
        if args[1] == "remote":
            if not repo.get("slug"):
                raise CollectionError("no remote")
            return f"https://github.com/{repo['slug']}.git\n"
        if args[1] == "show":
            sha, path = args[2].split(":", 1)
            return next(a["text"] for a in repo["adrs"] if a["sha"] * 40 == sha and a["path"] == path)
        if "--name-status" in args:
            wanted_mine = any(a.startswith("--author=") for a in args)
            return "".join(f"\x1e{a['sha'] * 40}\x1f{a['date']}\nA\0{a['path']}\0" for a in repo.get("adrs", [])
                           if a["mine"] or not wanted_mine)
        return "".join(f"\x1e{c['sha']}\x1f{c['date']}\x1f{c['subject']}\x1f{c['body']}\x1d\n" for c in repo["commits"])

    def gh(self, args):
        if args[1] == "auth":
            return "secret-token\n"
        if args[1] == "api":
            return "me\n"
        repo = self.by_slug(args)
        if args[1:3] == ["pr", "list"]:
            return json.dumps(repo["prs"] if "--author" in args else repo.get("others", repo["prs"]))
        if args[1:3] == ["pr", "view"]:
            detail = repo["details"][int(args[3])]
            return json.dumps({"commits": [{"oid": s * 40} for s in detail["shas"]]})
        if args[1:3] == ["issue", "list"]:
            return json.dumps(repo["issues"])
        number = int(args[3])
        found = [i for i in repo.get("lookups", []) if i["number"] == number]
        if not found:
            raise CollectionError("not found")
        return json.dumps(found[0])


def issue(number, title, state="CLOSED", labels=(), body=""):
    return {"number": number, "title": title, "state": state, "labels": [{"name": n} for n in labels], "body": body}


def pr(number, title, body="", closing=(), merged="2026-03-05T12:00:00Z", **extra):
    return {"number": number, "title": title, "body": body, "mergedAt": merged, "labels": [{"name": "backend"}],
            "closingIssuesReferences": list(closing), **extra}


def ref(number, owner="me", name="api"):
    return {"number": number, "repository": {"name": name, "owner": {"login": owner}}}


def api_repo(**extra):
    base = {"slug": "me/api",
            "commits": [commit("a", "Add retry queue"), commit("b", "Tune the worker (#11)"),
                        commit("c", "Loose tweak to config")],
            "prs": [pr(10, "Add retry handling", "Closes #5. Related to #6 and #999", closing=[ref(5), ref(7, name="other")]),
                    pr(11, "Tune worker pool")],
            "details": {10: {"shas": ["a"]}, 11: {"shas": []}},
            "issues": [issue(5, "Retries are lost", labels=["bug"], body="x" * 400), issue(6, "Queue is slow", "OPEN")]}
    return {**base, **extra}


def make_repos(tmp_path, *names):
    for name in names:
        (tmp_path / name / ".git").mkdir(parents=True)
    return tmp_path


def export(tmp_path, shell, *extra):
    out = tmp_path / "out"
    code = main(["--root", str(tmp_path / "work"), "--since", "2026-01-01", "--with-prs", "--out-dir", str(out), *extra],
                run=shell)
    return code, out


def records(out, alias="repo-a"):
    document = json.loads((out / f"{alias}.activity.json").read_text(encoding="utf-8"))
    return {r["id"]: r for r in document["activities"]}


def test_commits_prs_and_issues_are_linked_and_the_file_is_a_valid_upload(tmp_path):
    work = make_repos(tmp_path / "work", "api")
    code, out = export(tmp_path, FakeShell({"api": api_repo()}))
    assert code == 0 and work.exists()
    found = records(out)
    assert found["commit-repo-a-" + "a" * 7]["parentId"] == "pr-repo-a-10"  # linked by the PR's commit list
    assert found["commit-repo-a-" + "b" * 7]["parentId"] == "pr-repo-a-11"  # linked by the (#11) squash suffix
    assert "parentId" not in found["commit-repo-a-" + "c" * 7]
    linked = found["pr-repo-a-10"]["issues"]
    assert [i["number"] for i in linked] == [5, 6]  # closing link first, then the mention; #999 does not exist
    assert linked[0]["state"] == "closed" and linked[0]["labels"] == ["bug"] and len(linked[0]["body"]) == 300
    assert "issues" not in found["pr-repo-a-11"]
    assert len(load_activity_paths([out])) == len(found)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    report = manifest["repositories"][0]
    assert (report["commits"], report["pullRequests"], report["linkedIssues"]) == (3, 2, 2)
    assert any("another repository" in w for w in report["warnings"])


def test_full_descriptions_are_kept_and_no_file_lists_are_exported(tmp_path):
    make_repos(tmp_path / "work", "api")
    repo = api_repo(commits=[commit("a", "Add retry queue", body="b" * 4000)], prs=[pr(10, "Add retry", "p" * 4000)],
                    details={10: {"shas": ["a"]}})
    shell = FakeShell({"api": repo})
    code, out = export(tmp_path, shell)
    found = records(out)
    assert code == 0 and len(found["commit-repo-a-" + "a" * 7]["description"]) == 4000
    assert len(found["pr-repo-a-10"]["description"]) == 4000
    assert all("files" not in r for r in found.values())


def test_pull_requests_carry_their_diff_stats_when_gh_reports_them(tmp_path):
    make_repos(tmp_path / "work", "api")
    repo = api_repo(prs=[pr(10, "Add retry handling", additions=310, deletions=1240), pr(11, "Tune worker pool")])
    _, out = export(tmp_path, FakeShell({"api": repo}))
    found = records(out)
    assert found["pr-repo-a-10"]["diffStats"] == {"added": 310, "removed": 1240}
    assert "diffStats" not in found["pr-repo-a-11"]


def adr(sha, path, mine=True, text="# Use a managed queue\n\nStatus: Accepted\n\nWe chose it."):
    return {"sha": sha, "date": "2026-03-03", "path": path, "mine": mine, "text": text}


def test_adrs_are_exported_linked_to_their_pull_request_and_foreign_ones_are_left_out(tmp_path):
    make_repos(tmp_path / "work", "api")
    adrs = [adr("a", "docs/adr/0001-queue.md"), adr("c", "docs/adr/0002-loose.md", text="No heading here"),
            adr("d", "docs/adr/0003-theirs.md", mine=False)]
    shell = FakeShell({"api": api_repo(adrs=adrs)})
    code, out = export(tmp_path, shell, "--adr-path", "docs/adr/*.md")
    found = records(out)
    first = found["adr-repo-a-" + "a" * 7]
    assert code == 0 and first["type"] == "adr" and first["title"] == "Use a managed queue"
    assert first["status"] == "Accepted" and first["parentId"] == "pr-repo-a-10"  # the PR that carried the commit
    loose = found["adr-repo-a-" + "c" * 7]
    assert loose["title"] == "0002 loose" and "status" not in loose
    assert loose["parentId"] == "commit-repo-a-" + "c" * 7  # no pull request: linked to its commit
    assert not any(r["id"].startswith("adr-repo-a-" + "d") for r in found.values())
    report = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["repositories"][0]
    assert (report["adrs"], report["adrsSkipped"]) == (2, 1)
    assert any("1 ADR(s) added by other authors" in w for w in report["warnings"])
    assert len(load_activity_paths([out])) == len(found)


def test_no_adr_is_collected_unless_a_path_is_given(tmp_path):
    make_repos(tmp_path / "work", "api")
    shell = FakeShell({"api": api_repo(adrs=[adr("a", "docs/adr/0001-queue.md")])})
    _, out = export(tmp_path, shell)
    assert not any(r["type"] == "adr" for r in records(out).values())
    assert not any("--name-status" in call for call in shell.calls)


def test_a_commit_message_over_the_schema_limit_is_cut_and_reported(tmp_path):
    make_repos(tmp_path / "work", "api")
    repo = api_repo(commits=[commit("a", "Add retry queue", body="b" * 5001)], prs=[], details={})
    code, out = export(tmp_path, FakeShell({"api": repo}))
    report = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["repositories"][0]
    assert code == 0 and len(records(out)["commit-repo-a-" + "a" * 7]["description"]) == 5000
    assert any("1 commit message(s) cut at 5000" in w for w in report["warnings"])


def test_a_mention_of_a_pull_request_is_not_embedded_as_an_issue_and_does_not_break_the_export(tmp_path):
    make_repos(tmp_path / "work", "api")
    pr_as_issue = {"number": 11, "title": "Tune worker pool", "state": "MERGED", "labels": [], "body": ""}
    repo = api_repo(prs=[pr(10, "Add retry handling", "Follows #11 and fixes #5")], lookups=[pr_as_issue])
    code, out = export(tmp_path, FakeShell({"api": repo}))
    assert code == 0 and [i["number"] for i in records(out)["pr-repo-a-10"]["issues"]] == [5]


def test_files_of_earlier_runs_are_removed_so_a_folder_load_never_mixes_old_data(tmp_path):
    make_repos(tmp_path / "work", "api", "web")
    shell = FakeShell({"api": api_repo(), "web": api_repo(slug="me/web")})
    _, out = export(tmp_path, shell)
    (out / "notes.activity.json").write_text("{}", encoding="utf-8")  # not ours: must survive
    assert sorted(p.name for p in out.glob("repo-*.activity.json")) == ["repo-a.activity.json", "repo-b.activity.json"]

    class Quiet(FakeShell):
        def git(self, args, cwd):
            return "" if args[1] == "log" and cwd.name == "web" else super().git(args, cwd)

    _, out = export(tmp_path, Quiet({"api": api_repo(), "web": api_repo(slug="me/web", prs=[], issues=[])}))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert sorted(p.name for p in out.glob("*.activity.json")) == ["notes.activity.json", "repo-a.activity.json"]
    assert manifest["removedStaleFiles"] == ["repo-b.activity.json"]


def stage(tmp_path, shell, name, since, *extra):
    out = tmp_path / "out"
    code = main(["--repo", str(tmp_path / "work" / name), "--since", since, "--with-prs", "--out-dir", str(out), *extra],
                run=shell)
    return code, out


def test_stages_into_one_folder_keep_earlier_files_aliases_and_manifest_entries(tmp_path):
    make_repos(tmp_path / "work", "api", "web")
    shell = FakeShell({"api": api_repo(), "web": api_repo(slug="me/web")})
    stage(tmp_path, shell, "api", "2026-01-01", "--keep-existing")
    code, out = stage(tmp_path, shell, "web", "2026-03-01", "--keep-existing")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    aliases = json.loads((out / "alias-map.json").read_text(encoding="utf-8"))
    assert code == 0 and sorted(p.name for p in out.glob("*.activity.json")) == ["repo-a.activity.json", "repo-b.activity.json"]
    assert {e["alias"]: e["since"] for e in manifest["repositories"]} == {"repo-a": "2026-01-01", "repo-b": "2026-03-01"}
    assert sorted(aliases) == ["repo-a", "repo-b"] and manifest["removedStaleFiles"] == []

    stage(tmp_path, shell, "api", "2026-02-01", "--keep-existing")  # refreshing one repository replaces only its entry
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert [(e["alias"], e["since"]) for e in manifest["repositories"]] == [("repo-b", "2026-03-01"), ("repo-a", "2026-02-01")]


def test_a_stage_without_keep_existing_still_removes_what_it_did_not_write(tmp_path):
    make_repos(tmp_path / "work", "api", "web")
    shell = FakeShell({"api": api_repo(), "web": api_repo(slug="me/web")})
    stage(tmp_path, shell, "api", "2026-01-01")
    _, out = stage(tmp_path, shell, "web", "2026-01-01")
    assert [p.name for p in out.glob("*.activity.json")] == ["repo-b.activity.json"]


def test_keep_existing_refuses_a_manifest_it_cannot_read(tmp_path):
    make_repos(tmp_path / "work", "api")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "manifest.json").write_text("not json", encoding="utf-8")
    with pytest.raises(CollectionError):
        stage(tmp_path, FakeShell({"api": api_repo()}), "api", "2026-01-01", "--keep-existing")


def test_failed_and_skipped_repositories_are_in_the_manifest_without_their_real_names(tmp_path):
    make_repos(tmp_path / "work", "api", "secret-web", "api-copy")

    class Shell(FakeShell):
        def git(self, args, cwd):
            if cwd.name == "secret-web" and args[1] == "log":
                raise CollectionError("git log failed in secret-web: boom")
            return super().git(args, cwd)

    repos = {"api": api_repo(), "secret-web": api_repo(slug="me/secret-web"), "api-copy": api_repo()}
    code, out = export(tmp_path, Shell(repos))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    status = {r["alias"] + ":" + r["status"] for r in manifest["repositories"]}
    assert code == 1 and {"repo-a:exported", "repo-a:skipped", "repo-b:failed"} <= status
    assert "secret-web" not in json.dumps(manifest)


def test_two_folders_without_a_remote_and_with_the_same_name_do_not_overwrite_each_other(tmp_path):
    for group in ("one", "two"):
        (tmp_path / "work" / group / "app" / ".git").mkdir(parents=True)

    class Local(FakeShell):
        def git(self, args, cwd):
            if args[1] == "remote":
                raise CollectionError("no remote")
            return super().git(args, cwd)

    code, out = export(tmp_path, Local({"app": api_repo(slug=None)}))
    assert code == 0 and sorted(p.name for p in out.glob("repo-*.activity.json")) == [
        "repo-a.activity.json", "repo-b.activity.json"]


def test_a_pull_request_keeps_at_most_a_few_issues_and_says_so(tmp_path):
    make_repos(tmp_path / "work", "api")
    many = list(range(1, MAX_ISSUES_PER_PR + 4))
    repo = api_repo(prs=[pr(10, "Big change", " ".join(f"#{n}" for n in many))],
                    issues=[issue(n, f"Issue {n}") for n in many])
    _, out = export(tmp_path, FakeShell({"api": repo}))
    assert len(records(out)["pr-repo-a-10"]["issues"]) == MAX_ISSUES_PER_PR
    warnings = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["repositories"][0]["warnings"]
    assert any("beyond" in w for w in warnings)


def test_the_wrong_gh_account_is_reported_instead_of_exporting_nothing_silently(tmp_path):
    make_repos(tmp_path / "work", "api")
    repo = api_repo(prs=[], others=[pr(1, "Someone else's change")])
    _, out = export(tmp_path, FakeShell({"api": repo}))
    warnings = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["repositories"][0]["warnings"]
    assert any("--gh-user" in w for w in warnings)


def test_a_named_gh_account_is_used_through_its_token_and_the_token_is_never_written(tmp_path):
    make_repos(tmp_path / "work", "api")
    shell = FakeShell({"api": api_repo()})
    _, out = export(tmp_path, shell, "--gh-user", "work-account")
    assert ["gh", "auth", "token", "--user", "work-account"] in shell.calls and "secret-token" in shell.tokens
    assert "secret-token" not in "".join(p.read_text(encoding="utf-8") for p in out.rglob("*.json"))
    author = next(call for call in shell.calls if call[1:3] == ["pr", "list"] and "--author" in call)
    assert author[author.index("--author") + 1] == "work-account"


def test_a_repository_without_a_github_remote_still_exports_its_commits(tmp_path):
    make_repos(tmp_path / "work", "local")
    _, out = export(tmp_path, FakeShell({"local": api_repo(slug=None)}))
    report = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["repositories"][0]
    assert report["commits"] == 3 and report["pullRequests"] == 0 and any("no GitHub origin" in w for w in report["warnings"])


def test_each_repository_gets_its_own_file_with_stable_aliases_and_ids_that_cannot_collide(tmp_path):
    make_repos(tmp_path / "work", "api", "fork", "clone")
    repos = {"api": api_repo(), "fork": api_repo(slug="you/api-fork"), "clone": api_repo()}
    shell = FakeShell(repos)
    code, out = export(tmp_path, shell)
    assert code == 0 and sorted(p.name for p in out.glob("*.activity.json")) == ["repo-a.activity.json", "repo-b.activity.json"]
    assert len(load_activity_paths([out])) == 2 * len(records(out))  # same SHAs in a fork, distinct IDs
    shell.repos = {"zeta": api_repo(slug="me/zeta"), **repos}
    make_repos(tmp_path / "work", "zeta")
    export(tmp_path, shell)
    assert json.loads((out / "alias-map.json").read_text(encoding="utf-8")) == {
        "repo-a": "me/api", "repo-b": "you/api-fork", "repo-c": "me/zeta"}


def test_merged_pull_request_details_come_from_the_cache_on_the_second_run(tmp_path):
    make_repos(tmp_path / "work", "api")
    shell = FakeShell({"api": api_repo()})
    export(tmp_path, shell)
    first = sum(call[1:3] == ["pr", "view"] for call in shell.calls)
    export(tmp_path, shell)
    assert first == 2 and sum(call[1:3] == ["pr", "view"] for call in shell.calls) == 2
    export(tmp_path, shell, "--no-cache")
    assert sum(call[1:3] == ["pr", "view"] for call in shell.calls) == 4


def test_find_repos_skips_noise_and_does_not_descend_into_repositories(tmp_path):
    for path in ("a", "group/b", "node_modules/c", ".hidden/d", "a/nested", "skipme"):
        (tmp_path / path / ".git").mkdir(parents=True)
    names = [p.relative_to(tmp_path).as_posix() for p in find_repos(tmp_path, frozenset({"skipme"}))]
    assert names == ["a", "group/b"]


def test_aliases_stay_stable_across_runs_whatever_the_case_of_the_remote(tmp_path):
    make_repos(tmp_path / "work", "api")
    out = tmp_path / "out"
    out.mkdir()
    (out / "alias-map.json").write_text(json.dumps({"repo-a": "Me/Other", "repo-b": "Me/Api"}), encoding="utf-8")
    _, out = export(tmp_path, FakeShell({"api": api_repo(slug="me/API")}))
    assert [p.name for p in out.glob("repo-*.activity.json")] == ["repo-b.activity.json"]


def test_aliases_run_past_z():
    assert [alias_name(i) for i in (0, 25, 26, 27, 701, 702)] == [
        "repo-a", "repo-z", "repo-aa", "repo-ab", "repo-zz", "repo-aaa"]
    known = {"repo-a": "x"}
    assert assign_alias(known, "x") == "repo-a" and assign_alias(known, "y") == "repo-b"


def test_a_repository_without_commits_is_reported_as_empty_not_as_a_failure(tmp_path):
    make_repos(tmp_path / "work", "api", "fresh")

    class Shell(FakeShell):
        def git(self, args, cwd):
            if cwd.name == "fresh" and args[1] == "log":
                raise CollectionError("git log failed in fresh: your current branch 'main' does not have any commits yet")
            return super().git(args, cwd)

    code, out = export(tmp_path, Shell({"api": api_repo(), "fresh": api_repo(slug="me/fresh", prs=[], issues=[])}))
    report = {r["alias"]: r for r in json.loads((out / "manifest.json").read_text(encoding="utf-8"))["repositories"]}
    assert code == 0 and not (out / "repo-b.activity.json").exists()
    assert report["repo-b"]["file"] == "" and any("no file written" in w for w in report["repo-b"]["warnings"])


def test_a_failing_repository_is_reported_and_the_others_still_export(tmp_path):
    make_repos(tmp_path / "work", "api", "broken")

    class Shell(FakeShell):
        def git(self, args, cwd):
            if cwd.name == "broken" and args[1] == "log":
                raise CollectionError("git log failed in broken")
            return super().git(args, cwd)

    code, out = export(tmp_path, Shell({"api": api_repo(), "broken": api_repo(slug="me/broken")}))
    assert code == 1 and [p.name for p in out.glob("*.activity.json")] == ["repo-a.activity.json"]


@pytest.mark.parametrize("args", [["--since", "2026-01-01"]])
def test_main_needs_a_root_or_a_repo(args):
    with pytest.raises(SystemExit):
        main(args)


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def run_git(repo, who, *args):
    env = {**os.environ, "GIT_AUTHOR_NAME": who, "GIT_AUTHOR_EMAIL": f"{who.lower()}@example.invalid",
           "GIT_COMMITTER_NAME": who, "GIT_COMMITTER_EMAIL": f"{who.lower()}@example.invalid"}
    subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True)


def write(repo, path, text):
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")


@needs_git
def test_a_moved_file_and_a_foreign_adr_never_count_as_the_users_work_in_a_real_repository(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    run_git(repo, "Me", "init", "-q")
    write(repo, "notes/moved.md", "# Their note\n\nStatus: Accepted\n")
    write(repo, "docs/adr/0003-theirs.md", "# Theirs\n")
    run_git(repo, "Other", "add", ".")
    run_git(repo, "Other", "commit", "-q", "-m", "other adds notes")
    run_git(repo, "Me", "mv", "notes/moved.md", "docs/adr/0004-moved.md")
    write(repo, "docs/adr/0001 mine.md", "# Mine\n\nStatus: Accepted\n")
    write(repo, "docs/adr/0002-caf\u00e9.md", "# Caf\u00e9\n")
    run_git(repo, "Me", "add", ".")
    run_git(repo, "Me", "commit", "-q", "-m", "me moves one file and adds two")

    out = tmp_path / "out"
    code = main(["--repo", str(repo), "--since", "2020-01-01", "--author", "me@example.invalid",
                 "--adr-path", "docs\\adr\\*.md", "--out-dir", str(out)])
    titles = sorted(r["title"] for r in records(out).values() if r["type"] == "adr")
    report = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["repositories"][0]
    assert code == 0
    assert titles == ["Caf\u00e9", "Mine"]  # the moved file is not an addition; accents and spaces survive
    assert (report["adrs"], report["adrsSkipped"]) == (2, 1)  # only the other author's added file is counted


def test_an_adr_glob_that_matches_nothing_is_reported(tmp_path):
    make_repos(tmp_path / "work", "api")
    shell = FakeShell({"api": api_repo(adrs=[adr("a", "docs/adr/0001-queue.md")])})
    _, out = export(tmp_path, shell, "--adr-path", "decisions/*.md")
    report = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["repositories"][0]
    assert report["adrs"] == 0 and any("matches --adr-path" in w or "no file added" in w for w in report["warnings"])


def test_adr_globs_keep_single_stars_in_a_folder_and_double_stars_across_folders():
    inside, across = glob_regex("docs/adr/*.md"), glob_regex("docs/**/*.md")
    assert inside.fullmatch("docs/adr/0001.md") and not inside.fullmatch("docs/adr/sub/0001.md")
    assert across.fullmatch("docs/adr/sub/0001.md") and across.fullmatch("docs/0001.md")
    assert not inside.fullmatch("docs/adr/0001.txt")


def test_a_comment_inside_a_code_block_is_not_the_adr_title():
    text = "```bash\n# install first\n```\n# Use a managed queue\n\nStatus: Accepted\n"
    assert parse_adr("docs/adr/0001-queue.md", text) == ("Use a managed queue", "Accepted")
