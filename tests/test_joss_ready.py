"""Tests for scripts/joss_ready.py, the JOSS pre-review readiness check.

Written by a different model family (OpenAI Codex) from the code author (Anthropic Claude),
so the tests are not the author grading its own work. Each test says which JOSS rule it guards.
Two behavioural mutants (no +1 day on the six-month date, bots not filtered) turn them red.
"""
import datetime as dt
import importlib.util
import os
import pathlib
import shutil
import subprocess

import pytest

spec = importlib.util.spec_from_file_location(
    "joss_ready",
    pathlib.Path(__file__).resolve().parents[1] / "scripts" / "joss_ready.py",
)
joss_ready = importlib.util.module_from_spec(spec)
spec.loader.exec_module(joss_ready)


@pytest.mark.parametrize(
    ("start", "expected"),
    [
        (dt.date(2023, 8, 31), dt.date(2024, 2, 29)),
        (dt.date(2026, 8, 31), dt.date(2027, 2, 28)),
    ],
)
def test_add_months_clamps_to_end_of_february(start, expected):
    """Guard calendar-month clamping so the JOSS age calculation uses valid dates."""
    assert joss_ready.add_months(start, 6) == expected


def test_earliest_submission_is_strictly_more_than_six_months():
    """Guard the strict age boundary to prevent another premature JOSS submission."""
    earliest = joss_ready.earliest_submission(dt.date(2026, 7, 3))
    assert earliest == dt.date(2027, 1, 4)
    assert dt.date(2027, 1, 3) < earliest


def test_months_without_commits_finds_gap_but_ignores_unfinished_month():
    """Guard monthly activity checks against both missed gaps and premature JOSS failures."""
    assert joss_ready.months_without_commits(
        {"2026-07", "2026-09"},
        dt.date(2026, 7, 3),
        dt.date(2026, 10, 4),
    ) == ["2026-08"]


def test_section_problems_reports_missing_section():
    """Guard required paper sections so an incomplete JOSS paper is caught."""
    found = [s for s in joss_ready.REQUIRED_SECTIONS if s != "Software design"]
    assert "missing section 'Software design'" in joss_ready.section_problems(found)


def test_section_problems_reports_out_of_order_sections():
    """Guard the required section order so the JOSS paper follows the requested format."""
    found = list(joss_ready.REQUIRED_SECTIONS)
    found[0], found[1] = found[1], found[0]
    assert any("out of order" in problem for problem in joss_ready.section_problems(found))


def test_body_word_count_excludes_non_body_material():
    """Guard the JOSS word limit against counting metadata, headings, tables, or references."""
    text = (
        "---\ntitle: metadata words\nauthors: many words\n---\n"
        "# Summary\n"
        "Three body words\n"
        "## Subheading with words\n"
        "| table | row | words |\n"
        "# References\n"
        "Reference words must not count\n"
    )
    _, body = joss_ready.split_front_matter(text)
    assert joss_ready.body_word_count(body) == 3


def test_citations_find_missing_key_in_multicite():
    """Guard against missing bibliography entries that would break the JOSS paper."""
    citations = joss_ready.cited_keys("Prior work [@a; @b] and another [@c].")
    bibliography = joss_ready.bib_keys("@article{a, title={A}}\n@misc{c, title={C}}")
    assert citations == {"a", "b", "c"}
    assert bibliography == {"a", "c"}
    assert citations - bibliography == {"b"}


def test_toml_version_only_reads_project_table():
    """Guard version matching against unrelated tool versions in a JOSS resubmission."""
    text = '[tool.x]\nversion = "9.9"\n[project]\nname = "example"\nversion = "1.2"\n'
    assert joss_ready.toml_version(text) == "1.2"
    assert joss_ready.toml_version('[tool.x]\nversion = "9.9"\n') is None
    assert joss_ready.toml_version('[project]\nname = "example"\n[tool.x]\nversion = "9.9"\n') is None


def test_cff_version_ignores_cff_format_version():
    """Guard release version matching so the CFF format version cannot mask a JOSS mismatch."""
    assert joss_ready.cff_version('cff-version: 1.2.0\nversion: "2.3.4"\n') == "2.3.4"
    assert joss_ready.cff_version("cff-version: 1.2.0\n") is None


def test_outside_contributors_filters_and_sorts():
    """Guard the JOSS authorship warning by excluding known authors and bots while counting others."""
    authors = [
        "ALICE",
        "alice-alias",
        "Dependabot",
        "BUILD[BOT]",
        "GitHub-Actions",
        "Zoe",
        "Bob",
        "Zoe",
        "Bob",
        "Zoe",
        "Cara",
    ]
    assert joss_ready.outside_contributors(authors, {"Alice"}, {"Alice-Alias"}) == [
        ("Zoe", 3),
        ("Bob", 2),
        ("Cara", 1),
    ]


def test_read_aliases_skips_comments_blanks_and_missing_file(tmp_path):
    """Guard author aliases so comments or absent optional files do not distort JOSS authorship."""
    path = tmp_path / "aliases.txt"
    path.write_text("# comment\n\n  \nAlice Alias\n  # indented comment\n Bob \n", encoding="utf-8")
    assert joss_ready.read_aliases(path) == {"Alice Alias", "Bob"}
    assert joss_ready.read_aliases(tmp_path / "missing.txt") == set()


@pytest.mark.skipif(shutil.which("git") is None, reason="git is required")
def test_main_checks_age_activity_and_version_in_real_git_repo(tmp_path, capsys):
    """Guard the complete JOSS resubmission gate using real dated commits and paper files."""
    repo = tmp_path
    subprocess.run(
        ["git", "init", "-q", str(repo)],
        check=True,
        capture_output=True,
        text=True,
    )
    paper_dir = repo / "paper"
    paper_dir.mkdir()
    sections = []
    for section in joss_ready.REQUIRED_SECTIONS:
        sections.append("# " + section + "\n")
        if section == "Summary":
            sections.append(" ".join(["research"] * 800) + " [@a]\n")
    (paper_dir / "paper.md").write_text(
        "---\nauthors:\n  - name: Alice\n---\n" + "\n".join(sections),
        encoding="utf-8",
    )
    (paper_dir / "paper.bib").write_text("@article{a, title={A}}\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text('[project]\nversion = "1.0"\n', encoding="utf-8")
    cff = repo / "CITATION.cff"
    cff.write_text('cff-version: 1.2.0\nversion: "1.0"\n', encoding="utf-8")

    for month in range(7, 13):
        env = os.environ.copy()
        env.update(
            {
                "GIT_AUTHOR_NAME": "Alice",
                "GIT_AUTHOR_EMAIL": "alice@example.com",
                "GIT_COMMITTER_NAME": "Alice",
                "GIT_COMMITTER_EMAIL": "alice@example.com",
                "GIT_AUTHOR_DATE": "2026-{:02d}-03T12:00:00+0000".format(month),
                "GIT_COMMITTER_DATE": "2026-{:02d}-03T12:00:00+0000".format(month),
            }
        )
        subprocess.run(
            ["git", "-C", str(repo), "add", "."],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        subprocess.run(
            ["git", "-C", str(repo), "commit", "-q", "--allow-empty", "-m", "Monthly activity"],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )

    assert joss_ready.main(["--repo", str(repo), "--date", "2027-01-04"]) == 0
    output = capsys.readouterr().out
    for check in ("age:", "activity:", "paper sections:", "paper length:", "citations:", "version:"):
        assert any(line.startswith("PASS") and check in line for line in output.splitlines())
    assert not any(line.startswith("FAIL") for line in output.splitlines())

    assert joss_ready.main(["--repo", str(repo), "--date", "2027-01-03"]) == 1
    output = capsys.readouterr().out
    assert any(line.startswith("FAIL") and "age:" in line for line in output.splitlines())

    cff.write_text('cff-version: 1.2.0\nversion: "2.0"\n', encoding="utf-8")
    assert joss_ready.main(["--repo", str(repo), "--date", "2027-01-04"]) == 1
    output = capsys.readouterr().out
    assert any(line.startswith("FAIL") and "version:" in line for line in output.splitlines())
    assert any(line.startswith("PASS") and "age:" in line for line in output.splitlines())
def test_main_excludes_commits_after_target_date(tmp_path, capsys):
    """Commits dated after the target are not public history "prior to submission".

    The earlier test here was vacuous: it added a commit in a LATER month, which the
    month-gap logic ignores anyway, so it stayed green even with the `<= target` filter
    removed (mutant check, 2026-12-03). This version targets a date BEFORE every commit:
    with the filter, `dates` is empty and main reports "age: no commits on or before
    target"; drop the filter and main instead reads the first commit and prints the
    ordinary age line, so this assertion reds on that mutant. It guards that a target
    predating all history is handled by the filter, not by silently counting future
    commits."""
    if shutil.which("git") is None:
        pytest.skip("git is required")

    repo = tmp_path
    subprocess.run(
        ["git", "init", "-q", str(repo)],
        check=True,
        capture_output=True,
        text=True,
    )

    def commit(month):
        # One empty commit dated the 3rd of `month` in 2026, so the test controls the
        # exact commit dates the checker reads (no reliance on the real clock).
        env = os.environ.copy()
        env.update(
            {
                "GIT_AUTHOR_NAME": "Alice",
                "GIT_AUTHOR_EMAIL": "alice@example.com",
                "GIT_COMMITTER_NAME": "Alice",
                "GIT_COMMITTER_EMAIL": "alice@example.com",
                "GIT_AUTHOR_DATE": "2026-{:02d}-03T12:00:00+0000".format(month),
                "GIT_COMMITTER_DATE": "2026-{:02d}-03T12:00:00+0000".format(month),
            }
        )
        subprocess.run(
            ["git", "-C", str(repo), "commit", "-q", "--allow-empty", "-m", "Monthly activity"],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )

    # Every commit is AFTER the target date, so from the target's point of view the repo
    # has no public history yet.
    commit(7)
    commit(9)

    assert joss_ready.main(["--repo", str(repo), "--date", "2026-06-01"]) == 1
    output = capsys.readouterr().out
    assert any(
        line.startswith("FAIL") and "age:" in line and "no commits on or before target" in line
        for line in output.splitlines()
    ), "a target before all commits must report no on-or-before-target history, not read a future commit"


def test_cited_keys_ignores_email_inside_brackets():
    """Guard JOSS citation checks against treating email addresses as references."""
    assert joss_ready.cited_keys("text [mail a@b.com] and [@realkey]") == {"realkey"}


def test_toml_version_reads_crlf_project_table():
    """Guard JOSS release version matching when the TOML file uses CRLF line endings."""
    assert joss_ready.toml_version('[project]\r\nversion = "9.9.9"\r\n') == "9.9.9"


def test_acknowledged_contributor_is_not_listed():
    """Guard the authorship rule: a committer named in Acknowledgements is not listed as missing (the check sees names, not merit)."""
    ack = joss_ready.acknowledgements_text(
        "# Summary\nx\n# Acknowledgements\n\nWe thank sharmao07 and HeaTTap.\n# References\n")
    left = joss_ready.unacknowledged([("Sharma", 1), ("HeaTTap", 1)], ack, {"sharma": "sharmao07"})
    assert left == []


def test_unnamed_contributor_is_still_listed():
    """Guard against a silent pass: a committer missing from Acknowledgements must be reported."""
    ack = joss_ready.acknowledgements_text("# Acknowledgements\n\nWe thank sharmao07.\n# References\n")
    left = joss_ready.unacknowledged([("Sharma", 1), ("Newcomer", 3)], ack, {"sharma": "sharmao07"})
    assert left == [("Newcomer", 3)]


def test_contributor_name_outside_acknowledgements_does_not_count():
    """Guard the section boundary: a name in another section is not an acknowledgement."""
    ack = joss_ready.acknowledgements_text(
        "# Summary\nHeaTTap wrote tests.\n# Acknowledgements\n\nNo external funding.\n# References\n")
    assert joss_ready.unacknowledged([("HeaTTap", 1)], ack, {}) == [("HeaTTap", 1)]


def test_contributor_match_is_whole_word():
    """Guard against a short handle hiding inside a longer one (zgy inside zgy-fork)."""
    assert joss_ready.unacknowledged([("zgy", 1)], "We thank zgy-fork and bigzgy.", {}) == [("zgy", 1)]


def test_contributor_map_parses_pairs_and_skips_comments(tmp_path):
    """Guard the map file format read for the authorship check."""
    f = tmp_path / "m.txt"
    f.write_text("# note\n\nNeha Biswas = BiswasNehaa\nbroken line\n", encoding="utf-8")
    assert joss_ready.read_contributor_map(f) == {"neha biswas": "BiswasNehaa"}


def test_empty_printed_name_never_counts_as_acknowledged(tmp_path):
    """Guard against a silent pass: 'Name =' in the map must not hide a contributor."""
    f = tmp_path / "m.txt"
    f.write_text("Newcomer =\n= orphan\n", encoding="utf-8")
    assert joss_ready.read_contributor_map(f) == {}
    assert joss_ready.unacknowledged([("Newcomer", 1)], "We thank nobody.", {"newcomer": ""}) == [("Newcomer", 1)]
    assert joss_ready.unacknowledged([("", 1)], "", {}) == [("", 1)]


def test_two_word_name_wrapped_across_lines_is_found():
    """Guard hard-wrapped paper text: a name split by a line break is still an acknowledgement."""
    assert joss_ready.unacknowledged([("Neha Biswas", 1)], "We thank Neha\nBiswas for tests.", {}) == []


def test_name_with_regex_characters_is_matched_literally():
    """Guard re.escape: a handle with a dot or plus must not act as a pattern."""
    assert joss_ready.unacknowledged([("a.b+c", 1)], "We thank a.b+c.", {}) == []
    assert joss_ready.unacknowledged([("a.b+c", 1)], "We thank aXbbc.", {}) == [("a.b+c", 1)]


def _commit(repo, name, date):
    """One empty commit by `name` on `date` in the temporary repository."""
    env = os.environ.copy()
    env.update({"GIT_AUTHOR_NAME": name, "GIT_AUTHOR_EMAIL": "x@example.com",
                "GIT_COMMITTER_NAME": name, "GIT_COMMITTER_EMAIL": "x@example.com",
                "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date})
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "--allow-empty", "-m", "work"],
                   check=True, capture_output=True, text=True, env=env)


def test_main_reports_unnamed_committer_and_uncited_entry(tmp_path, capsys):
    """Guard the wiring in main(): an outside committer is a WARN until the paper's
    Acknowledgements names them through the map file, and an uncited bib entry is a WARN."""
    if shutil.which("git") is None:
        pytest.skip("git is required")
    repo = tmp_path
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, capture_output=True)
    paper_dir = repo / "paper"
    paper_dir.mkdir()
    head = "---\nauthors:\n  - name: Alice\n---\n"
    filler = " ".join(["word"] * 800)
    def paper(ack):
        return (head + "# Summary\n" + filler + " [@a]\n# Statement of need\nx\n# State of the field\nx\n"
                "# Software design\nx\n# Research impact statement\nx\n# AI usage disclosure\nx\n"
                "# Acknowledgements\n" + ack + "\n# References\nbob-handle\n")
    (paper_dir / "paper.md").write_text(paper("No funding."), encoding="utf-8")
    (paper_dir / "paper.bib").write_text("@article{a, title={A}}\n@misc{leftover, title={B}}\n", encoding="utf-8")
    (paper_dir / "joss-contributors.txt").write_text("Bob Builder = bob-handle\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text('[project]\nversion = "1.0"\n', encoding="utf-8")
    (repo / "CITATION.cff").write_text('cff-version: 1.2.0\nversion: "1.0"\n', encoding="utf-8")
    for month in range(7, 13):
        _commit(repo, "Alice", "2026-{:02d}-03T12:00:00+0000".format(month))
    _commit(repo, "Bob Builder", "2026-12-04T12:00:00+0000")

    assert joss_ready.main(["--repo", str(repo), "--date", "2027-01-04"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert any(ln.startswith("WARN") and "authorship:" in ln and "Bob Builder (1)" in ln for ln in lines)
    assert any(ln.startswith("WARN") and "bibliography:" in ln and "leftover" in ln for ln in lines)

    (paper_dir / "paper.md").write_text(paper("We thank bob-handle. No funding."), encoding="utf-8")
    (paper_dir / "paper.bib").write_text("@article{a, title={A}}\n", encoding="utf-8")
    assert joss_ready.main(["--repo", str(repo), "--date", "2027-01-04"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert any(ln.startswith("PASS") and "authorship:" in ln for ln in lines)
    assert any(ln.startswith("PASS") and "bibliography:" in ln for ln in lines)

    (paper_dir / "paper.bib").unlink()
    joss_ready.main(["--repo", str(repo), "--date", "2027-01-04"])
    lines = capsys.readouterr().out.splitlines()
    assert not any("bibliography:" in ln for ln in lines)
