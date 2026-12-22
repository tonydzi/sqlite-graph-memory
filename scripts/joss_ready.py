#!/usr/bin/env python3
"""Check whether this repository meets the machine-checkable JOSS pre-review rules.

Why this exists: the first JOSS submission (17 Nov 2026, openjournals/joss-reviews#11630)
was desk-rejected because the repository was younger than six months and showed no
research impact. A desk rejection blocks resubmission for six months or more, so the
mechanical rules are checked here before anyone opens the submission form again.

What it checks (each line prints PASS, WARN or FAIL):
  * age: the first commit is more than six calendar months before the target date;
  * activity: every calendar month between the first commit and the target date has a commit;
  * paper sections: paper/paper.md has the JOSS sections in the expected order;
  * paper length: the body (front matter and table rows excluded) is 750 to 1750 words;
  * citations: every [@key] cited in paper.md exists in paper/paper.bib;
  * version: CITATION.cff `version` equals the pyproject.toml version;
  * bibliography (WARN only): entries in paper.bib that the paper never cites;
  * authorship (WARN only): human committers who are not paper authors must be named in the
    paper's Acknowledgements section. paper/joss-contributors.txt maps a git author name to
    the name printed there (`git name = printed name`); anyone not found is listed, because
    the editor asked for a justification of the author list with outside contributors.

What it does not check: research impact (external citations or usage), scope, and the
quality of the writing. Those need a human reading; they are printed as manual items.

Input: --repo (default: the repository containing this script), --date YYYY-MM-DD
(default: today, local clock). Output: one line per check. Exit code 0 when nothing FAILs,
1 otherwise. Standard library only, Python 3.9+, no network.
"""
from __future__ import annotations

import argparse
import calendar
import datetime as dt
import re
import subprocess
import sys
from pathlib import Path

# Sections JOSS asks for since the 2025 paper format, in the order JOSS lists them.
REQUIRED_SECTIONS = [
    "Summary",
    "Statement of need",
    "State of the field",
    "Software design",
    "Research impact statement",
    "AI usage disclosure",
    "References",
]
MIN_WORDS, MAX_WORDS = 750, 1750
BOT_MARKERS = ("[bot]", "dependabot", "github-actions")


def add_months(day: dt.date, months: int) -> dt.date:
    """Return `day` shifted by whole calendar months, clamped to the month's last day."""
    total = day.month - 1 + months
    year, month = day.year + total // 12, total % 12 + 1
    last = calendar.monthrange(year, month)[1]
    return dt.date(year, month, min(day.day, last))


def earliest_submission(first_commit: dt.date) -> dt.date:
    """First date that is MORE than six months after the first commit (strictly greater)."""
    return add_months(first_commit, 6) + dt.timedelta(days=1)


def months_between(start: dt.date, end: dt.date) -> list[str]:
    """All 'YYYY-MM' labels from start's month to end's month inclusive."""
    out, cur = [], dt.date(start.year, start.month, 1)
    stop = dt.date(end.year, end.month, 1)
    while cur <= stop:
        out.append(cur.strftime("%Y-%m"))
        cur = add_months(cur, 1)
    return out


def months_without_commits(commit_months: set[str], start: dt.date, end: dt.date) -> list[str]:
    """Calendar months in [start, end] that have no commit. The month of `end` is skipped
    when it has not ended yet, so a check early in a month is not a false gap."""
    labels = months_between(start, end)
    if labels and labels[-1] == end.strftime("%Y-%m"):
        labels = labels[:-1]
    return [m for m in labels if m not in commit_months]


def split_front_matter(text: str) -> tuple[str, str]:
    """Split a Markdown file into (YAML front matter, body). No front matter -> ('', text)."""
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    return (m.group(1), text[m.end():]) if m else ("", text)


def paper_sections(body: str) -> list[str]:
    """Level-1 headings of the paper body, in order."""
    return [h.strip() for h in re.findall(r"^# (.+)$", body, re.M)]


def section_problems(found: list[str]) -> list[str]:
    """Human-readable problems: missing required sections, or required ones out of order."""
    problems = [f"missing section '{s}'" for s in REQUIRED_SECTIONS if s not in found]
    present = [s for s in found if s in REQUIRED_SECTIONS]
    expected = [s for s in REQUIRED_SECTIONS if s in present]
    if present != expected:
        problems.append("sections out of order: " + " > ".join(present))
    return problems


def body_word_count(body: str) -> int:
    """Words in the paper body before '# References', ignoring headings and table rows."""
    body = body.split("\n# References", 1)[0]
    words = 0
    for line in body.splitlines():
        s = line.strip()
        if s.startswith("#") or s.startswith("|"):
            continue
        words += len(re.findall(r"\S+", s))
    return words


def cited_keys(body: str) -> set[str]:
    """Citation keys used as [@key] or [@a; @b] in Pandoc Markdown.

    An @ is a citation only right after '[', ';' or whitespace, so an email such as
    [mail a@b.com] does not read as a key 'b' (panel finding, GLM). A dot is allowed
    inside a key because Pandoc permits it (e.g. [@smith.2020]); without it such a key
    truncated to 'smith' and gave a false 'missing citation' FAIL (panel finding,
    Claude, 2026-12-03)."""
    spans = re.findall(r"\[[^\]]*@[^\]]*\]", body)
    return set(re.findall(r"(?:[\[;]\s*|\s)@([A-Za-z0-9_:.\-]+)", " ".join(spans)))


def bib_keys(bib: str) -> set[str]:
    """Entry keys defined in a BibTeX file."""
    return set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib))


def toml_version(text: str) -> str | None:
    """`version = "x"` from the [project] table of pyproject.toml (no toml parser on 3.9).

    Line endings are normalised first so a CRLF-saved file still parses (panel finding, GLM)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    m = re.search(r"^\[project\]\s*$(.*?)(?=^\[|\Z)", text, re.M | re.S)
    if not m:
        return None
    v = re.search(r'^version\s*=\s*"([^"]+)"', m.group(1), re.M)
    return v.group(1) if v else None


def cff_version(text: str) -> str | None:
    """Top-level `version:` of CITATION.cff (not the cff-version key)."""
    v = re.search(r'^version:\s*"?([^"\n]+?)"?\s*$', text, re.M)
    return v.group(1) if v else None


def paper_author_names(front: str) -> set[str]:
    """Author names from the paper's YAML front matter."""
    return {n.strip().strip("'\"") for n in re.findall(r"^\s*-\s*name:\s*(.+)$", front, re.M)}


def outside_contributors(git_authors: list[str], paper_authors: set[str], aliases: set[str]) -> list[tuple[str, int]]:
    """(name, commit count) for human git authors who are neither a paper author nor a known
    alias of one, most commits first. One entry in `git_authors` = one commit."""
    known = {a.lower() for a in paper_authors | aliases}
    counts: dict[str, int] = {}
    for name in git_authors:
        low = name.lower()
        if any(b in low for b in BOT_MARKERS) or low in known:
            continue
        counts[name] = counts.get(name, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def acknowledgements_text(body: str) -> str:
    """Text of the '# Acknowledgements' section (empty string when the section is absent)."""
    m = re.search(r"^# Acknowledge?ments\s*$(.*?)(?=^# |\Z)", body, re.M | re.S)
    return m.group(1) if m else ""


def read_contributor_map(path: Path) -> dict[str, str]:
    """`git author name = name printed in the paper` pairs from a text file, one per line;
    '#' comments and blank lines ignored. Keys are lower-cased for matching."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("#") and "=" in ln:
            git_name, printed = (part.strip() for part in ln.split("=", 1))
            # A pair with an empty side names nobody; keeping it would let the
            # contributor pass the check without appearing in the paper.
            if git_name and printed:
                out[git_name.lower()] = printed
    return out


def unacknowledged(others: list[tuple[str, int]], ack: str, printed: dict[str, str]) -> list[tuple[str, int]]:
    """Outside contributors whose printed name (mapped, else the git name) is not a whole
    word in the Acknowledgements text. A whole-word match keeps 'zgy' from hiding inside
    another handle. Whitespace is collapsed on both sides, so a two-word name that the
    paper wraps across lines still matches; an empty name never matches."""
    ack = " ".join(ack.split())
    missing = []
    for name, count in others:
        shown = " ".join(printed.get(name.lower(), name).split())
        if not shown or not re.search(r"(?<![\w-])" + re.escape(shown) + r"(?![\w-])", ack):
            missing.append((name, count))
    return missing


def read_aliases(path: Path) -> set[str]:
    """Alias names from a text file, one per line; '#' comments and blank lines ignored."""
    if not path.exists():
        return set()
    lines = (ln.strip() for ln in path.read_text(encoding="utf-8").splitlines())
    return {ln for ln in lines if ln and not ln.startswith("#")}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def main(argv: list[str] | None = None) -> int:
    """Run every readiness check and print one line each (PASS/WARN/FAIL + MANUAL reminders).

    Reads --repo (default: this script's repo) and --date (default: today) and returns 0 when
    nothing FAILs, 1 otherwise, so it can gate a submission in CI or by hand. A missing paper or
    config file is reported as FAIL rather than raising. updated: 2026-12-03."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--date", help="target submission date YYYY-MM-DD (default today)")
    ap.add_argument("--alias", action="append", default=[],
                    help="extra git author name that belongs to a paper author (repeatable); "
                         "paper/joss-author-aliases.txt is always read")
    a = ap.parse_args(argv)
    repo = Path(a.repo)
    target = dt.date.fromisoformat(a.date) if a.date else dt.date.today()
    fails = 0

    def report(status: str, msg: str) -> None:
        nonlocal fails
        fails += status == "FAIL"
        print(f"{status:4} {msg}")

    # Only commits on or before the target date count: a commit made after the submission
    # date cannot be public history "prior to submission", and when --date is a past date
    # a later commit must not be allowed to fill an otherwise-empty month (panel bug, Codex + GLM).
    all_dates = _git(repo, "log", "--format=%ad", "--date=short").split()
    dates = [d for d in all_dates if dt.date.fromisoformat(d) <= target]
    if not dates:
        report("FAIL", f"age: no commits on or before target {target}")
        dates = all_dates  # fall back so later checks still have the paper etc.
    first = dt.date.fromisoformat(min(dates))
    earliest = earliest_submission(first)
    report("PASS" if target >= earliest else "FAIL",
           f"age: first commit {first}, earliest submission {earliest}, target {target}"
           " (assumes the repo was PUBLIC since the first commit)")

    gaps = months_without_commits({d[:7] for d in dates}, first, target)
    report("PASS" if not gaps else "FAIL",
           "activity: commits in every month" if not gaps else f"activity: no commits in {', '.join(gaps)}")

    # A missing file is a FAIL, not a crash: the checker must give a verdict even on an
    # incomplete repository (surfaced by the vendor's activity-only test, which has no paper).
    paper = repo / "paper" / "paper.md"
    if paper.exists():
        front, body = split_front_matter(paper.read_text(encoding="utf-8"))
        probs = section_problems(paper_sections(body))
        report("PASS" if not probs else "FAIL", "paper sections: " + ("ok" if not probs else "; ".join(probs)))
        n = body_word_count(body)
        report("PASS" if MIN_WORDS <= n <= MAX_WORDS else "FAIL", f"paper length: {n} words (want {MIN_WORDS}-{MAX_WORDS})")
        bib = repo / "paper" / "paper.bib"
        defined = bib_keys(bib.read_text(encoding="utf-8")) if bib.exists() else None
        missing = sorted(cited_keys(body) - defined) if defined is not None else ["<no paper.bib>"]
        report("PASS" if not missing else "FAIL", "citations: " + ("all keys in paper.bib" if not missing else "missing " + ", ".join(missing)))
        # An entry nobody cites is not an error for Pandoc, but a reviewer reads it as a leftover.
        # Only [@key] citations are seen; a key cited as bare @key or through nocite shows up here.
        if defined is not None:
            unused = sorted(defined - cited_keys(body))
            report("PASS" if not unused else "WARN",
                   "bibliography: " + ("every entry is cited" if not unused else "never cited: " + ", ".join(unused)))
    else:
        front = body = ""
        report("FAIL", "paper sections: paper/paper.md not found")

    py = repo / "pyproject.toml"
    pv = toml_version(py.read_text(encoding="utf-8")) if py.exists() else None
    cff = repo / "CITATION.cff"
    cv = cff_version(cff.read_text(encoding="utf-8")) if cff.exists() else None
    report("PASS" if pv and pv == cv else "FAIL", f"version: pyproject {pv}, CITATION.cff {cv}")

    authors = paper_author_names(front)
    aliases = set(a.alias) | read_aliases(repo / "paper" / "joss-author-aliases.txt")
    others = outside_contributors(_git(repo, "log", "--format=%an").splitlines(), authors, aliases)
    # Naming a contributor in Acknowledgements records the authors' decision; it does not
    # make the decision. Whether each person belongs there or in the author list is judged by
    # the authors (paper/JOSS-PREP.md). The ones the paper does not name are still undecided.
    left = unacknowledged(others, acknowledgements_text(body),
                          read_contributor_map(repo / "paper" / "joss-contributors.txt"))
    if not others:
        report("PASS", "authorship: only paper authors commit")
    elif not left:
        report("PASS", f"authorship: {len(others)} outside git names, all named in Acknowledgements"
               " (names only; who is an author is the authors' decision, see paper/JOSS-PREP.md)")
    else:
        report("WARN", "authorship: outside contributors " + ", ".join(f"{n} ({c})" for n, c in left)
               + " -> add as co-authors or name them in Acknowledgements")

    # JOSS counts six months of PUBLIC history, which git cannot see: the first commit
    # may predate the repo going public (code kept private, then opened). The age check
    # above uses the first commit as a proxy, so a repo opened recently can still PASS it
    # wrongly. Surface this as a manual confirmation (panel finding, Codex, 2026-12-03).
    print("MANUAL public history: confirm the GitHub 'public since' date is >6 months before the target; the age check uses the first commit, which can predate the repo going public")
    print("MANUAL research impact: external citations, use by other groups, or published workflows (editor's main reason)")
    print("MANUAL scope: the paper says which research question the software answers")
    print("MANUAL voice: anything JOSS editors or reviewers read in the review thread is written by the human author")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
