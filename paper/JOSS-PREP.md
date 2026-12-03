# JOSS resubmission readiness (updated 3 December 2026)

Machine: MacStudioM4 · Agent: Claude Code (Opus 5.5) · session S92100

## What happened the first time

Submitted 17 November 2026, desk-rejected at pre-review on 18 November 2026
([openjournals/joss-reviews#11630](https://github.com/openjournals/joss-reviews/issues/11630)).
The editor gave four reasons:

1. The repository had been public for less than six months (first commit 3 July 2026).
2. No demonstrated research impact: the paper cites only the author's own preprint and shows
   no use by external research groups.
3. The board may not see it as "research software" unless the paper draws a clear line to a
   research question.
4. Single author while the repository has several contributors: be ready to justify it.

The form also created three identical issues (#11628 to #11630). Before submitting again, open
the list of your own submissions on joss.theoj.org and make sure nothing is pending.

## Earliest date: 4 January 2027

`python3 scripts/joss_ready.py --date 2027-01-04` checks the rules a script can check: age,
monthly activity, paper sections and length, citation keys, CITATION.cff version, and lists
outside contributors with commit counts. Run it on the day of submission without `--date`.

## Checklist

Machine-checkable (`scripts/joss_ready.py`):

- [x] Six months of public history from 3 July 2026: passes on 4 January 2027, fails before
- [x] Commits in every month since July 2026
- [x] paper.md sections in the JOSS order, 750 to 1750 words (915 on 3 December 2026)
- [x] Every citation key in paper.bib
- [x] CITATION.cff `version` matches pyproject (fixed 3 December 2026)
- [ ] Outside contributors listed or justified (script prints them; decision is the author's)

Already in place:

- [x] OSI license (MIT), README with install and usage, CONTRIBUTING, SUPPORT, SECURITY
- [x] Tests run offline, CI on Python 3.9 to 3.13, tagged releases, changelog, PyPI package
- [x] Public benchmark `bench/` and evaluation protocol `eval/`
- [x] Issue form "I used this in research" (`.github/ISSUE_TEMPLATE/research_use.yml`, label `research-use`)
      so external use is recorded where an editor can see it

Needs the human author (cannot be done by commits):

- [ ] **Research impact.** At least one use outside the author: a paper, preprint, thesis,
      course or lab workflow that ran this package or memory-bench, ideally linked from a
      `research-use` issue. This was the editor's main reason; the date alone does not fix it.
- [ ] **Research question in the paper.** Statement of need should say which question the
      software answers (when does graph expansion over human-curated links help retrieval
      on a personal corpus), not only who finds it convenient.
- [ ] **Authorship.** Vardhman Gupta (8 commits) and Jason Vaughan (9 commits under two
      names) are the substantial outside contributors; the rest have 1 to 2 commits. Either
      invite the two as co-authors (they must agree and give ORCID) or write a one-paragraph
      justification for the submission form.
- [ ] **Numbers in the paper.** "15 stars and 15 forks (16 November 2026)" and
      "101 of the repository's 169 commits" are stale; recount on the day of submission.

## Rule for the text JOSS sees

JOSS allows generative AI in code and paper drafting with disclosure, but not in
communication with editors and reviewers (translation excepted). The paper's
"AI usage disclosure" section covers the first part. Every comment in the review thread and
every message to the editors is written by Anton himself.

**ANTON FINAL EDIT:** the paper text and the authorship justification above are drafts
prepared with AI help. They go to JOSS only after Anton has read and edited them.

## Submission day (one sitting)

1. `python3 scripts/joss_ready.py` prints no FAIL.
2. Recount stars, forks and Assisted-by commits; update the Research impact statement.
3. Check joss.theoj.org for pending submissions of this repository (avoid duplicates).
4. Log in with ORCID (Anton), submit once with repository URL, branch `main`, version tag.
5. Watch the pre-review issue on GitHub; Anton answers the editor personally.
