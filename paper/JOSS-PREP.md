# JOSS resubmission readiness (updated 22 December 2026)

Machine: MacBook-Anton · Agent: Claude Code (Fable 5.2) · session A84918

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

The form also created three duplicate issues (#11628 to #11630); the first two show
"Paper withdrawn". Before submitting again, open the list of your own submissions on
joss.theoj.org and make sure nothing is pending.

## Status of the four reasons (22 December 2026)

| Reason | Status | Evidence |
|---|---|---|
| 1. Six months public | open until 4 January 2027 | `scripts/joss_ready.py --date 2027-01-04` passes the age check |
| 2. Research impact | **open** | no `research-use` issue yet; the only new citation (TangleClaw) is a co-author's |
| 3. Research software | partly addressed | research question in Statement of need (PR #136), ablation runner, benchmark |
| 4. Authorship | addressed | three authors with written consent; 13 contributors named in Acknowledgements |

## Date: not before 4 January 2027, and that date carries a risk

4 January 2027 is the first day the repository-age rule is met. It is **not** a safe date by
itself. The editor wrote "If you believe you meet JOSS pre-review criteria in six months,
feel free to resubmit", and the JOSS docs say "resubmit in six months or more"; read
literally that is about 18 May 2027. A resubmission seven weeks after the rejection is at
the editors' discretion. Reason 2 is the one most likely to cause a second desk rejection,
so the date matters less than having one documented use outside the author group.

Decision for the human author before the form is opened: submit on or after 4 January with
reason 2 closed, or wait.

## Authorship decision (22 December 2026)

JOSS sets no numeric bar. Its policy
([submitting, Authorship](https://joss.readthedocs.io/en/latest/submitting.html#authorship)):
"The authors themselves assume responsibility for deciding who should be credited with
co-authorship, and co-authors must always agree to be listed. In addition, co-authors agree
to be accountable for all aspects of the work [...]".

- **Authors (3).** Anton Dziatkovskii conceived the project, set the design and evaluation
  protocol and wrote most of the code. Vardhman Gupta wrote the MCP server example runtime
  and its error handling (PRs #8, #10, #14, #32, #33) and a fix to the doctor command (#110). Jason Vaughan wrote the ablation
  runner, incremental indexing and two benchmark reference rows (PRs #84 to #87, #91, #94 to
  #97). Both co-authors agreed in writing (PR #110 and PR #97, 3 December 2026).
- **Acknowledged (13 people, 14 git names).** muhammadfahrulazwar (#141), Beehtrix (#134),
  maoji-y (#138), Vamsi-2581 (#35), sharmao07 (#79), ShahadatTest (#77), bfs2021 (#78, #108;
  commits 5a6ac1c and e7270ef under the names `bfs2021` and `zgy`, one email; the account
  is deleted, so both PR pages return 404), BiswasNehaa (#81), HeaTTap (#6),
  Khushbu677 (#57), Deva4287 (#7), dbdefault (#112), NipunaRanasinghe (#127). Each had one
  or two small, self-contained pull requests merged (5 to 177 lines: bug fixes, tests,
  documentation). None took part in design or evaluation, and none was asked to be
  accountable for the whole work, so they are named in the paper's Acknowledgements and in
  the changelog. `paper/joss-contributors.txt` maps git names to the printed handles;
  `scripts/joss_ready.py` fails the authorship line if a new committer is not named.
- Handles are printed without `@` in `paper.md`: Pandoc reads `@name` as a citation key.

Text for the submission form (draft, the human author edits it):

> The first author designed the software and wrote most of it. Two co-authors each built
> and maintained a component the paper describes, over several pull requests, and agreed to
> be accountable for the work. Thirteen further
> contributors each had one or two small, self-contained pull requests merged (bug fixes,
> tests, documentation; 5 to 177 lines each). They did not take part in design or evaluation,
> so they are named in the Acknowledgements and in the changelog instead of the author list.
> Two benchmark reference rows and the cited TangleClaw software come from a co-author.

## Checklist

Machine-checkable (`scripts/joss_ready.py`, exit 0 when nothing FAILs):

- [x] Six months of public history from 3 July 2026: passes on 4 January 2027, fails before
- [x] Commits in every month since July 2026
- [x] paper.md sections in the JOSS order, 750 to 1750 words (1,362 on 22 December 2026)
- [x] Every citation key in paper.bib, and no uncited entry
- [x] CITATION.cff `version` matches pyproject
- [x] Every outside committer named in Acknowledgements

Checked by hand on 22 December 2026 against v0.3.12:

- [x] Every number in the paper recomputed from the repository (benchmark table, class
      counts, constants 60 / 15 / 12, Python versions)
- [x] Paper agrees with README v0.3.12: the index is files and not SQLite; SQLite holds the
      ledger, the A/B log and optional evaluation results; the reranker is optional
- [x] Bibliography against DOI records: GraphRAG has 10 authors, HippoRAG is the NeurIPS 37
      paper with its DOI
- [x] Three ORCID records resolve and match the author names
- [ ] The paper compiles with the JOSS toolchain: `.github/workflows/draft-pdf.yml` runs on
      every change under `paper/`; check that its latest run on main is green

Needs the human author (cannot be done by commits):

- [ ] **Research impact.** At least one use outside the author group: a paper, preprint,
      thesis, course or lab workflow that ran this package or memory-bench, ideally linked
      from a `research-use` issue. This was the editor's main reason.
- [ ] **Both co-authors read and approve the final text.** The invitation of 3 December
      promised it. Jason Vaughan also confirms the affiliation wording; Vardhman Gupta
      confirmed his on 5 December, before the later edits.
- [ ] **TangleClaw citation.** The Zenodo record behind `vaughan2026tangleclaw` is a software
      archive ("Jason-Vaughan/TangleClaw", two creators); the entry gives a paper-like title
      and one author. Change it only on Jason's word.
- [ ] **Snapshot numbers.** "21 stars and 19 forks (22 December 2026)" and "112 of the 202
      commits up to release 0.3.12": recount on the day of submission and move the `date:`.
- [ ] **Conflict of interest field.** Say that the TangleClaw adapter and citation come from
      a co-author.

Known weak spots a reviewer may raise (not blocking the format):

- The Summary names models and file formats; JOSS asks for a non-specialist summary.
- State of the field compares three LLM-built graph systems and no tool that also uses
  existing wikilinks.
- About 90% of inserted lines fall in October and November 2026; JOSS runs an automated
  check on commit distribution.

## Rule for the text JOSS sees

JOSS allows generative AI in code and paper drafting with disclosure, but not in
communication with editors and reviewers (translation excepted). The paper's
"AI usage disclosure" section covers the first part. Every comment in the review thread and
every message to the editors is written by Anton himself.

**ANTON FINAL EDIT:** the paper text and the authorship justification above are drafts
prepared with AI help. They go to JOSS only after Anton has read and edited them.

## Submission day (one sitting)

1. `python3 scripts/joss_ready.py` prints no FAIL and no WARN.
2. Recount stars, forks and Assisted-by commits; update the paper and its `date:`.
3. Check joss.theoj.org for pending submissions of this repository (avoid duplicates).
4. Log in with ORCID (Anton), submit once with repository URL, branch `main`, version tag.
5. Watch the pre-review issue on GitHub; Anton answers the editor personally.
