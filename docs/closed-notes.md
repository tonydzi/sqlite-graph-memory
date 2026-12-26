# Current note first: `sgm-ask --current`

Off by default. When recall finds a note you have marked as replaced, the replacement is placed
directly above it and the old one is labelled.

## The problem

An old decision and the one that replaced it are worded alike, so search returns both, in either
order. An agent that trusts the first hit answers with last year's number.
[`BITEMPORAL.md`](../BITEMPORAL.md) asks you to close the old note in its frontmatter instead of
deleting it. Until now recall did not use that when ordering results.

## What it looks like

Two invented notes, in the demo vault that `python eval/exact_words_demo.py /tmp/sgm-demo` builds
from a clone (set `BRAIN_INDEX_DIR=/tmp/sgm-demo/index` to ask it). The old one is closed:

```markdown
---
valid_from: 2025-02-01
valid_to: 2026-03-01
superseded_by: "[[backup-policy-2026]]"
---
# Backup policy

How long do we keep backups: database backups are kept for 14 days on the file server.
```

```text
$ sgm-ask "how long do we keep backups"
 1. [rr=  0.91] [] backup-policy-2025
 2. [rr=  0.90] [] backup-policy-2026
 3. [rr=  0.81] [] incident-05

$ sgm-ask --current "how long do we keep backups"
 1. [rr=  0.90] [] backup-policy-2026
 2. [rr=  0.91] [] backup-policy-2025 closed until=2026-03-01 by=backup-policy-2026
 3. [rr=  0.81] [] incident-05
```

(The first result lines of `_brain_answer.txt`, snippets cut.)

## How it works

A note is closed when its frontmatter has `superseded_by` with a value, `valid_to` with today's
date or an earlier one, or `status: superseded`. The fields are read from the notes at query time,
so an edit counts at once, without re-indexing.

- Closed, and the replacement is in the index: the replacement goes directly above it, also when
  recall had not found it. A chain (`v1` replaced by `v2` replaced by `v3`) ends at `v3`.
- Closed, with no open replacement in the index: moved to the end of the top 12 (the top 8 with
  `--ask`, which prints 8 notes). A replacement whose file is gone does not count, and stderr says so.
- Everything else keeps its order. If nothing in the top 12 is closed, the result is identical.

## What it costs

nDCG@12 on `bench/vault` (250 questions, `python eval/build_gold.py bench/vault --n-per-class 60
--seed 42`, then `python eval/run_eval.py --gold <that file> --current`):

| class | graph | graph + current |
|---|---|---|
| temporal: old title, the replacement is the answer (10 questions, noise) | 0.668 | 1.000 |
| title: a title, that same note is the answer | 0.943 | 0.930 |
| heading | 0.989 | 0.971 |
| body | 1.000 | 1.000 |
| bridge | 0.311 | 0.311 |

The title and heading losses are the feature doing its job: some of those questions ask for a
closed note by its own name, and it now comes second. They are also larger than the 0.01 this repo
allows for a default, so the flag stays off unless you want present truth over exact lookup.

## Use it

```bash
sgm-ask --graph --current "how long do we keep backups"
export SGM_CURRENT=1        # for every recall, the MCP server included
```

`--ab` ignores it.

## Limits

- It only knows what you wrote. Two notes that contradict each other without one of these fields
  are left as they are.
- A closed note outside the top 12 is not looked at, and one with a mistyped `superseded_by` link
  counts as having no replacement.
- A replacement that recall had not found takes a place in the top 12, so the last note can drop
  out. It is printed with the score of the note it replaced.
- The notes must be readable at query time. If the index was built with a relative path and you ask
  from another folder, they are not; stderr then says how many could not be checked.
- `valid_to` needs the `YYYY-MM-DD` form. Other forms are read as open.

## Undo

Drop the flag or unset `SGM_CURRENT`. Nothing is written: no index change, no note change.
