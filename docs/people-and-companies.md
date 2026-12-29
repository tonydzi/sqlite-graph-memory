# People and companies with dates: `sgm-who`

Answers "where does Mira work, and where did she work in January 2025?" from notes you keep, with
the file and line each answer comes from. Reads only. Needs no index and no model.

## The problem

A note about a person collects facts that stop being true. Search returns the note, and the reader
has to work out which line still holds. If you delete the old line, you can no longer say where the
person worked when an earlier decision was made.

## Write it like this

An invented person. The bracket is the one-line form from [`BITEMPORAL.md`](../BITEMPORAL.md):

```markdown
---
type: person
aliases: [Mira S]
works_at:
  - "[[Northwind Kites]] (valid_from 2024-02-01; valid_to 2025-07-01)"
  - "[[Harbor Lamps]] (valid_from 2025-07-01; part time)"
---
# Mira Solen

- advises:: [[Tidepool Radio]] (valid_from 2027-01-01)
- mentors:: [[Oren Vale]]
```

- In the text it is `key:: [[note]] (dates)`, in the frontmatter `key: "[[note]] (dates)"` or a
  list. Body relations may start after a blockquote, numbered or bulleted list marker, or task
  marker, and the key may be bold. Use `[key:: [[note]] (dates)]` for a relation inside a sentence.
  The key is any word you like: `works_at`, `owns`, `client_of`.
- Dates are `YYYY-MM-DD`. `valid_to` is the first day on which it is no longer true.
- Each link has its own bracket. A target without a note of its own is fine.

## Ask

```text
$ sgm-who notes "Mira Solen" --as-of 2026-06-01
Mira Solen (person)  people/Mira Solen.md
as of 2026-06-01

true on that day:
  Mira Solen  works_at  Harbor Lamps  (from 2025-07-01; part time)  people/Mira Solen.md:6

ended:
  Mira Solen  works_at  Northwind Kites  (from 2024-02-01 until 2025-07-01)  people/Mira Solen.md:5

not started:
  Mira Solen  advises  Tidepool Radio  (from 2027-01-01)  people/Mira Solen.md:10

cannot say, a date is missing or was not understood:
  Mira Solen  mentors  Oren Vale  (no date)  people/Mira Solen.md:11

also linked from:
  log/2026-03-lamp-fair.md
```

The same question for an earlier day:

```text
$ sgm-who notes "Mira Solen" --as-of 2025-01-15
Mira Solen (person)  people/Mira Solen.md
as of 2025-01-15

true on that day:
  Mira Solen  works_at  Northwind Kites  (from 2024-02-01 until 2025-07-01)  people/Mira Solen.md:5

not started:
  Mira Solen  works_at  Harbor Lamps  (from 2025-07-01; part time)  people/Mira Solen.md:6
  Mira Solen  advises  Tidepool Radio  (from 2027-01-01)  people/Mira Solen.md:10

cannot say, a date is missing or was not understood:
  Mira Solen  mentors  Oren Vale  (no date)  people/Mira Solen.md:11

also linked from:
  log/2026-03-lamp-fair.md
```

Ask for a company and you get what the notes of people say about it. `--json` gives the same for a
script. Without `--as-of` the day is today.

## How it works

Every note is read on each call, with the same note filter as `sgm-index`; code blocks and
comments (`<!-- -->`, `%% %%`, `#` in the frontmatter) are ignored.
A relation holds on day D when `valid_from <= D` and `valid_to` is empty or later than D. A name is
the file name of a note, an alias, or `folder/name` if two notes share a name.

Exit code 0 found, 1 no such name, 2 bad call, a name that fits several notes, or something that
could not be read. A locked or damaged note, or a folder that may not be opened, is named on stderr;
the answer is still printed, and code 2 tells you it may lack something.

## What it is next to

| You want | Use |
|---|---|
| the newer of two whole notes first, in search | [`sgm-ask --current`](closed-notes.md) |
| the fields and rules for an agent's instruction file | [`BITEMPORAL.md`](../BITEMPORAL.md) |
| what you believed on an earlier day, late facts, withdrawn facts | [memory-over-time](https://github.com/tonydzi/memory-over-time), a separate append-only fact log |
| dates on links nobody dated, taken from when a link appeared in the notes | not in this package; design note in [`bitemporal.md`](bitemporal.md) |

## Limits

- It only knows relations written in one of the two forms. "She moved to Harbor Lamps in July" in a
  sentence is not read. The note is then listed under "also linked from" if it links to her.
- Two relations that contradict each other are both shown. It does not pick one.
- It knows when something was true, not when you wrote it down.
- Year or month alone (`2025-07`) is not understood and lands under "cannot say". So does a relation
  with the same date field twice, or with a year or another date behind the bracket.
- A body relation must be on one line: either a line-start field (with the optional Markdown
  prefixes above) or a square-bracketed inline field. Unbracketed fields in the middle of prose
  and multiline fields are not read.
- Dates and `superseded_by` on lines of their own in a nested YAML list are not read; every relation
  under that key then says so and lands under "cannot say".
- `sgm-ask` does not use these dates.

We have not measured whether this makes an agent answer better.

## Undo

Nothing is written. Stop calling it; the lines stay readable text in your notes.
