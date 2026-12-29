# Which search helped: `sgm-ask --ab --journal` and `sgm-ab`

Off by default. Keeps both result lists of an A/B run, so that after some weeks you can see on your
own questions whether following links finds the note you needed.

## The problem

`sgm-ask --ab` runs the plain search and the graph search side by side and logs how many notes the
graph added. "The graph added two notes" does not say that one of them was the answer, and once the
terminal is closed the lists are gone.

## What it looks like

A real run on the invented notes in [`bench/vault`](../bench/README.md), titles from both lists cut:

```text
$ sgm-ask --ab --journal "In which programming language is the tool behind Project Ouzel written?"
A/B RECALL: In which programming language is the tool behind Project Ouzel written?
(Direct=60 vector / Associative=+36 graph; Associative promoted 1 new notes into top-12, 1 of them via graph)

--- DIRECT memory (vector) ---
 1. [  0.86] project-ouzel
 2. [  0.80] project-kestrel
...
--- ASSOCIATIVE memory (vector+graph) ---
 1. [  0.86] project-ouzel
 2. [  0.81] tool-lanternfish  <== +graph
...
journal: run 1 in turnstate.db. When you know which note answered: sgm-ab used 1 "<note>" (or none)
```

The language is in `tool-lanternfish`, so:

```text
$ sgm-ab used 1 tool-lanternfish
run 1: tool-lanternfish.md
```

You name the note, not the winner; the stored lists decide which search had it. If you close the
terminal before naming one, `sgm-ab open` lists the runs that still have no named note, with their
run number, time and question; it only reads the journal. After two more
questions, "What does the lab mean by backpressure?" and "Which desk booking project is led by
Severin Ibarrondo?", each answered by the first note of both lists:

```text
$ sgm-ab report
runs in the journal          3
left out                     0   a note could not be read, or the graph search failed
both lists were identical    1 of 3
you named the note           3 of 3
  only plain search had it   0
  only graph search had it   1
  both had it                2   higher in plain 0, higher in graph 0
  neither had it             0
```

The two "only" lines are the ones that separate the searches. Three runs decide nothing; this shows
the format.

## What text it stores

In the SQLite file `TURNSTATE_DB` (default `./turnstate.db`), on your disk, unencrypted:

- table `ab_journal`: time, **your question exactly as typed**, and for each search the path inside
  the notes folder and the title of up to 12 notes; the names of notes that could not be read; the
  error if the graph search failed
- table `ab_used`: time, run number, path of the note you named

No note text and no scores. Nothing is sent anywhere. Titles and questions can be private too, so
treat the file like your notes and do not commit it.

`--ab` without `--journal` stores the question as well, and always did: table `ab_recall` has the
question, the counts and the titles of notes the graph added.

## How it works

Both lists come from the same run and the same index, exactly as printed. If you name another note
for a run later, the last one counts. A run is left out of the comparison when one of the notes
whose links the graph search follows could not be read, or when the graph search failed, because
its list is then short for a reason that is not the graph. Such a note is named on stderr. A note
that is not clean UTF-8 or holds NUL bytes counts as not read here, although the graph search
follows the links it can still see.

If the journal cannot be written, for example because another program holds the file, you still get
the answer, and stderr says that this run was not recorded.

`export SGM_AB_JOURNAL=1` records every `--ab` run. `sgm-ask` without `--ab` is never recorded, and
neither is the MCP server.

## Do not expect much from the graph

We asked the same question about our own private notes, with a different and simpler graph search
(question words in note paths, then one link further). For 513 questions whose source note was in
that graph, the normal search had the note in its top 12 for 306, the graph for 93, and in 14 cases
only the graph had it. In a check of 74 of these questions against the complete search it was 50,
12 and 1. Those questions ask for one fact in one note, which does not need links. These numbers are
not about `sgm-ask --graph`; for that, see "Measure before you swap" in the README. They are the
reason to look at your own journal before you leave the graph on.

## Limits

- It only counts runs for which you named a note. If you name one mainly when the graph surprised
  you, the report leans towards the graph.
- "Neither had it" needs you to notice. The report cannot know about a note nobody showed you.
- `--ab` always follows links, while `sgm-ask --graph` skips them for questions that look like a
  name. For such questions the journal shows what the graph would do, not what `--graph` does.
- `--lex`, `--current` and `--ppr` are not applied in `--ab`, so they are not compared.
- It records no times. Both searches share one embedding step, so the difference would be small and
  is not measured here.

## Undo

Drop the flag or unset `SGM_AB_JOURNAL`. To erase what was stored, and nothing else in that file:

```bash
python3 -c "import sqlite3; c = sqlite3.connect('turnstate.db'); c.execute('DROP TABLE IF EXISTS ab_journal'); c.execute('DROP TABLE IF EXISTS ab_used'); c.commit(); c.execute('VACUUM')"
```
