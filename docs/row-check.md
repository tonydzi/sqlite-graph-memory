# Row check: vectors and descriptions that belong together

On by default. There is nothing to turn on; an intact index gives the same results as before.

## The problem

The index is two files used by position: row 17 of `_brain_e5.npy` is the vector of the note in
entry 17 of `_brain_e5_meta.pkl`. A crash between writing them, a sync tool that copied only one,
or a restored backup leaves files from two different runs. If one is longer, something may break.
If they are equally long, nothing does: recall finds the right vector and prints another note's
name.

`sgm-index` already compared the two lengths, and `sgm-ask` compared nothing.

## What it looks like

An index of 40 invented site reports whose descriptions were shifted by one place. The report that
answers the question is `report-04`. Before this change:

```text
$ sgm-ask "where did we replace the coolant pump in the north hall?"
 1. [rr=  0.80] [] report-05
     Inspection of Elm Mill. The supervisor on duty was Quinn A. ...
```

A wrong note, with a normal score. Now:

```text
$ sgm-ask "where did we replace the coolant pump in the north hall?"
sgm-ask: the index at index/_brain_e5.npy does not fit together: the descriptions are not the ones,
or not in the order, that sgm-index wrote. Answers from it could name the wrong notes. If sgm-index
is running, wait for it to finish; otherwise run it again: it rebuilds an index whose files do not
match.
```

(One line in reality. The first block is the top result from `_brain_answer.txt`, where `sgm-ask`
writes its answer.) The exit code is 1, the MCP server returns it as an error, and `sgm-doctor`
reports `[FAIL] Index`. Then:

```text
$ sgm-index notes
the index files do not belong together (the descriptions are not the ones, or not in the order, that sgm-index wrote); rebuilding
indexed 40 chunks from 40 files -> index
```

## How it works

`sgm-index` adds three values to `_brain_e5_manifest.json` under `rows`: the number of rows, a
SHA-256 over path, title, snippet and date of every description in order, and a SHA-256 over the
vectors. It writes the manifest last, so after a crash halfway the old values contradict the new
files. Recall computes the values again from what it loaded.

Cost: 0.04 s per recall on 24,900 chunks (Apple Silicon desktop).

With the [SQLite index](sqlite-vectors.md) there are no two files to compare, so this check is not
used there.

## Limits

- An index from an earlier release has no such values. Only the lengths are compared until the next
  `sgm-index`, which adds them and trusts what it finds. If you have doubts, run it with `--full`.
- A recall in the moment while `sgm-index` is writing stops as well, with this message or with
  "cannot read the index" if a file is only half there. Ask again.
- It proves that the files belong together, not that the vectors are good.
- Someone who edits the files on purpose can edit the manifest as well.

## Undo

Delete the `rows` entry from `_brain_e5_manifest.json`. The next `sgm-index` adds it again; there is
no switch, because the only thing it stops is a wrong answer.
