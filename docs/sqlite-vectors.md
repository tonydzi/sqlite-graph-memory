# Index in one SQLite file: `sgm-vectors`

Off by default. Keeps the vectors and their descriptions in `_brain_vec.sqlite` instead of a
`.npy` file, a pickle and a JSON manifest. Search results do not change.

## The problem

- **A pickle can run code when it is opened.** That is no problem for an index you built yourself.
  It is one for an index folder that came from a colleague, a shared drive or a download: `sgm-ask`
  opens `_brain_e5_meta.pkl`, and whatever is in it runs as you. In the SQLite file descriptions
  are JSON text and vectors are plain bytes, so reading it runs nothing.
- **Two files can come apart.** A crash between writing them leaves vectors from today with
  descriptions from yesterday. ([Row check](row-check.md) now refuses such a pair; here it cannot
  arise from a crash, because a vector and its description are one row and a run is one
  transaction.)

It is not about speed. See the numbers below.

## What it looks like

An index of 40 invented notes:

```text
$ sgm-vectors
files: index/_brain_e5.npy, 40 rows of 768 numbers

$ sgm-vectors --to-sqlite
would copy 40 rows of 768 numbers -> index/_brain_vec.sqlite
Nothing was written. Add --apply to do it.

$ sgm-vectors --to-sqlite --apply
copied and compared 40 rows of 768 numbers -> index/_brain_vec.sqlite
The .npy, .pkl and manifest files stay as they are.

$ sgm-vectors
SQLite: index/_brain_vec.sqlite, 40 rows of 768 numbers, 0.2 MB
The older .npy/.pkl files next to it are not used and not updated.
```

The folder is `BRAIN_INDEX_DIR`, or the first argument. No model is needed and nothing is embedded
again.

## How it works

1. **The file is the switch.** When `_brain_vec.sqlite` is in the index folder, `sgm-index`,
   `sgm-ask`, the MCP server and `sgm-doctor` use it. There is no variable to set, so your terminal
   and your MCP client cannot end up on different indexes.
2. **Conversion** reads the old pair with an unpickler that refuses anything but plain lists,
   dictionaries, text and numbers, checks that the two files belong together, writes the copy under
   a temporary name, reads it back, compares it with the original byte for byte, and only then
   gives it its real name.
3. **`sgm-index`** deletes the rows of changed and removed notes, appends the new ones and stores
   the note manifest, all in one transaction. Two runs at the same time: the second one stops and
   says so. The same happens to an `sgm-index` that was running while you converted.
4. **Search** loads all vectors into memory and compares them all, as before. It is a plain table.
   We measured `sqlite-vec` earlier and rejected it ([README](../README.md#what-it-cost-us-to-find-out)).

Same results is tested as same bytes: vectors, order, similarities and the whole answer file for
five flag combinations, and again after rounds of editing, adding and deleting notes
(`tests/test_vec_store.py`).

## What it costs

5,000 generated notes, 24,900 chunks, random 768-number vectors, on an Apple Silicon desktop, best
of several runs, files already in the disk cache:

| | files | SQLite |
|---|---|---|
| size | 92 MB | 103 MB |
| load for one recall | 0.05 s | 0.07 s |
| `sgm-index` after editing one note (without the model) | 0.24 s | 0.22 s |

The conversion took 0.5 s.

## Limits

- The first `sgm-index` still writes the pickle; you convert afterwards. If you never convert,
  `sgm-ask` keeps opening it, so do not use an index folder from someone you do not trust.
- A damaged, locked or incomplete file stops the command with exit code 1 and the reason. It does
  not fall back to the old files, which would be a stale answer that looks fine. SQLite does not
  checksum its pages, so a flipped bit inside a vector is not noticed.
- The new file is readable only by your user. If another account runs the recall, change its mode.
- A leftover `_brain_vec.sqlite-journal` without its index stops the conversion with a message:
  SQLite would replay it into the new file.
- Do not let a sync tool copy the file while `sgm-index` runs.
- Older releases do not know the file and keep using the old ones, which are no longer updated.
- `bench/` always scores the file version.

## Undo

Delete `_brain_vec.sqlite` from the index folder, together with `_brain_vec.sqlite-journal` if an
interrupted run left one, and run `sgm-index`. The old files are still there
with their own manifest, so it embeds only what changed since the conversion.
