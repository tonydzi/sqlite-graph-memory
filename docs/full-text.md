# The whole chunk: `sgm-ask --ask --full-text`

Off by default. Prints the whole passage that matched, not its first 600 characters, and lets
`--rerank` read it too.

## The problem

`sgm-index` cuts notes into chunks of up to 1200 characters, embeds all of each chunk and keeps the
first 600 characters for display. When the answer is in the second half, recall finds the right
note and your agent still does not see the answer.

## What it looks like

An invented vault of 40 site reports, each one chunk long, with the replaced part named at the end.
Build it from a clone with `python eval/full_text_demo.py /tmp/sgm-full` (needs both models) and set
`BRAIN_INDEX_DIR=/tmp/sgm-full/index`.

```text
$ sgm-ask --ask "where did we replace the coolant pump in the north hall?"
## report-04  [] rr=0.80
Inspection of Dune Mill. The supervisor on duty was Yara A. [...] The night shift had left a note
about noise, which was gone

$ sgm-ask --ask --full-text "where did we replace the coolant pump in the north hall?"
## report-04  [] rr=0.80
Inspection of Dune Mill. The supervisor on duty was Yara A. [...] Before leaving, the coolant pump
in the north hall was replaced with a spare from the van.
```

(The first result in `_brain_answer.txt`, where `sgm-ask` writes its answer, middle cut for this page.) The same script counts, for a question about each
half of each report, whether the answer is in the text of the 8 notes returned:

| answer is in | stored snippets | `--full-text` |
|---|---|---|
| the first 600 characters | 40 of 40 | 40 of 40 |
| the rest of the chunk | 0 of 40 | 40 of 40 |

This vault is built to show the failure. How often it happens to you depends on how long your notes
are: below 600 characters nothing changes.

## With `--rerank`

The reranker used to read the title and the same 600 characters. With `--full-text` it reads the
whole chunk. How often the right note comes first:

| questions | no reranker | rerank, 600 characters | rerank, whole chunk |
|---|---|---|---|
| site reports, answer in the first half (40) | 40 | 40 | 40 |
| site reports, answer in the second half (40) | 35 | 1 | 37 |
| bench notes joined by four (69) | 54 | 38 | 47 |

The last row is the less convenient test: the notes of `bench/vault` joined four at a time so that
chunks get longer than 600 characters, with the bench's own questions. The whole chunk helps the
reranker there, and using no reranker is still better. That is why both stay off by default.

It can also hurt. In the maintainer's home pipeline (chunks of 1500 characters, mostly Russian, 184
questions) giving this reranker the whole chunk lowered Recall@12 of `body` questions from 0.967 to
0.85, and it was switched off again there. The likely reason, not proven: the model reads at most
512 tokens, and a Russian chunk of that size does not fit. Chunks here are shorter, but measure on
your own notes:

```bash
python eval/run_eval.py --gold <your gold file> --rerank
python eval/run_eval.py --gold <your gold file> --rerank --full-text
```

`bench/vault` cannot answer this as it is: all its notes but one are about 650 characters or less.

## How it works

Nothing new is stored. The notes that made the list are read again and cut with the indexer's own
chunker, by the function the [exact-word lane](exact-words.md) already uses. The pieces are used
only if every one still begins with its stored 600 characters.

## Use it

```bash
sgm-ask --ask --full-text "your question"
export SGM_FULL_TEXT=1        # for every recall, the MCP server included
```

An `--ask` bundle can get up to twice as long, so your agent reads more tokens.

## Limits

- If a note changed, moved or cannot be opened since `sgm-index`, you get its stored text, and
  stderr names the note. With `--ask` the result line also says
  `(first 600 characters only: note changed or unreadable)`; the plain list with `--rerank` has no
  such mark. An edit that leaves the first 600 characters of every chunk alone is not noticed: you
  get the new text.
- You get the chunk, not the note. A chunk is at most 1200 characters.
- The plain list (without `--ask`) still shows 140 characters per note, and `--ab` ignores the flag.
  If the flag has no effect, stderr says so.

## Undo

Drop the flag or unset `SGM_FULL_TEXT`. No file was written.
