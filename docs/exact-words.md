# Exact words: `sgm-ask --lex`

Off by default. Adds a BM25 ranking of rare words next to the dense one, for names, ticket
numbers, part codes and script names.

## The problem

Dense search places a question by meaning. Forty incident notes that differ in little but their
error code are forty nearly identical points, and the code in your question barely moves it.

## What it looks like

An invented vault: 40 incident notes with the same wording, eight machines, each note with its own code (`ERR-4001`,
`ERR-4004`, ...), plus two policy notes. `ERR-4013` is in `incident-05`. To build it from a clone
and print the first table below: `python eval/exact_words_demo.py /tmp/sgm-demo`, then set
`BRAIN_INDEX_DIR=/tmp/sgm-demo/index` for the two commands here.

```text
$ sgm-ask "pump controller stopped with ERR-4013 last week, who was hurt?"
 1. [rr=  0.88] [] incident-25
 2. [rr=  0.88] [] incident-33
 3. [rr=  0.87] [] incident-01
 4. [rr=  0.87] [] incident-09

$ sgm-ask --lex "pump controller stopped with ERR-4013 last week, who was hurt?"
 1. [rr=  0.83] [] incident-05
 2. [rr=  0.88] [] incident-25
 3. [rr=  0.88] [] incident-33
 4. [rr=  0.87] [] incident-01
```

(The first four result lines of `_brain_answer.txt`, snippets cut.) The same three wordings over
all 40 codes:

| question | right note first, default | right note first, `--lex` |
|---|---|---|
| `ERR-....` | 19 of 40 | 40 of 40 |
| `what happened when the panel showed ERR-....` | 16 of 40 | 40 of 40 |
| `pump controller stopped with ERR-.... last week, who was hurt?` | 4 of 40 | 40 of 40 |

Without the lane the right note was somewhere in the top 12 for 40, 38 and 25 of the 40 codes. The
third names a pump although most of the codes belong to other machines, which is what misleads the
dense side. This vault is built to show the failure, so read the table
as "what the lane fixes", not as how often you will need it.

On `bench/vault`, where notes differ in content, the same ruler as the rest of this repo
(250 questions, `python eval/build_gold.py bench/vault --n-per-class 60 --seed 42`, then
`python eval/run_eval.py --gold <that file> --lex`), nDCG@12:

| class | graph | graph + lex |
|---|---|---|
| title | 0.943 | 1.000 |
| heading | 0.989 | 0.989 |
| body | 1.000 | 1.000 |
| bridge | 0.311 | 0.303 |
| temporal (10 questions, noise) | 0.668 | 0.668 |

## How it works

1. The first `--lex` recall builds `_brain_lex.sqlite` in the index folder: an SQLite FTS5 table
   with one row per indexed chunk. Notes are read again for this, because the metadata keeps only
   the first 600 characters of each chunk. No model is involved. Measured on our own machine (Apple
   Silicon desktop, 5,000 generated notes, 19,977 chunks): 0.8 s for the first recall, which builds
   the file, 0.007 s for later ones, 19 MB on disk.
2. The file remembers a fingerprint of the index it was built for, note hashes included. After
   `sgm-index` changes the index, or if the file is damaged, the next `--lex` recall rebuilds it.
3. Words from the question that occur in more than 3 notes are ignored. A code with punctuation
   inside (`ERR-4013`, `10.42.27`) is also searched as one phrase.
4. Notes found this way are merged with the normal list by position (Reciprocal Rank Fusion,
   constant 5). The score printed is still the usual one, so scores may not be in descending order.
   A note the lane brought into the top 12 is marked `+lex`.

Step 3 is what makes it safe next to `--graph`. The first version let every word vote, and
bridge questions (the ones the graph exists for) fell from 0.311 to 0.218 nDCG@12 on the table
above. The limit of 3 was picked on that same vault, so check it on yours.

## Use it

```bash
sgm-ask --lex "ERR-4013"
sgm-ask --graph --lex "who owns the ERR-4013 fix"
export SGM_LEX=1        # for every recall, the MCP server included
```

`--ab` ignores it, so the A/B log stays vector against graph.

## Limits

- No stemming: `invoices` does not find `invoice`. No typo tolerance.
- A name that occurs in more than 3 notes gets no vote. For a person mentioned everywhere this
  lane does nothing; it is for things mentioned in few places.
- Chinese, Japanese and Thai text is not split into words, so only a whole run of characters matches.
- A note edited after `sgm-index` is searchable by its old first 600 characters per chunk until you
  re-index. stderr says how many chunks are affected.
- The file holds the words of your notes and their positions, not the text itself, but treat it as
  private like the rest of the index folder.
- Needs FTS5 in your Python's SQLite. Without it, or on any other failure, one line goes to stderr
  and recall returns what it would without the flag; the result header then says `/lex+0`.

## Undo

Drop the flag or unset `SGM_LEX`, and delete `_brain_lex.sqlite` from the index folder.
