# Real-docs track (opt-in)

The main bench runs on synthetic notes, whose templates flatter systems that copy sentences.
This track runs the same adapters and the same scorer on real documentation: the
[SilverBullet](https://github.com/silverbulletmd/silverbullet) docs, 301 pages at commit
`005e079c`, with 90 questions. It started in
[#184](https://github.com/tonydzi/sqlite-graph-memory/issues/184).

It is separate from the main board. CI does not rerun it, and every row is self-reported.

> This is an open diagnostic. The questions and answers are public, so a score here shows how a system behaves on real documentation. It does not show how it does on questions its authors have never seen. Do not tune on it. If you did, or if you have read the questions, say so with your result.

## Run it

You need git and Python 3.9 or newer. Install what the main bench needs first; even
`tangleclaw-style`, which loads no model, imports numpy.

```bash
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r bench/requirements.txt

python bench/real_docs/fetch.py                  # downloads the pages and checks every one
python bench/real_docs/run.py --system bm25 --submitted-by <your-github-handle>
python bench/real_docs/leaderboard.py
python bench/real_docs/validate.py --corpus bench/real_docs/cache/corpus
```

To rerun one system and compare it with its committed result, as `bench/validate.py --reproduce` does:

```bash
python bench/real_docs/validate.py --corpus bench/real_docs/cache/corpus --reproduce bm25 --tolerance 0
```

It fails if a metric drifts further than the tolerance, or if any answer, quote or top 10 list
changes. It never writes to `results/`.

`fetch.py` stops if a single page differs from `manifest.sha256`. The pages are not stored in
this repository.

`validate.py --offline` works without the pages. It rechecks answers, refusals, recall and the
leaderboard, but it cannot check quotes, and it says so. The test suite runs this check on the
committed results.

## Results

| system | right (of 60) | wrongly refused (of 60) | refused, unanswerable (of 30) | the same without errata (of 28) | right, of answers given | R@5 | faithful quotes | setup, s | s per question | peak memory, GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tangleclaw-hybrid | 32 | 16 | 22 | 21 | 32 of 52 | 0.683 | 1.000 | 70.0 | 8.639 | 3.06 |
| bm25 | 16 | 2 | 0 | 0 | 16 of 88 | 0.733 | 1.000 | 0.0 | 0.002 | 0.04 |
| plain-rag | 16 | 0 | 0 | 0 | 16 of 90 | 0.742 | 1.000 | 83.6 | 0.088 | 3.00 |
| sqlite-fts5 | 16 | 0 | 0 | 0 | 16 of 90 | 0.700 | 1.000 | 0.1 | 0.002 | 0.03 |
| tangleclaw-style | 11 | 3 | 1 | 1 | 11 of 86 | 0.767 | 1.000 | 0.2 | 0.002 | 0.07 |
| sqlite-graph-memory | 7 | 38 | 30 | 28 | 7 of 22 | 0.733 | 1.000 | 86.6 | 1.218 | 2.44 |
| sqlite-graph-memory-vector | 7 | 38 | 30 | 28 | 7 of 22 | 0.767 | 1.000 | 89.5 | 0.846 | 2.44 |

[`LEADERBOARD.md`](LEADERBOARD.md) has the same counts, split by question author. No system does well here:

- **`tangleclaw-hybrid` gets the most answers right, 32 of 60, and finds the fewest pages (R@5 0.683).**
  It also refuses 16 questions it should answer and answers 8 of the 30 scored as unanswerable. 20 of
  its 52 answers are scored as wrong. It gets 12 of ChatGPT's 20 answerable questions right, and 20 of SGM-Arc-PRR's 40.
  It is by far the slowest.
- **Both `sqlite-graph-memory` rows refuse all 30 unanswerable questions, but also 38 of the 60
  answerable ones.** They get 7 right.
- **`plain-rag`, `bm25`, `sqlite-fts5` and `tangleclaw-style` almost never refuse.** They get 11 to 16
  right and are scored as wrong on most of the rest.
- Quotes are faithful everywhere because these adapters copy sentences. A faithful quote can still be
  the wrong answer.

The person who submitted this track also wrote three of the seven systems: `tangleclaw-hybrid`,
`tangleclaw-style` and `plain-rag`.

**How the results were made.** Linux x86_64 on the CPU only: Ubuntu 24.04, AMD Ryzen Threadripper
9970X (32 cores, 64 threads), Python 3.12.3, torch 2.4.1+cpu, transformers 4.57.6,
sentence-transformers 3.4.1, numpy 2.6.0, SQLite 3.45.1. The systems ran one at a time.

- **0 of 630 replies differ from the earlier runs behind the table in #184** (answer, quotes and
  top 10 pages). Those were made on a Mac, with `tangleclaw-hybrid` on the GPU and the other systems
  on the CPU.
- **Times are approximate.** Other work was running on the machine (load average about 12 to 55,
  including these runs). Fewer cores will be slower.
- Memory is the peak of the largest single process.

Not run: `mem0-local`, `fidelis`, `mempalace` and `second-brain`.

## The questions

| class | n | what it asks |
|---|---:|---|
| `fact` | 48 | one page holds the answer |
| `bridge` | 12 | the answer needs two pages |
| `absent` | 30 | the pages should not answer it |

- **AI wrote all 90.** The leaderboard also splits the results by author.
  - **`SGM-Arc-PRR` wrote 60**, including all 12 `bridge` questions. SGM-Arc-PRR is the AI session
    (a Claude model) that audited the `tangleclaw-hybrid` adapter and so knew its code.
  - **`ChatGPT` wrote 30.** It had read 30 of the pages and had not seen the adapter. It wrote 40
    questions; the first 20 valid answerable ones and the first 10 valid unanswerable ones are used.
- **Models may have seen these pages in training**, because they are public. A model could then
  know an answer without finding it.
- `closest` and `missing`, on some unanswerable questions, name the nearest page and the fact it lacks.

### Two known mistakes in the answer key

`a047` and `a051` count as unanswerable, but the pages do answer them.
[`errata.json`](errata.json) gives the page and the reason. The key stays as it was scored, so the
table in #184 can be reproduced. The leaderboard shows refusals both ways: out of 30 as scored, and
out of 28 without these two. In the #184 run, `tangleclaw-hybrid` refused 22 of 30, or 21 of 28.

`questions.jsonl` is never edited. A corrected set would get a new name and a new hash.

### Some right answers are luck

The scorer accepts any reply that contains the answer text. For `tangleclaw-hybrid`, `g001` was
clear luck in the #184 run, and `a030` and `g008` are doubtful. Other systems had some too, for example `a013` for
`bm25` and `sqlite-fts5`, and `a004` for `plain-rag`. These are examples, not a full count, so we
give no adjusted total.

## What was changed in the pages

The adapters and the scorer read one flat folder, but these docs use subfolders. `fetch.py` puts
all pages in one folder:

- A page name that is used once stays the same. A repeated name gets its folders in front, such as
  `Reference - Share`. That renamed 75 pages.
- 2,123 link targets now use the new names. 323 links that matched no page, or more than one, stay as they were.
- Links inside code are left alone, and nothing else in the text changes.

A link without a label shows its target, so its visible text can change too.

Windows was not tested. Files sort differently there, which can change a page's place in a tie.

## Files

```
bench/real_docs/
  source.json          repository, commit, folder, flattening rule, counts, tree hash
  manifest.sha256      one hash per flattened page
  questions.jsonl      the 90 questions with answers, support pages and evidence
  errata.json          the known mistakes in the answer key
  fetch.py             download, flatten and check the pages (into cache/, not committed)
  run.py               run one system -> results/<name>.json
  validate.py          check the results (--corpus DIR, --offline, --selftest, --reproduce)
  leaderboard.py       results/*.json -> LEADERBOARD.md
  real_docs_core.py    what the four scripts share
  results/             one JSON per system
  LEADERBOARD.md       generated from results/
  LICENSE.silverbullet the license of the SilverBullet docs
```

SilverBullet and its docs are MIT licensed, copyright 2022 Zef Hemel. The evidence sentences in
`questions.jsonl`, and the quotes in result files, are copied from those docs under that license:
[`LICENSE.silverbullet`](LICENSE.silverbullet).
