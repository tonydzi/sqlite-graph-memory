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

`fetch.py` stops if a single page differs from `manifest.sha256`. The pages are not stored in
this repository.

`validate.py --offline` works without the pages. It rechecks answers, refusals, recall and the
leaderboard, but it cannot check quotes, and it says so.

## Results

<!-- STAGE 2B: replace this paragraph with the Linux CPU run: versions, time per system, and how many replies differ from the earlier Mac run. -->
**Pending.** The table in #184 came from a Mac, with `tangleclaw-hybrid` on the GPU and the other
systems on the CPU. The result files for this folder will come from a Linux CPU run with the
versions pinned in `bench/requirements.txt`.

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
  validate.py          check the results (--corpus DIR, --offline or --selftest)
  leaderboard.py       results/*.json -> LEADERBOARD.md
  real_docs_core.py    what the four scripts share
  LICENSE.silverbullet the license of the SilverBullet docs
```

SilverBullet and its docs are MIT licensed, copyright 2022 Zef Hemel. The evidence sentences in
`questions.jsonl`, and the quotes in result files, are copied from those docs under that license:
[`LICENSE.silverbullet`](LICENSE.silverbullet).
