---
title: 'sqlite-graph-memory: Graph RAG over human-curated wikilinks for agent memory'
tags:
  - Python
  - retrieval-augmented generation
  - graph RAG
  - SQLite
  - personal knowledge management
authors:
  - name: Anton Dziatkovskii
    orcid: 0000-0001-7408-3054
    affiliation: 1
  - name: Vardhman Gupta
    orcid: 0009-0006-7261-9875
    affiliation: 2
  - name: Jason Vaughan
    orcid: 0009-0005-0467-6475
    affiliation: 3
affiliations:
  - name: Palo Alto AI Research Lab, Palo Alto, CA, USA
    index: 1
  - name: PicadoLabs
    index: 2
  - name: Visual Works, LLC (TangleClaw)
    index: 3
date: 22 December 2026
bibliography: paper.bib
---

# Summary

`sqlite-graph-memory` is a retrieval layer for AI agents that work over a linked
note corpus (an Obsidian or Logseq vault, or any folder of Markdown). It combines
dense vector retrieval (`multilingual-e5-base`, 1,200-character chunks, top 60), a
bounded one-hop expansion over the *human-curated wikilink graph* that such corpora
already contain, and optional cross-encoder reranking (`mmarco-mMiniLMv2`, off by default since 0.3.7). The index (a float32 NumPy matrix, a pickled chunk-metadata file and a JSON manifest for incremental re-indexing) lives in one directory and is served through the Model
Context Protocol (MCP) and a command-line interface; SQLite holds only telemetry: the per-turn ledger, the A/B log and optional evaluation results. Wikilinks are read from the
notes at query time and are not copied into a graph database, which avoids a
separately maintained edge copy; the index itself still needs a refresh after edits. A per-turn ledger, derived from the agent transcript by a Stop hook, records each
turn's ask, summary, tools and decision lines; a separate A/B log records, per query,
which notes graph expansion promoted.

# Statement of need

Retrieval-augmented generation over a personal corpus usually treats it as a bag of
documents and rediscovers relationships at query time with an embedding model. Yet users
of linked note-taking systems place `[[wikilinks]]` by hand, often over years, and each
link is a deliberate claim that two notes are related. The Graph RAG systems cited below
instead *infer* a graph with a language model; whether a graph that is *already given* by
the user earns its keep at retrieval time is a separate, measurable question and the one
this software is built to answer: **for which kinds of query does expanding retrieval along
a human-curated link graph beat dense retrieval alone, and when does it only add noise?**

Answering that needs software, not just a claim: it must consume the existing graph as it
is, run reproducibly on a private corpus, and expose its retrieval behaviour for
measurement rather than hide it behind an API. `sqlite-graph-memory` does this for
researchers who study retrieval over personal corpora and for practitioners who wire
long-term memory into coding agents. It (a) reads the human wikilink graph as it is, (b)
runs on a laptop against a private corpus (it sends none of your notes off the machine;
the embedding model is downloaded once from Hugging Face, the optional reranker only if enabled), and (c) ships a query-class-stratified
benchmark (`bench/`) and a paired A/B evaluation protocol (`eval/`) so the graph-expansion
question is tested on one's own data, not assumed.

# State of the field

The dominant Graph RAG recipes build the graph with a language model: GraphRAG
[@graphrag] extracts entities and community summaries, HippoRAG [@hipporag] builds
an open knowledge graph for associative retrieval, and Zep [@zep] maintains a
temporal knowledge graph for agent memory. Their extraction step costs tokens and can
invent edges.
We built a new tool because the design question differs: the graph is given, not
inferred, so the contribution is query-time use of an existing graph and the means
to measure whether it helps, not a better extractor.

# Software design

Three decisions shape the code. First, the wikilink walk is used only for candidate
generation: neighbours of the top 15 vector hits enter the pool, and
ranking stays with the dense similarity or, when enabled, the cross-encoder. With dense ordering, the default, a neighbour outside the top 60 cannot enter the
12 returned results, so the graph changes results only with reranking or PageRank fusion.
Second, storage is
plain: the index is one directory of files, SQLite holds the turn ledger and the A/B log
under a documented schema, plus optional evaluation results. Third, measurement is part of the
product: the software includes a paired evaluation protocol (`eval/`)
and a query-class-stratified benchmark with a public leaderboard (`bench/`). This article does not claim that graph expansion improves retrieval; it provides the means to test that on private data.
A query-side entity gate switches expansion off for short name or tool lookups, where
it added noise in pilot runs; a note's `superseded_by` link is still followed, so replaced facts
stay in the candidate pool. The test suite needs no model
download or network.

Retrieval parameters are testable via `eval/run_ablation.py`, which scores grids over expansion, neighbour seeds/cap, dense pool size, and the entity gate against one gold file using the production query pipeline. It runs one dense pass per question and slices the widest pool per cell, repeating only reranking. Defaults sweep one axis at a time against 1-hop; `--grid` runs multi-axis cells, and `--pool` overrides pool size without altering the default of 60. Alongside retrieval metrics, each cell reports `gate_rate`, `hop_applied_rate`, and `rank_churn` (top-12), separating "the graph did nothing" from "the graph reordered results without changing the answer."

# Research impact statement

The protocol and pilot telemetry are in a companion preprint
[@dziatkovskii2026graphrag], archived on Zenodo with a DOI. The repository is public since 3 July 2026 and
has tagged releases, a changelog, continuous integration on Python 3.9 to 3.13, and a
published PyPI package. Outside contributors have merged pull requests. Adoption beyond the authors is small: 21 stars and 19 forks on
GitHub (22 December 2026).

The repository also ships `bench/`, an open leaderboard (memory-bench v0.1, `bench/results/`: a
synthetic vault of 202 notes and 91 questions) in which memory systems are compared
on recall@5 and on abstaining when the answer is absent. CI-reproduced rows are rerun in
continuous integration, and two reference rows came from one of the co-authors. Its classes are fact (28 questions), bridge (15), paraphrase (10), paraphrase-bridge
(6), temporal (10) and two absent-answer classes (22). Recall measures retrieval
alone, as the share of a question's support notes found in the top 5 of the 69 answerable
questions; abstention is decided separately, by a different rule in each adapter (for
sqlite-graph-memory, a top reranker score below zero or no overlapping sentence). Table 1 compares version 0.3.0, reranker on, with a plain dense
baseline (same chunker and bi-encoder, no graph hop, no reranker) and with BM25.

| system | R@5 | bridge R@5 | paraphrase R@5 | abstains when absent | false abstain |
|---|---:|---:|---:|---:|---:|
| plain dense RAG | 0.93 | 0.87 | 1.00 | 0.18 | 0.20 |
| sqlite-graph-memory, vector only | 0.88 | 0.97 | 0.80 | 0.45 | 0.26 |
| sqlite-graph-memory, graph mode | 0.85 | 1.00 | 0.50 | 0.45 | 0.26 |
| BM25 | 0.77 | 1.00 | 0.00 | 0.36 | 0.04 |

Graph mode does not beat the dense baseline overall. Within the same reranked
pipeline, expansion moves bridge R@5 from 0.97 to 1.00 and paraphrase R@5 from 0.80
to 0.50 (ten questions). Plain dense retrieval shares the first stage and has no
reranker, so its 0.93 against 0.88 points at the reranker, though this is not a controlled
ablation. Retrieval can succeed while the answer is withheld: the reranker threshold
discards every paraphrase answer (false abstain 1.00 on that class). With so few
questions per class the numbers are directional, significance was not assessed, and they come from one
synthetic vault.

The leaderboard accepts adapters for external memory designs. One CI-reproduced reference row, `tangleclaw-style`, implements a standard-library pipeline modeled on TangleClaw's markdown continuity [@vaughan2026tangleclaw] (SQLite FTS5/BM25, 1-hop wikilinks, frontmatter `superseded_by` lineage). It matches BM25 on R@5 (0.77), resolves 10/10 superseded-decision questions (as plain BM25 also does on this vault), abstains on 10/10 absent-entity questions (BM25: 8/10), and scores 0.00 on paraphrase (lexical-only, no embedding model), demonstrating the single-adapter extension path for `bench/`.

# AI usage disclosure

Generative AI was used throughout: Claude Code (Anthropic; Opus 4.8, 5 and 5.5, Sonnet 5.5,
Fable 5, 5.1 and 5.2) and Codex CLI (OpenAI; GPT-6 and GPT-6.1) for code, refactoring, tests and
documentation, and Claude for drafting and copy-editing this paper; several reviews used panels of
other models (Grok, Gemini, DeepSeek, Kimi, Mistral, GLM), and one proofread of this paper
used GPT-6 and Gemini 4. The tool, and in most
cases the model, is recorded in an `Assisted-by` line of 112 of the 202 commits up to release 0.3.12. The first author set the problem, the design
decisions above and the evaluation protocol. The human authors reviewed, edited and
validated the AI-assisted code and text, including the co-authors' AI-assisted pull
requests, which were developed under human design and review. Correctness was checked by
the test suite and, for part of the first author's changes, by review from a second model family.

# Acknowledgements

We thank the contributors whose pull requests were merged: muhammadfahrulazwar, Beehtrix,
maoji-y, Vamsi-2581, sharmao07, ShahadatTest and bfs2021 (bug fixes); BiswasNehaa (a
command-line flag); HeaTTap and Khushbu677 (tests); and Deva4287, dbdefault and
NipunaRanasinghe (documentation). No external funding.

# References
