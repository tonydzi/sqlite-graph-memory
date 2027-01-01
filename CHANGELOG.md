# Changelog

What shipped, in plain words. Entries below v0.1.3 were written on 2026-09-05 from the tags and
release notes that already existed — the file itself did not exist until then, so those three are
recorded after the fact rather than backdated to look contemporaneous.

## v0.3.13 - unreleased

**Relative note paths no longer lose the graph hop.** `sgm-index` stores resolved paths and `sgm-ask` says on stderr when stored notes cannot be read. Thanks @shanatheundead1127-cloud (#187, for #104). Thanks also @zok213, whose #188 fixed the same path bug in parallel, with its own cross-directory tests for the graph hop and `--full-text`.

**`sgm-who --json` prints the candidates when a name fits several notes.** Thanks @Vignex-tech (#196, for #195).

**`sgm-who` names the other notes that use the selected filename as an alias.** Thanks @4onv (#199).

**`sgm-ab open` lists runs that have no named note yet.** Thanks @sarthakshetty94 (#200).

**`sgm-ab used` warns on stderr when the run is left out of the report.** Thanks @chiragdhunna (#202).

**`sgm-who` reads quoted, listed, bold and inline Markdown relations.** Thanks @chiragdhunna (#203).

**The saved lexical table is reused on Windows network paths.** Thanks @chiragdhunna (#189).

**New `sgm-who`: people and companies with dates.** `sgm-who <notes_dir> "<name>" [--as-of YYYY-MM-DD]` reads relations such as `works_at:: [[Harbor Lamps]] (valid_from 2025-07-01)` from the text or the frontmatter and sorts them into true on that day, ended, not started, and cannot say. A date that is missing, misspelled, given twice or written behind the bracket is reported and never counted as current. A note that cannot be read is named and the exit code is 2. Reads only; no index, no model. See `docs/people-and-companies.md`.

**`sgm-ask --ab --journal` and `sgm-ab`: which of the two searches had the note you needed.** Opt-in (`--journal` or `SGM_AB_JOURNAL=1`): both lists of an A/B run go into two new tables of `TURNSTATE_DB`, you name the note that answered, and `sgm-ab report` counts. Stores questions, paths and titles, no note text. Tables `turns` and `ab_recall`, and the output without the flag, are unchanged. See `docs/ab-journal.md`.

**Recall no longer follows a blank `superseded_by` into the next frontmatter line.** Thanks @ByteClub404 (#186): an empty `superseded_by:` stays empty on LF and CRLF notes, so a neighbouring `related:` or `title:` line is not read as the replacement note.

**Index checks reach recall, and index files are staged before the old index is replaced.** Thanks @shi1720 (#174, #175): recall answers now carry the index row-check warnings, and the new index files are written aside first so a failed run leaves the previous index in place.

**The offline test suite now runs on Windows with Python 3.12.** Thanks @chaster987 (#182) for adding a Windows job that reports failures without blocking merges while the issues tracked in #164 are fixed.

**Bench: `tangleclaw-style` v2 exercises its 1-hop wikilink step and tightens its entity and lineage checks.** Thanks @Jason-Vaughan (#177): replaces the v1 triple-ranker RRF fusion with a single Okapi BM25 ranker (`ranker="fts5"` remains available as an alternative), admits zero-overlap 1-hop outgoing wikilink neighbours via `own + 0.5 * seed` (excluding `superseded_by` targets from hop edges), upgrades the entity abstention gate to whole-word/phrase boundary matching, and drops superseded notes from the present-tense answer-extraction pool. Overall R@5 rises from 0.768 to 0.804 (paraphrase R@5 from 0.00 to 0.20) with `bench/validate.py --reproduce tangleclaw-style --tolerance 0` passing at 0.0000 drift.

**Bench: new `tangleclaw-hybrid` row, which reads one link further and can refuse when the notes do not say.** Thanks @Jason-Vaughan (#183): three local open-weights models and no LLM. e5 finds notes and passes their score along wikilinks, a cross-encoder ranks one-sentence and one-link paths, and a SQuAD 2.0 reader accepts a path or refuses. Answers are quoted word for word, and a linked answer also cites the sentence with the link. On the committed vault: R@5 1.000, answer 0.957, abstains when absent 1.000, false abstain 0.015, with `bench/validate.py --reproduce tangleclaw-hybrid --tolerance 0` at 0.0000 drift. It is slow (about 6 minutes for the 91 questions on a 4-vCPU GitHub runner, 3.1 GiB of memory), and it is weaker on reworded questions: 0.93 of answers are right as written on 20 unseen generated vaults, 0.43 to 0.79 across six rewordings. On real documentation (301 SilverBullet pages, 90 questions written by AI) it got 32 of 60 answers right, against 11 for `tangleclaw-style` and at most 16 for five other systems on this board, and refused 22 of 30 questions the pages do not answer, short of the 26 we required. It also tends to give a wrong answer instead of refusing when the missing fact is one step away from the question. The row is self-reported until a maintainer adds it to `bench/ci_reproduced.txt`.

**Bench: an opt-in track on real documentation.** Thanks @Jason-Vaughan (#204): `bench/real_docs/` runs the same adapters and scorer on 301 public SilverBullet pages, fetched at a pinned commit and checked page by page, with 90 questions (from #184). Every system gets fewer answers right than on the synthetic vault: `tangleclaw-hybrid` gets 32 of 60 answers right and refuses 22 of 30 questions scored as unanswerable, and the two `sqlite-graph-memory` rows refuse all 30 but also 38 of the 60 answerable ones. AI wrote all the questions, two answers in the key are known to be wrong, and the questions are public, so this is a diagnostic and not a blind test. The synthetic vault stays the main gate, and CI does not rerun this track.

**Bench: CI now reruns `tangleclaw-hybrid`, in its own job.** Thanks @Jason-Vaughan (#210): `bench-hybrid.yml` reruns the row with `--tolerance 0`, and only when one of its inputs changes (adapter, result, vault, questions, scorer, runner, pinned requirements, `index_notes.py` or the CI list). It is not part of the `reproduce` job. On eight GitHub runners with four CPU models it took 6 to 13 minutes, and none of the 91 replies changed. Systems marked `needs: own-job` in `bench/ci_reproduced.txt` are left out of that job, and a test checks that each one has a workflow that reruns it. The row's label changes from self-reported to CI-reproduced; none of its numbers change.

**`sgm-ask --ask --full-text` shows the whole passage that matched.** Opt-in (`--full-text` or `SGM_FULL_TEXT=1`): the bundle used to stop at the first 600 characters of a 1200-character chunk. On 40 invented reports with the answer in the second half, the answer was in the bundle 0 times out of 40 before and 40 times with the flag. With `--rerank` the reranker reads the whole chunk too: right note first for 47 of 69 questions against 38 (bench notes joined by four), and 54 with no reranker at all. `eval/run_eval.py --rerank --full-text` scores it on your notes. Default output is unchanged. See `docs/full-text.md`.

**New `sgm-vectors`: the index as one SQLite file, without a pickle.** Opt-in. `sgm-vectors --to-sqlite --apply` copies the vectors and descriptions into `_brain_vec.sqlite`, checks the copy byte for byte and leaves the old files alone; from then on `sgm-index`, `sgm-ask`, the MCP server and `sgm-doctor` use it. Search results are the same bytes. Opening a pickle can run code, so this is the format for an index that travels between people or machines. Not a speed-up. See `docs/sqlite-vectors.md`.

**The SQLite vector store tests now work with Windows filenames and timestamp resolution.** Thanks @chaster987 (#198) for exercising the console encoding check with a valid folder name and making the reindex test independent of write timing.

**An index whose files come from two different runs is refused.** When `_brain_e5.npy` and `_brain_e5_meta.pkl` had the same length but did not belong together, recall printed the wrong note names with normal scores. `sgm-index` now stores checksums of the row order and the vectors in the manifest; `sgm-ask` exits 1 with the reason, `sgm-doctor` fails, and the next `sgm-index` rebuilds. Existing indexes keep working and are sealed on the next run. See `docs/row-check.md`.

**New `sgm-intents`: search what was asked for and whether it got done.** It turns the result of [Intent Aligner](https://github.com/spikezz/intent-aligner), built by @spikezz, into linked notes, one per intent, with a status. The extraction is entirely their work. Intent Aligner is AGPL-3.0, so it stays a separate program that you install and run yourself; this package only reads the YAML it writes. Needs the new `[intents]` extra (PyYAML). See [docs/intent-notes.md](docs/intent-notes.md).

**Bench: the `second-brain` row now runs v0.4.0 with questions as written.** @stancsz fixed the FTS5 syntax error on natural questions upstream in v0.3.1 (stancsz/second-brain#27), so the adapter no longer quotes and OR-joins the words. Every metric in the row is unchanged.

**`sgm-ask --lex` finds exact codes and rare names.** Opt-in (`--lex` or `SGM_LEX=1`): a BM25 ranking over SQLite FTS5, limited to words found in at most 3 notes, is merged with the normal list by rank. On an invented vault of 40 look-alike incident notes the note with the asked error code came first 40 times out of 40, against 19, 16 and 4 for three wordings without it (`python eval/exact_words_demo.py`). On the 202-note bench vault (250 questions, same gold set as below) title nDCG@12 goes from 0.943 to 1.000 and bridge from 0.311 to 0.303. The lane builds `_brain_lex.sqlite` in the index folder on first use. Default recall is unchanged. See `docs/exact-words.md`.

**Exact-word search retries a note that was temporarily a directory.** Thanks @chaster987 (#197) for fixing a Windows case where matches past the first 600 characters stayed hidden even after the file was restored.

**`sgm-ask --current` puts the replacement above the note it replaced.** Opt-in (`--current` or `SGM_CURRENT=1`): recall reads `superseded_by`, `valid_to` and `status: superseded` from the frontmatter, places the open replacement directly above a closed note and labels the closed one. On the bench vault temporal nDCG@12 goes from 0.668 to 1.000 (10 questions, so a smoke test) and title from 0.943 to 0.930, because a closed note asked for by its own name now comes second. Notes are never written. Default recall is unchanged. See `docs/closed-notes.md`.

**`eval/run_eval.py --lex --current`** scores each of the two on its own next to `vector` and `graph`.

**`sgm-doctor` checks the notes in the index, not only the install.** Thanks @blazze-dev (#159, closes #146): it now reports notes edited after they were indexed (exit code 3), `[[folder/note]]` links to a note that is not there (4), a turn-state `-wal` file over 200 MB (5) and chunks of deleted notes (6), each with the command that fixes it. A broken install or index still exits 1. `--strict` makes all four exit 1, and `--json` prints the counts under `checks`.

**A linked note can reach the top 12 without `--rerank`.** Thanks @patro-amit (#144, closes #132): since 0.3.7 results are ordered by dense similarity, and a note added by the graph hop always scored below the whole 60-note pool, so it could never be shown. A hop note now scores `max(own, 0.5 * best linking note + 0.5 * own)`. On the 202-note bench vault (250 questions from `python eval/build_gold.py bench/vault --n-per-class 60 --seed 42`, scored by `eval/run_ablation.py`) Recall@12 for questions answered by a linked note goes from 0.181 to 0.425 and overall from 0.804 to 0.862; title, heading, body and temporal scores do not move. The order with `--rerank` is unchanged.

**`sgm-ask --rerank` no longer starts a 0.5 GB download without a word.** With `[lite]`, the first `--rerank` recall fetched the reranker inside the call and said nothing about it. Now `sgm-index --rerank <notes_dir>` downloads it ahead of time; a first recall without it prints one line on stderr (what is being downloaded, about 0.5 GB, and that command); and with `HF_HUB_OFFLINE=1` the recall stops with one plain line instead of a traceback. Once the model is cached nothing is printed.

**`[lite]` works with `tokenizers` 1.x.** The extra no longer caps `tokenizers` below 1.0. The ONNX backend now calls whichever API the installed release has: `enable_truncation` / `enable_padding` on 0.x, `Truncation` / `Padding` plus `compile()` on 1.x. Both give the same token ids, attention masks and type ids for the two models we use (compared on 0.23.3 and 1.0.0). `tokenizers` 1.0 needs Python 3.11 or newer, so Python 3.9 and 3.10 keep installing 0.x.

**Windows: the graph hop picks the exact vault-relative wikilink again.** Thanks @chaster987 (#181): the vault root is normalised to forward slashes before the exact-path check, so `[[sub/c]]` no longer lands on `other/sub/c.md`. This closes the known Windows failure from #126 and the README no longer lists it.

## v0.3.12 - 2026-12-21

**Fresh `[lite]` installs work again.** `tokenizers` 1.0.0 (2026-12-15) removed calls we use, so a new `[lite]` install crashed in `sgm-index` with `AttributeError: ... 'enable_truncation'`. The extra now requires `tokenizers<1`, and CI now runs our tokenizer code from the installed wheel against the release pip resolves. On v0.3.11 the workaround is `pip install "tokenizers<1"`, or `--with "tokenizers<1"` for `uvx`.

**Descriptions no longer say the index is SQLite.** The search index is a NumPy `.npy` matrix, a pickle and a JSON manifest; SQLite holds only the per-turn ledger, the A/B log and optional eval results. The package, MCP registry, Gemini and marketplace descriptions, the README and the docs now say so. No change to indexing or recall.

**`sgm-index` no longer downloads a reranker you have not turned on.** With `[lite]`, the first run fetched the cross-encoder (about 0.5 GB) even though the rerank has been off by default since 0.3.7. It now fetches only the embedding model, about 1.1 GB instead of 1.6 GB. With `SGM_RERANK=1` set, `sgm-index` still downloads the reranker ahead of time; otherwise the first `--rerank` recall does.


## v0.3.11 - 2026-12-12

**A note that fails to read once is no longer dropped from the index.** If a file cannot be read during an incremental run (a sync in progress, a lock), `sgm-index` keeps its previous rows until the next run instead of removing the note from search.
**README opens with what it does for you.** The first screen is now one plain sentence, five things you can do, a 15-second recording of a real question and the note that answers it (`docs/quick.gif`, rendered by `docs/quick.sh`), the one-line install and the names of the fourteen outside contributors. The comparison with neighbouring projects moved below it unchanged. Recording the clip showed that the "Three commands" example no longer printed the output shown under it: the rerank has been off by default since 0.3.7, and without it the graph list equals the vector list for that question. The command now passes `--rerank` and says why.

**CLI help and version no longer start work.** Thanks @muhammadfahrulazwar (#141, closes #133): `sgm-index --help`, `sgm-ask --help` and `sgm-doctor --help` print usage and exit before any indexing, recall or diagnostics; `sgm-index --version` prints the installed version; `sgm-ask` rejects an unknown long option with exit code 2 instead of embedding it as the query, and treats everything after `--` as literal query text.

## v0.3.10 - 2026-12-05

**Benchmark adapters close before the workspace is removed.** Thanks @maoji-y (#138, closes #125): the optional adapter teardown now runs before the temporary directory is deleted, so an open `tangleclaw.db` no longer fails the run with `WinError 32` on Windows or masks the real benchmark error.

**Paper co-authors.** @Kaap10 (Vardhman Gupta) and @Jason-Vaughan (Jason Vaughan) are now listed in `paper/paper.md` and `CITATION.cff` (#139).

**`sgm-index` no longer wipes a good index.** Thanks @Beehtrix (#134, closes #130): a missing notes folder now exits 1 before `BRAIN_INDEX_DIR` is touched, a run that finds zero chunks keeps an existing non-empty index and exits non-zero, no `(0, 0)` array is written, and `sgm-doctor` reports a zero-row index as `[FAIL]`.

**Docs: README badge for the Awesome AI Agents listing.** Thanks @NipunaRanasinghe (#127): the README now carries an "Emerging in Awesome AI Agents" badge that links to the project's entry in the emerging list, the same entry that was added in NipunaRanasinghe/awesome-ai-agents#278.

**Research-use issue form.** The "do not list" answer no longer promises privacy: a GitHub issue is public either way.

This is library version 0.3.10. The older "Plugin 0.3.10" entry below numbered only the plugin package, while the library was still 0.3.9.

## Plugin 0.3.10 - 2026-11-16

The directory rejected the previous package because an unverified organization cannot ship a local MCP server or executable files. `plugin/` now contains only a recall workflow skill, JSON metadata and an icon. It does not install or start a server. A separately configured `memory_recall` tool and prebuilt index are required; without that tool the skill explains the prerequisite and stops. The old launcher and lockfile remain outside the directory package in `examples/locked-mcp/`. Library version unchanged.

## v0.3.9 - 2026-11-14

<!-- edited after release: the GitHub account bfs2021 no longer exists, so the handle is kept as plain text instead of a dead mention -->

<!-- edited after release: the plugin paragraph described packaging that plugin 0.3.10 replaced; rewritten to point readers at the current package -->

**Historical plugin packaging, superseded by plugin 0.3.10 above.** The original plugin registered a local stdio server and used a locked Python launcher. Its earlier connection checks applied to that package, not to the current instructions-only directory plugin. The launcher and its lockfile are now preserved in `examples/locked-mcp/` for separate manual configuration.

**`sgm-doctor`: four edge-case fixes from review.** Thanks @Kaap10 (#110): imports `brain_ask` lazily so a missing or broken NumPy prints a plain-words `[FAIL]` instead of an unhandled traceback; marks missing transitive dependencies of `sentence-transformers` as `[FAIL]` rather than a missing extra warning; isolates custom `HF_HUB_CACHE` / `HF_HOME` directories without mixing in default caches and respects `XDG_CACHE_HOME`; and validates index `.npy` array shape against metadata chunks so truncated or 0-byte index files report `[FAIL]` (closes #107).

**Credits that predate the credit gate.** `scripts/credit_gate.py` checks merges since 2026-10-19, so two earlier outside contributions were never named here: @HeaTTap wrote the first tests for `looks_like_entity()` and `_links_in()` (#6, shipped in bench-v0.1), and @Deva4287 corrected the README test status (#7, same release). Recorded now so the changelog names every outside author.

**Recall: the PPR lane resolves `[[folder/note]]` and `[[note.md]]` links.** `ppr.build()` now normalises a wikilink target the way the 1-hop lane does, so `SGM_PPR=1` and the graph hop count the same edges instead of the PageRank lane silently dropping folder-qualified and `.md` targets. Thanks to bfs2021 (#108), who picked up #103.

**Docs: the Stop-hook ledger is telemetry, not a recall input.** `README.md` and `FOR-ROBOTS.md` now say where the per-turn ledger is introduced that recall never reads it, so past turns do not change what `brain_ask.py` or the MCP server return, and the crash-safety note no longer implies the Stop-hook sits on the recall path. Thanks @dbdefault (#112), who picked up #105.

## v0.3.8 - 2026-11-10

Five of the six entries below came from one outside contributor in one week. Thank you, @Jason-Vaughan.

**Bench: `mempalace` row.** MemPalace 3.11.0 with its defaults (`miner.mine()` projects mode, ChromaDB default embedder, `search_memories(n_results=20)`, no LLM) under the shared extractive answer floor. R@5 0.82, answer 0.42; it never abstains on the 22 questions with no answer in the vault (0.00). Self-reported for now: the adapter needs no API key, so it can join the CI reproduce job.

**Bench: `plain-rag` reference row.** Dense cosine-only baseline (`multilingual-e5-base` over 1200-char chunks, `topk=60`, no graph hop and no cross-encoder reranker) reproduced in CI, isolating what reranking and wikilink expansion change on `memory-bench`. Thanks @Jason-Vaughan (#91), who picked up #21.

**Recall: `superseded_by` links still resolve when the entity gate fires.** A short entity-shaped query (like a project title) that hits an outdated note now still follows its frontmatter `superseded_by` target in `expand_1hop` while keeping general wikilink expansion gated off. Thanks @Jason-Vaughan (#94), who picked up #93.

**`sgm-ask` and `eval/run_ablation.py`: `--pool` override for the dense candidate pool.** `--pool N` (or `BRAIN_TOPK_RETRIEVE=N`) overrides `TOPK_RETRIEVE` without changing the 60-note default, and `DEFAULT_GRID` adds `topk-15` so pool-size sweeps can be compared across vaults. Thanks @Jason-Vaughan (#97), who picked up #92.

**`eval/run_ablation.py`: gate, neighbour-admission and rank-churn columns.** Each ablation cell now reports `gate_rate`, `hop_applied_rate` and `rank_churn` alongside the retrieval metrics, separating queries where the entity gate suppressed the hop from queries where neighbours entered and reordered the top-12 without moving single-note gold at rank 1. Thanks @Jason-Vaughan (#95), who picked up #93.

**`eval/build_gold.py`: short `heading` question class.** Adds a fifth class built from short markdown headings (`<= 5` words) so `looks_like_entity` is exercised on short heading queries in `run_eval.py` and `run_ablation.py`. Because `rnd.shuffle(notes)` runs once before the class pools are sliced, the four existing classes pick the exact same questions for a given seed and older gold sets and published numbers still reproduce (only `heading` is new); on a vault with no qualifying short headings, `heading` is simply empty (0 questions, omitted from the printed class counts and eval tables, no crash). Thanks @Jason-Vaughan (#96), who picked up #93.

## v0.3.7 - 2026-11-05

**Recall: the cross-encoder rerank is off by default.** `sgm-ask`, the MCP tool and `eval/run_eval.py` now order candidates by dense e5 similarity; `--rerank` or `SGM_RERANK=1` brings the cross-encoder back. Measured before the change: on our 184-question gold set the reranker cut body nDCG@12 from 0.815 to 0.640, and on DolphinBench data (Riley, 50 tests, 1000 sessions) Recall@5 fell from 0.61 to 0.48; it still helped short title-style queries. Dense recall is also faster on CPU (about 0.04 s against 2.8 s per query on that slice). `rerank_candidates()` takes `sims=` and keeps dense order when no cross-encoder is passed.

**`uvx` install lines work on a newer default Python.** On an Intel Mac whose `uv` defaults to Python
3.14, `uvx --from 'sqlite-graph-memory[lite]' ...` fell back to release 0.3.5, which has no `[lite]`, and
`sgm-index` stopped with a hint to install `[embeddings]`. Apple Silicon below macOS 14 resolves the same
way. The `uvx` lines in the docs now pin `--python 3.12`; `server.json` does too, and that reaches the MCP
Registry with this release.

**Shorter demo gif.** It now shows the top 5 of each list, so the graph hit fits on one screen.

**`sgm-index`: a rerun re-embeds only what changed.** A manifest keyed on the content hash and the index settings lets `sgm-index` skip untouched notes; size and mtime are the fast path, the hash decides the changed set, and a corrupt manifest falls back to a full build. The default encoder still comes from `load_encoder()`, so `[lite]` installs keep working without torch. Thanks @Jason-Vaughan (#85), who picked up #17.

**Recall: folder-style wikilinks resolve in the graph hop.** `[[folder/note]]` links now reach their note in `expand_1hop` the same way `sgm-stats` counts them, preferring the exact vault-relative path; the vault root is computed once per index, not per link. Thanks @Jason-Vaughan (#84), who picked up #71.

**Bench: `tangleclaw-style` reference row.** A stdlib-only pipeline (BM25 + FTS5 + 1-hop wikilinks + `superseded_by` lineage) in the style of TangleClaw's markdown continuity, reproduced in CI. Same R@5 as bm25; its gain is on superseded decisions and abstention, with no domain words in the abstention gate. Thanks @Jason-Vaughan (#87), who picked up #21.

**`eval/run_ablation.py`: one run sweeps the retrieval knobs.** Scores a grid of cells (`hops`, `ghops`, `gmax`, `topk`, entity gate) on one gold file, reusing the same pipeline functions as `sgm-ask` and the metrics from `run_eval.py`; the dense pass runs once per question and each cell slices the widest pool, so only the rerank repeats. The default grid changes one axis at a time against `1-hop`; `--grid` takes multi-axis cells. Thanks @Jason-Vaughan (#86), who picked up #19.

**Light backend: a fallback to torch is no longer silent.** When the ONNX models fail to load and recall falls back to torch, the answer now starts with a `NOTE:` line naming the reason and pointing at `sgm-doctor`. Through MCP the agent sees only the answer, so the stderr line alone hid the slow path (#89).

**Docs: install commands use `[lite]`.** Now that v0.3.6 is on PyPI with the `[lite]` extra, README, llms.txt and the example MCP config install the torch-free stack; `[embeddings]` stays documented for a GPU.

## v0.3.6 - 2026-11-03

<!-- edited after release: the GitHub account bfs2021 no longer exists, so the handle is kept as plain text instead of a dead mention -->

**Light backend: recall without torch.** New extra `[lite]` runs the same two models (multilingual-e5-base and the mMiniLMv2 reranker) on ONNX Runtime from their official ONNX exports: 155 MB installed instead of ~2 GB, and on the hub one MCP recall took 7.0 s instead of 33.8 s through torch, with the same hits and scores (embeddings agree to 3e-7). It is picked automatically when installed; `SGM_BACKEND=torch|onnx` forces either, and an index built by one backend works with the other. `pick_device()` no longer imports torch on this path: on a Windows CPU laptop that import alone took 44 s and pushed the first MCP call past the client's tool timeout (2026-11-01). Models stay in the persistent Hugging Face cache (`SGM_MODEL_CACHE` overrides), and `sgm-index` fetches the reranker too, so the first recall is not also a download. `sgm-doctor` reports the light backend. Install commands in README keep `[embeddings]` until `[lite]` is on PyPI.

**`sgm-turnstate-show`: a corrupt ledger gets one line, not a traceback.** When `TURNSTATE_DB` is not a SQLite file the command now prints `not a database: <path>` on stderr and exits 1, leaving the file untouched; a missing ledger keeps its friendly line. Thanks @ShahadatTest (#77), who picked up #74.

**`sgm-stats`: a wikilink inside inline code is no longer a graph edge.** `_links_in` already ignored fenced blocks; it now ignores inline code spans too, so an example like `` `[[x]]` `` stops inflating the link counts. Thanks to bfs2021 (#78), who picked up #72.

**`sgm-stats --json` on an empty folder prints JSON.** A cron script that parses the output now gets an object with `verdict: fail`, `exit_code: 2` and an `error` field instead of plain text; the exit code stays 2 and plain mode is unchanged. Thanks @sharmao07 (#79), who picked up #73.

**`--version` on `sgm-stats` and `sgm-ask`.** Both print the package version and exit 0; `sgm-ask` answers before it touches a model or an index. Thanks @BiswasNehaa (#81), who picked up #75.

## v0.3.5 - 2026-11-01

**Release fix.** v0.3.4 was tagged but never reached PyPI: the release commit changed only this file, and the publish job stopped on its version check (pyproject, `__init__`, server.json still said 0.3.3). v0.3.5 is the first PyPI build with everything listed under v0.3.4 plus the entries below, with the version set in all four places.

**MCP: recall no longer dies on the first cold call.** The default deadline is now 180 seconds (was a fixed 60): on a clean Windows install one CLI recall took 89 s, so the first MCP call timed out. `BRAIN_RECALL_TIMEOUT` overrides it; valid values are integer seconds from 1 to 600. Invalid values return a visible configuration error without starting recall. Timeout errors name the actual configured deadline. Reproduced during a clean Windows installation: CLI recall succeeded while the MCP child hit the previous fixed 60-second deadline.

**Tests: tilde expansion isolated on Windows.** The test sets the Windows home directory as well as the Unix home directory. It now checks the temporary profile on Windows instead of writing a marker into the real user's profile.

**Docs: preserve an existing agent setup.** README links to the existing-setup guide in second-brain-starter-kit, covering per-client memory installation and fresh-chat acceptance without replacing the owner's rules.

**`sgm-doctor`: one command that checks a fresh install in plain words.** Python, SQLite, numpy,
torch and sentence-transformers, the two models in the local cache, and your index, each with an
ok/warn/fail verdict and the fix printed next to it; exit 1 when anything fails. On an Intel Mac
with NumPy 2 it names the pairing that crashes indexing instead of a bare import error.

## v0.3.4 - 2026-10-31

**Credit, written down at last.** Four outside pull requests merged since 19.10 and none was named
here. Thanks to [@Kaap10](https://github.com/Kaap10): the MCP server now answers non-object JSON
payloads with `-32600 Invalid Request` instead of failing (#32, closes #22), and finds its
`brain_ask` sibling and passes a non-zero exit through in test mode (#33, closes #24). Thanks to
[@Vamsi-2581](https://github.com/Vamsi-2581): a missing embedding index is now reported as an error
instead of passing silently (#35). Thanks to [@Khushbu677](https://github.com/Khushbu677): tests for
the turnstate hook's ledger writes (#57). From now on `scripts/credit_gate.py` runs in CI and goes red
when a merged outside PR has no line here, or when a `@handle` here does not exist; the rules are in
[CONTRIBUTING.md](CONTRIBUTING.md).

**Also in this release.** Benchmark adapters for four external memory systems (fidelis, mem0 local, second-brain, SQLite FTS5) with CI reruns pinned to one Ollama build and one CPU kernel, and CI guards that freeze released CHANGELOG sections and fail on unreadable tags, pre-release tags and duplicate headers.

## v0.3.3 — 2026-10-26

**Hidden note files are skipped like hidden folders.** A note whose filename starts with a
dot, such as `.ideas.md` or `.draft.md`, used to be indexed when it sat in the vault root or a
visible folder, while the same file inside `.drafts/` was skipped. Now both are skipped, so
after re-indexing those notes stop showing up in answers. `BRAIN_INDEX_HIDDEN=1` brings back
the old behaviour and indexes hidden files and folders alike. `eval/build_gold.py` now walks the
vault with the indexer's own filter, so it follows the same rule and the same variable instead
of keeping its own copy (issue #25).

**The MCP server works from a source checkout and finds your index where you launch it**
(issue #24, reported by @Kaap10). `sgm-mcp` used to run the recall child with its working
directory set to the package folder, so a relative `BRAIN_INDEX_DIR=index` resolved inside
site-packages and your own index was never found; from a plain clone without `pip install -e`,
`python src/sqlite_graph_memory/mcp_server.py --test` failed with ModuleNotFoundError. Recall now
runs in the server's own working directory, and CI reproduces the user's launch: installed wheel,
relative index, started from another directory.

**A three-question feedback form.** "What were you trying to do, what broke, which machine": an
issue template, a README section, and a link printed next to the missing-index error, because
this project collects no telemetry and that form is how we learn what is missing.

## v0.3.2 — 2026-10-24

**The PageRank lane the README credits is now in the package** (#51). `ppr.py` runs
personalized PageRank over the `[[wikilink]]` graph, seeded by the dense hits, and fuses it with
the reranker by RRF while the reranker's top 5 stay where they are. Off by default (`SGM_PPR=1`
or `sgm-ask --ppr`); `eval/run_eval.py --ppr` scores it as its own mode. Any failure returns the
reranker's order. `tests/test_ppr.py` builds a hub note that pushes the reranker's rank-1 hit to
position 11 when the guard is removed, and goes red if it is.

**`sgm-stats <notes_dir>`: four health numbers for the link graph.** Orphan rate, links per
page, share of pages in the main connected component, and share of concept pages whose
`updated` date is older than 90 days, each with an ok/warn/fail verdict and a `--threshold-*`
flag. Exit code 0/1/2 for cron. Reuses the indexer's note filter and the recall wikilink parser,
so it measures the graph recall walks. On `bench/vault`: 26.2% orphans (fail), 4.65 links per
page, 100% in one component. `tests/test_vault_stats.py` crosses every threshold on a synthetic
vault and goes red when inbound links stop being counted.

**A spec you can paste.** `BITEMPORAL.md` turns the close-don't-delete rule from
`docs/bitemporal.md` into a block for any agent's `CLAUDE.md` or `AGENTS.md`: three fields
(`valid_from`, `valid_to`, `superseded_by`), five rules, and a one-line attribution as the
whole licence.

**`llms.txt` for agents that read before they install.** One page: what this is, the three
commands, MCP config for JSON clients, Claude Code and Codex, the bench numbers as they stand
on the leaderboard, the eval commands, every environment variable.

**The README says what it is for in its first line**: persistent memory for Claude Code,
Cursor and Codex over your own markdown notes.

**One star request, earned and once.** After a successful `sgm-ask --ab` in a terminal, one
stderr line asks for a GitHub star. It is printed once per machine (a marker file in
`~/.config/sqlite-graph-memory`, or `SGM_CONFIG_DIR`, created exclusively so two first runs
at once still print one line), never under `CI`, never when stdout or stderr is piped, never
when `BRAIN_AB_JSON` is set, and never with `SGM_NO_STAR_PROMPT=1`. If the line cannot be
written, the marker is removed so the next run asks again. `tests/test_star_prompt.py` covers
each guard and the call from `main()`, and goes red when any of them is removed.

## v0.3.1 — 2026-10-19

**Credit where it is due.** The MCP server that ships as `sgm-mcp` was written by Vardhman Gupta
([@Kaap10](https://github.com/Kaap10)) in PR #8: the server, its tests and its docs. His
follow-up fixes are the shared answer-file race (commit 3ce7061), the stdout fallback (PR #10)
and the swallowed read errors (PR #14).
He is now listed in the `authors` field of `pyproject.toml`, which is the attribution he asked for.

**Indexing works on Intel Macs again.** A fresh `pip install 'sqlite-graph-memory[embeddings]'`
on an x86_64 Mac with Python 3.12 crashed `sgm-index` with `NameError: name 'nn' is not
defined`. Torch stops at 2.2 there, transformers 5.x needs 2.6 and quietly disables torch,
and sentence-transformers 6.x requires transformers 5.x. The embeddings extra now caps
transformers below 4.50 and sentence-transformers below 5 on that one platform. Measured
both ways on the same machine: 0.3.0 from PyPI crashes, this build indexes the 202-note
bench vault cleanly (204 chunks).

**Listed in the official MCP Registry.** `server.json` describes the server as
`io.github.tonydzi/sqlite-graph-memory`, the README carries the `mcp-name` line the registry
checks, and the publish workflow lists the release after PyPI has it. The package also
installs the MCP server under its own name, `sqlite-graph-memory`, so registry clients can
start it with `uvx`.

**The README opens with three commands and their real output** on the bench vault, including
the honest caveat that vector-only ranks ahead of graph mode on that vault overall.

## bench-v0.1 — 2026-10-09

**A benchmark other people can run.** Until now every retrieval number in this repo came from
one private vault, so nobody could check them. `bench/` ships a generated 202-note vault about a
fictional lab, 91 questions in seven classes (22 of them have no answer in the vault), and a
leaderboard. `python bench/run.py --system bm25` runs end to end with nothing installed.

**You submit outputs, not numbers.** Each result file carries every per-question output, and
`bench/validate.py` recomputes every metric with the same scorer. CI rejects any file whose
claimed numbers do not follow from its own outputs, and a self-test forges a real result thirteen
ways on every push to prove the gate still catches it.

**The baseline is honest about itself.** sqlite-graph-memory retrieves both the old and the new
decision on "current deadline" questions and quotes the old one 6 times out of 6. It also
abstains on every paraphrased question, and it answers 55% of questions whose fact is missing.
On this vault, vector-only ranks ahead of graph mode. All of it is written out in
`bench/README.md`. Closes #16.

## v0.3.0 — 2026-10-07

*Release record, added 2026-10-16: the package went to PyPI on 2026-10-15 and this GitHub release object was cut a day later, so the tag points at a commit slightly after the upload (it adds only the workflow's `skip-existing` flag). Also in 0.3.0 as uploaded: the embeddings extra pins `numpy<2` on Intel Macs, where torch stops at 2.2.*

**You can install it now.** For three months this was a repository you had to clone, and for
an engineer deciding whether to try something, a clone is a much bigger ask than a command.
There is now a `pyproject.toml`, the modules live in `src/sqlite_graph_memory/`, and
`pip install sqlite-graph-memory` gives you five commands: `sgm-index`, `sgm-ask`,
`sgm-mcp`, `sgm-turnstate-hook` and `sgm-turnstate-show`.

**The MCP server moved inside the package.** It used to sit in `examples/` and shell out to
`../brain_ask.py`, which meant the one integration most agents actually use — the MCP tool —
only worked from a checkout. It is now `sgm-mcp`, so the client config is a command name
instead of a path into someone's clone, and the Stop-hook snippet lost its `/path/to/` too.

**The heavy half is optional, and says so.** The base install is numpy and nothing else,
about 20 MB; `sentence-transformers` and `torch` (~2 GB) come from
`pip install 'sqlite-graph-memory[embeddings]'`. Running the indexer without the extra used
to end in a `ModuleNotFoundError` traceback through site-packages — which reads like a broken
package rather than a missing option — and now ends in one line naming the extra to install.
`tests/test_optional_extra.py` covers that path, including the case it must *not* swallow: an
unrelated missing module still surfaces as itself, instead of sending you after the wrong fix.

**CI now proves the package is installable, not just that the tests pass.** A wheel can break
without a single test failing — a bad entry point, a file left out of the build, a dependency
that only exists on the author's machine. The new `installable` job builds the distributions,
runs `twine check`, installs the wheel into a venv with nothing else in it, and checks that
all five commands start, that `schema.sql` travelled with the wheel, and that a base install
prints instructions rather than a traceback.

## v0.2.1 — 2026-10-02

**The suite stopped being something a human remembers to run.** The 84 tests and the eval suite had
only ever been run by hand. `.github/workflows/tests.yml` now runs them on every push against
Python 3.11, 3.12 and 3.13, and carries one unusual step: it sets `EVAL_MUTANT=1`, which breaks the
retrieval pipeline on purpose, and fails the build if the eval suite still comes back green. A test
that has never been seen red is not evidence, so CI proves the red before it trusts the green.

- **Read this with AI**: a one-click entry point into Codex, ChatGPT or Claude with a prompt that
  asks the agent to extract the reusable patterns, plus the raw prompt for any other model, and a
  line pointing at the neighbouring repos in the memory layer.
- A date correction in the docs was reverted on 30 September: the original date was right, and the
  machine that "fixed" it was the one with the wrong clock.

## v0.2.0 — 2026-09-20

**An eval, and the seven upgrades it talked us out of.** `eval/build_gold.py` turns the vault's own
`[[wikilinks]]` into a retrieval test set — no hand labelling, no LLM calls — and `eval/run_eval.py`
scores it as Recall@12 / MRR / nDCG@12 in both retrieval modes, vector-only and vector+graph.

- **The eval imports the pipeline instead of copying it.** `brain_ask.py` keeps exactly the
  behaviour it had (proven byte-for-byte on nine runs over a 10 918-chunk index), but its stages are
  now importable functions — `load_index`, `query_sims`, `retrieve_candidates`, `index_by_basename`,
  `expand_1hop`, `rerank_candidates` — and `main()` is a CLI over them. An eval that re-implements
  the pipeline measures the re-implementation.
- **Four question classes**, because "does the graph help?" has four different answers: `title`,
  `body`, `bridge` (the note's own links are the gold answers) and `temporal` (a `superseded_by`
  frontmatter field points at the replacement).
- **The README now carries real numbers** from the home vault: what two changes improved (bridge
  Recall@12 0.251 -> 0.451) and what seven changes that "obviously should have helped" measurably did
  not — BGE-M3, two rerankers, a BM25 hybrid, a heading-path chunker, `sqlite-vec`, and more.
- **The ruler is testable too.** `EVAL_MUTANT=1` breaks nDCG deliberately, and `tests/test_eval.py`
  must go red under it: a suite that stays green while the metric is broken never tested the metric.

- **An external review panel broke the ruler before anyone else could.** Two engines
  independently found that `ndcg_at` credited the same gold note twice when one filename
  appeared twice in the ranking — which, since wikilinks address notes by filename, happens as
  soon as two folders hold a `foo.md`. `ndcg_at(['foo','foo'], ['foo'])` returned 1.63. Fixed,
  with the published title/temporal numbers corrected downward (0.921 -> 0.890 and 0.638 ->
  0.531); the before/after deltas were unaffected, because the same four questions of 184
  inflated both runs. Also from that review: ambiguous filenames are now excluded from gold
  and reported, a truncated `bridge` gold set records how many links were cut (9 of 30
  questions on our own vault), a run where the graph never fired says so instead of printing
  "the graph adds nothing", and an `EVAL_MUTANT=1` run refuses to write history at all.

**The MCP server got a runtime, examples, and three fixes to how it reports nothing.**
`examples/` now carries a runnable MCP server and its own README, so the recall pipeline is
reachable from an agent harness without reading the source first
([#5](https://github.com/tonydzi/sqlite-graph-memory/issues/5)).

- **The answer file was shared between calls.** Two recalls in flight wrote the same path, so one
  could return the other's text. It is scoped per call now, and `tests/test_mcp_server.py` pins the
  filename so the race can actually fail a test instead of passing on timing.
- **Empty is not an error, and an error is not empty.** An empty answer file used to fall back to
  whatever was on stdout, which meant a log line could come back as a recall result; the server
  returns `isError` instead
  ([#9](https://github.com/tonydzi/sqlite-graph-memory/issues/9)). A file it could not read is now
  reported separately from a recall that genuinely found nothing
  ([#13](https://github.com/tonydzi/sqlite-graph-memory/issues/13)).
- **The paper is out.** A JOSS draft (`paper.md` and its bibliography) with a readiness checklist,
  and `CITATION.cff` plus a cite section pointing at
  [10.5281/zenodo.22639718](https://doi.org/10.5281/zenodo.22639718).
- `brain_ask.py`'s `looks_like_entity` and `_links_in` are covered by tests, and the README
  describes its test coverage by shape instead of by a count that rots.

## v0.1.3 — 2026-09-05

Two ways the indexer quietly answered with the wrong text. Both were found on a real synced vault,
not in review, and both now have tests that run with no model download and no network.

- **Not everything ending in `.md` is a note.** The walk was a plain `rglob('*.md')`, which descends
  into dot-directories. On an Obsidian vault synced with Syncthing that pulled in `.stversions/`
  (Syncthing's old revisions), `*.sync-conflict-*` copies, `.obsidian/` plugin cache and `.git/`
  internals. This is worse than noise: a stale revision of a note is semantically almost identical
  to the live one, so it lands next to it in the top-K and answers the question with outdated
  content. Now skipped. `BRAIN_INDEX_HIDDEN=1` opts back in, because someone will legitimately
  keep notes in a hidden folder.
- **A byte-order mark ate the frontmatter.** Notes were read as plain `utf-8`, so a BOM'd file kept
  a leading U+FEFF and its first line was no longer `---`. The frontmatter regex then saw a note
  with no frontmatter and dropped its date and title, silently. Reading as `utf-8-sig` fixes it.
- Closes [#1](https://github.com/tonydzi/sqlite-graph-memory/issues/1) and
  [#2](https://github.com/tonydzi/sqlite-graph-memory/issues/2) (the smoke test that needs no model).

The two behaviours are now `iter_notes` and `read_note`, which is what made them testable at all —
`tests/test_index_notes.py`, seven cases shaped like a real synced vault.

## v0.1.2 — 2026-08-25

The bilingual regex, explained.

## v0.1.1 — 2026-08-04

The design note, and everything a stranger needs to run the pilot.

## v0.1.0 — 2026-08-04

The pilot as first published on 3 July 2026. Tagged a month later; the code did not change in
between, the tag was simply never cut.
