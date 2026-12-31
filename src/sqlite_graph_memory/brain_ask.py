# -*- coding: utf-8 -*-
"""brain_ask.py — vector retrieval + graph expansion + A/B harness over a markdown vault.

Pipeline: e5-base dense retrieve (top-60, dedup by file) -> optional 1-hop wikilink
graph expansion -> dense order (cross-encoder rerank only with --rerank) -> top-12.

USAGE:
  sgm-ask [options] [--] "question"
  sgm-ask -h | --help | --version
  sgm-ask -- "--help"                        # ask a question that starts with dashes
  python brain_ask.py "question"              # vector-only (Direct memory)
  python brain_ask.py --graph "question"      # vector + graph expansion (Associative)
  python brain_ask.py --ab "question"         # run BOTH, diff, log to SQLite (ab_recall)
  python brain_ask.py --ab --journal "q"      # + keep both lists, to see later which one helped (ab_journal.py)
  python brain_ask.py --ask "question"        # emit a context bundle for an LLM agent
  python brain_ask.py --pool 15 --graph "q"   # override dense candidate pool size (default: 60)
  python brain_ask.py --ppr --graph "question"  # + PageRank lane in the ORDERING (see ppr.py)
  python brain_ask.py --lex "ERR-4012"        # + exact-word lane for names and codes (lexical.py)
  python brain_ask.py --current "question"    # replacement above the note it superseded (closed_notes.py)
  python brain_ask.py --rerank "question"     # opt in to the cross-encoder rerank (off by default)
  python brain_ask.py --ask --full-text "q"   # whole matching chunk in the bundle, not its first 600
                                              # characters; with --rerank the reranker reads it too

Config (env, all optional):
  BRAIN_INDEX_DIR   dir holding the embedding index (default: ./index)
  BRAIN_TOPK_RETRIEVE  dense candidate pool size before rerank (default: 60; CLI --pool overrides)
  TURNSTATE_DB      SQLite db for A/B telemetry (default: ./turnstate.db)
  BRAIN_ANSWER_OUT  file to mirror the answer into (default: ./_brain_answer.txt)
  BRAIN_AB_JSON     if set, --ab also writes a structured JSON diff to this path
  SGM_PPR=1         same as --ppr: fuse personalized PageRank over [[wikilinks]] with the
                    reranker by RRF, reranker top 5 protected (off by default)
  SGM_LEX=1         same as --lex: fuse a BM25 ranking of rare words by RRF (off by default)
  SGM_CURRENT=1     same as --current: read valid_to / superseded_by / status from the
                    frontmatter and order the top list by it (off by default)
  SGM_AB_JOURNAL=1  same as --journal on every --ab run (off by default)
  SGM_FULL_TEXT=1   same as --full-text (chunk_text.py; off by default)
  SGM_RERANK=1      same as --rerank. Off by default since 0.3.7: the mmarco cross-encoder
                    lowered recall on long queries (DolphinBench Riley slice, 1000 sessions:
                    R@5 0.61 dense vs 0.48 reranked); it still wins some short title queries.
  SGM_NO_STAR_PROMPT=1  never print the one-time GitHub star line after --ab
  SGM_CONFIG_DIR    where that line's once-per-machine marker lives
                    (default: $XDG_CONFIG_HOME or ~/.config, /sqlite-graph-memory)
"""
import os, re, sys, pickle, datetime, sqlite3, time
from pathlib import Path
import numpy as np

# Make stdout/stderr UTF-8 so non-ASCII notes never crash a Windows console.
for _s in (sys.stdout, sys.stderr):
    try: _s.reconfigure(encoding='utf-8')
    except Exception: pass

FEEDBACK_URL = 'https://github.com/tonydzi/sqlite-graph-memory/discussions/categories/ideas'
INDEX_DIR = Path(os.getenv('BRAIN_INDEX_DIR', 'index'))
AB_DB = Path(os.getenv('TURNSTATE_DB', 'turnstate.db'))
EMB = INDEX_DIR / '_brain_e5.npy'
META = INDEX_DIR / '_brain_e5_meta.pkl'
E5_MODEL = 'intfloat/multilingual-e5-base'
RERANK_MODEL = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'
TOPK_RETRIEVE = 60
TOPN = 12
ASK_N = 8              # notes in an --ask context bundle
GHOPS, GMAX = 15, 40   # graph-expansion: expand from top-GHOPS hits, add at most GMAX neighbours
# Dense-order blend for 1-hop neighbours: w * parent_sim + (1 - w) * self_sim.
# Measured on bench/vault with the 250-question gold set from
#   python eval/build_gold.py bench/vault --n-per-class 60 --seed 42
#   python eval/run_ablation.py --gold <that file>
# 0.5 lifts bridge Recall@12 from 0.181 to 0.425 (nDCG@12 0.138 -> 0.311) and leaves
# title/body/heading/temporal Recall@12, MRR and nDCG@12 unchanged.
GRAPH_PARENT_WEIGHT = 0.5

# Known single-token product/tool names for the entity gate (see looks_like_entity).
# Extend with the tools/projects that appear in YOUR vault.
ENTITY_TOOLS = {'obsidian', 'syncthing', 'sqlite', 'telegram', 'whatsapp', 'n8n'}



_EMBEDDINGS_HINT = (
    "This step needs an embedding stack.\n"
    "Light, no torch (~60 MB):  pip install 'sqlite-graph-memory[lite]'\n"
    "Torch, for a GPU:          pip install 'sqlite-graph-memory[embeddings]'\n"
    "The base install stays small on purpose: the graph half, the SQLite schema\n"
    "and the turnstate memory work without it."
)


def backend(env=None):
    """'onnx' or 'torch': which stack runs the two models.

    SGM_BACKEND=onnx|torch forces one. Unset (auto): ONNX whenever the lite stack is
    installed, because it starts in seconds where torch took 44 s just to import on a
    CPU laptop (2026-11-01); otherwise sentence-transformers, as before. Both run the
    same checkpoints, so an index built by one is searched correctly by the other.
    """
    env = os.environ if env is None else env
    want = (env.get('SGM_BACKEND') or 'auto').strip().lower()
    if want in ('onnx', 'torch'):
        return want
    return 'onnx' if _onnx().available() else 'torch'


def _onnx():
    try:
        from sqlite_graph_memory import onnx_backend
    except ImportError:                       # run as a loose script next to onnx_backend.py
        import onnx_backend
    return onnx_backend


def _require_sentence_transformers():
    """Import sentence_transformers, or exit with instructions.

    Raises SystemExit (not ImportError) so the CLI prints one actionable line
    rather than a traceback through site-packages.
    """
    try:
        import sentence_transformers  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name not in ("sentence_transformers", "torch"):
            raise
        raise SystemExit(_EMBEDDINGS_HINT) from exc
    return sentence_transformers

def pick_device():
    # The ONNX path runs on CPU; importing torch here only to ask about CUDA was the
    # 44-second stall the lite backend exists to remove.
    if backend() == 'onnx':
        return 'cpu'
    try:
        import torch
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    except Exception:
        return 'cpu'


def looks_like_entity(q):
    """True if the query is a NAME / tool / project lookup.

    Why: in our A/B runs graph expansion helped THEME queries but hurt ENTITY queries
    (a name pulls in every note that links to the person's card — mostly noise).
    CONSERVATIVE: only fires when confident; on doubt returns False so graph stays ON.
    Themes (lowercase common-noun phrases) never trip it; names/tools (capitalised /
    CamelCase / snake_case / known tool token) do. Detection is query-side only."""
    q = (q or '').strip()
    toks = q.split()
    if not toks or len(toks) > 5:
        return False
    for idx, t in enumerate(toks):
        core = t.strip('«».,:;"\'()?!')
        if not core:
            continue
        low = core.lower()
        if low in ENTITY_TOOLS:        return True   # known product/project name
        if '_' in low:                 return True   # snake_case tool name
        if len(core) >= 4 and any(c.isupper() for c in core[1:]) and any(c.islower() for c in core):
            return True                              # CamelCase (NotebookLM, PyTorch)
        if core[:1].isupper() and (idx > 0 or len(toks) <= 2):
            if not (core.isupper() and len(core) <= 3):   # ignore bare topic-acronyms (AI, RAG, DAO)
                return True                          # proper noun (Feynman, Turing)
    return False


FENCED_CODE_RX = re.compile(r'(?:```[\s\S]*?```|~~~[\s\S]*?~~~)')
INLINE_CODE_RX = re.compile(r'`+[^`\n]*`+')
WIKILINK_RX = re.compile(r'\[\[([^\]\|#]+)')

def links_in_text(t):
    """Outgoing wikilink TARGETS in note text (alias/heading stripped, code ignored)."""
    t = FENCED_CODE_RX.sub('', t)
    t = INLINE_CODE_RX.sub('', t)
    return [m.strip() for m in WIKILINK_RX.findall(t)]


def _read_links_text(path):
    """(text, '') as the graph hop reads it; (text, reason) if damaged; (None, reason) if unreadable.

    One read gives both, so the reason belongs to the very bytes the links came from."""
    try: data = Path(path).read_bytes()
    except Exception as e: return None, getattr(e, 'strerror', None) or str(e)
    why = 'holds NUL bytes, the file is damaged' if b'\0' in data else ''
    try: text = data.decode('utf-8')
    except UnicodeDecodeError: text, why = data.decode('utf-8', errors='ignore'), 'not UTF-8 text'
    return text.replace('\r\n', '\n').replace('\r', '\n'), why      # newlines as in read_text()


def read_for_links(path):
    """Note text exactly as the graph hop reads it, or None if unreadable."""
    return _read_links_text(path)[0]


def _links_in(path):
    """Outgoing wikilink TARGETS in a note (alias/heading stripped, code fences ignored)."""
    t = read_for_links(path)
    return links_in_text(t) if t is not None else []


FRONTMATTER_RX = re.compile(r'^---\r?\n(.*?)\r?\n---', re.DOTALL)
# Keep whitespace on the field's line, even when the value is empty.
SUPERSEDED_BY_RX = re.compile(
    r'^superseded_by[^\S\r\n]*:[^\S\r\n]*"?(.*?)"?[^\S\r\n]*$', re.MULTILINE)


def _superseded_links_in_text(t):
    fm = FRONTMATTER_RX.match(t)
    if not fm:
        return []
    m = SUPERSEDED_BY_RX.search(fm.group(1))
    if not m:
        return []
    val = m.group(1).strip().strip('"').strip("'").strip()
    if not val:
        return []
    links = [l.strip() for l in WIKILINK_RX.findall(val) if l.strip()]
    return links if links else [val]


def _superseded_links_in(path):
    """The `superseded_by` TARGET(s) from a note's YAML frontmatter (issue #93).

    Followed regardless of the entity gate: a query that trips looks_like_entity()
    still needs to reach the replacement of an outdated note, even though general
    wikilink expansion is gated off for that query."""
    t = read_for_links(path)
    return _superseded_links_in_text(t) if t is not None else []


def _read_hop_targets(path, only_superseded=False):
    """-> (targets, readable, why). Distinguishes a note with no links from an unreadable path."""
    t, why = _read_links_text(path)
    if t is None:
        return [], False, why
    return (_superseded_links_in_text(t) if only_superseded else links_in_text(t)), True, why



# --------------------------------------------------------------------------- pipeline
# The retrieval pipeline lives in these functions so that anything measuring it
# (eval/run_eval.py) runs THE SAME CODE the agent runs, instead of a re-implementation
# that quietly drifts from it. main() below is a CLI over them.

class _IndexMeta(list):
    """Keep the folder passed to sgm-index with its rows, without changing the on-disk chunks."""

    def __init__(self, rows, manifest):
        super().__init__(rows)
        if isinstance(manifest, str):  # SQLite holds the manifest as JSON text
            import json
            try:
                manifest = json.loads(manifest)
            except ValueError:
                manifest = None
        root = manifest.get('vault_root') if isinstance(manifest, dict) else None
        self.vault_root = root if isinstance(root, str) else ''


def load_index(emb_path=None, meta_path=None):
    """-> (embedding matrix, meta list). Defaults to the index BRAIN_INDEX_DIR points at.

    Without arguments a _brain_vec.sqlite in the index folder wins over the .npy/.pkl pair
    (vec_store.py). Raises row_check.IndexMismatch when the pair is from two different runs
    or a file of it is half written, missing or locked,
    and vec_store.StoreError when the SQLite file cannot be used."""
    if emb_path is None and meta_path is None and _vec_store().exists(INDEX_DIR):
        stored = _vec_store().load(INDEX_DIR)
        return stored.emb, _IndexMeta(stored.meta, stored.manifest)
    emb_path = emb_path or EMB
    rc = _row_check()
    try:
        meta = pickle.loads(Path(meta_path or META).read_bytes())
        emb = np.load(emb_path)
    except Exception as e:                    # pickle and numpy raise many types on a half-written file
        raise rc.IndexMismatch('cannot read the index at %s (%s: %s). %s' % (
            emb_path, type(e).__name__, str(e)[:160], rc.FIX)) from e
    manifest, warning = rc.read_manifest(emb_path)
    if warning:
        sys.stderr.write(warning + '\n')
        FALLBACK_NOTES.append(warning)
    why = rc.problem(emb, meta, manifest)
    if why:
        raise rc.IndexMismatch('the index at %s does not fit together: %s. Answers from it could '
                               'name the wrong notes. %s' % (emb_path, why, rc.FIX))
    return emb, _IndexMeta(meta, manifest)


def index_file():
    """The file that makes this folder an index: the SQLite one if it is there, else the .npy."""
    return _vec_store().db_file(INDEX_DIR) if _vec_store().exists(INDEX_DIR) else EMB


def _vec_store():
    try:
        from sqlite_graph_memory import vec_store
    except ImportError:                       # run as a loose script next to vec_store.py
        import vec_store
    return vec_store


def _row_check():
    try:
        from sqlite_graph_memory import row_check
    except ImportError:                       # run as a loose script next to row_check.py
        import row_check
    return row_check


def _chunk_text():
    try:
        from sqlite_graph_memory import chunk_text
    except ImportError:                       # run as a loose script next to chunk_text.py
        import chunk_text
    return chunk_text


FALLBACK_NOTES = []   # index and backend warnings that also belong at the top of the answer


def _with_notes(text):
    """Put fallback notes at the top of the answer. Through MCP the agent sees only the
    answer, never stderr, so a silent fallback would hide the slow torch path (#89)."""
    if not FALLBACK_NOTES:
        return text
    return '\n'.join(FALLBACK_NOTES) + '\n\n' + text


def _try_onnx(kind):
    """The ONNX model, or None to fall back to torch.

    Only an auto-picked ONNX falls back: someone who already has the torch models cached
    and gets onnxruntime from another package may be offline, with no ONNX files yet.
    Their recall must keep working on torch. SGM_BACKEND=onnx raises instead.
    """
    if backend() != 'onnx':
        return None
    try:
        return getattr(_onnx(), kind)()
    except Exception as exc:
        if (os.getenv('SGM_BACKEND') or '').strip().lower() == 'onnx':
            raise
        try:
            import sentence_transformers  # noqa: F401
        except ImportError:
            raise exc
        why = '%s: %s' % (type(exc).__name__, str(exc).splitlines()[0] if str(exc) else '')
        sys.stderr.write('ONNX %s unavailable (%s); using torch\n' % (kind, why))
        FALLBACK_NOTES.append('NOTE: the light ONNX %s failed to load (%s), so this recall ran '
                              'on torch and was slower. Run sgm-doctor to see why.' % (kind, why))
        return None


def load_encoder(dev=None):
    m = _try_onnx('Encoder')
    if m is not None:
        return m
    _require_sentence_transformers()
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(E5_MODEL, device=dev or pick_device())


def load_reranker(dev=None):
    m = _try_onnx('CrossEncoder')
    if m is not None:
        return m
    _require_sentence_transformers()
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL, device=dev or pick_device())


def query_sims(enc, emb, query):
    """Cosine similarity of one query against every chunk. e5 wants the 'query: ' prefix."""
    qv = enc.encode(['query: ' + query], normalize_embeddings=True,
                    convert_to_numpy=True)[0].astype('float32')
    return emb @ qv


def retrieve_candidates(sims, meta, topk=TOPK_RETRIEVE):
    """Dense retrieve -> best chunk per file -> top-K unique files (as chunk indices)."""
    order, seen = [], set()
    for i in np.argsort(-sims):
        m = meta[i]
        if m['path'] in seen: continue
        seen.add(m['path']); order.append(int(i))
        if len(order) >= topk: break
    return order


def _normalize_target(tgt):
    """Normalize a wikilink target: backslashes to /, strip leading/trailing slashes and .md, lowercase."""
    s = (tgt or '').strip().replace('\\', '/').strip('/')
    if s.lower().endswith('.md'):
        s = s[:-3].strip()
    return s.lower()


class _BasenameIndex(dict):
    """Dict mapping lowercase filename stem -> chunk indices, with precomputed vault `root`."""
    __slots__ = ('root',)

    def __init__(self, *args, root='', **kwargs):
        super().__init__(*args, **kwargs)
        self.root = root


def vault_root(meta):
    """Only the indexed folder is a known root. Every note might be in one subfolder."""
    return getattr(meta, 'vault_root', '')


def index_by_basename(meta):
    """basename(no .md) -> meta indices, used to resolve [[wikilink]] targets to chunks."""
    by_base = _BasenameIndex(root=vault_root(meta))
    for j, mm in enumerate(meta):
        by_base.setdefault(Path(mm['path']).stem.lower(), []).append(j)
    return by_base


def _resolve_target_chunks(tgt, by_base, meta, root=None):
    """Resolve a wikilink target (`[[name]]`, `[[name.md]]`, or `[[folder/name]]`) to chunk indices.

    For folder-qualified targets (`/` in normalized target), prefers exact vault-relative path
    matches (`sub/c`) before falling back to deeper path-suffix matches (`other/sub/c`), matching
    `vault_stats.build_graph`.
    """
    norm = _normalize_target(tgt)
    if not norm:
        return []
    if '/' not in norm:
        return by_base.get(norm, [])
    stem = norm.rsplit('/', 1)[-1]
    cands = by_base.get(stem, [])
    if not cands:
        return []
    if root is None:
        root = getattr(by_base, 'root', None)
    if root is None:
        root = vault_root(meta)
    exact, suffix_matches = [], []
    suffix = '/' + norm
    for j in cands:
        path = Path(meta[j]['path']).with_suffix('')
        relative = path
        if root:
            try:
                relative = path.relative_to(root)
            except ValueError:
                continue
        if relative.as_posix().lstrip('/').lower() == norm:
            exact.append(j)
        elif ('/' + path.as_posix().lower()).endswith(suffix):
            suffix_matches.append(j)
    if not root and not exact and len(suffix_matches) > 1:
        # Older indexes did not record the vault. Prefer the shortest matching
        # suffix path, keeping all its chunks and ties for similarity ranking.
        depths = {j: len(Path(meta[j]['path']).parts) for j in suffix_matches}
        shortest = min(depths.values())
        return [j for j in suffix_matches if depths[j] == shortest]
    return exact if exact else suffix_matches


def _walk_1hop(sims, meta, base_order, by_base=None, ghops=GHOPS, gmax=GMAX, root=None,
               only_superseded=False, unreadable=None):
    """Follow 1-hop OUTGOING wikilinks from `base_order[:ghops]` -> (added, parent_sims)."""
    added = []
    parent_sims = {}
    if not base_order:
        return added, parent_sims
    by_base = by_base or index_by_basename(meta)
    if root is None:
        root = getattr(by_base, 'root', None)
    if root is None:
        root = vault_root(meta)
    in_base = set(base_order)
    seen = set(base_order)
    for i in base_order[:ghops]:
        path = meta[i]['path']
        targets, ok, why = _read_hop_targets(path, only_superseded=only_superseded)
        if not only_superseded and why:
            GRAPH_UNREAD.setdefault(i, why)
        if not ok:
            if unreadable is not None:
                unreadable.append(path)
            continue
        psim = float(sims[i])
        for tgt in targets:
            idxs = _resolve_target_chunks(tgt, by_base, meta, root=root)
            if not idxs:
                continue
            best = max(idxs, key=lambda j: sims[j])   # best chunk of neighbour for THIS query
            if best in in_base:
                continue
            if best not in parent_sims or psim > parent_sims[best]:
                parent_sims[best] = psim
            if best in seen:
                continue
            seen.add(best)
            added.append(best)
            if len(added) >= gmax:
                break
        if len(added) >= gmax:
            break
    return added, parent_sims


GRAPH_FAILURES = []   # filled by the two functions below; the A/B journal must not blame the graph for a crash
GRAPH_UNREAD = {}     # {chunk: reason}, filled by _walk_1hop: notes whose links it could not read, or not in full


def expand_1hop(sims, meta, base_order, by_base=None, ghops=GHOPS, gmax=GMAX, root=None,
                 only_superseded=False):
    """Follow 1-hop OUTGOING wikilinks from the top vector hits and return the neighbour
    chunks to ADD to the candidate set; the reranker decides whether they are relevant.

    only_superseded=True follows only a note's superseded_by frontmatter target instead
    of every wikilink (issue #93): the entity gate uses this to still reach a replacement
    note while leaving general wikilink expansion gated off.

    Bounded by ghops/gmax. CRASH-SAFETY: any failure returns [] and the caller degrades to
    vector-only -- worst case you get the old result, never an empty or broken recall."""
    if not base_order:
        return []
    try:
        unreadable = []
        added, _ = _walk_1hop(sims, meta, base_order, by_base=by_base, ghops=ghops, gmax=gmax,
                              root=root, only_superseded=only_superseded, unreadable=unreadable)
        hop_len = len(base_order[:ghops])
        if hop_len and len(unreadable) == hop_len:
            note = (
                'NOTE: graph expansion could not read any of the %d candidate note(s) '
                '(e.g. %s), so this recall fell back to dense vector search. '
                'Rebuild the index with sgm-index if notes moved or were indexed with relative paths.'
                % (len(unreadable), unreadable[0])
            )
            if note not in FALLBACK_NOTES:
                sys.stderr.write(note + '\n')
                FALLBACK_NOTES.append(note)
        return added
    except Exception as e:
        sys.stderr.write(("graph-expansion fell back to vector (%s)" % e) + chr(10))
        GRAPH_FAILURES.append('graph expansion: %s' % e)
        return []


def blend_graph_sims(sims, meta, base_order, added, by_base=None, ghops=GHOPS, gmax=GMAX,
                     root=None, only_superseded=False, weight=GRAPH_PARENT_WEIGHT):
    """Return a copy of `sims` where 1-hop `added` neighbours blend parent and own similarity.

    Without a cross-encoder (`ce=None`), `expand_1hop()` only adds notes outside the dense
    pool, so every added note sits below every pool member and cannot enter `topn=12`.
    Blending `weight * best_parent_sim + (1 - weight) * sims[j]` (floored at `sims[j]`) lets
    strong graph neighbours compete for top-12 while keeping rank order among siblings from
    the same parent. CRASH-SAFETY: any failure returns `sims` unchanged."""
    if not added or not base_order:
        return sims
    try:
        _, parent_sims = _walk_1hop(sims, meta, base_order, by_base=by_base, ghops=ghops,
                                    gmax=max(gmax, len(added)), root=root,
                                    only_superseded=only_superseded)
        if not parent_sims:
            return sims
        out = np.array(sims, copy=True)
        for j in added:
            if j in parent_sims:
                blended = weight * parent_sims[j] + (1.0 - weight) * float(sims[j])
                if blended > out[j]:
                    out[j] = blended
        return out
    except Exception as e:
        sys.stderr.write(("graph-score blend fell back to dense (%s)" % e) + chr(10))
        GRAPH_FAILURES.append('graph score: %s' % e)
        return sims


def rerank_enabled(env=None, argv=None):
    """True when the cross-encoder rerank is asked for (--rerank or SGM_RERANK=1). Default off."""
    env = os.environ if env is None else env
    argv = sys.argv[1:] if argv is None else argv
    return '--rerank' in argv or str(env.get('SGM_RERANK', '')).strip() == '1'


def rerank_candidates(ce, query, cand, meta, topn=TOPN, sims=None, text_of=None):
    """Order candidate chunks -> [(chunk index, score)], best first.
    ce=None (the default) keeps the dense e5 similarity from `sims`; a cross-encoder `ce`
    rescores (query, title + snippet) pairs instead. `text_of`, a chunk_text.Reader, gives it
    the whole chunk in place of the snippet; dense order never looks at the text.
    topn=None returns the whole list (the PPR fusion needs the tail)."""
    if ce is None:
        if sims is None:
            raise ValueError('rerank_candidates: pass sims= when no cross-encoder is loaded')
        sc = [float(sims[i]) for i in cand]
    else:
        texts = text_of(cand) if text_of else {}
        pairs = [(query, meta[i]['title'] + '. ' + texts.get(i, meta[i]['snippet'])) for i in cand]
        sc = ce.predict(pairs) if len(pairs) else []
    return sorted(zip(cand, sc), key=lambda x: -x[1])[:topn]


def _ppr():
    try:
        from sqlite_graph_memory import ppr
    except ImportError:                       # run as a loose script next to ppr.py
        import ppr
    return ppr


def ppr_enabled(env=None):
    """True when SGM_PPR asks for the PageRank lane. Never raises."""
    try:
        return _ppr().enabled(env)
    except Exception:
        return False


def ppr_lane(meta, sims, base_order):
    """PPR file order for this query, or [] (lane off) on ANY failure, including import."""
    try:
        return _ppr().ppr_file_order(meta, sims, base_order)
    except Exception as e:
        sys.stderr.write('PPR lane fell back to reranker order (%s)\n' % str(e)[:140])
        return []


def fuse_ppr(ranked_full, meta, ppr_stems, topn=TOPN):
    """Reranker list fused with the PPR order, top `topn`. Any failure: reranker top `topn`."""
    try:
        return _ppr().fuse_after_rerank(ranked_full, meta, ppr_stems, topn)
    except Exception as e:
        sys.stderr.write('PPR fusion fell back to reranker order (%s)\n' % str(e)[:140])
        return list(ranked_full)[:topn]


def _lexical():
    """The lexical module, imported on first use so plain recall does not depend on it."""
    try:
        from sqlite_graph_memory import lexical
    except ImportError:                       # run as a loose script next to lexical.py
        import lexical
    return lexical


def _closed_notes():
    """The closed_notes module, imported on first use so plain recall does not depend on it."""
    try:
        from sqlite_graph_memory import closed_notes
    except ImportError:                       # run as a loose script next to closed_notes.py
        import closed_notes
    return closed_notes


def lane_enabled(flag, argv, env=None):
    """True when --lex, --current, --full-text or --journal (or its SGM_* variable) is asked for.

    Does not import the lane: a lane that was asked for and cannot load must say so when it
    runs, not look as if nobody asked."""
    env = os.environ if env is None else env
    name = {'--lex': 'SGM_LEX', '--current': 'SGM_CURRENT',
            '--full-text': 'SGM_FULL_TEXT', '--journal': 'SGM_AB_JOURNAL'}[flag]
    return flag in argv or str(env.get(name, '')).strip().lower() in ('1', 'on', 'yes', 'true')


def lex_lane(query, meta, db_path=None):
    """Chunks of the notes holding the query's rare words, best first; [] on ANY failure."""
    try:
        lex = _lexical()
        return lex.search(query, meta, db_path or INDEX_DIR / lex.DB_NAME)
    except Exception as e:
        sys.stderr.write('lexical lane skipped (%s)\n' % str(e)[:140])
        return []


def fuse_lex(ranked_full, lex, meta, scores):
    """Ranked list fused with the lexical lane. Any failure: the ranked list as it was."""
    try:
        return _lexical().fuse(ranked_full, lex, meta, scores)
    except Exception as e:
        sys.stderr.write('lexical fusion skipped (%s)\n' % str(e)[:140])
        return list(ranked_full)


def current_first(ranked_full, meta, sims, topn=TOPN, by_base=None):
    """-> (top list with replacements above closed notes, {chunk: label}). Failure: unchanged."""
    try:
        return _closed_notes().apply(ranked_full, meta, sims, topn, by_base=by_base)
    except Exception as e:
        sys.stderr.write('closed-note ordering skipped (%s)\n' % str(e)[:140])
        return list(ranked_full)[:topn], {}


def name_unread(meta):
    """Say on stderr which notes the graph walk could not read: a short graph list must not look like a fair result."""
    for i, why in GRAPH_UNREAD.items():
        sys.stderr.write('wiki-graph: could not read %s (%s), so its links may be missing from the graph list\n'
                         % (os.path.basename(meta[i]['path']), why))


def journal_run(query, meta, plain, graph):
    """Write one --ab run to the journal (ab_journal.py) and say where, or say why it is not there."""
    try:
        try:
            from sqlite_graph_memory import ab_journal
        except ImportError:                   # run as a loose script next to ab_journal.py
            import ab_journal
        run, _ = ab_journal.record(AB_DB, query, meta, plain, graph, GRAPH_UNREAD, GRAPH_FAILURES)
    except Exception as e:                    # the answer is printed already: never lose it over a log
        sys.stderr.write('--journal: this run was NOT recorded in %s (%s)\n' % (AB_DB, e))
        return
    print('\njournal: run %d in %s. When you know which note answered: sgm-ab used %d "<note>" (or none)'
          % (run, AB_DB, run))


STAR_URL = 'https://github.com/tonydzi/sqlite-graph-memory'
STAR_MARKER = 'star_prompt_shown'


def _config_dir(env=None):
    """Per-user config folder: SGM_CONFIG_DIR, else $XDG_CONFIG_HOME or ~/.config."""
    env = os.environ if env is None else env
    if env.get('SGM_CONFIG_DIR'):
        return Path(os.path.expanduser(env['SGM_CONFIG_DIR']))
    base = env.get('XDG_CONFIG_HOME') or os.path.join(os.path.expanduser('~'), '.config')
    return Path(base) / 'sqlite-graph-memory'


def maybe_star_prompt(stream=None, env=None, interactive=None):
    """After a successful --ab run, ask for a star once per machine, on stderr.

    Silent when SGM_NO_STAR_PROMPT is set (anything but '' or '0'), when CI is set
    (anything but '', '0' or 'false'), when BRAIN_AB_JSON is set (a machine reads the
    result), when stdout or stderr is not a terminal, or when the marker file exists.
    The marker is created with O_EXCL, so two first runs at once print one line.
    CRASH-SAFETY: any failure here is swallowed; the answer was already printed.
    Returns True only if the line was printed.
    """
    env = os.environ if env is None else env
    stream = sys.stderr if stream is None else stream
    try:
        if env.get('SGM_NO_STAR_PROMPT', '') not in ('', '0'):
            return False
        if env.get('CI', '').strip().lower() not in ('', '0', 'false'):
            return False
        if env.get('BRAIN_AB_JSON'):
            return False
        if interactive is None:
            interactive = sys.stdout.isatty() and stream.isatty()
        if not interactive:
            return False
        marker = _config_dir(env) / STAR_MARKER
        marker.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(str(marker), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
        try:
            stream.write('\nIf the A/B diff above was useful, a star helps other people find it: '
                         '%s (shown once; SGM_NO_STAR_PROMPT=1 silences it)\n' % STAR_URL)
            stream.flush()
        except Exception:
            try: marker.unlink()          # the user never saw it: ask again next time
            except Exception: pass
            return False
        return True
    except Exception:
        return False


def _parse_pool(args, env=None):
    """Extract optional `--pool N` / `--topk-retrieve N` (or BRAIN_TOPK_RETRIEVE) -> (int|None, remaining_args)."""
    env = os.environ if env is None else env
    pool = None
    env_val = (env.get('BRAIN_TOPK_RETRIEVE') or '').strip()
    if env_val:
        try:
            pool = int(env_val)
        except ValueError as exc:
            sys.stderr.write('invalid BRAIN_TOPK_RETRIEVE=%r (expected positive integer)\n' % env_val)
            raise SystemExit(2) from exc
        if pool < 1:
            sys.stderr.write('invalid BRAIN_TOPK_RETRIEVE=%r (must be >= 1)\n' % env_val)
            raise SystemExit(2)
    rest = []
    i = 0
    while i < len(args):
        a = args[i]
        if a in ('--pool', '--topk-retrieve'):
            if i + 1 >= len(args):
                sys.stderr.write('%s requires a positive integer argument\n' % a)
                raise SystemExit(2)
            raw = args[i + 1]
            i += 2
        elif a.startswith('--pool=') or a.startswith('--topk-retrieve='):
            flag, _, raw = a.partition('=')
            a = flag
            i += 1
        else:
            rest.append(a)
            i += 1
            continue
        try:
            pool = int(raw)
        except ValueError as exc:
            sys.stderr.write('invalid %s value %r (expected positive integer)\n' % (a, raw))
            raise SystemExit(2) from exc
        if pool < 1:
            sys.stderr.write('invalid %s value %r (must be >= 1)\n' % (a, raw))
            raise SystemExit(2)
    return pool, rest


def main():
    FALLBACK_NOTES.clear()
    args = sys.argv[1:]
    literal_query = []
    if '--' in args:
        separator = args.index('--')
        args, literal_query = args[:separator], args[separator + 1:]
    if '-h' in args or '--help' in args:
        print(__doc__)
        return
    if '--version' in args:
        from sqlite_graph_memory import __version__
        print('sgm-ask %s' % __version__)
        return
    pool, args = _parse_pool(args)
    flags = {'--ask', '--graph', '--ab', '--ppr', '--rerank', '--lex', '--current', '--full-text',
             '--journal'}
    for arg in args:
        if arg.startswith('--') and arg not in flags:
            print('sgm-ask: unknown option: %s' % arg, file=sys.stderr)
            raise SystemExit(2)
    ask = '--ask' in args
    graph = '--graph' in args; ab = '--ab' in args
    if '--journal' in args and not ab:
        print('sgm-ask: --journal compares the two searches of --ab; add --ab', file=sys.stderr)
        raise SystemExit(2)
    query = ' '.join([a for a in args if a not in flags] + literal_query)
    try:
        index = index_file()
        found = bool(query) and index.exists()
    except _vec_store().StoreError as exc:
        print('sgm-ask: %s' % exc, file=sys.stderr)
        raise SystemExit(1)
    if not found:
        sys.stderr.write('need an embedding index (%s) and a query — run index_notes.py first\n' % index)
        if query:
            print('Stuck? Tell us what you were trying to do: %s' % FEEDBACK_URL, file=sys.stderr)
        raise SystemExit(1)

    dev = pick_device()
    try:
        emb, meta = load_index()
    except (_row_check().IndexMismatch, _vec_store().StoreError) as exc:
        print('sgm-ask: %s' % exc, file=sys.stderr)
        raise SystemExit(1)
    enc = load_encoder(dev)
    sims = query_sims(enc, emb, query)

    # dense retrieve -> dedup by path (best chunk per file) -> top-K unique files
    order = retrieve_candidates(sims, meta) if pool is None else retrieve_candidates(sims, meta, topk=pool)

    # Graph expansion: follow 1-hop OUTGOING wikilinks from the top vector hits, pull in
    # those neighbour notes (resolved to already-indexed chunks), then let the reranker
    # decide if they're relevant. Bounded + opt-in (--graph) so base recall is untouched.
    # Serendipity that the reranker keeps honest.
    # CRASH-SAFETY: wrapped so ANY failure degrades to vector-only — worst case you get
    # the old result, never an empty/broken recall.
    # Graph expansion: 1-hop outgoing wikilinks from the top vector hits, bounded and
    # opt-in (--graph / --ab) so base recall is untouched. Serendipity the reranker keeps honest.
    base_order = list(order); added = []
    del GRAPH_FAILURES[:]
    GRAPH_UNREAD.clear()
    if (graph or ab) and order:
        added = expand_1hop(sims, meta, base_order)
    graph_order = base_order + added; graph_set = set(added)

    # PageRank lane (opt-in): a second ORDERING, not a candidate source. Crash-safe like the
    # hop: any failure leaves ppr_stems empty and every list below keeps the reranker's order.
    # Not in --ab: the A/B answers "does the 1-hop graph help?", and its rows in ab_recall
    # carry no PPR column, so a lane on both arms would be logged as plain vector vs graph.
    ppr_stems = []
    if ab and ('--ppr' in args or ppr_enabled()):
        sys.stderr.write('PPR lane is not applied in --ab (score it with eval/run_eval.py --ppr)\n')
    elif order and ('--ppr' in args or ppr_enabled()):
        ppr_stems = ppr_lane(meta, sims, base_order)

    # Two more opt-in orderings. Kept out of --ab for the same reason as the PageRank lane.
    use_lex, use_current = lane_enabled('--lex', args), lane_enabled('--current', args)
    if ab and (use_lex or use_current):
        sys.stderr.write('--lex and --current are not applied in --ab '
                         '(score them with eval/run_eval.py --lex --current)\n')
        use_lex = use_current = False
    lex = lex_lane(query, meta) if use_lex else []
    text_of = _chunk_text().Reader(meta) if lane_enabled('--full-text', args) else None
    if text_of and (ab or not (ask or rerank_enabled(argv=args))):
        sys.stderr.write('--full-text changes the --ask bundle and what --rerank reads, and is not '
                         'applied in --ab; it does nothing here\n')
        text_of = None

    # dense order by default; the cross-encoder runs only when asked (--rerank / SGM_RERANK=1)
    try:
        ce = load_reranker(dev) if rerank_enabled(argv=args) else None
    except _onnx().RerankerMissing as exc:    # offline and never downloaded: one line, no traceback
        print('sgm-ask: %s' % exc, file=sys.stderr)
        raise SystemExit(1)
    def rerank(cand, cand_sims=sims):
        if not ppr_stems:
            return rerank_candidates(ce, query, cand, meta, sims=cand_sims, text_of=text_of)
        full = rerank_candidates(ce, query, cand, meta, topn=None, sims=cand_sims,
                                 text_of=text_of)            # fusion needs the tail
        return fuse_ppr(full, meta, ppr_stems, TOPN)

    # --ab: run BOTH paths in ONE process, diff, log. Answers "does graph REALLY help?"
    if ab:
        ab_sims = blend_graph_sims(sims, meta, base_order, added) if (ce is None and added) else sims
        A = rerank(base_order); B = rerank(graph_order, cand_sims=ab_sims)
        a_paths = {meta[i]['path'] for i, _ in A}
        promoted = [(r, meta[i]['title']) for r, (i, _) in enumerate(B, 1)
                    if i in graph_set]                        # graph notes that reached top-N
        new_in_B = [(r, meta[i]['title']) for r, (i, _) in enumerate(B, 1)
                    if meta[i]['path'] not in a_paths]        # any note B surfaced that A missed
        out = [f'A/B RECALL: {query}',
               f'(Direct={len(base_order)} vector / Associative=+{len(added)} graph; '
               f'Associative promoted {len(new_in_B)} new notes into top-{TOPN}, {len(promoted)} of them via graph)', '',
               '--- DIRECT memory (vector) ---']
        for r, (i, sc) in enumerate(A, 1):
            out.append('%2d. [%6.2f] %s' % (r, float(sc), meta[i]['title']))
        out += ['', '--- ASSOCIATIVE memory (vector+graph) ---']
        for r, (i, sc) in enumerate(B, 1):
            mk = ('  <== +graph' if i in graph_set else
                  ('  <== NEW' if meta[i]['path'] not in a_paths else ''))
            out.append('%2d. [%6.2f] %s%s' % (r, float(sc), meta[i]['title'], mk))
        text = '\n'.join(out)
        try:
            con = sqlite3.connect(str(AB_DB), timeout=3.0)
            con.execute("""CREATE TABLE IF NOT EXISTS ab_recall(
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, query TEXT,
                cand_added INTEGER, new_in_top INTEGER, promoted_via_graph INTEGER,
                promoted_titles TEXT, source TEXT)""")
            con.execute("INSERT INTO ab_recall(ts,query,cand_added,new_in_top,promoted_via_graph,promoted_titles,source)"
                        " VALUES(?,?,?,?,?,?,?)",
                        (time.strftime('%Y-%m-%d %H:%M:%S'), query, len(added), len(new_in_B),
                         len(promoted), '; '.join(t for _, t in promoted)[:1000],
                         os.getenv('AB_SOURCE', 'work')))
            con.commit(); con.close()
        except Exception:
            pass
        jpath = os.getenv('BRAIN_AB_JSON')   # structured A/B for a dashboard
        if jpath:
            import json as _json
            def _ser(lst):
                return [{'rank': r, 'title': meta[i]['title'], 'score': round(float(sc), 2),
                         'snippet': meta[i].get('snippet', '')[:200],
                         'graph': i in graph_set,
                         'new': meta[i]['path'] not in a_paths}
                        for r, (i, sc) in enumerate(lst, 1)]
            try:
                Path(jpath).write_text(_json.dumps(
                    {'query': query, 'added': len(added), 'new_in_top': len(new_in_B),
                     'direct': _ser(A), 'associative': _ser(B)}, ensure_ascii=False), encoding='utf-8')
            except Exception:
                pass
        _out = Path(os.getenv('BRAIN_ANSWER_OUT', '_brain_answer.txt'))
        text = _with_notes(text)
        _out.write_text(text, encoding='utf-8'); print(text)
        name_unread(meta)                     # with or without the journal, and before it: the journal may fail
        if lane_enabled('--journal', args):
            journal_run(query, meta, A, B)
        maybe_star_prompt()
        return

    # GATE: wiki-graph helps THEME queries, hurts ENTITY/name queries -> skip graph for entities.
    # Exception (issue #93): a superseded_by target still resolves even when gated, so an
    # outdated note's replacement isn't dropped just because the query looks entity-like.
    gated = graph and looks_like_entity(query)
    if gated:
        sys.stderr.write("wiki-graph gated OFF (entity-like query) -> Direct only, except superseded_by\n")
        sup_added = expand_1hop(sims, meta, base_order, only_superseded=True)
        order = base_order + sup_added
        graph_set = set(sup_added)
        eff_sims = (blend_graph_sims(sims, meta, base_order, sup_added, only_superseded=True)
                    if ce is None and sup_added else sims)
    else:
        order = graph_order if graph else base_order
        eff_sims = (blend_graph_sims(sims, meta, base_order, added)
                    if graph and ce is None and added else sims)
        name_unread(meta)
    marks = {}
    if lex or use_current:
        # Both lanes need the whole list: the lexical one lifts notes out of the tail, the other
        # looks there for a replacement. Chunks only the lexical lane found are scored with the rest.
        pool = list(dict.fromkeys(list(order) + lex))
        everything = rerank_candidates(ce, query, pool, meta, topn=None, sims=eff_sims, text_of=text_of)
        in_order = set(order)
        full = [x for x in everything if x[0] in in_order]
        if ppr_stems:
            full = fuse_ppr(full, meta, ppr_stems, len(full))
        if lex:
            before = {meta[i]['path'] for i, _ in full[:TOPN]}
            full = fuse_lex(full, lex, meta, dict(everything))
            marks = {i: ' +lex' for i, _ in full[:TOPN] if meta[i]['path'] not in before}
        reranked = full[:TOPN]
        if use_current:
            # --ask prints ASK_N notes: reorder those, or a closed one could sink out of the bundle.
            reranked, closed = current_first(full, meta, eff_sims, ASK_N if ask else TOPN)
            for i, text in closed.items():
                marks[i] = marks.get(i, '') + text
    else:
        reranked = rerank(order, cand_sims=eff_sims)
    scope = 'all' + (' /graph+%d' % len(graph_set) if graph else '') + (' /ppr' if ppr_stems else '')
    scope += (' /lex+%d' % len(lex) if use_lex else '') + (' /current' if use_current else '')
    scope += ' /full-text' if text_of else ''
    lines = [f'QUERY: {query}', f'(scope={scope}; e5 {len(order)} files -> {"rerank" if ce is not None else "dense"}; {len(meta)} chunks)', '']
    if ask:
        lines.append('=== CONTEXT BUNDLE (paste to your agent) ===\n')
        texts = text_of([i for i, _ in reranked[:ASK_N]]) if text_of else {}
        for i, sc in reranked[:ASK_N]:
            m = meta[i]
            if text_of and i in text_of.cut:
                marks[i] = marks.get(i, '') + ' (first 600 characters only: note changed or unreadable)'
            hdr = "## %s  [%s] rr=%.2f%s" % (m['title'], m.get('date', ''), float(sc), (' +graph' if i in graph_set else '') + marks.get(i, ''))
            lines += [hdr, texts.get(i, m['snippet']), '']
    else:
        for rank, (i, sc) in enumerate(reranked, 1):
            m = meta[i]
            gmark = (' +graph' if i in graph_set else '') + marks.get(i, '')
            lines.append("%2d. [rr=%6.2f] [%s] %s%s" % (rank, float(sc), m.get('date', ''), m['title'], gmark))
            lines.append("     %s" % m['snippet'][:140])
    _out = Path(os.getenv('BRAIN_ANSWER_OUT', '_brain_answer.txt'))
    _out.write_text(_with_notes('\n'.join(lines)), encoding='utf-8')
    print(f'{len(reranked)} hits (scope={scope}) -> {_out}')


if __name__ == '__main__':
    main()
