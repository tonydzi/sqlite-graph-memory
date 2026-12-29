"""sgm-doctor: check this machine in plain words, one command, nothing downloaded.

Passport
  in:   environment (BRAIN_INDEX_DIR, HF_HOME), the installed packages
  out:  one line per check, ok / warn / fail, then a verdict (or one JSON object with --json)
  exit: 0 nothing failed, 1 the install or index is broken, else the first vault check that failed:
        3 stale embeddings, 4 broken wikilinks, 5 a large WAL file, 6 orphan chunks (all 1 with --strict)
  who:  a person who just ran `pip install sqlite-graph-memory` and got an error
  rail: stdlib only. torch is imported inside a try block, because importing it is the check.
"""
import argparse
import json
import os
import platform
import sqlite3
import sys
from pathlib import Path

OK, WARN, FAIL = 'ok', 'warn', 'fail'
MARK = {OK: '[ok]  ', WARN: '[warn]', FAIL: '[FAIL]'}
# Exit codes of the four vault checks, in the order they run. 1 is a broken install, 2 is bad usage.
EXIT_CODES = {'stale_embeddings': 3, 'broken_wikilinks': 4, 'wal_size_bytes': 5, 'orphan_chunks': 6}
ATTACHMENTS = {'.pdf', '.png', '.jpg', '.jpeg', '.gif', '.svg', '.webp', '.bmp', '.mp3', '.wav', '.m4a', '.ogg',
               '.mp4', '.mov', '.webm', '.canvas', '.base', '.csv', '.xlsx', '.docx', '.pptx', '.txt', '.html'}
WAL_LIMIT = 200 * 1024 * 1024
REINDEX = 'sgm-index /path/to/your/notes'
FEEDBACK = 'https://github.com/tonydzi/sqlite-graph-memory/discussions/categories/ideas'


def check_python(version=None):
    v = version or sys.version_info[:3]
    if v < (3, 9):
        return FAIL, 'Python %d.%d.%d is too old.' % v, 'Install Python 3.9 or newer.'
    return OK, 'Python %d.%d.%d.' % v, ''


def check_numpy():
    try:
        import numpy
    except ModuleNotFoundError:
        return FAIL, 'numpy is not installed.', 'pip install sqlite-graph-memory'
    return OK, 'numpy %s.' % numpy.__version__, ''


def _intel_mac(system=None, machine=None):
    return (system or platform.system()) == 'Darwin' and (machine or platform.machine()) == 'x86_64'


def check_embeddings(system=None, machine=None):
    """The heavy half. Without it the graph and the SQLite parts work, indexing and recall do not."""
    try:
        from sqlite_graph_memory import brain_ask
        is_onnx = (brain_ask.backend() == 'onnx')
    except Exception:
        is_onnx = (os.getenv('SGM_BACKEND', '').strip().lower() == 'onnx')
    if is_onnx:
        try:
            import onnxruntime
            import tokenizers  # noqa: F401
            import huggingface_hub  # noqa: F401
        except Exception as exc:
            why = '%s: %s' % (type(exc).__name__, str(exc).splitlines()[0] if str(exc) else '')
            return FAIL, 'The light backend is incomplete (%s).' % why, \
                'Reinstall in a fresh virtualenv: pip install --force-reinstall "sqlite-graph-memory[lite]"'
        return OK, 'Light backend: onnxruntime %s, no torch needed.' % onnxruntime.__version__, ''
    try:
        import numpy
        np_major = int(numpy.__version__.split('.')[0])
    except Exception:
        np_major = 0
    try:
        import torch
        import sentence_transformers
    except ModuleNotFoundError as exc:
        if exc.name in ('torch', 'sentence_transformers'):
            return (WARN, 'The embeddings extra is not installed (%s missing).' % exc.name,
                    'Only needed to index and recall. Install it with: pip install "sqlite-graph-memory[lite]"'
                    '   (or [embeddings] for torch and a GPU)')
        why = '%s: %s' % (type(exc).__name__, str(exc).splitlines()[0] if str(exc) else '')
        return FAIL, 'torch or sentence-transformers fails to import (%s).' % why, \
            'Reinstall in a fresh virtualenv: pip install --force-reinstall "sqlite-graph-memory[embeddings]"'
    except Exception as exc:  # torch dies at import on a numpy it was not built for
        why = '%s: %s' % (type(exc).__name__, str(exc).splitlines()[0] if str(exc) else '')
        if _intel_mac(system, machine) and np_major >= 2:
            return (FAIL, 'torch cannot start on this Intel Mac with NumPy 2 (%s).' % why,
                    'pip install "numpy<2"')
        return FAIL, 'torch or sentence-transformers fails to import (%s).' % why, \
            'Reinstall in a fresh virtualenv: pip install --force-reinstall "sqlite-graph-memory[embeddings]"'
    if _intel_mac(system, machine) and np_major >= 2:
        return (WARN, 'Intel Mac with NumPy 2: torch imported, but this pairing is known to crash while indexing.',
                'pip install "numpy<2"')
    return OK, 'torch %s and sentence-transformers %s import cleanly.' % (
        torch.__version__, sentence_transformers.__version__), ''


def _hf_cache_dirs():
    roots = []
    if os.getenv('HF_HUB_CACHE'):
        roots.append(Path(os.environ['HF_HUB_CACHE']))
    elif os.getenv('HF_HOME'):
        roots.append(Path(os.environ['HF_HOME']) / 'hub')
    else:
        xdg = os.getenv('XDG_CACHE_HOME')
        base = Path(xdg) if xdg else Path.home() / '.cache'
        roots.append(base / 'huggingface' / 'hub')

    if os.getenv('SENTENCE_TRANSFORMERS_HOME'):
        roots.append(Path(os.environ['SENTENCE_TRANSFORMERS_HOME']))

    return [r for r in roots if r]


def check_models():
    """Look for the two model folders in the local cache. Never downloads anything."""
    try:
        from sqlite_graph_memory import brain_ask
        models = (brain_ask.E5_MODEL, brain_ask.RERANK_MODEL)
    except Exception:
        models = ('intfloat/multilingual-e5-base', 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1')
    missing = []
    for name in models:
        folder = 'models--' + name.replace('/', '--')
        if not any((d / folder).exists() for d in _hf_cache_dirs()):
            missing.append(name)
    if missing:
        return (WARN, 'Not downloaded yet: %s.' % ', '.join(missing),
                'They download on the first index or recall (about 1 GB, needs internet once).')
    return OK, 'Both models are already in the local cache.', ''


def _index_dir(index_dir=None):
    if index_dir:
        return Path(index_dir)
    try:
        from sqlite_graph_memory import brain_ask
        return Path(brain_ask.INDEX_DIR)
    except Exception:
        return Path(os.getenv('BRAIN_INDEX_DIR', 'index'))


def _sqlite_index(d):
    """The SQLite index of this folder (vec_store.Stored), or None when it uses .npy/.pkl files."""
    from sqlite_graph_memory import vec_store
    return vec_store.load(d) if vec_store.exists(d) else None


def check_index(index_dir=None):
    """Is there an index, can it be read, and do its files belong together? -> (status, what, fix).

    `index_dir` defaults to the folder recall uses. Opens the .pkl unless the index is in SQLite."""
    d = _index_dir(index_dir)
    try:
        stored = _sqlite_index(d)
    except Exception as exc:
        return FAIL, str(exc) or type(exc).__name__, 'See the reason above; sgm-vectors shows the state of this file.'
    if stored:
        if not stored.meta:
            return FAIL, 'The index has zero rows.', 'Rebuild it: sgm-index /path/to/your/notes'
        return OK, 'Index found in %s (SQLite, %d chunks).' % (d.resolve(), len(stored.meta)), ''
    emb, meta = d / '_brain_e5.npy', d / '_brain_e5_meta.pkl'
    if not emb.exists() and not meta.exists():
        return (WARN, 'No index in %s.' % d.resolve(),
                'Run: sgm-index /path/to/your/notes   (set BRAIN_INDEX_DIR to keep the index elsewhere)')
    if emb.exists() != meta.exists():
        left = meta.name if emb.exists() else emb.name
        return FAIL, 'The index is half there: %s is missing.' % left, 'Rebuild it: sgm-index /path/to/your/notes'
    try:
        import numpy as np
        from sqlite_graph_memory import vec_store
        raw_meta = meta.read_bytes()
        if not raw_meta:
            return FAIL, 'The index is empty: %s is 0 bytes.' % meta.name, 'Rebuild it: sgm-index /path/to/your/notes'
        m = vec_store.load_meta_pickle(raw_meta)
        if not isinstance(m, list):
            return FAIL, 'The index is corrupt: %s is not a list.' % meta.name, 'Rebuild it: sgm-index /path/to/your/notes'
        if emb.stat().st_size == 0:
            return FAIL, 'The index is empty: %s is 0 bytes.' % emb.name, 'Rebuild it: sgm-index /path/to/your/notes'
        e = np.load(emb)
        if len(e.shape) != 2 or e.shape[0] != len(m):
            rows = e.shape[0] if len(e.shape) > 0 else 0
            return FAIL, 'The index is corrupt: %s rows (%d) != %s chunks (%d).' % (
                emb.name, rows, meta.name, len(m)), 'Rebuild it: sgm-index /path/to/your/notes'
        if e.shape[0] == 0:
            return FAIL, 'The index has zero rows.', 'Rebuild it: sgm-index /path/to/your/notes'
        from sqlite_graph_memory import row_check
        manifest, unread = row_check.read_manifest(emb)
        why = row_check.problem(e, m, manifest)
        if why:
            return FAIL, 'The index files do not belong together: %s.' % why, 'Rebuild it: sgm-index /path/to/your/notes'
        if unread:
            return WARN, 'Index found, but %s.' % unread, 'Rebuild it: sgm-index /path/to/your/notes'
    except Exception as exc:
        why = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        return FAIL, 'The index is unreadable or truncated (%s).' % why, 'Rebuild it: sgm-index /path/to/your/notes'
    return OK, 'Index found in %s (%.1f MB).' % (d.resolve(), emb.stat().st_size / 1e6), ''


def check_sqlite():
    return OK, 'SQLite %s.' % sqlite3.sqlite_version, ''


def _load_meta(index_dir=None):
    """The index's chunk list, or None when there is none to read (check_index says why)."""
    from sqlite_graph_memory import vec_store
    try:
        stored = _sqlite_index(_index_dir(index_dir))
        meta = stored.meta if stored else vec_store.load_meta_pickle(
            (_index_dir(index_dir) / '_brain_e5_meta.pkl').read_bytes())
        return meta if isinstance(meta, list) and all('path' in m for m in meta) else None
    except Exception:
        return None


def _names(paths):
    return ', '.join(paths[:3]) + (', ...' if len(paths) > 3 else '')


def check_stale_embeddings(index_dir=None):
    """-> (notes edited since they were indexed, check result)."""
    import hashlib
    try:
        from sqlite_graph_memory import vec_store
        manifest = json.loads(vec_store.manifest_bytes(_index_dir(index_dir)).decode('utf-8'))
        files = list(manifest['files'].items())
        stale = []
        for path, seen in files:
            try:
                st = os.stat(path)
                # The same test as sgm-index: size and time first, then the content.
                if ((st.st_size, st.st_mtime) != (seen.get('size'), seen.get('mtime'))
                        and hashlib.sha256(Path(path).read_bytes()).hexdigest() != seen.get('hash')):
                    stale.append(path)
            except OSError:
                pass  # a missing note is an orphan, not a stale one
    except Exception:
        return 0, (OK, 'No index manifest to compare the notes with.', '')
    if stale:
        return len(stale), (FAIL, '%d note(s) changed after they were indexed: %s.' % (len(stale), _names(stale)),
                            'Run: ' + REINDEX)
    return 0, (OK, 'No indexed note has changed since it was indexed.', '')


def check_orphan_chunks(index_dir=None):
    """-> (chunks whose note is gone, check result)."""
    meta = _load_meta(index_dir)
    if not meta:
        return 0, (OK, 'No index to check.', '')
    paths = sorted({m['path'] for m in meta})
    gone = {p for p in paths if not os.path.exists(p)}
    if len(gone) == len(paths) and not any(os.path.isabs(p) for p in paths):
        return 0, (WARN, 'The index has relative paths and none of them exist in this folder, so its notes '
                   'cannot be checked.', 'Run sgm-doctor from the folder where you ran sgm-index.')
    n = sum(1 for m in meta if m['path'] in gone)
    if n:
        return n, (FAIL, '%d chunk(s) in the index belong to notes that are gone: %s.' % (n, _names(sorted(gone))),
                   'Run: ' + REINDEX)
    return 0, (OK, 'Every chunk in the index has its note.', '')


def check_broken_wikilinks(index_dir=None):
    """-> (folder links whose note is not there, check result).

    Only links that name a folder count. A plain [[name]] without a note is how people mark
    a note they have yet to write.
    """
    meta = _load_meta(index_dir)
    if not meta:
        return 0, (OK, 'No index to check.', '')
    try:
        from sqlite_graph_memory import brain_ask
    except Exception:
        return 0, (WARN, 'Wikilinks were not checked, because numpy is missing or broken.', 'Fix numpy first.')
    root = brain_ask.vault_root(meta)
    here = [m for m in meta if os.path.exists(m['path'])]
    by_base = brain_ask.index_by_basename(here)
    broken = []
    for path in sorted({m['path'] for m in here}):
        for target in sorted(set(brain_ask._links_in(path))):
            norm = brain_ask._normalize_target(target)
            # [[files/plan.pdf]] links to an attachment, which is never in the index.
            if '/' not in norm or Path(norm).suffix in ATTACHMENTS:
                continue
            if not brain_ask._resolve_target_chunks(target, by_base, here, root=root):
                broken.append('%s -> [[%s]]' % (path, target))
    if broken:
        return len(broken), (FAIL, '%d wikilink(s) point to a note that is not there: %s.' % (
            len(broken), _names(broken)), 'Correct the links, then run: ' + REINDEX)
    return 0, (OK, 'Every [[folder/note]] link leads to a note.', '')


def check_wal(dbs=None):
    """-> (size of the largest write-ahead log, check result)."""
    if dbs is None:
        env = os.getenv('TURNSTATE_DB')
        dbs = [env] if env else ['turnstate.db', os.path.join(
            os.path.expanduser('~'), '.claude', 'turnstate', 'turnstate.db')]
    size, db = 0, None
    for path in dbs:
        try:
            n = os.path.getsize('%s-wal' % path)
        except OSError:
            continue
        if n > size:
            size, db = n, path
    if size > WAL_LIMIT:
        return size, (FAIL, '%s-wal has grown to %.0f MB.' % (db, size / 1e6),
                      'Close programs that read it, then run: sqlite3 "%s" "PRAGMA wal_checkpoint(TRUNCATE);"' % db)
    return size, (OK, 'The write-ahead log is small (%.1f MB).' % (size / 1e6), '')


def run_vault_checks(index_dir=None, dbs=None):
    """{key: (count or bytes, check result)}, keyed and ordered like EXIT_CODES."""
    return {'stale_embeddings': check_stale_embeddings(index_dir),
            'broken_wikilinks': check_broken_wikilinks(index_dir),
            'wal_size_bytes': check_wal(dbs),
            'orphan_chunks': check_orphan_chunks(index_dir)}


def exit_code(results, vault, strict=False):
    if any(r[0] == FAIL for _, r in results):
        return 1
    failed = [key for key in EXIT_CODES if vault[key][1][0] == FAIL]
    if not failed:
        return 0
    return 1 if strict else EXIT_CODES[failed[0]]


def run_checks():
    return [('Python', check_python()), ('SQLite', check_sqlite()), ('numpy', check_numpy()),
            ('Embeddings', check_embeddings()), ('Models', check_models()), ('Index', check_index())]


def render(results):
    lines = []
    for name, (status, what, fix) in results:
        lines.append('%s %-10s %s' % (MARK[status], name, what))
        if fix:
            lines.append('       -> %s' % fix)
    fails = sum(1 for _, r in results if r[0] == FAIL)
    warns = sum(1 for _, r in results if r[0] == WARN)
    if fails:
        lines.append('\n%d problem(s) to fix first. Still stuck? Tell us: %s' % (fails, FEEDBACK))
    elif warns:
        lines.append('\nNothing is broken; %d step(s) above are still to do.' % warns)
    else:
        lines.append('\nAll good.')
    return '\n'.join(lines), fails


VAULT_NAMES = {'stale_embeddings': 'Fresh', 'broken_wikilinks': 'Links',
               'wal_size_bytes': 'WAL', 'orphan_chunks': 'Orphans'}


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog='sgm-doctor',
        description='Check Python, SQLite, dependencies, cached models, the embedding index and the notes in it.',
        epilog='Exit codes: 0 nothing failed, 1 the install or index is broken, 2 bad usage, '
               '3 stale embeddings, 4 broken wikilinks, 5 large WAL file, 6 orphan chunks. '
               'If several vault checks fail, the lowest of 3 to 6.')
    ap.add_argument('--json', action='store_true', help='print one JSON object')
    ap.add_argument('--strict', action='store_true', help='exit 1, not 3 to 6, when a vault check fails')
    args = ap.parse_args(argv)

    results = run_checks()
    vault = run_vault_checks()
    everything = results + [(VAULT_NAMES[key], r) for key, (_, r) in vault.items()]
    code = exit_code(results, vault, args.strict)
    if args.json:
        print(json.dumps({
            'exit_code': code,
            'checks': {key: value for key, (value, _) in vault.items()},
            'problems': [{'check': name, 'status': r[0], 'message': r[1], 'fix': r[2]}
                         for name, r in everything if r[0] != OK],
        }, indent=2, ensure_ascii=False))
    else:
        print(render(everything)[0])
    return code


if __name__ == '__main__':
    sys.exit(main())
