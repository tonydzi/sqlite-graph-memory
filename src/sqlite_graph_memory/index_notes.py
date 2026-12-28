# -*- coding: utf-8 -*-
"""index_notes.py — minimal embedding indexer for a folder of markdown notes.

Builds the dense index that brain_ask.py retrieves from:
  index/_brain_e5.npy            float32 matrix, one row per chunk (L2-normalized)
  index/_brain_e5_meta.pkl       list of dicts: {path, title, snippet, date}
  index/_brain_e5_manifest.json  {path: {size, mtime, hash}} + a settings fingerprint
                                 + a seal that ties the two files above together (row_check.py)
If the folder holds _brain_vec.sqlite (made by sgm-vectors), that one file is read and written
instead of these three (vec_store.py).

Chunking is deliberately simple (fixed-size windows over the note body) — the
cross-encoder reranker downstream forgives coarse chunk boundaries.

Re-running only re-embeds notes that are new or changed since the manifest was
written (size + mtime fast path, content sha256 truth); unchanged notes keep
their existing rows, and deleted notes lose theirs. Pass --full (or delete/corrupt
the manifest, or change one of the chunking settings below) to force a complete
rebuild.

USAGE:
  python index_notes.py <notes_dir> [--full] [--rerank]
Config (env, optional):
  BRAIN_INDEX_DIR     output dir (default: ./index)
  BRAIN_INDEX_HIDDEN  1 = also index dot-files and dot-directories (default:
                      skip them, so .draft.md, .stversions/.obsidian/.git and
                      Syncthing conflict copies never enter the index)
"""
import argparse, hashlib, json, os, re, sys, pickle
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

E5_MODEL = 'intfloat/multilingual-e5-base'
CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200
SNIPPET_CHARS = 600

# The closing fence may be the last line of the file: a note that is all frontmatter
# and has no final newline is still a note with frontmatter.
FM_RX = re.compile(r'^---\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)', re.S)

try:
    from sqlite_graph_memory import __version__, brain_ask as _ba, row_check, vec_store
except ImportError:                           # run as a loose script next to brain_ask.py
    import brain_ask as _ba
    import row_check
    import vec_store
    from __init__ import __version__

_EMBEDDINGS_HINT = _ba._EMBEDDINGS_HINT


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


def _windows(text, step):
    for start in range(0, len(text), step):
        c = text[start:start + CHUNK_CHARS].strip()
        if c:
            yield c
        if start + CHUNK_CHARS >= len(text):
            break


def chunks_of(text):
    found = False
    for chunk in _windows(text, CHUNK_CHARS - CHUNK_OVERLAP):
        if len(chunk) >= 40:
            found = True
            yield chunk
    if not found:
        # Keep sparse text once, without duplicating fragments across overlaps.
        yield from _windows(text.strip(), CHUNK_CHARS)


def fm_date(fm):
    m = re.search(r'(?m)^date[^:]*:\s*"?(\d{4}-\d{2}-\d{2})', fm)
    return m.group(1) if m else ''


# A synced Obsidian vault is full of markdown that is not a note. `.stversions/`
# holds Syncthing's old revisions, `*.sync-conflict-*` are its conflict copies,
# `.obsidian/` is plugin cache and `.git/` is repository internals. Indexing those
# is worse than noise: a stale revision of a note is semantically almost identical
# to the live one, so it sits next to it in the top-K and answers with old content.
CONFLICT_MARKER = 'sync-conflict'


def iter_notes(notes_dir):
    """Files that count as a note under ``notes_dir``.

    Skips dot-directories, dot-files (``.draft.md``) and Syncthing conflict copies.
    Set ``BRAIN_INDEX_HIDDEN=1`` to index hidden paths too — someone will legitimately keep notes in one.
    """
    root = Path(notes_dir)
    include_hidden = os.getenv('BRAIN_INDEX_HIDDEN', '') not in ('', '0', 'false', 'no')
    out = []
    for p in root.rglob('*.md'):
        rel = p.relative_to(root)
        if not include_hidden and any(part.startswith('.') for part in rel.parts):
            continue
        if CONFLICT_MARKER in p.name:
            continue
        out.append(p)
    return sorted(out)


def read_note(path):
    """Text of one note, or None if it cannot be read.

    ``utf-8-sig`` strips the BOM. Reading BOM'd files as plain utf-8 leaves a
    leading U+FEFF, so the first line is not ``---`` and the frontmatter regex
    below silently sees a note as having none — losing its date and title.
    """
    try:
        return Path(path).read_text(encoding='utf-8-sig', errors='replace')
    except Exception:
        return None


def read_strict(path):
    """(text, '') for one note, or (None, reason). For callers that must name what they could not read.

    read_note() replaces bytes that are not UTF-8 and so turns a damaged file into odd text without
    a word; here that is a reason, and so are the NUL bytes a broken sync or an unclean shutdown leaves."""
    try:
        if os.path.exists(str(path)) and not os.path.isfile(str(path)):    # opening a pipe would wait for ever
            return None, 'not a regular file'
        text = Path(path).read_bytes().decode('utf-8-sig')
    except OSError as e:
        return None, e.strerror or str(e)
    except UnicodeDecodeError:
        return None, 'not UTF-8 text'
    return (None, 'holds NUL bytes, the file is damaged') if '\0' in text else (text.replace('\r\n', '\n'), '')


def _file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _settings_fingerprint():
    return {'E5_MODEL': E5_MODEL, 'CHUNK_CHARS': CHUNK_CHARS,
            'CHUNK_OVERLAP': CHUNK_OVERLAP, 'SNIPPET_CHARS': SNIPPET_CHARS}


def _chunk_note(p):
    """-> (meta dicts, 'passage: '-prefixed texts) for one note's chunks."""
    p = Path(p).resolve()
    t = read_note(p)
    if t is None:
        return [], []
    m = FM_RX.match(t)
    fm = m.group(1) if m else ''
    body = t[m.end():] if m else t
    date = fm_date(fm)
    title = p.stem
    meta, texts = [], []
    for c in chunks_of(body):
        meta.append({'path': str(p), 'title': title,
                     'snippet': c[:SNIPPET_CHARS], 'date': date})
        texts.append('passage: ' + c)     # e5 expects the passage: prefix
    return meta, texts


def _embed(encoder, texts):
    """encoder.encode(texts) if it has one, else encoder(texts); lazily loads
    the default model via brain_ask.load_encoder() only when encoder is None,
    and only when texts is non-empty (so an unchanged re-run never touches
    the embedding stack)."""
    if encoder is None:
        encoder = _ba.load_encoder()
        return np.asarray(
            encoder.encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                           batch_size=64, show_progress_bar=True),
            dtype='float32',
        )
    result = encoder.encode(texts) if hasattr(encoder, 'encode') else encoder(texts)
    return np.asarray(result, dtype='float32')


def build_index(notes_dir, out_dir=None, encoder=None, full=False):
    """Index ``notes_dir`` into ``out_dir`` (default ``./index``).

    Re-embeds only notes that are new or changed since the manifest was last
    written; unchanged notes keep their rows, deleted notes lose theirs.
    ``full=True`` (or --full on the CLI) forces a complete rebuild, as does a
    missing/corrupt manifest/index or a changed chunking setting.
    ``encoder``, when given, is called as ``encoder.encode(texts)`` or
    ``encoder(texts)`` — inject a fake in tests so no model ever loads.
    Returns row, indexed file, newly embedded text and skipped note counts,
    plus whether an existing index was preserved after an empty run.
    """
    notes_dir = Path(notes_dir).resolve()
    out_dir = Path(out_dir) if out_dir is not None else Path('index')
    out_dir.mkdir(parents=True, exist_ok=True)

    emb_path = out_dir / '_brain_e5.npy'
    meta_path = out_dir / '_brain_e5_meta.pkl'
    manifest_path = out_dir / '_brain_e5_manifest.json'
    settings = _settings_fingerprint()
    # Loaded outside the try below: an unusable SQLite index must stop the run and say why,
    # not turn into a silent rebuild. It is loaded for --full too, to notice a parallel run.
    stored = vec_store.load(out_dir) if vec_store.exists(out_dir) else None

    notes = list(dict.fromkeys(p.resolve() for p in iter_notes(notes_dir)))

    do_full = full
    old_meta, old_emb, old_files = [], None, {}
    if not do_full:
        try:
            manifest = json.loads(stored.manifest if stored else manifest_path.read_text(encoding='utf-8'))
            if not isinstance(manifest, dict) or not isinstance(manifest.get('files'), dict):
                raise ValueError('manifest is not {settings, files: {...}}')
            if manifest.get('settings') != settings:
                do_full = True
            else:
                old_files = manifest['files']
                if not all(isinstance(v, dict) for v in old_files.values()):
                    raise ValueError('manifest file record is not a dict')
                if stored:
                    old_meta, old_emb = stored.meta, stored.emb
                else:
                    reading = meta_path
                    try:
                        old_meta = pickle.loads(meta_path.read_bytes())
                        reading = emb_path
                        old_emb = np.load(emb_path)
                    except Exception as e:    # a missing file is a normal reason to rebuild
                        if not isinstance(e, FileNotFoundError):
                            sys.stderr.write('cannot read %s (%s: %s); rebuilding the whole index\n'
                                             % (reading, type(e).__name__, str(e)[:160]))
                        raise
                # A prior empty write left shape (0, 0); treat it as missing so the
                # next real run rebuilds instead of crashing on vstack (issue #130).
                if (not isinstance(old_meta, list) or old_emb.ndim != 2
                        or old_emb.shape[0] != len(old_meta)
                        or old_emb.shape[0] == 0):
                    raise ValueError('index/meta row count mismatch')
                # Same length is not enough: files from two different runs would keep
                # attaching one note's vector to another note's name (row_check.py).
                why = '' if stored else row_check.problem(old_emb, old_meta, manifest)
                if why:
                    sys.stderr.write('the index files do not belong together (%s); rebuilding\n' % why)
                    do_full = True
        except Exception:
            do_full = True

    current_files = {}
    for p in notes:
        key = str(p)
        prev = old_files.get(key) if not do_full else None
        try:
            st = p.stat()
            if (isinstance(prev, dict)
                    and prev.get('size') == st.st_size
                    and prev.get('mtime') == st.st_mtime
                    and isinstance(prev.get('hash'), str)
                    and prev.get('hash')):
                file_hash = prev['hash']
            else:
                file_hash = _file_hash(p)
        except OSError:
            # A transient read error must not drop a note that is already indexed:
            # keep its previous record so its rows survive until the next run.
            if isinstance(prev, dict) and isinstance(prev.get('hash'), str):
                current_files[key] = prev
            continue
        current_files[key] = {'size': st.st_size, 'mtime': st.st_mtime, 'hash': file_hash}

    if do_full:
        old_meta, old_emb, old_files = [], None, {}
        kept_mask = [False] * len(stored.meta) if stored else []
        changed_or_new = set(current_files)
    else:
        # Older manifests also cached short notes for which they wrote no rows.
        indexed_paths = {m['path'] for m in old_meta}
        unchanged = {path for path in indexed_paths & current_files.keys()
                     if old_files.get(path, {}).get('hash') == current_files[path]['hash']}
        changed_or_new = set(current_files) - unchanged
        kept_mask = [m['path'] in unchanged for m in old_meta]
        old_meta = [m for m, keep in zip(old_meta, kept_mask) if keep]
        old_emb = old_emb[np.array(kept_mask, dtype=bool)] if old_emb is not None else None

    new_meta, new_texts = [], []
    for p in notes:
        if str(p) in changed_or_new:
            m, t = _chunk_note(p)
            new_meta.extend(m)
            new_texts.extend(t)

    new_emb = _embed(encoder, new_texts) if new_texts else None

    meta = old_meta + new_meta
    if old_emb is not None and new_emb is not None:
        emb = np.vstack([old_emb, new_emb]).astype('float32')
    elif new_emb is not None:
        emb = new_emb.astype('float32')
    elif old_emb is not None:
        emb = old_emb.astype('float32')
    else:
        emb = None

    # Zero chunks: never replace a good index with empty files, and never write a
    # (0, 0) array that later crashes incremental re-index / recall (issue #130).
    if not meta:
        kept = bool(stored.meta) if stored else _existing_index_nonempty(emb_path, meta_path)
        return {'chunks': 0, 'files': 0, 'new_texts': 0, 'skipped': len(notes),
                'kept_existing': kept}

    # The same notes can be indexed from a parent folder without re-embedding any of them.
    manifest = {'settings': settings, 'files': current_files, 'vault_root': notes_dir.as_posix()}
    if stored:
        vec_store.update(out_dir, stored, kept_mask, new_emb, new_meta, json.dumps(manifest, indent=2))
    else:
        manifest['rows'] = row_check.seal(emb, meta)
        # Finish every write on the same filesystem before replacing any published file.
        with TemporaryDirectory(prefix='.brain-index-', dir=out_dir) as directory:
            staged = Path(directory)
            np.save(staged / emb_path.name, emb)
            (staged / meta_path.name).write_bytes(pickle.dumps(meta))
            (staged / manifest_path.name).write_text(json.dumps(manifest, indent=2), encoding='utf-8')
            if vec_store.exists(out_dir):
                raise vec_store.StoreError('%s appeared during this run (sgm-vectors --apply), and recall now reads '
                                           'that file. Nothing was written; run sgm-index again.'
                                           % vec_store.db_file(out_dir))
            # Publish the manifest last so readers still reject mixed generations.
            for destination in (emb_path, meta_path, manifest_path):
                (staged / destination.name).replace(destination)

    files = len({m['path'] for m in meta})
    return {'chunks': len(meta), 'files': files, 'new_texts': len(new_texts),
            'skipped': len(notes) - files, 'kept_existing': False}


def _existing_index_nonempty(emb_path, meta_path):
    """True when the on-disk index already has at least one row."""
    try:
        if not emb_path.exists() or not meta_path.exists():
            return False
        meta = pickle.loads(meta_path.read_bytes())
        emb = np.load(emb_path)
        return (isinstance(meta, list) and len(meta) > 0
                and getattr(emb, 'ndim', 0) == 2 and emb.shape[0] > 0)
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(prog='sgm-index', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('notes_dir', nargs='?')
    ap.add_argument('--full', action='store_true',
                    help='force a complete rebuild, ignoring the manifest')
    ap.add_argument('--rerank', action='store_true',
                    help='also download the reranker model now (about 0.5 GB, [lite] backend), '
                         'so the first `sgm-ask --rerank` does not download it inside the call')
    ap.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    args = ap.parse_args()
    if not args.notes_dir:
        print(__doc__); return
    notes_dir = Path(args.notes_dir)
    # Refuse before touching BRAIN_INDEX_DIR: a typo must not wipe a good index.
    if not notes_dir.is_dir():
        print('notes directory not found: %s' % notes_dir, file=sys.stderr)
        raise SystemExit(1)
    out_dir = Path(os.getenv('BRAIN_INDEX_DIR', 'index'))

    try:
        result = build_index(notes_dir, out_dir=out_dir, full=args.full)
    except vec_store.StoreError as exc:
        print('sgm-index: %s' % exc, file=sys.stderr)
        raise SystemExit(1)
    skipped = result.get('skipped', 0)
    skip_summary = (' (%d %s skipped: empty or unreadable)' %
                    (skipped, 'note' if skipped == 1 else 'notes')) if skipped else ''
    if result['chunks'] == 0:
        kept = '; existing index kept' if result.get('kept_existing') else ''
        print('no indexable .md notes found under %s%s%s' % (notes_dir, skip_summary, kept),
              file=sys.stderr)
        raise SystemExit(1)
    if _ba.backend() == 'onnx':
        # Have the recall models on disk before an MCP client asks: a download inside the
        # first recall can run into the client's tool timeout. An unchanged index loads no
        # encoder, so the embedding model is fetched here too. The reranker (~0.5 GB) is
        # fetched only with --rerank or SGM_RERANK=1, the switch that makes recall use it.
        try:
            _ba._onnx().prefetch(rerank=args.rerank or _ba.rerank_enabled(argv=[]))
        except Exception as exc:              # offline: the first recall fetches what is missing
            print('models not prefetched (%s); the first recall will fetch what is missing' % type(exc).__name__)
    elif args.rerank:
        print('--rerank downloads the reranker ahead of time only with the [lite] backend; '
              'on torch the first `sgm-ask --rerank` downloads it', file=sys.stderr)
    print('indexed %d chunks from %d files%s -> %s' %
          (result['chunks'], result['files'], skip_summary, out_dir))


if __name__ == '__main__':
    main()
