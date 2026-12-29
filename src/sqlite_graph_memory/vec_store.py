# -*- coding: utf-8 -*-
"""vec_store.py: keep the index in one SQLite file instead of a .npy, a pickle and a manifest.

WHY.
  * A pickle can run code when it is opened. That is fine for a file you wrote yourself and not
    for an index folder that came from a colleague, a sync service or a download. Here the
    descriptions are JSON text and the vectors are plain bytes, so reading them runs nothing.
  * Two files can come apart (see row_check.py). Here a vector and its description are one row,
    and a run of sgm-index is one transaction: a crash leaves the previous index, whole.
  * Changing one note rewrites one note's rows, not the whole matrix.

HOW TO TURN IT ON. `sgm-vectors --to-sqlite` shows what it would do, `--apply` writes
`_brain_vec.sqlite` in the index folder. From then on the FILE is the switch: sgm-index,
sgm-ask, the MCP server and sgm-doctor use it whenever it is there, so two programs with
different environments cannot end up on different indexes. The old files are not touched, and
nothing updates them any more. To go back, delete `_brain_vec.sqlite` (and
`_brain_vec.sqlite-journal` if a crash left one) and run sgm-index.

WHAT IT DOES NOT CHANGE. Search still loads every vector into memory and compares them all, in
the same row order, so results are the same bytes. This is a plain table, not a vector index:
no sqlite-vec, no approximate search.

LIMITS. Loading is slower than np.load (docs/sqlite-vectors.md has the numbers). A damaged file
is reported, but SQLite does not checksum its pages, so a flipped bit inside a vector is not
noticed. Do not let a sync tool copy the file while sgm-index is running.
"""
import argparse
import io
import json
import os
import pickle
import sqlite3
import sys
import tempfile
import uuid
from contextlib import closing
from pathlib import Path

DB_NAME = '_brain_vec.sqlite'
VERSION = '1'          # layout of the file; a file with another version is refused, not guessed at
BUSY_SECONDS = 10      # how long to wait for another program that holds the file


class StoreError(RuntimeError):
    """The SQLite index is there and cannot be used. The text names the file and the reason."""


class Stored:
    """One loaded index: `emb` (float32 matrix), `meta` (list of dicts), `rows` (their row ids),
    `manifest` (the JSON text sgm-index keeps about the notes) and `generation` (changes on every
    write, so a writer can tell that somebody else wrote in the meantime)."""

    def __init__(self, emb, meta, rows, manifest, generation):
        self.emb, self.meta, self.rows = emb, meta, rows
        self.manifest, self.generation = manifest, generation


def _row_check():
    try:
        from sqlite_graph_memory import row_check
    except ImportError:                       # run as a loose script next to row_check.py
        import row_check
    return row_check


def db_file(index_dir):
    """Path of the SQLite index in this folder. Does not check that the file is there."""
    return Path(index_dir) / DB_NAME


def exists(index_dir):
    """True when this index folder keeps its vectors in SQLite.

    A link that leads nowhere counts: the index is meant to be there, and using the old files
    instead would be a silent switch. StoreError when the folder cannot be looked into, because
    Path.exists() answers False or raises for that, depending on the Python version.
    """
    try:
        os.lstat(str(db_file(index_dir)))
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as e:
        raise StoreError('cannot look into the index folder %s (%s: %s). Check access to it.'
                         % (index_dir, type(e).__name__, e.strerror)) from e
    return True


def _uri(path):
    """An absolute path as a URI that SQLite accepts.

    A Windows network path (also behind a mapped drive) becomes file://server/share/..., and
    SQLite refuses a server name there; with two more slashes it is a plain path again.
    """
    uri = path.as_uri()
    return uri if uri.startswith('file:///') else 'file:////' + uri[len('file://'):]


def _open(path):
    """Open an existing file; never create one. Transactions are begun by hand.

    `mode=rw`, not `ro`: after a crash SQLite has to roll the unfinished write back first.
    """
    return sqlite3.connect(_uri(Path(path).resolve()) + '?mode=rw', uri=True,
                           timeout=BUSY_SECONDS, isolation_level=None)


def _unusable(path, why):
    return StoreError('cannot use the SQLite index %s: %s. If another program is using it, try '
                      'again. If it is damaged, move it (and its -journal file, if there is one) out of '
                      'the folder and run sgm-index.'
                      % (path, why))


def _pack(m):
    # surrogatepass: a file name that is not valid UTF-8 reaches Python as lone surrogates.
    return json.dumps(m, ensure_ascii=False, separators=(',', ':')).encode('utf-8', 'surrogatepass')


def _unpack(blob):
    return json.loads(bytes(blob).decode('utf-8', 'surrogatepass'))


def _info(con, path):
    info = dict(con.execute('SELECT k, v FROM info'))
    if info.get('version') != VERSION:
        raise _unusable(path, 'its layout version is %r and this release reads %r'
                        % (info.get('version'), VERSION))
    return info


def _load_file(path):
    """Read one store file -> Stored. Raises StoreError for anything that is not a whole index."""
    import numpy as np
    try:
        with closing(_open(path)) as con:
            con.execute('BEGIN')              # one snapshot for the info table and the rows
            info = _info(con, path)
            rows, vecs, meta = [], [], []
            for row, vec, m in con.execute('SELECT row, vec, meta FROM chunks ORDER BY row'):
                rows.append(row)
                vecs.append(vec)
                meta.append(_unpack(m))
        dim, n = int(info['dim']), int(info['n'])
    except (sqlite3.Error, KeyError, ValueError, TypeError) as e:
        raise _unusable(path, '%s: %s' % (type(e).__name__, str(e)[:160])) from e
    if len(rows) != n:
        raise _unusable(path, 'it should hold %d rows and holds %d' % (n, len(rows)))
    bad = [r for r, v in zip(rows, vecs) if len(v) != 4 * dim]
    if bad:
        raise _unusable(path, 'row %d has a vector of the wrong size' % bad[0])
    # astype makes a writable copy in this machine's byte order; the file is always little-endian.
    emb = np.frombuffer(b''.join(vecs), dtype='<f4').reshape(n, dim).astype('float32')
    return Stored(emb, meta, rows, info.get('manifest') or '', info.get('generation'))


def load(index_dir):
    """The index kept in SQLite in this folder -> Stored, rows in the order sgm-index wrote them."""
    return _load_file(db_file(index_dir))


def manifest_bytes(index_dir):
    """The note manifest of this index, wherever it is kept. FileNotFoundError when there is none."""
    if not exists(index_dir):
        return (Path(index_dir) / '_brain_e5_manifest.json').read_bytes()
    path = db_file(index_dir)
    try:
        with closing(_open(path)) as con:
            text = _info(con, path).get('manifest')
    except sqlite3.Error as e:
        raise _unusable(path, '%s: %s' % (type(e).__name__, str(e)[:160])) from e
    if not text:
        raise FileNotFoundError('no manifest in %s' % path)
    return text.encode('utf-8')


def _insert(con, first, emb, meta):
    import numpy as np
    vecs = np.ascontiguousarray(emb, dtype='<f4')
    con.executemany('INSERT INTO chunks(row, vec, meta) VALUES (?,?,?)',
                    ((first + i, vecs[i].tobytes(), _pack(m)) for i, m in enumerate(meta)))


def _set_info(con, dim, manifest):
    n = con.execute('SELECT count(*) FROM chunks').fetchone()[0]
    con.executemany('INSERT OR REPLACE INTO info VALUES (?,?)', [
        ('version', VERSION), ('dim', str(int(dim))), ('n', str(n)),
        ('manifest', manifest), ('generation', uuid.uuid4().hex)])


def update(index_dir, old, keep, new_emb, new_meta, manifest):
    """Write one sgm-index run: drop the rows of `old` not marked in `keep`, append the new ones.

    One transaction, so a reader sees the index before or after and never in between. Raises
    StoreError when the file changed since `old` was loaded: two runs at once would otherwise
    each write half of an index.
    """
    path = db_file(index_dir)
    dim = new_emb.shape[1] if new_meta else old.emb.shape[1]
    try:
        with closing(_open(path)) as con:
            con.execute('BEGIN IMMEDIATE')
            try:
                if _info(con, path).get('generation') != old.generation:
                    raise StoreError('%s was changed by another sgm-index during this run. Nothing '
                                     'was written; run sgm-index again.' % path)
                con.executemany('DELETE FROM chunks WHERE row=?',
                                ((r,) for r, k in zip(old.rows, keep) if not k))
                if new_meta:
                    last = con.execute('SELECT coalesce(max(row), -1) FROM chunks').fetchone()[0]
                    _insert(con, last + 1, new_emb, new_meta)
                _set_info(con, dim, manifest)
                con.execute('COMMIT')
            except BaseException:
                if con.in_transaction:
                    con.execute('ROLLBACK')
                raise
    except sqlite3.Error as e:
        raise _unusable(path, '%s: %s' % (type(e).__name__, str(e)[:160])) from e


class _PlainUnpickler(pickle.Unpickler):
    """Reads lists, dicts, strings and numbers. Anything that would import or call code is refused."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError('it asks to load %s.%s, and chunk descriptions never need '
                                     'code' % (module, name))


def load_meta_pickle(data):
    """Read a chunk-metadata pickle without allowing imports or code execution."""
    return _PlainUnpickler(io.BytesIO(data)).load()


def _read_files(index_dir):
    """The .npy/.pkl index -> (emb, meta, manifest text). StoreError if it is not safe to copy."""
    import numpy as np
    d = Path(index_dir)
    emb_path, meta_path = d / '_brain_e5.npy', d / '_brain_e5_meta.pkl'
    try:
        emb = np.load(emb_path)
        meta = load_meta_pickle(meta_path.read_bytes())
    except FileNotFoundError as e:
        raise StoreError('no index to convert: %s is missing. Run sgm-index first.' % e.filename) from e
    except Exception as e:                    # pickle and numpy raise many types on a bad file
        raise StoreError('cannot read the index in %s (%s: %s)' % (d, type(e).__name__, str(e)[:160])) from e
    if emb.ndim != 2 or emb.dtype != np.dtype('float32') or not isinstance(meta, list) or not meta:
        raise StoreError('the index in %s is not a non-empty float32 matrix with a list of '
                         'descriptions. Run sgm-index --full first.' % d)
    rc = _row_check()
    manifest, warning = rc.read_manifest(emb_path)
    why = warning or rc.problem(emb, meta, manifest)
    if why:
        raise StoreError('not converting the index in %s: %s. Run sgm-index first.' % (d, why))
    return emb, meta, json.dumps(manifest, indent=2) if manifest else ''


def migrate(index_dir, apply=False):
    """Copy the .npy/.pkl index into SQLite. -> {'rows', 'dim', 'path', 'written'}.

    Without `apply` it only reads. With it, the copy is built under a temporary name, read back,
    compared with the original byte for byte, and only then given its real name. The original
    files are never changed, so they are the backup.
    """
    import numpy as np
    path = db_file(index_dir)
    if exists(index_dir):
        raise StoreError('%s is already there; sgm-index and sgm-ask are using it' % path)
    journal = Path(str(path) + '-journal')
    if os.path.lexists(str(journal)):
        # SQLite would replay it into the new file and overwrite rows with somebody else's.
        raise StoreError('%s was left by an interrupted run of an SQLite index that is no longer here, '
                         'and would damage a new one. Move it to where that index is now, or delete it if '
                         'that index is gone. Then run this again.' % journal)
    emb, meta, manifest = _read_files(index_dir)
    result = {'rows': len(meta), 'dim': int(emb.shape[1]), 'path': str(path), 'written': bool(apply)}
    if not apply:
        return result
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(prefix=DB_NAME + '.', suffix='.tmp', dir=str(index_dir))
        os.close(fd)
        with closing(sqlite3.connect(tmp, isolation_level=None)) as con:
            con.execute('BEGIN')
            con.execute('CREATE TABLE info(k TEXT PRIMARY KEY, v TEXT)')
            con.execute('CREATE TABLE chunks(row INTEGER PRIMARY KEY, vec BLOB NOT NULL, meta BLOB NOT NULL)')
            _insert(con, 0, emb, meta)
            _set_info(con, emb.shape[1], manifest)
            con.execute('COMMIT')
        back = _load_file(tmp)
        if back.meta != meta or back.emb.tobytes() != np.ascontiguousarray(emb).tobytes():
            raise StoreError('the SQLite copy does not read back as the original, so it was not '
                             'installed. The index is unchanged.')
        if exists(index_dir):                 # another conversion was faster; it may be in use already
            raise StoreError('%s appeared during the conversion, so it was not replaced' % path)
        os.replace(tmp, str(path))
        tmp = None
    except (OSError, sqlite3.Error, TypeError) as e:
        raise StoreError('could not write %s (%s: %s). The index is unchanged.'
                         % (path, type(e).__name__, str(e)[:160])) from e
    finally:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    return result


def main(argv=None):
    """sgm-vectors: say where this index keeps its vectors, or convert it. Exit 0 ok, 1 refused."""
    ap = argparse.ArgumentParser(prog='sgm-vectors', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('index_dir', nargs='?', default=os.getenv('BRAIN_INDEX_DIR', 'index'),
                    help='index folder (default: BRAIN_INDEX_DIR or ./index)')
    ap.add_argument('--to-sqlite', action='store_true',
                    help='convert the .npy/.pkl index; only shows the plan unless --apply is given')
    ap.add_argument('--apply', action='store_true', help='with --to-sqlite: write the file')
    args = ap.parse_args(argv)
    if args.apply and not args.to_sqlite:
        ap.error('--apply needs --to-sqlite')
    d = Path(args.index_dir)
    for s in (sys.stdout, sys.stderr):        # a folder name must not crash a Windows console
        try:
            s.reconfigure(encoding='utf-8', errors='backslashreplace')
        except Exception:                     # replaced by an object without encodings
            pass
    try:
        if args.to_sqlite:
            r = migrate(d, apply=args.apply)
            print('%s %d rows of %d numbers -> %s' % ('copied and compared' if r['written'] else 'would copy',
                                                      r['rows'], r['dim'], r['path']))
            print('The .npy, .pkl and manifest files stay as they are.' if r['written']
                  else 'Nothing was written. Add --apply to do it.')
        elif exists(d):
            s = load(d)
            print('SQLite: %s, %d rows of %d numbers, %.1f MB' % (
                db_file(d), len(s.meta), s.emb.shape[1], db_file(d).stat().st_size / 1e6))
            if (d / '_brain_e5.npy').exists():
                print('The older .npy/.pkl files next to it are not used and not updated.')
        else:
            emb, meta, _ = _read_files(d)
            print('files: %s, %d rows of %d numbers' % (d / '_brain_e5.npy', len(meta), emb.shape[1]))
    except StoreError as e:
        print('sgm-vectors: %s' % e, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
