# -*- coding: utf-8 -*-
"""lexical.py: an exact-word lane next to the dense index (SQLite FTS5, BM25). Off by default.

WHY. A dense embedder places a query by meaning, so `ERR-4012` and `ERR-4021` are nearly
the same point to it. Names, ticket numbers, part codes and script names are what BM25 is
good at: a rare token either is in the note or is not. The two rankings are combined by
POSITION (Reciprocal Rank Fusion), never by score, because a cosine and a BM25 value have
no common scale.

WHAT IT WRITES. One derived file, `_brain_lex.sqlite`, next to the dense index. It is a
contentless FTS5 table: tokens and positions, no second copy of the note text. Row `n` is
row `n` of the chunk metadata, and the file carries a fingerprint of that metadata, so a
lane built for an older index is rebuilt instead of pointing at the wrong notes. Delete the
file at any time; the next `--lex` recall builds it again. Notes are only read.

WHAT IT DOES NOT DO. No stemming (`invoices` does not match `invoice`), no typo tolerance,
no segmentation of languages written without spaces. A word that occurs in more than
RARE_NOTES notes gets no vote: it is not what dense search misses. A damaged file is rebuilt; any
other failure (no FTS5 in this Python's SQLite) leaves recall in the order it had.

Turn it on with `sgm-ask --lex` or SGM_LEX=1; score it with `eval/run_eval.py --lex`.
"""
import hashlib
import os
import sqlite3
import stat
import sys
import tempfile
import unicodedata
from contextlib import closing
from pathlib import Path

DB_NAME = '_brain_lex.sqlite'
VERSION = '1'          # bump when the table layout or tokenizer changes: old files are rebuilt
LEX_FILES = 60         # how many notes the lane may nominate, same width as the dense pool
TITLE_WEIGHT = 2.0     # a hit in the note's name counts double against its body
# A term found in more notes than this is a common word and gets no vote. On bench/vault (250
# questions, seed 42) limits of 3 and 4 cost bridge 0.008 nDCG@12 against plain graph recall, 5
# cost 0.029, and no limit at all took it from 0.311 to 0.218. See docs/exact-words.md.
RARE_NOTES = 3
MAX_WORDS = 64         # a pasted page as a query: enough words to rank by, bounded work
# RRF constant for two lists. Small on purpose: at the usual 60, second place in both lists
# beats first place in one, which is exactly the note this lane exists to lift.
RRF_K = 5


def _chunk_note(path):
    """The indexer's own chunking of one note, so this lane splits text exactly as sgm-index does."""
    try:
        from sqlite_graph_memory.index_notes import _chunk_note as f
    except ImportError:                       # run as a loose script next to index_notes.py
        from index_notes import _chunk_note as f
    return f(Path(path))


def _manifest_bytes(index_dir):
    """The indexer's manifest, from its file or from the SQLite index if the folder has one."""
    try:
        from sqlite_graph_memory.vec_store import manifest_bytes as f
    except ImportError:                       # run as a loose script next to vec_store.py
        from vec_store import manifest_bytes as f
    return f(index_dir)


def fingerprint(meta, db_path):
    """Identity of the index this lane was built for: chunk order, paths, snippets and manifest.

    The manifest next to the index holds a hash of every note. It is needed because an edit past
    a chunk's first 600 characters leaves the metadata exactly as it was.
    """
    h = hashlib.sha256()
    try:
        h.update(_manifest_bytes(Path(db_path).parent))
    except FileNotFoundError:
        pass                        # no manifest: the metadata alone identifies the index
    for m in meta:
        h.update(('%s\0%s\0' % (m['path'], m.get('snippet', ''))).encode('utf-8', 'surrogatepass'))
    return h.hexdigest()


def full_texts(meta):
    """-> (text per chunk, chunks that fell back to their snippet, notes that could not be read).

    The metadata keeps only the first 600 characters of a 1200-character chunk, and a code in
    the second half must still be findable, so the note is cut again with the indexer's own
    chunker. If the note changed since `sgm-index` the pieces no longer line up; that note
    then contributes its stored snippets rather than text from the wrong chunk.
    """
    rows = {}
    for i, m in enumerate(meta):
        rows.setdefault(m['path'], []).append(i)
    out, fell_back, unread = [''] * len(meta), 0, 0
    for path, idxs in rows.items():
        try:
            now, texts = _chunk_note(path)
        except Exception:
            now, texts = [], []
        if [m['snippet'] for m in now] == [meta[i].get('snippet', '') for i in idxs]:
            for i, t in zip(idxs, texts):
                out[i] = t[len('passage: '):]
        else:
            fell_back += len(idxs)
            # Judged by this very read, not by trying again: a second try may succeed.
            unread += not now and not _gone_or_empty(path)
            for i in idxs:
                out[i] = meta[i].get('snippet', '')
    return out, fell_back, unread


def _gone_or_empty(path):
    """True when the note was deleted, moved or emptied: only sgm-index can put that right."""
    try:
        info = os.stat(path)
        # Directories also report zero bytes on Windows. They are unreadable as notes.
        return stat.S_ISREG(info.st_mode) and info.st_size == 0
    except FileNotFoundError:
        return True
    except OSError:
        return False


def build(meta, db_path):
    """Build the lane for `meta`, save it to `db_path`, return an open in-memory connection.

    Built in memory and moved into place whole, so an interrupted build never leaves a half
    file. Not being able to save (read-only folder, file open elsewhere on Windows) costs a
    rebuild next time and nothing now.
    """
    texts, fell_back, unread = full_texts(meta)
    con = sqlite3.connect(':memory:')
    con.execute("CREATE VIRTUAL TABLE chunks USING fts5(title, body, content='', "
                "tokenize='unicode61 remove_diacritics 2')")
    con.execute('CREATE TABLE info(k TEXT PRIMARY KEY, v TEXT)')
    con.executemany('INSERT INTO chunks(rowid, title, body) VALUES (?,?,?)',
                    ((i, str(m.get('title') or ''), texts[i]) for i, m in enumerate(meta)))
    con.executemany('INSERT INTO info VALUES (?,?)',
                    [('version', VERSION), ('fingerprint', fingerprint(meta, db_path))])
    con.commit()
    if fell_back:
        sys.stderr.write('lexical lane: %d of %d chunks are searchable by their first 600 characters '
                         'only, because their notes changed, moved or cannot be read since sgm-index\n'
                         % (fell_back, len(meta)))
    # A note that could not be read is a passing state. Saved, it would hide that note's words until the next
    # sgm-index, because the saved lane still matches the index once the note opens again.
    if unread:
        sys.stderr.write('lexical lane: %d note(s) could not be opened, so it is not saved and will '
                         'be rebuilt next time; check access to them\n' % unread)
    elif fell_back < len(meta):     # nothing readable = wrong folder, not a state worth keeping
        _save(con, Path(db_path))
    return con


def _save(con, db_path):
    """Write the in-memory table to `db_path` in one step; on failure warn and keep going."""
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(prefix=db_path.name + '.', suffix='.tmp', dir=str(db_path.parent))
        os.close(fd)
        with closing(sqlite3.connect(tmp)) as disk:
            con.backup(disk)
        os.replace(tmp, str(db_path))
    except Exception as e:
        sys.stderr.write('lexical lane not saved (%s); it will be rebuilt next time\n' % str(e)[:140])
        try:
            if tmp:
                os.unlink(tmp)
        except OSError:
            pass


def connect(meta, db_path):
    """The saved lane if it belongs to this `meta`, otherwise a fresh build."""
    try:
        from sqlite_graph_memory.vec_store import _uri
    except ImportError:                       # run as a loose script next to vec_store.py
        from vec_store import _uri
    db_path = Path(db_path)
    if db_path.exists():
        con = None
        try:
            con = sqlite3.connect(_uri(db_path.resolve()) + '?mode=ro', uri=True)
            info = dict(con.execute('SELECT k, v FROM info'))
            if info.get('version') == VERSION and info.get('fingerprint') == fingerprint(meta, db_path):
                return con
        except sqlite3.Error:
            pass                    # damaged or not ours: rebuild below
        if con is not None:
            con.close()
    return build(meta, db_path)


def query_terms(query):
    """Free text -> list of FTS5 string terms, quoted.

    Raw text cannot be passed to MATCH: quotes, `-`, `*`, NEAR and OR are FTS5 syntax, so
    `ERR-4012` alone is a syntax error. A word with inner punctuation is asked for twice, as a
    phrase (`ERR-4012` = err directly followed by 4012) and in parts, so the exact code
    outranks its siblings.
    """
    terms = []
    # NFC: a combining accent is not alphanumeric and would cut the word in two below.
    query = unicodedata.normalize('NFC', query or '')
    for word in query.lower().split()[:MAX_WORDS]:
        parts = ''.join(c if c.isalnum() else ' ' for c in word).split()
        if len(parts) > 1:
            terms.append(' '.join(parts))
        terms += [p for p in parts if len(p) > 1]
    return ['"%s"' % t for t in dict.fromkeys(terms)]


def _is_rare(con, term, meta):
    """True when `term` occurs in 1..RARE_NOTES notes. Stops reading as soon as it is common."""
    notes = set()
    for (i,) in con.execute('SELECT rowid FROM chunks WHERE chunks MATCH ?', (term,)):
        notes.add(meta[i]['path'])
        if len(notes) > RARE_NOTES:
            return False
    return bool(notes)


def search(query, meta, db_path, limit=LEX_FILES):
    """-> best chunk index of each matching note, best note first. [] when nothing matches.

    Only rare terms are searched. Words that occur in many notes are what dense search already
    handles, and letting them vote here pushes linked notes out of a graph recall.
    """
    terms = query_terms(query)
    if not terms or not meta:
        return []
    try:
        with closing(connect(meta, db_path)) as con:
            return _ranked(con, terms, meta, limit)
    except sqlite3.DatabaseError:
        # The saved file opened but its FTS5 part is damaged. Rebuild once, or every later
        # recall would fail the same way until someone deletes the file.
        with closing(build(meta, db_path)) as con:
            return _ranked(con, terms, meta, limit)


def _ranked(con, terms, meta, limit):
    """Best chunk of each note matching a rare term, by BM25."""
    rare = [t for t in terms if _is_rare(con, t, meta)]
    if not rare:
        return []
    out, seen = [], set()
    for (i,) in con.execute('SELECT rowid FROM chunks WHERE chunks MATCH ? '
                            'ORDER BY bm25(chunks, ?, 1.0), rowid',
                            (' OR '.join(rare), TITLE_WEIGHT)):
        path = meta[i]['path']
        if path not in seen:
            seen.add(path)
            out.append(i)
            if len(out) >= limit:
                break
    return out


def fuse(ranked, lex, meta, scores, k=RRF_K):
    """Merge a ranked [(chunk, score)] list with the lane's chunk list -> the same shape.

    Notes, not chunks, are merged: one note is one result. It is shown by the chunk from the
    list that ranked it higher, so a note found by a code shows the passage with the code.
    `scores` supplies the displayed score of a chunk only the lane found; order comes from
    ranks alone, which is why scores in the output need not be descending.
    """
    if not lex:
        return list(ranked)
    best, total = {}, {}
    for lst in ([i for i, _ in ranked], lex):
        for rank, i in enumerate(lst):
            path = meta[i]['path']
            total[path] = total.get(path, 0.0) + 1.0 / (k + rank + 1)
            if path not in best or rank < best[path][0]:
                best[path] = (rank, i)
    scores = {**scores, **dict(ranked)}
    order = sorted(total, key=lambda p: -total[p])     # stable: ties keep the ranked list's order
    return [(best[p][1], scores[best[p][1]]) for p in order]
