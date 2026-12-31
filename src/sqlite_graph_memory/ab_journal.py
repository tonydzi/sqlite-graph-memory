# -*- coding: utf-8 -*-
"""sgm-ab -- which search helped: plain or graph? Reads the journal of `sgm-ask --ab --journal`.

    sgm-ask --ab --journal "question"      run both searches and keep both lists (or SGM_AB_JOURNAL=1)
    sgm-ab used <run> "<note>"             the note that answered the question; "none" if none did
    sgm-ab open                            runs with no named note yet: number, time, question
    sgm-ab report                          how often each search had that note
    sgm-ab --help | --version

`sgm-ask --ab` alone logs how many notes the graph added (table ab_recall). That says the lists
differ, not which one was useful. The journal adds both lists, and you name the note you used. You
are not asked which search was better: the lists decide that.

WHAT IS STORED, in the SQLite file TURNSTATE_DB (default ./turnstate.db), tables ab_journal and
ab_used: the time, your question as typed, path and title of up to 12 notes per search, the notes
that could not be read, and the note you named. No note text. Nothing is sent anywhere.

A run is left out of the comparison when a note the graph search had to follow could not be read, or
when the graph search failed: its list is then too short for a reason that is not the graph.

Exit code: 0 ok, 1 no journal yet, 2 bad call or a journal that could not be read or written.
"""
import json
import os
import sqlite3
import sys
import time
import unicodedata
from pathlib import Path

SCHEMA = (
    """CREATE TABLE IF NOT EXISTS ab_journal(
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, query TEXT,
        plain TEXT, graph TEXT, unread TEXT, failed TEXT)""",
    """CREATE TABLE IF NOT EXISTS ab_used(
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, run INTEGER, path TEXT)""",
)


def _brain_ask():
    """The brain_ask module, imported late because it imports this one back."""
    try:
        from sqlite_graph_memory import brain_ask
    except ImportError:                       # run as loose scripts in one folder
        import brain_ask
    return brain_ask


def record(db, query, meta, plain, graph, unread, failures=()):
    """Store one A/B run; -> (run number, [(name, reason) of notes that could not be read]).

    `plain` and `graph` are the two [(chunk, score)] lists as printed. `unread` is {chunk: reason}
    from the graph search itself. The notes are not opened again here: one that was locked during the
    search can be readable by now. Raises sqlite3.Error or OSError; the caller says so."""
    ba = _brain_ask()
    root = ba.vault_root(meta)
    if not root and len(meta) == 1:           # vault_root needs two paths to see what they share
        root = Path(meta[0]['path']).parent.as_posix()

    def name(i):
        """Path inside the notes folder, so the journal does not hold the path of your home folder."""
        path = Path(meta[i]['path']).as_posix()
        return path[len(root):].lstrip('/') if root and path.startswith(root + '/') else path

    unread = [(name(i), why) for i, why in unread.items()]
    lists = [json.dumps([[name(i), meta[i]['title']] for i, _ in arm], ensure_ascii=False)
             for arm in (plain, graph)]
    con = sqlite3.connect(str(db), timeout=3.0)
    try:
        with con:
            for table in SCHEMA:
                con.execute(table)
            run = con.execute('INSERT INTO ab_journal(ts,query,plain,graph,unread,failed) VALUES(?,?,?,?,?,?)',
                              (time.strftime('%Y-%m-%d %H:%M:%S'), query, lists[0], lists[1],
                               json.dumps([n for n, _ in unread], ensure_ascii=False), '; '.join(failures))).lastrowid
    finally:
        con.close()
    return run, unread


class NoJournal(Exception):
    """There is no file, or no journal table in it. Not an error: nobody turned it on yet."""


def _open(db, mode):
    """Connection to an existing file. sqlite3.connect alone would create an empty one."""
    if not Path(db).exists():
        raise NoJournal('no journal at %s; make one with: sgm-ask --ab --journal "question"' % db)
    con = sqlite3.connect(Path(db).resolve().as_uri() + '?mode=' + mode, uri=True, timeout=3.0)
    try:
        if not con.execute("SELECT 1 FROM sqlite_master WHERE name='ab_journal'").fetchone():
            raise NoJournal('%s has no journal yet; make one with: sgm-ask --ab --journal "question"' % db)
    except Exception:
        con.close()
        raise
    return con


def _arm(text, run):
    """One stored list -> [(path, title)]. Raises ValueError naming the run if the row is damaged."""
    try:
        pairs = [(path, title) for path, title in json.loads(text)]
        if all(isinstance(x, str) for pair in pairs for x in pair):
            return pairs
    except (TypeError, ValueError):
        pass
    raise ValueError('run %s in the journal is damaged' % run)


def _matches(path, title, wanted):
    """Does `wanted` name this note: its path, its file name or its title, .md optional?"""
    ba = _brain_ask()
    path, title, want = (ba._normalize_target(unicodedata.normalize('NFC', x)) for x in (path, title, wanted))
    return want in (path, path.rsplit('/', 1)[-1], title)


def used(db, run, note, *, warn=False):
    """Remember which note answered run `run`. Returns the stored path ('' for none).

    Raises ValueError when the run is unknown, or the name fits no note or several notes of its lists.
    With warn=True, report why a recorded note will not count in the comparison."""
    con = _open(db, 'rw')
    try:
        row = con.execute('SELECT plain, graph, unread, failed FROM ab_journal WHERE id=?', (run,)).fetchone()
        if row is None:
            raise ValueError('no run %d in the journal' % run)
        path = ''
        if note.strip().lower() != 'none':
            notes = dict(pair for arm in row[:2] for pair in _arm(arm, run))
            exact = [p for p in notes if p == note]
            fits = exact or [p for p, title in notes.items() if _matches(p, title, note)]
            if len(fits) != 1:
                raise ValueError('%s in the lists of run %d: %s' % (
                    'more than one note fits "%s"' % note if fits else 'no note "%s"' % note, run,
                    ', '.join(fits or notes) + ('' if fits else '. If none of them answered, say none')))
            path = fits[0]
        with con:
            con.execute('INSERT INTO ab_used(ts,run,path) VALUES(?,?,?)',
                        (time.strftime('%Y-%m-%d %H:%M:%S'), run, path))
        if warn and (row[2] != '[]' or row[3]):
            reasons = []
            if row[2] != '[]':
                reasons.append('a note could not be read')
            if row[3]:
                reasons.append('the graph search failed')
            print('sgm-ab: run %d is left out of the report: %s' % (run, '; '.join(reasons)), file=sys.stderr)
        return path
    finally:
        con.close()


def open_runs(db):
    """-> [(run, time, question)] for runs nobody has named a note for yet, oldest first.

    Read-only: naming the note later is `used`. A journal with no ab_used table yet (no note
    was ever named) has every run open."""
    con = _open(db, 'ro')
    try:
        if con.execute("SELECT 1 FROM sqlite_master WHERE name='ab_used'").fetchone():
            rows = con.execute(
                'SELECT id, ts, query FROM ab_journal '
                'WHERE id NOT IN (SELECT run FROM ab_used) ORDER BY id').fetchall()
        else:
            rows = con.execute('SELECT id, ts, query FROM ab_journal ORDER BY id').fetchall()
    finally:
        con.close()
    return rows


def report(db):
    """-> counts over the whole journal. The last note named for a run counts."""
    con = _open(db, 'ro')
    try:
        rows = con.execute('SELECT id, plain, graph, unread, failed FROM ab_journal ORDER BY id').fetchall()
        named = dict(con.execute('SELECT run, path FROM ab_used ORDER BY id'))
    finally:
        con.close()
    c = dict.fromkeys(('runs', 'left_out', 'same_list', 'named', 'only_plain', 'only_graph',
                       'both', 'higher_plain', 'higher_graph', 'neither'), 0)
    for run, plain, graph, unread, failed in rows:
        c['runs'] += 1
        plain, graph = ([p for p, _ in _arm(arm, run)] for arm in (plain, graph))
        if failed or unread != '[]':
            c['left_out'] += 1
            continue
        c['same_list'] += plain == graph
        if run not in named:
            continue
        c['named'] += 1
        path = named[run]
        if path in plain and path in graph:
            c['both'] += 1
            c['higher_plain'] += plain.index(path) < graph.index(path)
            c['higher_graph'] += graph.index(path) < plain.index(path)
        else:
            c['only_plain' if path in plain else 'only_graph' if path in graph else 'neither'] += 1
    return c


def render(c):
    """The counts as text."""
    compared = c['runs'] - c['left_out']
    return '\n'.join([
        'runs in the journal          %d' % c['runs'],
        'left out                     %d   a note could not be read, or the graph search failed' % c['left_out'],
        'both lists were identical    %d of %d' % (c['same_list'], compared),
        'you named the note           %d of %d' % (c['named'], compared),
        '  only plain search had it   %d' % c['only_plain'],
        '  only graph search had it   %d' % c['only_graph'],
        '  both had it                %d   higher in plain %d, higher in graph %d'
        % (c['both'], c['higher_plain'], c['higher_graph']),
        '  neither had it             %d' % c['neither']])


def main(argv=None):
    """Command line entry. Returns the exit code listed at the top of this file."""
    args = sys.argv[1:] if argv is None else list(argv)
    for stream in (sys.stdout, sys.stderr):   # a note name must not crash a console that is not UTF-8
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')
    if '-h' in args or '--help' in args:
        print(__doc__)
        return 0
    if args == ['--version']:
        from sqlite_graph_memory import __version__
        print('sgm-ab %s' % __version__)
        return 0
    db = os.getenv('TURNSTATE_DB', 'turnstate.db')
    try:
        if args == ['open']:
            rows = open_runs(db)
            if not rows:
                print('no open runs: every run in the journal has a named note')
            for run, ts, query in rows:
                print('run %d  %s  %s' % (run, ts or '', ' '.join((query or '').split())))
            return 0
        if args == ['report']:
            print(render(report(db)))
            return 0
        if len(args) == 3 and args[0] == 'used' and args[1].isdecimal() and args[2].strip():
            path = used(db, int(args[1]), args[2], warn=True)
            print('run %s: %s' % (args[1], path or 'no note of either list answered'))
            return 0
    except NoJournal as e:
        print('sgm-ab: %s' % e, file=sys.stderr)
        return 1
    except (sqlite3.Error, OSError) as e:
        print('sgm-ab: cannot use the journal in %s: %s' % (db, e), file=sys.stderr)
        return 2
    except OverflowError:                     # a run number larger than SQLite can hold
        print('sgm-ab: no run %s in the journal' % args[1], file=sys.stderr)
        return 2
    except ValueError as e:
        print('sgm-ab: %s' % e, file=sys.stderr)
        return 2
    print('usage: sgm-ab used <run> "<note>|none"  or  sgm-ab report', file=sys.stderr)
    return 2


if __name__ == '__main__':
    sys.exit(main())
