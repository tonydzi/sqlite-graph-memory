# -*- coding: utf-8 -*-
"""The opt-in journal of sgm-ask --ab (ab_journal.py). No model: vectors are hand-made.

`answer` is about nothing in the question and is reached only over a link, so it lands in the graph
list and not in the plain one. That is the case the journal exists to show."""
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from sqlite_graph_memory import ab_journal, brain_ask as ba, index_notes  # noqa: E402


class Encoder:
    """Notes get the similarity written in them as `sim=0.9`; the question is the first axis."""

    def encode(self, texts, **_):
        sims = [1.0 if t.startswith('query') else float(t.split('sim=')[1].split()[0]) for t in texts]
        return np.array([[s, (1 - s * s) ** 0.5] for s in sims], dtype='float32')


@pytest.fixture
def ask(tmp_path, monkeypatch, capsys):
    """ask(*args) -> (stdout, stderr) of a real sgm-ask run over 71 invented notes."""
    notes = tmp_path / 'notes'
    (notes / 'sub').mkdir(parents=True)
    (notes / 'start.md').write_text('sim=0.95 The lamp plan. See [[answer]].', encoding='utf-8')
    (notes / 'sub' / 'answer.md').write_text('sim=0.05 Written in chalk.', encoding='utf-8')
    for k in range(69):
        (notes / ('filler-%02d.md' % k)).write_text('sim=%.3f filler' % (0.4 - k / 1000), encoding='utf-8')
    index_notes.build_index(notes, tmp_path / 'index', encoder=Encoder())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ba, 'INDEX_DIR', tmp_path / 'index')
    monkeypatch.setattr(ba, 'EMB', tmp_path / 'index' / '_brain_e5.npy')
    monkeypatch.setattr(ba, 'META', tmp_path / 'index' / '_brain_e5_meta.pkl')
    monkeypatch.setattr(ba, 'AB_DB', tmp_path / 'turnstate.db')
    monkeypatch.setattr(ba, 'pick_device', lambda: 'cpu')
    monkeypatch.setattr(ba, 'load_encoder', lambda dev=None: Encoder())
    monkeypatch.setenv('TURNSTATE_DB', str(tmp_path / 'turnstate.db'))
    for name in list(os.environ):
        if name.startswith('SGM_') or name in ('BRAIN_ANSWER_OUT', 'BRAIN_AB_JSON', 'BRAIN_TOPK_RETRIEVE'):
            monkeypatch.delenv(name)
    capsys.readouterr()

    def run(*args):
        monkeypatch.setattr(sys, 'argv', ['sgm-ask', *args, 'what is the lamp plan written in'])
        ba.main()
        return capsys.readouterr()
    run.dir = tmp_path
    return run


def tables(folder):
    con = sqlite3.connect(str(folder / 'turnstate.db'))
    try:
        return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        con.close()


def cli(capsys, *args):
    code = ab_journal.main(list(args))
    return (code,) + tuple(capsys.readouterr())


def test_off_by_default_and_the_answer_is_the_same_bytes(ask):
    plain = ask('--ab').out
    assert 'ab_journal' not in tables(ask.dir)
    file_before = (ask.dir / '_brain_answer.txt').read_bytes()
    out = ask('--ab', '--journal').out
    assert out.startswith(plain) and 'journal: run 1' in out[len(plain):]
    assert (ask.dir / '_brain_answer.txt').read_bytes() == file_before


def test_the_note_only_the_graph_found_is_counted_for_the_graph(ask, capsys):
    ask('--ab', '--journal')
    assert cli(capsys, 'used', '1', 'answer')[:2] == (0, 'run 1: sub/answer.md\n')
    assert ab_journal.report(ask.dir / 'turnstate.db') == {
        'runs': 1, 'left_out': 0, 'same_list': 0, 'named': 1, 'only_plain': 0, 'only_graph': 1,
        'both': 0, 'higher_plain': 0, 'higher_graph': 0, 'neither': 0}


def test_every_outcome_and_the_last_name_wins(ask, capsys):
    for _ in range(4):
        ask('--ab', '--journal')
    db = ask.dir / 'turnstate.db'
    con = sqlite3.connect(str(db))
    plain = [p for p, _ in json.loads(con.execute('SELECT plain FROM ab_journal').fetchone()[0])]
    con.close()
    cli(capsys, 'used', '1', 'start')              # first in both lists
    cli(capsys, 'used', '2', plain[-1])            # pushed out of the graph list by `answer`
    cli(capsys, 'used', '3', plain[2])             # one place lower in the graph list
    cli(capsys, 'used', '4', 'answer')
    cli(capsys, 'used', '4', 'none')               # a correction
    c = ab_journal.report(db)
    assert (c['both'], c['higher_plain'], c['higher_graph']) == (2, 1, 0)
    assert (c['only_plain'], c['only_graph'], c['neither'], c['named']) == (1, 0, 1, 4)


def test_only_the_promised_text_is_stored(ask, monkeypatch):
    monkeypatch.setenv('SGM_AB_JOURNAL', '1')       # the variable works like the flag
    ask('--ab')
    con = sqlite3.connect(str(ask.dir / 'turnstate.db'))
    row = con.execute('SELECT * FROM ab_journal').fetchone()
    con.close()
    text = ' '.join(map(str, row))
    assert 'what is the lamp plan written in' in text and 'sub/answer.md' in text
    assert 'chalk' not in text and 'filler ' not in text and str(ask.dir) not in text
    assert len(json.loads(row[3])) == len(json.loads(row[4])) == 12


def test_a_note_that_could_not_be_read_is_named_and_the_run_left_out(ask, capsys):
    (ask.dir / 'notes' / 'start.md').unlink()
    (ask.dir / 'notes' / 'start.md').mkdir()        # opening it fails on every system
    got = ask('--ab', '--journal')
    assert 'could not read start.md' in got.err and 'run 1' in got.out
    cli(capsys, 'used', '1', 'start')
    c = ab_journal.report(ask.dir / 'turnstate.db')
    assert (c['runs'], c['left_out'], c['named']) == (1, 1, 0)


def test_a_note_unreadable_only_during_the_graph_walk_leaves_the_run_out(ask, monkeypatch):
    """The journal must not look again: here the note is back before the run is recorded."""
    note = ask.dir / 'notes' / 'start.md'
    aside, real = ask.dir / 'aside.md', ba.expand_1hop

    def walk(*a, **k):
        note.rename(aside)
        try:
            return real(*a, **k)
        finally:
            aside.rename(note)
    monkeypatch.setattr(ba, 'expand_1hop', walk)
    err = ask('--ab', '--journal').err
    assert ab_journal.report(ask.dir / 'turnstate.db')['left_out'] == 1
    assert 'could not read start.md (No such file' in err
    monkeypatch.setattr(ba, 'expand_1hop', real)
    ask('--ab', '--journal')                        # the next run is not blamed for it
    assert ab_journal.report(ask.dir / 'turnstate.db')['left_out'] == 1


@pytest.mark.parametrize('options', [('--ab',), ('--ab', '--journal'), ('--graph',)])
def test_an_unreadable_note_is_named_with_and_without_the_journal(ask, monkeypatch, options):
    """Its links are lost, so the graph list is short for a reason the reader has to see. The last case also has a
    journal that cannot be written: that must not hide the reason."""
    (ask.dir / 'notes' / 'start.md').unlink()
    if '--journal' in options:
        monkeypatch.setattr(ab_journal, 'record', lambda *a, **k: 1 / 0)
    err = ask(*options).err
    assert err.count('could not read start.md (No such file') == 1


@pytest.mark.parametrize('tail', [b'\xff', b'\0'])
def test_a_damaged_note_leaves_the_run_out_though_its_links_are_followed(ask, tail):
    note = ask.dir / 'notes' / 'start.md'
    note.write_bytes(note.read_bytes() + tail)
    assert '<== +graph' in ask('--ab', '--journal').out
    assert ab_journal.report(ask.dir / 'turnstate.db')['left_out'] == 1


def test_a_crashed_graph_search_is_not_a_graph_that_found_nothing(ask, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError('link table on fire')
    with monkeypatch.context() as m:
        m.setattr(ba, '_walk_1hop', boom)
        ask('--ab', '--journal')
    ask('--ab', '--journal')                        # the next run is not blamed for it
    assert ab_journal.report(ask.dir / 'turnstate.db')['left_out'] == 1


def test_a_locked_journal_says_not_recorded_and_the_answer_survives(ask, monkeypatch):
    real = sqlite3.connect
    monkeypatch.setattr(sqlite3, 'connect', lambda *a, **k: real(*a, **dict(k, timeout=0.05)))
    con = real(str(ask.dir / 'turnstate.db'), isolation_level=None)
    con.execute('BEGIN EXCLUSIVE')
    got = ask('--ab', '--journal')
    con.execute('ROLLBACK')
    con.close()
    assert 'ASSOCIATIVE memory' in got.out and 'journal: run' not in got.out
    assert 'NOT recorded' in got.err and 'locked' in got.err


def test_names_that_do_not_fit_are_refused(ask, capsys):
    ask('--ab', '--journal')
    code, _, err = cli(capsys, 'used', '1', 'nothing-like-it')
    assert code == 2 and 'say none' in err
    assert cli(capsys, 'used', '7', 'answer')[0] == 2
    assert ab_journal.report(ask.dir / 'turnstate.db')['named'] == 0
    con = sqlite3.connect(str(ask.dir / 'turnstate.db'))
    with con:
        con.execute('UPDATE ab_journal SET plain=?', (json.dumps([['a/log.md', 'log'], ['b/log.md', 'log']]),))
    con.close()
    code, _, err = cli(capsys, 'used', '1', 'log')
    assert code == 2 and 'a/log.md' in err and 'b/log.md' in err
    assert cli(capsys, 'used', '1', 'b/log')[0] == 0


def test_no_journal_and_damaged_journal(tmp_path, monkeypatch, capsys):
    db = tmp_path / 'turnstate.db'
    monkeypatch.setenv('TURNSTATE_DB', str(db))
    assert cli(capsys, 'report')[0] == 1 and not db.exists()      # reading must not create it
    db.write_bytes(b'not a database, padded ' * 100)
    code, out, err = cli(capsys, 'report')
    assert code == 2 and out == '' and str(db) in err
    assert cli(capsys, 'used', 'x', 'y')[0] == 2 and cli(capsys)[0] == 2


def test_a_damaged_row_stops_the_report(ask, capsys):
    ask('--ab', '--journal')
    con = sqlite3.connect(str(ask.dir / 'turnstate.db'))
    with con:
        con.execute("UPDATE ab_journal SET graph='[[\"cut'")
    con.close()
    code, out, err = cli(capsys, 'report')
    assert code == 2 and out == '' and 'damaged' in err


def test_journal_needs_ab(ask, capsys):
    with pytest.raises(SystemExit) as e:
        ask('--journal')
    assert e.value.code == 2 and 'add --ab' in capsys.readouterr().err


def test_schema_file_matches_the_code():
    """schema.sql is documentation; this keeps its columns those of the real tables."""
    real, doc = sqlite3.connect(':memory:'), sqlite3.connect(':memory:')
    for statement in ab_journal.SCHEMA:
        real.execute(statement)
    doc.executescript((Path(ab_journal.__file__).parent / 'schema.sql').read_text(encoding='utf-8'))
    for table in ('ab_journal', 'ab_used'):
        cols = [[r[1:3] for r in c.execute('PRAGMA table_info(%s)' % table)] for c in (real, doc)]
        assert cols[0] and cols[0] == cols[1]


@pytest.mark.parametrize('bad', ['5', 'null', '[1]', '[["a"]]', '[["a", 1]]', '{"a": 1}', None])
def test_a_row_of_the_wrong_shape_is_named_not_a_traceback(ask, capsys, bad):
    ask('--ab', '--journal')
    con = sqlite3.connect(str(ask.dir / 'turnstate.db'))
    with con:
        con.execute('UPDATE ab_journal SET plain=?', (bad,))
    con.close()
    for args in (('report',), ('used', '1', 'start')):
        code, out, err = cli(capsys, *args)
        assert code == 2 and out == '' and 'run 1 in the journal is damaged' in err


def test_a_run_number_too_large_for_sqlite_is_refused(ask, capsys):
    ask('--ab', '--journal')
    code, _, err = cli(capsys, 'used', '9' * 30, 'start')
    assert code == 2 and 'no run 999' in err


def test_an_index_of_one_note_does_not_store_the_folder_path(tmp_path):
    note = tmp_path / 'solo.md'
    note.write_text('x', encoding='utf-8')
    db = tmp_path / 't.db'
    ab_journal.record(db, 'q', [{'path': str(note), 'title': 'solo'}], [(0, 1.0)], [(0, 1.0)], {0: 'locked'})
    con = sqlite3.connect(str(db))
    row = con.execute('SELECT plain, graph FROM ab_journal').fetchone()
    con.close()
    assert row == ('[["solo.md", "solo"]]',) * 2


def test_a_note_name_does_not_crash_a_console_without_utf8(tmp_path):
    """It was recorded and then reported as a failure, because the path could not be printed."""
    db = tmp_path / 't.db'
    meta = [{'path': str(tmp_path / (n + '.md')), 'title': n} for n in ('Zo\u00eb', 'Kiln')]
    ab_journal.record(db, 'q', meta, [(0, 1.0)], [(1, 1.0)], {})
    env = dict(os.environ, TURNSTATE_DB=str(db), PYTHONIOENCODING='ascii',
               PYTHONPATH=str(Path(ab_journal.__file__).resolve().parents[1]))
    got = subprocess.run([sys.executable, '-m', 'sqlite_graph_memory.ab_journal', 'used', '1', 'Zo\u00eb.md'],
                         env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert got.returncode == 0 and 'Zo\u00eb.md' in got.stdout.decode('utf-8')


def test_many_runs_at_once_are_all_kept(tmp_path):
    db = tmp_path / 't.db'
    code = ("import sys; from sqlite_graph_memory import ab_journal as j\n"
            "for _ in range(5): j.record(sys.argv[1], 'q', [{'path': 'a.md', 'title': 'a'}], [(0, 1)], [(0, 1)], {})")
    env = dict(os.environ, PYTHONPATH=str(Path(ab_journal.__file__).resolve().parents[1]))
    runs = [subprocess.Popen([sys.executable, '-c', code, str(db)], env=env) for _ in range(6)]
    assert [r.wait() for r in runs] == [0] * 6
    assert ab_journal.report(db)['runs'] == 30


def test_open_lists_runs_with_no_named_note_yet(ask, capsys):
    for _ in range(3):
        ask('--ab', '--journal')
    code, out, err = cli(capsys, 'open')
    assert code == 0 and err == ''
    lines = out.splitlines()
    assert len(lines) == 3
    for n, line in enumerate(lines, 1):
        assert line.startswith('run %d  ' % n) and 'what is the lamp plan written in' in line
    cli(capsys, 'used', '2', 'answer')
    code, out, _ = cli(capsys, 'open')
    assert code == 0 and [line.split()[1] for line in out.splitlines()] == ['1', '3']
    cli(capsys, 'used', '1', 'none')               # "none" is a named answer, not open
    cli(capsys, 'used', '3', 'start')
    code, out, _ = cli(capsys, 'open')
    assert code == 0 and out == 'no open runs: every run in the journal has a named note\n'


def test_open_without_a_journal_exits_1_and_creates_nothing(tmp_path, monkeypatch, capsys):
    db = tmp_path / 'turnstate.db'
    monkeypatch.setenv('TURNSTATE_DB', str(db))
    code, out, err = cli(capsys, 'open')
    assert code == 1 and out == '' and 'no journal' in err and not db.exists()
