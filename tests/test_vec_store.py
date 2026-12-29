# -*- coding: utf-8 -*-
"""The SQLite index (vec_store.py): same results, old files kept, no pickle, loud failures.

No model and no network. "Same results" means the same bytes: the vectors, their order, every
similarity, and the answer file of sgm-ask.
"""
import json
import os
import pickle
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path, PureWindowsPath

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from sqlite_graph_memory import brain_ask as ba, doctor, index_notes, lexical, vec_store  # noqa: E402

FILES = ('_brain_e5.npy', '_brain_e5_meta.pkl', '_brain_e5_manifest.json')


class Encoder:
    """A different unit vector for every text, the same one every time. Counts what it embeds."""

    def __init__(self):
        self.seen = 0

    def encode(self, texts, **_):
        self.seen += len(texts)
        v = np.stack([np.random.default_rng(list(t.encode())).standard_normal(32) for t in texts])
        return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype('float32')


def write(notes, name, text):
    (notes / (name + '.md')).write_text(text, encoding='utf-8')


@pytest.fixture
def two(tmp_path):
    """The same notes indexed twice: as files, and as files converted to SQLite."""
    notes = tmp_path / 'notes'
    notes.mkdir()
    for k in range(30):
        write(notes, 'log-%02d' % k, '---\ndate: 2026-01-%02d\n---\nШлюз %d opened at dawn. See [[log-%02d]]. '
              % (k + 1, k, (k + 1) % 30) + 'Water level was normal and nobody waited. ' * (k * 2))
    files, lite = tmp_path / 'files', tmp_path / 'lite'
    index_notes.build_index(notes, files, encoder=Encoder())
    shutil.copytree(str(files), str(lite))
    vec_store.migrate(lite, apply=True)
    return notes, files, lite


def use(monkeypatch, index):
    monkeypatch.setattr(ba, 'INDEX_DIR', index)
    monkeypatch.setattr(ba, 'EMB', index / FILES[0])
    monkeypatch.setattr(ba, 'META', index / FILES[1])


def no_pickle(monkeypatch):
    def refuse(*_a, **_k):
        raise AssertionError('a pickle was opened')
    monkeypatch.setattr(pickle, 'loads', refuse)
    monkeypatch.setattr(pickle, 'load', refuse)


def assert_same(files, lite):
    emb, meta = ba.load_index(files / FILES[0], files / FILES[1])
    s = vec_store.load(lite)
    assert s.emb.dtype == emb.dtype and s.emb.shape == emb.shape
    assert s.emb.tobytes() == emb.tobytes()
    assert s.meta == meta
    q = Encoder().encode(['query: which gate opened?'])[0]
    assert (s.emb @ q).tobytes() == (emb @ q).tobytes()


def answer(monkeypatch, tmp_path, index, *args):
    """The bytes sgm-ask writes for this index."""
    out = tmp_path / 'answer.txt'
    use(monkeypatch, index)
    monkeypatch.setenv('BRAIN_ANSWER_OUT', str(out))
    for name in ('SGM_LEX', 'SGM_CURRENT', 'SGM_PPR', 'SGM_RERANK', 'SGM_FULL_TEXT', 'BRAIN_TOPK_RETRIEVE'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ba, 'pick_device', lambda: 'cpu')
    monkeypatch.setattr(ba, 'load_encoder', lambda dev=None: Encoder())
    monkeypatch.setattr(sys, 'argv', ['sgm-ask', *args])
    ba.main()
    return out.read_bytes()


@pytest.mark.parametrize('args', [(), ('--graph',), ('--graph', '--ask'), ('--lex', '--ask'), ('--ppr', '--graph')])
def test_answers_are_the_same_bytes(two, monkeypatch, tmp_path, args):
    _, files, lite = two
    want = answer(monkeypatch, tmp_path, files, *args, 'which gate opened at dawn?')
    assert b'log-' in want
    no_pickle(monkeypatch)
    assert answer(monkeypatch, tmp_path, lite, *args, 'which gate opened at dawn?') == want


def test_edit_add_delete_give_the_same_index_as_files(two):
    # Order matters: ties are broken by row, so an appended row in another place changes results.
    notes, files, lite = two
    for step in range(3):
        write(notes, 'log-%02d' % (4 + step), 'Gate %d was painted green after the storm passed by.' % step)
        write(notes, 'new-%d' % step, 'A new note about lock keepers and their long evenings, part %d.' % step)
        (notes / ('log-%02d.md' % (20 + step))).unlink()
        a, b = Encoder(), Encoder()
        r1 = index_notes.build_index(notes, files, encoder=a)
        r2 = index_notes.build_index(notes, lite, encoder=b)
        assert r1 == r2 and a.seen == b.seen == 2
        assert_same(files, lite)
    index_notes.build_index(notes, files, encoder=Encoder(), full=True)
    index_notes.build_index(notes, lite, encoder=Encoder(), full=True)
    assert_same(files, lite)


def test_conversion_is_a_dry_run_without_apply_and_keeps_the_old_files(two, capsys):
    _, files, _ = two
    before = {f: (files / f).read_bytes() for f in FILES}
    assert vec_store.main([str(files), '--to-sqlite']) == 0
    assert 'Nothing was written' in capsys.readouterr().out
    assert sorted(os.listdir(str(files))) == sorted(FILES)
    assert vec_store.main([str(files), '--to-sqlite', '--apply']) == 0
    assert {f: (files / f).read_bytes() for f in FILES} == before
    assert sorted(os.listdir(str(files))) == sorted(FILES + (vec_store.DB_NAME,))
    assert vec_store.main([str(files), '--to-sqlite', '--apply']) == 1      # never replaces a live one


def test_security_page_gives_the_command_that_writes():
    # Without --apply the command is a dry run, and the old pickle stays either way (test above).
    page = (Path(__file__).resolve().parents[1] / 'SECURITY.md').read_text(encoding='utf-8')
    assert '`sgm-vectors --to-sqlite --apply`' in page and '`sgm-vectors --to-sqlite`' not in page
    assert '`.pkl` and manifest stay' in page


def test_after_conversion_indexing_opens_no_pickle_and_leaves_the_old_files(two, monkeypatch):
    notes, _, lite = two
    before = {f: (lite / f).read_bytes() for f in FILES}
    no_pickle(monkeypatch)
    write(notes, 'log-03', 'Gate three was closed for good and the lock keeper moved away.')
    index_notes.build_index(notes, lite, encoder=Encoder())
    assert {f: (lite / f).read_bytes() for f in FILES} == before


def test_deleting_the_file_goes_back_and_sgm_index_catches_up(two):
    # The old manifest must still describe the old rows, or edits made meanwhile stay unseen.
    notes, files, lite = two
    write(notes, 'log-05', 'Gate five got a new motor and opens in half the time it took before.')
    index_notes.build_index(notes, lite, encoder=Encoder())
    (lite / vec_store.DB_NAME).unlink()
    enc = Encoder()
    index_notes.build_index(notes, lite, encoder=enc)
    assert enc.seen == 1
    index_notes.build_index(notes, files, encoder=Encoder())
    assert [(lite / f).read_bytes() for f in FILES[:2]] == [(files / f).read_bytes() for f in FILES[:2]]


class Bomb:
    """What a hostile pickle looks like: opening it calls a function of the attacker's choice."""

    def __init__(self, target):
        self.target = target

    def __reduce__(self):
        return os.mkdir, (self.target,)


def test_conversion_does_not_run_code_from_a_pickle(two, tmp_path, capsys):
    _, files, _ = two
    target = tmp_path / 'ran'
    (files / FILES[1]).write_bytes(pickle.dumps([Bomb(str(target))]))
    assert vec_store.main([str(files), '--to-sqlite', '--apply']) == 1
    assert 'mkdir' in capsys.readouterr().err
    assert not target.exists() and not vec_store.exists(files)


def test_files_that_do_not_fit_together_are_not_converted(two):
    _, files, _ = two
    np.save(files / FILES[0], np.load(files / FILES[0])[::-1])
    with pytest.raises(vec_store.StoreError, match='not converting'):
        vec_store.migrate(files, apply=True)
    assert not vec_store.exists(files)


def test_crash_while_writing_leaves_the_previous_index(two, monkeypatch):
    notes, files, lite = two
    monkeypatch.setattr(vec_store, '_set_info', lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    write(notes, 'log-01', 'Gate one is described in quite different words than it was before.')
    with pytest.raises(KeyboardInterrupt):
        index_notes.build_index(notes, lite, encoder=Encoder())
    monkeypatch.undo()
    assert_same(files, lite)


def test_two_runs_at_once_do_not_mix(two):
    notes, _, lite = two
    old = vec_store.load(lite)
    write(notes, 'log-01', 'Gate one is described in quite different words than it was before.')
    index_notes.build_index(notes, lite, encoder=Encoder())
    after = vec_store.load(lite)
    with pytest.raises(vec_store.StoreError, match='another sgm-index'):
        vec_store.update(lite, old, [True] * len(old.meta), None, [], old.manifest)
    assert vec_store.load(lite).generation == after.generation


@pytest.fixture(params=['damaged', 'locked', 'other version', 'row missing', 'short vector'])
def unusable(request, two, monkeypatch):
    """An index folder whose SQLite file cannot be used, and a word the message must contain."""
    lite = two[2]
    path = lite / vec_store.DB_NAME
    monkeypatch.setattr(vec_store, 'BUSY_SECONDS', 0.1)
    holder = None
    if request.param == 'damaged':
        path.write_bytes(b'this was a database once, before the disk had other ideas' * 200)
        word = 'not a database'
    else:
        con = sqlite3.connect(str(path), isolation_level=None)
        if request.param == 'locked':
            con.execute('BEGIN EXCLUSIVE')
            holder, word = con, 'locked'
        elif request.param == 'other version':
            con.execute("UPDATE info SET v='99' WHERE k='version'")
            word = 'layout version'
        elif request.param == 'row missing':
            con.execute('DELETE FROM chunks WHERE row=3')
            word = 'should hold'
        else:
            con.execute("UPDATE chunks SET vec=x'00' WHERE row=3")
            word = 'wrong size'
        if holder is None:
            con.close()
    yield two[0], lite, word
    if holder is not None:
        holder.close()


def test_unusable_file_is_named_and_never_looks_like_an_empty_index(unusable, monkeypatch, tmp_path, capsys):
    # The old .npy files are right there. Quietly using them would answer from a stale index.
    notes, lite, word = unusable
    use(monkeypatch, lite)
    before = (lite / vec_store.DB_NAME).read_bytes() if word != 'locked' else None

    monkeypatch.setattr(sys, 'argv', ['sgm-ask', 'which gate opened?'])
    with pytest.raises(SystemExit) as e:
        ba.main()
    err = capsys.readouterr().err
    assert e.value.code == 1 and word in err and vec_store.DB_NAME in err

    monkeypatch.setenv('BRAIN_INDEX_DIR', str(lite))
    monkeypatch.setattr(sys, 'argv', ['sgm-index', str(notes)])
    with pytest.raises(SystemExit) as e:
        index_notes.main()
    assert e.value.code == 1 and word in capsys.readouterr().err

    status, what, _ = doctor.check_index(lite)
    assert status == doctor.FAIL and word in what
    assert vec_store.main([str(lite)]) == 1
    if before is not None:
        assert (lite / vec_store.DB_NAME).read_bytes() == before


def test_doctor_reads_notes_and_manifest_from_sqlite(two, monkeypatch):
    notes, _, lite = two
    for f in FILES:
        (lite / f).unlink()
    no_pickle(monkeypatch)
    assert doctor.check_index(lite)[0] == doctor.OK
    assert doctor.check_stale_embeddings(lite)[0] == 0
    write(notes, 'log-02', 'edited after indexing')
    (notes / 'log-09.md').unlink()
    assert doctor.check_stale_embeddings(lite)[0] == 1
    assert doctor.check_orphan_chunks(lite)[0] >= 1


def test_exact_word_lane_notices_a_reindex_in_sqlite(two):
    # The lane's fingerprint uses the manifest; read from the stale JSON file it would never change.
    notes, _, lite = two
    write(notes, 'log-01', 'filler words here. ' * 45 + 'Ticket ZX-9917 closed.')
    index_notes.build_index(notes, lite, encoder=Encoder())
    a = lexical.fingerprint(vec_store.load(lite).meta, lite / lexical.DB_NAME)
    # Change the size too, in case both writes get the same modification time.
    write(notes, 'log-01', 'filler words here. ' * 45 + 'Ticket QQ-7777 reopened.')
    index_notes.build_index(notes, lite, encoder=Encoder())
    assert lexical.fingerprint(vec_store.load(lite).meta, lite / lexical.DB_NAME) != a


def test_leftover_journal_is_refused_not_replayed_into_the_new_file(two, capsys):
    # A run is killed, then the index is deleted as documented and converted again. SQLite would
    # take the old journal for the new file's own and overwrite its rows.
    _, files, lite = two
    path = lite / vec_store.DB_NAME
    subprocess.run([sys.executable, '-c',
                    'import os, sqlite3, sys\n'
                    'c = sqlite3.connect(sys.argv[1], isolation_level=None)\n'
                    'c.execute("PRAGMA cache_size=1")\n'
                    'c.execute("BEGIN IMMEDIATE")\n'
                    'c.execute("UPDATE chunks SET vec=zeroblob(128)")\n'
                    'os._exit(9)', str(path)])
    journal = Path(str(path) + '-journal')
    assert journal.exists()
    path.unlink()
    assert vec_store.main([str(lite), '--to-sqlite', '--apply']) == 1
    assert '-journal' in capsys.readouterr().err
    assert journal.exists() and not vec_store.exists(lite)
    journal.unlink()
    assert vec_store.main([str(lite), '--to-sqlite', '--apply']) == 0
    assert_same(files, lite)


def test_conversion_during_an_indexing_run_is_not_ignored(two):
    # The run would update the files nobody reads any more and report success.
    notes, files, _ = two

    class Converts(Encoder):
        def encode(self, texts, **_):
            vec_store.migrate(files, apply=True)
            return super().encode(texts)
    write(notes, 'log-01', 'Gate one is described in quite different words than it was before.')
    before = {f: (files / f).read_bytes() for f in FILES}
    with pytest.raises(vec_store.StoreError, match='during this run'):
        index_notes.build_index(notes, files, encoder=Converts())
    assert {f: (files / f).read_bytes() for f in FILES} == before
    index_notes.build_index(notes, files, encoder=Encoder())
    assert any('quite different words' in m['snippet'] for m in vec_store.load(files).meta)


def test_second_conversion_does_not_replace_the_first(two, monkeypatch):
    _, files, _ = two
    real = vec_store._load_file

    def slow(path):
        (files / vec_store.DB_NAME).write_bytes(b'the other one')
        return real(path)
    monkeypatch.setattr(vec_store, '_load_file', slow)
    with pytest.raises(vec_store.StoreError, match='appeared'):
        vec_store.migrate(files, apply=True)
    assert (files / vec_store.DB_NAME).read_bytes() == b'the other one'
    assert not [f for f in os.listdir(str(files)) if f.endswith('.tmp')]


def test_link_to_a_missing_file_does_not_switch_back_to_the_old_index(two, monkeypatch, capsys):
    _, files, _ = two
    try:
        (files / vec_store.DB_NAME).symlink_to(files / 'unmounted' / 'x.sqlite')
    except OSError:
        pytest.skip('no permission to create links')
    assert vec_store.main([str(files)]) == 1
    use(monkeypatch, files)
    monkeypatch.setattr(sys, 'argv', ['sgm-ask', 'which gate opened?'])
    with pytest.raises(SystemExit) as e:
        ba.main()
    assert e.value.code == 1 and vec_store.DB_NAME in capsys.readouterr().err


def test_folder_that_cannot_be_opened_is_named(two, monkeypatch, capsys):
    # Path.exists() says False here from Python 3.14 on, and raises before that.
    notes, _, lite = two
    real = os.lstat

    def lstat(p, *a, **k):
        if str(p).endswith(vec_store.DB_NAME):
            raise PermissionError(13, 'Permission denied', str(p))
        return real(p, *a, **k)
    monkeypatch.setattr(os, 'lstat', lstat)
    use(monkeypatch, lite)
    monkeypatch.setenv('BRAIN_INDEX_DIR', str(lite))
    for main, argv in ((ba.main, ['sgm-ask', 'which gate?']), (index_notes.main, ['sgm-index', str(notes)])):
        monkeypatch.setattr(sys, 'argv', argv)
        with pytest.raises(SystemExit) as e:
            main()
        err = capsys.readouterr().err
        assert e.value.code == 1 and 'cannot look into the index folder' in err and str(lite) in err
    assert vec_store.main([str(lite)]) == 1
    assert doctor.check_index(lite)[0] == doctor.FAIL


def test_windows_network_path_becomes_a_uri_sqlite_accepts():
    # sqlite3.connect('file://server/...') fails with "invalid uri authority".
    assert vec_store._uri(PureWindowsPath(r'\\server\share\my index\a.sqlite')) == \
        'file:////server/share/my%20index/a.sqlite'
    assert vec_store._uri(PureWindowsPath(r'C:\i\a.sqlite')) == 'file:///C:/i/a.sqlite'


def test_folder_name_the_console_cannot_show(two, tmp_path):
    # The file was written and the command then crashed on its own success message.
    # Keep a URI delimiter in the name. Windows forbids a literal question mark.
    odd = tmp_path / ('Ключ #1 100% &a' if os.name == 'nt' else 'Ключ #1 100% ?a')
    shutil.copytree(str(two[1]), str(odd))
    env = dict(os.environ, PYTHONIOENCODING='cp1252', PYTHONPATH=str(Path(vec_store.__file__).parents[1]))
    r = subprocess.run([sys.executable, '-m', 'sqlite_graph_memory.vec_store', str(odd), '--to-sqlite', '--apply'],
                       env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert r.returncode == 0, r.stderr
    assert 'Ключ #1' in r.stdout.decode('utf-8')
    assert_same(two[1], odd)


def test_empty_run_keeps_the_index(two, tmp_path):
    _, files, lite = two
    empty = tmp_path / 'empty'
    empty.mkdir()
    r = index_notes.build_index(empty, lite, encoder=Encoder())
    assert r['chunks'] == 0 and r['kept_existing'] is True
    assert_same(files, lite)


def test_undecodable_file_name_survives():
    m = {'path': 'caf\udce9.md', 'title': 'x', 'snippet': 'y', 'date': ''}
    assert vec_store._unpack(vec_store._pack(m)) == m


def test_status_names_the_kind_of_index(two, capsys):
    _, files, lite = two
    assert vec_store.main([str(files)]) == 0
    assert capsys.readouterr().out.startswith('files:')
    assert vec_store.main([str(lite)]) == 0
    out = capsys.readouterr().out
    assert out.startswith('SQLite:') and 'not used and not updated' in out
    assert vec_store.main([str(files / 'nowhere')]) == 1
    assert json.loads(vec_store.manifest_bytes(lite).decode('utf-8'))['settings']


def test_gold_builder_reads_a_sqlite_index(two, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'eval'))
    import build_gold
    lite = two[2]
    for f in FILES:
        (lite / f).unlink()
    assert len(build_gold.indexed_stems(lite)[0]) == 30
