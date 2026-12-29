# -*- coding: utf-8 -*-
"""Exact-word lane (lexical.py): what it finds, what it refuses to vote on, how it fails.

No model and no network: similarities are written by hand. Each test names the bug it guards.
"""
import sqlite3
import sys
from pathlib import Path, PureWindowsPath

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from sqlite_graph_memory import brain_ask as ba, index_notes, lexical  # noqa: E402


def make_vault(tmp_path, notes):
    """Write {name: text} and return the metadata sgm-index would store for it."""
    root = tmp_path / 'notes'
    root.mkdir(exist_ok=True)
    meta = []
    for name, text in notes.items():
        p = root / (name + '.md')
        p.write_text(text, encoding='utf-8')
        meta += index_notes._chunk_note(p)[0]
    return meta


@pytest.fixture
def vault(tmp_path):
    notes = {'incident-%d' % k: 'The controller stopped with code ERR-40%02d on the panel.' % k
             for k in range(10, 20)}
    return make_vault(tmp_path, notes), tmp_path / 'lex.sqlite'


def titles(idxs, meta):
    return [meta[i]['title'] for i in idxs]


def test_exact_code_finds_its_note_and_no_sibling(vault):
    # `err` is in all ten notes. If common words voted, every incident would come back.
    meta, db = vault
    assert titles(lexical.search('ERR-4013', meta, db), meta) == ['incident-13']


def test_words_common_to_many_notes_get_no_vote(vault):
    meta, db = vault
    assert lexical.search('the controller stopped', meta, db) == []


def test_code_made_of_common_parts_is_matched_as_a_phrase(tmp_path):
    # 10, 42 and 27 are each in every note; only one note has them in this order.
    versions = ['10.42.27', '10.27.42', '42.10.27', '42.27.10', '27.10.42', '27.42.10']
    meta = make_vault(tmp_path, {'release-%d' % k: 'Release notes for version %s of the tool.' % v
                                 for k, v in enumerate(versions)})
    db = tmp_path / 'lex.sqlite'
    assert titles(lexical.search('what changed in 42.27.10?', meta, db), meta) == ['release-3']


def test_code_in_the_second_half_of_a_chunk_is_found(tmp_path):
    # The metadata holds 600 characters of a 1200-character chunk; the code sits after that.
    meta = make_vault(tmp_path, {'long': 'filler words here. ' * 45 + 'Ticket ZX-9917 closed.',
                                 'other': 'An unrelated note about gardening and soil.'})
    assert 'ZX-9917' not in meta[0]['snippet']
    assert titles(lexical.search('ZX-9917', meta, tmp_path / 'lex.sqlite'), meta) == ['long']


@pytest.mark.parametrize('query', ['"', 'a"b', 'NEAR(', 'x OR', '*', 'col:val', '-', '', '   ', "don't", 'ERR-4013"*'])
def test_query_text_is_never_fts5_syntax(vault, query):
    meta, db = vault
    lexical.search(query, meta, db)          # must not raise sqlite3.OperationalError


def test_saved_lane_is_reused_and_rebuilt_when_the_index_changes(vault, tmp_path, monkeypatch):
    # A lane left over from an older index points at rows that now belong to other notes.
    meta, db = vault
    lexical.search('ERR-4013', meta, db)
    assert db.exists()
    monkeypatch.setattr(lexical, 'build', lambda *a: pytest.fail('rebuilt an up-to-date lane'))
    lexical.search('ERR-4013', meta, db)
    monkeypatch.undo()
    shuffled = meta[::-1]
    assert titles(lexical.search('ERR-4013', shuffled, db), shuffled) == ['incident-13']


def test_windows_network_lane_is_reused(vault, monkeypatch):
    # Simulate Path.resolve() returning a UNC path. No actual network share is needed:
    # check the URI passed to SQLite and open the real local table read-only instead.
    meta, db = vault
    assert titles(lexical.search('ERR-4013', meta, db), meta) == ['incident-13']
    assert db.exists()
    real_resolve, real_connect = type(db).resolve, sqlite3.connect
    network_path = PureWindowsPath(r'\\server\share\my index #1\lex.sqlite')

    def resolve(path, *args, **kwargs):
        if path == db:
            return network_path
        return real_resolve(path, *args, **kwargs)

    def connect(database, **kwargs):
        assert database == 'file:////server/share/my%20index%20%231/lex.sqlite?mode=ro'
        assert kwargs.get('uri') is True
        return real_connect(real_resolve(db).as_uri() + '?mode=ro', **kwargs)

    monkeypatch.setattr(type(db), 'resolve', resolve)
    monkeypatch.setattr(sqlite3, 'connect', connect)
    monkeypatch.setattr(lexical, 'build', lambda *a: pytest.fail('rebuilt an up-to-date lane'))
    assert titles(lexical.search('ERR-4013', meta, db), meta) == ['incident-13']


def test_damaged_file_is_replaced(vault):
    meta, db = vault
    db.write_bytes(b'not a database at all, but long enough to look like one' * 40)
    assert titles(lexical.search('ERR-4013', meta, db), meta) == ['incident-13']
    con = sqlite3.connect(str(db))
    assert con.execute("SELECT v FROM info WHERE k='version'").fetchone() == (lexical.VERSION,)
    con.close()


def test_reindexed_edit_past_the_snippet_rebuilds_the_lane(tmp_path):
    # Only the part after character 600 changed, so the chunk metadata is the same as before.
    class Encoder:
        def encode(self, texts):
            return np.ones((len(texts), 4), 'float32')
    note, index = tmp_path / 'notes' / 'long.md', tmp_path / 'index'
    note.parent.mkdir()
    db = index / lexical.DB_NAME

    def ask(code, word):
        note.write_text('filler words here. ' * 45 + 'Ticket %s closed.' % code, encoding='utf-8')
        index_notes.build_index(note.parent, index, encoder=Encoder())
        meta = ba.load_index(index / '_brain_e5.npy', index / '_brain_e5_meta.pkl')[1]
        return titles(lexical.search(word, meta, db), meta)
    assert ask('ZX-9917', 'ZX-9917') == ['long']
    assert ask('QQ-7777', 'QQ-7777') == ['long']
    assert ask('QQ-7777', 'ZX-9917') == []


def test_damage_past_the_header_is_repaired(vault):
    # The info table still matches; only the FTS5 part is gone, so the search itself fails.
    meta, db = vault
    lexical.search('ERR-4013', meta, db)
    con = sqlite3.connect(str(db))
    con.execute('DROP TABLE chunks')
    con.commit()
    con.close()
    assert titles(lexical.search('ERR-4013', meta, db), meta) == ['incident-13']


def test_query_typed_with_combining_accents_matches(tmp_path):
    # Text copied from a macOS file name spells e-acute as `e` plus a combining accent.
    meta = make_vault(tmp_path, {'menu': 'The r\u00e9sum\u00e9 of the caterer is in the blue folder.',
                                 'other': 'An unrelated note about gardening and soil.'})
    assert titles(lexical.search('re\u0301sume\u0301', meta, tmp_path / 'lex.sqlite'), meta) == ['menu']


def test_note_edited_after_indexing_falls_back_to_its_snippet(vault, capsys):
    meta, db = vault
    Path(meta[3]['path']).write_text('Rewritten, now about QQ-7777 only and nothing else at all.', encoding='utf-8')
    assert titles(lexical.search('ERR-4013', meta, db), meta) == ['incident-13']   # what is indexed
    assert lexical.search('QQ-7777', meta, db) == []                              # not yet indexed
    assert 'since sgm-index' in capsys.readouterr().err


def test_unsaveable_lane_still_answers(vault, tmp_path):
    meta, _ = vault
    assert titles(lexical.search('ERR-4013', meta, tmp_path / 'no' / 'such' / 'dir.sqlite'), meta) == ['incident-13']


def test_fuse_puts_an_exact_hit_first_and_keeps_every_note(vault):
    meta, _ = vault
    ranked = [(i, 1.0 - i / 100) for i in range(9)]          # note 9 is outside the dense pool
    assert [i for i, _ in lexical.fuse(ranked, [8], meta, {})][:2] == [8, 0]
    out = lexical.fuse(ranked, [9], meta, {9: 0.2})          # a tie at rank 1 keeps dense first
    assert out[:2] == [(0, 1.0), (9, 0.2)] and len(out) == 10
    assert lexical.fuse(ranked, [], meta, {}) == ranked


def test_fuse_shows_the_chunk_that_holds_the_word():
    # Two chunks of one note: dense liked chunk 1 at rank 3, the exact word is in chunk 3.
    meta = [{'path': p} for p in ('a', 'b', 'c', 'c')]
    out = lexical.fuse([(0, .9), (1, .8), (2, .7)], [3], meta, {3: .1})
    assert [i for i, _ in out] == [3, 0, 1]


@pytest.mark.parametrize('env,want', [({}, False), ({'SGM_LEX': '0'}, False), ({'SGM_LEX': '1'}, True)])
def test_off_unless_asked(env, want):
    assert ba.lane_enabled('--lex', [], env) is want
    assert ba.lane_enabled('--lex', ['--lex'], {}) is True


def test_any_failure_leaves_recall_alone(monkeypatch, capsys):
    monkeypatch.setattr(ba, '_lexical', lambda: (_ for _ in ()).throw(ImportError('gone')))
    assert ba.lex_lane('ERR-4013', [], 'x') == []
    assert ba.fuse_lex([(0, 1.0)], [1], [], {}) == [(0, 1.0)]
    assert 'skipped' in capsys.readouterr().err


# ------------------------------------------------------------------ through the real CLI
@pytest.fixture
def cli(vault, tmp_path, monkeypatch):
    """Run sgm-ask over the vault with hand-written similarities. -> answer text."""
    meta, _ = vault
    sims = np.linspace(0.9, 0.5, len(meta)).astype('float32')
    monkeypatch.chdir(tmp_path)
    for name in ('SGM_LEX', 'SGM_CURRENT', 'SGM_PPR', 'SGM_RERANK', 'BRAIN_TOPK_RETRIEVE', 'BRAIN_ANSWER_OUT'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ba, 'INDEX_DIR', tmp_path)
    monkeypatch.setattr(ba, 'EMB', Path(__file__))
    monkeypatch.setattr(ba, 'load_index', lambda: (None, meta))
    monkeypatch.setattr(ba, 'load_encoder', lambda dev=None: None)
    monkeypatch.setattr(ba, 'query_sims', lambda *a: sims)

    def run(*args):
        monkeypatch.setattr(sys, 'argv', ['sgm-ask', *args])
        ba.main()
        return (tmp_path / '_brain_answer.txt').read_text(encoding='utf-8')
    return run


def test_cli_lex_lifts_the_note_and_default_does_not_touch_the_lane(cli, tmp_path, monkeypatch):
    monkeypatch.setattr(ba, 'TOPN', 3)
    plain = cli('--pool', '4', 'ERR-4019')
    assert 'incident-19' not in plain
    assert not (tmp_path / lexical.DB_NAME).exists()         # off means no file either
    out = cli('--pool', '4', '--lex', 'ERR-4019')
    assert 'incident-19 +lex' in out and '/lex+1' in out


def test_demo_vault_from_the_docs_has_one_note_per_code(tmp_path):
    # docs/exact-words.md quotes this script's table; a code shared by two notes would falsify it.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
    import exact_words_demo as demo
    where = demo.write_vault(tmp_path / 'notes')
    assert len(where) == 40 and len(list((tmp_path / 'notes').glob('*.md'))) == 42
    for code, name in where.items():
        hits = [p.stem for p in (tmp_path / 'notes').glob('*.md') if code in p.read_text(encoding='utf-8')]
        assert hits == [name]


@pytest.mark.parametrize('flag,name,loader', [('--lex', 'SGM_LEX', '_lexical'), ('--current', 'SGM_CURRENT', '_closed_notes')])
def test_a_lane_that_cannot_load_still_counts_as_asked_for(monkeypatch, flag, name, loader):
    """Otherwise the variable is ignored in silence, and only the flag reports the broken import."""
    monkeypatch.setattr(ba, loader, lambda: (_ for _ in ()).throw(ImportError('gone')))
    assert ba.lane_enabled(flag, [], {name: '1'}) is True


@pytest.mark.parametrize('answer', [([], []), PermissionError(13, 'denied')])
def test_a_note_unread_for_a_moment_is_found_again(tmp_path, monkeypatch, capsys, answer):
    """One failed read, then the file opens again at once. The lane built from that read must not be
    saved: it still matches the index, so it would hide the note until the next sgm-index."""
    meta = make_vault(tmp_path, {'long': 'filler words here. ' * 45 + 'Ticket ZX-9917 closed.',
                                 'other': 'An unrelated note about gardening and soil.'})
    db, real = tmp_path / 'lex.sqlite', lexical._chunk_note

    def fails_once(path):
        if Path(path).stem != 'long':
            return real(path)
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(lexical, '_chunk_note', fails_once)
    assert lexical.search('ZX-9917', meta, db) == []
    assert 'could not be opened' in capsys.readouterr().err
    monkeypatch.undo()
    assert titles(lexical.search('ZX-9917', meta, db), meta) == ['long']


def test_directory_in_place_of_a_note_does_not_cache_the_snippet(tmp_path):
    text = 'filler words here. ' * 45 + 'Ticket ZX-9917 closed.'
    meta = make_vault(tmp_path, {'long': text, 'other': 'An unrelated note about gardening.'})
    note, db = tmp_path / 'notes' / 'long.md', tmp_path / 'lex.sqlite'
    note.unlink()
    note.mkdir()
    assert lexical.search('ZX-9917', meta, db) == []
    note.rmdir()
    note.write_text(text, encoding='utf-8')
    assert titles(lexical.search('ZX-9917', meta, db), meta) == ['long']


def test_a_deleted_note_does_not_force_a_rebuild_every_time(vault, monkeypatch):
    """Deleted is not a passing state, so the lane is saved and reused."""
    meta, db = vault
    Path(meta[0]['path']).unlink()
    lexical.search('ERR-4013', meta, db)
    monkeypatch.setattr(lexical, 'build', lambda *a: pytest.fail('rebuilt an up-to-date lane'))
    lexical.search('ERR-4013', meta, db)


def test_unreadable_manifest_is_not_taken_for_a_missing_one(vault, tmp_path):
    """Treated as missing, an edit past character 600 would go unnoticed."""
    meta, db = vault
    (tmp_path / '_brain_e5_manifest.json').mkdir()          # exists, cannot be read as a file
    with pytest.raises(OSError):
        lexical.fingerprint(meta, db)
