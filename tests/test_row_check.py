# -*- coding: utf-8 -*-
"""Vectors and descriptions from different runs are refused (row_check.py). No model, no network."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from sqlite_graph_memory import brain_ask as ba, doctor, row_check  # noqa: E402
from sqlite_graph_memory.index_notes import build_index  # noqa: E402

NPY, PKL, MAN = '_brain_e5.npy', '_brain_e5_meta.pkl', '_brain_e5_manifest.json'


class Encoder:
    """A different vector for every text, the same one every time."""

    def encode(self, texts, **kwargs):
        return np.stack([np.random.default_rng(sum(t.encode()) + len(t)).standard_normal(8) for t in texts])


@pytest.fixture
def index(tmp_path):
    notes = tmp_path / 'notes'
    notes.mkdir()
    for name in ('kiln', 'loom', 'press'):
        (notes / (name + '.md')).write_text('The %s was serviced in spring and runs quietly now.' % name,
                                            encoding='utf-8')
    out = tmp_path / 'index'
    build_index(notes, out, encoder=Encoder())
    return notes, out


def load(out):
    return ba.load_index(out / NPY, out / PKL)


def test_untouched_index_loads(index):
    emb, meta = load(index[1])
    assert emb.shape == (3, 8) and [m['title'] for m in meta] == ['kiln', 'loom', 'press']


def test_descriptions_in_another_order_are_refused(index):
    # Same length, so nothing else notices: the kiln's vector would be printed as the press.
    out = index[1]
    meta = pickle.loads((out / PKL).read_bytes())
    (out / PKL).write_bytes(pickle.dumps(meta[::-1]))
    with pytest.raises(row_check.IndexMismatch, match='descriptions'):
        load(out)


def test_vectors_in_another_order_are_refused(index):
    out = index[1]
    np.save(out / NPY, np.load(out / NPY)[::-1])
    with pytest.raises(row_check.IndexMismatch, match='vectors'):
        load(out)


def test_different_lengths_are_refused_even_without_a_manifest(index):
    out = index[1]
    np.save(out / NPY, np.load(out / NPY)[:2])
    (out / MAN).unlink()
    with pytest.raises(row_check.IndexMismatch, match='2 vectors and 3 descriptions'):
        load(out)


@pytest.mark.parametrize('broken', [NPY, PKL, MAN])
def test_failed_index_write_preserves_the_previous_index(index, monkeypatch, broken):
    notes, out = index
    previous = {path.name: path.read_bytes() for path in out.iterdir()}
    (notes / 'kiln.md').write_text('The kiln was sold in autumn and its corner is empty now.', encoding='utf-8')
    write_bytes, write_text, save = Path.write_bytes, Path.write_text, np.save

    def short_write(path, data):
        if path.name == broken:
            write_bytes(path, data[:4])
            raise OSError('disk full')
        return write_bytes(path, data)

    def short_text(path, text, *args, **kwargs):
        if path.name == broken:
            write_text(path, text[:4], *args, **kwargs)
            raise OSError('disk full')
        return write_text(path, text, *args, **kwargs)

    def short_save(path, *args, **kwargs):
        if Path(path).name == broken:
            write_bytes(Path(path), b'\x93NUM')
            raise OSError('disk full')
        return save(path, *args, **kwargs)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(Path, 'write_bytes', short_write)
        interrupted.setattr(Path, 'write_text', short_text)
        interrupted.setattr(np, 'save', short_save)
        with pytest.raises(OSError, match='disk full'):
            build_index(notes, out, encoder=Encoder())

    assert {path.name: path.read_bytes() for path in out.iterdir()} == previous
    assert load(out)[0].shape == (3, 8)
    assert build_index(notes, out, encoder=Encoder())['new_texts'] == 1
    assert any('sold in autumn' in row['snippet'] for row in load(out)[1])


def test_index_from_before_the_seal_still_loads_and_gets_one(index):
    notes, out = index
    manifest = json.loads((out / MAN).read_text(encoding='utf-8'))
    del manifest['rows']
    (out / MAN).write_text(json.dumps(manifest), encoding='utf-8')
    load(out)
    assert build_index(notes, out, encoder=Encoder())['new_texts'] == 0      # nothing re-embedded
    assert json.loads((out / MAN).read_text(encoding='utf-8'))['rows']['n'] == 3


def test_unreadable_manifest_is_reported(index, capsys):
    out = index[1]
    (out / MAN).write_text('{half a file', encoding='utf-8')
    load(out)
    assert 'row order was not checked' in capsys.readouterr().err


def test_manifest_warning_is_in_the_answer_read_by_mcp(index, monkeypatch, tmp_path, capsys):
    _, out = index
    manifest = (out / MAN).read_bytes()
    (out / MAN).write_text('{half a file', encoding='utf-8')
    answer = tmp_path / 'answer.txt'
    monkeypatch.setattr(ba, 'INDEX_DIR', out)
    monkeypatch.setattr(ba, 'EMB', out / NPY)
    monkeypatch.setattr(ba, 'META', out / PKL)
    monkeypatch.setattr(ba, 'FALLBACK_NOTES', [])
    monkeypatch.setattr(ba, 'pick_device', lambda: 'cpu')
    monkeypatch.setattr(ba, 'load_encoder', lambda dev: Encoder())
    monkeypatch.setenv('BRAIN_ANSWER_OUT', str(answer))
    monkeypatch.setattr(sys, 'argv', ['sgm-ask', '--ask', 'which machine was serviced?'])

    ba.main()

    warning = capsys.readouterr().err.strip()
    assert 'row order was not checked' in warning
    damaged_answer = answer.read_text(encoding='utf-8')
    assert damaged_answer.startswith(warning + '\n\n')

    (out / MAN).write_bytes(manifest)
    ba.main()
    assert answer.read_text(encoding='utf-8') == damaged_answer.removeprefix(warning + '\n\n')
    assert 'row order was not checked' not in capsys.readouterr().err


def test_sgm_ask_says_why_and_exits_1(index, monkeypatch, capsys):
    out = index[1]
    meta = pickle.loads((out / PKL).read_bytes())
    (out / PKL).write_bytes(pickle.dumps(meta[::-1]))
    monkeypatch.setattr(ba, 'INDEX_DIR', out)
    monkeypatch.setattr(ba, 'EMB', out / NPY)
    monkeypatch.setattr(ba, 'META', out / PKL)
    monkeypatch.setattr(ba, 'load_encoder', lambda dev=None: pytest.fail('went on with a broken index'))
    monkeypatch.setattr(sys, 'argv', ['sgm-ask', 'which machine was serviced?'])
    with pytest.raises(SystemExit) as e:
        ba.main()
    assert e.value.code == 1
    assert 'does not fit together' in capsys.readouterr().err


@pytest.mark.parametrize('name, data', [(NPY, None), (PKL, None), (PKL, b'\x80\x04'), (PKL, pickle.dumps(['a', 'b', 'c']))],
                         ids=['half matrix', 'half pickle', 'empty pickle', 'not records'])
def test_half_written_file_gives_a_reason_not_a_traceback(index, monkeypatch, capsys, name, data):
    # This is what a recall meets while sgm-index is writing.
    notes, out = index
    whole = (out / name).read_bytes()
    (out / name).write_bytes(whole[:len(whole) // 2] if data is None else data)
    monkeypatch.setattr(ba, 'INDEX_DIR', out)
    monkeypatch.setattr(ba, 'EMB', out / NPY)
    monkeypatch.setattr(ba, 'META', out / PKL)
    monkeypatch.setattr(sys, 'argv', ['sgm-ask', 'which machine was serviced?'])
    with pytest.raises(SystemExit) as e:
        ba.main()
    assert e.value.code == 1 and 'run it again' in capsys.readouterr().err
    assert doctor.check_index(out)[0] == doctor.FAIL
    build_index(notes, out, encoder=Encoder())
    assert load(out)[0].shape == (3, 8)


@pytest.mark.parametrize('name', [PKL, NPY])
def test_rebuild_after_an_unreadable_file_says_which_and_why_first(index, capsys, name):
    # Embedding everything again can take an hour; it used to start without a word.
    notes, out = index
    (out / name).write_bytes((out / name).read_bytes()[:20])
    said = []

    class Watcher(Encoder):
        def encode(self, texts):
            said.append(capsys.readouterr().err)
            return super().encode(texts)
    assert build_index(notes, out, encoder=Watcher())['new_texts'] == 3
    assert str(out / name) in said[0] and 'Error' in said[0] and 'rebuilding' in said[0]


def test_rebuild_after_a_deleted_file_is_not_reported_as_damage(index, capsys):
    notes, out = index
    (out / PKL).unlink()
    assert build_index(notes, out, encoder=Encoder())['new_texts'] == 3
    assert 'cannot read' not in capsys.readouterr().err


def test_doctor_fails_on_it(index):
    out = index[1]
    assert doctor.check_index(out)[0] == doctor.OK
    np.save(out / NPY, np.load(out / NPY)[::-1])
    status, what, _ = doctor.check_index(out)
    assert status == doctor.FAIL and 'do not belong together' in what
