# -*- coding: utf-8 -*-
"""Default .pkl index files must be read through the restricted unpickler.

A hostile _brain_e5_meta.pkl must be refused without executing its payload across
every reader (brain_ask, index_notes, doctor, and eval/build_gold), while normal
indexes produced by build_index continue to open as before.
"""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'eval'))

import build_gold  # noqa: E402
from sqlite_graph_memory import brain_ask as ba, doctor, index_notes, row_check  # noqa: E402


class _Encoder:
    def encode(self, texts, **_):
        v = np.stack([np.random.default_rng(list(t.encode())).standard_normal(16) for t in texts])
        return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype('float32')


class _Bomb:
    def __init__(self, target):
        self.target = target

    def __reduce__(self):
        return os.mkdir, (self.target,)


@pytest.fixture
def sample_index(tmp_path):
    notes = tmp_path / 'notes'
    notes.mkdir()
    (notes / 'alpha.md').write_text('# Alpha\n\nSynthetic note about river crossings.\n', encoding='utf-8')
    (notes / 'beta.md').write_text('# Beta\n\nSynthetic note linking to [[alpha]].\n', encoding='utf-8')
    out = tmp_path / 'index'
    index_notes.build_index(notes, out, encoder=_Encoder())
    return notes, out


def _plant_bomb(index_dir, target):
    (index_dir / '_brain_e5_meta.pkl').write_bytes(pickle.dumps([_Bomb(str(target))]))


def test_brain_ask_refuses_hostile_pickle(sample_index, tmp_path):
    _, out = sample_index
    target = tmp_path / 'ran_brain_ask'
    _plant_bomb(out, target)
    with pytest.raises(row_check.IndexMismatch, match='mkdir'):
        ba.load_index(out / '_brain_e5.npy', out / '_brain_e5_meta.pkl')
    assert not target.exists()


def test_index_notes_refuses_hostile_pickle_on_incremental_and_nonempty_check(sample_index, tmp_path, capsys):
    notes, out = sample_index
    target_nonempty = tmp_path / 'ran_nonempty'
    _plant_bomb(out, target_nonempty)
    assert index_notes._existing_index_nonempty(out / '_brain_e5.npy', out / '_brain_e5_meta.pkl') is False
    assert not target_nonempty.exists()

    target_rebuild = tmp_path / 'ran_rebuild'
    _plant_bomb(out, target_rebuild)
    result = index_notes.build_index(notes, out, encoder=_Encoder())
    assert not target_rebuild.exists()
    assert 'mkdir' in capsys.readouterr().err
    assert result['chunks'] >= 2


def test_doctor_refuses_hostile_pickle(sample_index, tmp_path):
    _, out = sample_index
    target_check = tmp_path / 'ran_doctor_check'
    _plant_bomb(out, target_check)
    status, msg, _ = doctor.check_index(out)
    assert status == doctor.FAIL
    assert 'mkdir' in msg
    assert not target_check.exists()

    target_meta = tmp_path / 'ran_doctor_meta'
    _plant_bomb(out, target_meta)
    assert doctor._load_meta(out) is None
    assert not target_meta.exists()


def test_build_gold_refuses_hostile_pickle(sample_index, tmp_path):
    _, out = sample_index
    target = tmp_path / 'ran_build_gold'
    _plant_bomb(out, target)
    with pytest.raises(pickle.UnpicklingError, match='mkdir'):
        build_gold.indexed_stems(out)
    assert not target.exists()


def test_existing_valid_pickle_index_still_opens(sample_index):
    notes, out = sample_index
    emb, meta = ba.load_index(out / '_brain_e5.npy', out / '_brain_e5_meta.pkl')
    assert emb.shape[0] == len(meta) >= 2
    assert index_notes._existing_index_nonempty(out / '_brain_e5.npy', out / '_brain_e5_meta.pkl') is True
    status, _, _ = doctor.check_index(out)
    assert status == doctor.OK
    assert doctor._load_meta(out) == meta
    stems, ambiguous = build_gold.indexed_stems(out)
    assert stems == {'alpha', 'beta'}
    assert ambiguous == set()
    # Incremental rebuild reuses the valid pickle without rebuilding everything.
    enc = _Encoder()
    res = index_notes.build_index(notes, out, encoder=enc)
    assert res['new_texts'] == 0
