# -*- coding: utf-8 -*-
"""Regression test for issue #104: relative notes path resolves to absolute.

Building an index from a relative notes path must store absolute resolved
paths so the graph hop works when recall runs from a different cwd.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlite_graph_memory import brain_ask, chunk_text  # noqa: E402
from sqlite_graph_memory.index_notes import build_index  # noqa: E402


def test_relative_notes_path_stored_as_absolute(tmp_path, monkeypatch):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.md").write_text("See [[b]] and [[b.md]].", encoding="utf-8")
    (notes / "b.md").write_text("B body long enough to form one chunk here.", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    out = tmp_path / "index"
    result = build_index(Path("notes"), out_dir=out, encoder=lambda texts: np.ones((len(texts), 4)))
    assert result["chunks"] >= 2

    meta = pickle.loads((out / "_brain_e5_meta.pkl").read_bytes())
    stored_paths = {m["path"] for m in meta}
    assert all(Path(p).is_absolute() for p in stored_paths)

    manifest = json.loads((out / "_brain_e5_manifest.json").read_text(encoding="utf-8"))
    manifest_keys = set(manifest["files"].keys())
    assert all(Path(k).is_absolute() for k in manifest_keys)
    assert manifest_keys == stored_paths

    other = tmp_path.parent / "other_cwd"
    other.mkdir(exist_ok=True)
    monkeypatch.chdir(other)
    _, meta2 = brain_ask.load_index(out / "_brain_e5.npy", out / "_brain_e5_meta.pkl")
    sims = np.ones(len(meta2), dtype="float32")
    a_idx = next(i for i, m in enumerate(meta2) if m["title"] == "a")
    added = brain_ask.expand_1hop(sims, meta2, [a_idx])
    assert len(added) >= 1, "graph hop found no neighbours from different cwd"


def test_full_text_reads_past_snippet_from_different_cwd(tmp_path, monkeypatch, capsys):
    notes = tmp_path / "notes"
    notes.mkdir()
    marker = "TAIL_MARKER_PAST_600"
    long_body = ("Filler sentence for full-text chunk check. " * 20) + marker + "."
    assert len(long_body) > 700
    (notes / "long.md").write_text(long_body, encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    out = tmp_path / "index"
    build_index(Path("notes"), out_dir=out, encoder=lambda texts: np.ones((len(texts), 4)))

    other = tmp_path.parent / "other_cwd_full_text"
    other.mkdir(exist_ok=True)
    monkeypatch.chdir(other)
    _, meta = brain_ask.load_index(out / "_brain_e5.npy", out / "_brain_e5_meta.pkl")
    idx = next(i for i, m in enumerate(meta) if m["title"] == "long")
    assert marker not in meta[idx]["snippet"]

    reader = chunk_text.Reader(meta)
    full = reader([idx])
    assert marker in full[idx]
    assert reader.cut == set()
    assert capsys.readouterr().err == ""
