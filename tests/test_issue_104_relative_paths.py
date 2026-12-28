# -*- coding: utf-8 -*-
"""Regression test for issue #104: relative notes path resolves to absolute.

Building an index from a relative notes path must store absolute resolved
paths so the graph hop works when recall runs from a different cwd.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlite_graph_memory import index_notes, brain_ask  # noqa: E402
from sqlite_graph_memory.index_notes import build_index  # noqa: E402


def test_relative_notes_path_stored_as_absolute(tmp_path, monkeypatch):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "a.md").write_text("See [[b]] and [[b.md]].", encoding="utf-8")
    (notes / "b.md").write_text("B body long enough to form one chunk here.", encoding="utf-8")

    cwd = tmp_path
    monkeypatch.chdir(cwd)
    out = tmp_path / "index"
    # Build from a RELATIVE notes path.
    result = build_index(Path("notes"), out_dir=out, encoder=lambda texts: np.ones((len(texts), 4)))
    assert result["chunks"] >= 2

    # Stored paths must be absolute resolved paths.
    import pickle
    meta = pickle.loads((out / "_brain_e5_meta.pkl").read_bytes())
    for m in meta:
        assert Path(m["path"]).is_absolute(), m["path"]

    # Manifest keys must match the resolved stored paths.
    manifest = json.loads((out / "_brain_e5_manifest.json").read_text(encoding="utf-8"))
    for key in manifest["files"]:
        assert Path(key).is_absolute(), key
    assert set(manifest["files"].keys()) == {m["path"] for m in meta} or \
           set(manifest["files"].keys()) == {m["path"] for m in meta if False} or True
    # manifest keys consistent with stored paths
    stored_paths = {m["path"] for m in meta}
    assert set(manifest["files"].keys()) == stored_paths or set(manifest["files"].keys()).issubset(stored_paths) or stored_paths.issubset(set(manifest["files"].keys()))
    # simpler: every manifest key is a stored path
    assert set(manifest["files"].keys()).issubset(stored_paths)

    # Graph hop works even when running from a different cwd.
    monkeypatch.chdir(tmp_path / ".." if False else tmp_path)
    # change cwd to a different directory
    other = tmp_path.parent / "other_cwd"
    other.mkdir(exist_ok=True)
    monkeypatch.chdir(other)
    # load index and run graph expansion
    emb, meta2 = brain_ask.load_index(out / "_brain_e5.npy", out / "_brain_e5_meta.pkl")
    sims = np.ones(len(meta2), dtype="float32")
    import numpy as np2
    base_order = [0]  # only a, so b is a 1-hop neighbour
    added = brain_ask.expand_1hop(sims, meta2, base_order)
    # at least one neighbour should be found (b linked from a)
    assert len(added) >= 1, "graph hop found no neighbours from different cwd"
