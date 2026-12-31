# -*- coding: utf-8 -*-
"""Indexes built from a relative notes path must keep working from any cwd (issue #104).

Two halves:
1. `index_notes.py` resolves note paths (`Path.resolve()`) in both chunk metadata and the
   manifest, so `--graph` and `--full-text` still open the notes after changing directory.
2. `brain_ask.py` counts unreadable paths during the 1-hop graph walk and prefixes the answer
   with a `NOTE:` naming an unreadable path when every hop candidate fails to read (e.g. an
   older index built before this fix, or notes that moved), so MCP callers never silently
   degrade to dense-only recall.

No model download, no network.
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlite_graph_memory import brain_ask as ba, index_notes, row_check  # noqa: E402


LONG_HEAD = "See [[linked]]. " + "Routine inspection notes that fill the first six hundred characters. " * 11
LONG_TAIL = "Before leaving, the coolant pump was replaced."


class _SeedVsLinkedEncoder:
    """Deterministic offline encoder: query matches `seed` strongly, `linked` weakly."""

    def __init__(self):
        self.seen = []

    def encode(self, texts, **_kwargs):
        self.seen.extend(texts)
        vecs = []
        for t in texts:
            if "seed-marker" in t or t.startswith("query:"):
                vecs.append([1.0, 0.0])
            else:
                vecs.append([0.1, 0.99])
        return np.asarray(vecs, dtype="float32")


def _wire_ask(monkeypatch, index_dir, answer_path, encoder):
    for name in ("SGM_LEX", "SGM_CURRENT", "SGM_PPR", "SGM_RERANK", "SGM_FULL_TEXT", "BRAIN_TOPK_RETRIEVE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("BRAIN_ANSWER_OUT", str(answer_path))
    monkeypatch.setenv("SGM_NO_STAR_PROMPT", "1")
    monkeypatch.setattr(ba, "INDEX_DIR", index_dir)
    monkeypatch.setattr(ba, "EMB", index_dir / "_brain_e5.npy")
    monkeypatch.setattr(ba, "META", index_dir / "_brain_e5_meta.pkl")
    monkeypatch.setattr(ba, "AB_DB", index_dir / "turnstate.db")
    monkeypatch.setattr(ba, "pick_device", lambda: "cpu")
    monkeypatch.setattr(ba, "load_encoder", lambda dev=None: encoder)
    monkeypatch.setattr(ba, "FALLBACK_NOTES", [])


def test_relative_notes_dir_stores_resolved_paths_and_manifest_keys(tmp_path, monkeypatch):
    """build_index and _chunk_note store resolved absolute paths in meta and manifest,
    and incremental re-runs stay cached whether invoked with relative or absolute paths."""
    work = tmp_path / "work"
    notes = work / "notes"
    other = tmp_path / "other"
    notes.mkdir(parents=True)
    other.mkdir()
    a = notes / "alpha.md"
    b = notes / "beta.md"
    a.write_text("Alpha note body long enough to form a chunk on its own.", encoding="utf-8")
    b.write_text("Beta note body long enough to form a chunk on its own.", encoding="utf-8")
    index_dir = tmp_path / "index"

    monkeypatch.chdir(work)
    chunk_meta, _ = index_notes._chunk_note(Path("notes") / "alpha.md")
    assert chunk_meta and chunk_meta[0]["path"] == str(a.resolve())

    enc1 = _SeedVsLinkedEncoder()
    index_notes.build_index(Path("./notes"), out_dir=index_dir, encoder=enc1)
    assert len(enc1.seen) == 2

    _, meta = ba.load_index(index_dir / "_brain_e5.npy", index_dir / "_brain_e5_meta.pkl")
    expected_paths = {str(a.resolve()), str(b.resolve())}
    assert {m["path"] for m in meta} == expected_paths
    assert all(os.path.isabs(m["path"]) for m in meta)

    manifest = json.loads((index_dir / "_brain_e5_manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["files"]) == expected_paths

    # Re-indexing with relative path in same cwd embeds nothing.
    enc2 = _SeedVsLinkedEncoder()
    index_notes.build_index(Path("./notes"), out_dir=index_dir, encoder=enc2)
    assert enc2.seen == []

    # Re-indexing with absolute path from another cwd also embeds nothing.
    monkeypatch.chdir(other)
    enc3 = _SeedVsLinkedEncoder()
    index_notes.build_index(notes, out_dir=index_dir, encoder=enc3)
    assert enc3.seen == []

    # Upgrading a legacy index that stored relative paths replaces them with resolved paths cleanly.
    monkeypatch.chdir(work)
    legacy_meta = [dict(m, path=str(Path("notes") / Path(m["path"]).name)) for m in meta]
    emb = np.load(index_dir / "_brain_e5.npy")
    legacy_manifest = {
        "settings": index_notes._settings_fingerprint(),
        "files": {m["path"]: {"size": 1, "mtime": 1.0, "hash": "legacy"} for m in legacy_meta},
        "rows": row_check.seal(emb, legacy_meta),
    }
    (index_dir / "_brain_e5_meta.pkl").write_bytes(pickle.dumps(legacy_meta))
    (index_dir / "_brain_e5_manifest.json").write_text(json.dumps(legacy_manifest), encoding="utf-8")
    enc4 = _SeedVsLinkedEncoder()
    result = index_notes.build_index(Path("./notes"), out_dir=index_dir, encoder=enc4)
    assert result["files"] == 2 and len(enc4.seen) == 2
    _, upgraded_meta = ba.load_index(index_dir / "_brain_e5.npy", index_dir / "_brain_e5_meta.pkl")
    assert {m["path"] for m in upgraded_meta} == expected_paths


def test_relative_index_keeps_graph_hop_from_another_cwd(tmp_path, monkeypatch):
    """Issue #104: `sgm-index ./notes` followed by `sgm-ask --graph` from another cwd
    must return the exact same graph neighbours as running from the indexing cwd."""
    work = tmp_path / "work"
    notes = work / "notes"
    other = tmp_path / "elsewhere"
    notes.mkdir(parents=True)
    other.mkdir()
    (notes / "seed.md").write_text("seed-marker decision note. See [[linked]] for the follow-up.", encoding="utf-8")
    (notes / "linked.md").write_text("Follow-up neighbour reached only through the 1-hop wikilink.", encoding="utf-8")
    index_dir = tmp_path / "index"

    monkeypatch.chdir(work)
    index_notes.build_index(Path("./notes"), out_dir=index_dir, encoder=_SeedVsLinkedEncoder())

    first_out = tmp_path / "first.txt"
    _wire_ask(monkeypatch, index_dir, first_out, _SeedVsLinkedEncoder())
    monkeypatch.setattr(sys, "argv", ["sgm-ask", "--pool", "1", "--graph", "--ask", "what superseded the decision"])
    ba.main()
    first = first_out.read_text(encoding="utf-8")
    assert "## linked" in first and "+graph" in first
    assert not first.startswith("NOTE:")

    monkeypatch.chdir(other)
    second_out = tmp_path / "second.txt"
    _wire_ask(monkeypatch, index_dir, second_out, _SeedVsLinkedEncoder())
    monkeypatch.setattr(sys, "argv", ["sgm-ask", "--pool", "1", "--graph", "--ask", "what superseded the decision"])
    ba.main()
    second = second_out.read_text(encoding="utf-8")
    assert "## linked" in second and "+graph" in second
    assert not second.startswith("NOTE:")
    assert second == first


def test_relative_index_keeps_full_text_from_another_cwd(tmp_path, monkeypatch, capsys):
    """Issue #104 (2026-12-27): `sgm-index notes` followed by `sgm-ask --ask --full-text`
    from another cwd must return the full chunk past 600 chars, not fall back to snippets."""
    work = tmp_path / "work"
    notes = work / "notes"
    other = tmp_path / "elsewhere"
    notes.mkdir(parents=True)
    other.mkdir()
    (notes / "report.md").write_text("seed-marker " + LONG_HEAD + LONG_TAIL, encoding="utf-8")
    (notes / "linked.md").write_text("Short companion note.", encoding="utf-8")
    index_dir = tmp_path / "index"

    monkeypatch.chdir(work)
    index_notes.build_index(Path("notes"), out_dir=index_dir, encoder=_SeedVsLinkedEncoder())

    monkeypatch.chdir(other)
    ans_out = tmp_path / "full.txt"
    _wire_ask(monkeypatch, index_dir, ans_out, _SeedVsLinkedEncoder())
    monkeypatch.setattr(sys, "argv", ["sgm-ask", "--ask", "--full-text", "which part was replaced"])
    ba.main()

    answer = ans_out.read_text(encoding="utf-8")
    assert LONG_TAIL in answer
    assert "first 600 characters only" not in answer
    assert capsys.readouterr().err == ""


def test_unreadable_graph_hop_warns_in_answer_and_stderr(tmp_path, monkeypatch, capsys):
    """Fix 2: when an existing index holds unreadable/relative paths and EVERY candidate in the
    graph hop fails to read, recall prefixes the answer with a `NOTE:` naming a missing path."""
    index_dir = tmp_path / "legacy-index"
    index_dir.mkdir()
    other = tmp_path / "elsewhere"
    other.mkdir()

    rel_seed = str(Path("notes") / "seed.md")
    rel_linked = str(Path("notes") / "linked.md")
    meta = [
        {"path": rel_seed, "title": "seed", "snippet": "seed-marker snippet", "date": ""},
        {"path": rel_linked, "title": "linked", "snippet": "linked snippet", "date": ""},
    ]
    emb = np.array([[1.0, 0.0], [0.1, 0.99]], dtype="float32")
    np.save(index_dir / "_brain_e5.npy", emb)
    (index_dir / "_brain_e5_meta.pkl").write_bytes(pickle.dumps(meta))
    manifest = {
        "settings": index_notes._settings_fingerprint(),
        "files": {},
        "rows": row_check.seal(emb, meta),
    }
    (index_dir / "_brain_e5_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    monkeypatch.chdir(other)
    ans_out = tmp_path / "legacy_answer.txt"
    _wire_ask(monkeypatch, index_dir, ans_out, _SeedVsLinkedEncoder())
    monkeypatch.setattr(sys, "argv", ["sgm-ask", "--pool", "1", "--graph", "--ask", "what superseded the decision"])
    ba.main()

    err = capsys.readouterr().err
    answer = ans_out.read_text(encoding="utf-8")
    assert answer.startswith("NOTE:")
    assert rel_seed in answer.splitlines()[0]
    assert "NOTE:" in err and rel_seed in err
    assert "QUERY: what superseded the decision" in answer

    # Entity-gated query calls expand_1hop twice inside main(); the NOTE must appear only once.
    ans_gated = tmp_path / "legacy_gated.txt"
    _wire_ask(monkeypatch, index_dir, ans_gated, _SeedVsLinkedEncoder())
    monkeypatch.setattr(sys, "argv", ["sgm-ask", "--pool", "1", "--graph", "--ask", "Alan Turing"])
    ba.main()
    gated_answer = ans_gated.read_text(encoding="utf-8")
    assert gated_answer.startswith("NOTE:")
    assert gated_answer.count("NOTE: graph expansion could not read") == 1


def test_partial_unreadable_hop_does_not_emit_full_fallback_note(tmp_path, monkeypatch):
    """If at least one note in the graph hop is readable, do not emit the all-failed NOTE."""
    present = tmp_path / "present.md"
    present.write_text("Readable note with no links.", encoding="utf-8")
    missing = tmp_path / "missing.md"
    meta = [
        {"path": str(missing), "title": "missing", "snippet": "", "date": ""},
        {"path": str(present), "title": "present", "snippet": "", "date": ""},
    ]
    sims = np.array([0.9, 0.8], dtype="float32")
    monkeypatch.setattr(ba, "FALLBACK_NOTES", [])
    assert ba.expand_1hop(sims, meta, [0, 1]) == []
    assert ba.FALLBACK_NOTES == []
