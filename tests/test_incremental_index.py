# -*- coding: utf-8 -*-
"""Incremental re-embedding (issue #17): only new or changed notes get embedded.

A manifest (`_brain_e5_manifest.json`) records each note's size/mtime/hash plus a
fingerprint of the settings that change chunk content. Unchanged notes keep their
existing `.npy`/`.pkl` rows; changed/new notes are re-chunked and re-embedded;
deleted notes lose their rows. `--full` (or a corrupt/missing/stale manifest)
forces a full rebuild.

A counting fake encoder stands in for the real embedding model, so these tests
run with no model download and no network.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlite_graph_memory import index_notes, onnx_backend  # noqa: E402
from sqlite_graph_memory.index_notes import build_index  # noqa: E402
from sqlite_graph_memory.brain_ask import load_index  # noqa: E402


class CountingFakeEncoder:
    """Records every text it is asked to embed; never loads a real model."""

    def __init__(self):
        self.seen = []

    def encode(self, texts, **_kwargs):
        self.seen.extend(texts)
        return [[float(len(t))] for t in texts]


BODY_A = "Alpha note body long enough to form exactly one chunk of text here."
BODY_B = "Bravo note body long enough to form exactly one chunk of text here."
BODY_C = "Charlie note body long enough to form exactly one chunk of text here."
BODY_B_EDITED = "Bravo note body has been edited with new content for this test."


def _write_notes(notes_dir: Path):
    (notes_dir / "a.md").write_text(BODY_A, encoding="utf-8")
    (notes_dir / "b.md").write_text(BODY_B, encoding="utf-8")
    (notes_dir / "c.md").write_text(BODY_C, encoding="utf-8")


def test_first_build_embeds_every_note(tmp_path):
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    _write_notes(notes_dir)
    out_dir = tmp_path / "index"

    fake = CountingFakeEncoder()
    result = build_index(notes_dir, out_dir=out_dir, encoder=fake)

    assert len(fake.seen) == 3
    assert result["chunks"] == 3
    assert result["files"] == 3
    assert (out_dir / "_brain_e5_manifest.json").exists()


def test_unchanged_rerun_embeds_nothing(tmp_path):
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    _write_notes(notes_dir)
    out_dir = tmp_path / "index"
    build_index(notes_dir, out_dir=out_dir, encoder=CountingFakeEncoder())

    fake = CountingFakeEncoder()
    result = build_index(notes_dir, out_dir=out_dir, encoder=fake)

    assert fake.seen == []
    assert result["chunks"] == 3


def test_unchanged_rerun_uses_size_mtime_fast_path_without_rehashing(tmp_path, monkeypatch):
    """Unchanged files with matching size and mtime skip _file_hash disk reads;
    if mtime changes without content change, _file_hash runs and still skips re-embedding."""
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    _write_notes(notes_dir)
    out_dir = tmp_path / "index"
    build_index(notes_dir, out_dir=out_dir, encoder=CountingFakeEncoder())

    hashed = []
    real_hash = index_notes._file_hash

    def spy_hash(path):
        hashed.append(Path(path).name)
        return real_hash(path)

    monkeypatch.setattr(index_notes, "_file_hash", spy_hash)

    fake = CountingFakeEncoder()
    result = build_index(notes_dir, out_dir=out_dir, encoder=fake)
    assert hashed == []
    assert fake.seen == []
    assert result["chunks"] == 3

    # Touch b.md (advance mtime without changing content): only b.md is hashed, 0 re-embedded
    b_path = notes_dir / "b.md"
    st = b_path.stat()
    os.utime(b_path, (st.st_atime, st.st_mtime + 10.0))
    fake2 = CountingFakeEncoder()
    result2 = build_index(notes_dir, out_dir=out_dir, encoder=fake2)
    assert hashed == ["b.md"]
    assert fake2.seen == []
    assert result2["chunks"] == 3


def test_editing_one_note_reembeds_only_that_note(tmp_path):
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    _write_notes(notes_dir)
    out_dir = tmp_path / "index"
    build_index(notes_dir, out_dir=out_dir, encoder=CountingFakeEncoder())

    (notes_dir / "b.md").write_text(BODY_B_EDITED, encoding="utf-8")
    fake = CountingFakeEncoder()
    result = build_index(notes_dir, out_dir=out_dir, encoder=fake)

    assert len(fake.seen) == 1
    assert "edited" in fake.seen[0]
    assert result["chunks"] == 3


def test_deleting_one_note_drops_its_rows_and_stays_aligned(tmp_path):
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    _write_notes(notes_dir)
    out_dir = tmp_path / "index"
    build_index(notes_dir, out_dir=out_dir, encoder=CountingFakeEncoder())

    (notes_dir / "c.md").unlink()
    fake = CountingFakeEncoder()
    result = build_index(notes_dir, out_dir=out_dir, encoder=fake)

    assert fake.seen == []
    assert result["chunks"] == 2

    emb, meta = load_index(out_dir / "_brain_e5.npy", out_dir / "_brain_e5_meta.pkl")
    assert emb.shape[0] == len(meta) == 2
    assert not any(m["path"].endswith("c.md") for m in meta)


def test_full_flag_forces_complete_rebuild(tmp_path):
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    _write_notes(notes_dir)
    out_dir = tmp_path / "index"
    build_index(notes_dir, out_dir=out_dir, encoder=CountingFakeEncoder())

    fake = CountingFakeEncoder()
    result = build_index(notes_dir, out_dir=out_dir, encoder=fake, full=True)

    assert len(fake.seen) == 3
    assert result["chunks"] == 3


def test_full_cli_flag_is_parsed_and_forwarded(tmp_path, monkeypatch):
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    _write_notes(notes_dir)

    calls = []

    def fake_build_index(nd, out_dir=None, encoder=None, full=False):
        calls.append(full)
        return {"chunks": 3, "files": 3, "new_texts": 0}

    monkeypatch.setattr(index_notes, "build_index", fake_build_index)
    monkeypatch.setattr(sys, "argv", ["index_notes.py", str(notes_dir), "--full"])
    monkeypatch.setenv("SGM_BACKEND", "torch")
    index_notes.main()

    assert calls == [True]


def test_default_encoder_uses_onnx_backend_when_forced(tmp_path, monkeypatch):
    """When encoder=None and SGM_BACKEND=onnx, build_index loads the ONNX encoder
    via brain_ask.load_encoder() without touching sentence_transformers."""
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    _write_notes(notes_dir)
    out_dir = tmp_path / "index"

    fake_onnx_enc = CountingFakeEncoder()
    monkeypatch.setenv("SGM_BACKEND", "onnx")
    monkeypatch.setattr(onnx_backend, "Encoder", lambda: fake_onnx_enc)

    result = build_index(notes_dir, out_dir=out_dir)

    assert len(fake_onnx_enc.seen) == 3
    assert result["chunks"] == 3
    assert result["files"] == 3


def test_changed_setting_triggers_automatic_full_rebuild(tmp_path, monkeypatch):
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    _write_notes(notes_dir)
    out_dir = tmp_path / "index"
    build_index(notes_dir, out_dir=out_dir, encoder=CountingFakeEncoder())

    monkeypatch.setattr(index_notes, "SNIPPET_CHARS", 300)
    fake = CountingFakeEncoder()
    result = build_index(notes_dir, out_dir=out_dir, encoder=fake)

    assert len(fake.seen) == 3
    assert result["chunks"] == 3


def test_missing_manifest_forces_full_rebuild(tmp_path):
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    _write_notes(notes_dir)
    out_dir = tmp_path / "index"
    build_index(notes_dir, out_dir=out_dir, encoder=CountingFakeEncoder())

    (out_dir / "_brain_e5_manifest.json").unlink()
    fake = CountingFakeEncoder()
    result = build_index(notes_dir, out_dir=out_dir, encoder=fake)

    assert len(fake.seen) == 3
    assert result["chunks"] == 3


def test_corrupt_manifest_forces_full_rebuild(tmp_path):
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    _write_notes(notes_dir)
    out_dir = tmp_path / "index"
    build_index(notes_dir, out_dir=out_dir, encoder=CountingFakeEncoder())

    (out_dir / "_brain_e5_manifest.json").write_text("{not json", encoding="utf-8")
    fake = CountingFakeEncoder()
    result = build_index(notes_dir, out_dir=out_dir, encoder=fake)

    assert len(fake.seen) == 3
    assert result["chunks"] == 3


def test_manifest_with_non_dict_files_forces_full_rebuild(tmp_path):
    """R-Gate (PR #1): a syntactically valid manifest whose 'files' is a list, not a
    dict, must not reach old_files.get(...) and raise AttributeError — it should be
    treated as corrupt, like a missing or unparseable manifest."""
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    _write_notes(notes_dir)
    out_dir = tmp_path / "index"
    build_index(notes_dir, out_dir=out_dir, encoder=CountingFakeEncoder())

    manifest_path = out_dir / "_brain_e5_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"] = []
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    fake = CountingFakeEncoder()
    result = build_index(notes_dir, out_dir=out_dir, encoder=fake)

    assert len(fake.seen) == 3
    assert result["chunks"] == 3


def test_manifest_with_non_dict_file_record_forces_full_rebuild(tmp_path):
    """R-Gate (PR #1 re-review): 'files' is a dict, but one of its own per-file
    records is a list, not a dict. old_files.get(path, {}).get('hash') must not
    reach that record and raise AttributeError — it should be treated as corrupt."""
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    _write_notes(notes_dir)
    out_dir = tmp_path / "index"
    build_index(notes_dir, out_dir=out_dir, encoder=CountingFakeEncoder())

    manifest_path = out_dir / "_brain_e5_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    some_path = next(iter(manifest["files"]))
    manifest["files"][some_path] = []
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    fake = CountingFakeEncoder()
    result = build_index(notes_dir, out_dir=out_dir, encoder=fake)

    assert len(fake.seen) == 3
    assert result["chunks"] == 3


def test_npy_meta_row_mismatch_forces_full_rebuild(tmp_path):
    """R-Gate (PR #1): a readable .npy with fewer rows than _brain_e5_meta.pkl must not
    reach the boolean-mask slice and raise IndexError — it should be treated as corrupt."""
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    _write_notes(notes_dir)
    out_dir = tmp_path / "index"
    build_index(notes_dir, out_dir=out_dir, encoder=CountingFakeEncoder())

    emb_path = out_dir / "_brain_e5.npy"
    short_emb = np.load(emb_path)[:1]          # fewer rows than _brain_e5_meta.pkl's 3 entries
    np.save(emb_path, short_emb)

    fake = CountingFakeEncoder()
    result = build_index(notes_dir, out_dir=out_dir, encoder=fake)

    assert len(fake.seen) == 3
    assert result["chunks"] == 3


def _index_bytes(out_dir: Path):
    """Snapshot index files for byte-for-byte comparisons."""
    names = ("_brain_e5.npy", "_brain_e5_meta.pkl", "_brain_e5_manifest.json")
    return {name: (out_dir / name).read_bytes()
            for name in names if (out_dir / name).exists()}


def test_missing_notes_dir_exits_nonzero_and_leaves_index_untouched(tmp_path, monkeypatch, capsys):
    """Issue #130: sgm-index ./does-not-exist must not wipe BRAIN_INDEX_DIR."""
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    _write_notes(notes_dir)
    out_dir = tmp_path / "index"
    build_index(notes_dir, out_dir=out_dir, encoder=CountingFakeEncoder())
    before = _index_bytes(out_dir)

    monkeypatch.setenv("BRAIN_INDEX_DIR", str(out_dir))
    monkeypatch.setattr(sys, "argv", ["sgm-index", str(tmp_path / "does-not-exist")])

    with pytest.raises(SystemExit) as exc:
        index_notes.main()
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "notes directory not found" in err
    assert _index_bytes(out_dir) == before


def test_empty_notes_folder_does_not_overwrite_nonempty_index(tmp_path, monkeypatch, capsys):
    """Issue #130: existing folder with no .md must keep a non-empty index and exit 1."""
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    _write_notes(notes_dir)
    out_dir = tmp_path / "index"
    build_index(notes_dir, out_dir=out_dir, encoder=CountingFakeEncoder())
    before = _index_bytes(out_dir)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setenv("BRAIN_INDEX_DIR", str(out_dir))
    monkeypatch.setattr(sys, "argv", ["sgm-index", str(empty_dir)])

    with pytest.raises(SystemExit) as exc:
        index_notes.main()
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "no indexable" in err
    assert "existing index kept" in err
    assert _index_bytes(out_dir) == before

    result = build_index(empty_dir, out_dir=out_dir, encoder=CountingFakeEncoder())
    assert result["chunks"] == 0
    assert result["kept_existing"] is True
    assert _index_bytes(out_dir) == before


def test_zero_chunk_first_run_then_normal_run_does_not_crash(tmp_path):
    """Issue #130: a first empty run must not write (0, 0); the next real run succeeds."""
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    out_dir = tmp_path / "index"

    result0 = build_index(empty_dir, out_dir=out_dir, encoder=CountingFakeEncoder())
    assert result0["chunks"] == 0
    assert result0["kept_existing"] is False
    assert not (out_dir / "_brain_e5.npy").exists()

    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    _write_notes(notes_dir)
    fake = CountingFakeEncoder()
    result = build_index(notes_dir, out_dir=out_dir, encoder=fake)
    assert result["chunks"] == 3
    assert len(fake.seen) == 3


def test_legacy_zero_by_zero_index_rebuilds_on_next_real_run(tmp_path):
    """Issue #130: an already-written (0, 0) index must not crash the next real index."""
    import pickle

    out_dir = tmp_path / "index"
    out_dir.mkdir()
    np.save(out_dir / "_brain_e5.npy", np.zeros((0, 0), dtype="float32"))
    (out_dir / "_brain_e5_meta.pkl").write_bytes(pickle.dumps([]))
    (out_dir / "_brain_e5_manifest.json").write_text(
        json.dumps({"settings": index_notes._settings_fingerprint(), "files": {}}),
        encoding="utf-8",
    )

    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    _write_notes(notes_dir)
    fake = CountingFakeEncoder()
    result = build_index(notes_dir, out_dir=out_dir, encoder=fake)
    assert result["chunks"] == 3
    assert len(fake.seen) == 3


def test_readme_notes_and_skipped_count(tmp_path, monkeypatch, capsys):
    notes = tmp_path / 'notes'
    notes.mkdir()
    bodies = {'project-ouzel': 'Built with [[tool-lanternfish]]',
              'tool-lanternfish': 'written in Elixir',
              'meeting-lighthouse': 'See [[project-ouzel]]'}
    for name, body in bodies.items():
        (notes / (name + '.md')).write_text(body, encoding='utf-8')
    out = tmp_path / 'index'
    monkeypatch.setenv('BRAIN_INDEX_DIR', str(out))
    monkeypatch.setenv('SGM_BACKEND', 'torch')
    monkeypatch.setattr(sys, 'argv', ['sgm-index', str(notes)])
    monkeypatch.setattr(index_notes._ba, 'load_encoder', CountingFakeEncoder)

    index_notes.main()
    assert f'indexed 3 chunks from 3 files -> {out}' in capsys.readouterr().out
    _, meta = load_index(out / '_brain_e5.npy', out / '_brain_e5_meta.pkl')
    assert {row['title']: row['snippet'] for row in meta} == bodies

    (notes / 'empty.md').write_text('---\ndate: 2026-01-01\n---\n  \n', encoding='utf-8')
    for _ in range(2):
        index_notes.main()
        assert '1 note skipped' in capsys.readouterr().out


def test_only_empty_note_reports_skip(tmp_path, monkeypatch, capsys):
    (tmp_path / 'empty.md').write_text('  \n', encoding='utf-8')
    monkeypatch.setenv('BRAIN_INDEX_DIR', str(tmp_path / 'index'))
    monkeypatch.setattr(sys, 'argv', ['sgm-index', str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        index_notes.main()
    assert exc.value.code == 1
    assert '1 note skipped' in capsys.readouterr().err


def test_retries_short_note_cached_without_rows(tmp_path, monkeypatch):
    notes = tmp_path / 'notes'
    notes.mkdir()
    (notes / 'long.md').write_text(BODY_A, encoding='utf-8')
    (notes / 'short.md').write_text('written in Elixir', encoding='utf-8')
    out = tmp_path / 'index'
    with monkeypatch.context() as legacy:
        legacy.setattr(index_notes, 'chunks_of', lambda text: [text] if len(text) >= 40 else [])
        build_index(notes, out, encoder=CountingFakeEncoder())
    fake = CountingFakeEncoder()
    result = build_index(notes, out, encoder=fake)
    assert result['files'] == 2
    assert fake.seen == ['passage: written in Elixir']


def test_short_windows_preserve_content_without_duplicate_padding():
    assert list(index_notes.chunks_of(' ' * 1001 + 'hello' + ' ' * 300)) == ['hello']
    long_body = 'x' * 1000
    assert list(index_notes.chunks_of(long_body + ' ' * 210 + 'tail')) == [long_body]


def test_unreadable_note_is_counted_and_retried(tmp_path, monkeypatch):
    notes = tmp_path / 'notes'
    notes.mkdir()
    (notes / 'short.md').write_text('written in Elixir', encoding='utf-8')
    (notes / 'long.md').write_text(BODY_A, encoding='utf-8')
    out = tmp_path / 'index'
    file_hash = index_notes._file_hash

    def deny_one(path):
        if path.name == 'short.md':
            raise PermissionError(path)
        return file_hash(path)

    with monkeypatch.context() as denied:
        denied.setattr(index_notes, '_file_hash', deny_one)
        result = build_index(notes, out, encoder=CountingFakeEncoder())
        assert result['files'] == result['skipped'] == 1
    fake = CountingFakeEncoder()
    assert build_index(notes, out, encoder=fake)['skipped'] == 0
    assert fake.seen == ['passage: written in Elixir']
