"""sgm-index downloads the reranker only when the rerank is turned on.

Why: the rerank is off by default since 0.3.7, yet the first `[lite]` run still fetched
its model (~0.5 GB) that recall then never loaded.

RED-FIRST: make onnx_backend.prefetch ignore `rerank` and always fetch RERANK_REPO, and the
default test fails; never fetch it, and the SGM_RERANK=1 test fails.
"""
import sys

import pytest

from sqlite_graph_memory import index_notes, onnx_backend


def _run_index(monkeypatch, tmp_path, fetch):
    """Run the real sgm-index main() with indexing stubbed and downloads sent to `fetch`."""
    monkeypatch.setattr(onnx_backend, "_fetch", fetch)
    monkeypatch.setattr(index_notes._ba, "backend", lambda *a, **k: "onnx")
    monkeypatch.setattr(index_notes, "build_index", lambda *a, **k: {"chunks": 1, "files": 1})
    monkeypatch.setenv("BRAIN_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setattr(sys, "argv", ["sgm-index", str(tmp_path)])
    index_notes.main()


@pytest.mark.parametrize("value,expected", [
    (None, [onnx_backend.E5_REPO]),
    ("0", [onnx_backend.E5_REPO]),
    ("1", [onnx_backend.E5_REPO, onnx_backend.RERANK_REPO]),
])
def test_reranker_is_fetched_only_when_turned_on(monkeypatch, tmp_path, value, expected):
    """The embedding model is always fetched; the reranker only with SGM_RERANK=1."""
    if value is None:
        monkeypatch.delenv("SGM_RERANK", raising=False)
    else:
        monkeypatch.setenv("SGM_RERANK", value)
    fetched = []
    _run_index(monkeypatch, tmp_path, lambda repo, files: fetched.append(repo))
    assert fetched == expected


def test_offline_prefetch_does_not_fail_the_index(monkeypatch, tmp_path, capsys):
    """Offline, the index is still reported as built and the message says what is missing."""
    def offline(repo, files):
        raise OSError("no network")
    _run_index(monkeypatch, tmp_path, offline)
    out = capsys.readouterr().out
    assert "models not prefetched (OSError)" in out
    assert "indexed 1 chunks from 1 files" in out
