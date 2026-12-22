"""`sgm-ask --rerank` no longer starts a 0.5 GB download without a word.

Why: with `[lite]` the first `--rerank` recall fetched the cross-encoder inside the call.
Nothing said what was being downloaded, how big it was, or how to do it ahead of time,
and with HF_HUB_OFFLINE=1 the call ended in a huggingface_hub traceback.

Now `sgm-index --rerank <notes_dir>` downloads it ahead of time, the first recall says
what it is about to download, and offline it stops with one plain line.

No network here: `_fetch` and `_cached` are replaced, the model and tokenizer are stubs.

RED-FIRST: on main `sgm-index --rerank` is an unknown argument (exit 2), the loader
prints nothing, and `onnx_backend.RerankerMissing` does not exist.
"""
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlite_graph_memory import brain_ask, index_notes, onnx_backend  # noqa: E402


@pytest.fixture
def loader(monkeypatch):
    """onnx_backend with every download and model load replaced; returns the fetch log."""
    fetched = []

    def fetch(repo, files):
        fetched.append(repo)
        return ["model.onnx", "tokenizer.json"]
    monkeypatch.setattr(onnx_backend, "_fetch", fetch)
    monkeypatch.setattr(onnx_backend, "_session", lambda path: "session")
    monkeypatch.setattr(onnx_backend, "_tokenizer", lambda path: "tokenizer")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    return fetched


def _index(monkeypatch, tmp_path, *args):
    monkeypatch.setattr(index_notes._ba, "backend", lambda *a, **k: "onnx")
    monkeypatch.setattr(index_notes, "build_index", lambda *a, **k: {"chunks": 1, "files": 1})
    monkeypatch.setenv("BRAIN_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.delenv("SGM_RERANK", raising=False)
    monkeypatch.setattr(sys, "argv", ["sgm-index", str(tmp_path), *args])
    index_notes.main()


def test_index_rerank_flag_downloads_the_reranker(monkeypatch, tmp_path, loader):
    """The preload command: `sgm-index --rerank` fetches it without SGM_RERANK set."""
    _index(monkeypatch, tmp_path, "--rerank")
    assert loader == [onnx_backend.E5_REPO, onnx_backend.RERANK_REPO]


def test_index_without_the_flag_still_skips_the_reranker(monkeypatch, tmp_path, loader):
    _index(monkeypatch, tmp_path)
    assert loader == [onnx_backend.E5_REPO]


def test_index_rerank_flag_on_torch_says_it_did_not_preload(monkeypatch, tmp_path, capsys, loader):
    """On the torch backend there is no prefetch step: say so instead of pretending."""
    monkeypatch.setattr(index_notes._ba, "backend", lambda *a, **k: "torch")
    monkeypatch.setattr(index_notes, "build_index", lambda *a, **k: {"chunks": 1, "files": 1})
    monkeypatch.setenv("BRAIN_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setattr(sys, "argv", ["sgm-index", str(tmp_path), "--rerank"])
    index_notes.main()
    out, err = capsys.readouterr()
    assert "only with the [lite] backend" in err
    assert "indexed 1 chunks" in out and loader == []


def test_first_use_says_what_is_downloaded_and_how_to_preload(monkeypatch, capsys, loader):
    monkeypatch.setattr(onnx_backend, "_cached", lambda repo, files: False)
    onnx_backend.CrossEncoder()
    err = capsys.readouterr().err
    assert onnx_backend.RERANK_REPO in err
    assert "0.5 GB" in err
    assert "sgm-index --rerank" in err
    assert loader == [onnx_backend.RERANK_REPO]           # and the download still happens


def test_cached_model_loads_without_a_word(monkeypatch, capsys, loader):
    monkeypatch.setattr(onnx_backend, "_cached", lambda repo, files: True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")              # offline is fine once it is cached
    onnx_backend.CrossEncoder()
    out, err = capsys.readouterr()
    assert (out, err) == ("", "")
    assert loader == [onnx_backend.RERANK_REPO]


@pytest.mark.parametrize("value", ["1", "true", "YES"])
def test_offline_without_the_model_is_a_clear_error(monkeypatch, loader, value):
    monkeypatch.setattr(onnx_backend, "_cached", lambda repo, files: False)
    monkeypatch.setenv("HF_HUB_OFFLINE", value)
    with pytest.raises(onnx_backend.RerankerMissing) as exc:
        onnx_backend.CrossEncoder()
    text = str(exc.value)
    assert "HF_HUB_OFFLINE" in text and "0.5 GB" in text and "sgm-index --rerank" in text
    assert loader == []                                    # nothing was attempted


def test_unreadable_cache_does_not_block_the_load(monkeypatch, capsys, loader):
    """If the cache cannot be inspected, load as before instead of guessing."""
    def broken(repo, files):
        raise ImportError("try_to_load_from_cache")
    monkeypatch.setattr(onnx_backend, "_cached", broken)
    onnx_backend.CrossEncoder()
    assert capsys.readouterr().err == ""
    assert loader == [onnx_backend.RERANK_REPO]


def test_ask_rerank_offline_exits_with_one_line(monkeypatch, tmp_path, capsys, loader):
    """The whole command: `sgm-ask --rerank` offline ends with exit 1 and a plain line."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SGM_BACKEND", "onnx")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(onnx_backend, "available", lambda: True)
    monkeypatch.setattr(onnx_backend, "_cached", lambda repo, files: False)
    monkeypatch.setattr(brain_ask, "EMB", Mock(exists=Mock(return_value=True)))
    monkeypatch.setattr(brain_ask, "load_index",
                        lambda: (None, [{"path": "n.md", "title": "N", "snippet": "s"}]))
    monkeypatch.setattr(brain_ask, "load_encoder", Mock())
    monkeypatch.setattr(brain_ask, "query_sims", Mock(return_value=np.array([1.0])))
    monkeypatch.setattr(sys, "argv", ["sgm-ask", "--rerank", "a question"])
    with pytest.raises(SystemExit) as exc:
        brain_ask.main()
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert err.startswith("sgm-ask: the reranker model")
    assert "Traceback" not in err and "sgm-index --rerank" in err
    assert loader == []
