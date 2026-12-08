"""CLI help and option parsing without a model or an existing index (issue #133)."""
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlite_graph_memory import __version__, brain_ask, doctor, index_notes  # noqa: E402


def run_cli(monkeypatch, module, prog, *args):
    monkeypatch.setattr(sys, "argv", [prog, *args])
    try:
        return module.main() or 0
    except SystemExit as exc:
        return exc.code


@pytest.fixture
def cli_files(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    index = tmp_path / "index"
    monkeypatch.setenv("BRAIN_INDEX_DIR", str(index))
    monkeypatch.delenv("BRAIN_ANSWER_OUT", raising=False)
    for name in ("BRAIN_TOPK_RETRIEVE", "SGM_PPR", "SGM_RERANK", "BRAIN_AB_JSON"):
        monkeypatch.delenv(name, raising=False)
    return index, tmp_path / "_brain_answer.txt"


@pytest.fixture
def forbid_cli_work(monkeypatch):
    unexpected = Mock(side_effect=AssertionError("informational or invalid CLI call did work"))
    monkeypatch.setattr(index_notes, "build_index", unexpected)
    monkeypatch.setattr(brain_ask, "EMB", Mock(exists=unexpected))
    monkeypatch.setattr(brain_ask, "load_encoder", unexpected)
    monkeypatch.setattr(brain_ask, "load_reranker", unexpected)
    monkeypatch.setattr(doctor, "run_checks", unexpected)


@pytest.mark.parametrize("flag", ["--help", "-h"])
@pytest.mark.parametrize("module,prog", [
    (index_notes, "sgm-index"), (brain_ask, "sgm-ask"), (doctor, "sgm-doctor"),
])
def test_help(monkeypatch, capsys, cli_files, forbid_cli_work, module, prog, flag):
    index, answer = cli_files
    index.mkdir()
    marker = index / "_brain_e5.npy"
    marker.write_bytes(b"existing index")
    answer.write_text("previous answer", encoding="utf-8")

    assert run_cli(monkeypatch, module, prog, flag) == 0

    out, err = capsys.readouterr()
    assert "usage:" in out.lower()
    assert prog in out
    assert err == ""
    assert list(index.iterdir()) == [marker]
    assert marker.read_bytes() == b"existing index"
    assert answer.read_text(encoding="utf-8") == "previous answer"


def test_index_version(monkeypatch, capsys, cli_files, forbid_cli_work):
    index, answer = cli_files
    assert run_cli(monkeypatch, index_notes, "sgm-index", "--version", "missing") == 0
    assert capsys.readouterr() == (f"sgm-index {__version__}\n", "")
    assert not index.exists()
    assert not answer.exists()


@pytest.mark.parametrize("args,exit_code", [
    (["--help"], 0),
    (["--grahp", "x"], 2),
    (["--pool", "3", "--grahp", "x"], 2),
])
@pytest.mark.parametrize("existing_answer", [None, "previous answer"])
def test_ask_early_exit_preserves_answer(
    monkeypatch, capsys, cli_files, forbid_cli_work, args, exit_code, existing_answer,
):
    index, answer = cli_files
    if existing_answer is not None:
        answer.write_text(existing_answer, encoding="utf-8")

    assert run_cli(monkeypatch, brain_ask, "sgm-ask", *args) == exit_code

    out, err = capsys.readouterr()
    if exit_code == 2:
        assert out == ""
        assert "unknown option: --grahp" in err
    assert not index.exists()
    if existing_answer is None:
        assert not answer.exists()
    else:
        assert answer.read_text(encoding="utf-8") == existing_answer


@pytest.fixture
def recall(monkeypatch, cli_files):
    index, _ = cli_files
    meta = [{"path": "note.md", "title": "Note", "snippet": "Synthetic note"}]
    retrieve = Mock(wraps=brain_ask.retrieve_candidates)
    monkeypatch.setattr(brain_ask, "EMB", Mock(exists=Mock(return_value=True)))
    monkeypatch.setattr(brain_ask, "pick_device", lambda: "cpu")
    monkeypatch.setattr(brain_ask, "load_index", lambda: (None, meta))
    monkeypatch.setattr(brain_ask, "load_encoder", Mock())
    monkeypatch.setattr(brain_ask, "query_sims", Mock(return_value=np.array([1.0])))
    monkeypatch.setattr(brain_ask, "retrieve_candidates", retrieve)
    monkeypatch.setattr(brain_ask, "expand_1hop", Mock(return_value=[]))
    monkeypatch.setattr(brain_ask, "ppr_lane", Mock(return_value=[]))
    monkeypatch.setattr(brain_ask, "load_reranker", Mock(return_value=None))
    monkeypatch.setattr(brain_ask, "AB_DB", index.parent / "turnstate.db")
    monkeypatch.setenv("SGM_NO_STAR_PROMPT", "1")
    return retrieve


@pytest.mark.parametrize("args,query", [
    (["--", "--help"], "--help"),
    (["part one", "--", "-h", "--version", "--pool", "--pool=bad", "--rerank", "--"],
     "part one -h --version --pool --pool=bad --rerank --"),
])
def test_ask_literal_query(monkeypatch, cli_files, recall, args, query):
    _, answer = cli_files
    assert run_cli(monkeypatch, brain_ask, "sgm-ask", *args) == 0
    assert brain_ask.query_sims.call_args.args[-1] == query
    assert answer.read_text(encoding="utf-8").splitlines()[0] == f"QUERY: {query}"
    brain_ask.load_reranker.assert_not_called()
    assert recall.call_args.kwargs == {}


@pytest.mark.parametrize("pool_args", [["--pool", "3"], ["--topk-retrieve=3"]])
def test_ask_recall_options(monkeypatch, cli_files, recall, pool_args):
    _, answer = cli_files
    args = [*pool_args, "--ask", "--graph", "how does memory work", "--ppr", "--rerank"]
    assert run_cli(monkeypatch, brain_ask, "sgm-ask", *args) == 0
    assert recall.call_args.kwargs == {"topk": 3}
    text = answer.read_text(encoding="utf-8")
    assert text.startswith("QUERY: how does memory work\n")
    assert "CONTEXT BUNDLE" in text
    brain_ask.expand_1hop.assert_called_once()
    brain_ask.ppr_lane.assert_called_once()
    brain_ask.load_reranker.assert_called_once_with("cpu")


def test_ask_ab_option(monkeypatch, cli_files, recall):
    _, answer = cli_files
    assert run_cli(monkeypatch, brain_ask, "sgm-ask", "--ab", "compare results") == 0
    assert answer.read_text(encoding="utf-8").startswith("A/B RECALL: compare results\n")
    brain_ask.expand_1hop.assert_called_once()
