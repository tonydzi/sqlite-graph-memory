# -*- coding: utf-8 -*-
"""--full-text (chunk_text.py): the whole matching chunk for the reader and the reranker.

No model and no network. Each test names the bug it guards.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from sqlite_graph_memory import brain_ask as ba, chunk_text, index_notes  # noqa: E402

# The link gives the PageRank lane an edge to work with; without one it stays off.
HEAD = 'See [[garden]]. ' + 'The visit followed the usual checklist and took most of the morning. ' * 12
TAIL = 'Before leaving, the coolant pump was replaced.'


class Encoder:
    def encode(self, texts, **_):
        return np.array([[1.0, float('pump' in t)] for t in texts], 'float32')


class Judge:
    """A reranker that only likes texts naming the pump, and remembers what it was given."""

    def __init__(self):
        self.read = []

    def predict(self, pairs):
        self.read += [b for _, b in pairs]
        return [float('pump was replaced' in b) for _, b in pairs]


@pytest.fixture
def cli(tmp_path, monkeypatch):
    """-> (notes folder, judge, run(*args) -> answer text)."""
    notes, index, judge = tmp_path / 'notes', tmp_path / 'index', Judge()
    notes.mkdir()
    (notes / 'report.md').write_text(HEAD + TAIL, encoding='utf-8')
    (notes / 'garden.md').write_text('A note about soil, seeds and the weather in early spring.', encoding='utf-8')
    index_notes.build_index(notes, index, encoder=Encoder())
    for name in ('SGM_LEX', 'SGM_CURRENT', 'SGM_PPR', 'SGM_RERANK', 'SGM_FULL_TEXT', 'BRAIN_TOPK_RETRIEVE'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('BRAIN_ANSWER_OUT', str(tmp_path / 'answer.txt'))
    monkeypatch.setattr(ba, 'INDEX_DIR', index)
    monkeypatch.setattr(ba, 'EMB', index / '_brain_e5.npy')
    monkeypatch.setattr(ba, 'META', index / '_brain_e5_meta.pkl')
    monkeypatch.setattr(ba, 'AB_DB', tmp_path / 'turnstate.db')
    monkeypatch.setattr(ba, 'pick_device', lambda: 'cpu')
    monkeypatch.setattr(ba, 'load_encoder', lambda dev=None: Encoder())
    monkeypatch.setattr(ba, 'load_reranker', lambda dev=None: judge)

    def run(*args):
        monkeypatch.setattr(sys, 'argv', ['sgm-ask', *args, 'which part was replaced?'])
        ba.main()
        return (tmp_path / 'answer.txt').read_text(encoding='utf-8')
    return notes, judge, run


def test_bundle_holds_the_answer_only_with_the_flag(cli):
    _, _, run = cli
    plain, full = run('--ask'), run('--ask', '--full-text')
    assert TAIL not in plain and '/full-text' not in plain
    assert TAIL in full and '/full-text' in full
    assert 'passage: ' not in full                  # the embedder's prefix is not part of the note


def test_environment_variable_works_for_mcp(cli, monkeypatch):
    monkeypatch.setenv('SGM_FULL_TEXT', '1')
    assert TAIL in cli[2]('--ask')


@pytest.mark.parametrize('lanes', [(), ('--ppr',), ('--current',)])
def test_reranker_reads_the_chunk_only_with_the_flag(cli, lanes):
    # Every ranking path calls the reranker from its own place; none may keep the snippet.
    _, judge, run = cli
    run('--rerank', *lanes)
    assert judge.read and not any(TAIL in t for t in judge.read)
    judge.read.clear()
    text = run('--rerank', '--full-text', *lanes)
    assert any(t.startswith('report. ') and t.endswith(TAIL) for t in judge.read)
    assert text.index('report') < text.index('garden')


def test_changed_note_falls_back_and_says_so(cli, capsys):
    # Text cut from the new version could be a different passage than the one that matched.
    notes, _, run = cli
    (notes / 'report.md').write_text('Rewritten. ' + HEAD + TAIL, encoding='utf-8')
    text = run('--ask', '--full-text')
    header = next(l for l in text.splitlines() if l.startswith('## report'))
    assert 'first 600 characters only' in header and TAIL not in text
    assert 'Rewritten' not in text
    err = capsys.readouterr().err
    assert 'report.md' in err and 'changed' in err
    assert 'first 600' not in next(l for l in text.splitlines() if l.startswith('## garden'))


def test_only_the_bundle_marks_a_changed_note_and_the_docs_say_so(cli, capsys):
    # The docs promised the mark on every result line; the plain list never had it.
    notes, _, run = cli
    (notes / 'report.md').write_text('Rewritten. ' + HEAD + TAIL, encoding='utf-8')
    assert 'first 600' not in run('--rerank', '--full-text')
    assert 'report.md' in capsys.readouterr().err
    page = (Path(__file__).resolve().parents[1] / 'docs' / 'full-text.md').read_text(encoding='utf-8')
    assert 'plain list with `--rerank` has no' in page
    assert 'Only an --ask bundle' in chunk_text.__doc__


def test_unopenable_note_is_named(cli, capsys):
    notes, _, run = cli
    (notes / 'report.md').unlink()
    (notes / 'report.md').mkdir()                   # there, but cannot be read as a file
    (notes / 'report.md' / 'x').write_text('x', encoding='utf-8')
    assert 'The visit followed' in run('--ask', '--full-text')
    assert 'could not be opened' in capsys.readouterr().err


def test_flag_without_effect_says_so(cli, capsys):
    _, judge, run = cli
    assert '/full-text' not in run('--full-text')
    assert 'does nothing here' in capsys.readouterr().err
    run('--ab', '--rerank', '--full-text')
    assert not any(TAIL in t for t in judge.read)


def test_second_chunk_of_a_note_gets_its_own_text(tmp_path):
    p = tmp_path / 'long.md'
    p.write_text(''.join('Line %04d of a long log. ' % k for k in range(150)), encoding='utf-8')
    meta, texts = index_notes._chunk_note(p)
    assert len(meta) > 2
    got = chunk_text.Reader(meta)([2, 0])
    assert got == {2: texts[2][len('passage: '):], 0: texts[0][len('passage: '):]}


def test_eval_scores_what_sgm_ask_does(cli, monkeypatch, capsys):
    # A ruler that ignored the flag would print the same table twice and call the change useless.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'eval'))
    import run_eval
    judge = cli[1]
    monkeypatch.setenv('SGM_RERANK', '1')
    gold = [{'query': 'which part was replaced?', 'gold': ['report'], 'cls': 'body', 'lang': 'en'}]
    _, cfg = run_eval.score_gold(gold, progress=False)
    assert cfg['rerank_text'] == 'snippet' and not any(TAIL in t for t in judge.read)
    _, cfg = run_eval.score_gold(gold, progress=False, full_text=True)
    assert cfg['rerank_text'] == 'chunk' and any(TAIL in t for t in judge.read)
    monkeypatch.delenv('SGM_RERANK')
    monkeypatch.setattr(sys, 'argv', ['run_eval.py', '--full-text'])
    with pytest.raises(SystemExit) as e:
        run_eval.main()
    assert e.value.code == 2
