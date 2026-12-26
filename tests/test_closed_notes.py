# -*- coding: utf-8 -*-
"""Closed-note ordering (closed_notes.py): which notes count as closed and where they go.

No model and no network: similarities are written by hand. Each test names the bug it guards.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from sqlite_graph_memory import brain_ask as ba, closed_notes as cn  # noqa: E402

TODAY = '2026-06-01'


def fm(*lines):
    return '---\n' + '\n'.join(lines) + '\n---\nBody of the note.\n'


@pytest.mark.parametrize('text,want', [
    (fm('superseded_by: "[[new]]"'), {'until': '', 'by': ['new']}),
    (fm('superseded_by: "[[folder/new|the new one]]"'), {'until': '', 'by': ['folder/new']}),
    (fm('superseded_by: new-note'), {'until': '', 'by': ['new-note']}),
    (fm('superseded_by:', '  - "[[a]]"', '  - "[[b]]"', 'tags: x'), {'until': '', 'by': ['a', 'b']}),
    (fm('superseded_by:', '- "[[a]]"'), {'until': '', 'by': ['a']}),      # how Obsidian writes a list
    (fm('valid_to: 2026-03-01'), {'until': '2026-03-01', 'by': []}),
    (fm("valid_to: '2026-06-01'  # moved"), {'until': '2026-06-01', 'by': []}),
    (fm('status: superseded'), {'until': '', 'by': []}),
    (fm('valid_to: 2026-03-01').replace('\n', '\r\n'), {'until': '2026-03-01', 'by': []}),
])
def test_closed(text, want):
    assert cn.closed_info(text, TODAY) == want


@pytest.mark.parametrize('text', [
    'No frontmatter. superseded_by: "[[new]]"',
    fm('title: x'),
    fm('valid_to: 2027-01-01'),                       # ends in the future: still true today
    fm('valid_to:', 'superseded_by:'),                # the empty fields BITEMPORAL.md tells you to write
    fm('superseded_by:', 'related: "[[other]]"'),     # an empty field must not swallow the next line
    fm('superseded_by: null'), fm('superseded_by: []'), fm('superseded_by: # nothing yet'),
    fm('status: active'), '', None,
])
def test_open(text):
    assert cn.closed_info(text, TODAY) is None


@pytest.fixture
def make(tmp_path):
    def _make(notes):
        meta = []
        for name, text in notes.items():
            p = tmp_path / (name + '.md')
            p.write_text(text, encoding='utf-8')
            meta.append({'path': str(p), 'title': name, 'snippet': name})
        sims = np.linspace(0.9, 0.1, len(meta))
        return meta, sims, [(i, float(s)) for i, s in enumerate(sims)]
    return _make


def order(make, notes, topn=12):
    meta, sims, ranked = make(notes)
    out, labels = cn.apply(ranked, meta, sims, topn, today=TODAY)
    return [meta[i]['title'] for i, _ in out], {meta[i]['title']: t for i, t in labels.items()}


def test_replacement_goes_directly_above_the_note_it_replaced(make):
    got, labels = order(make, {'x': 'open', 'old': fm('superseded_by: "[[new]]"', 'valid_to: 2026-03-01'),
                               'y': 'open', 'new': 'open'})
    assert got == ['x', 'new', 'old', 'y']
    assert labels == {'old': ' closed until=2026-03-01 by=new'}


def test_replacement_below_the_cut_is_brought_in(make):
    got, _ = order(make, {'old': fm('superseded_by: "[[new]]"'), 'a': '1', 'b': '2', 'c': '3', 'new': '4'}, topn=3)
    assert got == ['new', 'old', 'a']


def test_replacement_already_above_is_not_listed_twice(make):
    got, _ = order(make, {'new': 'open', 'a': '1', 'old': fm('superseded_by: "[[new]]"')})
    assert got == ['new', 'a', 'old']


def test_chain_ends_at_the_note_that_is_open(make):
    got, _ = order(make, {'v1': fm('superseded_by: "[[v2]]"'), 'a': '1',
                          'v2': fm('superseded_by: "[[v3]]"'), 'v3': 'open'})
    assert got == ['v3', 'v1', 'a', 'v2']


@pytest.mark.parametrize('notes', [
    {'old': fm('superseded_by: "[[old]]"'), 'a': '1'},                                        # itself
    {'old': fm('superseded_by: "[[b]]"'), 'a': '1', 'b': fm('superseded_by: "[[old]]"')},     # a loop
    {'old': fm('superseded_by: "[[never-written]]"'), 'a': '1'},                              # a dead link
    {'old': fm('valid_to: 2026-03-01'), 'a': '1'},                                            # just over
])
def test_closed_without_an_open_replacement_goes_last_but_stays(make, notes):
    got, labels = order(make, notes)
    assert got[0] == 'a' and sorted(got) == sorted(notes)
    assert 'old' in labels


def test_nothing_closed_means_nothing_changes(make):
    meta, sims, ranked = make({'a': '1', 'b': fm('valid_to: 2027-01-01'), 'c': '3'})
    assert cn.apply(ranked, meta, sims, 2, today=TODAY) == (ranked[:2], {})


def test_unreadable_notes_are_reported(make, capsys):
    # An index built with a relative path and used from another folder: no note can be read, and
    # "nothing is closed" would be a false all-clear.
    meta, sims, ranked = make({'old': fm('status: superseded'), 'a': '1'})
    for m in meta:
        m['path'] = 'elsewhere/' + m['title'] + '.md'
    assert cn.apply(ranked, meta, sims, 2, today=TODAY) == (ranked, {})
    assert '2 of 2' in capsys.readouterr().err


def test_deleted_replacement_is_not_put_forward(make, capsys):
    """Its row outlives the file until the next sgm-index; nobody can check it is still true."""
    meta, sims, ranked = make({'old': fm('superseded_by: "[[new]]"'), 'a': '1', 'b': '2', 'new': 'gone'})
    Path(meta[3]['path']).unlink()
    out, _ = cn.apply(ranked, meta, sims, 3, today=TODAY)
    assert [meta[i]['title'] for i, _ in out] == ['a', 'b', 'old']
    assert 'could not be read' in capsys.readouterr().err


def test_failure_leaves_the_list_as_it_was(monkeypatch, capsys):
    monkeypatch.setattr(ba, '_closed_notes', lambda: (_ for _ in ()).throw(ImportError('gone')))
    assert ba.current_first([(0, 1.0), (1, .5)], [], [], topn=1) == ([(0, 1.0)], {})
    assert 'skipped' in capsys.readouterr().err


@pytest.mark.parametrize('env,want', [({}, False), ({'SGM_CURRENT': '0'}, False), ({'SGM_CURRENT': '1'}, True)])
def test_off_unless_asked(env, want):
    assert ba.lane_enabled('--current', [], env) is want


def test_cli_labels_the_closed_note(make, tmp_path, monkeypatch):
    meta, sims, _ = make({'old': fm('superseded_by: "[[new]]"', 'valid_to: 2020-01-01'), 'a': 'x', 'new': 'y'})
    before = {p: Path(p).read_bytes() for p in (m['path'] for m in meta)}
    monkeypatch.chdir(tmp_path)
    for name in ('SGM_LEX', 'SGM_CURRENT', 'SGM_PPR', 'SGM_RERANK', 'BRAIN_TOPK_RETRIEVE', 'BRAIN_ANSWER_OUT'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ba, 'EMB', Path(__file__))
    monkeypatch.setattr(ba, 'load_index', lambda: (None, meta))
    monkeypatch.setattr(ba, 'load_encoder', lambda dev=None: None)
    monkeypatch.setattr(ba, 'query_sims', lambda *a: sims)

    def run(*args):
        monkeypatch.setattr(sys, 'argv', ['sgm-ask', *args, '--ask', 'q'])
        ba.main()
        text = (tmp_path / '_brain_answer.txt').read_text(encoding='utf-8')
        return [line for line in text.splitlines() if line.startswith('## ')]
    assert [h.split()[1] for h in run()] == ['old', 'a', 'new']
    heads = run('--current')
    assert [h.split()[1] for h in heads] == ['new', 'old', 'a']
    assert heads[1].endswith('closed until=2020-01-01 by=new')
    assert {p: Path(p).read_bytes() for p in before} == before      # notes are only read


def test_ask_bundle_keeps_a_closed_note(make, tmp_path, monkeypatch):
    """--ask prints 8 of 12: a closed first hit moved to place 12 would vanish unlabelled."""
    meta, sims, _ = make({'old': fm('valid_to: 2020-01-01'), **{'n%d' % k: 'x' for k in range(11)}})
    monkeypatch.chdir(tmp_path)
    for name in ('SGM_LEX', 'SGM_PPR', 'SGM_RERANK', 'BRAIN_ANSWER_OUT'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ba, 'EMB', Path(__file__))
    monkeypatch.setattr(ba, 'load_index', lambda: (None, meta))
    monkeypatch.setattr(ba, 'load_encoder', lambda dev=None: None)
    monkeypatch.setattr(ba, 'query_sims', lambda *a: sims)
    monkeypatch.setattr(sys, 'argv', ['sgm-ask', '--current', '--ask', 'q'])
    ba.main()
    heads = [x for x in (tmp_path / '_brain_answer.txt').read_text(encoding='utf-8').splitlines() if x.startswith('## ')]
    assert len(heads) == 8 and heads[-1].startswith('## old ') and 'closed until=2020-01-01' in heads[-1]


def test_eval_scores_the_two_lanes_as_separate_modes(make, tmp_path, monkeypatch):
    """run_eval must measure the lanes sgm-ask runs, and only when asked for them."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
    import run_eval
    meta, sims, _ = make({'old': fm('superseded_by: "[[new]]"'), 'a': 'x', 'new': 'code ZX-9917 lives here, in full'})
    for m in meta:
        m['snippet'] = Path(m['path']).read_text(encoding='utf-8')
    monkeypatch.setattr(ba, 'INDEX_DIR', tmp_path)
    monkeypatch.setattr(ba, 'EMB', Path(__file__))
    monkeypatch.setattr(ba, 'load_index', lambda: (sims, meta))
    monkeypatch.setattr(ba, 'load_encoder', lambda dev=None: None)
    monkeypatch.setattr(ba, 'query_sims', lambda *a: sims)
    monkeypatch.delenv('SGM_RERANK', raising=False)
    gold = [{'query': 'ZX-9917', 'cls': 'title', 'lang': 'en', 'gold': ['new']}]
    rows, _ = run_eval.score_gold(gold, progress=False)
    assert set(rows[0]['res']) == {'vector', 'graph'}
    rows, _ = run_eval.score_gold(gold, progress=False, lex=True, current=True)
    res = rows[0]['res']
    assert res['graph']['ranked'] == ['old', 'a', 'new']
    assert res['lex']['ranked'][0] == 'new' and res['current']['ranked'] == ['new', 'old', 'a']
    assert ('title', 'lex') in run_eval.summarize(rows) and ('title', 'current') in run_eval.summarize(rows)
