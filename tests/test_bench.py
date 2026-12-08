# -*- coding: utf-8 -*-
"""The bench's scorer and gate, without any model: the parts every submission relies on."""
import copy
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bench'))
import bench_core as bc  # noqa: E402
import make_vault  # noqa: E402


def test_generator_matches_committed_vault():
    notes, qs = make_vault.build()
    assert len(notes) >= 200 and len(qs) >= 50
    assert sum(1 for q in qs if not q['answers']) >= 10
    assert len({q['question'] for q in qs}) == len(qs), 'duplicate question text'
    vault = bc.load_vault()
    for q in qs:
        for e in q['evidence']:
            assert any(e in vault[s] for s in q['support']), q['id']


def test_scorer_on_hand_made_outputs():
    q = {'id': 'x', 'cls': 'fact', 'answers': ['2011'], 'support': ['person-ilsa-thorsby'], 'evidence': []}
    vault = bc.load_vault()
    quote = 'Ilsa Thorsby joined the lab in 2011.'
    assert quote in vault['person-ilsa-thorsby']
    good = {'id': 'x', 'retrieved': ['home', 'person-ilsa-thorsby.md'], 'answer': quote,
            'citations': [{'note': 'person-ilsa-thorsby', 'quote': quote}]}
    v = bc.score_one(q, good, vault)
    assert v['recall@5'] == 1.0 and v['answer_ok'] and v['citation_verbatim'] and v['cites_faithful'] == 1
    fake = dict(good, citations=[{'note': 'person-ilsa-thorsby', 'quote': 'Ilsa Thorsby joined the lab in 2011 and left.'}])
    v = bc.score_one(q, fake, vault)
    assert not v['citation_verbatim'] and v['cites_faithful'] == 0
    absent = {'id': 'y', 'cls': 'absent_entity', 'answers': [], 'support': [], 'evidence': []}
    assert bc.score_one(absent, {'answer': None}, vault)['abstained']
    assert not bc.score_one(absent, {'answer': 'unknown'}, vault)['abstained']


def test_answer_match_is_word_bounded():
    assert bc.contains_answer('version 4.2.1 ships', ['4.2.1'])
    assert not bc.contains_answer('in 20117', ['2011'])
    assert bc.contains_answer('Rust.', ['Rust'])


def test_every_committed_result_is_valid():
    out = subprocess.run([sys.executable, str(ROOT / 'bench' / 'validate.py')], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


def test_gate_rejects_forgeries():
    out = subprocess.run([sys.executable, str(ROOT / 'bench' / 'validate.py'), '--selftest'],
                         capture_output=True, text=True)
    assert out.returncode == 0 and 'SELFTEST PASS' in out.stdout, out.stdout


def test_inflated_number_is_caught():
    f = sorted(bc.RESULTS.glob('*.json'))[0]
    r = json.loads(f.read_text(encoding='utf-8'))
    r2 = copy.deepcopy(r)
    r2['metrics']['overall']['answer_acc'] = round((r['metrics']['overall']['answer_acc'] or 0) + 0.05, 4)
    errs = bc.check_result(r2, bc.load_questions(), bc.load_vault(), bc.tree_sha256(bc.VAULT),
                           bc.file_sha256(bc.QUESTIONS), filename=f)
    assert any('answer_acc' in e for e in errs)


def test_adapter_named_after_installed_package_is_refused(tmp_path):
    """An adapter file named like an installed package (adapters/json.py) shadows it; run.py must say so."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('bench_run_mod', ROOT / 'bench' / 'run.py')
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    clash = tmp_path / 'json.py'
    clash.write_text("SYSTEMS = {'x': {}}\n")
    assert run.shadowed_package(clash) == 'json'
    assert run.shadowed_package(tmp_path / 'no_such_pkg_zz9.py') is None
    # the adapter's own folder never counts: a module found only there is the adapter itself
    own = tmp_path / 'zz_only_here_9.py'
    own.write_text("SYSTEMS = {'y': {}}\n")
    sys.path.insert(0, str(tmp_path))
    try:
        assert run.shadowed_package(own) is None
    finally:
        sys.path.remove(str(tmp_path))
    assert all(run.shadowed_package(p) is None for p in (ROOT / 'bench' / 'adapters').glob('*.py'))


def test_ci_needs_picks_only_marked_systems(tmp_path):
    """The workflow chooses the interpreter per system from `needs:` notes; the badge ignores them."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('bench_ci_needs', ROOT / 'bench' / 'ci_needs.py')
    cn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cn)
    f = tmp_path / 'list.txt'
    f.write_text('# header, needs: ollama is only prose here\n'
                 'bm25\n'
                 'fidelis   # needs: ollama\n'
                 'both      # needs: torch, ollama\n'
                 'other     # needs: torch\n'
                 'prose     # not a needs: ollama line\n', encoding='utf-8')
    assert cn.needing('ollama', f) == ['fidelis', 'both']
    assert cn.needing('torch', f) == ['both', 'other']
    assert cn.needing('gpu', f) == []
    # the live list: the two Ollama systems are marked, and both carry the badge
    live = set(cn.needing('ollama'))
    assert live == {'fidelis', 'mem0-local'}
    assert live <= bc.ci_reproduced()


def test_tangleclaw_style_adapter_and_leaderboard_result():
    """tangleclaw-style adapter is registered, its result validates, and it appears on LEADERBOARD.md."""
    import importlib.util
    adapter_path = ROOT / 'bench' / 'adapters' / 'tangleclaw.py'
    assert adapter_path.exists(), 'missing bench/adapters/tangleclaw.py'
    spec = importlib.util.spec_from_file_location('bench_adapter_tangleclaw', adapter_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert 'tangleclaw-style' in getattr(mod, 'SYSTEMS', {}), 'tangleclaw-style not in SYSTEMS'
    assert not ({'Project', 'Team', 'Office', 'Lab'} & mod.QWORDS), 'no domain-noun stopwords in QWORDS'

    res_path = ROOT / 'bench' / 'results' / 'tangleclaw-style.json'
    assert res_path.exists(), 'missing bench/results/tangleclaw-style.json'
    res = json.loads(res_path.read_text(encoding='utf-8'))
    errs = bc.check_result(res, bc.load_questions(), bc.load_vault(),
                           bc.tree_sha256(bc.VAULT), bc.file_sha256(bc.QUESTIONS), filename=res_path)
    assert not errs, errs
    assert res['reproduce']['in_ci'] is True
    assert 'tangleclaw-style' in bc.ci_reproduced()

    overall = res['metrics']['overall']
    by_class = res['metrics']['by_class']
    assert overall['recall@5'] >= 0.76
    assert overall['citation_faithful'] == 1.0
    assert by_class['fact']['recall@5'] == 1.0
    assert by_class['bridge']['recall@5'] == 1.0
    assert by_class['temporal']['recall@5'] == 1.0
    assert by_class['temporal']['answer_acc'] == 1.0
    assert by_class['absent_entity']['abstain_correct'] == 1.0

    board = (ROOT / 'bench' / 'LEADERBOARD.md').read_text(encoding='utf-8')
    assert '[tangleclaw-style]' in board
    assert '[TangleClaw](https://github.com/Jason-Vaughan/TangleClaw)' in board

    out = subprocess.run([sys.executable, str(ROOT / 'bench' / 'validate.py')],
                         capture_output=True, text=True)
    assert out.returncode == 0 and 'VALID' in out.stdout, out.stdout + out.stderr
    rep = subprocess.run([sys.executable, str(ROOT / 'bench' / 'validate.py'),
                          '--reproduce', 'tangleclaw-style', '--tolerance', '0'],
                         capture_output=True, text=True)
    assert rep.returncode == 0, rep.stdout + rep.stderr


@pytest.mark.parametrize('failure', [None, 'setup', 'ask'])
def test_benchmark_closes_tangleclaw_workspace(monkeypatch, tmp_path, failure):
    import run as bench_run

    path, mod, kwargs = bench_run.find_system('tangleclaw-style')
    adapter = mod.make(**kwargs)
    setup, ask = adapter.setup, adapter.ask
    connection = workspace = None

    def setup_and_record(vault, work):
        nonlocal connection, workspace
        setup(vault, work)
        connection, workspace = adapter.con, work
        if failure == 'setup':
            raise RuntimeError('setup failed')

    def ask_or_fail(question):
        if failure == 'ask':
            raise RuntimeError('ask failed')
        return ask(question)

    monkeypatch.setattr(adapter, 'setup', setup_and_record)
    monkeypatch.setattr(adapter, 'ask', ask_or_fail)
    monkeypatch.setattr(mod, 'make', lambda **_: adapter)
    monkeypatch.setattr(bench_run, 'find_system', lambda _: (path, mod, kwargs))
    monkeypatch.setattr(bench_run.tempfile, 'tempdir', str(tmp_path))
    monkeypatch.setattr(sys, 'argv', ['run.py', '--system', 'tangleclaw-style', '--limit', '1'])

    try:
        if failure is None:
            assert bench_run.main() == 0
        else:
            with pytest.raises(RuntimeError, match=f'{failure} failed'):
                bench_run.main()
        assert not workspace.exists()
        with pytest.raises(sqlite3.ProgrammingError, match='closed database'):
            connection.execute('SELECT 1')
    finally:
        if connection is not None:
            connection.close()


def test_plain_rag_adapter_and_leaderboard_result():
    """plain-rag adapter is registered, its ask() deduplicates chunks, and its result validates."""
    import importlib.util
    import types
    adapter_path = ROOT / 'bench' / 'adapters' / 'plain_rag.py'
    assert adapter_path.exists(), 'missing bench/adapters/plain_rag.py'
    spec = importlib.util.spec_from_file_location('bench_adapter_plain_rag', adapter_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert 'plain-rag' in getattr(mod, 'SYSTEMS', {}), 'plain-rag not in SYSTEMS'

    adapter = mod.make()
    assert adapter.info()['config']['topk_retrieve'] == 60
    adapter.ba = types.SimpleNamespace(
        TOPK_RETRIEVE=60,
        query_sims=lambda enc, emb, q: [0.91, 0.88, 0.72],
        retrieve_candidates=lambda sims, meta, topk=60: [0, 1, 2][:topk],
    )
    adapter.enc = object()
    adapter.emb = object()
    adapter.meta = [
        {'path': '/vault/alpha.md', 'text': 'Alpha chunk 1'},
        {'path': '/vault/alpha.md', 'text': 'Alpha chunk 2'},
        {'path': '/vault/beta.md', 'text': 'Beta chunk 1'},
    ]
    adapter.raw = {
        'alpha': 'Project Heron deadline is 2025-02-07.',
        'beta': 'Unrelated note text.',
    }
    ans = adapter.ask('When is the Project Heron deadline?')
    assert ans['retrieved'] == ['alpha', 'beta']
    assert ans['answer'] == 'Project Heron deadline is 2025-02-07.'
    assert ans['citations'] == [{'note': 'alpha', 'quote': 'Project Heron deadline is 2025-02-07.'}]
    assert ans['top_score'] == 0.91
    abstain = adapter.ask('Quantum xylophone covariance?')
    assert abstain['retrieved'] == ['alpha', 'beta']
    assert abstain['answer'] is None
    assert abstain['citations'] == []

    res_path = ROOT / 'bench' / 'results' / 'plain-rag.json'
    assert res_path.exists(), 'missing bench/results/plain-rag.json'
    res = json.loads(res_path.read_text(encoding='utf-8'))
    errs = bc.check_result(res, bc.load_questions(), bc.load_vault(),
                           bc.tree_sha256(bc.VAULT), bc.file_sha256(bc.QUESTIONS), filename=res_path)
    assert not errs, errs
    assert res['system']['config']['topk_retrieve'] == 60
    assert res['reproduce']['in_ci'] is True
    assert 'plain-rag' in bc.ci_reproduced()

    board = (ROOT / 'bench' / 'LEADERBOARD.md').read_text(encoding='utf-8')
    assert '[plain-rag]' in board

    out = subprocess.run([sys.executable, str(ROOT / 'bench' / 'validate.py')],
                         capture_output=True, text=True)
    assert out.returncode == 0 and 'VALID' in out.stdout, out.stdout + out.stderr


