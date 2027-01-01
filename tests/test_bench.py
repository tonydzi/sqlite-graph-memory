# -*- coding: utf-8 -*-
"""The bench's scorer and gate, without any model: the parts every submission relies on."""
import copy
import json
import re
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


def test_own_job_systems_leave_the_main_loop_and_have_their_own_workflow():
    """`needs: own-job` takes a system out of the serial job. The badge stays, so another workflow must rerun it."""
    yaml = pytest.importorskip('yaml')
    import ci_needs
    own = set(ci_needs.needing('own-job'))
    assert 'tangleclaw-hybrid' in own and own <= bc.ci_reproduced()

    flows = ROOT / '.github' / 'workflows'
    # run the very line the serial job builds its list with, not a copy of it
    code = re.search(r'^ *list=\$\(python -c "(.+)"\)$', (flows / 'bench.yml').read_text(encoding='utf-8'), re.M).group(1)
    out = subprocess.run([sys.executable, '-c', code], cwd=str(ROOT), capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert set(out.stdout.split()) == bc.ci_reproduced() - {'bm25'} - own

    parsed = {p: yaml.safe_load(p.read_text(encoding='utf-8')) for p in flows.glob('*.yml') if p.name != 'bench.yml'}
    for name in sorted(own):
        command = 'python bench/validate.py --reproduce %s --tolerance 0' % name
        reruns = [p for p, y in parsed.items() for job in y['jobs'].values() for step in job['steps']
                  if command in str(step.get('run', '')).splitlines()
                  and not any(k in x for x in (job, step) for k in ('if', 'continue-on-error'))]
        assert len(reruns) == 1, '%s has a CI badge, so exactly one workflow must run: %s' % (name, command)
        on = parsed[reruns[0]][True]                  # YAML 1.1 reads the key `on` as true
        paths = on['push']['paths']
        assert paths == on['pull_request']['paths'] and on['push']['branches'] == ['main']
        needed = {'bench/results/%s.json' % name, 'bench/vault/**', 'bench/questions.jsonl', 'bench/bench_core.py', 'bench/run.py',
                  'bench/validate.py', 'bench/requirements.txt', 'bench/ci_reproduced.txt', 'bench/ci_needs.py',
                  '.github/workflows/' + reruns[0].name}
        result = json.loads((bc.RESULTS / ('%s.json' % name)).read_text(encoding='utf-8'))
        assert needed | {result['system']['adapter']} <= set(paths)
        gone = [x for x in paths if not (ROOT / x.replace('/**', '')).exists()]
        assert not gone, 'these inputs moved, so a change to them no longer starts the rerun: %s' % gone


def test_hybrid_rerun_watches_the_only_src_file_the_row_runs():
    """bench-hybrid.yml lists one file of src/. That holds while the adapter uses nothing else from it."""
    code = (ROOT / 'bench' / 'adapters' / 'tangleclaw_hybrid.py').read_text(encoding='utf-8')
    assert re.findall(r'^ *(?:from|import) +sqlite_graph_memory.*$', code, re.M) == [
        '        from sqlite_graph_memory import index_notes as ix']
    assert set(re.findall(r'\bix\.(\w+)', code)) == {'chunks_of'}
    flow = (ROOT / '.github' / 'workflows' / 'bench-hybrid.yml').read_text(encoding='utf-8')
    assert flow.count("- 'src/sqlite_graph_memory/index_notes.py'\n") == 2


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
    assert overall['recall@5'] >= 0.80
    bm25_res = json.loads((ROOT / 'bench' / 'results' / 'bm25.json').read_text(encoding='utf-8'))
    assert overall['recall@5'] > bm25_res['metrics']['overall']['recall@5'], \
        'the 1-hop wikilink step must do measurable work: v1 scored exactly plain bm25'
    cfg = res['system']['config']
    assert cfg['ranker'] == 'bm25' and cfg['parent_weight'] == 0.5 and cfg['graph_neighbours'] == 2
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


# --------------------------------------------------------------------------- tangleclaw-style v2
# Red-first: each test below fails against the v1 adapter and passes with v2 (zero-overlap 1-hop
# admission, word-bounded entity gate, single ranker, lineage-safe answer extraction). Tiny
# synthetic vaults only, never bench/vault.

def _load_adapter(name):
    """Import bench/adapters/<name>.py under a private module name (no sys.path side effects)."""
    import importlib.util
    path = ROOT / 'bench' / 'adapters' / ('%s.py' % name)
    spec = importlib.util.spec_from_file_location('bench_adapter_%s_under_test' % name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tiny_vault(tmp_path, notes):
    """Write {note id: markdown} into tmp_path/vault and return that folder."""
    vault = tmp_path / 'vault'
    vault.mkdir()
    for nid, text in notes.items():
        (vault / (nid + '.md')).write_text(text, encoding='utf-8')
    return vault


def _ask(mod, vault, work, question, **kwargs):
    """Build an adapter from `mod` with kwargs, index `vault` into a fresh `work` dir, ask once."""
    work.mkdir()
    adapter = mod.make(**kwargs)
    adapter.setup(vault, work)
    return adapter, adapter.ask(question)


ZERO_OVERLAP_VAULT = {
    # the seed: the only note that shares a word with the query, and it links to the neighbour
    'project-quillmark-rollout': (
        '---\ntitle: "Quillmark rollout"\ntype: project\n---\n\n# Quillmark rollout\n\n'
        'Quillmark rollout is run by the platform group. '
        'It is built on [[tool-ferrodb-engine|the storage engine]].\n'),
    # the neighbour: ZERO words in common with the query, reachable only through the wikilink
    'tool-ferrodb-engine': (
        '---\ntitle: "Ferrodb engine"\ntype: tool\n---\n\n# Ferrodb engine\n\n'
        'Ferrodb engine is written in Zig and maintained by the platform group.\n'),
    # an island: zero overlap and no link from the seed; must stay out of the ranking
    'tool-mosscache': (
        '---\ntitle: "Mosscache"\ntype: tool\n---\n\n# Mosscache\n\n'
        'Mosscache caches results. It is written in OCaml.\n'),
}


def test_tangleclaw_zero_overlap_1hop_neighbour_enters_topk(tmp_path):
    """A linked note with no word in common with the query is admitted through the 1-hop step.

    v1 required `bm25 > 0` for a neighbour, so the graph step could only re-admit notes the lexical
    ranker had already found and the row scored exactly plain bm25."""
    mod = _load_adapter('tangleclaw')
    vault = _tiny_vault(tmp_path, ZERO_OVERLAP_VAULT)
    adapter, out = _ask(mod, vault, tmp_path / 'work', 'Quillmark rollout')
    try:
        assert out['retrieved'][0] == 'project-quillmark-rollout'
        assert 'tool-ferrodb-engine' in out['retrieved'][:3], out['retrieved']
        assert 'tool-mosscache' not in out['retrieved'], 'an unlinked zero-overlap note must not appear'
        # the admission came through the hop with an inherited (decayed) seed score, not lexical overlap
        assert adapter.last_hop['zero_overlap_admitted'] == ['tool-ferrodb-engine']
        promoted = adapter.last_hop['promoted']['tool-ferrodb-engine']
        assert promoted['own'] == 0.0 and promoted['seed'] == 'project-quillmark-rollout'
        assert abs(promoted['score'] - mod.PARENT_WEIGHT * out['top_score']) < 1e-3   # top_score is rounded to 4 places
    finally:
        adapter.teardown()


def test_tangleclaw_fts5_is_a_valid_alternative_single_ranker(tmp_path):
    """ranker='fts5' (SQLite's own bm25()) is the documented alternative to the hand-written BM25:
    same contract, same hop, so the before/after comparison in the PR can be rerun."""
    mod = _load_adapter('tangleclaw')
    vault = _tiny_vault(tmp_path, ZERO_OVERLAP_VAULT)
    adapter, out = _ask(mod, vault, tmp_path / 'work', 'Quillmark rollout', ranker='fts5')
    try:
        assert adapter.info()['config']['ranker'] == 'fts5'
        assert out['retrieved'][:2] == ['project-quillmark-rollout', 'tool-ferrodb-engine']
        assert 'tool-mosscache' not in out['retrieved']
    finally:
        adapter.teardown()
    with pytest.raises(ValueError):
        mod.make(ranker='no-such-ranker')


def test_tangleclaw_entity_gate_is_word_bounded(tmp_path):
    """The abstention gate matches whole words: a short unknown name inside a longer vault word
    (`Tern` inside `eastern` / `pattern`) is still unknown, and a sentence-initial auxiliary
    (`Does`) is not mistaken for an entity. v1 tested raw substrings of the lowercased vault."""
    mod = _load_adapter('tangleclaw')
    vault = _tiny_vault(tmp_path, {
        'site-eastern-valleys': (
            '---\ntitle: "Eastern valleys"\ntype: site\n---\n\n# Eastern valleys\n\n'
            'Oskar Vestergaard leads the eastern valleys survey. '
            'The survey follows a pattern of weekly visits.\n'),
        'person-oskar-vestergaard': (
            '---\ntitle: "Oskar Vestergaard"\ntype: person\n---\n\n# Oskar Vestergaard\n\n'
            'Oskar Vestergaard works as a surveyor. Oskar Vestergaard joined the lab in 2012.\n'),
    })
    adapter = mod.make()
    (tmp_path / 'work').mkdir()
    adapter.setup(vault, tmp_path / 'work')
    try:
        # unknown short name that is a substring of "eastern" and "pattern": must abstain
        trap = adapter.ask('Who leads Tern?')
        assert trap['answer'] is None and trap['citations'] == [], trap
        assert adapter._has_unknown_entity('Who leads Tern?')
        # a chimeric two-word name whose words both exist, but never together: must abstain
        assert adapter._has_unknown_entity('When did Oskar Pattern join the lab?')
        # known entity, possessive, hyphen-free: not gated, answered from its own note
        known = adapter.ask("What is Oskar Vestergaard's role?")
        assert known['answer'] == 'Oskar Vestergaard works as a surveyor.'
        assert not adapter._has_unknown_entity("What is Oskar Vestergaard's role?")
        # sentence-initial auxiliary is general English, not an entity: must not cause a false abstain
        aux = adapter.ask('Does Oskar Vestergaard lead the survey?')
        assert aux['answer'] == 'Oskar Vestergaard leads the eastern valleys survey.', aux
        # lowercase handling: matching is case-insensitive on both sides
        assert not adapter._has_unknown_entity('Which valleys does OSKAR VESTERGAARD survey?')
        assert not ({'Project', 'Team', 'Office', 'Lab', 'Site', 'Tool'} & mod.QWORDS)
    finally:
        adapter.teardown()


LEXICAL_TRAP_VAULT = {
    # superseded decision, lexically richer than its replacement (3x the query terms)
    'decision-2025-03-06-gannet-deadline': (
        '---\ntitle: "Project Gannet deadline (2025-03-06)"\ntype: decision\ndate: 2025-03-06\n'
        'status: superseded\nsuperseded_by: "[[decision-2025-07-20-gannet-deadline]]"\n---\n\n'
        '# Project Gannet deadline (2025-03-06)\n\n'
        'On 6 March 2025, the steering group set the deadline for [[project-gannet|Project Gannet]] '
        'to 17 February 2026. The steering group confirmed the deadline twice; the deadline stands for '
        'the whole Gannet programme and the Gannet steering group owns the deadline.\n'),
    # the live replacement, terse
    'decision-2025-07-20-gannet-deadline': (
        '---\ntitle: "Project Gannet deadline (2025-07-20)"\ntype: decision\ndate: 2025-07-20\n'
        'status: current\n---\n\n# Project Gannet deadline (2025-07-20)\n\n'
        'Deadline for [[project-gannet|Project Gannet]]: 20 August 2027, replacing the earlier decision.\n'),
    'project-gannet': (
        '---\ntitle: "Project Gannet"\ntype: project\n---\n\n# Project Gannet\n\n'
        'The goal of Project Gannet is to replace the fax line to the customs broker.\n'),
}


def test_tangleclaw_lineage_beats_lexical_trap(tmp_path):
    """Temporal lexical trap: the superseded decision out-scores its replacement on BM25 and on
    sentence overlap. Plain bm25 answers from it; tangleclaw-style follows `superseded_by`, ranks the
    live note first AND quotes it, because superseded notes leave the answer pool for a
    present-tense question. A past-tense question (`originally`) still answers from the old note."""
    tc = _load_adapter('tangleclaw')
    bm = _load_adapter('bm25')
    vault = _tiny_vault(tmp_path, LEXICAL_TRAP_VAULT)
    current_q = 'What is the current steering deadline for Project Gannet?'
    _, plain = _ask(bm, vault, tmp_path / 'work-bm25', current_q)
    assert plain['retrieved'][0] == 'decision-2025-03-06-gannet-deadline'
    assert '17 February 2026' in plain['answer'], 'the trap must really catch plain bm25'

    adapter, cur = _ask(tc, vault, tmp_path / 'work-tc', current_q)
    try:
        live, old = 'decision-2025-07-20-gannet-deadline', 'decision-2025-03-06-gannet-deadline'
        # lineage order: the live note is promoted ahead of the superseded one, both stay in the top-3
        # (project-gannet, linked from the top seed and lexically strong, may legitimately rank first)
        assert cur['retrieved'].index(live) < cur['retrieved'].index(old) <= 2, cur['retrieved']
        assert cur['answer'] is not None and '20 August 2027' in cur['answer'], cur
        assert cur['citations'][0]['note'] == 'decision-2025-07-20-gannet-deadline'

        past = adapter.ask('What deadline was originally set for Project Gannet?')
        assert past['retrieved'][0] == 'decision-2025-03-06-gannet-deadline'
        assert '17 February 2026' in past['answer'], past
    finally:
        adapter.teardown()


