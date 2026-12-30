# -*- coding: utf-8 -*-
"""The opt-in real-docs track, on an invented corpus in a temporary git repository. No network, no model."""
import collections
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TRACK = ROOT / 'bench' / 'real_docs'
sys.path.insert(0, str(ROOT / 'bench'))
import bench_core as bc  # noqa: E402

PAGES = {
    'docs/Harbor.md': 'Harbor lamps burn whale oil on feast days. See [[Guide/Set Up]] and [[Guide/Mill|the mill]].\n',
    'docs/Guide/Set Up.md': '# Set up\r\n\r\nThe set up takes nine minutes. Back to [[harbor#Lamps]].\r\n',
    'docs/Guide/Mill.md': 'The north mill grinds barley at dawn. [[Nowhere]] is missing. `[[Guide/Mill]]` is code.\n',
    'docs/Old/Mill.md': 'The old mill closed long ago. See [[/Guide/Mill.md|north mill]] and [[Mill@12]].\n',
    'docs/picture.txt': 'not a page\n',
    'docs/SHOUT.MD': 'not a page either: only a lowercase .md counts\n',
    'Outside.md': 'Not under docs.\n',
}
NAMES = ['Guide - Mill.md', 'Harbor.md', 'Old - Mill.md', 'Set Up.md']
QUESTIONS = [
    {'id': 'r1', 'cls': 'fact', 'question': 'What do harbor lamps burn on feast days?', 'answers': ['whale oil'],
     'support': ['harbor'], 'evidence': ['Harbor lamps burn whale oil on feast days.'], 'author': 'model-a'},
    {'id': 'r2', 'cls': 'fact', 'question': 'How long does the set up take?', 'answers': ['nine minutes'],
     'support': ['set up'], 'evidence': ['The set up takes nine minutes.'], 'author': 'model-b'},
    {'id': 'r3', 'cls': 'absent', 'question': 'Who owns the north mill?', 'answers': [], 'support': [],
     'evidence': [], 'author': 'model-b'},
]


def load(name):
    """Import one script of the track under a name no other test uses."""
    spec = importlib.util.spec_from_file_location('real_docs_test_' + name, TRACK / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fetch = load('fetch')
rc = fetch.rc


def cli(script, *args):
    """Run a script as a user would -> (exit code, output)."""
    p = subprocess.run([sys.executable, str(script)] + [str(a) for a in args], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONIOENCODING='utf-8'))
    return p.returncode, p.stdout.decode('utf-8')


def git(repo, *args):
    """Run git without this machine's configuration."""
    env = dict(os.environ, GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull)
    return subprocess.run(['git', '-C', str(repo), '-c', 'user.name=t', '-c', 'user.email=t@example.org',
                           '-c', 'core.autocrlf=false'] + list(args),
                          check=True, stdout=subprocess.PIPE, env=env).stdout.decode().strip()


def write_source(data, repo, commit, more=None):
    """Write a source.json for the invented repository."""
    src = {'repository': str(repo), 'commit': commit, 'folder': 'docs', 'flatten': 'silverbullet-v1'}
    src.update(more or {})
    (data / 'source.json').write_text(json.dumps(src), encoding='utf-8')


@pytest.fixture(scope='module')
def made(tmp_path_factory):
    """A finished track: repository, recorded corpus, questions, a bm25 row and its board, all through the scripts."""
    root = tmp_path_factory.mktemp('real_docs')
    repo, data = root / 'repo', root / 'data'
    repo.mkdir(); data.mkdir()
    git(repo, 'init', '-q')
    for name, text in PAGES.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_bytes(text.encode('utf-8'))
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '-m', 'pages')
    commit = git(repo, 'rev-parse', 'HEAD')
    write_source(data, repo, commit)
    (data / 'questions.jsonl').write_bytes(''.join(json.dumps(q) + '\n' for q in QUESTIONS).encode('utf-8'))
    for script, args in [('fetch.py', ['--record']), ('run.py', ['--system', 'bm25', '--submitted-by', 'someone']),
                         ('leaderboard.py', [])]:
        code, out = cli(TRACK / script, '--data', data, *args)
        assert code == 0, out
    return repo, data, commit


@pytest.fixture
def track(made, tmp_path):
    """A private copy of the finished track that a test may damage."""
    data = tmp_path / 'data'
    shutil.copytree(str(made[1]), str(data))
    return data


def edit_result(data, edit):
    """Change the committed bm25 row in place."""
    path = data / 'results' / 'bm25.json'
    res = json.loads(path.read_text(encoding='utf-8'))
    edit(res)
    path.write_text(json.dumps(res), encoding='utf-8')


# ------------------------------------------------------------------ flattening
def test_flattening_renames_only_repeated_names_and_retargets_links():
    pages = {k[len('docs/'):]: v for k, v in PAGES.items() if k.startswith('docs/') and k.endswith('.md')}
    flat, counts = fetch.flatten_silverbullet_v1(pages)
    assert sorted(flat) == NAMES
    assert '[[Set Up]] and [[Guide - Mill|the mill]]' in flat['Harbor.md']
    assert '[[Harbor#Lamps]]' in flat['Set Up.md']
    assert '[[Nowhere]] is missing. `[[Guide/Mill]]` is code' in flat['Guide - Mill.md']
    assert '[[Guide - Mill|north mill]] and [[Old - Mill@12]]' in flat['Old - Mill.md'], 'a bare name means the page beside it'
    assert counts == {'links_retargeted': 5, 'links_left_alone': 1, 'pages_renamed': 2}


@pytest.mark.parametrize('link, expected', [
    ('[[B/Two]]', '[[Two]]'), ('[[two]]', '[[Two]]'), ('[[^/B/two.md#Part 3|part]]', '[[Two#Part 3|part]]'),
    ('[[ Two ]]', '[[Two]]'), ('[[Elsewhere/Two]]', '[[Two]]'), ('![[Two]]', '![[Two]]'),
    ('[[Same]]', '[[A - Same]]'), ('[[B/Same]]', '[[B - Same]]'), ('[[Else/Same]]', '[[Else/Same]]'),
    ('[[#Here]]', '[[#Here]]'), ('```\n[[B/Two]]\n```', '```\n[[B/Two]]\n```'), ('`[[B/Two]]` [[B/Two]]', '`[[B/Two]]` [[Two]]'),
    ('[x](B/Two.md)', '[x](B/Two.md)'),
])
def test_how_one_link_is_rewritten(link, expected):
    pages = {'A/One.md': link, 'B/Two.md': '', 'A/Same.md': '', 'B/Same.md': ''}
    assert fetch.flatten_silverbullet_v1(pages)[0]['One.md'] == expected


def test_flattening_does_not_depend_on_page_order():
    pages = {'B/x.md': '[[A/x]]', 'A/x.md': '[[x]] [[y]]', 'y.md': '[[B/x]]'}
    assert fetch.flatten_silverbullet_v1(pages) == fetch.flatten_silverbullet_v1(dict(reversed(list(pages.items()))))


@pytest.mark.parametrize('pages', [{'A/b.md': '', 'C/b.md': '', 'A - b.md': ''}, {'Page.md': '', 'page.md': ''}])
def test_colliding_page_names_are_refused(pages):
    with pytest.raises(rc.TrackError, match='two pages would become'):
        fetch.flatten_silverbullet_v1(pages)


@pytest.mark.parametrize('name', ['..\\x.md', 'what?.md', 'a:b.md', 'A/x*.md'])
def test_a_name_that_windows_cannot_store_is_refused(name):
    with pytest.raises(rc.TrackError, match='every platform'):
        fetch.flatten_silverbullet_v1({name: ''})


# ------------------------------------------------------------------ fetching and verifying
def test_fetch_takes_only_regular_pages_below_the_subfolder(made):
    names = sorted(p.name for p in (made[1] / 'cache' / 'corpus').iterdir())
    assert names == NAMES
    src = json.loads((made[1] / 'source.json').read_text(encoding='utf-8'))
    assert src['pages'] == 4 and src['tree_sha256'] == bc.tree_sha256(made[1] / 'cache' / 'corpus')
    assert (src['links_retargeted'], src['links_left_alone'], src['pages_renamed']) == (5, 1, 2)
    assert b'\r' not in (made[1] / 'cache' / 'corpus' / 'Set Up.md').read_bytes()


def test_a_second_fetch_gives_the_recorded_corpus(made, tmp_path):
    code, out = cli(TRACK / 'fetch.py', '--data', made[1], '--out', tmp_path / 'again')
    assert code == 0 and 'verified' in out, out
    assert bc.tree_sha256(tmp_path / 'again') == bc.tree_sha256(made[1] / 'cache' / 'corpus')
    code, out = cli(TRACK / 'fetch.py', '--data', made[1], '--out', tmp_path / 'again')
    assert code == 1 and 'already exists' in out


@pytest.mark.skipif(sys.platform == 'win32', reason='creating symlinks needs a privilege on Windows')
def test_a_symlinked_page_is_not_followed(made, tmp_path):
    repo = tmp_path / 'repo'
    shutil.copytree(str(made[0]), str(repo), symlinks=True)
    os.symlink('../Outside.md', str(repo / 'docs' / 'Link.md'))
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '-m', 'link')
    pages = fetch.fetch_pages({'repository': str(repo), 'commit': git(repo, 'rev-parse', 'HEAD'), 'folder': 'docs'},
                              new_dir(tmp_path / 'work'))
    assert 'Link.md' not in pages and 'Harbor.md' in pages


def new_dir(path):
    """Create a folder and return it."""
    path.mkdir()
    return path


def test_another_commit_is_refused_and_leaves_nothing_behind(made, track, tmp_path):
    repo = tmp_path / 'repo'
    shutil.copytree(str(made[0]), str(repo))
    (repo / 'docs' / 'Harbor.md').write_text('Harbor lamps burn tallow.\n', encoding='utf-8')
    git(repo, 'commit', '-q', '-a', '-m', 'changed')
    src = json.loads((track / 'source.json').read_text(encoding='utf-8'))
    write_source(track, repo, git(repo, 'rev-parse', 'HEAD'), {'pages': src['pages'], 'tree_sha256': src['tree_sha256']})
    code, out = cli(TRACK / 'fetch.py', '--data', track, '--out', tmp_path / 'x' / 'corpus')
    assert code == 1 and 'changed page Harbor.md' in out, out
    assert list((tmp_path / 'x').iterdir()) == []


@pytest.mark.parametrize('damage, message', [
    (lambda c: (c / 'Harbor.md').write_text('Tallow.', encoding='utf-8'), 'changed page Harbor.md'),
    (lambda c: (c / 'Harbor.md').unlink(), 'missing page Harbor.md'),
    (lambda c: (c / 'new.md').write_text('New.', encoding='utf-8'), 'extra file new.md'),
    (lambda c: (new_dir(c / 'sub') / 'new.md').write_text('New.', encoding='utf-8'), 'extra file sub/new.md'),
])
def test_a_damaged_corpus_stops_every_script(track, damage, message):
    corpus = track / 'cache' / 'corpus'
    damage(corpus)
    for script, args in [('fetch.py', ['--check', corpus]), ('run.py', ['--system', 'bm25']),
                         ('validate.py', ['--corpus', corpus])]:
        code, out = cli(TRACK / script, '--data', track, *args)
        assert code == 1 and message in out, (script, out)


@pytest.mark.parametrize('field, value', [('commit', 'main'), ('commit', 'abc1234'), ('folder', '../x'), ('folder', '/x'),
                                          ('repository', '--upload-pack=x'), ('repository', '')])
def test_a_source_that_pins_nothing_is_refused(tmp_path, field, value):
    write_source(tmp_path, 'https://example.org/r', 'a' * 40, {field: value})
    with pytest.raises(rc.TrackError, match='source.json'):
        rc.load_source(tmp_path)


@pytest.mark.parametrize('fact', ['pages', 'tree_sha256', 'links_retargeted', 'links_left_alone', 'pages_renamed'])
def test_a_recorded_fact_is_never_overwritten_or_ignored(track, tmp_path, fact):
    src = json.loads((track / 'source.json').read_text(encoding='utf-8'))
    src[fact] = 'x'
    (track / 'source.json').write_text(json.dumps(src), encoding='utf-8')
    for args in ([], ['--record']):
        code, out = cli(TRACK / 'fetch.py', '--data', track, '--out', tmp_path / 'c', *args)
        assert code == 1 and "says %s is 'x'" % fact in out and not (tmp_path / 'c').exists(), out
    assert json.loads((track / 'source.json').read_text(encoding='utf-8')) == src


def test_an_unknown_flattening_rule_is_refused(made, tmp_path):
    write_source(tmp_path, made[0], made[2], {'flatten': 'other-rule'})
    with pytest.raises(rc.TrackError, match='other-rule'):
        fetch.build(tmp_path, tmp_path / 'corpus')


# ------------------------------------------------------------------ questions
@pytest.mark.parametrize('change, message', [
    ({'id': 'r1'}, 'used twice'), ({'support': []}, 'both be given'), ({'support': ['Set Up.md']}, 'note ids'),
    ({'answers': 'nine'}, 'list of strings'), ({'answers': [' ']}, 'list of strings'), ({'author': 'a | b'}, 'plain name'),
])
def test_bad_questions_are_refused(tmp_path, change, message):
    qs = [QUESTIONS[0], dict(QUESTIONS[1], **change)]
    (tmp_path / 'questions.jsonl').write_text('\n'.join(json.dumps(q) for q in qs), encoding='utf-8')
    with pytest.raises(rc.TrackError, match=message):
        rc.load_questions(tmp_path)


def test_support_and_evidence_must_stand_in_the_corpus():
    vault = {'harbor': 'Harbor lamps burn tallow.'}
    errs = rc.question_problems(QUESTIONS, vault)
    assert any('r1: evidence' in e for e in errs) and any('set up is not in the corpus' in e for e in errs)
    assert not any(e.startswith('r3') for e in errs)


# ------------------------------------------------------------------ runner, validator and board
def test_the_bm25_adapter_runs_unmodified(made):
    res = json.loads((made[1] / 'results' / 'bm25.json').read_text(encoding='utf-8'))
    assert res['schema'] == rc.SCHEMA != bc.SCHEMA
    assert res['reproduce']['in_ci'] is False and 'bm25' in bc.ci_reproduced()
    assert res['system']['adapter'] == 'bench/adapters/bm25.py' and res['submitted_by'] == 'someone'
    by_id = {o['id']: o for o in res['per_question']}
    assert by_id['r1']['retrieved'][0] == 'harbor' and 'whale oil' in by_id['r1']['answer']
    assert res['metrics']['overall']['recall@5'] == 1.0 and res['metrics']['overall']['citation_faithful'] == 1.0


def test_a_smoke_run_writes_nothing(track):
    (track / 'results' / 'bm25.json').unlink()
    code, out = cli(TRACK / 'run.py', '--data', track, '--system', 'bm25', '--limit', '1')
    assert code == 0 and 'nothing written' in out and list((track / 'results').iterdir()) == []


def test_a_rerun_keeps_the_notes(track):
    edit_result(track, lambda r: r.update(notes='A caveat.'))
    assert cli(TRACK / 'run.py', '--data', track, '--system', 'bm25')[0] == 0
    assert json.loads((track / 'results' / 'bm25.json').read_text(encoding='utf-8'))['notes'] == 'A caveat.'


def test_offline_check_says_that_quotes_were_not_checked(made):
    code, out = cli(TRACK / 'validate.py', '--data', made[1], '--offline')
    assert code == 0 and 'quotes not checked' in out and 'VALID' not in out.splitlines(), out
    code, out = cli(TRACK / 'validate.py', '--data', made[1], '--corpus', made[1] / 'cache' / 'corpus')
    assert code == 0 and out.splitlines()[-1] == 'VALID' and 'not checked' not in out, out


def test_exit_code_zero_must_be_asked_for(made):
    for args in ([], ['--corpus', ''], ['--offline', '--corpus', made[1] / 'cache' / 'corpus']):
        code, out = cli(TRACK / 'validate.py', '--data', made[1], *args)
        assert code == 2 and 'VALID' not in out, out


def test_an_invented_quote_needs_the_pages_to_be_seen(track):
    edit_result(track, lambda r: r['per_question'][0].update(
        citations=[{'note': 'harbor', 'quote': 'Harbor lamps burn whale oil every single night.'}]))
    assert cli(TRACK / 'validate.py', '--data', track, '--offline')[0] == 0
    code, out = cli(TRACK / 'validate.py', '--data', track, '--corpus', track / 'cache' / 'corpus')
    assert code == 1 and 'citation_verbatim' in out


@pytest.mark.parametrize('edit', [
    lambda r: r['metrics']['overall'].update(answer_acc=0.123),
    lambda r: r['per_question'][0].update(answer=None),
    lambda r: r['per_question'][0].update(retrieved=[]),
    lambda r: r['reproduce'].update(in_ci=True),
    lambda r: r.update(schema=bc.SCHEMA),
    lambda r: r.update(per_question='none'),
    lambda r: r.update(metrics={}),
    lambda r: r['metrics'].update(by_class=[]),
    lambda r: r['metrics']['overall'].pop('citation_faithful'),
    lambda r: r['metrics']['overall'].update(citation_faithful=None),
    lambda r: r['metrics']['overall'].update(citation_verbatim='1'),
])
def test_forged_results_are_rejected_without_the_pages(track, edit):
    edit_result(track, edit)
    code, out = cli(TRACK / 'validate.py', '--data', track, '--offline')
    assert code == 1 and 'INVALID' in out and 'Traceback' not in out, out


def reproduce(data, *args):
    """Rerun bm25 against the committed row of a track -> (exit code, output)."""
    return cli(TRACK / 'validate.py', '--data', data, '--corpus', data / 'cache' / 'corpus', '--reproduce', 'bm25', *args)


def test_reproduce_passes_and_leaves_the_committed_files_alone(track):
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in track.rglob('*') if p.is_file()}
    code, out = reproduce(track, '--tolerance', '0')
    assert code == 0 and out.splitlines()[-2:] == [
        'reproduce bm25: worst metric drift 0.0000 (tolerance 0.0000); 0/3 questions changed (max 0)',
        'ok   bm25 reproduces'], out
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in track.rglob('*') if p.is_file()}


@pytest.mark.parametrize('claimed, args, code', [
    (0.9, [], 1), (0.9, ['--tolerance', '0.05'], 1), (0.9, ['--tolerance', '0.2'], 0),
    (float('nan'), ['--tolerance', '0.5'], 1), ('1.0', ['--tolerance', '0.5'], 1), (0.9, ['--tolerance', 'nan'], 1),
])
def test_reproduce_measures_the_drift_of_a_changed_metric(track, claimed, args, code):
    edit_result(track, lambda r: r['metrics']['overall'].update(answer_acc=claimed))
    got, out = reproduce(track, *args)
    assert got == code and 'overall.answer_acc %r -> 1.0' % claimed in out and '0/3 questions changed' in out, out
    assert ('do not reproduce' in out) == bool(code)


@pytest.mark.parametrize('edit', [
    lambda o: o.update(answer='The north mill grinds oats at dawn.'),
    lambda o: o.update(retrieved=o['retrieved'][::-1]),
    lambda o: o.update(citations=[]),
])
def test_reproduce_sees_a_changed_reply_that_moves_no_metric(track, edit):
    edit_result(track, lambda r: edit(r['per_question'][2]))
    code, out = reproduce(track, '--tolerance', '1')
    assert code == 1 and 'changed questions: r3' in out and 'worst metric drift 0.0000' in out and '1/3 questions changed' in out, out


@pytest.mark.parametrize('edit', [
    lambda r: r.update(vault_sha256='0' * 64), lambda r: r.update(questions_sha256='0' * 64),
    lambda r: r['per_question'].pop(), lambda r: r['metrics']['overall'].pop('answer_acc'),
    lambda r: r['metrics']['by_class'].pop('fact'), lambda r: r['metrics']['by_class'].update(extra={}),
    lambda r: r['reproduce'].update(in_ci=True),
])
def test_reproduce_refuses_a_file_it_cannot_compare(track, edit):
    edit_result(track, edit)
    code, out = reproduce(track, '--tolerance', '1')
    assert code == 1 and 'cannot be compared' in out and 'Traceback' not in out, out


def test_reproduce_refuses_a_damaged_corpus_before_running(track):
    (track / 'cache' / 'corpus' / 'Harbor.md').write_text('Tallow.', encoding='utf-8')
    code, out = reproduce(track)
    assert code == 1 and 'changed page Harbor.md' in out, out
    assert out.count('changed page') == 1 and 'did not finish' not in out, 'the rerun must not even start: ' + out


def test_reproduce_needs_the_corpus_and_a_committed_system(track):
    for args in (['--reproduce', 'bm25'], ['--offline', '--reproduce', 'bm25'], ['--selftest', '--reproduce', 'bm25']):
        code, out = cli(TRACK / 'validate.py', '--data', track, *args)
        assert code == 2 and 'ok ' not in out, out
    corpus = track / 'cache' / 'corpus'
    for name in ('no-such-system', '../results/bm25', ''):
        code, out = cli(TRACK / 'validate.py', '--data', track, '--corpus', corpus, '--reproduce', name)
        assert code == 1 and 'no committed result' in out and 'there are: bm25' in out, out


def test_reproduce_fails_when_the_system_cannot_run(track):
    row = json.loads((track / 'results' / 'bm25.json').read_text(encoding='utf-8'))
    row['system']['name'] = 'ghost'
    (track / 'results' / 'ghost.json').write_text(json.dumps(row), encoding='utf-8')
    code, out = cli(TRACK / 'validate.py', '--data', track, '--corpus', track / 'cache' / 'corpus', '--reproduce', 'ghost')
    assert code == 1 and 'did not finish' in out and 'Traceback' not in out, out


def test_selftest_passes():
    code, out = cli(TRACK / 'validate.py', '--selftest')
    assert code == 0 and 'SELFTEST PASS' in out, out


def test_board_shows_counts_and_the_author_split(made):
    text = (made[1] / 'LEADERBOARD.md').read_text(encoding='utf-8')
    assert '3 questions (2 answerable, 1 scored as unanswerable)' in text
    assert 'right (of 2) | wrongly refused (of 2) | refused, unanswerable (of 1)' in text
    row = next(l for l in text.splitlines() if l.startswith('| [bm25]'))
    assert '| 2 | 0 | 0 | 2 of 3 | 1.000 | 1.000 | self-reported | someone |' in row
    assert '| bm25 | model-a | 1 of 1 | 0 of 0 |' in text and '| bm25 | model-b | 1 of 1 | 0 of 1 |' in text


def test_board_has_no_author_split_without_authors(track):
    qs = [{k: v for k, v in q.items() if k != 'author'} for q in QUESTIONS]
    (track / 'questions.jsonl').write_text('\n'.join(json.dumps(q) for q in qs), encoding='utf-8')
    assert 'By question author' not in load('leaderboard').render(track)


ERRATUM = {'id': 'r3', 'reason': 'The old mill page names the owner.', 'answered_by': ['old - mill', 'harbor']}


def test_errata_show_refusals_both_ways_and_keep_the_score(track):
    edit_result(track, lambda r: r['per_question'][2].update(answer=None, citations=[]))
    before = load('leaderboard').render(track)
    (track / 'errata.json').write_text(json.dumps([ERRATUM]), encoding='utf-8')
    text = load('leaderboard').render(track)
    assert 'refused, unanswerable (of 1) | the same without errata (of 0) |' in text and 'without errata' not in before
    assert '| 2 | 0 | 1 | 2 of 2 |' in before and '| 2 | 0 | 1 | 0 | 2 of 2 |' in text
    assert '- `r3`, answered by `old - mill`, `harbor`: The old mill page names the owner.' in text


@pytest.mark.parametrize('errata, message', [
    ([dict(ERRATUM, id='r1')], 'not an unanswerable'), ([ERRATUM, ERRATUM], 'listed twice'), ([dict(ERRATUM, id=['r3'])], 'not an'),
    ([dict(ERRATUM, reason='a | b')], 'plain line'), ([dict(ERRATUM, answered_by=['Old - Mill.md'])], 'note id'),
    ([dict(ERRATUM, answered_by='harbor')], 'must be a list'), ([dict(ERRATUM, answered_by=[])], 'must be a list'),
    (ERRATUM, 'must be a list'),
])
def test_bad_errata_are_refused(track, errata, message):
    (track / 'errata.json').write_text(json.dumps(errata), encoding='utf-8')
    code, out = cli(TRACK / 'validate.py', '--data', track, '--offline')
    assert code == 1 and message in out and 'Traceback' not in out, out


def test_errata_must_name_a_page_of_the_corpus(track):
    (track / 'errata.json').write_text(json.dumps([dict(ERRATUM, answered_by=['harbor', 'nowhere'])]), encoding='utf-8')
    for script, args in [('run.py', ['--system', 'bm25']), ('validate.py', ['--corpus', track / 'cache' / 'corpus'])]:
        code, out = cli(TRACK / script, '--data', track, *args)
        assert code == 1 and 'page nowhere is not in the corpus' in out, out


def test_a_stale_board_is_rejected(track):
    with open(str(track / 'LEADERBOARD.md'), 'a', encoding='utf-8') as fh:
        fh.write('one more line\n')
    code, out = cli(TRACK / 'validate.py', '--data', track, '--offline')
    assert code == 1 and 'stale' in out


def test_missing_data_is_explained_without_a_traceback(tmp_path):
    for script, args in [('fetch.py', []), ('run.py', ['--system', 'bm25']), ('leaderboard.py', []), ('validate.py', ['--offline'])]:
        code, out = cli(TRACK / script, '--data', tmp_path, *args)
        assert code == 1 and out.startswith('FAIL') and 'is missing' in out and 'Traceback' not in out, (script, out)


# ------------------------------------------------------------------ the committed SilverBullet data
def test_the_committed_questions_are_the_scored_ones():
    assert bc.file_sha256(TRACK / 'questions.jsonl') == 'ddf519302c78ee78df664750b82191f74479f24800de70d2e2c9ba7a1e975116'
    qs = rc.load_questions(TRACK)                    # also refuses repeated ids and malformed lines
    assert collections.Counter(q['cls'] for q in qs) == {'fact': 48, 'bridge': 12, 'absent': 30}
    assert all((q['cls'] == 'absent') == (not q['answers']) for q in qs)
    assert collections.Counter(q['author'] for q in qs) == {'SGM-Arc-PRR': 60, 'ChatGPT': 30}


def test_the_committed_errata_name_pages_of_the_corpus():
    errata = rc.load_errata(TRACK, rc.load_questions(TRACK))
    assert [e['id'] for e in errata] == ['a047', 'a051']
    assert rc.errata_problems(errata, page_ids()) == []


def page_ids():
    """The note ids of the committed manifest."""
    return {bc.note_id(name) for name in rc.load_manifest(TRACK)}


def test_the_committed_source_and_manifest_agree():
    src, manifest = rc.load_source(TRACK), rc.load_manifest(TRACK)
    assert src['repository'] == 'https://github.com/silverbulletmd/silverbullet'
    assert src['commit'] == '005e079cd98f218f3c32fad41ce4f58a2d1668c5' and src['folder'] == 'docs'
    assert src['flatten'] in fetch.FLATTENERS
    assert src['tree_sha256'] == 'c2e5e982bfb639848390738447e01ed2b875dffc99c229316e1a8d9933fc2dc4'
    assert src['pages'] == len(manifest) == len(page_ids()) == 301
    assert all('/' not in name and name.endswith('.md') and not fetch.UNSAFE_NAME_RX.search(name) for name in manifest)


def test_every_support_page_is_in_the_manifest():
    assert {s for q in rc.load_questions(TRACK) for s in q['support']} <= page_ids()


def test_the_license_is_the_file_from_the_pinned_commit():
    data = (TRACK / 'LICENSE.silverbullet').read_bytes().replace(b'\r\n', b'\n')
    blob = hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
    assert blob == 'bc1ccb41adfe59f32908a6652ef9f3abedeaec98', 'git blob hash of LICENSE.md at that commit'


def test_the_readme_discloses_authors_errata_and_the_open_status():
    text = (TRACK / 'README.md').read_text(encoding='utf-8')
    questions = rc.load_questions(TRACK)
    for word in ['This is an open diagnostic.', 'in training'] + sorted({q['author'] for q in questions}) + [
            e['id'] for e in rc.load_errata(TRACK, questions)]:
        assert word in text, word


def test_the_committed_results_and_board_pass_the_offline_check():
    code, out = cli(TRACK / 'validate.py', '--offline')
    assert code == 0 and 'LEADERBOARD.md matches' in out and 'quotes not checked' in out, out
    assert {p.stem for p in rc.result_files(TRACK)} == {
        'bm25', 'plain-rag', 'sqlite-fts5', 'sqlite-graph-memory', 'sqlite-graph-memory-vector', 'tangleclaw-hybrid',
        'tangleclaw-style'}


def test_the_readme_table_shows_the_committed_results():
    """The table is written by hand because it adds memory; every other number must come from the files."""
    text, board = (TRACK / 'README.md').read_text(encoding='utf-8'), load('leaderboard')
    questions = rc.load_questions(TRACK)
    wrong_key = {e['id'] for e in rc.load_errata(TRACK, questions)}
    kept = [q for q in questions if q['id'] not in wrong_key]
    for path in rc.result_files(TRACK):
        r = json.loads(path.read_text(encoding='utf-8'))
        c = board.counts(questions, r['per_question'])
        assert '\n| %s | %d | %d | %d | %d | %d of %d | %.3f | %.3f | %.1f | %.3f | ' % (
            path.stem, c['right'], c['wrongly_refused'], c['refused'], board.counts(kept, r['per_question'])['refused'],
            c['right'], c['given'], c['recall@5'], r['metrics']['overall']['citation_faithful'],
            r['runtime']['setup_sec'], r['runtime']['sec_per_question']) in text, path.stem


def test_downloaded_pages_are_never_committed():
    assert (TRACK / '.gitignore').read_text(encoding='utf-8').split() == ['cache/']


# ------------------------------------------------------------------ the main bench is unaffected
def test_the_main_bench_does_not_see_the_track():
    run = load('run').bench_run
    assert all(p.parent == ROOT / 'bench' / 'adapters' for p, _ in run.adapter_modules())
    assert all(p.parent == bc.RESULTS for p in bc.RESULTS.glob('*.json'))
    code, out = cli(ROOT / 'bench' / 'validate.py')
    assert code == 0 and out.splitlines()[-1] == 'VALID' and 'real' not in out, out
