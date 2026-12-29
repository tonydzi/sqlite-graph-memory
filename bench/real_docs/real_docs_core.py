# -*- coding: utf-8 -*-
"""real_docs_core.py — what the four scripts of the opt-in real-docs track share. Stdlib only.

The track scores the same adapters with the same scorer (bench/bench_core.py) on public
documentation instead of the synthetic vault. It never touches the main board: its results,
schema name and LEADERBOARD.md live in this folder.

A data folder (this one by default, `--data DIR` for another) holds:

    source.json       repository, full commit hash, folder, flattening rule, counts, tree hash
    manifest.sha256   one `<sha256>  <file name>` line per flattened page
    questions.jsonl   same fields as bench/questions.jsonl, plus an optional `author`
    errata.json       optional: known mistakes in the answer key, which stays as it was scored
    results/          one JSON file per system
"""
import copy
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))
import bench_core as bc  # noqa: E402

SCHEMA = 'memory-bench/real-docs-result@1'
QUOTE_METRICS = ('citation_verbatim', 'citation_faithful')   # the only two that need the pages
AUTHOR_RX = re.compile(r'[A-Za-z0-9][A-Za-z0-9 ._-]{0,39}')
UNSAFE_CELL_RX = re.compile('[|`<>\\\\\x00-\x1f\x7f\u2028\u2029]')   # the rule bench_core has for notes


class TrackError(Exception):
    """A problem the user has to fix; the scripts print it without a traceback."""


def utf8_output():
    """Print UTF-8 on every platform, as bench/run.py does."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8')
        except Exception:
            pass


def load_script(path, name):
    """Import a script by path. This folder and bench/ both have a run.py, so a plain import is ambiguous."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_text(path):
    """A data file as text, or a TrackError that names the missing file."""
    if not Path(path).is_file():
        raise TrackError('%s is missing' % path)
    return Path(path).read_text(encoding='utf-8')


# ------------------------------------------------------------------ source and corpus
def load_source(data):
    """source.json, checked: a branch name or a short hash would not pin anything."""
    try:
        src = json.loads(read_text(Path(data) / 'source.json'))
    except ValueError as e:
        raise TrackError('source.json is not JSON (%s)' % e)
    if not isinstance(src, dict):
        raise TrackError('source.json must be a JSON object')
    for key in ('repository', 'commit', 'folder', 'flatten'):
        if not isinstance(src.get(key), str):
            raise TrackError('source.json: %s must be a string' % key)
    if not re.fullmatch(r'[0-9a-f]{40}', src['commit']):
        raise TrackError('source.json: commit must be the full 40-character hash')
    if not src['repository'] or src['repository'].startswith('-'):
        raise TrackError('source.json: repository must be a URL or a path')
    if src['folder'].startswith('/') or '..' in src['folder'].split('/'):
        raise TrackError('source.json: folder must stay inside the repository')
    return src


def load_manifest(data):
    """-> {file name: sha256} from manifest.sha256."""
    out = {}
    for line in read_text(Path(data) / 'manifest.sha256').splitlines():
        m = re.fullmatch(r'([0-9a-f]{64})  (.+)', line)
        if not m or m.group(2) in out:
            raise TrackError('manifest.sha256: bad or repeated line %r' % line[:80])
        out[m.group(2)] = m.group(1)
    return out


def fact_problems(src, facts, complete=False):
    """-> counts and hashes of a fresh corpus that source.json contradicts, or lacks if `complete`."""
    return ['source.json says %s is %r, this corpus has %r' % (k, src.get(k), v) for k, v in sorted(facts.items())
            if (complete or k in src) and src.get(k) != v]


def corpus_problems(corpus, data):
    """-> list of differences between a corpus folder and the recorded page count, manifest and tree hash."""
    src, want = load_source(data), load_manifest(data)
    root = Path(corpus)
    if not root.is_dir():
        return ['%s is not a folder (run fetch.py first)' % corpus]
    have = {p.relative_to(root).as_posix(): p for p in root.rglob('*') if p.is_file()}
    errs = ['missing page %s' % n for n in sorted(set(want) - set(have))]
    errs += ['extra file %s' % n for n in sorted(set(have) - set(want))]
    errs += ['changed page %s' % n for n in sorted(set(want) & set(have)) if bc.file_sha256(have[n]) != want[n]]
    if src.get('pages') != len(want):
        errs.append('source.json says %r pages, manifest.sha256 lists %d' % (src.get('pages'), len(want)))
    if not errs and bc.tree_sha256(root) != src.get('tree_sha256'):
        errs.append('the tree hash differs from source.json')
    return errs


# ------------------------------------------------------------------ questions and results
def load_questions(data):
    """questions.jsonl, checked for the mistakes that would skew the counts without an error."""
    path = Path(data) / 'questions.jsonl'
    read_text(path)
    try:
        qs = bc.load_questions(path)
    except ValueError as e:
        raise TrackError('questions.jsonl is not JSON lines (%s)' % e)
    seen = set()
    for q in qs:
        if not isinstance(q, dict) or not all(isinstance(q.get(k), str) and q[k] for k in ('id', 'cls', 'question')):
            raise TrackError('questions.jsonl: every question needs id, cls and question')
        if q['id'] in seen:
            raise TrackError('questions.jsonl: id %s is used twice' % q['id'])
        seen.add(q['id'])
        for key in ('answers', 'support'):
            if not isinstance(q.get(key), list) or not all(isinstance(x, str) and x.strip() for x in q[key]):
                raise TrackError('questions.jsonl: %s: %s must be a list of strings' % (q['id'], key))
        if bool(q['answers']) != bool(q['support']):
            raise TrackError('questions.jsonl: %s: answers and support must both be given or both be empty' % q['id'])
        if any(s != bc.note_id(s) for s in q['support']):
            raise TrackError('questions.jsonl: %s: support must hold note ids (lowercase, no .md)' % q['id'])
        if 'author' in q and not (isinstance(q['author'], str) and AUTHOR_RX.fullmatch(q['author'])):
            raise TrackError('questions.jsonl: %s: author must be a short plain name' % q['id'])
    if not qs:
        raise TrackError('questions.jsonl holds no questions')
    return qs


def load_errata(data, questions):
    """errata.json, or [] without one: unanswerable questions that the pages do answer.

    The questions stay as they were scored; the board shows refusals with and without these.
    """
    path = Path(data) / 'errata.json'
    if not path.exists():
        return []
    try:
        errata = json.loads(read_text(path))
    except ValueError as e:
        raise TrackError('errata.json is not JSON (%s)' % e)
    absent, seen = {q['id'] for q in questions if not q['answers']}, set()
    if not isinstance(errata, list) or not all(isinstance(e, dict) for e in errata):
        raise TrackError('errata.json must be a list of objects')
    for e in errata:
        if not isinstance(e.get('id'), str) or e['id'] not in absent or e['id'] in seen:
            raise TrackError('errata.json: %r is not an unanswerable question, or is listed twice' % (e.get('id'),))
        seen.add(e['id'])
        if not isinstance(e.get('reason'), str) or not e['reason'].strip() or UNSAFE_CELL_RX.search(e['reason']):
            raise TrackError('errata.json: %s: reason must be one plain line' % e['id'])
        pages = e.get('answered_by')
        if not isinstance(pages, list) or not pages or not all(isinstance(p, str) and p and p == bc.note_id(p) for p in pages):
            raise TrackError('errata.json: %s: answered_by must be a list of note ids (lowercase, no .md)' % e['id'])
    return errata


def errata_problems(errata, vault):
    """-> errata that name a page the corpus does not have."""
    return ['errata.json: %s: page %s is not in the corpus' % (e['id'], p)
            for e in errata for p in e['answered_by'] if p not in vault]


def question_problems(questions, vault):
    """-> support pages or evidence sentences that the corpus does not contain."""
    errs = []
    for q in questions:
        errs += ['%s: support page %s is not in the corpus' % (q['id'], s) for s in q['support'] if s not in vault]
        errs += ['%s: evidence is not in a support page: %r' % (q['id'], e[:60]) for e in q.get('evidence') or []
                 if not any(bc.normalize(e) in vault.get(s, '') for s in q['support'])]
    return errs


def _mask_quote_metrics(claimed, computed, where, errs):
    """Replace the two quote metrics by what check_result will compute without pages, after a sanity check."""
    for key in QUOTE_METRICS:
        if key not in claimed or key not in computed:
            continue                          # check_result reports a wrong set of keys itself
        v = claimed[key]
        number = isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1
        if not (v is None if computed[key] is None else number):
            errs.append('metrics.%s.%s has an impossible value %r' % (where, key, v))
        claimed[key] = computed[key]


def check_result(res, questions, vault, vault_sha, questions_sha, filename=None):
    """-> list of errors; empty = valid. `vault` None = offline: everything but the quotes is re-derived.

    bench_core.check_result does the work. It knows one schema name and ties `in_ci` to the
    main board's CI list, so it gets a copy with those two fields translated; the originals are
    checked here. No row of this track is rerun by CI, so `in_ci` must be false.
    """
    if not isinstance(res, dict) or not all(isinstance(res.get(k), dict) for k in ('system', 'reproduce', 'metrics')):
        return ['the result must be a JSON object with system, reproduce and metrics']
    errs = []
    if res.get('schema') != SCHEMA:
        errs.append('schema must be %r' % SCHEMA)
    if res['reproduce'].get('in_ci') is not False:
        errs.append('reproduce.in_ci must be false: CI does not rerun this track')
    shim = copy.deepcopy(res)
    shim['schema'] = bc.SCHEMA
    shim['reproduce']['in_ci'] = res['system'].get('name') in bc.ci_reproduced()
    if vault is None:
        vault = {}
        # Shape first: score() assumes well-formed outputs, and check_result stops before scoring if they are not.
        shape = bc.check_result(shim, questions, vault, vault_sha, questions_sha, filename)
        if shape and not any(e.startswith('metrics') for e in shape):
            return errs + shape
        got = bc.score(questions, shim['per_question'], vault)
        by_class = shim['metrics'].get('by_class')
        scopes = [('overall', shim['metrics'].get('overall'), got['overall'])]
        scopes += [('by_class.%s' % c, m, got['by_class'].get(c, {}))
                   for c, m in (by_class.items() if isinstance(by_class, dict) else ())]
        for where, claimed, computed in scopes:
            if isinstance(claimed, dict):
                _mask_quote_metrics(claimed, computed, where, errs)
    return errs + bc.check_result(shim, questions, vault, vault_sha, questions_sha, filename)


def result_files(data):
    """Every committed result file of the track, sorted by name."""
    return sorted((Path(data) / 'results').glob('*.json'))
