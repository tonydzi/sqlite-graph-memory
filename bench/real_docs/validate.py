# -*- coding: utf-8 -*-
"""validate.py — check the real-docs results. Stdlib only, no model, no network (except what a rerun needs).

    python bench/real_docs/validate.py --corpus DIR    # the full check: results, pages and every quote
    python bench/real_docs/validate.py --offline       # without the pages: everything except the quotes
    python bench/real_docs/validate.py --selftest      # prove that forged results are rejected
    python bench/real_docs/validate.py --corpus DIR --reproduce bm25 [--tolerance 0.02]
                                                       # rerun a system, compare with its file

Offline it re-derives answers, refusals and recall from the per-question outputs and compares
hashes and the leaderboard. Whether a quote really stands in its page needs the pages, so an
offline run says "quotes not checked" and never prints a plain VALID. It has to be asked for:
without --corpus or --offline the script fails, so exit code 0 cannot be mistaken for a full
check. Neither mode can see
outputs that were made up as a whole; only a rerun can, and that is what --reproduce does.
"""
import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_docs_core as rc  # noqa: E402

bc = rc.bc
MAX_CHANGED = 0   # as in bench/validate.py: a rerun may not change a single question


def check_files(data, vault):
    """Check every result file; print one line per file -> number of invalid files."""
    questions, bad = rc.load_questions(data), 0
    vault_sha = rc.load_source(data).get('tree_sha256')
    questions_sha = bc.file_sha256(Path(data) / 'questions.jsonl')
    files = rc.result_files(data)
    if not files:
        print('FAIL no result files in %s' % (Path(data) / 'results'))
        return 1
    for f in files:
        try:
            res = json.loads(f.read_text(encoding='utf-8'))
        except ValueError as e:
            print('FAIL %s: not JSON (%s)' % (f.name, e)); bad += 1
            continue
        errs = rc.check_result(res, questions, vault, vault_sha, questions_sha, filename=f)
        print('%s %s' % ('FAIL' if errs else 'ok  ', f.name))
        for e in errs[:20]:
            print('     - %s' % e)
        bad += bool(errs)
    return bad


def check_leaderboard(data):
    """LEADERBOARD.md must be exactly what leaderboard.py writes -> 0 or 1."""
    board = rc.load_script(rc.HERE / 'leaderboard.py', 'real_docs_leaderboard')
    path = Path(data) / 'LEADERBOARD.md'
    have = path.read_text(encoding='utf-8') if path.exists() else ''
    if have != board.render(data):
        print('FAIL LEADERBOARD.md is stale: run `python bench/real_docs/leaderboard.py` and commit the result')
        return 1
    print('ok   LEADERBOARD.md matches the result files')
    return 0


def open_corpus(data, corpus):
    """The pages of a corpus that matches the recorded hashes and the questions, or None after printing why not."""
    problems, vault = rc.corpus_problems(corpus, data), None
    if not problems:
        vault = bc.load_vault(corpus)
        questions = rc.load_questions(data)
        problems = (rc.question_problems(questions, vault)
                    + rc.errata_problems(rc.load_errata(data, questions), vault))
    for p in problems[:20]:
        print('FAIL %s' % p)
    if problems:
        print('INVALID (the corpus or the questions do not match)')
        return None
    print('ok   corpus and questions match', flush=True)
    return vault


def check(data, corpus=None):
    """The whole check -> exit code."""
    vault, bad = None, 0
    if corpus:
        vault = open_corpus(data, corpus)
        if vault is None:
            return 1
    bad += check_files(data, vault)
    if not bad:                       # render() reads fields that only a valid file is sure to have
        bad += check_leaderboard(data)
    if bad:
        print('INVALID (%d problem(s))' % bad)
        return 1
    print('VALID' if corpus else 'VALID EXCEPT QUOTES: quotes not checked, because that needs the pages (--corpus DIR)')
    return 0


# ------------------------------------------------------------------ rerun
def metric_drift(old, new):
    """-> (largest difference, one line per metric that differs). A count or a non-number that differs counts as 1."""
    worst, diffs = 0.0, []
    scopes = [('overall', old['overall'], new['overall'])]
    scopes += [('by_class.' + c, m, new['by_class'][c]) for c, m in old['by_class'].items()]
    for scope, claimed, computed in scopes:
        for key, ov in claimed.items():
            nv = computed[key]
            shares = all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (ov, nv)) and not key.startswith('n')
            d = abs(ov - nv) if shares else float(ov != nv)
            d = d if d == d else 1.0                      # NaN compares false with everything
            worst = max(worst, d)
            if d > 1e-9:
                diffs.append('%s.%s %r -> %r' % (scope, key, ov, nv))
    return worst, diffs


def changed_questions(old, new):
    """-> ids whose top 10, answer or citations differ, matched by id."""
    key = lambda o: (o['retrieved'][:10], o.get('answer'), o.get('citations'))
    olds, news = ({o['id']: key(o) for o in r['per_question']} for r in (old, new))
    return sorted(i for i in olds.keys() | news.keys() if i not in olds or i not in news or olds[i] != news[i])


def rerun(system, data, corpus):
    """Run the system through run.py into a temporary file -> its result, or None if the run failed."""
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / ('%s.json' % system)
        code = subprocess.run([sys.executable, str(rc.HERE / 'run.py'), '--system', system, '--data', str(data),
                               '--corpus', str(corpus), '--out', str(out)]).returncode
        if code or not out.exists():
            return None
        keep = os.environ.get('BENCH_KEEP_RERUNS')       # as in bench/validate.py, so a failed rerun can be diffed
        if keep:
            try:
                Path(keep).mkdir(parents=True, exist_ok=True)
                shutil.copy(str(out), str(Path(keep) / out.name))
            except OSError as e:
                print('warn could not keep the rerun in %s: %s' % (keep, e))
        return json.loads(out.read_text(encoding='utf-8'))


def reproduce(system, tol, data, corpus):
    """Rerun `system` on a verified corpus and compare it with the committed file, which stays as it is -> exit code."""
    committed = {p.stem: p for p in rc.result_files(data)}
    if system not in committed:
        print('FAIL no committed result for %r; there are: %s' % (system, ', '.join(sorted(committed)) or 'none'))
        return 1
    vault = open_corpus(data, corpus)
    if vault is None:
        return 1
    try:
        old = json.loads(committed[system].read_text(encoding='utf-8'))
    except ValueError as e:
        print('FAIL %s: not JSON (%s)' % (committed[system].name, e))
        return 1
    errs = rc.check_result(old, rc.load_questions(data), vault, rc.load_source(data).get('tree_sha256'),
                           bc.file_sha256(Path(data) / 'questions.jsonl'), filename=committed[system])
    # A wrong number is left for the comparison below, which shows the drift. Anything else cannot be compared.
    errs = [e for e in errs if not (e.startswith('metrics.') and ' claims ' in e)]
    if errs:
        print('\n     - '.join(['FAIL %s cannot be compared:' % committed[system].name] + errs[:20]))
        return 1
    new = rerun(system, data, corpus)
    if new is None:
        print('FAIL the rerun of %s did not finish' % system)
        return 1
    worst, diffs = metric_drift(old['metrics'], new['metrics'])
    changed = changed_questions(old, new)
    if changed:
        more = ' (+%d more)' % (len(changed) - 30) if len(changed) > 30 else ''
        print('    changed questions: ' + ' '.join(changed[:30]) + more)
    print('reproduce %s: worst metric drift %.4f (tolerance %.4f); %d/%d questions changed (max %d)'
          % (system, worst, tol, len(changed), len(new['per_question']), MAX_CHANGED))
    for d in diffs[:15]:
        print('    ' + d)
    if not worst <= tol or len(changed) > MAX_CHANGED:
        print('FAIL the committed outputs for %s do not reproduce' % system)
        return 1
    print('ok   %s reproduces' % system)
    return 0


# ------------------------------------------------------------------ selftest
def invented():
    """A two-page corpus, two questions and an honest result, so the selftest needs no data files."""
    vault = {'harbor': 'Harbor lamps burn whale oil on feast days.', 'mill': 'The mill grinds barley at dawn.'}
    questions = [{'id': 'a', 'cls': 'fact', 'question': 'What do harbor lamps burn?', 'answers': ['whale oil'], 'support': ['harbor']},
                 {'id': 'b', 'cls': 'absent', 'question': 'Who owns the mill?', 'answers': [], 'support': []}]
    outputs = [{'id': 'a', 'retrieved': ['harbor'], 'answer': vault['harbor'],
                'citations': [{'note': 'harbor', 'quote': vault['harbor']}]},
               {'id': 'b', 'retrieved': ['mill'], 'answer': None, 'citations': []}]
    res = {'schema': rc.SCHEMA, 'system': {'name': 'bm25', 'version': '1', 'url': 'https://example.org/x'},
           'submitted_by': 'someone', 'date': '2026-01-01', 'vault_sha256': 'v', 'questions_sha256': 'q',
           'reproduce': {'in_ci': False, 'command': 'x'}, 'notes': '',
           'metrics': bc.score(questions, outputs, vault), 'per_question': outputs}
    return vault, questions, res


def forgeries():
    """-> [(name, edit, whether the offline check must already see it)]"""
    def put(*path):
        def edit(r):
            for key in path[:-2]:
                r = r[key]
            r[path[-2]] = path[-1]
        return edit
    fake = [{'note': 'harbor', 'quote': 'Harbor lamps burn whale oil every single night.'}]
    return [
        ('inflated answer score', put('metrics', 'overall', 'answer_acc', 0.9), True),
        ('inflated class score', put('metrics', 'by_class', 'absent', 'abstain_correct', 0.5), True),
        ('changed answer', put('per_question', 0, 'answer', 'Harbor lamps burn tallow.'), True),
        ('answer where it refused', put('per_question', 1, 'answer', 'The miller.'), True),
        ('dropped question', lambda r: r['per_question'].pop(), True),
        ('other corpus', put('vault_sha256', '0' * 64), True),
        ('other questions', put('questions_sha256', '0' * 64), True),
        ('main-board schema', put('schema', bc.SCHEMA), True),
        ('self-awarded CI badge', put('reproduce', 'in_ci', True), True),
        ('invented class', lambda r: r['metrics']['by_class'].update(extra=dict(r['metrics']['overall'])), True),
        ('impossible quote score', put('metrics', 'overall', 'citation_faithful', 1.5), True),
        ('table injection', put('notes', 'fine | 60 | 0 |'), True),
        ('invented quote', put('per_question', 0, 'citations', fake), False),
        ('changed quote score', put('metrics', 'overall', 'citation_faithful', 0.5), False),
    ]


def selftest():
    """The honest result must pass both checks; each forgery must fail the full one, and most the offline one."""
    vault, questions, res = invented()
    ok = True
    for mode, v in (('full', vault), ('offline', None)):
        errs = rc.check_result(res, questions, v, 'v', 'q', filename='bm25.json')
        print('%s honest result passes the %s check' % ('FAIL' if errs else 'ok  ', mode))
        ok &= not errs
        for name, edit, offline_sees in forgeries():
            forged = copy.deepcopy(res)
            edit(forged)
            errs = rc.check_result(forged, questions, v, 'v', 'q', filename='bm25.json')
            if mode == 'offline' and not offline_sees:
                print('note forgery %-24s needs --corpus (offline: %s)' % (name, 'seen' if errs else 'not seen'))
                continue
            print('%s forgery %-24s %s -> %s' % ('ok  ' if errs else 'FAIL', name, mode, errs[0][:80] if errs else 'ACCEPTED'))
            ok &= bool(errs)
    print('SELFTEST', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


def main():
    """Command line entry point."""
    rc.utf8_output()
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', default=str(rc.HERE), help='folder with questions.jsonl and results/ (default: this one)')
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--corpus', metavar='DIR', help='the full check, against the corpus folder made by fetch.py')
    mode.add_argument('--offline', action='store_true', help='check without the pages; the quotes stay unchecked')
    mode.add_argument('--selftest', action='store_true', help='prove that forged results are rejected')
    ap.add_argument('--reproduce', metavar='SYSTEM', help='with --corpus: rerun a system and compare it with its file')
    ap.add_argument('--tolerance', type=float, default=0.0, help='largest metric drift --reproduce accepts (default 0)')
    a = ap.parse_args()
    if a.reproduce is not None and a.corpus is None:
        ap.error('--reproduce needs --corpus DIR')
    if a.selftest:
        return selftest()
    if a.corpus == '':
        ap.error('--corpus needs a folder')
    try:
        if a.reproduce is not None:
            return reproduce(a.reproduce, a.tolerance, a.data, a.corpus)
        return check(a.data, a.corpus)
    except rc.TrackError as e:
        print('FAIL %s' % e)
        return 1


if __name__ == '__main__':
    sys.exit(main())
