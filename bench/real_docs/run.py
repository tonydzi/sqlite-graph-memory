# -*- coding: utf-8 -*-
"""run.py — run one memory system on the real-docs corpus and write its result file.

    python bench/real_docs/fetch.py                              # once
    python bench/real_docs/run.py --system bm25
    python bench/real_docs/run.py --system bm25 --limit 5        # smoke run, writes nothing

The adapters are the ones in bench/adapters/, found and cleaned up by bench/run.py's own
functions; nothing about them changes. The result goes to bench/real_docs/results/<name>.json.
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_docs_core as rc  # noqa: E402

bc = rc.bc
bench_run = rc.load_script(rc.BENCH / 'run.py', 'memory_bench_run')


def ask_all(adapter, corpus, questions):
    """Set the adapter up on the corpus and ask every question -> (outputs, setup seconds)."""
    t0 = time.time()
    with bench_run.adapter_workspace(adapter) as work:
        adapter.setup(Path(corpus), work)
        t_setup, outputs = time.time() - t0, []
        for k, q in enumerate(questions, 1):
            tq = time.time()
            out = adapter.ask(q['question']) or {}
            row = {'id': q['id'], 'retrieved': [str(x) for x in (out.get('retrieved') or [])][:bc.MAX_RETRIEVED],
                   'answer': out.get('answer'), 'citations': (out.get('citations') or [])[:bc.MAX_CITATIONS],
                   'sec': round(time.time() - tq, 3)}
            if 'top_score' in out:
                row['top_score'] = out['top_score']
            outputs.append(row)
            if k % 25 == 0:
                sys.stderr.write('  %d/%d\n' % (k, len(questions)))
    return outputs, t_setup


def result(name, path, info, data, corpus, outputs, metrics, t_setup, submitted_by, notes):
    """The result file: the main bench's fields under this track's schema, never marked as rerun by CI."""
    return {
        'schema': rc.SCHEMA, 'bench_version': bc.BENCH_VERSION,
        'system': {'name': name, 'version': info['version'], 'url': info['url'],
                   'adapter': path.relative_to(rc.BENCH.parent).as_posix(), 'config': info.get('config', {})},
        'submitted_by': submitted_by, 'date': datetime.date.today().isoformat(),
        'vault_sha256': bc.tree_sha256(corpus),
        'questions_sha256': bc.file_sha256(Path(data) / 'questions.jsonl'),
        'reproduce': {'in_ci': False, 'command': 'python bench/real_docs/run.py --system %s' % name},
        'runtime': {'setup_sec': round(t_setup, 1),
                    'sec_per_question': round(sum(r['sec'] for r in outputs) / max(len(outputs), 1), 3),
                    'python': sys.version.split()[0]},
        'notes': notes, 'metrics': metrics, 'per_question': outputs,
    }


def previous_notes(path):
    """The caveats an earlier run recorded, so a rerun without --notes keeps them."""
    try:
        return json.loads(Path(path).read_text(encoding='utf-8')).get('notes', '')
    except (OSError, ValueError, AttributeError):
        return ''


def main():
    """Command line entry point."""
    rc.utf8_output()
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--system', required=True, help='system name from an adapter SYSTEMS dict')
    ap.add_argument('--data', default=str(rc.HERE), help='folder with source.json and questions.jsonl (default: this one)')
    ap.add_argument('--corpus', help='flat corpus folder (default: <data>/cache/corpus)')
    ap.add_argument('--limit', type=int, help='first N questions only; nothing is written')
    ap.add_argument('--out', help='result path (default <data>/results/<system>.json)')
    ap.add_argument('--submitted-by', default='tonydzi', help='your GitHub handle')
    ap.add_argument('--notes', default='', help='honest caveats, shown with the result')
    a = ap.parse_args()
    data = Path(a.data)
    corpus = Path(a.corpus) if a.corpus else data / 'cache' / 'corpus'
    try:
        questions = rc.load_questions(data)
        problems = rc.corpus_problems(corpus, data)
        vault = bc.load_vault(corpus) if not problems else {}
        problems = problems or (rc.question_problems(questions, vault)
                                + rc.errata_problems(rc.load_errata(data, questions), vault))
        if problems:
            raise rc.TrackError('\n  '.join(['corpus or questions do not match:'] + problems[:20]))
    except rc.TrackError as e:
        print('FAIL %s' % e)
        return 1
    path, mod, kwargs = bench_run.find_system(a.system)
    adapter = mod.make(**kwargs)
    questions = questions[:a.limit] if a.limit else questions
    outputs, t_setup = ask_all(adapter, corpus, questions)
    metrics = bc.score(questions, outputs, vault)
    bench_run.print_table(metrics)
    if a.limit:
        print('\n--limit given: smoke run, nothing written')
        return 0
    out = Path(a.out) if a.out else data / 'results' / ('%s.json' % a.system)
    res = result(a.system, path, adapter.info(), data, corpus, outputs, metrics, t_setup,
                 a.submitted_by, a.notes or previous_notes(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(res, ensure_ascii=False, indent=1) + '\n').encode('utf-8'))
    print('\nresult -> %s' % out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
