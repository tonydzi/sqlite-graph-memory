# -*- coding: utf-8 -*-
"""run_eval.py — score the retrieval pipeline on a frozen gold set. Recall@12 / MRR / nDCG@12.

It imports `brain_ask.py` and calls the SAME functions the agent calls — load_index,
retrieve_candidates, expand_1hop, rerank_candidates — so what you measure is what runs.
An eval that re-implements the pipeline measures the re-implementation.

Every question is scored twice, in both retrieval modes, on the same candidates budget:

    vector   dense retrieve -> rerank            (what you get without the graph)
    graph    dense -> 1-hop [[wikilinks]] -> rerank
    ppr      graph, then personalized PageRank fused with the reranker by RRF, top 5
             protected (only with --ppr; see src/sqlite_graph_memory/ppr.py)
    lex      graph, then the exact-word lane fused by RRF (only with --lex; lexical.py)
    current  graph, then replacements placed above the notes they superseded
             (only with --current; closed_notes.py)
Each of these is added to `graph` on its own, so its row shows the effect of one change.

The difference between those two columns is the only honest answer to "does the graph
actually help?" — and on our own vault the answer differed by class (see README).

USAGE
    python eval/run_eval.py --gold eval/gold-2026-09-16.jsonl
    python eval/run_eval.py --gold ... --limit 20        # smoke run
    python eval/run_eval.py --gold ... --ppr             # add the PageRank lane as a 3rd mode
    python eval/run_eval.py --gold ... --lex --current   # add those two lanes as modes
    python eval/run_eval.py --gold ... --rerank --full-text   # the reranker reads whole chunks
    python eval/run_eval.py --selftest                   # metrics only, no model, no index

Config (env): BRAIN_INDEX_DIR (index to score), TURNSTATE_DB (where --sqlite appends a
`gold_eval` row per class/mode so runs accumulate into a history you can diff).

RED-TEST HOOK: with EVAL_MUTANT=1 the nDCG function returns a perfect 1.000 for every
question. Your own test suite should FAIL under that flag. A test that stays green when the
metric is broken never proved anything about the metric.

THRESHOLDS below are engineering defaults from one real vault, not a published benchmark.
Judge a CHANGE by the delta on YOUR numbers, not by whether you beat ours.

LIMITS, stated up front: wikilink gold is weak supervision (a linked neighbour is not
always the note that answers the question); `bridge` is built FROM links, so any method
that walks links is flattered there; one run scores one version of one index; latency is
recorded, never judged.
"""
import argparse
import datetime
import json
import math
import os
import platform
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

TOPN = 12
THRESHOLDS = {'title': 0.90, 'body': 0.80, 'bridge': 0.70, 'temporal': 0.60}
SMALL_N = 20

for _s in (sys.stdout, sys.stderr):
    try: _s.reconfigure(encoding='utf-8')
    except Exception: pass


# ------------------------------------------------------------------ metrics (pure functions)
def recall_at(ranked, gold, k=TOPN):
    """Share of gold notes present in the top-k."""
    g = set(gold)
    return len(g & set(ranked[:k])) / len(g) if g else 0.0


def mrr_at(ranked, gold, k=TOPN):
    """1/rank of the first gold hit — how far the reader has to scroll."""
    g = set(gold)
    for i, r in enumerate(ranked[:k]):
        if r in g: return 1.0 / (i + 1)
    return 0.0


def ndcg_at(ranked, gold, k=TOPN):
    """Rank-weighted hit rate, 1.0 when every gold note sits at the top.

    Each gold note counts ONCE even if it appears twice in the ranking. Two notes in
    different folders can share a filename, and wikilinks address notes by filename, so a
    ranking legitimately contains the same name twice — before this guard, DCG counted both
    hits while IDCG counted the gold set, and nDCG came out at 1.63. A metric that can
    exceed its own maximum quietly rewards exactly the corpus that confuses it.
    """
    if os.environ.get('EVAL_MUTANT') == '1':
        return 1.0                      # deliberate break; see RED-TEST HOOK above
    g, credited = set(gold), set()
    dcg = 0.0
    for i, r in enumerate(ranked[:k]):
        if r in g and r not in credited:
            credited.add(r)
            dcg += 1.0 / math.log2(i + 2)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(g), k)))
    return dcg / idcg if idcg else 0.0


def selftest():
    """Check the metrics against hand-computed values. No model, no index, no network."""
    ok = True

    def chk(name, got, want):
        nonlocal ok
        if abs(got - want) > 1e-6:
            ok = False; print('FAIL %s: got %.4f want %.4f' % (name, got, want))
        else:
            print('ok   %s = %.4f' % (name, got))

    chk('recall hit', recall_at(['a', 'b', 'c'], ['b']), 1.0)
    chk('recall miss', recall_at(['a', 'b', 'c'], ['z']), 0.0)
    chk('recall half', recall_at(['a', 'b'], ['a', 'z']), 0.5)
    chk('mrr rank 1', mrr_at(['b', 'a'], ['b']), 1.0)
    chk('mrr rank 2', mrr_at(['a', 'b'], ['b']), 0.5)
    chk('ndcg perfect', ndcg_at(['b'], ['b']), 1.0)
    chk('ndcg rank 2', ndcg_at(['a', 'b'], ['b']), 1 / math.log2(3))
    chk('ndcg miss', ndcg_at(['a'], ['b']), 0.0)
    if ndcg_at(['b', 'a'], ['b']) > ndcg_at(['a', 'b'], ['b']):
        print('ok   ndcg rewards a better rank')
    else:
        ok = False; print('FAIL ndcg ignores rank order')
    print('SELFTEST', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


# ------------------------------------------------------------------ runner
def score_gold(gold, progress=True, ppr=False, lex=False, current=False, full_text=False):
    """Run every question through both modes, plus one mode per opt-in lane asked for. -> (rows, config dict).

    full_text: the reranker reads whole chunks in every mode, so compare two runs, with and without."""
    from sqlite_graph_memory import brain_ask as ba

    dev = ba.pick_device()
    if not Path(ba.index_file()).exists():
        # A missing index is the single most likely way to arrive here, and a raw
        # FileNotFoundError names a .npy path without saying which command produces it.
        sys.exit('no embedding index at %s — run `python index_notes.py <notes_dir>` first '
                 '(BRAIN_INDEX_DIR=%s)' % (ba.index_file(), ba.INDEX_DIR))
    emb, meta = ba.load_index()
    enc = ba.load_encoder(dev)
    ce = ba.load_reranker(dev) if ba.rerank_enabled() else None
    text_of = ba._chunk_text().Reader(meta) if full_text and ce is not None else None
    by_base = ba.index_by_basename(meta)
    stem_of = lambda i: Path(meta[i]['path']).stem.lower()

    rows, t0, ppr_ran = [], time.time(), False
    for k, g in enumerate(gold):
        tq = time.time()
        sims = ba.query_sims(enc, emb, g['query'])
        base = ba.retrieve_candidates(sims, meta)
        added = ba.expand_1hop(sims, meta, base, by_base)
        lists = {'vector': ba.rerank_candidates(ce, g['query'], base, meta, sims=sims, text_of=text_of)}
        graph_sims = (ba.blend_graph_sims(sims, meta, base, added, by_base=by_base)
                      if ce is None and added else sims)
        if ppr:
            # One rerank of the graph pool serves both modes: `graph` is its top-12, exactly
            # what rerank_candidates(topn=12) returns, and `ppr` fuses the FULL list.
            full = ba.rerank_candidates(ce, g['query'], base + added, meta, topn=None, sims=graph_sims,
                                        text_of=text_of)
            lists['graph'] = full[:TOPN]
            lane = ba.ppr_lane(meta, sims, base)
            ppr_ran = ppr_ran or bool(lane)
            lists['ppr'] = ba.fuse_ppr(full, meta, lane, TOPN)
        else:
            lists['graph'] = ba.rerank_candidates(ce, g['query'], base + added, meta, sims=graph_sims, text_of=text_of)
        if lex or current:
            # Same steps as sgm-ask: the lane works on the full graph list, then the cut to 12.
            hits = ba.lex_lane(g['query'], meta) if lex else []
            pool = base + added
            every = ba.rerank_candidates(ce, g['query'], list(dict.fromkeys(pool + hits)), meta,
                                         topn=None, sims=graph_sims, text_of=text_of)
            in_pool = set(pool)
            full = [x for x in every if x[0] in in_pool]
            if lex:
                lists['lex'] = ba.fuse_lex(full, hits, meta, dict(every))[:TOPN]
            if current:
                lists['current'] = ba.current_first(full, meta, graph_sims, TOPN, by_base=by_base)[0]
        res = {}
        for mode, scored in lists.items():
            ranked = [stem_of(i) for i, _ in scored]
            res[mode] = {'ranked': ranked,
                         'recall': recall_at(ranked, g['gold']),
                         'mrr': mrr_at(ranked, g['gold']),
                         'ndcg': ndcg_at(ranked, g['gold'])}
        rows.append({**g, 'entity_gate': ba.looks_like_entity(g['query']),
                     'cand_vector': len(base), 'cand_graph_added': len(added),
                     'sec': round(time.time() - tq, 2), 'res': res})
        if progress and (k + 1) % 20 == 0:
            sys.stderr.write('  %d/%d  %.0fs\n' % (k + 1, len(gold), time.time() - t0))
    cfg = {'index_chunks': len(emb), 'embedder': ba.E5_MODEL, 'reranker': ba.RERANK_MODEL if ce is not None else 'none',
           'rerank_text': 'chunk' if text_of else 'snippet', 'device': str(dev), 'topk': ba.TOPK_RETRIEVE, 'topn': TOPN,
           'sec_per_q': round((time.time() - t0) / max(len(rows), 1), 2)}
    # expand_1hop degrades to [] on any failure, by design — a broken graph must never break
    # recall. In an eval that same silence is a lie: every graph row equals its vector row and
    # the table reads "the graph adds nothing" instead of "the graph never ran".
    if rows and not any(r['cand_graph_added'] for r in rows):
        sys.stderr.write('!! the graph added no neighbours to ANY question — link resolution or '
                         'the index is broken, not the graph. The graph rows below are the '
                         'vector rows.\n')
    # Same silence, PPR lane: an empty lane falls back to the reranker order, so the ppr rows
    # would equal the graph rows and read as "PPR adds nothing" when it never ran.
    if ppr and rows and not ppr_ran:
        sys.stderr.write('!! the PPR lane returned no files for ANY question (no edges, or it '
                         'failed). The ppr rows below are the graph rows.\n')
    return rows, cfg


def summarize(rows):
    """-> {(class or lang, mode): {n, recall, mrr, ndcg}}."""
    out = {}
    groups = [(cls, [r for r in rows if r['cls'] == cls]) for cls in sorted({r['cls'] for r in rows})]
    groups += [('lang:' + lg, [r for r in rows if r['lang'] == lg]) for lg in ('ru', 'en')]
    for name, rs in groups:
        if not rs: continue
        for mode in [m for m in ('vector', 'graph', 'ppr', 'lex', 'current') if m in rs[0]['res']]:
            out[(name, mode)] = {'n': len(rs),
                                 'recall': sum(r['res'][mode]['recall'] for r in rs) / len(rs),
                                 'mrr': sum(r['res'][mode]['mrr'] for r in rs) / len(rs),
                                 'ndcg': sum(r['res'][mode]['ndcg'] for r in rs) / len(rs)}
    return out


def print_table(summary, cfg, gold_file):
    print('\nRETRIEVAL EVAL · gold=%s · index=%d chunks · %s + %s · %s · %.2fs/question'
          % (Path(gold_file).name, cfg['index_chunks'], cfg['embedder'].split('/')[-1],
             cfg['reranker'].split('/')[-1], cfg['device'], cfg['sec_per_q']))
    print('%-11s %-7s %4s  %-9s %-6s %-7s  %s'
          % ('class', 'mode', 'n', 'Recall@12', 'MRR', 'nDCG@12', 'threshold'))
    for (name, mode), s in summary.items():
        th = THRESHOLDS.get(name)
        flag = '' if th is None else ('pass >=%.2f' % th if s['recall'] >= th else 'BELOW %.2f' % th)
        if s['n'] < SMALL_N: flag += '  (n<%d: noise)' % SMALL_N
        print('%-11s %-7s %4d  %-9.3f %-6.3f %-7.3f  %s'
              % (name, mode, s['n'], s['recall'], s['mrr'], s['ndcg'], flag))
    for name in ('bridge', 'body', 'title', 'temporal'):
        if (name, 'graph') in summary:
            d = summary[(name, 'graph')]['ndcg'] - summary[(name, 'vector')]['ndcg']
            print('graph effect on %-9s nDCG@12 %+.3f' % (name, d))
        if (name, 'ppr') in summary:
            d = summary[(name, 'ppr')]['ndcg'] - summary[(name, 'graph')]['ndcg']
            print('ppr effect on   %-9s nDCG@12 %+.3f  (vs graph)' % (name, d))
        for lane in ('lex', 'current'):
            if (name, lane) in summary:
                d = summary[(name, lane)]['ndcg'] - summary[(name, 'graph')]['ndcg']
                print('%-15s %-9s nDCG@12 %+.3f  (vs graph)' % (lane + ' effect on', name, d))


def write_sqlite(summary, cfg, gold_file, scores_file):
    """Append one row per class/mode, so a later run can be diffed against this one."""
    db = os.getenv('TURNSTATE_DB', 'turnstate.db')
    try:
        con = sqlite3.connect(str(db), timeout=5.0)
        con.execute("""CREATE TABLE IF NOT EXISTS gold_eval(
            ts TEXT, gold_file TEXT, scores_file TEXT, cls TEXT, mode TEXT, n INTEGER,
            recall12 REAL, mrr REAL, ndcg12 REAL, embedder TEXT, reranker TEXT,
            index_chunks INTEGER, node TEXT)""")
        ts = datetime.datetime.now().isoformat(timespec='seconds')
        for (name, mode), s in summary.items():
            con.execute('INSERT INTO gold_eval VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',
                        (ts, Path(gold_file).name, Path(scores_file).name, name, mode, s['n'],
                         s['recall'], s['mrr'], s['ndcg'], cfg['embedder'], cfg['reranker'],
                         cfg['index_chunks'], platform.node()))
        con.commit(); con.close()
        return str(db)
    except Exception as e:
        # platform.node(), not os.uname(): os.uname does not exist on Windows, and the
        # AttributeError inside this try is exactly how an eval ends up printing a table
        # while silently writing no history at all.
        sys.stderr.write('sqlite gold_eval not written: %s\n' % e)
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gold', help='gold .jsonl from build_gold.py')
    ap.add_argument('--limit', type=int, help='score only the first N questions (smoke run)')
    ap.add_argument('--out', help='scores .jsonl (default: eval/scores-<timestamp>.jsonl)')
    ap.add_argument('--sqlite', action='store_true', help='also append to gold_eval in TURNSTATE_DB')
    ap.add_argument('--no-persist', action='store_true', help='print the table, write nothing')
    ap.add_argument('--ppr', action='store_true',
                    help='also score the PageRank lane (graph + PPR/RRF, reranker top 5 protected)')
    ap.add_argument('--lex', action='store_true',
                    help='also score the exact-word lane (graph + BM25 over rare words, RRF); '
                         'builds _brain_lex.sqlite in the index folder')
    ap.add_argument('--current', action='store_true',
                    help='also score closed-note ordering (replacement above the note it superseded)')
    ap.add_argument('--selftest', action='store_true', help='check the metrics and exit')
    ap.add_argument('--rerank', action='store_true',
                    help='score with the cross-encoder rerank (off by default; same as SGM_RERANK=1)')
    ap.add_argument('--full-text', action='store_true',
                    help='with --rerank: the reranker reads whole chunks instead of their first 600 characters')
    a = ap.parse_args()
    if a.full_text and not (a.rerank or os.environ.get('SGM_RERANK') == '1'):
        ap.error('--full-text changes only what the reranker reads; add --rerank')
    if a.rerank:
        os.environ['SGM_RERANK'] = '1'

    if a.selftest: return selftest()
    if not a.gold:
        here = sorted(Path(__file__).parent.glob('gold-*.jsonl'))
        if not here: return ap.error('--gold is required (run build_gold.py first)')
        a.gold = str(here[-1])
        print('no --gold given, using the newest: %s' % a.gold)

    gold_path = Path(a.gold)
    if not gold_path.exists():
        # Pointing at a gold file that is not there is a typo, not a crash: say which path
        # was tried and which command writes one, instead of a stack trace.
        sys.exit('no gold file at %s — build one with `python eval/build_gold.py <notes_dir>`'
                 % gold_path)
    try:
        lines = gold_path.read_text(encoding='utf-8').splitlines()
        gold = [json.loads(l) for l in lines if l.strip()]
    except json.JSONDecodeError as e:
        sys.exit('%s is not a gold file (expected one JSON object per line): %s' % (gold_path, e))
    if a.limit: gold = gold[:a.limit]
    if not gold: sys.exit('gold file %s is empty' % gold_path)

    rows, cfg = score_gold(gold, ppr=a.ppr, lex=a.lex, current=a.current, full_text=a.full_text)
    summary = summarize(rows)
    print_table(summary, cfg, a.gold)
    if os.environ.get('EVAL_MUTANT') == '1':
        print('\n!! EVAL_MUTANT=1 — nDCG is deliberately broken; these numbers are fiction')

    if a.no_persist:
        print('nothing written (--no-persist)')
        return 0
    if os.environ.get('EVAL_MUTANT') == '1':
        # A mutant run must never enter the history it would later be compared against: a
        # leftover env var is enough to make every future diff meaningless.
        print('nothing written: EVAL_MUTANT=1 runs are never persisted')
        return 0
    out = Path(a.out) if a.out else (Path(__file__).parent /
                                     ('scores-%s.jsonl' % datetime.datetime.now().strftime('%Y%m%d-%H%M')))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n', encoding='utf-8')
    print('per-question scores -> %s' % out)
    if a.sqlite:
        db = write_sqlite(summary, cfg, a.gold, out)
        if db: print('history row appended -> %s (table gold_eval)' % db)
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
