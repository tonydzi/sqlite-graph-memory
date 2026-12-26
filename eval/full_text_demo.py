# -*- coding: utf-8 -*-
"""full_text_demo.py: the invented vault behind the tables in docs/full-text.md.

Writes 40 site reports of one chunk each. The first half of every report names the site and its
supervisor; the second half, past the 600 characters the index stores for display, names the part
that was replaced. Then it asks for both facts in each report and counts:
  * how often the answer is in the text recall returns (--ask bundle of 8 notes);
  * where the right note lands when the reranker reads 600 characters or the whole chunk.
That vault is built to show the problem. As a less convenient check it also joins the notes of
bench/vault four at a time (shuffled, seed 1), so that chunks are longer than 600 characters, and
asks the 69 answerable questions of bench/questions.jsonl.
Needs the embedding model and the reranker, like sgm-ask --rerank.

    python eval/full_text_demo.py /tmp/sgm-full      # a folder that does not exist yet

Delete the folder to undo.
"""
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))

PLACES = ['Amber', 'Birch', 'Cedar', 'Dune', 'Elm', 'Fern', 'Granite', 'Harbor', 'Iris', 'Juniper']
KINDS = ['Mill', 'Quarry', 'Depot', 'Works']
PEOPLE = ['Orla', 'Piet', 'Quinn', 'Rasa', 'Sven', 'Tova', 'Ugo', 'Vera', 'Wim', 'Yara']
PARTS = ['drive belt', 'coolant pump', 'door sensor', 'inlet valve', 'brake pad',
         'fan motor', 'oil filter', 'limit switch', 'gearbox seal', 'pressure gauge']
WHERE = ['north hall', 'loading bay', 'paint line', 'boiler room']
FILLER = ('The visit followed the usual checklist and took most of the morning. The floor was clean, the '
          'exits were clear and the log book was up to date. The night shift had left a note about '
          'noise, which was gone by the time we arrived. We walked the site twice, spoke with the '
          'operators and photographed the labels that had become hard to read. ')


def write_vault(notes):
    """Create the reports. -> [(question, the words that answer it, note name, 'first' or 'second' half)]."""
    notes = Path(notes)
    notes.mkdir(parents=True)              # refuses an existing folder: never mix with real notes
    asked = []
    for k in range(40):
        site = '%s %s' % (PLACES[k % 10], KINDS[k // 10])
        boss = '%s %s' % (PEOPLE[(k * 3) % 10], 'ABCD'[k // 10] + '.')
        part, where, name = PARTS[(k * 7) % 10], WHERE[k // 10], 'report-%02d' % (k + 1)
        found = 'the %s in the %s was replaced' % (part, where)
        text = ('Inspection of %s. The supervisor on duty was %s ' % (site, boss) + FILLER * 2
                + 'Before leaving, %s with a spare from the van.' % found)
        assert text.index(found) > 600 and len(text) <= 1200, 'the vault no longer shows the case'
        (notes / (name + '.md')).write_text(text + '\n', encoding='utf-8')
        asked.append(('who was the supervisor on duty at %s?' % site, boss, name, 'first'))
        asked.append(('where did we replace the %s in the %s?' % (part, where), found, name, 'second'))
    return asked


def write_joined_bench(notes):
    """Bench notes in files of four. -> [(question, names of the files that hold its answer)]."""
    from sqlite_graph_memory.index_notes import FM_RX
    notes = Path(notes)
    notes.mkdir(parents=True)
    files = sorted(p for p in (REPO / 'bench' / 'vault').glob('*.md') if p.name != 'home.md')
    random.Random(1).shuffle(files)
    home = {}
    for k in range(0, len(files), 4):
        name, bodies = 'joined-%03d' % (k // 4), []
        for p in files[k:k + 4]:
            text = p.read_text(encoding='utf-8')
            fm = FM_RX.match(text)
            bodies.append((text[fm.end():] if fm else text).strip())
            home[p.stem] = name
        (notes / (name + '.md')).write_text('\n\n'.join(bodies), encoding='utf-8')
    lines = (REPO / 'bench' / 'questions.jsonl').read_text(encoding='utf-8').splitlines()
    asked = [(q['question'], {home[s] for s in q['support'] if s in home}) for q in map(json.loads, lines)]
    return [(q, names) for q, names in asked if names]


class Lab:
    """One vault, indexed, with both models: ranks the notes for a question in three ways."""

    def __init__(self, folder, models):
        from sqlite_graph_memory import brain_ask as ba, chunk_text, index_notes
        index = folder / 'index'
        index_notes.build_index(folder / 'notes', index)
        self.ba, (self.enc, self.ce) = ba, models
        self.emb, self.meta = ba.load_index(index / '_brain_e5.npy', index / '_brain_e5_meta.pkl')
        self.reader = chunk_text.Reader(self.meta)

    def orders(self, query):
        """-> {label: chunk indices, best first}."""
        sims = self.ba.query_sims(self.enc, self.emb, query)
        pool = self.ba.retrieve_candidates(sims, self.meta)
        ways = {'no reranker': (None, None), 'rerank, 600 characters': (self.ce, None),
                'rerank, whole chunk': (self.ce, self.reader)}
        return {label: [i for i, _ in self.ba.rerank_candidates(ce, query, pool, self.meta, topn=None,
                                                                sims=sims, text_of=text_of)]
                for label, (ce, text_of) in ways.items()}

    def report(self, asked):
        """Print where the first right note lands, for [(question, set of right names)]."""
        ranks = {}
        for query, names in asked:
            for label, order in self.orders(query).items():
                titles = [self.meta[i]['title'] for i in order]
                ranks.setdefault(label, []).append(min((titles.index(n) + 1 for n in names if n in titles),
                                                       default=10 ** 6))
        for label, r in ranks.items():
            print('  %-24s right note first %2d, in the top 8 %2d  (of %d)' % (
                label, sum(x == 1 for x in r), sum(x <= 8 for x in r), len(r)))


def main():
    if len(sys.argv) != 2 or sys.argv[1].startswith('-'):
        sys.exit(__doc__)
    root = Path(sys.argv[1]).resolve()
    if root.exists():
        sys.exit('%s already exists; give a new folder' % root)
    from sqlite_graph_memory import brain_ask as ba
    asked = write_vault(root / 'notes')
    joined = write_joined_bench(root / 'joined' / 'notes')
    models = ba.load_encoder(), ba.load_reranker()
    lab = Lab(root, models)
    for half in ('first', 'second'):
        rows, seen = [a for a in asked if a[3] == half], [0, 0]
        for query, answer, _, _ in rows:
            sims = ba.query_sims(lab.enc, lab.emb, query)
            top = ba.retrieve_candidates(sims, lab.meta)[:ba.ASK_N]
            seen[0] += any(answer in lab.meta[i]['snippet'] for i in top)
            seen[1] += any(answer in t for t in lab.reader(top).values())
        print('site reports, answer in the %s half of the chunk' % half)
        print('  answer in the bundle: %d with stored snippets, %d with --full-text  (of %d)'
              % (seen[0], seen[1], len(rows)))
        lab.report([(q, {name}) for q, _, name, _ in rows])
    print('bench notes joined by four')
    Lab(root / 'joined', models).report(joined)


if __name__ == '__main__':
    main()
