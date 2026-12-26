# -*- coding: utf-8 -*-
"""exact_words_demo.py: the invented vault behind the tables in docs/exact-words.md.

Writes 40 incident notes that differ only in their error code and machine, plus two backup
policy notes, indexes them, and counts how often the note holding the asked code comes first
with and without the exact-word lane. Needs the embedding model, like sgm-index.

    python eval/exact_words_demo.py /tmp/sgm-demo      # a folder that does not exist yet

The notes stay in <folder>/notes and the index in <folder>/index, so that sgm-ask can be tried
on them. Delete the folder to undo.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

MACHINES = ['pump controller', 'conveyor', 'paint booth', 'boiler',
            'packing robot', 'air compressor', 'forklift charger', 'cooling tower']
QUESTIONS = ['%s', 'what happened when the panel showed %s',
             'pump controller stopped with %s last week, who was hurt?']
OLD_POLICY = """---
valid_from: 2025-02-01
valid_to: 2026-03-01
superseded_by: "[[backup-policy-2026]]"
---
# Backup policy

How long do we keep backups: database backups are kept for 14 days on the file server.
"""
NEW_POLICY = """---
valid_from: 2026-03-01
---
# Backup policy

Database backups are kept for 35 days in object storage.
"""


def write_vault(notes):
    """Create the notes. -> {error code: name of the only note that has it}."""
    notes = Path(notes)
    notes.mkdir(parents=True)              # refuses an existing folder: never mix with real notes
    where = {}
    for k in range(40):
        code, name = 'ERR-%d' % (4001 + 3 * k), 'incident-%02d' % (k + 1)
        (notes / (name + '.md')).write_text(
            '# Incident %02d\n\nThe %s stopped and the panel showed %s. The shift lead restarted '
            'it and nobody was hurt.\n' % (k + 1, MACHINES[k % len(MACHINES)], code), encoding='utf-8')
        where[code] = name
    (notes / 'backup-policy-2025.md').write_text(OLD_POLICY, encoding='utf-8')
    (notes / 'backup-policy-2026.md').write_text(NEW_POLICY, encoding='utf-8')
    return where


def main():
    if len(sys.argv) != 2 or sys.argv[1].startswith('-'):
        sys.exit(__doc__)
    root = Path(sys.argv[1]).resolve()     # absolute paths, so sgm-ask works from any folder
    try:
        where = write_vault(root / 'notes')
    except FileExistsError:
        sys.exit('%s already exists: give a new folder' % (root / 'notes'))
    from sqlite_graph_memory import brain_ask as ba, index_notes, lexical
    index_notes.build_index(root / 'notes', root / 'index')
    emb, meta = ba.load_index(root / 'index' / '_brain_e5.npy', root / 'index' / '_brain_e5_meta.pkl')
    enc = ba.load_encoder()
    for wording in QUESTIONS:
        first, in_top, first_lex = 0, 0, 0
        for code, name in where.items():
            query = wording % code
            sims = ba.query_sims(enc, emb, query)
            hits = ba.lex_lane(query, meta, root / 'index' / lexical.DB_NAME)
            full = ba.rerank_candidates(None, query, ba.retrieve_candidates(sims, meta), meta,
                                        topn=None, sims=sims)
            fused = ba.fuse_lex(full, hits, meta, {i: float(sims[i]) for i in hits})
            names = [meta[i]['title'] for i, _ in full]
            first += names[0] == name
            in_top += name in names[:ba.TOPN]
            first_lex += meta[fused[0][0]]['title'] == name
        print('%-60s first %2d, top %d %2d, first with --lex %2d  (of %d)'
              % (wording % 'ERR-....', first, ba.TOPN, in_top, first_lex, len(where)))


if __name__ == '__main__':
    main()
