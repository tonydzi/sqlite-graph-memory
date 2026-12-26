# -*- coding: utf-8 -*-
"""closed_notes.py: put the note that is true now above the note it replaced. Off by default.

WHY. An old decision and the one that replaced it are worded almost the same, so dense search
returns both and may put the old one first. An agent that reads the first hit then answers
with a deadline that was moved months ago. The author already wrote down which one is over,
in the frontmatter fields from BITEMPORAL.md; this lane reads them.

A note is CLOSED when its frontmatter has any of
    superseded_by: "[[newer-note]]"     (also a plain name, or a YAML list of links)
    valid_to: 2026-03-01                (today or earlier; a future date is still open)
    status: superseded

WHAT IT DOES to the final top list, and only there:
    * a closed note whose replacement is indexed: the replacement goes directly above it,
      and is brought in when recall had missed it. A chain A -> B -> C ends at C.
    * a closed note with no open replacement in the index moves to the end of the list.
    * every closed note is labelled, so a reader can cite it as "was true until ...".
Bringing in a replacement that was missing can push the last note out of the top list.

WHAT IT DOES NOT DO. It never writes a note, never hides a closed one from search, and does
not guess: two contradicting notes with no such field are left as they are. Any failure
leaves the list as it was.

Turn it on with `sgm-ask --current` or SGM_CURRENT=1; score it with `eval/run_eval.py --current`.
"""
import datetime
import re
import sys

SUPERSEDED_RX = re.compile(             # the value on the line, plus an indented or flush YAML list
    r'^superseded_by[ \t]*:[ \t]*([^\r\n]*(?:\r?\n[ \t]*-[ \t][^\r\n]*)*)', re.M)
VALID_TO_RX = re.compile(r'^valid_to[ \t]*:[ \t]*["\']?(\d{4}-\d{2}-\d{2})', re.M)
STATUS_RX = re.compile(r'^status[ \t]*:[ \t]*["\']?superseded\b', re.M | re.I)
EMPTY = ('', '~', 'null', 'none', '[]')


def _modules():
    """(brain_ask, index_notes), imported late because brain_ask imports this module back."""
    try:
        from sqlite_graph_memory import brain_ask, index_notes
    except ImportError:                       # run as loose scripts in one folder
        import brain_ask
        import index_notes
    return brain_ask, index_notes


def closed_info(text, today=None):
    """Note text -> None if it is open, else {'until': 'YYYY-MM-DD' or '', 'by': [targets]}."""
    ba, idx = _modules()
    m = idx.FM_RX.match(text or '')
    if not m:
        return None
    fm = m.group(1)
    today = today or datetime.date.today().isoformat()
    sup = SUPERSEDED_RX.search(fm)
    raw = sup.group(1).strip() if sup else ''
    by = [t.strip() for t in ba.WIKILINK_RX.findall(raw) if t.strip()]
    if not by:
        plain = re.sub(r'\s+#.*$', '', raw).strip().lstrip('-').strip().strip('"\'').strip()
        by = [] if plain.lower() in EMPTY or plain.startswith('#') else [plain]
    until = VALID_TO_RX.search(fm)
    until = until.group(1) if until else ''
    if by or (until and until <= today) or STATUS_RX.search(fm):
        return {'until': until, 'by': by}
    return None


def label(info):
    """Short marker for the output: ' closed until=2026-03-01 by=newer-note'."""
    return ' closed' + (' until=%s' % info['until'] if info['until'] else '') + \
        (' by=%s' % ', '.join(info['by']) if info['by'] else '')


class Reader:
    """closed_info per note path, read once per recall."""

    def __init__(self, today=None):
        self.today, self._seen, self.unreadable = today, {}, set()

    def __call__(self, path):
        if path not in self._seen:
            text = _modules()[1].read_note(path)
            if text is None:
                self.unreadable.add(path)
            self._seen[path] = closed_info(text, self.today)
        return self._seen[path]


def _replacement(i, meta, sims, by_base, info_of):
    """Best chunk of the open note at the end of the superseded_by chain, or None.

    A note that cannot be read is never offered: its index row may outlive a deleted file."""
    ba = _modules()[0]
    queue, seen = [i], {meta[i]['path']}
    while queue:
        info = info_of(meta[queue.pop(0)]['path'])
        for tgt in (info or {}).get('by', []):
            idxs = [j for j in ba._resolve_target_chunks(tgt, by_base, meta)
                    if meta[j]['path'] not in seen]
            if not idxs:
                continue
            j = max(idxs, key=lambda c: sims[c])       # the passage closest to this question
            if info_of(meta[j]['path']) is None and meta[j]['path'] not in info_of.unreadable:
                return j
            seen.add(meta[j]['path'])
            queue.append(j)
    return None


def apply(ranked, meta, sims, topn, by_base=None, today=None):
    """[(chunk, score)] best first -> (new list of at most topn, {chunk: label}).

    `ranked` is the full list: a replacement already in it keeps its own chunk and score. One
    that was not in it carries the score of the note it replaced, since nothing scored it.
    """
    ba = _modules()[0]
    info_of = Reader(today)
    top = list(ranked)[:topn]
    closed = [i for i, _ in top if info_of(meta[i]['path'])]
    top_unread = set(info_of.unreadable)
    if top_unread:
        sys.stderr.write('--current: %d of %d notes in the top list could not be read, so whether they '
                         'are closed is unknown (moved, or indexed by a relative path from another '
                         'folder)\n' % (len(top_unread), len(top)))
    if not closed:
        return top, {}
    by_base = by_base or ba.index_by_basename(meta)
    known = {}
    for i, sc in ranked:
        known.setdefault(meta[i]['path'], (i, sc))
    out, tail, labels, placed = [], [], {}, set()
    for i, sc in top:
        path = meta[i]['path']
        info = info_of(path)
        if info is None:
            if path not in placed:
                placed.add(path)
                out.append((i, sc))
            continue
        labels[i] = label(info)
        j = _replacement(i, meta, sims, by_base, info_of)
        if j is None:
            tail.append((i, sc))
            continue
        new = meta[j]['path']
        if new not in placed:
            placed.add(new)
            out.append(known.get(new, (j, sc)))
        out.append((i, sc))
    gone = len(info_of.unreadable - top_unread)
    if gone:
        sys.stderr.write('--current: %d replacement note(s) are in the index but could not be read, so '
                         'they were not put forward; run sgm-index again\n' % gone)
    return (out + tail)[:topn], labels
