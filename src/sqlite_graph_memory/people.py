#!/usr/bin/env python3
"""sgm-who -- who is where, and since when: dated relations of one person or company.

    sgm-who <notes_dir> <name> [--as-of YYYY-MM-DD] [--json]

Reads two things you write in your notes, and nothing else:

  in the text          works_at:: [[Harbor Lamps]] (valid_from 2025-07-01)
  in the frontmatter   works_at: "[[Harbor Lamps]] (valid_from 2025-07-01)"      (or a list of these)

The key is yours to choose. The bracket is the one-line form from BITEMPORAL.md: valid_from,
valid_to and superseded_by, separated by semicolons, each optional, dates as YYYY-MM-DD. A relation
holds on day D when valid_from <= D and valid_to is empty or later than D.

The answer has the relations of the note and the ones other notes hold about it, sorted into: true
on that day, ended, not started, and "cannot say" when a date is missing or was not understood. A
missing date is never guessed, not even from the date of the file. Notes that only link to the name
are listed last.

Exit code: 0 found, 1 no such name, 2 bad call, a name that fits several notes, or a note or folder
that could not be read. An answer printed with exit code 2 may lack what is in the unread note.
Reads only, keeps nothing, needs no index and no model.
"""
import argparse
import datetime
import json
import os
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

from sqlite_graph_memory import __version__
from sqlite_graph_memory.brain_ask import (FENCED_CODE_RX, INLINE_CODE_RX, WIKILINK_RX,
                                           _normalize_target)
from sqlite_graph_memory.closed_notes import closed_info, label
from sqlite_graph_memory.index_notes import FM_RX, iter_notes, read_strict
from sqlite_graph_memory.vault_stats import fm_types

# The double colon is what makes it a relation; allow common Markdown prefixes and bold keys.
FIELD_RX = re.compile(
    r'^\s*(?:>\s*)*(?:(?:[-*+]|\d+[.)])\s+(?:\[[ xX]\]\s+)?)?'
    r'(?P<bold>\*\*)?(?P<key>[^\W\d][\w -]*?)(?(bold)\*\*)\s*::\s*(?P<value>.+)$')
INLINE_FIELD_RX = re.compile(
    r'(?<!\[)\[(?!\[)(?P<key>[^\W\d][\w -]*?)\s*::\s*'
    r'(?P<value>(?:\[\[[^\]]*\]\]|[^\[\]\n])+)\]')
FM_KEY_RX = re.compile(r'^([^\W\d][\w -]*?)[ \t]*:(?:[ \t]+(.*))?$')
# A link and the bracket right behind it. A link inside the bracket may be the superseded_by value.
LINK_RX = re.compile(r'\[\[([^\]|#]+)[^\]]*\]\](?:[ \t]*\(((?:\[\[[^\]]*\]\]|\[(?!\[)|[^()\[])*)\))?')
FM_ITEM_RX = re.compile(r'^\s+(?:-\s+)?([^\W\d][\w -]*?)[ \t]*:[ \t]+(.+)$')   # `  - works_at: ...`
PART_RX = re.compile(r'^(valid_from|valid_to|superseded_by)\s*:?\s*(.*)$')
NESTED_DATE_RX = re.compile(r'^\s+(?:-\s+)?(?:valid_from|valid_to|superseded_by)\s*:')
COMMENT_RX = re.compile(r'<!--[\s\S]*?-->|%%[\s\S]*?%%')      # HTML and Obsidian comments
# A YAML comment: `#` at the start or behind a space. Quoted text and links are matched first, to skip them.
FM_COMMENT_RX = re.compile(r"""(?<![^\s\[,:-])(?:"[^"]*"|'[^']*')|\[\[[^\]]*\]\]|((?:^|\s)#.*)""")
TAIL_DATE_RX = re.compile(r'valid[_ ]?(?:from|to)|\b(?:19|20)\d\d\b', re.I)   # words behind the bracket that look like a date
NOT_RELATIONS = {'superseded_by', 'aliases', 'alias', 'tags', 'tag', 'type'}
HEADINGS = (('now', 'true on that day'), ('ended', 'ended'), ('later', 'not started'),
            ('unknown', 'cannot say, a date is missing or was not understood'))
SHOWN_LINKS = 10


def norm(name):
    """Name as compared: like brain_ask resolves links, and one form for composed/decomposed accents."""
    return _normalize_target(unicodedata.normalize('NFC', name))


def day(text):
    """'2025-07-01' or an ISO datetime -> '2025-07-01'. Raises ValueError for anything else."""
    m = re.match(r'^["\']?(\d{4}-\d{2}-\d{2})(?:[T ]\d{2}:[\d:.+Z-]*)?["\']?$', text.strip())
    if not m:
        raise ValueError(text)
    return datetime.date.fromisoformat(m.group(1)).isoformat()


def window(bracket):
    """Text between the brackets -> {'from', 'to', 'by', 'note', 'problem'}; every value may be ''.

    Words that are no window ("part time") are kept as `note`. Words that look like a failed attempt
    at one, because they hold a digit or start with valid, become a `problem`."""
    out = {'from': '', 'to': '', 'by': '', 'note': '', 'problem': ''}
    for part in (bracket or '').split(';'):
        part = part.strip()
        m = PART_RX.match(part)
        if not m:
            if re.search(r'\d', part) or part.lower().startswith('valid'):
                out['problem'] = 'not understood: %s' % part
            elif part:
                out['note'] = part
            continue
        key, value = m.group(1), m.group(2).strip()
        if key == 'superseded_by':
            link = WIKILINK_RX.search(value)
            out['by'] = (link.group(1) if link else value).strip()
        elif value:
            if out[key[6:]]:
                out['problem'] = '%s is given twice' % key
            try:
                out[key[6:]] = day(value)
            except ValueError:
                out['problem'] = 'not a YYYY-MM-DD day: %s' % part
    if out['from'] and out['to'] and out['to'] < out['from']:
        out['problem'] = 'valid_to %s is before valid_from %s' % (out['to'], out['from'])
    return out


def state(rel, when):
    """'now', 'ended', 'later' or 'unknown' for one relation on day `when` (YYYY-MM-DD)."""
    if rel['problem']:
        return 'unknown'
    if rel['to'] and rel['to'] <= when:
        return 'ended'
    if rel['from'] and rel['from'] > when:
        return 'later'
    if not rel['from'] or (rel['by'] and not rel['to']):   # replaced, but nobody wrote down when
        return 'unknown'
    return 'now'


def visible(text):
    """Note text -> (frontmatter, body) without code and comments; every line keeps its number."""
    m = FM_RX.match(text)
    fm = '\n'.join(FM_COMMENT_RX.sub(lambda c: '' if c.group(1) else c.group(0), line)
                   for line in m.group(1).split('\n')) if m else ''
    body = '\n' * text[:m.end()].count('\n') + text[m.end():] if m else text
    for rx in (FENCED_CODE_RX, INLINE_CODE_RX, COMMENT_RX):
        fm, body = (rx.sub(lambda c: '\n' * c.group(0).count('\n'), part) for part in (fm, body))
    return fm, body


def relations(text):
    """Note text -> [{'key', 'target', 'line', + window()}], frontmatter first."""
    fm, body = visible(text)
    found, key, block, own_line = [], '', [], False

    def add(key, value, line):
        links = list(LINK_RX.finditer(value))
        for i, link in enumerate(links):
            rel = dict(window(link.group(2)), key=key, target=link.group(1).strip(), line=line)
            tail = value[link.end():links[i + 1].start() if i + 1 < len(links) else None]
            if TAIL_DATE_RX.search(tail):                  # an unclosed bracket, or dates without one
                rel['problem'] = 'dates must be in one bracket right behind the link'
            found.append(rel)
            block.append(rel)

    for n, line in enumerate(fm.split('\n'), 2):                 # line 1 is the opening ---
        line = line.rstrip('\r')
        top = FM_KEY_RX.match(line)
        if top:
            key, block, own_line = top.group(1), [], False
        if key.lower() in NOT_RELATIONS:
            continue
        if NESTED_DATE_RX.match(line):
            own_line = True
        elif top or re.match(r'^\s*-\s|^\s+\S', line):
            item = None if top else FM_ITEM_RX.match(line)
            add(item.group(1) if item else key, (top.group(2) or '') if top else line, n)
        if own_line:
            for rel in block:                              # a date we saw and did not use: say so
                rel['problem'] = 'dates and superseded_by on their own line are not read, put them in the bracket behind the link'
    for n, line in enumerate(body.split('\n'), 1):
        field = FIELD_RX.match(line)
        if field:
            fields = [field]
        else:
            fields = INLINE_FIELD_RX.finditer(line)
        for field in fields:
            if field.group('key').lower() not in NOT_RELATIONS:
                add(field.group('key'), field.group('value'), n)
    return found


def aliases(text):
    """Values of `aliases:` in the frontmatter: `[a, b]`, a block list or one value."""
    m = FM_RX.match(text)
    m = m and re.search(r'(?m)^alias(?:es)?:[ \t]*([^\n]*)((?:\n[ \t]*-[ \t][^\n]*)*)', m.group(1))
    if not m:
        return []
    raw = re.findall(r'"[^"]*"|\'[^\']*\'|[^,]+', m.group(1).strip().strip('[]')) + [x.split('-', 1)[1] for x in m.group(2).splitlines() if x.strip()]
    return [x.strip().strip('"\'').strip() for x in raw if x.strip().strip('"\'').strip()]


class Notes:
    """Every note of the folder, read once: names, relations, plain links, and what stayed unread."""

    def __init__(self, folder):
        """Read all notes under `folder`. A note or folder that cannot be read goes to `unread`, no error."""
        root = Path(folder)
        self.unread = []                                   # [(what, why)]
        self.text, self.rels, self.links = {}, {}, {}
        self.stems, self.alias = defaultdict(list), defaultdict(list)
        hidden = os.getenv('BRAIN_INDEX_HIDDEN', '') not in ('', '0', 'false', 'no')      # as in iter_notes
        # iter_notes says nothing about a folder it may not open; os.walk does.
        for _, dirs, _ in os.walk(str(root), onerror=lambda e: self.unread.append(
                (os.path.relpath(e.filename or str(root), str(root)), e.strerror or str(e)))):
            if not hidden:
                dirs[:] = [d for d in dirs if not d.startswith('.')]
        for path in iter_notes(root):
            if os.path.isdir(str(path)):                   # a folder called `x.md`; the notes in it are listed too
                continue
            key = path.relative_to(root).as_posix()
            self.stems[norm(path.stem)].append(key)
            text, why = read_strict(path)
            if text is None:
                self.unread.append((key, why))
                continue
            self.text[key] = text
            for a in aliases(text):
                self.alias[norm(a)].append(key)
            self.rels[key] = relations(text)
            self.links[key] = {norm(t) for part in visible(text) for t in WIKILINK_RX.findall(part)}

    def find(self, name):
        """Notes a name stands for: by path or file name, else by alias. [] when there is none."""
        name = norm(name)
        keys = self.stems.get(name.rsplit('/', 1)[-1], [])
        if '/' in name:
            exact = [k for k in keys if norm(k) == name]
            keys = exact or [k for k in keys if ('/' + norm(k)).endswith('/' + name)]
        return keys or list(dict.fromkeys(self.alias.get(name, [])))


def who(notes, name, when):
    """-> the answer as a dict, or None if no note and no relation knows the name.

    Two notes that fit the name are returned as {'several': [...]} and nothing else: merging two
    people of the same name is worse than asking."""
    keys = notes.find(name)
    if len(keys) > 1:
        return {'several': keys}
    me = keys[0] if keys else None

    def is_me(target):
        return me in notes.find(target) if me else not notes.find(target) and norm(target) == norm(name)

    title = Path(me).stem if me else name
    out = {'name': title, 'note': me, 'type': '', 'closed': '', 'as_of': when,
           'relations': [], 'linked_from': []}
    if me in notes.text:
        fm = FM_RX.match(notes.text[me])
        out['type'] = ', '.join(sorted(fm_types(fm.group(1)))) if fm else ''
        info = closed_info(notes.text[me], when)
        # closed_info calls a replaced note closed at once; on a day before its valid_to it still held.
        out['closed'] = label(info).strip() if info and info['until'] <= when else ''
    for key, rels in notes.rels.items():
        hits = [r for r in rels if key == me or is_me(r['target'])]
        for r in hits:
            several = notes.find(r['target'])
            rel = {'state': state(r, when), 'subject': Path(key).stem, 'relation': r['key'],
                   'object': r['target'], 'valid_from': r['from'], 'valid_to': r['to'],
                   'superseded_by': r['by'], 'remark': r['note'], 'problem': r['problem'],
                   'source': '%s:%d' % (key, r['line'])}
            if len(several) > 1:
                rel['problem'] = '; '.join(x for x in (r['problem'], 'the link fits %d notes: %s'
                                                       % (len(several), ', '.join(several))) if x)
            out['relations'].append(rel)
        if not hits and key != me and any(is_me(t) for t in notes.links[key]):
            out['linked_from'].append(key)
    out['relations'].sort(key=lambda r: (r['valid_from'] or '9999', r['source']))
    return out if me or out['relations'] or out['linked_from'] else None


def render(a, incomplete=False):
    """The answer as plain text. `incomplete`: a note stayed unread, so nothing found proves nothing."""
    head = a['name'] + (' (%s)' % a['type'] if a['type'] else '')
    lines = ['%s  %s' % (head, a['note'] or 'no note of its own')]
    if a['closed']:
        lines.append('this note is marked %s' % a['closed'])
    lines.append('as of %s' % a['as_of'])
    for key, heading in HEADINGS:
        rels = [r for r in a['relations'] if r['state'] == key]
        if rels:
            lines += ['', heading + ':']
        for r in rels:
            span = ' '.join(x for x in ('from ' + r['valid_from'] if r['valid_from'] else '',
                                        'until ' + r['valid_to'] if r['valid_to'] else '') if x)
            extra = [x for x in (span or 'no date', 'replaced by ' + r['superseded_by'] if r['superseded_by']
                                 else '', r['remark'], r['problem']) if x]
            lines.append('  %s  %s  %s  (%s)  %s' % (r['subject'], r['relation'], r['object'],
                                                     '; '.join(extra), r['source']))
    if not a['relations']:
        lines += ['', 'no relations in the notes that could be read' if incomplete else 'no relations written down']
    if a['linked_from']:
        more = len(a['linked_from']) - SHOWN_LINKS
        lines += ['', 'also linked from:'] + ['  ' + k for k in a['linked_from'][:SHOWN_LINKS]]
        if more > 0:
            lines.append('  and %d more (--json lists all)' % more)
    return '\n'.join(lines)


def main(argv=None):
    """Command line entry. Returns the exit code listed at the top of this file."""
    ap = argparse.ArgumentParser(prog='sgm-who', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('notes_dir', help='folder with your .md notes, subfolders included')
    ap.add_argument('name', help='file name of a note, one of its aliases, or folder/name')
    ap.add_argument('--as-of', help='day to look at, YYYY-MM-DD (default: today)')
    ap.add_argument('--json', action='store_true', help='machine-readable output')
    ap.add_argument('--version', action='version', version='%(prog)s ' + __version__)
    a = ap.parse_args(argv)
    try:
        when = day(a.as_of) if a.as_of is not None else datetime.date.today().isoformat()
    except ValueError:
        ap.error('not a YYYY-MM-DD day: %s' % a.as_of)
    if not Path(a.notes_dir).is_dir():
        ap.error('not a directory: %s' % a.notes_dir)
    if not norm(a.name):
        ap.error('the name is empty')
    notes = Notes(a.notes_dir)
    for what, why in notes.unread:
        print('sgm-who: could not read %s (%s)' % (what, why), file=sys.stderr)
    if notes.unread:
        print('sgm-who: %d unread, so this answer may be incomplete' % len(notes.unread), file=sys.stderr)
    answer = who(notes, a.name, when)
    if answer and 'several' in answer:
        print('sgm-who: %d notes fit "%s", ask for one of them as folder/name: %s'
              % (len(answer['several']), a.name, ', '.join(answer['several'])), file=sys.stderr)
        if a.json:
            print(json.dumps({'answer': answer, 'unread': [list(u) for u in notes.unread]},
                             ensure_ascii=False, indent=2))
        return 2
    if answer and answer['note']:
        others = sorted(set(notes.alias.get(norm(a.name), ())) - {answer['note']})
        if others:
            print('sgm-who: using %s. "%s" is also an alias in %s'
                  % (answer['note'], a.name, ', '.join(others)), file=sys.stderr)
    if a.json:
        print(json.dumps({'answer': answer, 'unread': [list(u) for u in notes.unread]},
                         ensure_ascii=False, indent=2))
    elif answer:
        print(render(answer, bool(notes.unread)))
    if not answer:
        print('sgm-who: nothing named "%s" in %d notes read' % (a.name, len(notes.text)), file=sys.stderr)
    return 2 if notes.unread else 0 if answer else 1


if __name__ == '__main__':
    sys.exit(main())
