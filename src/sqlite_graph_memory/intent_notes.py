#!/usr/bin/env python3
"""sgm-intents -- turn Intent Aligner results into linked notes that sgm-index can search.

    sgm-intents <extract_dir or topic.yaml> <notes_dir> [--name RUN] [--dry-run] [--version]

Intent Aligner (https://github.com/spikezz/intent-aligner, by @spikezz, AGPL-3.0) reads an agent
session and works out who wanted what, what was done for it and whether it worked. All of that
is its work, not ours. This file only reads the YAML it leaves on disk, in the format its
docs/public/storage.md describes, and writes one markdown note per intent. No Intent Aligner
code is included, imported or started here; install and run it yourself first.

Each note carries the wording, who wanted it, a status and ``[[links]]`` to the intents it
serves or answers, so a recall can follow them.

  done      an observation satisfies it, or saying it was already doing it
  blocked   an observation blocks it and none satisfies it
  reported  a group of tool calls that has a result; whether the wish it serves was met is
            the status of that other note
  open      none of these

The status is derived from the links Intent Aligner recorded; nothing is checked again here.

Notes hold text from your real conversations: keep the folder private. A file that this command
did not write is never overwritten, and nothing is deleted. A broken topic file is named and
skipped; the readable ones are still written. Exit code: 0 written, 1 no intents found, 2 bad
call, a topic file that could not be read, or a file in the way.
Zero model calls, zero network. Needs PyYAML: pip install 'sqlite-graph-memory[intents]'
"""
import argparse
import re
import sys
from pathlib import Path

from sqlite_graph_memory import __version__

MARK = 'source_tool: intent-aligner'   # how a later run recognises its own files
QUOTE_CHARS = 600
# relation -> (heading in the source note, heading in the target note)
INTENT_EDGES = {'serves': ('Serves', 'Served by'), 'responds': ('Responds to', 'Answered by')}
OBSERVED = {'satisfies': 'Satisfied by', 'blocks': 'Blocked by', 'triggers': 'Triggered by'}


class InputError(Exception):
    """Something the caller has to fix; printed as one line, never as a traceback."""


def _load(path):
    """Parsed YAML of one topic file. safe_load only: the file may come from another machine."""
    try:
        import yaml
    except ImportError:
        raise InputError("PyYAML is missing: pip install 'sqlite-graph-memory[intents]'") from None
    try:
        data = yaml.safe_load(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        raise InputError(f'cannot read {path}: {str(e).splitlines()[0]}') from None
    meta = data.get('meta') if isinstance(data, dict) else None
    if not isinstance(meta, dict) or not isinstance(meta.get('graph'), dict):
        raise InputError(f'{path} is not an Intent Aligner topic file (no meta.graph)')
    # An empty list would pass for "no nodes" further on and hide a broken export.
    if not isinstance(meta['graph'].get('nodes') or {}, dict) or meta['graph'].get('nodes') == []:
        raise InputError(f'{path}: meta.graph.nodes is not a mapping; export the topic again')
    return data


def topic_files(source):
    """Topic files of a result: one file, an extract/ folder, or the run folder above it.

    Raises InputError when there is no topics/ folder, OSError when it cannot be read."""
    source = Path(source)
    if source.is_file():
        return [source]
    for folder in (source / 'topics', source / 'extract' / 'topics'):
        if folder.is_dir():
            # iterdir, not glob: glob hides a folder we may not read and it would look empty
            return sorted(p for p in folder.iterdir() if p.suffix == '.yaml')
    raise InputError(f'{source}: no topics/ folder here; pass the --out folder of intent_aligner.extract')


def run_name(source):
    """Default note prefix: the run folder's name, or the file's own name for a loose YAML file.

    Two run folders with the same name still collide and the later one wins: pass --name then."""
    p = Path(source).resolve()
    if p.is_file():
        if p.parent.name != 'topics':
            return p.stem
        p = p.parent
    while p.name in ('topics', 'extract') and p.parent != p:
        p = p.parent
    return p.name


def _line(text):
    """One line of plain text. ``[[`` is broken up so quoted words never become graph links."""
    return re.sub(r'\s+', ' ', str(text or '')).strip().replace('[[', '[ [')


def topic_notes(data, name):
    """-> {note stem: markdown} for one parsed topic file, one note per intent and per tool group.

    ``name`` is the prefix that keeps runs apart. Observations become lines inside the notes, not
    notes of their own. Writes nothing. A structure other than the documented one raises
    AttributeError or TypeError; convert() turns that into a message."""
    meta = data['meta']
    topic = _line(meta.get('topic') or 'unassigned')
    nodes = meta['graph'].get('nodes') or {}
    wanted = {k: n for k, n in nodes.items() if n.get('type') in ('intent', 'aggregate')}

    def stem(node_id):
        return re.sub(r'[^\w.-]+', '-', f'{name}-{topic}-{node_id}')

    sections = {k: {} for k in wanted}     # node id -> heading -> lines
    done = {k for k, n in wanted.items() if n.get('done_when_said')}
    blocked = set()

    def add(node_id, heading, text):
        lines = sections[node_id].setdefault(heading, [])
        if text not in lines:
            lines.append(text)

    for edge in meta['graph'].get('edges') or []:
        src, dst, relation = edge.get('from'), edge.get('to'), edge.get('relation')
        if relation in INTENT_EDGES and src in wanted and dst in wanted:
            there, back = INTENT_EDGES[relation]
            add(src, there, f"[[{stem(dst)}]] {_line(wanted[dst].get('label'))}")
            add(dst, back, f"[[{stem(src)}]] {_line(wanted[src].get('label'))}")
        elif relation in OBSERVED and dst in wanted and src in nodes:
            add(dst, OBSERVED[relation], _line(nodes[src].get('label')))
            if relation == 'satisfies':
                done.add(dst)
            elif relation == 'blocks':
                blocked.add(dst)
    for node in nodes.values():
        if node.get('type') == 'aggregate_observation' and node.get('aggregate') in wanted:
            add(node['aggregate'], 'Latest result', _line(node.get('label')))
    for node_id, steps in (meta.get('tool_intents') or {}).items():
        if node_id in wanted:
            for step in (steps or {}).values():
                add(node_id, 'Steps', _line(step))

    when = {}
    steps_of = {step: k for k, steps in (meta.get('tool_intents') or {}).items() for step in steps or {}}
    for span in data.get('spans') or []:
        stamp = str((span.get('source') or {}).get('timestamp') or '')[:10]
        for ref in span.get('intents') or []:
            node_id = steps_of.get(ref.get('id'), ref.get('id'))
            if node_id not in wanted:
                continue
            if re.fullmatch(r'\d{4}-\d{2}-\d{2}', stamp):
                when[node_id] = min(stamp, when.get(node_id, stamp))
            if span.get('kind') in ('user_text', 'ai_text'):
                quote = _line(span.get('text'))
                add(node_id, 'Said', quote[:QUOTE_CHARS] + ('...' if len(quote) > QUOTE_CHARS else ''))

    out = {}
    for node_id, node in wanted.items():
        actor = node.get('actor') or 'ai'      # aggregates are tool work, which only the agent does
        status = ('done' if node_id in done else 'blocked' if node_id in blocked
                  else 'reported' if 'Latest result' in sections[node_id] else 'open')
        head = ['---', MARK, 'type: intent', f'topic: {topic}', f'actor: {actor}', f'status: {status}']
        if node_id in when:
            head.append(f'date: {when[node_id]}')
        who = 'The user wanted' if actor == 'user' else 'The agent wanted'
        body = [f"# {_line(node.get('label'))}", '', f'{who} this. Status: {status}.']
        for heading, lines in sections[node_id].items():
            body += ['', f'## {heading}', ''] + [f'- {x}' for x in lines]
        body += ['', 'Extracted by [Intent Aligner](https://github.com/spikezz/intent-aligner).']
        out[stem(node_id)] = '\n'.join(head + ['---', ''] + body) + '\n'
    return out


def convert(source, name):
    """-> (notes, problems) for every topic file under ``source``; one bad file does not stop the rest."""
    notes, problems = {}, []
    for path in topic_files(source):
        try:
            notes.update(topic_notes(_load(path), name))
        except InputError as e:
            problems.append(str(e))
        except (AttributeError, TypeError) as e:
            problems.append(f'{path} does not look like docs/public/storage.md describes: {e}')
    return notes, problems


def write_notes(notes, folder):
    """Write the notes; refuse before the first write if a foreign file is in the way."""
    folder = Path(folder)
    for stem in notes:
        path = folder / f'{stem}.md'
        if path.exists() and not path.read_text(encoding='utf-8', errors='replace').startswith('---\n' + MARK):
            raise InputError(f'{path} exists and was not written by sgm-intents; choose another --name')
    folder.mkdir(parents=True, exist_ok=True)
    for stem, text in notes.items():
        (folder / f'{stem}.md').write_bytes(text.encode('utf-8'))   # bytes: no CRLF on Windows


def main(argv=None):
    """Command line entry. Returns the exit code listed at the top of this file."""
    ap = argparse.ArgumentParser(prog='sgm-intents', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('source', help='--out folder of intent_aligner.extract, or one topic YAML')
    ap.add_argument('notes_dir', help='folder of notes to add to, for example ./notes/intents')
    ap.add_argument('--name', help='prefix of the note names (default: name of the run folder, or of a single YAML file)')
    ap.add_argument('--dry-run', action='store_true', help='print the notes, write nothing')
    ap.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    a = ap.parse_args(argv)
    try:
        notes, problems = convert(a.source, a.name or run_name(a.source))
        for problem in problems:
            print(f'sgm-intents: skipped: {problem}', file=sys.stderr)
        # An unreadable file must not look like "nothing was asked for": 2, not 1.
        if not notes:
            if not problems:
                print('sgm-intents: no intents found', file=sys.stderr)
            return 2 if problems else 1
        if a.dry_run:
            print('\n'.join(f'== {stem}.md\n{text}' for stem, text in notes.items()))
        else:
            write_notes(notes, a.notes_dir)
            print(f'{len(notes)} notes in {a.notes_dir}. Next: sgm-index <your notes folder>')
        return 2 if problems else 0
    except (InputError, OSError) as e:
        print(f'sgm-intents: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
