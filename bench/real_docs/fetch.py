# -*- coding: utf-8 -*-
"""fetch.py — download the pinned documentation, flatten it into one folder and verify it.

    python bench/real_docs/fetch.py                  # -> bench/real_docs/cache/corpus
    python bench/real_docs/fetch.py --check DIR      # verify a folder you already have, no network
    python bench/real_docs/fetch.py --record         # maintainers: write the manifest and missing hashes

Needs git. The pages are read from the git objects of one full commit hash, so git itself
checks the content, and line-ending or file-name settings of this machine cannot change it.

Why flatten: the adapters and the scorer read `*.md` at the top level of one folder and use
the file name as the note id. The flattening rule is named in source.json, so a corpus made
with another rule is refused.
"""
import argparse
import collections
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_docs_core as rc  # noqa: E402

CODE_RX = re.compile(r'```.*?```|`[^`\n]*`', re.S)
UNSAFE_NAME_RX = re.compile(r'[<>:"\\|?*\x00-\x1f]')   # Windows cannot store these, or reads them as a path
LINK_RX = re.compile(r'\[\[([^\]\n|#@]+)([^\]\n]*)\]\]')


# ------------------------------------------------------------------ flattening rule `silverbullet-v1`
def flat_names(paths):
    """{path without .md: flat name}. A name used once is kept; a repeated one gets its folders in front."""
    uses = collections.Counter(p.rsplit('/', 1)[-1].lower() for p in paths)
    names = {p: p.rsplit('/', 1)[-1] if uses[p.rsplit('/', 1)[-1].lower()] == 1 else p.replace('/', ' - ')
             for p in paths}
    owner = {}
    for path, name in names.items():
        if name.lower() in owner:
            raise rc.TrackError('two pages would become %r: %r and %r' % (name, owner[name.lower()], path))
        if UNSAFE_NAME_RX.search(name):
            raise rc.TrackError('page name cannot be used on every platform: %r' % path)
        owner[name.lower()] = path
    return names


def link_finder(paths):
    """-> find(page, target): the path a wikilink means, or None.

    Tried in this order: the full path, the path relative to the page, a bare name that only one page has.
    """
    by_path, by_name = {p.lower(): p for p in paths}, collections.defaultdict(list)
    for p in paths:
        by_name[p.rsplit('/', 1)[-1].lower()].append(p)

    def find(page, target):
        t = target.strip().lstrip('^/').lower()
        t = t[:-3] if t.endswith('.md') else t
        relative = (page.rsplit('/', 1)[0] + '/' + t if '/' in page else t).lower()
        same_name = by_name.get(t.rsplit('/', 1)[-1], [])
        return by_path.get(t) or by_path.get(relative) or (same_name[0] if len(same_name) == 1 else None)
    return find


def flatten_silverbullet_v1(pages):
    """{path in the folder: text} -> ({file name: text}, counts). Only link targets outside code change.

    The rule was fixed before any question was written, and the questions name pages by its
    file names, so it must not change. A new rule needs a new name.
    """
    texts = {name[:-3]: text for name, text in pages.items()}
    paths = sorted(texts)
    names, find = flat_names(paths), link_finder(paths)
    counts = {'links_retargeted': 0, 'links_left_alone': 0,
              'pages_renamed': sum(names[p] != p.rsplit('/', 1)[-1] for p in paths)}

    def relink(page, text):
        def swap(m):
            hit = find(page, m.group(1))
            counts['links_retargeted' if hit else 'links_left_alone'] += 1
            return '[[%s%s]]' % (names[hit], m.group(2)) if hit else m.group(0)
        out, at = [], 0
        for code in CODE_RX.finditer(text):
            out += [LINK_RX.sub(swap, text[at:code.start()]), code.group(0)]
            at = code.end()
        return ''.join(out) + LINK_RX.sub(swap, text[at:])
    return {names[p] + '.md': relink(p, texts[p]) for p in paths}, counts


FLATTENERS = {'silverbullet-v1': flatten_silverbullet_v1}


# ------------------------------------------------------------------ git
def git(repo_dir, *args, stdin=None):
    """Run git in repo_dir and return its raw output; never ask for a password."""
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0')
    try:
        p = subprocess.run(['git', '-C', str(repo_dir)] + list(args), input=stdin, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        raise rc.TrackError('git is not installed')
    if p.returncode:
        raise rc.TrackError('git %s failed: %s' % (args[0], p.stderr.decode('utf-8', 'replace').strip()[:300]))
    return p.stdout


def read_blobs(repo_dir, shas):
    """-> the content of each blob, in order, through one `git cat-file --batch`."""
    raw = git(repo_dir, 'cat-file', '--batch', stdin=''.join(s + '\n' for s in shas).encode())
    out, at = [], 0
    for _ in shas:
        end = raw.index(b'\n', at)
        size = int(raw[at:end].split()[-1])
        out.append(raw[end + 1:end + 1 + size])
        at = end + 1 + size + 1
    return out


def fetch_pages(src, work):
    """Fetch exactly one commit and return {path below the folder: text} for its regular .md files."""
    git(work, 'init', '-q')
    git(work, 'fetch', '-q', '--depth', '1', '--no-tags', '--', src['repository'], src['commit'])
    got = git(work, 'rev-parse', 'FETCH_HEAD^{commit}').decode().strip()
    if got != src['commit']:
        raise rc.TrackError('asked for commit %s, got %s' % (src['commit'], got))
    base = src['folder'].strip('/')
    base = base + '/' if base else ''
    rows = []
    for entry in git(work, 'ls-tree', '-r', '-z', '--full-tree', got).split(b'\0'):
        meta, _, path = entry.partition(b'\t')
        path = path.decode('utf-8')
        # mode 100xxx = regular file: a symlink could point anywhere
        if meta.startswith(b'100') and path.startswith(base) and path.endswith('.md'):
            rows.append((path[len(base):], meta.split()[2].decode()))
    try:
        # line endings become \n, as when Python reads a text file
        return {p: b.decode('utf-8').replace('\r\n', '\n').replace('\r', '\n')
                for (p, _), b in zip(rows, read_blobs(work, [s for _, s in rows]))}
    except UnicodeDecodeError as e:
        raise rc.TrackError('a page is not UTF-8: %s' % e)


# ------------------------------------------------------------------ write and verify
def record(folder, data, facts):
    """Write manifest.sha256 and add missing facts to source.json. A fact already there must agree."""
    src = rc.load_source(data)
    report(rc.fact_problems(src, facts))
    files = sorted(Path(folder).iterdir(), key=lambda p: p.name)
    lines = ''.join('%s  %s\n' % (rc.bc.file_sha256(p), p.name) for p in files)
    (Path(data) / 'manifest.sha256').write_bytes(lines.encode('utf-8'))
    src.update(facts)
    (Path(data) / 'source.json').write_bytes((json.dumps(src, ensure_ascii=False, indent=1) + '\n').encode('utf-8'))


def build(data, out, recording=False):
    """Fetch, flatten and verify; `out` appears only when everything matched. -> facts about the corpus"""
    src, out = rc.load_source(data), Path(out)
    if src['flatten'] not in FLATTENERS:
        raise rc.TrackError('source.json asks for flattening rule %r, this script knows %s'
                            % (src['flatten'], ', '.join(sorted(FLATTENERS))))
    if out.exists():
        raise rc.TrackError('%s already exists; verify it with --check, or remove it first' % out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(out.parent)) as td:
        repo, flat = Path(td) / 'repo', Path(td) / 'corpus'
        repo.mkdir(); flat.mkdir()
        pages = fetch_pages(src, repo)
        if not pages:
            raise rc.TrackError('no .md files under %r at that commit' % src['folder'])
        files, facts = FLATTENERS[src['flatten']](pages)
        for name, text in files.items():
            (flat / name).write_bytes(text.encode('utf-8'))
        facts = dict(facts, pages=len(files), tree_sha256=rc.bc.tree_sha256(flat))
        if recording:
            record(flat, data, facts)
        report(rc.corpus_problems(flat, data) + rc.fact_problems(rc.load_source(data), facts, complete=True))
        flat.rename(out)
    return facts


def report(problems):
    """Raise one TrackError that lists the first problems."""
    if problems:
        more = '\n  ... and %d more' % (len(problems) - 20) if len(problems) > 20 else ''
        raise rc.TrackError('the corpus is not the recorded one:\n  ' + '\n  '.join(problems[:20]) + more)


def main():
    """Command line entry point."""
    rc.utf8_output()
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', default=str(rc.HERE), help='folder with source.json (default: this one)')
    ap.add_argument('--out', help='corpus folder to create (default: <data>/cache/corpus)')
    ap.add_argument('--check', metavar='DIR', help='only verify an existing corpus folder')
    ap.add_argument('--record', action='store_true', help='write manifest.sha256 and any count or hash source.json lacks')
    a = ap.parse_args()
    try:
        if a.check:
            report(rc.corpus_problems(a.check, a.data))
            print('ok   %s is the recorded corpus' % a.check)
            return 0
        out = Path(a.out) if a.out else Path(a.data) / 'cache' / 'corpus'
        facts = build(a.data, out, a.record)
    except rc.TrackError as e:
        print('FAIL %s' % e)
        return 1
    print('ok   %d pages, %d links retargeted, %s -> %s'
          % (facts['pages'], facts['links_retargeted'], 'recorded' if a.record else 'verified', out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
