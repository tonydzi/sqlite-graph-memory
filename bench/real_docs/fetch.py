# -*- coding: utf-8 -*-
"""fetch.py — download the pinned documentation, flatten it into one folder and verify it.

    python bench/real_docs/fetch.py                  # -> bench/real_docs/cache/corpus
    python bench/real_docs/fetch.py --check DIR      # verify a folder you already have, no network
    python bench/real_docs/fetch.py --record         # maintainers: also write the manifest and tree hash

Needs git. The pages are read from the git objects of one full commit hash, so git itself
checks the content, and line-ending or file-name settings of this machine cannot change it.

Why flatten: the adapters and the scorer read `*.md` at the top level of one folder and use
the file name as the note id. The flattening rule is named in source.json, so a corpus made
with another rule is refused.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_docs_core as rc  # noqa: E402

LINK_RX = re.compile(r'\[\[([^\[\]|\n]+)(\|[^\[\]\n]+)?\]\]')
UNSAFE_RX = re.compile(r'[<>:"\\|?*#\[\]\x00-\x1f]')   # not allowed on Windows, or breaks a wikilink


# ------------------------------------------------------------------ flattening rule `path-v1`
def page_key(path):
    """Compare page paths without case, `.md`, a leading slash or Unicode composition differences."""
    s = unicodedata.normalize('NFC', path.strip()).lstrip('/').lower()
    return s[:-3] if s.endswith('.md') else s


def flat_id(path):
    """`Guide/Set Up.md` -> `guide--set up`. Lowercase, so files sort the same on every platform."""
    return page_key(path).replace('/', '--')


def link_index(paths):
    """-> {page key: flat id}, plus the bare name of a page wherever only one page has it."""
    full = {page_key(p): flat_id(p) for p in paths}
    bare = {}
    for key, fid in full.items():
        bare.setdefault(key.rsplit('/', 1)[-1], set()).add(fid)
    index = {name: next(iter(ids)) for name, ids in bare.items() if len(ids) == 1}
    index.update(full)
    return index


def rewrite_links(text, index):
    """Point wikilinks at the flat ids -> (text, links changed). The words a reader sees stay the same.

    A link without a label gets its old target as the label. Links to pages that do not exist,
    or to a bare name that several pages share, are left alone.
    """
    changed = 0

    def one(m):
        nonlocal changed
        page, mark, heading = m.group(1).partition('#')
        fid = index.get(page_key(page)) if page.strip() else None
        if fid is None or fid == page:
            return m.group(0)
        changed += 1
        return '[[%s%s%s%s]]' % (fid, mark, heading, m.group(2) or '|' + m.group(1))
    return LINK_RX.sub(one, text), changed


def flatten_path_v1(pages):
    """{path in the repository: text} -> ({file name: text}, links changed). Refuses unsafe or colliding names."""
    index, out, origin, changed = link_index(pages), {}, {}, 0
    for path in sorted(pages):
        name = flat_id(path) + '.md'
        if UNSAFE_RX.search(name):
            raise rc.TrackError('page name cannot be used on every platform: %r' % path)
        if name in out:
            raise rc.TrackError('two pages would become %s: %r and %r' % (name, origin[name], path))
        out[name], n = rewrite_links(pages[path], index)
        origin[name] = path
        changed += n
    return out, changed


FLATTENERS = {'path-v1': flatten_path_v1}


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
    """Fetch exactly one commit and return {path below subdir: text} for its regular .md files."""
    git(work, 'init', '-q')
    git(work, 'fetch', '-q', '--depth', '1', '--no-tags', '--', src['repo'], src['commit'])
    got = git(work, 'rev-parse', 'FETCH_HEAD^{commit}').decode().strip()
    if got != src['commit']:
        raise rc.TrackError('asked for commit %s, got %s' % (src['commit'], got))
    base = src['subdir'].strip('/')
    base = base + '/' if base else ''
    rows = []
    for entry in git(work, 'ls-tree', '-r', '-z', '--full-tree', got).split(b'\0'):
        meta, _, path = entry.partition(b'\t')
        path = path.decode('utf-8')
        # mode 100xxx = regular file: a symlink could point anywhere
        if meta.startswith(b'100') and path.startswith(base) and path.lower().endswith('.md'):
            rows.append((path[len(base):], meta.split()[2].decode()))
    try:
        return {p: b.decode('utf-8') for (p, _), b in zip(rows, read_blobs(work, [s for _, s in rows]))}
    except UnicodeDecodeError as e:
        raise rc.TrackError('a page is not UTF-8: %s' % e)


# ------------------------------------------------------------------ write and verify
def record(folder, data):
    """Write manifest.sha256 and the page count and tree hash in source.json from a fresh corpus."""
    files = sorted(Path(folder).iterdir(), key=lambda p: p.name)
    lines = ''.join('%s  %s\n' % (rc.bc.file_sha256(p), p.name) for p in files)
    (Path(data) / 'manifest.sha256').write_bytes(lines.encode('utf-8'))
    src = dict(rc.load_source(data), pages=len(files), tree_sha256=rc.bc.tree_sha256(folder))
    (Path(data) / 'source.json').write_bytes((json.dumps(src, ensure_ascii=False, indent=1) + '\n').encode('utf-8'))


def build(data, out, recording=False):
    """Fetch, flatten and verify; `out` appears only when everything matched. -> (pages, links changed)"""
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
            raise rc.TrackError('no .md files under %r at that commit' % src['subdir'])
        files, changed = FLATTENERS[src['flatten']](pages)
        for name, text in files.items():
            (flat / name).write_bytes(text.encode('utf-8'))
        if recording:
            record(flat, data)
        report(rc.corpus_problems(flat, data))
        flat.rename(out)
    return len(files), changed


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
    ap.add_argument('--record', action='store_true', help='write manifest.sha256 and the hashes in source.json')
    a = ap.parse_args()
    try:
        if a.check:
            report(rc.corpus_problems(a.check, a.data))
            print('ok   %s is the recorded corpus' % a.check)
            return 0
        out = Path(a.out) if a.out else Path(a.data) / 'cache' / 'corpus'
        n, changed = build(a.data, out, a.record)
    except rc.TrackError as e:
        print('FAIL %s' % e)
        return 1
    print('ok   %d pages, %d links adjusted, %s -> %s' % (n, changed, 'recorded' if a.record else 'verified', out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
