# -*- coding: utf-8 -*-
"""row_check.py: notice when vectors and their descriptions no longer belong together.

WHY. The index is two files that only make sense as a pair: row 17 of `_brain_e5.npy` is the
vector of the note described by entry 17 of `_brain_e5_meta.pkl`. sgm-index writes one, then the
other. A crash in between, a sync tool that copied only one of them, or a restored backup leaves
two files from different runs. When their lengths differ, something usually breaks. When the
lengths are equal nothing breaks: recall finds the right vector and prints the wrong note.

WHAT IT DOES. sgm-index stores a seal in the manifest: the number of rows, a SHA-256 over the
descriptions in order, and a SHA-256 over the vectors. Recall and sgm-doctor compute both again
and refuse a pair that does not match.

LIMITS. An index written before this existed has no seal, so only the lengths are compared; the
next sgm-index run adds one and trusts what it finds (`--full` rebuilds if you have doubts). The
seal proves that the files belong together, not that a vector was a good one to begin with. It
is no protection from someone who edits the files and the manifest on purpose.
"""
import hashlib
import json
from pathlib import Path

FIX = ('If sgm-index is running, wait for it to finish; otherwise run it again: it rebuilds '
       'an index whose files do not match.')


class IndexMismatch(RuntimeError):
    """Vectors and descriptions are from different runs, or one cannot be read. Never the same thing as "no results"."""


def seal(emb, meta):
    """-> {'n', 'order_sha256', 'emb_sha256'} for a vector matrix and its list of descriptions."""
    import numpy as np                        # late, so sgm-doctor can run without numpy
    order = hashlib.sha256()
    for m in meta:
        row = '\0'.join(str(m.get(k) or '') for k in ('path', 'title', 'snippet', 'date'))
        order.update((row + '\0\0').encode('utf-8', 'surrogatepass'))
    emb = np.ascontiguousarray(emb)
    vectors = hashlib.sha256(('%s%s' % (emb.dtype.str, emb.shape)).encode('ascii'))
    vectors.update(memoryview(emb).cast('B') if emb.size else b'')
    return {'n': len(meta), 'order_sha256': order.hexdigest(), 'emb_sha256': vectors.hexdigest()}


def manifest_path(emb_path):
    """`_brain_e5.npy` -> `_brain_e5_manifest.json` in the same folder."""
    emb_path = Path(emb_path)
    return emb_path.with_name(emb_path.stem + '_manifest.json')


def problem(emb, meta, manifest=None):
    """-> one sentence naming what does not match, or '' when nothing contradicts the pair.

    `manifest` is the parsed manifest, or None when there is none.
    """
    if not isinstance(meta, list) or not all(isinstance(m, dict) for m in meta):
        return 'the descriptions are not a list of records'
    rows = emb.shape[0] if getattr(emb, 'ndim', 0) else 0
    if rows != len(meta):
        return 'there are %d vectors and %d descriptions' % (rows, len(meta))
    want = manifest.get('rows') if isinstance(manifest, dict) else None
    if not isinstance(want, dict):
        return ''                             # written before seals existed
    have = seal(emb, meta)
    if want.get('n') != have['n']:
        return 'the manifest describes %s rows and the index has %d' % (want.get('n'), have['n'])
    if want.get('order_sha256') != have['order_sha256']:
        return 'the descriptions are not the ones, or not in the order, that sgm-index wrote'
    if want.get('emb_sha256') != have['emb_sha256']:
        return 'the vectors are not the ones that sgm-index wrote'
    return ''


def read_manifest(emb_path):
    """-> (parsed manifest or None, warning or ''). A manifest that is there but cannot be read
    is reported, because the check is then off and nobody would know."""
    path = manifest_path(emb_path)
    try:
        return json.loads(path.read_text(encoding='utf-8')), ''
    except FileNotFoundError:
        return None, ''
    except (OSError, ValueError) as e:
        return None, 'cannot read %s (%s), so row order was not checked' % (path, str(e)[:120])
