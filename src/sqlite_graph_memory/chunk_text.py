# -*- coding: utf-8 -*-
"""chunk_text.py: hand over the whole chunk that matched, not its first 600 characters.

WHY. sgm-index embeds chunks of up to 1200 characters and stores the first 600 of each for
display. When the answer sits in the second half, recall finds the right note and the agent
still does not see the answer. The reranker reads the same 600 characters.

WHAT IT DOES. Reads the notes that made the list again and cuts them with the indexer's own
chunker (lexical.full_texts does this for the exact-word lane). Nothing is stored.

LIMITS. If a note changed, moved or cannot be opened since sgm-index, its stored 600 characters
are used and stderr names the note. Only an --ask bundle also marks the result line. Text is the chunk, not the note.
"""
import sys


def _lexical():
    try:
        from sqlite_graph_memory import lexical
    except ImportError:                       # run as a loose script next to lexical.py
        import lexical
    return lexical


class Reader:
    """Full chunk texts for one index, read when asked for and kept for this recall.

    reader(idxs) -> {chunk index: text}; `reader.cut` holds the chunks of notes that could not be
    matched to the index any more, for which that text is only the stored snippet.
    """

    def __init__(self, meta):
        self.meta, self.texts, self.cut, self._rows = meta, {}, set(), None

    def __call__(self, idxs):
        """-> {chunk index: text} for `idxs`. Opens each note once; a note that no longer matches
        the index gives its stored snippets, joins `self.cut` and is named on stderr."""
        idxs = [int(i) for i in idxs]
        if self._rows is None:
            self._rows = {}
            for i, m in enumerate(self.meta):
                self._rows.setdefault(m['path'], []).append(i)
        for path in dict.fromkeys(self.meta[i]['path'] for i in idxs if i not in self.texts):
            rows = self._rows[path]           # all chunks of the note: they are matched as a set
            texts, fell_back, unread = _lexical().full_texts([self.meta[i] for i in rows])
            self.texts.update(zip(rows, texts))
            if fell_back:
                self.cut.update(rows)
                sys.stderr.write('full text: %s %s since sgm-index; showing the stored first 600 '
                                 'characters\n' % (path, 'could not be opened' if unread
                                                   else 'changed, moved or was emptied'))
        return {i: self.texts[i] for i in idxs}
