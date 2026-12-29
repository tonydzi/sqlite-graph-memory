# -*- coding: utf-8 -*-
"""tangleclaw-style — in-adapter SQLite BM25 + 1-hop [[wikilink]] promotion + frontmatter lineage reference row.
Reference recipe from https://github.com/Jason-Vaughan/TangleClaw (MIT).

System identity and scope:
TangleClaw is a multi-session agent orchestrator whose markdown continuity capsules and notes track
document supersession via YAML frontmatter (`status: superseded`, `superseded_by: "[[...]]"`) and
cross-note associations via `[[wikilinks]]`. Because TangleClaw itself is a Node.js session host
rather than a standalone Python retrieval package, this row is named `tangleclaw-style` and
implements that markdown retrieval recipe directly in Python + SQLite on top of
`sqlite_graph_memory`'s own wikilink parser (`brain_ask._links_in`) so CI can reproduce the row
from scratch without an external daemon or API key (`version: "reference"`):

1. One lexical ranker (no fusion):
   Every note is stored in SQLite (`notes_fts`, `notes_meta`, `edges`) and scored by whole-note
   Okapi BM25 (`k1=1.5, b=0.75`, `ranker="bm25"`). SQLite's own FTS5 `bm25()` over the same table is
   the alternative single ranker (`ranker="fts5"`); v1 fused hand BM25, FTS5 and a BM25-filtered graph
   list with RRF, which ranked the same notes three times and never let the graph add anything.
2. 1-hop outgoing `[[wikilink]]` promotion with decay-weighted inheritance:
   The top `graph_seeds` (3) notes pass `parent_weight` (0.5) of their own score to each of their best
   `graph_neighbours` (2) outgoing wikilink targets. A neighbour's final score is its own lexical score
   plus the inherited share, so a linked note with ZERO direct word overlap still enters the ranking
   (v1 required `bm25 > 0` for a neighbour, which made the graph step a no-op and the row equal to
   plain `bm25`).
3. Frontmatter `superseded_by` lineage resolution:
   The `superseded_by` target is a lineage pointer, resolved here and excluded from the hop edges in
   step 2. Unless the query carries a past-time cue (`originally`, `original`, `earlier`, `initial`,
   `previous`), a retrieved note with `status: superseded` promotes its live `superseded_by` target
   ahead of itself, and the superseded note is excluded from the answer-extraction pool, so a
   superseded note that is lexically richer than its replacement can no longer win the quote.
4. Shared extractive floor and word-bounded entity abstention gate:
   Uses `_extract.best_sentence` (top-3 notes) for verbatim answers and citations, and abstains when
   a capitalized entity word or multi-word proper name (`CAP_SEQ_RX`) in the question does not occur
   in the vault as a whole word (or whole phrase). v1 tested raw substrings, so a short unknown name
   matched inside a longer vault word (`Tern` inside `eastern`). `QWORDS` strips only general English
   question words, prepositions, auxiliaries and articles that start a sentence capitalized; it holds
   no domain nouns (`Project`, `Team`, `Office`, `Lab`). Like `bm25` and `sqlite-fts5`, this keyless
   lexical pipeline has no embedding model or LLM reader, so it scores 0.00 on zero-shared-word
   `paraphrase` queries and answers `absent_attribute` questions (0.00) like every lexical row.
"""
import math
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _extract import best_sentence  # noqa: E402
from sqlite_graph_memory import brain_ask as ba  # noqa: E402

SYSTEMS = {'tangleclaw-style': {}}
K1, B = 1.5, 0.75
RANKER = 'bm25'          # 'bm25' (hand-written Okapi) or 'fts5' (SQLite's own bm25() rank)
GHOPS = 3                # seeds whose outgoing wikilinks are followed
GMAX = 2                 # neighbours admitted per seed
PARENT_WEIGHT = 0.5      # share of a seed's score a linked neighbour inherits
TOPN = 20
FM_RX = re.compile(r'^---\r?\n(.*?)\r?\n---\r?\n', re.S)
WIKILINK_TARGET_RX = re.compile(r'\[\[([^\]\|#]+)')
CAP_SEQ_RX = re.compile(r"\b[A-Z][a-zA-Z'-]*(?:\s+[A-Z][a-zA-Z'-]*)*")
TERM_RX = re.compile(r'\w+')
WORD_RX = re.compile(r'[a-z0-9]+')
# General English only: question words, prepositions, auxiliaries and articles that are capitalized
# because they open the sentence. Never a domain noun (Project, Team, Office, Lab, ...).
QWORDS = {
    'In', 'What', 'Which', 'Who', 'Whom', 'Whose', 'When', 'Where', 'Why', 'How',
    'Under', 'On', 'At', 'To', 'From', 'By', 'For', 'Of', 'With', 'About', 'After', 'Before', 'During',
    'Is', 'Are', 'Was', 'Were', 'Do', 'Does', 'Did', 'Has', 'Have', 'Had',
    'Can', 'Could', 'Will', 'Would', 'Should', 'The', 'A', 'An',
}
PAST_CUES = {'originally', 'original', 'earlier', 'initial', 'previous'}


def parse_frontmatter(raw_text):
    """Extract top-of-file YAML frontmatter key:value lines as a lowercase dict."""
    m = FM_RX.match(raw_text or '')
    if not m:
        return {}
    out = {}
    for line in m.group(1).splitlines():
        if ':' in line:
            k, v = line.split(':', 1)
            out[k.strip().lower()] = v.strip().strip('"').strip("'")
    return out


def fts_query(question):
    """Quote every word token and join with OR for safe SQLite FTS5 MATCH queries."""
    return ' OR '.join('"%s"' % t for t in TERM_RX.findall(question))


class Adapter:
    def __init__(self, ranker=RANKER, parent_weight=PARENT_WEIGHT, graph_seeds=GHOPS,
                 graph_neighbours=GMAX, **kwargs):
        """Knobs are exposed through SYSTEMS / make(**kwargs) and echoed by info() so a reader sees them."""
        if ranker not in ('bm25', 'fts5'):
            raise ValueError('ranker must be "bm25" or "fts5", got %r' % (ranker,))
        self.ranker = ranker
        self.parent_weight = float(parent_weight)
        self.graph_seeds = int(graph_seeds)
        self.graph_neighbours = int(graph_neighbours)
        self.raw = {}
        self.con = None
        self.last_hop = {}

    def info(self):
        """Leaderboard metadata: version, url and every tuned setting of this row."""
        rank = ('Okapi BM25 (k1=%s, b=%s) over whole notes' % (K1, B) if self.ranker == 'bm25'
                else 'SQLite FTS5 bm25() over whole notes (unicode61, question words quoted and OR-joined)')
        return {
            'version': 'reference',
            'url': 'https://www.sqlite.org/fts5.html',
            'config': {
                'implementation': 'in-adapter Python/SQLite reference pipeline for TangleClaw markdown continuity (no external daemon)',
                'reference_repo': 'https://github.com/Jason-Vaughan/TangleClaw',
                'sqlite': sqlite3.sqlite_version,
                'ranker': self.ranker,
                'retrieval': rank + ' + 1-hop outgoing wikilinks (brain_ask._links_in); single ranker, no RRF',
                'graph_hops': 1,
                'graph_seeds': self.graph_seeds,
                'graph_neighbours': self.graph_neighbours,
                'parent_weight': self.parent_weight,
                'graph_promotion': 'neighbour score = own score + parent_weight * seed score; zero-overlap neighbours are admitted; superseded_by targets are lineage, not hop edges',
                'lineage': 'frontmatter status=superseded promotes superseded_by target ahead of the superseded note and drops it from the answer pool, unless the query has a past-time cue',
                'answer': 'extractive: _extract.best_sentence of top-3 notes',
                'abstain': 'capitalized entity word or multi-word proper name absent from the vault as a whole word/phrase, or no overlapping sentence',
            },
        }

    def setup(self, vault_dir, work_dir):
        """Index every note: SQLite FTS5 body, frontmatter lineage, wikilink edges, BM25 statistics, vocabulary."""
        self.raw = {}
        self.con = sqlite3.connect(str(Path(work_dir) / 'tangleclaw.db'))
        self.con.execute('CREATE VIRTUAL TABLE notes_fts USING fts5(id UNINDEXED, body)')
        self.con.execute('CREATE TABLE notes_meta(id TEXT PRIMARY KEY, status TEXT, superseded_by TEXT)')
        self.con.execute('CREATE TABLE edges(src TEXT, dst TEXT)')

        for p in sorted(Path(vault_dir).glob('*.md')):
            nid = p.stem.lower()
            text = p.read_text(encoding='utf-8')
            self.raw[nid] = text
            fm = parse_frontmatter(text)
            sup_m = WIKILINK_TARGET_RX.search(fm.get('superseded_by', ''))
            sup_id = sup_m.group(1).strip().lower() if sup_m else ''
            self.con.execute('INSERT INTO notes_fts(id, body) VALUES (?, ?)', (nid, text))
            self.con.execute(
                'INSERT INTO notes_meta(id, status, superseded_by) VALUES (?, ?, ?)',
                (nid, fm.get('status', '').lower(), sup_id),
            )
            for tgt in ba._links_in(p):
                self.con.execute('INSERT INTO edges(src, dst) VALUES (?, ?)', (nid, tgt.lower()))
        self.con.commit()

        self.tf = {k: Counter(WORD_RX.findall(v.lower())) for k, v in self.raw.items()}
        self.len = {k: sum(c.values()) for k, c in self.tf.items()}
        self.avg = sum(self.len.values()) / max(len(self.len), 1)
        df = Counter()
        for c in self.tf.values():
            df.update(c.keys())
        n = len(self.tf)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.vocab = set(df)
        self.lower_blob = re.sub(r'\s+', ' ', ' '.join(self.raw.values()).lower())
        self.meta_map = {
            r[0]: (r[1], r[2])
            for r in self.con.execute('SELECT id, status, superseded_by FROM notes_meta')
        }
        # Association edges for the hop. A note's `superseded_by` target is a lineage pointer, not an
        # association: the lineage step resolves it, so it never feeds hop promotion (otherwise the
        # replacement inherits half of the old note's score and overtakes it on a past-tense query).
        self.out_edges = {}
        for src, dst in self.con.execute('SELECT src, dst FROM edges'):
            if dst not in self.raw or dst == src or dst == self.meta_map.get(src, ('', ''))[1]:
                continue
            if dst not in self.out_edges.setdefault(src, []):
                self.out_edges[src].append(dst)

    def teardown(self):
        """Close the SQLite workspace handle so the caller can remove work_dir cleanly."""
        if self.con is not None:
            self.con.close()
            self.con = None

    # ------------------------------------------------------------------ entity gate
    def _known(self, phrase):
        """True when `phrase` (lowercase) occurs in the vault as whole words, not inside a longer word."""
        words = WORD_RX.findall(phrase)
        if not words:
            return True
        if any(w not in self.vocab for w in words):
            return False
        if len(words) == 1:
            return True
        return re.search(r'(?<![a-z0-9])' + re.escape(phrase) + r'(?![a-z0-9])', self.lower_blob) is not None

    def _has_unknown_entity(self, question):
        """True when a capitalized word or proper-name phrase in the question is not in the vault (word-bounded)."""
        for m in CAP_SEQ_RX.finditer(question):
            words = [w for w in m.group(0).split() if w not in QWORDS]
            if not words:
                continue
            phrase = re.sub(r"'s$", '', ' '.join(words).lower())
            if not self._known(phrase):
                return True
        return False

    # ------------------------------------------------------------------ ranking
    def _lexical_scores(self, question):
        """-> {note id: score > 0} from the configured single ranker."""
        if self.ranker == 'fts5':
            q = fts_query(question)
            if not q:
                return {}
            rows = self.con.execute(
                'SELECT id, bm25(notes_fts) FROM notes_fts WHERE notes_fts MATCH ?', (q,)).fetchall()
            return {r[0]: -float(r[1]) for r in rows if -float(r[1]) > 0}   # FTS5 rank: lower is better
        terms = WORD_RX.findall(question.lower())
        scores = {}
        for k, c in self.tf.items():
            s = 0.0
            for t in terms:
                f = c.get(t)
                if f:
                    s += self.idf[t] * f * (K1 + 1) / (f + K1 * (1 - B + B * self.len[k] / self.avg))
            if s > 0:
                scores[k] = s
        return scores

    def _rank(self, question):
        """Single lexical ranker + decay-weighted 1-hop promotion -> (ranked ids, lexical scores)."""
        own = self._lexical_scores(question)
        blended = dict(own)
        seeds = sorted(own, key=lambda x: (-own[x], x))[:self.graph_seeds]
        promoted = {}
        for s in seeds:
            inherit = self.parent_weight * own[s]
            nbrs = sorted(self.out_edges.get(s, []), key=lambda x: (-(own.get(x, 0.0) + inherit), x))
            for nb in nbrs[:self.graph_neighbours]:
                score = own.get(nb, 0.0) + inherit
                if score > blended.get(nb, 0.0):
                    blended[nb] = score
                    promoted[nb] = {'seed': s, 'own': own.get(nb, 0.0), 'score': score}
        ranked = sorted(blended, key=lambda x: (-blended[x], x))[:TOPN]
        self.last_hop = {'seeds': seeds, 'promoted': promoted,
                         'zero_overlap_admitted': [n for n in ranked if n in promoted and promoted[n]['own'] == 0.0]}
        return ranked, own

    def ask(self, question):
        """Rank, resolve lineage, extract one verbatim sentence, or abstain -> the adapter contract dict."""
        ranked, own = self._rank(question)
        is_past = bool(set(WORD_RX.findall(question.lower())) & PAST_CUES)
        answer_pool = ranked
        if not is_past:
            resolved, seen = [], set()
            for nid in ranked:
                status, sup_by = self.meta_map.get(nid, ('', ''))
                if status == 'superseded' and sup_by in self.raw and sup_by not in seen:
                    seen.add(sup_by)
                    resolved.append(sup_by)
                if nid not in seen:
                    seen.add(nid)
                    resolved.append(nid)
            ranked = resolved[:TOPN]
            answer_pool = [n for n in ranked
                           if not (self.meta_map.get(n, ('', ''))[0] == 'superseded'
                                   and self.meta_map.get(n, ('', ''))[1] in self.raw)]

        top = float(own.get(ranked[0], 0.0)) if ranked else 0.0
        nid, sent, _ = best_sentence(question, answer_pool, self.raw.get)
        if self._has_unknown_entity(question) or not sent:
            return {'retrieved': ranked, 'answer': None, 'citations': [], 'top_score': round(top, 4)}
        return {
            'retrieved': ranked,
            'answer': sent,
            'citations': [{'note': nid, 'quote': sent}],
            'top_score': round(top, 4),
        }


def make(**kwargs):
    """Factory used by bench/run.py; kwargs come from the SYSTEMS entry."""
    return Adapter(**kwargs)
