# -*- coding: utf-8 -*-
"""tangleclaw-hybrid — path scoring: anchor sentence -> licensed link -> target sentence, gated by a reader.

Three open-weights models, no LLM, no API key.
Nothing here reads a note's `type:`, its id prefix, or any word list taken from a vault.

1. Retrieve. e5 cosine per note (best chunk), z-scored per question. Each of the K best notes passes
   its score on along its links: z(note) + beta * z(relevance of the link sentence) - delta, capped
   just below the source. When a question names a note, all of its sentences score high, and without
   the cap its links would push the note itself out of the top results.
2. Resolve lineage. `superseded_by` sends a present-tense question to the live replacement.
3. Bind the subject. When the question names something the vault knows, a path must start at a note
   that mentions it, and a hop must leave from the subject's own note or from a sentence naming it.
   A full or possessive proper name found nowhere in the vault means: abstain.
4. Assemble paths. A single is one sentence. A hop is (best other sentence of the note, link
   sentence, sentence of the linked note), and exists only when the reader, limited to the link
   sentence, picks the link's own text as its best span (the license).
5. Select and gate. A cross-encoder ranks the paths. A SQuAD 2.0 reader sees the whole path but may
   answer only from its last sentence, and must prefer that span to "no answer". A hop that merely
   names the linked note again is dropped, and an accepted hop replaces the single it starts from.
   When the named thing is itself the subject of the question ("What is Dune meant to solve?"), a hop
   counts only if the linked sentence or its note's title names that thing: a neighbour's own fact is no answer.
   The margin a path needs grows with how far its relevance lies below the best path (gap_weight).
   A question that names nothing is also held to an absolute relevance (topic_weight, topic_center),
   and its singles are read twice, with and without the note title in front; the two margins are averaged.
6. Contrast (optional, off by default). When the two best accepted paths disagree and score about the
   same, the reader sees both at once and decides.
7. Quote. The answer is the sentence holding the span, word for word. A hop also cites its link sentence.
   When a question names nothing and the reader picks the note title ("Which exhibit shows a bird?"),
   the answer is that title, cited with the line it stands in and the sentence that states the fact.
"""
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_core import MIN_QUOTE, normalize  # noqa: E402

E5 = 'intfloat/multilingual-e5-base'
MMARCO = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'
GTE = 'Alibaba-NLP/gte-reranker-modernbert-base'
MINILM_QA = 'deepset/minilm-uncased-squad2'
ROBERTA_QA = 'deepset/roberta-base-squad2'
DEBERTA_QA = 'deepset/deberta-v3-base-squad2'
# Pinned Hugging Face revision, parameters, weights in MB and license. The row uses E5, GTE and DEBERTA_QA;
# the others can be chosen with selector_model and gate_model.
MODELS = {
    E5: ('d128750597153bb5987e10b1c3493a34e5a4502a', '278M', 1112, 'MIT'),
    MMARCO: ('1427fd652930e4ba29e8149678df786c240d8825', '118M', 471, 'Apache-2.0'),
    GTE: ('f7481e6055501a30fb19d090657df9ec1f79ab2c', '150M', 598, 'Apache-2.0'),
    MINILM_QA: ('934656cdda79824eabf503ed56e15c01ddbdbe3f', '33M', 133, 'CC-BY-4.0'),
    ROBERTA_QA: ('adc3b06f79f797d1c575d5479d6f5efe54a9e3b4', '124M', 496, 'CC-BY-4.0'),
    DEBERTA_QA: ('eea39c60cc305c2e4a9504f5ff117294bebb42db', '184M', 735, 'CC-BY-4.0'),
}
SYSTEMS = {'tangleclaw-hybrid': {}}

TOPN = 20             # notes returned as `retrieved`
SEEDS = 8             # K: notes that pass their score along their links
POOL = 4              # P: notes that paths start from
READ_TOP = 4          # M: single paths, and as many hop paths, the reader looks at
HOP_STEP = 0.01       # a linked note ranks at least this far below the note linking to it
HOP_SENTENCES = 3     # m: sentences of a linked note that become paths
MAX_SENTENCES = 256   # sentences of the seed notes scored per question
OVERLAP = 0.5         # token Jaccard at which a span counts as naming a link
MAX_ANSWER = 200      # characters
MAX_SPAN = 30         # tokens in one answer span
MAX_TOKENS = 512
STRIDE = 128
UNREADABLE = 1e4      # "no answer" score of a text without a single readable token
DECIMALS = 4          # scores are rounded before every comparison, then ties break on a stable key
PAST_CUES = {'originally', 'original', 'earlier', 'initial', 'initially', 'previous', 'previously'}
# General English function words. They are never part of a name, even with a capital letter.
QWORDS = set('''a about after an and are at before by can could did do does during for from had has have how i in
is of on should the to under was were what when where which who whom whose why will with would'''.split())

# The QWORDS that can stand right before the grammatical subject of an English question.
AUXILIARIES = 'are can could did do does had has have is should was were will would'.split()

FM_RX = re.compile(r'^---\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)', re.S)
LINK_RX = re.compile(r'\[\[([^\]\|]+)(?:\|[^\]]+)?\]\]')
CAP_RX = re.compile(r"\b[A-Z][\w'’-]*(?:\s+[A-Z][\w'’-]*)*")
BULLET_RX = re.compile(r'^(?:[-*+]|\d+[.)])\s+')
NAME_RX = re.compile(r'[^\W\d_]{2,}')
SPLIT_RX = re.compile(r'(?<=[.!?])\s+(?=[^\W\d_a-z]|\[|\d|["“(])')
# Common English abbreviations and initials that end in a period without ending the sentence.
ABBREV_RX = re.compile(r'\b(?:[A-Z]|Dr|Mr|Mrs|Ms|Prof|Rev|Capt|Col|Gen|Lt|Sgt|St|Sr|Jr|No|Fig|Vol|Inc|Ltd|v|vs|cf|ca|'
                       r'approx|e\.g|i\.e)\.$')


def frontmatter(raw):
    """Top-of-file YAML `key: value` lines as a dict with lowercase keys. Nested YAML is ignored."""
    m = FM_RX.match(raw)
    out = {}
    for line in (m.group(1).splitlines() if m else []):
        if ':' in line and not line[:1].isspace():
            k, v = line.split(':', 1)
            out[k.strip().lower()] = v.strip().strip('"\'')
    return out


def links_in(text):
    """[(lowercase note id, shown text)] of the [[wikilinks]] in `text`. Folder, heading and `.md` are dropped."""
    out = []
    for m in LINK_RX.finditer(text):
        t = re.split(r'[#^]', m.group(1))[0].strip().replace('\\', '/').rsplit('/', 1)[-1].lower()
        t = t[:-3] if t.endswith('.md') else t
        if t and (t, normalize(m.group(0))) not in out:
            out.append((t, normalize(m.group(0))))
    return out


def blocks(raw):
    """Paragraphs, list items and table rows of a note body. Hard-wrapped lines are joined."""
    m = FM_RX.match(raw)
    out, cur, fenced = [], [], False

    def flush():
        """Close the paragraph being collected."""
        if cur:
            out.append(' '.join(cur))
            cur.clear()

    for line in (raw[m.end():] if m else raw).splitlines():
        s = line.strip()
        if s.startswith('```'):
            flush()
            fenced = not fenced
        elif fenced:
            continue
        elif not s or s.startswith('#'):
            flush()
        elif BULLET_RX.match(s):
            flush()
            cur.append(BULLET_RX.sub('', s, count=1))
        elif s[0] in '|>':
            flush()
            out.append(s)
        else:
            cur.append(s)
    flush()
    return out


def sentences(raw):
    """-> [(sentence, [(linked note id, shown text)])]. Each sentence is normalized, so quoting it is verbatim."""
    out = []
    for block in blocks(raw):
        part = ''
        for piece in SPLIT_RX.split(block):
            part = (part + ' ' + piece) if part else piece
            if ABBREV_RX.search(part):
                continue                       # "Dr." or an initial does not end a sentence
            out.append((normalize(part), links_in(part)))
            part = ''
        if part:
            out.append((normalize(part), links_in(part)))
    # normalize() resolves well-formed links; a sentence with broken [[markup]] left in it is never quoted.
    return [(s, ls) for s, ls in out if s and '[[' not in s and ']]' not in s]


def title_quote(raw, title, sents):
    """The text to cite for a note's title: its `title:` line, a heading, or a sentence holding it; else None.

    A quote below the bench's MIN_QUOTE earns no credit, so the first long enough one wins, then the longest.
    """
    m = FM_RX.match(raw)
    lines = [x for x in (m.group(1).splitlines() if m else []) if x.lower().startswith('title:')]
    lines += [x for x in (raw[m.end():] if m else raw).splitlines() if x.startswith('#')]
    found = [q for q in [normalize(x) for x in lines] + list(sents) if title and title in q]
    return next((q for q in found if len(q) >= MIN_QUOTE), max(found, key=len, default=None))


def clip(sentence, start=0, end=0, limit=MAX_ANSWER):
    """The sentence, or for a long one a window of at most `limit` characters around [start, end)."""
    if len(sentence) <= limit:
        return sentence
    lo = max(0, min(start - (limit - (end - start)) // 2, len(sentence) - limit))
    hi = lo + limit
    if lo and not sentence[lo - 1].isspace():
        lo = min(sentence.find(' ', lo) + 1 or lo, start)
    if hi < len(sentence) and not sentence[hi].isspace():
        hi = max(sentence.rfind(' ', lo, hi), min(end, hi))
    return sentence[lo:hi].strip()


def pick_device(name):
    """The named device. 'auto' -> $BAKEOFF_DEVICE if set, else cuda, mps or cpu, in that order."""
    name = name or 'auto'
    if name == 'auto':
        name = os.environ.get('BAKEOFF_DEVICE') or 'auto'
    if name != 'auto':
        return name
    import torch
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def revision_of(model):
    """Pinned revision of a known model, or None for a model the caller supplies."""
    return MODELS.get(model, (None,))[0]


def load_model(auto_class, model, device):
    """A pinned model in float32 on `device`, ready for inference and never passed to torch.compile."""
    from transformers import AutoConfig
    rev = revision_of(model)
    config = AutoConfig.from_pretrained(model, revision=rev)
    if hasattr(config, 'reference_compile'):
        config.reference_compile = False       # ModernBERT compiles itself otherwise, which needs a C compiler
    return auto_class.from_pretrained(model, revision=rev, config=config).float().to(device).eval()


class PairScorer:
    """Cross-encoder relevance: raw logit of (question, text), float32."""

    def __init__(self, model, device):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision_of(model))
        self.net = load_model(AutoModelForSequenceClassification, model, device)
        self.device, self.truncated = device, 0

    def __call__(self, question, texts, batch=64):
        """-> one float per text, higher is more relevant."""
        import torch
        order = sorted(range(len(texts)), key=lambda i: (len(texts[i]), i))
        out = [0.0] * len(texts)
        for b in range(0, len(order), batch):
            idx = order[b:b + batch]
            enc = self.tok([question] * len(idx), [texts[i] for i in idx], padding=True,
                           truncation='only_second', max_length=MAX_TOKENS, return_tensors='pt')
            self.truncated += int((enc['attention_mask'].sum(1) >= MAX_TOKENS).sum())
            with torch.no_grad():
                logits = self.net(**{k: v.to(self.device) for k, v in enc.items()}).logits
            for i, v in zip(idx, logits[:, 0].float().cpu().tolist()):
                out[i] = v
        return out


class SpanReader:
    """SQuAD 2.0 reader: best answer span against the model's own "no answer" score, float32.

    Text longer than the model's window is read in overlapping windows, and the window with the
    largest margin wins."""

    def __init__(self, model, device):
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision_of(model), use_fast=True)
        self.net = load_model(AutoModelForQuestionAnswering, model, device)
        self.device, self.windowed = device, 0

    def __call__(self, question, texts, quotable, batch=16):
        """-> one {'span', 'null', 'start', 'end'} per text; start and end are character offsets.

        `quotable` lists, per text, the (start, end) ranges an answer may come from. A title added in
        front of a sentence helps the reader but is not in the quote, so it cannot be the answer."""
        import torch
        enc = self.tok([question] * len(texts), list(texts), padding=True, truncation='only_second',
                       max_length=min(MAX_TOKENS, 384), stride=STRIDE, return_overflowing_tokens=True,
                       return_offsets_mapping=True, return_tensors='pt')
        owner = enc.pop('overflow_to_sample_mapping').tolist()
        offsets = enc.pop('offset_mapping').tolist()
        self.windowed += len(owner) - len(texts)
        best = [None] * len(texts)
        for b in range(0, len(owner), batch):
            with torch.no_grad():
                o = self.net(**{k: v[b:b + batch].to(self.device) for k, v in enc.items()})
            starts, ends = o.start_logits.float().cpu(), o.end_logits.float().cpu()
            for r in range(starts.shape[0]):
                w = b + r
                keep = [i for i, s in enumerate(enc.sequence_ids(w)) if s == 1]
                if not keep:
                    continue
                lo, hi = keep[0], keep[-1] + 1
                m = starts[r, lo:hi, None] + ends[r, None, lo:hi]
                ok = torch.ones_like(m, dtype=torch.bool).triu() & ~torch.ones_like(m, dtype=torch.bool).triu(MAX_SPAN)
                part = torch.tensor([next((n for n, (a, z) in enumerate(quotable[owner[w]]) if a < e and s < z), -1)
                                     for s, e in offsets[w][lo:hi]])
                ok &= (part[:, None] == part[None, :]) & (part[:, None] >= 0)      # inside one quotable part
                if not ok.any():
                    continue
                m = m.masked_fill(~ok, float('-inf'))
                i, j = divmod(int(m.argmax()), hi - lo)
                cand = {'span': float(m[i, j]), 'null': float(starts[r, 0] + ends[r, 0]),
                        'start': offsets[w][lo + i][0], 'end': offsets[w][lo + j][1]}
                old = best[owner[w]]
                if old is None or cand['span'] - cand['null'] > old['span'] - old['null']:
                    best[owner[w]] = cand
        return [x or {'span': 0.0, 'null': UNREADABLE, 'start': 0, 'end': 0} for x in best]


def tokens(text):
    """Lowercase word set of `text`."""
    return set(re.findall(r'\w+', text.lower()))


def names_it(span, names):
    """True when `span` is (nearly) one of `names`: token Jaccard of at least OVERLAP."""
    a = tokens(span)
    return any(a and len(a & b) / len(a | b) >= OVERLAP for b in map(tokens, names) if b)


def plain(text):
    """Lowercase, straight apostrophes, no possessive endings, single spaces: the form names are compared in."""
    return ' '.join(re.sub(r"'s(?!\w)", '', text.replace('’', "'").lower()).split())


def has_phrase(phrase, text):
    """Whole-word search; both arguments are lowercase."""
    return re.search(r'(?<!\w)' + re.escape(phrase) + r'(?!\w)', text) is not None


class Adapter:
    """See the module docstring. Every setting is a keyword argument and is echoed by info()."""

    def __init__(self, selector_model=GTE, gate_model=DEBERTA_QA, device='auto', tau=0.0, beta=0.8, delta=0.8,
                 hop_cap=True, hop_scorer='ce', license='span', subject_bind=True,
                 hop_bind=True, contrast=False, contrast_gap=0.5, degenerate='target',
                 alias_guard=False, theta_a=5.0, theta_c=1.0, lineage=True,
                 gap_weight=20.0, topic_weight=5.0, topic_center=1.6, title_read=True, direct_bind=True):
        for value, allowed in ((hop_scorer, ('ce', 'dense-e5')), (degenerate, ('target', 'any-link')),
                               (license, ('margin', 'span', 'off'))):
            if value not in allowed:
                raise ValueError('%r is not one of %s' % (value, ', '.join(allowed)))
        self.selector_model, self.gate_model, self.device = selector_model, gate_model, device
        self.tau = float(tau)                        # a path needs a margin above this
        self.beta, self.delta = float(beta), float(delta)
        self.hop_cap = bool(hop_cap)                 # keep a linked note below the note linking to it
        self.hop_scorer = hop_scorer                 # what rates link sentences during retrieval
        # When a link may be followed. 'span': the reader's best span names it. 'margin': that span also beats
        # "no answer". 'off': always.
        self.license = license
        self.subject_bind = bool(subject_bind)
        self.hop_bind = bool(hop_bind)               # with a bound subject, a hop must leave from that subject
        self.direct_bind = bool(direct_bind)         # a question about the subject itself takes no linked fact
        self.contrast, self.contrast_gap = bool(contrast), float(contrast_gap)   # gap in z units
        self.degenerate = degenerate                 # 'any-link' also drops answers that are links themselves
        self.alias_guard = bool(alias_guard)
        self.theta_a, self.theta_c = float(theta_a), float(theta_c)              # used only by alias_guard
        self.lineage = bool(lineage)
        # Reader margin a path must have in hand per unit of cross-encoder relevance: below the best path, and
        # (only when the question names nothing) below topic_center. Raw cross-encoder units, fitted for GTE.
        self.gap_weight, self.topic_weight = float(gap_weight), float(topic_weight)
        self.topic_center, self.title_read = float(topic_center), bool(title_read)
        self.device_used = None
        self.selector = self.reader = self.encoder = None

    # ------------------------------------------------------------------ models
    def _load_models(self):
        """Load the three models once. Tests replace this method with fakes."""
        from sentence_transformers import SentenceTransformer
        dev = pick_device(self.device)
        enc = SentenceTransformer(E5, device=dev, revision=revision_of(E5)).float()
        self.encoder = lambda texts: enc.encode(texts, normalize_embeddings=True, convert_to_numpy=True, batch_size=32)
        self.device_used = str(enc.device)
        self.selector = PairScorer(self.selector_model, dev)
        self.reader = SpanReader(self.gate_model, dev)

    def info(self):
        """Leaderboard metadata: every model, revision, license, word list and threshold of this row."""
        def card(m):
            """One model's provenance."""
            rev, params, size, lic = MODELS.get(m, ('unpinned', 'unknown', None, 'unknown'))
            return {'name': m, 'revision': rev, 'parameters': params, 'size_mb': size, 'license': lic}
        return {
            'version': 'reference',
            'url': 'https://github.com/Jason-Vaughan/sqlite-graph-memory',
            'models': [card(m) for m in (E5, self.selector_model, self.gate_model)],
            'config': {
                'embedder': card(E5), 'selector': card(self.selector_model), 'gate': card(self.gate_model),
                'attribution': 'SQuAD 2.0 reader %s by deepset, CC-BY-4.0, https://huggingface.co/%s'
                               % (self.gate_model, self.gate_model),
                'device': self.device_used or self.device, 'dtype': 'float32',
                'retrieval': 'max(z, max over linking seeds of z(seed) + beta * z(link sentence) - delta)',
                'seed_notes': SEEDS, 'beta': self.beta, 'delta': self.delta, 'hop_cap': self.hop_cap,
                'hop_scorer': self.hop_scorer,
                'lineage': 'superseded notes resolve to their live superseded_by target unless a past-time cue is '
                           'present' if self.lineage else None,
                'past_cues': sorted(PAST_CUES) if self.lineage else None,
                'license': self.license, 'subject_bind': self.subject_bind,
                'hop_bind': self.subject_bind and self.hop_bind,
                'direct_bind': self.subject_bind and self.hop_bind and self.direct_bind,
                'auxiliaries': AUXILIARIES if self.subject_bind and self.hop_bind and self.direct_bind else None,
                'gap_weight': self.gap_weight, 'topic_weight': self.topic_weight,
                'topic_center': self.topic_center if self.topic_weight else None, 'title_read': self.title_read,
                'function_words': sorted(QWORDS) if self.subject_bind else None,
                'path_notes': POOL, 'hop_sentences': HOP_SENTENCES, 'read_top': READ_TOP,
                'max_sentences': MAX_SENTENCES, 'name_overlap_jaccard': OVERLAP, 'tau': self.tau,
                'degenerate': self.degenerate, 'contrast': self.contrast,
                'contrast_gap': self.contrast_gap if self.contrast else None,
                'alias_guard': [self.theta_a, self.theta_c] if self.alias_guard else None,
                'title_prefix': 'a sentence that shares no word with its note title is scored with the title in front',
                'max_answer_chars': MAX_ANSWER, 'max_span_tokens': MAX_SPAN, 'max_tokens': MAX_TOKENS,
                'stride': STRIDE, 'score_decimals': DECIMALS,
                'answer': 'one verbatim sentence, a hop also cites the link sentence; or, when the question names '
                          'nothing, the note title, cited with its line and the supporting sentence',
            },
        }

    # ------------------------------------------------------------------ index
    def setup(self, vault_dir, work_dir):
        """Read every note, split it into sentences, resolve links and lineage, embed the chunks."""
        from sqlite_graph_memory import index_notes as ix
        raws = {p.stem.lower(): p.read_text(encoding='utf-8') for p in sorted(Path(vault_dir).glob('*.md'))}
        self.ids = sorted(raws)
        self.title, self.sents, self.next, self.low, self.title_line = {}, {}, {}, {}, {}
        texts, self.owner = [], []
        for n, nid in enumerate(self.ids):
            raw, fm = raws[nid], frontmatter(raws[nid])
            self.title[nid] = normalize(fm.get('title') or nid)
            if self.lineage and fm.get('status', '').lower() == 'superseded':
                target = [t for t, _ in links_in(fm.get('superseded_by', '')) if t in raws and t != nid]
                if target:
                    self.next[nid] = target[0]
            self.sents[nid] = [(s, [x for x in ls if x[0] in raws and x[0] != nid]) for s, ls in sentences(raw)]
            self.title_line[nid] = title_quote(raw, self.title[nid], [s for s, _ in self.sents[nid]])
            m = FM_RX.match(raw)
            body = raw[m.end():] if m else raw
            self.low[nid] = plain(self.title[nid] + ' . ' + normalize(body))
            chunks = list(ix.chunks_of(body)) or [self.title[nid]]
            texts += ['passage: ' + c for c in chunks]
            self.owner += [n] * len(chunks)
        self.names = {nid: {self.title[nid]} for nid in self.ids}
        for nid in self.ids:
            for _, ls in self.sents[nid]:
                for t, shown in ls:
                    self.names[t].add(shown)
        self.name_blob = plain(' . '.join(sorted(x for ns in self.names.values() for x in ns)))
        if self.encoder is None:
            self._load_models()
        self.vectors = self.encoder(texts) if texts else None

    def teardown(self):
        """Drop the index and the models."""
        self.encoder = self.selector = self.reader = self.vectors = None

    def _live(self, nid):
        """Follow superseded_by to the newest note. A cycle returns the note itself."""
        seen, cur = {nid}, nid
        while cur in self.next:
            cur = self.next[cur]
            if cur in seen:
                return nid
            seen.add(cur)
        return cur

    # ------------------------------------------------------------------ subject
    def _subjects(self, question):
        """-> (names in the question that the vault knows, True when it asks about an unknown name).

        A run of capitalized words is a name. One word is known only when a note title or link shows it,
        so a common word such as a product name in passing binds nothing. A longer name is known when any
        note contains it, or a part of it of two or more words. Titles of two or more words are also
        found in lowercase questions. An unknown name counts only when it has two or more words or is
        possessive: a single unknown capitalized word is too weak a reason to refuse."""
        known, unknown, q = [], False, question.replace('’', "'")
        for m in CAP_RX.finditer(q):
            words = m.group(0).split()
            while words and words[0].lower() in QWORDS:
                words = words[1:]
            while words and words[-1].lower() in QWORDS:
                words = words[:-1]
            if not words:
                continue
            owned = words[-1].endswith("'s")
            name = plain(' '.join(words))
            words = name.split()
            if len(words) == 1:
                if has_phrase(name, self.name_blob):
                    known.append(name)
                elif owned and not any(has_phrase(name, t) for t in self.low.values()):
                    unknown = True
                continue
            parts = [' '.join(words[i:i + n]) for n in range(len(words), 1, -1) for i in range(len(words) - n + 1)]
            found = next((p for p in parts if any(has_phrase(p, t) for t in self.low.values())), None)
            if found:
                known.append(found)
            else:
                unknown = True
        low = plain(q)
        for nid in self.ids:
            t = plain(self.title[nid])
            if len(t.split()) > 1 and has_phrase(t, low) and not any(has_phrase(t, k) for k in known):
                known.append(t)
        return sorted(set(known)), unknown

    def _mentions(self, nid, name):
        """Does the note name `name` in its title or text, or link to the note with that title?"""
        return has_phrase(name, self.low[nid]) or any(
            plain(self.title[t]) == name for _, ls in self.sents[nid] for t, _ in ls)

    @staticmethod
    def _asked_directly(question, known):
        """The bound names that are the grammatical subject of the question ("What is Dune meant to solve?").

        Such a name follows an auxiliary verb. In "Where is the owner of Dune?" or "Where is Dune's owner?"
        the subject is something else, which a link may lead to. Of nested names only the longest counts."""
        low = ' '.join(question.replace('’', "'").lower().split())
        longest = [k for k in known if not any(k != other and has_phrase(k, other) for other in known)]
        return [k for k in longest if re.search(
            r"(?<!\w)(?:%s) (?:the )?%s(?![\w'])" % ('|'.join(AUXILIARIES), "(?:'s)? ".join(map(re.escape, k.split()))),
            low)]

    # ------------------------------------------------------------------ retrieval
    def _text(self, nid, sentence):
        """The sentence, with the note title in front when the two share no word ("She carries salt.")."""
        title = self.title[nid]
        shared = set(NAME_RX.findall(title.lower())) & set(NAME_RX.findall(sentence.lower()))
        return sentence if shared else '%s: %s' % (title, sentence)

    def _relevance(self, question, texts, memo):
        """Cross-encoder score of every text, rounded; each distinct text is scored once per question."""
        todo = [t for t in dict.fromkeys(texts) if t not in memo]
        if todo:
            memo.update((t, round(float(v), DECIMALS)) for t, v in zip(todo, self.selector(question, todo)))
        return [memo[t] for t in texts]

    def _target(self, nid, past):
        """The note a link leads to: the live version unless the question is about the past."""
        return nid if past else self._live(nid)

    def _retrieve(self, question, qvec, past, memo):
        """-> (all note ids, best first; (mean, sd) of the sentence scores used as this question's scale)."""
        import numpy as np
        own = np.full(len(self.ids), -np.inf)
        np.maximum.at(own, np.asarray(self.owner), self.vectors @ qvec)
        z = (own - own.mean()) / (own.std() + 1e-9)
        score = {nid: round(float(v), DECIMALS) for nid, v in zip(self.ids, z)}
        order = sorted(self.ids, key=lambda k: (-score[k], k))
        seeds = list(dict.fromkeys(self._target(n, past) for n in order))[:SEEDS]
        rows = [(n, s, ls, self._text(n, s)) for n in seeds for s, ls in self.sents[n]][:MAX_SENTENCES]
        texts = [r[3] for r in rows]
        rated = np.asarray(self._relevance(question, texts, memo) if self.hop_scorer == 'ce' or not texts
                           else self.encoder(['passage: ' + t for t in texts]) @ qvec, dtype='float64')
        mean, sd = (float(rated.mean()), float(rated.std()) + 1e-9) if texts else (0.0, 1.0)
        out = dict(score)
        for (n, _, ls, _), v in zip(rows, rated):
            for t, _ in ls:
                b = self._target(t, past)
                if b != n:
                    gain = self.beta * (float(v) - mean) / sd - self.delta
                    gain = min(gain, -HOP_STEP) if self.hop_cap else gain
                    out[b] = max(out[b], round(score[n] + gain, DECIMALS))
        self.last_scores = out
        order = sorted(self.ids, key=lambda k: (-out[k], k))
        return list(dict.fromkeys(x for n in order for x in (self._target(n, past), n))), (mean, sd)

    # ------------------------------------------------------------------ paths
    def _read(self, question, contexts):
        """Reader output for [(text, [(start, end) it may answer from])], with rounded scores and the span text."""
        out = []
        for (text, _), r in zip(contexts, self.reader(question, [c for c, _ in contexts], [w for _, w in contexts])
                                if contexts else []):
            out.append(dict(r, span=round(r['span'], DECIMALS), null=round(r['null'], DECIMALS),
                            margin=round(r['span'] - r['null'], DECIMALS), said=text[r['start']:r['end']]))
        return out

    @staticmethod
    def _join(*pieces):
        """Join (text, sentence) pieces with newlines -> (context, offset of the last sentence)."""
        text = '\n'.join(t for t, _ in pieces)
        return text, len(text) - len(pieces[-1][1])

    def _leaves_from(self, nid, sentence, links, known):
        """May a hop start here? Yes when nothing is bound, in the bound subject's own note, or when the
        link sentence names the subject. Any other link belongs to something else in the note."""
        if not known or not self.hop_bind:
            return True
        title, low = plain(self.title[nid]), plain(sentence)
        linked = {plain(self.title[t]) for t, _ in links}
        return any(has_phrase(k, title) or has_phrase(k, low) or k in linked for k in known)

    def _paths(self, question, notes, past, memo, known=()):
        """-> (single paths, hop paths, [licensed links]). Notes are the ones a path may start from."""
        singles, tries = [], []
        for nid in notes:
            rows = [(s, ls, self._text(nid, s)) for s, ls in self.sents[nid]]
            rel = self._relevance(question, [t for _, _, t in rows], memo)
            for (s, ls, t), r in zip(rows, rel):
                singles.append({'note': nid, 'sentence': s, 'text': t, 'at': len(t) - len(s), 'r': r, 'via': None})
                others = [(-r2, t2, s2) for (s2, _, t2), r2 in zip(rows, rel) if s2 != s]
                best = min(others) if others else None
                lead = [(best[1], best[2])] if best and self._z(-best[0]) > 0 else []
                if self._leaves_from(nid, s, ls, known):
                    tries += [(nid, s, t, lead, target, shown) for target, shown in ls]
        contexts = [self._join(*(lead + [(t, s)])) for _, s, t, lead, _, _ in tries]
        asked = list(dict.fromkeys((c, (at, len(c))) for c, at in contexts))
        reads = dict(zip(asked, self._read(question, [(c, [w]) for c, w in asked])))
        hops, licensed = [], []
        for (nid, s, t, lead, target, shown), (c, at) in zip(tries, contexts):
            lic = reads[(c, (at, len(c)))]
            b = self._target(target, past)
            if b == nid or (self.license != 'off' and not names_it(lic['said'], [shown])) \
                    or (self.license == 'margin' and lic['margin'] <= 0):
                continue
            link = {'note': nid, 'sentence': s, 'to': b, 'shown': shown, 'margin': lic['margin'], 'text': t}
            licensed.append(link)
            rows = [(self._text(b, s2), s2) for s2, _ in self.sents[b]]
            rel = self._relevance(question, [x for x, _ in rows], memo)
            for _, (t2, s2) in sorted(zip([-v for v in rel], rows))[:HOP_SENTENCES]:
                text, off = self._join(*(lead + [(t, s), (t2, s2)]))
                hops.append({'note': b, 'sentence': s2, 'text': text, 'at': off, 'via': link})
        for h, r in zip(hops, self._relevance(question, [h['text'] for h in hops], memo)):
            h['r'] = r
        return singles, hops, licensed

    def _is_about(self, path, name):
        """Does the last sentence of the path, or the title of the note it stands in, name `name`?"""
        return has_phrase(name, plain(self.title[path['note']])) or has_phrase(name, plain(path['sentence']))

    def _z(self, r):
        """A cross-encoder score on this question's own scale."""
        return (r - self.scale[0]) / self.scale[1]

    # ------------------------------------------------------------------ decision
    def _score(self, question, paths, named):
        """Read every path and set `read`, `titled` (the read with the title in front) and `score` on it."""
        for p, got in zip(paths, self._read(question, [(p['text'], [(p['at'], len(p['text']))]) for p in paths])):
            p['read'], p['titled'], p['score'] = got, None, got['margin']
        if self.title_read and not named:
            singles = [p for p in paths if not p['via']]
            texts = ['%s. %s' % (self.title[p['note']], p['sentence']) for p in singles]
            for p, got in zip(singles, self._read(question, [(t, [(0, len(t))]) for t in texts])):
                p['titled'], p['score'] = got, (p['read']['margin'] + got['margin']) / 2
        best = max((p['r'] for p in paths), default=0.0)
        for p in paths:
            p['score'] -= self.gap_weight * (best - p['r'])
            if not named:
                p['score'] += self.topic_weight * (p['r'] - self.topic_center)

    def _title_answer(self, path):
        """The note title when the reader chose it, it can be quoted, and the sentence does not hold it already."""
        nid, got = path['note'], path.get('titled')
        title = self.title[nid]
        if not got or not self.title_line[nid] or len(title) > MAX_ANSWER or not got['said'].strip() \
                or got['end'] > len(title) or has_phrase(plain(title), plain(path['sentence'])):
            return None
        return title

    def _is_degenerate(self, path):
        """A hop whose answer only names the linked note (or, in 'any-link' mode, any link in the sentence)."""
        if path['via'] is None:
            return False
        names = set(self.names[path['note']]) | {path['via']['shown']}
        if self.degenerate == 'any-link':
            names |= {shown for s, ls in self.sents[path['note']] if s == path['sentence'] for _, shown in ls}
        return names_it(path['read']['said'], names)

    def _accepted(self, paths):
        """Paths that pass the gate, best first, without stray or degenerate hops and shadowed singles.

        A hop strays when the question asks about the subject itself and the hop states a fact about something
        else. It is dropped here, after scoring, so the other paths are judged exactly as if it were allowed."""
        ok = [p for p in paths if p['score'] > self.tau and not p.get('strays') and not self._is_degenerate(p)]
        hops = [p['via'] for p in ok if p['via']]
        return [p for p in ok if p['via'] or not any(
            v['note'] == p['note'] and v['sentence'] == p['sentence'] and names_it(p['read']['said'], [v['shown']])
            for v in hops)]

    def _guarded(self, path, licensed):
        """Optional guard: True when the answer names a licensed link whose far side gave no answer."""
        return path['via'] is None and any(
            v['note'] == path['note'] and v['sentence'] == path['sentence']
            and names_it(path['read']['said'], [v['shown']])
            and not (v['margin'] >= self.theta_a and self._z(path['r']) >= self.theta_c) for v in licensed)

    def _contrast(self, question, a, b):
        """Let the reader see two conflicting paths at once -> the winning path, or None.

        The older statement comes first: the note the other one links to, else the lower-ranked path."""
        links = {n: {t for _, ls in self.sents[n] for t, _ in ls} | {self.next.get(n)} for n in (a['note'], b['note'])}
        first, second = (a, b) if a['note'] in links[b['note']] and b['note'] not in links[a['note']] else (b, a)
        text = first['text'] + '\n' + second['text']
        cut = len(first['text']) + 1
        read = self._read(question, [(text, [(first['at'], len(first['text'])), (cut + second['at'], len(text))])])[0]
        if read['margin'] <= self.tau:
            return None
        win, off = (second, cut) if read['end'] > cut else (first, 0)
        return dict(win, read=dict(read, start=read['start'] - off, end=read['end'] - off))

    def _decide(self, question, paths, licensed):
        """-> (winning path or None, was the contrast pass used)."""
        ok = self._accepted(paths)
        if not ok:
            return None, False
        win, used = ok[0], False
        rival = ok[1] if len(ok) > 1 else None
        if rival:
            x, y = tokens(win['read']['said']), tokens(rival['read']['said'])
            rival = None if x <= y or y <= x else rival      # one answer inside the other is no conflict
        if self.contrast and rival and self._z(win['r']) - self._z(rival['r']) <= self.contrast_gap:
            win, used = self._contrast(question, win, rival), True
        if win and self.alias_guard and self._guarded(win, licensed):
            win = None
        return win, used

    def ask(self, question):
        """Retrieve, bind, assemble, gate and quote -> the adapter contract dict plus diagnostic scores."""
        if self.vectors is None:
            return {'retrieved': [], 'answer': None, 'citations': [], 'top_score': 0.0}
        before = (getattr(self.selector, 'truncated', 0), getattr(self.reader, 'windowed', 0))
        past, memo = self.lineage and bool(tokens(question) & PAST_CUES), {}
        qvec = self.encoder(['query: ' + question])[0]
        ranked, self.scale = self._retrieve(question, qvec, past, memo)
        known, unknown = self._subjects(question) if self.subject_bind else ([], False)
        roots = [n for n in ranked if self._target(n, past) == n
                 and (not known or any(self._mentions(n, k) for k in known))][:POOL]
        if self.hop_scorer != 'ce':                 # the scale must be in cross-encoder units from here on
            rel = self._relevance(question, [self._text(n, s) for n in roots for s, _ in self.sents[n]], memo)
            mean = sum(rel) / max(len(rel), 1)
            self.scale = (mean, (sum((v - mean) ** 2 for v in rel) / max(len(rel), 1)) ** 0.5 + 1e-9)
        singles, hops, licensed = ([], [], []) if unknown else self._paths(question, roots, past, memo, known)
        paths = [p for p in singles + hops
                 if all(any(self._mentions(n, k) for n in {p['note'], (p['via'] or p)['note']}) for k in known)]
        paths = sorted(paths, key=lambda p: (-p['r'], p['text']))
        paths = [p for p in paths if not p['via']][:READ_TOP] + [p for p in paths if p['via']][:READ_TOP]
        paths.sort(key=lambda p: (-p['r'], p['text']))
        self._score(question, paths, bool(known))
        asked = self._asked_directly(question, known) if self.hop_bind and self.direct_bind else []
        for p in paths:
            p['strays'] = bool(p['via']) and not all(self._is_about(p, k) for k in asked)
        win, contrasted = self._decide(question, paths, licensed)
        shown = win or (paths[0] if paths else None)
        read = shown['read'] if shown else {}
        out = {
            'retrieved': ranked[:TOPN], 'answer': None, 'citations': [],
            'top_score': self.last_scores[ranked[0]] if ranked else 0.0,
            'scores': {
                'qa_margin': read.get('margin'), 'qa_span': read.get('span'), 'qa_null': read.get('null'),
                'title_margin': shown['titled']['margin'] if shown and shown.get('titled') else None,
                'gate_score': round(shown['score'], DECIMALS) if shown and 'score' in shown else None,
                'relevance': shown['r'] if shown else None,
                'relevance_z': round(self._z(shown['r']), DECIMALS) if shown else None,
                'used_hop': bool(win and win['via']), 'contrast': contrasted, 'licensed_links': len(licensed),
                'license_margin': max([v['margin'] for v in licensed], default=None),
                'unknown_subject': unknown, 'bound_to': known,
                'selector_truncated': getattr(self.selector, 'truncated', 0) - before[0],
                'reader_extra_windows': getattr(self.reader, 'windowed', 0) - before[1],
            },
        }
        if win:
            s, off = win['sentence'], win['at']
            start = min(max(read['start'] - off, 0), len(s))
            out['answer'] = clip(s, start, min(max(read['end'] - off, start), len(s)))
            out['citations'] = [{'note': win['note'], 'quote': s}]
            title = None if win['via'] else self._title_answer(win)
            if title:
                out['answer'] = title
                out['citations'].insert(0, {'note': win['note'], 'quote': self.title_line[win['note']]})
            if win['via']:
                out['citations'].append({'note': win['via']['note'], 'quote': win['via']['sentence']})
        return out


def make(**kwargs):
    """Factory used by bench/run.py; kwargs come from the SYSTEMS entry."""
    return Adapter(**kwargs)
