# -*- coding: utf-8 -*-
"""Offline tests for bench/adapters/tangleclaw_hybrid.py: fake models, hand-written notes, no download.

Three small archives (a ship's log, a recipe box, a legal practice) written for this file.
Nothing here comes from bench/make_vault.py.
"""
import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

np = pytest.importorskip('numpy')
BENCH = Path(__file__).resolve().parents[1] / 'bench'
SOURCE = BENCH / 'adapters' / 'tangleclaw_hybrid.py'


@pytest.fixture(scope='module', autouse=True)
def no_import_leaks():
    """Undo what loading the adapter adds to sys.path and sys.modules, so other test files see neither."""
    path, mods = list(sys.path), set(sys.modules)
    yield
    sys.path[:] = path
    for name in set(sys.modules) - mods:
        if name in ('bench_core', 'tangleclaw_hybrid_under_test'):
            del sys.modules[name]


@pytest.fixture(scope='module')
def ad(no_import_leaks):
    """The adapter module, loaded by path."""
    spec = importlib.util.spec_from_file_location('tangleclaw_hybrid_under_test', SOURCE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def note(title, body, **meta):
    """Markdown for one note."""
    head = ''.join('%s: %s\n' % kv for kv in meta.items())
    return '---\ntitle: "%s"\n%s---\n\n%s\n' % (title, head, body)


SHIPS = {
    'halcyon': note('Schooner Halcyon', 'Halcyon hauls frozen herring north. '
                    'Halcyon is skippered by [[ruth|Ruth Adeyemi]]. Halcyon has a green hull.'),
    'corrie': note('Ketch Corrie', 'Corrie carries mail. Corrie is skippered by [[ivo|Ivo Brandt]].'),
    'ruth': note('Ruth Adeyemi', 'Ruth Adeyemi was raised in Cardiff.'),
    'ivo': note('Ivo Brandt', 'Ivo Brandt left the navy in 2009. Ivo Brandt was raised in Aarhus.'),
}
BERTH = {
    'berth-old': note('Berth order one', 'The harbour office gave the ferry berth 3.', status='superseded',
                      superseded_by='"[[berth-new]]"'),
    'berth-new': note('Berth order two', 'The harbour office moved the ferry to berth 9, replacing '
                      '[[berth-old|the first order]].', status='current'),
}


def words(s):
    """Lowercase word set."""
    return set(re.findall(r'\w+', s.lower()))


def embed(texts):
    """Bag-of-words vectors over a hashed vocabulary, normalized. Deterministic across processes."""
    out = np.zeros((len(texts), 1024), dtype='float32')
    for i, t in enumerate(texts):
        for w in words(t) - {'passage', 'query'}:
            out[i, sum(ord(c) * 31 ** k for k, c in enumerate(w)) % 1024] = 1.0
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def overlap(question, texts):
    """Selector stand-in: number of shared words."""
    return [float(len(words(question) & words(t))) for t in texts]


def says(*needles, margin=5.0):
    """Reader stand-in: the first needle found inside a window it may answer from, else "no answer"."""
    def read(question, texts, windows):
        """One span per text."""
        out = []
        for t, ws in zip(texts, windows):
            spots = [(t.find(n, a, z), n) for n in needles for a, z in ws if t.find(n, a, z) >= 0]
            at, n = spots[0] if spots else (ws[0][0], '')
            out.append({'span': margin if spots else -9.0, 'null': 0.0, 'start': at, 'end': at + len(n)})
        return out
    return read


@pytest.fixture
def build(ad, tmp_path, monkeypatch):
    """Factory: write notes, wire in the fakes, return a ready adapter."""
    def factory(notes, read=None, selector=overlap, **kw):
        """One adapter over `notes`. The relevance weights are in GTE units, so they are off for the fakes."""
        kw = dict({'gap_weight': 0, 'topic_weight': 0}, **kw)
        for old in tmp_path.glob('*.md'):
            old.unlink()
        for nid, text in notes.items():
            (tmp_path / (nid + '.md')).write_bytes(text.encode('utf-8'))

        def fakes(self):
            """Replace every model."""
            self.encoder, self.selector, self.reader = embed, selector, read or says()
        monkeypatch.setattr(ad.Adapter, '_load_models', fakes)
        a = ad.make(**kw)
        a.setup(tmp_path, tmp_path)
        return a
    return factory


def check_quotes(ad, out, notes):
    """Verbatim quotes, answer inside the first, plain text, at most 2 citations."""
    vault = {k: ad.normalize(v) for k, v in notes.items()}
    assert out['answer'] and out['answer'] in out['citations'][0]['quote'] and len(out['answer']) <= 200
    assert 1 <= len(out['citations']) <= 2 and '[[' not in out['answer'] and ']]' not in out['answer']
    assert all(c['quote'] in vault[c['note']] for c in out['citations'])


# ---------------------------------------------------------------- answer or refuse
def test_attribute_present_is_answered(ad, build):
    out = build(SHIPS, says('green hull')).ask('What colour is the hull of Halcyon?')
    assert out['answer'] == 'Halcyon has a green hull.' and out['scores']['bound_to'] == ['halcyon']
    check_quotes(ad, out, SHIPS)


def test_attribute_of_another_entity_is_not_used(build):
    q, read = 'What colour is the hull of Corrie?', says('green hull')
    assert build(SHIPS, read).ask(q)['answer'] is None
    assert build(SHIPS, read, subject_bind=False).ask(q)['answer'] == 'Halcyon has a green hull.'


def test_unrelated_vault_is_refused(build):
    a = build(SHIPS, says('Halcyon', 'Corrie', 'Ruth', 'Ivo'))
    for q in ('Where does Bastian Marchetti live?', "What is Zephyrine's favourite soup?"):
        out = a.ask(q)
        assert out['answer'] is None and out['scores']['unknown_subject'] is True


def test_deleted_fact_with_the_entity_kept_is_refused(build):
    notes = dict(SHIPS, halcyon=SHIPS['halcyon'].replace(' Halcyon has a green hull.', ''))
    notes['corrie'] = notes['corrie'].replace('Corrie carries mail.', 'Corrie carries mail. Corrie has a green hull.')
    assert build(notes, says('green hull')).ask('What colour is the hull of Halcyon?')['answer'] is None


def test_question_without_a_name_binds_nothing_and_leaves_it_to_the_reader(ad, build):
    q = 'Which boat hauls frozen fish north?'
    out = build(SHIPS, says('Halcyon hauls')).ask(q)
    assert out['answer'] == 'Halcyon hauls frozen herring north.' and out['scores']['bound_to'] == []
    assert build(SHIPS, says()).ask('Which boat ran aground?')['answer'] is None


def test_single_unknown_capitalized_word_does_not_refuse(build):
    out = build(SHIPS, says('Halcyon hauls')).ask('Which boat hauls frozen herring instead of Excel sheets?')
    assert out['answer'] and out['scores']['unknown_subject'] is False


def test_subject_names_ignore_word_parts_and_survive_lowercase(build):
    a = build(dict(SHIPS, anne=note('Brig Anne', 'Brig Anne sails east.')))
    assert a._subjects('Where does brig anne sail?') == (['brig anne'], False)
    assert a._subjects("What is Ivo Brandt's rank?") == (['ivo brandt'], False)
    assert a._subjects('Where was Captain Ivo Brandt raised?') == (['ivo brandt'], False)
    assert a._subjects('Where was Ivo Brandtson raised?')[1] is True       # "Brandt" inside "Brandtson" is no match


# ---------------------------------------------------------------- hops
HOP_Q = 'Where was the skipper of Halcyon raised?'


def test_hop_answers_from_the_linked_note_and_cites_the_link(ad, build):
    out = build(SHIPS, says('Cardiff', 'Ruth Adeyemi')).ask(HOP_Q)
    assert out['answer'] == 'Ruth Adeyemi was raised in Cardiff.'
    assert [c['note'] for c in out['citations']] == ['ruth', 'halcyon'] and out['scores']['used_hop'] is True
    check_quotes(ad, out, SHIPS)


def test_accepted_hop_shadows_the_single_it_starts_from(ad, build):
    a = build(SHIPS, says('Cardiff', 'Ruth Adeyemi'))
    a.scale = (0.0, 1.0)
    link = {'note': 'halcyon', 'sentence': 'Halcyon is skippered by Ruth Adeyemi.', 'shown': 'Ruth Adeyemi'}
    single = {'note': 'halcyon', 'sentence': link['sentence'], 'text': 's', 'r': 9.0, 'via': None,
              'score': 9.0, 'read': {'margin': 9.0, 'said': 'Ruth Adeyemi'}}
    hop = {'note': 'ruth', 'sentence': 'x', 'text': 'h', 'r': 1.0, 'via': link,
           'score': 1.0, 'read': {'margin': 1.0, 'said': 'Cardiff'}}
    assert a._accepted([single, hop]) == [hop]
    assert a._accepted([single, dict(hop, score=-1.0)]) == [single]


def test_relation_question_keeps_the_linked_name_as_its_answer(ad, build):
    """The hop only repeats the linked note's name, so it is degenerate and the single stands."""
    out = build(SHIPS, says('Ruth Adeyemi')).ask('Who is the skipper of Halcyon?')
    assert out['answer'] == 'Halcyon is skippered by Ruth Adeyemi.' and out['scores']['used_hop'] is False
    check_quotes(ad, out, SHIPS)


def test_second_hop_answer_may_itself_be_a_link(build):
    notes = {'wren': note('Wren Holt', 'Wren Holt works for the [[night|Night Desk]].'),
             'night': note('Night Desk', 'The Night Desk is headed by [[moss|Moss Okoro]].'),
             'moss': note('Moss Okoro', 'Moss Okoro keeps bees.')}
    q, read = 'Who is the head of the desk Wren Holt works for?', says('Moss Okoro', 'Night Desk')
    assert build(notes, read).ask(q)['answer'] == 'The Night Desk is headed by Moss Okoro.'
    strict = build(notes, read, degenerate='any-link').ask(q)
    assert strict['answer'] != 'The Night Desk is headed by Moss Okoro.'


def test_bound_hop_must_leave_from_the_subject(build):
    """The harbour log mentions Halcyon, but its captain link belongs to another boat."""
    notes = {'halcyon': note('Schooner Halcyon', 'Halcyon hauls herring.'),
             'log': note('Harbour log', 'Halcyon left at noon. The pilot boat is skippered by [[ivo|Ivo Brandt]].'),
             'ivo': SHIPS['ivo']}
    read = says('Aarhus', 'Ivo Brandt')
    assert build(notes, read).ask(HOP_Q)['answer'] != 'Ivo Brandt was raised in Aarhus.'
    assert build(notes, read, hop_bind=False).ask(HOP_Q)['answer'] == 'Ivo Brandt was raised in Aarhus.'
    named = dict(notes, log=note('Harbour log', 'Rain fell. Halcyon is skippered by [[ivo|Ivo Brandt]].'))
    assert build(named, read).ask(HOP_Q)['answer'] == 'Ivo Brandt was raised in Aarhus.'
    free = build(notes, read)
    assert free._leaves_from('log', 'The pilot boat is skippered by Ivo Brandt.', [('ivo', 'Ivo Brandt')], [])
    assert free._leaves_from('halcyon', 'Her skipper is Ivo Brandt.', [('ivo', 'Ivo Brandt')], ['halcyon'])


CLUB = {
    'regatta': note('Autumn Regatta', 'Rowers meet by the bridge. Sources: [[tide-tables|tide tables]]. '
                    'The Autumn Regatta is run by [[vera|Vera Holt]].'),
    'tide-tables': note('Tide tables', 'They solve the problem of guessing when a channel is deep enough.'),
    'vera': note('Vera Holt', 'Vera Holt solves crosswords. Vera Holt lives in Leith.'),
}
CLUB_READ = says('tide tables', 'Vera Holt.', 'the problem of guessing', 'Leith')


def test_question_about_the_subject_itself_takes_no_fact_about_a_linked_thing(ad, build):
    """The fact is missing but a link is there: the linked note's own purpose is not the regatta's purpose."""
    for q in ('What problem is the Autumn Regatta meant to solve?', 'what problem does the autumn regatta solve?'):
        out = build(CLUB, CLUB_READ).ask(q)
        assert all(c['note'] == 'regatta' for c in out['citations'])
        assert out['scores']['bound_to'] and not out['scores']['used_hop']
        assert build(CLUB, CLUB_READ, direct_bind=False).ask(q)['answer'] == \
            'They solve the problem of guessing when a channel is deep enough.'


def test_question_about_something_described_through_the_subject_still_hops(ad, build):
    """A bridge question asks about the linked thing, so the linked note may answer it."""
    for q in ('Where does the person by whom the Autumn Regatta is run live?',
              "Where does the Autumn Regatta's organiser, by whom it is run, live?"):
        out = build(CLUB, CLUB_READ).ask(q)
        assert out['answer'] == 'Vera Holt lives in Leith.' and out['scores']['used_hop']
        check_quotes(ad, out, CLUB)


def test_linked_sentence_that_names_the_subject_may_answer_a_question_about_it(ad, build):
    notes = {'halcyon': note('Schooner Halcyon', 'Halcyon has a [[log|June log]].'),
             'log': note('June log', 'The wind was fair. Halcyon left Oban on 9 June.')}
    out = build(notes, says('June log.', 'on 9 June')).ask('When did Halcyon leave, as the June log has it?')
    assert out['answer'] == 'Halcyon left Oban on 9 June.'
    check_quotes(ad, out, notes)
    hop = {'note': 'log', 'sentence': 'Halcyon left Oban on 9 June.'}
    a = build(notes)
    assert a._is_about(hop, 'halcyon') and a._is_about(hop, 'june log') and not a._is_about(hop, 'corrie')


@pytest.mark.parametrize('question, known, expected', [
    ('What is Halcyon made of?', ['halcyon'], ['halcyon']),
    ('Where did the Halcyon sail?', ['halcyon'], ['halcyon']),
    ("Where is Halcyon's skipper from?", ['halcyon'], []),
    ('Where is Halcyon\u2019s skipper from?', ['halcyon'], []),
    ('Where is the skipper of Halcyon from?', ['halcyon'], []),
    ('Which port does the crew that sails Halcyon like?', ['halcyon'], []),
    ("How is Mira's sourdough baked?", ['mira sourdough'], ['mira sourdough']),
    ("What does the Winter Tour's driver repair?", ['winter', 'winter tour'], []),
    ('What does the Winter Tour cost?', ['winter', 'winter tour'], ['winter tour']),
    ('Who maintains Halcyon?', ['halcyon'], []),
])
def test_grammatical_subject_of_a_question(ad, question, known, expected):
    assert ad.Adapter._asked_directly(question, known) == expected


def test_dropped_hop_still_sets_the_relevance_the_others_are_held_to(build):
    """Dropping a hop must never turn a refusal into an answer, so weaker paths keep their penalty."""
    q, read = 'What problem is the Autumn Regatta meant to solve?', says('tide tables', 'the problem of guessing', 'Rowers')
    for weight, answered in ((0, True), (10, False)):
        out = build(CLUB, read, gap_weight=weight).ask(q)
        assert (out['answer'] is not None) == answered and not out['scores']['used_hop']


def test_no_new_answer_can_come_from_the_direct_question_rule(build):
    """With the rule on, every question the adapter refused before is still refused."""
    for q in ('What problem is the Autumn Regatta meant to solve?', 'Where does Vera Holt live?',
              'What does the Autumn Regatta cost?', 'Who runs the Spring Fair?', 'What solves crosswords?'):
        for weight in (0, 2, 10):
            off = build(CLUB, CLUB_READ, gap_weight=weight, direct_bind=False).ask(q)
            on = build(CLUB, CLUB_READ, gap_weight=weight).ask(q)
            assert on['answer'] is None or off['answer'] is not None


MUSEUM = {
    'kite': note('Paper kite', 'The kite is painted with a heron. It hangs in the east stairwell.'),
    'clock': note('Longcase clock', 'The clock loses four minutes a day. Its case is walnut.'),
}
BIRD_Q = 'which exhibit is painted with a bird?'


def test_nameless_question_is_answered_with_the_title_the_reader_picked(ad, build):
    """The name stands only in the title, so the title is the answer and the fact sentence is cited beside it."""
    a = build(MUSEUM, says('Paper kite', margin=20.0))
    out = a.ask(BIRD_Q)
    assert out['scores']['bound_to'] == [] and out['answer'] == 'Paper kite'
    assert out['citations'] == [{'note': 'kite', 'quote': 'title: "Paper kite"'},
                                {'note': 'kite', 'quote': 'The kite is painted with a heron.'}]
    check_quotes(ad, out, MUSEUM)
    assert build(MUSEUM, says('Paper kite', margin=20.0), title_read=False).ask(BIRD_Q)['answer'] is None


def test_title_is_not_the_answer_when_the_sentence_holds_it_or_the_question_names_something(build):
    """One sentence with both name and fact is enough, and a named question never gets a title for an answer."""
    notes = {'kite': note('Paper kite', 'The Paper kite is painted with a heron.')}
    out = build(notes, says('Paper kite', margin=20.0)).ask(BIRD_Q)
    assert out['answer'] == 'The Paper kite is painted with a heron.' and len(out['citations']) == 1
    named = build(MUSEUM, says('Paper kite', 'heron', margin=20.0)).ask('What is the Paper kite painted with?')
    assert named['scores']['bound_to'] and named['answer'] == 'The kite is painted with a heron.'


def test_both_reads_of_a_nameless_question_count(build):
    """The margins with and without the title are averaged: one weak yes does not outvote a clear no."""
    a = build(MUSEUM, says('Paper kite', margin=5.0))
    out = a.ask(BIRD_Q)
    assert out['answer'] is None and out['scores']['gate_score'] == (5.0 - 9.0) / 2


def test_title_quote_prefers_a_line_long_enough_to_earn_credit(ad):
    """`title:` line, then heading, then a sentence; short lines only when nothing better exists."""
    fact = 'Everyone aboard Corrie survived.'
    assert ad.title_quote('---\ntitle: "Paper kite"\n---\n\nBody.', 'Paper kite', []) == 'title: "Paper kite"'
    assert ad.title_quote('# Village hymnal\n\nBody.', 'Village hymnal', []) == '# Village hymnal'
    assert ad.title_quote('---\ntitle: Corrie\n---\n\n' + fact, 'Corrie', [fact]) == fact
    assert ad.title_quote('---\ntitle: Corrie\n---\n\nShe sank.', 'Corrie', ['She sank.']) == 'title: Corrie'
    assert ad.title_quote('No name here.', 'corrie-file', ['No name here.']) is None


def test_title_known_only_from_the_file_name_is_never_the_answer(build):
    """It cannot be quoted, so the sentence stays the answer."""
    out = build({'kite': 'It is painted with a heron.\n'}, says('kite', 'heron', margin=20.0)).ask(BIRD_Q)
    assert out['answer'] == 'It is painted with a heron.' and len(out['citations']) == 1


def test_gap_weight_refuses_a_path_far_below_the_best_one(build):
    """With the fact deleted, a much less relevant sentence must not win because better ones were rejected."""
    notes = {'halcyon': note('Schooner Halcyon', 'Halcyon was built in a yard of oak. Halcyon left Bergen.')}
    q = 'Which yard was Halcyon built in?'
    assert build(notes, says('Bergen')).ask(q)['answer'] == 'Halcyon left Bergen.'
    assert build(notes, says('Bergen'), gap_weight=5).ask(q)['answer'] is None
    assert build(notes, says('oak'), gap_weight=5).ask(q)['answer'] == 'Halcyon was built in a yard of oak.'


def test_topic_weight_applies_only_to_questions_that_name_nothing(build):
    """An off-topic sentence needs a larger margin when no name ties it to the question."""
    read = says('heron', margin=8.0)
    kw = {'topic_weight': 10, 'topic_center': 99, 'title_read': False}
    assert build(MUSEUM, read, title_read=False).ask(BIRD_Q)['answer'] == 'The kite is painted with a heron.'
    assert build(MUSEUM, read, **kw).ask(BIRD_Q)['answer'] is None
    assert build(MUSEUM, read, **kw).ask('What is the Paper kite painted with?')['answer']


def test_license_modes(build):
    """'margin' needs the reader to prefer the link over "no answer"; 'span' only needs it to pick the link."""
    def doubtful(question, texts, windows):
        """Names the link, but with a negative margin unless Cardiff is in reach."""
        out = says('Cardiff', 'Ruth Adeyemi')(question, texts, windows)
        for t, o in zip(texts, out):
            if t[o['start']:o['end']] == 'Ruth Adeyemi':
                o['span'] = -2.0
        return out
    assert build(SHIPS, doubtful, license='margin').ask(HOP_Q)['answer'] is None
    assert build(SHIPS, doubtful, license='span').ask(HOP_Q)['answer'] == 'Ruth Adeyemi was raised in Cardiff.'
    blind = says('Cardiff')
    assert build(SHIPS, blind, license='span').ask(HOP_Q)['answer'] is None
    assert build(SHIPS, blind, license='off').ask(HOP_Q)['answer'] == 'Ruth Adeyemi was raised in Cardiff.'


def test_reader_may_answer_only_from_the_last_sentence_of_a_path(build):
    seen = {}

    def spy(question, texts, windows):
        """Record the part of each text that may hold the answer."""
        seen.update((t, [t[a:z] for a, z in ws]) for t, ws in zip(texts, windows))
        return says('Cardiff', 'Ruth Adeyemi')(question, texts, windows)
    build(SHIPS, spy).ask('Where was the skipper of the boat Halcyon that hauls frozen herring raised?')
    path = ('Halcyon hauls frozen herring north.\nHalcyon is skippered by Ruth Adeyemi.\n'
            'Ruth Adeyemi was raised in Cardiff.')
    assert seen[path] == ['Ruth Adeyemi was raised in Cardiff.']


def test_alias_guard_refuses_a_link_name_when_the_far_side_is_silent(build):
    q, read = HOP_Q, says('Ruth Adeyemi')
    notes = dict(SHIPS, ruth=note('Ruth Adeyemi', 'Ruth Adeyemi keeps bees.'))
    assert build(notes, read).ask(q)['answer'] == 'Halcyon is skippered by Ruth Adeyemi.'
    assert build(notes, read, alias_guard=True, theta_a=6.0).ask(q)['answer'] is None


# ---------------------------------------------------------------- retrieval
def test_hop_lifts_a_linked_note_but_never_above_its_source(ad, build):
    notes = dict(SHIPS, **{'n%d' % i: note('Log %d' % i, 'Rain fell on day %d.' % i) for i in range(8)})
    q = 'Halcyon is skippered by whom?'
    a = build(notes, beta=5.0, delta=0.5)
    ranked = a.ask(q)['retrieved']
    assert ranked[:2] == ['halcyon', 'ruth'] and len(ranked) == len(set(ranked)) == len(notes)
    assert a.last_scores['ruth'] <= a.last_scores['halcyon'] - ad.HOP_STEP + 1e-6
    flat = build(notes, beta=0.0, delta=99.0)
    flat.ask(q)
    assert flat.last_scores['ruth'] < a.last_scores['ruth']
    assert build(notes, beta=5.0, delta=0.5, hop_cap=False).ask(q)['retrieved'][0] == 'ruth'


def test_dense_hop_scorer_runs(build):
    assert build(SHIPS, says('Cardiff', 'Ruth Adeyemi'), hop_scorer='dense-e5').ask(HOP_Q)['answer']


# ---------------------------------------------------------------- time
def test_present_question_uses_the_live_note_and_a_past_cue_the_old_one(build):
    a = build(BERTH, says('berth 3', 'berth 9'))
    now, then = a.ask('Which berth does the ferry have?'), a.ask(
        'Which berth did the harbour office originally give the ferry?')
    assert now['answer'].startswith('The harbour office moved the ferry to berth 9')
    assert now['retrieved'].index('berth-new') < now['retrieved'].index('berth-old')
    assert then['answer'] == 'The harbour office gave the ferry berth 3.'


@pytest.mark.parametrize('target', ['berth-old', 'nowhere', 'berth-new'])
def test_lineage_survives_self_missing_and_cyclic_targets(ad, build, target):
    notes = dict(BERTH)
    notes['berth-old'] = notes['berth-old'].replace('[[berth-new]]', '[[%s]]' % target)
    notes['berth-new'] = notes['berth-new'].replace('status: current',
                                                    'status: superseded\nsuperseded_by: "[[berth-old]]"')
    check_quotes(ad, build(notes, says('berth')).ask('Which berth does the ferry have?'), notes)


@pytest.mark.parametrize('needle, expected', [('berth 3', 'berth-old'), ('berth 9', 'berth-new')])
def test_conflicting_paths_are_decided_by_reading_both(build, needle, expected):
    """Without lineage both orders are accepted; the joint read, older note first, picks one."""
    joint = []

    def read(question, texts, windows):
        """Each note alone gives its own berth; the two together give `needle`."""
        if len(windows[0]) == 2:
            joint.append(texts[0])
            return says(needle)(question, texts, windows)
        return says('berth 3', 'berth 9')(question, texts, windows)
    q = 'Which berth did the harbour office give the ferry?'
    out = build(BERTH, read, lineage=False, contrast=True, contrast_gap=99).ask(q)
    assert out['scores']['contrast'] is True and out['citations'][0]['note'] == expected
    assert joint[0].index('berth 3') < joint[0].index('berth 9')
    assert build(BERTH, read, lineage=False).ask(q)['scores']['contrast'] is False


def test_conflict_the_reader_cannot_settle_is_refused(build):
    def read(question, texts, windows):
        """No answer once both orders are in view."""
        return says(*([] if len(windows[0]) == 2 else ['berth 3', 'berth 9']))(question, texts, windows)
    a = build(BERTH, read, lineage=False, contrast=True, contrast_gap=99)
    assert a.ask('Which berth did the harbour office give the ferry?')['answer'] is None


# ---------------------------------------------------------------- text, contract, harness
def test_sentences_keep_quotes_whole_and_drop_broken_markup(ad):
    raw = ('---\r\ntitle: x\r\n---\r\n\r\n# Head\r\n\r\nDr. Voss keeps version 4.2.1 here. J. Bly wrote\r\nit down. '
           'See [[a/b.md#c|the log]] now.\r\n\r\n- Émile left.\r\n- Odd [[a|b]c]] here.\r\n- Open [[a|b now.\r\n\r\n'
           '| a | b |\r\n')
    got = ad.sentences(raw)
    assert [s for s, _ in got] == ['Dr. Voss keeps version 4.2.1 here.', 'J. Bly wrote it down.', 'See the log now.',
                                   'Émile left.', '| a | b |']
    assert got[2][1] == [('b', 'the log')] and all(s in ad.normalize(raw) for s, _ in got)


def test_long_sentence_is_clipped_around_the_span(ad, build):
    notes = {'corrie': note('Ketch Corrie', 'Corrie ' + 'rolls and pitches ' * 15 + 'until the bell rings at noon '
                            + 'and rolls again ' * 15 + 'here.')}
    out = build(notes, says('bell rings at noon')).ask('When does the bell ring on Corrie?')
    assert 'bell rings at noon' in out['answer']
    check_quotes(ad, out, notes)


def test_same_answers_in_any_order(build):
    qs = [HOP_Q, 'What colour is the hull of Halcyon?', 'Which boat hauls frozen fish north?',
          'Where was Ivo Brandt raised?']
    read = says('Cardiff', 'Aarhus', 'green hull', 'Halcyon hauls', 'Ruth Adeyemi')
    a, b = build(SHIPS, read), build(SHIPS, read)
    first = {q: a.ask(q) for q in qs}
    assert {q: b.ask(q) for q in reversed(qs)} == first


def test_empty_notes_and_empty_vault_do_not_crash(build):
    assert build({'blank': '', 'corrie': SHIPS['corrie']}, says('mail')).ask('What does Corrie carry?')['answer']
    assert build({'blank': ''}).ask('Anything?')['answer'] is None
    assert build({}).ask('Anything?')['answer'] is None


def test_systems_is_a_literal_dict_of_valid_settings(ad):
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == 'SYSTEMS')
    systems = ast.literal_eval(node.value)
    assert systems == ad.SYSTEMS == {'tangleclaw-hybrid': {}}
    for kw in systems.values():
        a = ad.make(**kw)
        assert {a.selector_model, a.gate_model} <= set(ad.MODELS)
    with pytest.raises(ValueError):
        ad.make(license='maybe')


def test_info_pins_and_credits_every_model(ad):
    info = ad.make().info()
    assert [m['name'] for m in info['models']] == [ad.E5, ad.GTE, ad.DEBERTA_QA]
    assert all(re.fullmatch(r'[0-9a-f]{40}', m['revision']) and m['license'] and m['size_mb'] for m in info['models'])
    cfg = info['config']
    assert 'deepset' in cfg['attribution'] and cfg['tau'] == 0.0 and cfg['function_words'] and cfg['past_cues']


def test_device_honours_the_keyword_then_the_environment(ad, monkeypatch):
    monkeypatch.setenv('BAKEOFF_DEVICE', 'cuda')
    assert ad.pick_device('cpu') == 'cpu' and ad.pick_device('auto') == ad.pick_device(None) == 'cuda'


def test_no_vault_type_or_id_prefix_in_the_source():
    code = re.sub(r'""".*?"""', '', SOURCE.read_text(encoding='utf-8'), flags=re.S)
    for word in ('project', 'tool', 'site', 'team', 'decision', 'person', 'synthetic', 'questions.jsonl', 'make_vault'):
        assert not re.search(r"['\"]%s\b" % re.escape(word), code), word


def test_committed_row_was_made_by_this_adapter_and_is_on_the_board(ad):
    """The result file names this file and holds its present settings; only the device depends on the machine."""
    row = json.loads((BENCH / 'results' / 'tangleclaw-hybrid.json').read_text(encoding='utf-8'))
    want = json.loads(json.dumps(ad.make().info()['config']))
    assert dict(row['system']['config'], device=None) == dict(want, device=None)
    assert row['system']['adapter'] == 'bench/adapters/tangleclaw_hybrid.py' and len(row['per_question']) == 91
    assert '| [tangleclaw-hybrid](' in (BENCH / 'LEADERBOARD.md').read_text(encoding='utf-8')


def test_teardown_releases_models(build):
    a = build(SHIPS)
    a.teardown()
    assert a.encoder is a.selector is a.reader is a.vectors is None
