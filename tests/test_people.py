# -*- coding: utf-8 -*-
"""sgm-who (people.py): dated relations out of notes. All people and companies here are made up."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from sqlite_graph_memory import people  # noqa: E402

MIRA = '''---
type: person
aliases: [Mira S]
works_at:
  - "[[Northwind Kites]] (valid_from 2024-02-01; valid_to 2025-07-01)"
  - "[[Harbor Lamps]] (valid_from 2025-07-01)"
---
# Mira Solen

- advises:: [[Tidepool Radio]] (valid_from 2027-01-01)
- mentors:: [[Oren Vale]]

```
works_at:: [[Example In Code]] (valid_from 2020-01-01)
```
'''


@pytest.fixture
def notes(tmp_path):
    put(tmp_path, 'people/Mira Solen.md', MIRA)
    put(tmp_path, 'companies/Harbor Lamps.md', '---\ntype: company\n---\nled_by:: [[Oren Vale]] (valid_from 2023-05-01)\n')
    put(tmp_path, 'log/standup.md', 'Talked to [[Mira Solen|Mira]] about lamps.\n')
    return tmp_path


def put(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text if isinstance(text, bytes) else text.encode('utf-8'))


def ask(capsys, root, name, *flags):
    """-> (exit code, {'subject relation object': relation}, whole answer, stderr)."""
    code = people.main([str(root), name, '--json', *flags])
    out, err = capsys.readouterr()
    answer = json.loads(out)['answer'] if out else None
    rels = {'%(subject)s %(relation)s %(object)s' % r: r for r in (answer or {}).get('relations', [])}
    return code, rels, answer, err


def states(rels):
    return {k: r['state'] for k, r in rels.items()}


def one(line, when='2026-06-01'):
    """State and relation for one body line."""
    rel = people.relations(line + '\n')[0]
    return people.state(rel, when), rel


def test_relations_are_sorted_by_the_day_asked_for(capsys, notes):
    # Guards the validity rule itself, on both sides of a job change.
    code, rels, answer, _ = ask(capsys, notes, 'mira solen', '--as-of', '2026-06-01')
    assert code == 0 and answer['type'] == 'person'
    assert states(rels) == {'Mira Solen works_at Northwind Kites': 'ended',
                            'Mira Solen works_at Harbor Lamps': 'now',
                            'Mira Solen advises Tidepool Radio': 'later',
                            'Mira Solen mentors Oren Vale': 'unknown'}
    past = states(ask(capsys, notes, 'Mira Solen', '--as-of', '2025-01-01')[1])
    assert past['Mira Solen works_at Northwind Kites'] == 'now'
    assert past['Mira Solen works_at Harbor Lamps'] == 'later'


def test_the_day_of_the_change_belongs_to_the_new_job_only(capsys, notes):
    # BITEMPORAL.md rule 3: valid_from <= D and valid_to > D.
    got = states(ask(capsys, notes, 'Mira Solen', '--as-of', '2025-07-01')[1])
    assert got['Mira Solen works_at Northwind Kites'] == 'ended'
    assert got['Mira Solen works_at Harbor Lamps'] == 'now'


def test_a_company_sees_what_other_notes_say_about_it(capsys, notes):
    _, rels, answer, _ = ask(capsys, notes, 'Harbor Lamps', '--as-of', '2026-06-01')
    assert set(rels) == {'Harbor Lamps led_by Oren Vale', 'Mira Solen works_at Harbor Lamps'}
    assert rels['Mira Solen works_at Harbor Lamps']['source'] == 'people/Mira Solen.md:6'
    assert rels['Harbor Lamps led_by Oren Vale']['source'] == 'companies/Harbor Lamps.md:4'


def test_a_name_without_a_note_is_still_found(capsys, notes):
    code, rels, answer, _ = ask(capsys, notes, 'Oren Vale')
    assert code == 0 and answer['note'] is None and len(rels) == 2


def test_alias_plain_links_and_code(capsys, notes):
    _, rels, answer, _ = ask(capsys, notes, 'Mira S')
    assert answer['note'] == 'people/Mira Solen.md'
    assert answer['linked_from'] == ['log/standup.md']       # a link without a relation is not a relation
    assert not any('Example In Code' in k for k in rels)


def test_missing_and_broken_dates_are_never_called_current():
    # Each of these is a date the reader could silently drop and then answer "now".
    for line, why in [
            ('works_at:: [[Kiln]]', ''),
            ('works_at:: [[Kiln]] (valid_from 01.02.2024)', 'valid_from 01.02.2024'),
            ('works_at:: [[Kiln]] (valid_from 2024-02-31)', '2024-02-31'),
            ('works_at:: [[Kiln]] (valid_from 2024-02-01; valid_til 2025-01-01)', 'valid_til'),
            ('works_at:: [[Kiln]] (since 2024)', 'since 2024'),
            ('works_at:: [[Kiln]] (valid_from 2024-02-01; valid_to 2023-01-01)', 'before'),
            ('works_at:: [[Kiln]] (valid_from 2024-02-01', 'bracket'),
            ('works_at:: [[Kiln]] valid_from 2024-02-01', 'bracket')]:
        state, rel = one(line)
        assert state == 'unknown', line
        assert why in rel['problem'], line
    assert one('works_at:: [[Kiln]] (valid_from 2024-02-01; superseded_by [[Loom]])')[0] == 'unknown'


def test_forms_that_do_count():
    assert one('works_at:: [[Kiln]] (valid_from 2024-02-01T09:00:00Z; valid_to )')[0] == 'now'
    state, rel = one('* works_at :: [[Kiln|the kiln]] (valid_from: 2024-02-01; part time)')
    assert state == 'now' and rel['note'] == 'part time' and rel['target'] == 'Kiln'
    state, rel = one('works_at:: [[Kiln]] (valid_from 2024-02-01; valid_to 2025-01-01; superseded_by [[Loom (new)]])')
    assert (state, rel['by']) == ('ended', 'Loom (new)')
    # Each link owns the bracket behind it, nothing else.
    a, b = people.relations('knows:: [[Ada]] (valid_from 2024-01-01), [[Bo]]\n')
    assert (a['from'], b['from']) == ('2024-01-01', '')


def test_nested_yaml_dates_are_reported_not_ignored():
    rel, = people.relations('---\nrelations:\n  - works_at: "[[Kiln]]"\n    valid_from: 2024-02-01\n---\n')
    assert rel['key'] == 'works_at' and 'own line' in rel['problem']


def test_crlf_bom_and_line_numbers(tmp_path):
    put(tmp_path, 'n.md', b'\xef\xbb\xbf---\r\ntype: person\r\n---\r\nx\r\nworks_at:: [[Kiln]] (valid_from 2024-01-01)\r\n')
    text, why = people.read_strict(tmp_path / 'n.md')
    assert why == '' and people.relations(text)[0]['line'] == 5


def test_file_name_wins_but_other_notes_with_that_alias_are_named(capsys, tmp_path):
    put(tmp_path, 'Mira.md', '---\naliases: [Mira]\n---\n')
    put(tmp_path, 'people/Mira Solen.md', '---\naliases: [Mira, MIRA]\n---\n')
    put(tmp_path, 'clients/Mira Vale.md', '---\naliases: [mira]\n---\n')
    code, _, answer, err = ask(capsys, tmp_path, 'Mira')
    assert code == 0 and answer['note'] == 'Mira.md'
    assert 'alias' in err and 'clients/Mira Vale.md' in err
    assert err.count('people/Mira Solen.md') == 1
    assert err.count('Mira.md') == 1


def test_an_alias_on_the_same_note_needs_no_warning(capsys, tmp_path):
    put(tmp_path, 'Mira.md', '---\naliases: [Mira, Mira S]\n---\n')
    for name in ('Mira', 'Mira S'):
        code, _, answer, err = ask(capsys, tmp_path, name)
        assert code == 0 and answer['note'] == 'Mira.md'
        assert err == ''


def test_two_people_of_one_name_are_not_merged(capsys, notes):
    put(notes, 'clients/Mira Solen.md', 'works_at:: [[Kiln]] (valid_from 2020-01-01)\n')
    code, _, answer, err = ask(capsys, notes, 'Mira Solen')
    assert code == 2 and answer == {'several': ['clients/Mira Solen.md', 'people/Mira Solen.md']}
    assert 'clients/Mira Solen.md' in err and 'people/Mira Solen.md' in err
    code, rels, _, _ = ask(capsys, notes, 'clients/Mira Solen')
    assert code == 0 and 'Mira Solen works_at Kiln' in rels and 'Mira Solen works_at Harbor Lamps' not in rels


def test_a_link_that_fits_two_notes_says_so(capsys, notes):
    put(notes, 'old/Harbor Lamps.md', 'x\n')
    _, rels, _, _ = ask(capsys, notes, 'Mira Solen')
    assert 'fits 2 notes' in rels['Mira Solen works_at Harbor Lamps']['problem']


def test_accents_match_in_both_unicode_forms(capsys, tmp_path):
    put(tmp_path, 'Zoe\u0308 Lind.md', 'works_at:: [[Kiln]] (valid_from 2024-01-01)\n')
    assert ask(capsys, tmp_path, 'Zo\u00eb Lind')[0] == 0


@pytest.mark.parametrize('data,why', [(b'\xff\xfe\x00bad', 'UTF-8'), (b'\0' * 64, 'NUL')])
def test_a_damaged_note_is_named_and_the_exit_code_says_incomplete(capsys, notes, data, why):
    put(notes, 'people/Damaged.md', data)
    code, rels, _, err = ask(capsys, notes, 'Mira Solen')
    assert code == 2 and rels and 'people/Damaged.md' in err and why in err
    assert ask(capsys, notes, 'Nobody Known')[0] == 2       # not 1: it may be in the damaged note


@pytest.mark.skipif(os.name == 'nt' or getattr(os, 'geteuid', lambda: 1)() == 0, reason='needs file modes')
def test_a_locked_note_or_folder_is_named(capsys, notes):
    for name in ('companies/Harbor Lamps.md', 'log'):
        path = notes / name
        mode = path.stat().st_mode
        path.chmod(0)
        try:
            code, _, _, err = ask(capsys, notes, 'Mira Solen')
        finally:
            path.chmod(mode)
        assert code == 2 and name in err
    path = notes / 'people/Mira Solen.md'
    path.chmod(0)
    try:
        assert people.main([str(notes), 'Oren Vale']) == 2 and people.main([str(notes), 'Mira Solen']) == 2
    finally:
        path.chmod(0o644)
    out = capsys.readouterr().out
    assert 'in the notes that could be read' in out and 'no relations written down' not in out


def test_unknown_name_bad_day_and_closed_note(capsys, notes):
    assert ask(capsys, notes, 'Nobody Known')[0] == 1
    for bad in ('2026', '2026-02-30', ''):
        with pytest.raises(SystemExit) as e:
            people.main([str(notes), 'Mira Solen', '--as-of', bad])
        assert e.value.code == 2
    put(notes, 'Kiln.md', '---\nvalid_to: 2025-01-01\n---\n')
    assert ask(capsys, notes, 'Kiln')[2]['closed'] == 'closed until=2025-01-01'


def test_nothing_is_written(capsys, notes):
    before = {p: p.stat().st_mtime_ns for p in notes.rglob('*')}
    ask(capsys, notes, 'Mira Solen')
    assert before == {p: p.stat().st_mtime_ns for p in notes.rglob('*')}


def test_the_doc_page_shows_real_output(capsys, tmp_path):
    """The notes and the answer printed in docs/people-and-companies.md belong together."""
    page = (Path(__file__).resolve().parents[1] / 'docs' / 'people-and-companies.md').read_text(encoding='utf-8')
    blocks = page.split('```')
    note = next(b for b in blocks if b.startswith('markdown\n'))[len('markdown\n'):]
    put(tmp_path, 'people/Mira Solen.md', note)
    put(tmp_path, 'log/2026-03-lamp-fair.md', 'Met [[Mira Solen]] at the fair.\n')
    shown = [b for b in blocks if b.startswith('text\n$ sgm-who')]
    assert len(shown) == 2
    for block in shown:
        command, _, expected = block[len('text\n'):].partition('\n')
        day = command.split('--as-of ')[1]
        assert people.main([str(tmp_path), 'Mira Solen', '--as-of', day]) == 0
        assert capsys.readouterr().out.strip() == expected.strip()


def test_a_second_date_or_a_date_behind_the_bracket_is_not_dropped():
    # Each of these was once answered "now", with one of the dates silently ignored.
    for line in ('works_at:: [[Kiln]] (valid_from 2024-01-01 2025-01-01)',
                 'works_at:: [[Kiln]] (valid_from 2024-01-01; valid_from 2023-01-01)',
                 'works_at:: [[Kiln]] (valid_from 2024-01-01) Valid_to 2025-01-01',
                 'works_at:: [[Kiln]] (valid_from 2024-01-01) until 2025-01-01'):
        state, rel = one(line)
        assert state == 'unknown' and rel['problem'], line


def test_commented_out_relations_are_not_relations():
    text = ('---\nworks_at:\n  # - "[[Old Forge]] (valid_from 2020-01-01)"\n  - "[[Kiln]] (valid_from 2024-01-01)"\n---\n'
            '<!--\nowns:: [[Shed]] (valid_from 2024-01-01)\n-->\n%% owns:: [[Barn]] %%\nowns:: [[Boat]]\n')
    assert [(r['target'], r['line']) for r in people.relations(text)] == [('Kiln', 4), ('Boat', 10)]


@pytest.mark.parametrize('text', [
    '<!-- [[Old Forge]] -->\n', '%% [[Old Forge]] %%\n', '<!--\nmet at\n[[Old Forge]]\n-->\n',
    '---\n# [[Old Forge]]\ntype: log\n---\n', '---\nseen: "[[Kiln]]" # was [[Old Forge]]\n---\n'])
def test_a_link_in_a_comment_is_no_link_either(capsys, tmp_path, text):
    """It was listed under "also linked from", which turned exit code 1 into 0."""
    put(tmp_path, 'log.md', text)
    assert ask(capsys, tmp_path, 'Old Forge')[0] == 1


def test_a_hash_that_is_no_comment_keeps_the_link(capsys, tmp_path):
    put(tmp_path, 'log.md', '---\na: "Unit #4 of [[Old Forge]]"\nb: [[Kiln#Hours]]\nc: [[Shed #2]]\n---\n# [[Barn]]\n')
    for name in ('Old Forge', 'Kiln', 'Shed', 'Barn'):
        assert ask(capsys, tmp_path, name)[0] == 0, name


def test_nested_superseded_by_and_a_date_above_the_link_are_reported():
    for item in ('  - works_at: "[[Kiln]] (valid_from 2024-01-01)"\n    superseded_by: "[[Loom]]"\n',
                 '  - valid_to: 2025-01-01\n    works_at: "[[Kiln]] (valid_from 2024-01-01)"\n'):
        rel, = people.relations('---\nrelations:\n' + item + '---\n')
        assert rel['key'] == 'works_at' and 'own line' in rel['problem']


def test_an_unclosed_bracket_with_many_links_does_not_hang():
    # The bracket pattern once took twice as long for every further link. Run apart, so a relapse fails and ends.
    code = ("from sqlite_graph_memory import people; "
            "print(len(people.relations('knows:: [[Ada]] (with ' + ' '.join(['[[Bo]]'] * 60))))")
    env = dict(os.environ, PYTHONPATH=str(Path(people.__file__).resolve().parents[1]))
    got = subprocess.run([sys.executable, '-c', code], env=env, stdout=subprocess.PIPE, timeout=30)
    assert got.stdout.strip() == b'61'


def test_an_alias_may_hold_a_comma(capsys, tmp_path):
    put(tmp_path, 'Ines Quill.md', '---\naliases: ["Quill, Ines", Nessa]\n---\n')
    assert ask(capsys, tmp_path, 'Quill, Ines')[0] == ask(capsys, tmp_path, 'Nessa')[0] == 0


def test_a_folder_named_like_a_note_is_not_an_unread_note(capsys, notes):
    put(notes, 'old.md/inside.md', 'met [[Mira Solen]]\n')
    code, _, answer, err = ask(capsys, notes, 'Mira Solen')
    assert code == 0 and err == '' and 'old.md/inside.md' in answer['linked_from']


@pytest.mark.skipif(not hasattr(os, 'mkfifo'), reason='needs named pipes')
def test_a_pipe_named_like_a_note_is_named_and_not_waited_for(tmp_path):
    os.mkfifo(str(tmp_path / 'pipe.md'))
    env = dict(os.environ, PYTHONPATH=str(Path(people.__file__).resolve().parents[1]))
    got = subprocess.run([sys.executable, '-m', 'sqlite_graph_memory.people', str(tmp_path), 'Kiln'],
                         env=env, stderr=subprocess.PIPE, timeout=30)
    assert got.returncode == 2 and b'pipe.md' in got.stderr


def test_a_replaced_note_is_not_called_closed_on_a_day_before_its_end(capsys, tmp_path):
    put(tmp_path, 'Kiln.md', '---\nvalid_to: 2025-01-01\nsuperseded_by: "[[Loom]]"\n---\n')
    assert ask(capsys, tmp_path, 'Kiln', '--as-of', '2024-06-01')[2]['closed'] == ''
    assert ask(capsys, tmp_path, 'Kiln', '--as-of', '2025-01-01')[2]['closed'] == 'closed until=2025-01-01 by=Loom'


@pytest.mark.skipif(os.name == 'nt' or getattr(os, 'geteuid', lambda: 1)() == 0, reason='needs file modes')
def test_a_locked_hidden_folder_is_named_when_hidden_notes_count(capsys, notes, monkeypatch):
    put(notes, '.drafts/x.md', 'x\n')
    (notes / '.drafts').chmod(0)
    try:
        assert ask(capsys, notes, 'Mira Solen')[0] == 0
        monkeypatch.setenv('BRAIN_INDEX_HIDDEN', '1')
        code, _, _, err = ask(capsys, notes, 'Mira Solen')
    finally:
        (notes / '.drafts').chmod(0o755)
    assert code == 2 and '.drafts' in err
