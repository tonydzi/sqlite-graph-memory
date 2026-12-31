"""Common Markdown relations retain their keys, dates, and actual source lines."""
import unittest

from sqlite_graph_memory import people


class RelationFormsTests(unittest.TestCase):
    def test_common_markdown_forms(self):
        forms = (
            '> works_at:: [[Harbor Lamps]] (valid_from 2025-01-01)',
            '1. works_at:: [[Harbor Lamps]] (valid_from 2025-01-01)',
            '- [ ] works_at:: [[Harbor Lamps]] (valid_from 2025-01-01)',
            '**works_at**:: [[Harbor Lamps]] (valid_from 2025-01-01)',
            'Mira wrote [works_at:: [[Harbor Lamps]] (valid_from 2025-01-01)] in her note.',
        )
        for form in forms:
            with self.subTest(form=form):
                rels = people.relations('A heading\n\n' + form)
                self.assertEqual(len(rels), 1)
                rel = rels[0]
                self.assertEqual((rel['key'], rel['target'], rel['line']), ('works_at', 'Harbor Lamps', 3))
                self.assertEqual(people.state(rel, '2026-01-01'), 'now')

    def test_two_inline_fields_and_a_plain_link(self):
        text = ('Spoke with [[Mira]]: [works_at:: [[Harbor Lamps]] (valid_from 2025-01-01)] '
                'and [advises:: [[Tidepool Radio]] (valid_from 2026-02-01)].')
        rels = people.relations(text)
        self.assertEqual([(r['key'], r['target'], r['from'], r['line']) for r in rels],
                         [('works_at', 'Harbor Lamps', '2025-01-01', 1),
                          ('advises', 'Tidepool Radio', '2026-02-01', 1)])
        self.assertEqual([people.state(r, '2026-01-01') for r in rels], ['now', 'later'])

    def test_wikilinks_are_not_inline_fields(self):
        text = ('[[Mira]]\n'
                '[[works_at:: Harbor Lamps]]\n'
                '[[works_at:: [[Harbor Lamps]] (valid_from 2025-01-01)]]')
        self.assertEqual(people.relations(text), [])

    def test_existing_body_forms_and_code_exclusion(self):
        text = ('- works_at :: [[Harbor Lamps]] (valid_from 2025-01-01)\n'
                'knows:: [[Mira]], [[Oren]]\n'
                '\x60[works_at:: [[Not a relation]]]\x60\n'
                '<!-- > works_at:: [[Not a relation]] -->')
        self.assertEqual([(r['key'], r['target'], r['line']) for r in people.relations(text)],
                         [('works_at', 'Harbor Lamps', 1), ('knows', 'Mira', 2), ('knows', 'Oren', 2)])
