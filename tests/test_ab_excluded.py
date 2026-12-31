"""Check the CLI warning for a run excluded from A/B counts using only SQLite."""
import io
import json
import os
import sqlite3
import sys
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqlite_graph_memory import ab_journal


class ExcludedRunTests(unittest.TestCase):
    def check_run(self, unread, failed, expected):
        with TemporaryDirectory() as folder:
            db = Path(folder) / 'turnstate.db'
            with closing(sqlite3.connect(db)) as con, con:
                for ddl in ab_journal.SCHEMA:
                    con.execute(ddl)
                notes = json.dumps([['invented.md', 'invented']])
                con.execute(
                    'INSERT INTO ab_journal(ts,query,plain,graph,unread,failed) VALUES(?,?,?,?,?,?)',
                    ('2025-01-01', 'synthetic question', notes, notes, json.dumps(unread), failed))
            out, err = io.StringIO(), io.StringIO()
            with patch.dict(os.environ, {'TURNSTATE_DB': str(db)}), redirect_stdout(out), redirect_stderr(err):
                code = ab_journal.main(['used', '1', 'invented.md'])
            self.assertEqual(code, 0)
            self.assertEqual(out.getvalue(), 'run 1: invented.md\n')
            self.assertEqual(err.getvalue(), expected)
            with closing(sqlite3.connect(db)) as con:
                self.assertEqual(con.execute('SELECT run,path FROM ab_used').fetchall(), [(1, 'invented.md')])
            report = ab_journal.report(db)
            self.assertEqual(report['left_out'], int(bool(unread or failed)))
            self.assertEqual(report['named'], int(not (unread or failed)))

    def test_unread_note_warns(self):
        self.check_run(['invented.md'], '', 'sgm-ab: run 1 is left out of the report: a note could not be read\n')

    def test_failed_graph_warns(self):
        self.check_run([], 'synthetic failure', 'sgm-ab: run 1 is left out of the report: the graph search failed\n')

    def test_both_reasons_on_one_line(self):
        self.check_run(['invented.md'], 'synthetic failure',
                       'sgm-ab: run 1 is left out of the report: a note could not be read; the graph search failed\n')

    def test_comparable_run_has_no_warning(self):
        self.check_run([], '', '')
