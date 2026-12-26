"""sgm-intents: Intent Aligner YAML in, linked notes out. Fixtures are made up for these tests."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
yaml = pytest.importorskip("yaml")
from sqlite_graph_memory import intent_notes  # noqa: E402
from sqlite_graph_memory.brain_ask import links_in_text  # noqa: E402


def topic(topic_id="T001", **changes):
    """An invented topic with every node type, relation and status the module handles."""
    data = {
        "meta": {
            "topic": topic_id,
            "graph": {
                "nodes": {
                    "I001": {"type": "intent", "actor": "user", "label": "Fix the login page"},
                    "I002": {"type": "intent", "actor": "user", "label": "Deploy today"},
                    "I003": {"type": "intent", "actor": "ai", "label": "Explain the plan", "done_when_said": True},
                    "I004": {"type": "intent", "actor": "user", "label": "Write the docs"},
                    "G001": {"type": "aggregate", "label": "Edit login.py"},
                    "O001": {"type": "aggregate_observation", "aggregate": "G001", "label": "12 tests pass"},
                    "O002": {"type": "observation", "label": "Server is down"},
                },
                "edges": [
                    {"from": "G001", "to": "I001", "relation": "serves"},
                    {"from": "O001", "to": "I001", "relation": "satisfies"},
                    {"from": "O002", "to": "I001", "relation": "blocks"},
                    {"from": "O002", "to": "I002", "relation": "blocks"},
                    {"from": "I003", "to": "I001", "relation": "responds"},
                ],
            },
            "tool_intents": {"G001": {"L001": "Change the form"}},
        },
        "spans": [
            {"kind": "user_text", "text": "Fix the login page, see [[secret-plan]]",
             "source": {"timestamp": "2026-03-02T10:00:00+00:00"}, "intents": [{"id": "I001"}]},
            {"kind": "tool_calls", "text": "raw command",
             "source": {"timestamp": "2026-03-03T10:00:00+00:00"}, "intents": [{"id": "L001"}]},
        ],
    }
    data.update(changes)
    return data


@pytest.fixture
def run_dir(tmp_path):
    """A run folder laid out the way intent_aligner.extract leaves it, holding one topic."""
    folder = tmp_path / "claude-demo" / "extract" / "topics"
    folder.mkdir(parents=True)
    (folder / "T001.yaml").write_text(yaml.safe_dump(topic()), encoding="utf-8")
    return tmp_path / "claude-demo"


def test_status_of_each_kind():
    """Each of the four statuses, and satisfied beats blocked."""
    notes = intent_notes.topic_notes(topic(), "r")
    status = {k: v.split("status: ")[1].split("\n")[0] for k, v in notes.items()}
    # I001 is both satisfied and blocked: satisfied wins, as in the storage document.
    assert status == {"r-T001-I001": "done", "r-T001-I002": "blocked", "r-T001-I003": "done",
                      "r-T001-I004": "open", "r-T001-G001": "reported"}


def test_links_go_both_ways_and_quotes_never_become_links():
    """Recall follows links, so quoted text must not add any."""
    notes = intent_notes.topic_notes(topic(), "r")
    assert set(links_in_text(notes["r-T001-I001"])) == {"r-T001-G001", "r-T001-I003"}
    assert links_in_text(notes["r-T001-G001"]) == ["r-T001-I001"]
    assert "secret-plan" in notes["r-T001-I001"]


def test_every_link_has_a_note_and_dates_follow_tool_steps():
    """No dead links; a tool group takes its date from its steps."""
    notes = intent_notes.topic_notes(topic(), "r")
    assert {t for text in notes.values() for t in links_in_text(text)} <= set(notes)
    assert "date: 2026-03-03" in notes["r-T001-G001"]
    assert "date:" not in notes["r-T001-I004"]


@pytest.mark.parametrize("part", ["", "extract", "extract/topics/T001.yaml"])
def test_same_names_from_run_folder_extract_folder_or_file(run_dir, tmp_path, part):
    """Any way of naming the run gives the same notes."""
    out = tmp_path / "notes"
    assert intent_notes.main([str(run_dir / part), str(out)]) == 0
    assert sorted(p.name for p in out.iterdir())[0] == "claude-demo-T001-G001.md"
    assert len(list(out.iterdir())) == 5


def test_rerun_updates_own_notes_but_never_a_foreign_file(run_dir, tmp_path, capsys):
    """The user's own file stops the run before the first write."""
    out = tmp_path / "notes"
    assert intent_notes.main([str(run_dir), str(out)]) == 0
    assert intent_notes.main([str(run_dir), str(out)]) == 0
    mine = out / "claude-demo-T001-I004.md"
    mine.write_text("my own words, source_tool: is mentioned in the text\n", encoding="utf-8")
    other = out / "claude-demo-T001-I001.md"
    other.unlink()
    assert intent_notes.main([str(run_dir), str(out)]) == 2
    assert mine.read_text(encoding="utf-8").startswith("my own words")
    assert not other.exists(), "nothing may be written once a foreign file is found"
    assert "choose another --name" in capsys.readouterr().err


def test_dry_run_writes_nothing(run_dir, tmp_path, capsys):
    """--dry-run prints and leaves the disk alone."""
    assert intent_notes.main([str(run_dir), str(tmp_path / "notes"), "--dry-run"]) == 0
    assert not (tmp_path / "notes").exists()
    assert "Fix the login page" in capsys.readouterr().out


@pytest.mark.parametrize("text", ["just: yaml", "- a list", "", "a: [broken", "!!python/object/apply:os.getcwd []",
                                  "meta: [1]", "meta: {graph: {nodes: {I1: text}}}", "meta: {graph: {nodes: [1]}}", "meta: {graph: {nodes: []}}"])
def test_wrong_file_is_one_line_and_exit_2(tmp_path, capsys, text):
    """Bad input gives one line, never a traceback."""
    bad = tmp_path / "x.yaml"
    bad.write_text(text, encoding="utf-8")
    assert intent_notes.main([str(bad), str(tmp_path / "n")]) == 2
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "Traceback" not in err
    assert not (tmp_path / "n").exists()


def test_yaml_tags_never_run_code(tmp_path):
    """A YAML file from elsewhere must not run code."""
    flag, bad = tmp_path / "ran", tmp_path / "x.yaml"
    bad.write_text("!!python/object/apply:os.mkdir ['%s']" % flag.as_posix(), encoding="utf-8")
    assert intent_notes.main([str(bad), str(tmp_path / "n")]) == 2
    assert not flag.exists()


def test_two_loose_files_in_one_folder_keep_their_notes_apart(tmp_path):
    """The default prefix must not make the second file replace the first one's notes."""
    for name in ("monday", "tuesday"):
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(topic()), encoding="utf-8")
        assert intent_notes.main([str(tmp_path / f"{name}.yaml"), str(tmp_path / "n")]) == 0
    assert len(list((tmp_path / "n").iterdir())) == 10


def test_one_broken_topic_does_not_lose_the_others(run_dir, tmp_path, capsys):
    """Good topics are written, the bad one is named, exit code 2."""
    (run_dir / "extract" / "topics" / "T000.yaml").write_text("a: [broken", encoding="utf-8")
    assert intent_notes.main([str(run_dir), str(tmp_path / "n")]) == 2
    assert len(list((tmp_path / "n").iterdir())) == 5
    assert "T000.yaml" in capsys.readouterr().err


def test_unreadable_folder_is_not_reported_as_empty(run_dir, tmp_path, monkeypatch, capsys):
    """No access is an error, not "no intents"."""
    def denied(self):
        raise PermissionError(13, "Permission denied", str(self))
    monkeypatch.setattr(Path, "iterdir", denied)
    assert intent_notes.main([str(run_dir), str(tmp_path / "n")]) == 2
    assert "Permission denied" in capsys.readouterr().err


def test_missing_folder_and_empty_graph(tmp_path):
    """Wrong folder is 2, a valid but empty graph is 1."""
    assert intent_notes.main([str(tmp_path), str(tmp_path / "n")]) == 2
    empty = tmp_path / "e.yaml"
    empty.write_text(yaml.safe_dump({"meta": {"topic": None, "graph": {"nodes": {}, "edges": []}}, "spans": []}))
    assert intent_notes.main([str(empty), str(tmp_path / "n")]) == 1


def test_missing_pyyaml_names_the_extra(run_dir, tmp_path, monkeypatch, capsys):
    """The error says what to install."""
    monkeypatch.setitem(sys.modules, "yaml", None)
    assert intent_notes.main([str(run_dir), str(tmp_path / "n")]) == 2
    assert "sqlite-graph-memory[intents]" in capsys.readouterr().err
