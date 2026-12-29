# -*- coding: utf-8 -*-
"""Unit tests for pure functions in brain_ask.py.

Covers looks_like_entity() and _links_in() without model downloads or GPUs.
Addresses issue #4:
- looks_like_entity(): verifies entity gate switches off graph expansion for
  proper nouns, CamelCase, snake_case, known tools, and non-Latin (Cyrillic) names,
  while keeping graph on for themes and acronyms.
- _links_in(): table-driven parsing of wikilinks in markdown files using tmp_path,
  including aliases, anchors, multiple links per line, fenced code blocks, and no links.
"""
import os
import subprocess
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sqlite_graph_memory.brain_ask import looks_like_entity, _links_in  # noqa: E402


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # Known tools and products
        ("obsidian", True),
        ("sqlite", True),
        ("whatsapp", True),
        # Snake_case identifiers
        ("turnstate_hook", True),
        ("my_project", True),
        # CamelCase tools and libraries
        ("NotebookLM", True),
        ("PyTorch", True),
        ("FastAPI", True),
        # Proper nouns and names (single word or two tokens)
        ("Feynman", True),
        ("Turing", True),
        ("Alan Turing", True),
        ("Richard Feynman", True),
        # Proper noun in short query (idx > 0)
        ("notes on Feynman", True),
        ("who is Turing", True),
        # Non-Latin script (Cyrillic entities and names)
        ("Тьюринг", True),
        ("Алан Тьюринг", True),
        ("«Тьюринг»", True),
        ("заметки про Тьюринга", True),
        # Empty / whitespace / None
        ("", False),
        ("   ", False),
        (None, False),
        # Query with > 5 tokens
        ("this is a very long query with too many words", False),
        # Lowercase common-noun phrases / themes (graph stays on)
        ("graph memory", False),
        ("approaches to agent memory", False),
        ("second brain", False),
        # Non-Latin script lowercase themes
        ("векторный поиск", False),
        ("теория графов", False),
        # Bare topic acronyms (uppercase <= 3 chars)
        ("AI", False),
        ("RAG", False),
        ("DAO", False),
        ("РФ", False),
        # Multi-word sentence query where only first word is capitalized
        ("How does graph memory work", False),
    ],
)
def test_looks_like_entity(query, expected):
    assert looks_like_entity(query) is expected


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        # A file with no links at all
        ("A plain note with no wikilinks inside.", []),
        # A link with an alias
        ("See [[note|display text]] for details.", ["note"]),
        # A link with a heading anchor
        ("Refer to [[note#section]] above.", ["note"]),
        # A link with both heading anchor and alias
        ("Check [[note#section|display text]] here.", ["note"]),
        # A line with two links on it
        ("Two links on one line: [[first]] and [[second]].", ["first", "second"]),
        # Multiple links across lines
        ("Line one [[alpha]].\nLine two [[beta]].", ["alpha", "beta"]),
        # A wikilink inside a fenced code block (backticks) should NOT count
        ("```python\nx = [[code_note]]\n```", []),
        # A wikilink inside a fenced code block (tildes) should NOT count
        ("~~~markdown\n[[ignored_note]]\n~~~", []),
        # Mixed note: links outside code blocks count, links inside code blocks do not
        (
            "Link outside [[valid_note]].\n"
            "```\n"
            "[[inside_code]]\n"
            "```\n"
            "Another outside [[another_valid#anchor|alias]].",
            ["valid_note", "another_valid"],
        ),
        # A wikilink inside inline code should NOT count
        ("Write `[[example]]` to link.", []),
        # Inline code hides its link, the surrounding sentence still counts
        ("Outside [[real]]. Inside `[[example]]` only.", ["real"]),
    ],
)
def test_links_in_content_cases(tmp_path, content, expected):
    note_file = tmp_path / "note.md"
    note_file.write_text(content, encoding="utf-8")
    assert _links_in(note_file) == expected


def test_links_in_nonexistent_file(tmp_path):
    missing_file = tmp_path / "does_not_exist.md"
    assert _links_in(missing_file) == []


@pytest.mark.parametrize(
    ("frontmatter", "expected"),
    [
        # Wikilink value -> resolved via WIKILINK_RX, same as a body link.
        ('superseded_by: "[[decision-001]]"', ["decision-001"]),
        # Bare (non-wikilink) value -> returned as-is.
        ('superseded_by: decision-001', ["decision-001"]),
        ('superseded_by: "decision-001"', ["decision-001"]),
        # No superseded_by field at all.
        ('title: "decision-005"', []),
        # Empty quoted value resolves to [].
        ('superseded_by: ""', []),
        # An empty field must not borrow a value from the next line.
        ('superseded_by:\nrelated: [[other-note]]', []),
        ('superseded_by: \t \r\ntitle: draft', []),
        ('superseded_by: ""\nrelated: [[other-note]]', []),
        ('superseded_by:', []),
        ('superseded_by\n: [[other-note]]', []),
        ('superseded_by\u00a0: decision-001', ["decision-001"]),
        ('superseded_by: "  \'decision-001\'  "', ["decision-001"]),
        ('superseded_by :\t[[decision-001|latest]]\nrelated: [[other]]', ["decision-001"]),
    ],
)
def test_superseded_links_in_frontmatter_cases(tmp_path, frontmatter, expected):
    from sqlite_graph_memory.brain_ask import _superseded_links_in

    note = tmp_path / "note.md"
    note.write_text("---\n%s\n---\n# body\nUnrelated [[other-note]] link.\n" % frontmatter,
                     encoding="utf-8")
    assert _superseded_links_in(note) == expected


def test_superseded_links_in_no_frontmatter(tmp_path):
    from sqlite_graph_memory.brain_ask import _superseded_links_in

    note = tmp_path / "note.md"
    note.write_text("# body\nNo frontmatter here, just [[a-link]].\n", encoding="utf-8")
    assert _superseded_links_in(note) == []


def test_superseded_links_in_nonexistent_file(tmp_path):
    from sqlite_graph_memory.brain_ask import _superseded_links_in

    missing_file = tmp_path / "does_not_exist.md"
    assert _superseded_links_in(missing_file) == []


def test_expand_1hop_resolves_folder_and_md_suffix_links(tmp_path):
    """Issue #71 audit: expand_1hop resolves [[Sub/c]] and [[c.md]] targets."""
    import numpy as np
    from sqlite_graph_memory.brain_ask import expand_1hop, index_by_basename

    sub = tmp_path / "sub"
    sub.mkdir()
    a_path = tmp_path / "a.md"
    b_path = tmp_path / "b.md"
    c_path = sub / "c.md"
    a_path.write_text("[[Sub/c]]\n", encoding="utf-8")
    b_path.write_text("[[c.md]]\n", encoding="utf-8")
    c_path.write_text("# c\n", encoding="utf-8")

    meta = [
        {"path": str(a_path), "title": "a", "snippet": ""},
        {"path": str(b_path), "title": "b", "snippet": ""},
        {"path": str(c_path), "title": "c", "snippet": ""},
    ]
    sims = np.array([0.9, 0.8, 0.4], dtype="float32")
    by_base = index_by_basename(meta)

    assert expand_1hop(sims, meta, [0], by_base=by_base) == [2]
    assert expand_1hop(sims, meta, [1], by_base=by_base) == [2]


def test_expand_1hop_prefers_exact_vault_relative_path_over_suffix_collision(tmp_path):
    """When both sub/c.md and other/sub/c.md exist, [[sub/c]] resolves to sub/c.md even if other/sub/c.md has higher similarity."""
    import numpy as np
    from sqlite_graph_memory.brain_ask import expand_1hop, index_by_basename

    (tmp_path / "sub").mkdir()
    (tmp_path / "other" / "sub").mkdir(parents=True)
    a_path = tmp_path / "a.md"
    exact_c = tmp_path / "sub" / "c.md"
    nested_c = tmp_path / "other" / "sub" / "c.md"
    a_path.write_text("[[sub/c]]\n", encoding="utf-8")
    exact_c.write_text("# exact c\n", encoding="utf-8")
    nested_c.write_text("# nested c\n", encoding="utf-8")

    meta = [
        {"path": str(a_path), "title": "a", "snippet": ""},
        {"path": str(exact_c), "title": "c", "snippet": ""},
        {"path": str(nested_c), "title": "c", "snippet": ""},
    ]
    sims = np.array([0.9, 0.3, 0.85], dtype="float32")
    by_base = index_by_basename(meta)

    assert expand_1hop(sims, meta, [0], by_base=by_base) == [1]


@pytest.mark.parametrize("sqlite", [False, True], ids=["files", "sqlite"])
def test_expand_1hop_uses_the_indexed_folder_when_all_notes_share_a_subfolder(tmp_path, monkeypatch, sqlite):
    """The same three paths have different exact targets depending on which folder was indexed."""
    import numpy as np
    from sqlite_graph_memory import brain_ask as ba, index_notes, vec_store

    vault, index = tmp_path / "vault", tmp_path / "index"
    sub = vault / "sub"
    (sub / "sub").mkdir(parents=True)
    (sub / "a.md").write_text("[[sub/c]]\n", encoding="utf-8")
    (sub / "c.md").write_text("First target\n", encoding="utf-8")
    (sub / "sub" / "c.md").write_text("Second target\n", encoding="utf-8")
    monkeypatch.setattr(ba, "INDEX_DIR", index)
    monkeypatch.setattr(ba, "EMB", index / "_brain_e5.npy")
    monkeypatch.setattr(ba, "META", index / "_brain_e5_meta.pkl")

    def encode(texts):
        return np.ones((len(texts), 1), dtype="float32")

    for folder, target in ((vault, 1), (sub, 2)):
        result = index_notes.build_index(folder, index, encoder=encode)
        if folder == vault and sqlite:
            vec_store.migrate(index, apply=True)
        if folder == sub:
            assert result["new_texts"] == 0  # only the root changed
        _, meta = ba.load_index()
        assert Path(meta[target]["path"]) == folder / "sub" / "c.md"
        by_base = ba.index_by_basename(meta)
        for scores in ([0.9, 0.8, 0.3], [0.9, 0.3, 0.8]):
            assert ba.expand_1hop(np.array(scores), meta, [0], by_base=by_base) == [target]


def test_legacy_index_does_not_use_a_shared_folder_as_the_vault_root(tmp_path):
    from sqlite_graph_memory import brain_ask as ba

    sub = tmp_path / "sub"
    paths = [sub / "a.md", sub / "c.md", sub / "sub" / "c.md", sub / "c.md"]
    meta = [{"path": str(p)} for p in paths]
    by_base = ba.index_by_basename(meta)
    assert ba.vault_root(meta) == ""
    assert ba._resolve_target_chunks("sub/c", by_base, meta) == [1, 3]
    assert ba._resolve_target_chunks("sub/c", by_base, meta, root=sub) == [2]


def test_expand_1hop_single_subfolder_layout_and_precomputed_root(tmp_path, monkeypatch):
    """Pin all-notes-under-one-subfolder resolution and ensure commonpath is not called per link."""
    import numpy as np
    import sqlite_graph_memory.brain_ask as ba

    sub = tmp_path / "sub"
    sub.mkdir(parents=True)
    a_path = sub / "a.md"
    c_path = sub / "c.md"
    a_path.write_text("# a\nSee [[sub/c]].\n", encoding="utf-8")
    c_path.write_text("# c\nTarget.\n", encoding="utf-8")

    meta = [
        {"path": str(a_path), "title": "a", "snippet": ""},
        {"path": str(c_path), "title": "c", "snippet": ""},
    ]
    sims = np.array([0.9, 0.5], dtype="float32")
    by_base = ba.index_by_basename(meta)

    def _forbid_commonpath(_paths):
        raise AssertionError("os.path.commonpath should not run inside expand_1hop when by_base is precomputed")

    assert ba.expand_1hop(sims, meta, [0], by_base=by_base, root=sub) == [1]
    monkeypatch.setattr(ba.os.path, "commonpath", _forbid_commonpath)
    assert ba.expand_1hop(sims, meta, [0], by_base=by_base) == [1]


def test_expand_1hop_only_superseded_follows_frontmatter_not_body_links(tmp_path):
    """Issue #93: an entity-gated query ("Project Heron deadline (2025-02-07)") must
    still reach an outdated note's superseded_by replacement at topk=1, while general
    (body) wikilinks stay gated off."""
    import numpy as np
    from sqlite_graph_memory.brain_ask import expand_1hop, index_by_basename, looks_like_entity

    query = "Project Heron deadline (2025-02-07)"
    assert looks_like_entity(query) is True  # exactly the query shape the entity gate fires on

    outdated_path = tmp_path / "decision-005.md"
    replacement_path = tmp_path / "decision-001.md"
    unrelated_path = tmp_path / "unrelated-note.md"
    outdated_path.write_text(
        '---\n'
        'superseded_by: "[[decision-001]]"\n'
        '---\n'
        '# Project Heron deadline (2025-02-07)\n'
        'Outdated. See also [[unrelated-note]].\n',
        encoding="utf-8",
    )
    replacement_path.write_text("# decision-001\nCurrent decision.\n", encoding="utf-8")
    unrelated_path.write_text("# unrelated-note\nNot the replacement.\n", encoding="utf-8")

    meta = [
        {"path": str(outdated_path), "title": "decision-005", "snippet": ""},
        {"path": str(replacement_path), "title": "decision-001", "snippet": ""},
        {"path": str(unrelated_path), "title": "unrelated-note", "snippet": ""},
    ]
    sims = np.array([0.9, 0.5, 0.8], dtype="float32")
    by_base = index_by_basename(meta)
    base_order = [0]  # topk=1: only the outdated note enters the candidate pool

    # Fails on current main: expand_1hop has no only_superseded param at all yet, and
    # the ordinary hop would ALSO pull in unrelated-note via the body wikilink.
    added_full = expand_1hop(sims, meta, base_order, by_base=by_base)
    assert added_full == [1, 2]

    added_superseded_only = expand_1hop(sims, meta, base_order, by_base=by_base, only_superseded=True)
    assert added_superseded_only == [1]  # decision-001 only, never unrelated-note


def test_missing_embedding_index_reports_error_and_exits_nonzero(tmp_path):
    """A missing index must reach CLI callers as an error, not empty results."""
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["BRAIN_INDEX_DIR"] = str(tmp_path / "missing-index")
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(repo_root / "src"), env.get("PYTHONPATH")])
    )

    result = subprocess.run(
        [sys.executable, "-m", "sqlite_graph_memory.brain_ask", "agent memory"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert "need an embedding index" in result.stderr
    assert "index_notes.py first" in result.stderr


def test_parse_pool_flag_and_env_override_without_changing_default():
    from sqlite_graph_memory import brain_ask as ba

    assert ba.TOPK_RETRIEVE == 60
    pool, rest = ba._parse_pool(["--graph", "how does memory work"], env={})
    assert pool is None
    assert rest == ["--graph", "how does memory work"]

    pool, rest = ba._parse_pool(["--pool", "15", "--graph", "how does memory work"], env={})
    assert pool == 15
    assert rest == ["--graph", "how does memory work"]

    pool, rest = ba._parse_pool(["--topk-retrieve=20", "query"], env={"BRAIN_TOPK_RETRIEVE": "15"})
    assert pool == 20
    assert rest == ["query"]

    pool, rest = ba._parse_pool(["query"], env={"BRAIN_TOPK_RETRIEVE": "15"})
    assert pool == 15
    assert rest == ["query"]

    with pytest.raises(SystemExit):
        ba._parse_pool(["--pool", "0"], env={})
    with pytest.raises(SystemExit):
        ba._parse_pool(["--pool", "abc"], env={})
    with pytest.raises(SystemExit):
        ba._parse_pool(["--pool"], env={})


def _build_overflow_vault(tmp_path, n_pool_notes=65):
    """Build > 60 notes in the dense pool plus one linked note outside it (issue #132)."""
    import numpy as np

    notes = []
    for k in range(n_pool_notes):
        p = tmp_path / ("note-%02d.md" % k)
        body = "# note-%02d\n\nSee [[linked-target]].\n" % k if k == 0 else "# note-%02d\n\nFiller.\n" % k
        p.write_text(body, encoding="utf-8")
        notes.append({"path": str(p), "title": "note-%02d" % k, "snippet": "note %02d" % k})

    linked = tmp_path / "linked-target.md"
    linked.write_text("# linked-target\n\nLinked answer.\n", encoding="utf-8")
    notes.append({"path": str(linked), "title": "linked-target", "snippet": "linked answer"})

    # Realistic e5-like cosine distribution matching Project Ouzel: one strong seed
    # hit (0.86), 64 background notes (0.80..0.75) filling the top-60 pool, and the
    # linked note outside the pool (0.74, rank 66).
    pool_sims = np.concatenate([
        np.array([0.86], dtype="float32"),
        np.linspace(0.80, 0.75, n_pool_notes - 1, dtype="float32"),
    ])
    sims = np.append(pool_sims, np.float32(0.74))
    return notes, sims


def _stub_dense_cli(monkeypatch, tmp_path, notes, sims):
    from sqlite_graph_memory import brain_ask as ba

    emb = tmp_path / "_brain_e5.npy"
    emb.write_bytes(b"stub")
    ans = tmp_path / "answer.txt"
    monkeypatch.setattr(ba, "EMB", emb)
    monkeypatch.setattr(ba, "AB_DB", tmp_path / "turnstate.db")
    monkeypatch.setattr(ba, "pick_device", lambda: "cpu")
    monkeypatch.setattr(ba, "load_index", lambda: (None, notes))
    monkeypatch.setattr(ba, "load_encoder", lambda dev=None: None)
    monkeypatch.setattr(
        ba, "load_reranker", lambda dev=None: (_ for _ in ()).throw(AssertionError("reranker must stay off"))
    )
    monkeypatch.setattr(ba, "query_sims", lambda enc, emb_m, q: sims)
    monkeypatch.setenv("BRAIN_ANSWER_OUT", str(ans))
    monkeypatch.setenv("SGM_NO_STAR_PROMPT", "1")
    return ans


def test_default_graph_order_puts_linked_note_outside_pool_into_top12(tmp_path, monkeypatch):
    """Issue #132: default dense `--graph` ordering must let a linked note outside top-60 enter top-12."""
    from sqlite_graph_memory import brain_ask as ba

    notes, sims = _build_overflow_vault(tmp_path)
    base = ba.retrieve_candidates(sims, notes)
    assert len(base) == ba.TOPK_RETRIEVE == 60
    linked_idx = len(notes) - 1
    assert linked_idx not in base

    ans = _stub_dense_cli(monkeypatch, tmp_path, notes, sims)
    monkeypatch.setattr(sys, "argv", ["sgm-ask", "--graph", "how does memory work"])
    ba.main()

    lines = ans.read_text(encoding="utf-8").splitlines()
    hit_lines = [l for l in lines if l.lstrip().startswith(tuple("%d." % r for r in range(1, 13)))]
    assert len(hit_lines) == 12
    assert any("linked-target +graph" in l for l in hit_lines), lines


def test_default_ab_promotes_linked_note_in_associative_arm(tmp_path, monkeypatch):
    """Issue #132: `--ab` without `--rerank` must differ when a strong hit links outside top-60."""
    from sqlite_graph_memory import brain_ask as ba

    notes, sims = _build_overflow_vault(tmp_path)
    ans = _stub_dense_cli(monkeypatch, tmp_path, notes, sims)
    monkeypatch.setattr(sys, "argv", ["sgm-ask", "--ab", "how does memory work"])
    ba.main()

    text = ans.read_text(encoding="utf-8")
    assert "promoted 1 new notes into top-12, 1 of them via graph" in text
    direct_part, assoc_part = text.split("--- ASSOCIATIVE memory", 1)
    assert "linked-target" not in direct_part
    assert "linked-target  <== +graph" in assoc_part


def test_blend_graph_sims_floors_at_own_sim_and_is_crash_safe(tmp_path):
    """blend_graph_sims never demotes a neighbour below its own sim and degrades to raw sims on error."""
    import numpy as np
    from sqlite_graph_memory import brain_ask as ba

    a = tmp_path / "a.md"
    b = tmp_path / "b.md"
    a.write_text("# a\n[[b]]\n", encoding="utf-8")
    b.write_text("# b\n", encoding="utf-8")
    meta = [{"path": str(a), "title": "a", "snippet": ""}, {"path": str(b), "title": "b", "snippet": ""}]
    sims = np.array([0.4, 0.8], dtype="float32")  # child already beats parent
    blended = ba.blend_graph_sims(sims, meta, [0], [1])
    assert float(blended[1]) == pytest.approx(0.8)

    # Crash-safety: non-iterable/broken base_order or unreadable path returns raw sims unchanged.
    assert ba.blend_graph_sims(sims, meta, [0], []) is sims
    assert ba.blend_graph_sims(sims, [{"path": None}], [0], [1]) is sims


def test_blend_graph_sims_pins_best_parent_and_half_weight(tmp_path):
    """The blend is exactly `0.5 * best_parent_sim + 0.5 * own_sim`, taken from the BEST linking
    parent, and it touches only the added neighbour. Goes red if the worst parent is used or if
    GRAPH_PARENT_WEIGHT drifts from 0.5 (both mutants stayed green before this test, #144)."""
    import numpy as np
    from sqlite_graph_memory import brain_ask as ba

    strong = tmp_path / "strong.md"
    weak = tmp_path / "weak.md"
    child = tmp_path / "child.md"
    for note in (strong, weak):
        note.write_text("# %s\n[[child]]\n" % note.stem, encoding="utf-8")
    child.write_text("# child\n", encoding="utf-8")
    meta = [{"path": str(p), "title": p.stem, "snippet": ""} for p in (strong, weak, child)]
    sims = np.array([0.9, 0.5, 0.2], dtype="float32")
    base = [0, 1]                       # dense order: the strong parent first, then the weak one
    added = ba.expand_1hop(sims, meta, base)
    assert added == [2]

    assert ba.GRAPH_PARENT_WEIGHT == 0.5
    blended = ba.blend_graph_sims(sims, meta, base, added)
    assert float(blended[2]) == pytest.approx(0.5 * 0.9 + 0.5 * 0.2)   # 0.55; the worst parent gives 0.35
    assert float(blended[0]) == pytest.approx(0.9)                     # pool members keep their score
    assert float(blended[1]) == pytest.approx(0.5)
    assert float(sims[2]) == pytest.approx(0.2)                        # the input is not mutated

    # the same answer when the weak parent is walked first: "best" is the highest sim, not the first seen
    assert float(ba.blend_graph_sims(sims, meta, [1, 0], added)[2]) == pytest.approx(0.55)
    # and the weight argument is what scales it
    assert float(ba.blend_graph_sims(sims, meta, base, added, weight=0.25)[2]) == pytest.approx(0.375)
