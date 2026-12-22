"""CI must install exactly one wheel, and say so clearly when dist/ holds another number.

The `installable` job used `pip install "$(echo dist/*.whl)[lite]"`. With two wheels in
dist/ the glob expands to two names joined by a space, and pip gets one argument that is
not a file. scripts/pick_wheel.py replaces the glob; these tests cover the script and keep
the glob from coming back into the workflows.
"""
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "pick_wheel.py"
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))

spec = importlib.util.spec_from_file_location("pick_wheel", SCRIPT)
pick_wheel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pick_wheel)

A = "sqlite_graph_memory-0.3.11-py3-none-any.whl"
B = "sqlite_graph_memory-0.3.12-py3-none-any.whl"


def _dist(tmp_path, *names):
    dist = tmp_path / "dist"
    dist.mkdir()
    for name in names:
        (dist / name).write_bytes(b"")
    return dist


def _run(dist):
    return subprocess.run([sys.executable, str(SCRIPT), str(dist)], capture_output=True, text=True)


def test_one_wheel_is_printed_alone(tmp_path):
    dist = _dist(tmp_path, B, "sqlite_graph_memory-0.3.12.tar.gz")
    r = _run(dist)
    assert r.returncode == 0, r.stderr
    # The workflow puts stdout straight into pip's argument: one line, nothing around it.
    assert r.stdout.splitlines() == [str(dist / B)]
    assert r.stderr == ""


def test_two_wheels_fail_and_name_both(tmp_path):
    r = _run(_dist(tmp_path, A, B))
    assert r.returncode == 1
    assert r.stdout == ""  # nothing a caller could install by accident
    assert "exactly one wheel" in r.stderr and A in r.stderr and B in r.stderr


def test_no_wheel_fails(tmp_path):
    r = _run(_dist(tmp_path, "sqlite_graph_memory-0.3.12.tar.gz"))
    assert r.returncode == 1 and r.stdout == "" and "no wheel" in r.stderr


def test_missing_dist_fails(tmp_path):
    r = _run(tmp_path / "dist")
    assert r.returncode == 1 and r.stdout == "" and "not a directory" in r.stderr


def test_a_directory_named_like_a_wheel_is_not_a_wheel(tmp_path):
    dist = _dist(tmp_path, B)
    (dist / "unpacked.whl").mkdir()
    assert pick_wheel.pick_wheel(dist) == dist / B


@pytest.mark.skipif(os.name == "nt" or shutil.which("sh") is None, reason="needs a POSIX shell")
def test_the_old_glob_really_breaks_on_two_wheels(tmp_path):
    """The defect itself, so the reason for the script stays on record and runnable."""
    _dist(tmp_path, A, B)
    old = subprocess.run(["sh", "-c", 'printf "%s" "$(echo dist/*.whl)[lite]"'],
                         cwd=tmp_path, capture_output=True, text=True).stdout
    assert old == f"dist/{A} dist/{B}[lite]"  # one argument, two names: not a file pip can open
    assert not (tmp_path / old[: -len("[lite]")]).exists()


# `dist/*.whl` handed to an installer, bare or inside $(echo ...). `twine check dist/*`
# is meant to see every file and is not matched.
WHEEL_GLOB = re.compile(r"dist/\*\.whl")


def wheel_glob_lines(text):
    return [line.strip() for line in text.splitlines()
            if WHEEL_GLOB.search(line) and not line.lstrip().startswith("#")]


def test_detector_catches_the_old_lines():
    assert wheel_glob_lines('          /tmp/lite/bin/pip install "$(echo dist/*.whl)[lite]" pytest')
    assert wheel_glob_lines("          /tmp/clean/bin/pip install dist/*.whl")
    assert not wheel_glob_lines("        run: python -m twine check dist/*")
    assert not wheel_glob_lines("        # the old step ran pip install dist/*.whl")


def test_workflows_do_not_install_a_wheel_glob():
    assert WORKFLOWS
    for path in WORKFLOWS:
        bad = wheel_glob_lines(path.read_text(encoding="utf-8"))
        assert not bad, f"{path.name}: use scripts/pick_wheel.py instead of a glob: {bad}"


def test_workflows_that_install_the_build_use_the_script():
    users = [p.name for p in WORKFLOWS if "scripts/pick_wheel.py" in p.read_text(encoding="utf-8")]
    assert users == ["publish.yml", "tests.yml"]
