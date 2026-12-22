#!/usr/bin/env python3
"""Print the path of the one wheel in a dist directory, or fail with a clear message.

Why this exists: CI installed the build as `pip install "$(echo dist/*.whl)[lite]"`. With
two wheels in dist/ (a stale build next to the new one, or a second platform tag) the glob
expands to "a.whl b.whl[lite]": pip is handed one argument that is not a file, and the error
it prints talks about an invalid requirement, not about dist/. A bare `pip install dist/*.whl`
is worse: it hands pip both wheels, and which one ends up tested depends on pip, not on us.

Input: the dist directory (default: dist). Output: the wheel path on stdout, nothing else.
Exit code 0 with exactly one *.whl; 1 with none or several, the reason and the file names on
stderr; 2 on wrong usage. Standard library only, Python 3.9+, no network.

    WHEEL="$(python scripts/pick_wheel.py dist)"
    pip install "${WHEEL}[lite]"
"""
from __future__ import annotations

import sys
from pathlib import Path


class WheelChoiceError(Exception):
    """dist/ does not hold exactly one wheel."""


def pick_wheel(dist: Path) -> Path:
    """The only *.whl file directly inside `dist`. Raises WheelChoiceError otherwise."""
    dist = Path(dist)
    if not dist.is_dir():
        raise WheelChoiceError(f"{dist} is not a directory: run `python -m build` first")
    wheels = sorted(p for p in dist.iterdir() if p.is_file() and p.name.endswith(".whl"))
    if not wheels:
        raise WheelChoiceError(f"no wheel in {dist}: run `python -m build` first")
    if len(wheels) > 1:
        names = ", ".join(p.name for p in wheels)
        raise WheelChoiceError(
            f"expected exactly one wheel in {dist}, found {len(wheels)}: {names}. "
            f"Remove {dist} and build again, so that the wheel under test is the one just built"
        )
    return wheels[0]


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    if len(args) > 1:
        print("usage: pick_wheel.py [DIST_DIR]", file=sys.stderr)
        return 2
    try:
        print(pick_wheel(Path(args[0] if args else "dist")))
    except WheelChoiceError as e:
        print(f"pick_wheel: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
