# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Every Python source file states its license and copyright in its first lines."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = [
    "# SPDX-License-Identifier: MIT",
    "# Copyright Contributors to the CityLearn Project",
]
# The examples are shown verbatim in the README and on the website.
EXEMPT = ("examples/",)


def python_files():
    try:
        listed = subprocess.run(
            ["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        listed = []
    if listed:
        return listed
    # Outside a Git checkout, read the source folders directly.
    return sorted(
        path.relative_to(ROOT).as_posix()
        for folder in ("citylearn", "tests", "scripts")
        for path in (ROOT / folder).rglob("*.py")
    )


def test_python_files_start_with_the_license_header():
    tracked = python_files()
    missing = []
    for name in tracked:
        if name.startswith(EXEMPT):
            continue
        lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
        if lines and lines[0].startswith("#!"):
            lines = lines[1:]
        if lines[:2] != HEADER:
            missing.append(name)
    assert len(tracked) > 300
    assert missing == []
