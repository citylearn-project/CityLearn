# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Tell the CI workflow whether a pull request changes only the documentation.

A change to the documentation cannot alter a simulation, so the workflow then runs the tests that read the
documentation on one Python version, instead of the whole suite on every version. A push to ``master`` always runs
everything.

Usage:
    git diff --name-only --no-renames BASE HEAD | python scripts/ci/change_scope.py
        Prints ``documentation_only=true`` or ``documentation_only=false``.
    python scripts/ci/change_scope.py --documentation-tests
        Prints the test files that read the documentation, one per line.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DOCUMENTATION_FOLDERS = ("docs/", "assets/", "examples/", ".github/ISSUE_TEMPLATE/")
DOCUMENTATION_FILES = frozenset({
    ".github/pull_request_template.md",
    ".github/workflows/docs-linkcheck.yml",
    ".github/workflows/sphinx.yml",
    "CITATION.cff",
    "COMMITTERS.csv",
    "scripts/ci/check_docs.py",
    "scripts/ci/prepare_docs_site.py",
    "scripts/ci/update_versions.py",
    "tests/test_agent_guidelines.py",
    "tests/test_docs_versioning.py",
    "tests/test_documentation_examples.py",
})
# What a test file names when it reads the documentation or the files that build it.
READS_DOCUMENTATION = re.compile(
    r"""docs[/"']|examples[/"']|assets/|\.md\b|CITATION|COMMITTERS|ISSUE_TEMPLATE|sphinx\.yml"""
)


def is_documentation(path: str) -> bool:
    """Whether a path, relative to the repository root, belongs to the documentation."""

    return (
        path.startswith(DOCUMENTATION_FOLDERS)
        or path in DOCUMENTATION_FILES
        or ("/" not in path and path.endswith(".md"))
    )


def documentation_only(paths: list[str]) -> bool:
    """Whether every changed path belongs to the documentation. No path at all counts as a full change."""

    return bool(paths) and all(is_documentation(path) for path in paths)


def documentation_tests(root: Path = ROOT) -> list[str]:
    """Test files that read the documentation, relative to the repository root."""

    return [
        path.relative_to(root).as_posix()
        for path in sorted((root / "tests").rglob("test_*.py"))
        if READS_DOCUMENTATION.search(path.read_text(encoding="utf-8"))
    ]


def main() -> int:
    if "--documentation-tests" in sys.argv[1:]:
        print("\n".join(documentation_tests()))
    else:
        changed = [line.strip() for line in sys.stdin if line.strip()]
        print(f"documentation_only={'true' if documentation_only(changed) else 'false'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
