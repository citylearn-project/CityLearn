# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""AGENTS.md names only paths, commands and sections that exist."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENTS = ROOT / "AGENTS.md"
# Build output that Git ignores, so a clean checkout does not have it.
BUILD_OUTPUT = {"docs/source/guides/", "docs/source/api/", "docs/build/"}
PATH = re.compile(r"`((?:\.github|citylearn|data|docs|examples|scripts|tests)/[\w./*-]*|[\w-]+\.(?:md|py|yml|ini|txt|toml))`")


def _headings(path: Path) -> set:
    anchors = set()

    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"#{1,6} (.+)", line)

        if match:
            anchors.add(re.sub(r"[^\w\- ]", "", match.group(1).strip().lower()).replace(" ", "-"))

    return anchors


def test_agent_guidelines_name_existing_paths():
    text = AGENTS.read_text(encoding="utf-8")
    names = set(PATH.findall(text))
    names |= set(re.findall(r"python (scripts/[\w./-]+\.py)", text))
    names |= set(re.findall(r"pytest -q (tests/[\w./-]+)", text))

    assert BUILD_OUTPUT <= names
    names -= BUILD_OUTPUT

    assert len(names) > 40

    for name in sorted(names):
        matches = list(ROOT.glob(name)) if "*" in name else [ROOT / name]
        located = [path for path in matches if path.exists()] or list(ROOT.rglob(name) if "/" not in name else [])
        assert located, name


def test_agent_guidelines_link_to_existing_sections():
    text = AGENTS.read_text(encoding="utf-8")
    links = re.findall(r"\]\(([\w./-]+\.md)(?:#([\w-]+))?\)", text)

    assert links

    for target, anchor in links:
        assert (ROOT / target).is_file(), target

        if anchor:
            assert anchor in _headings(ROOT / target), f"{target}#{anchor}"


def test_agent_guidelines_name_existing_code():
    text = AGENTS.read_text(encoding="utf-8")

    for module, name in (
        ("citylearn/citylearn.py", "class CityLearnEnv"),
        ("citylearn/internal/versions.py", "def parse_version"),
        ("citylearn/internal/scalars.py", "def as_float"),
        ("citylearn/internal/scalars.py", "def clip_scalar"),
        ("citylearn/internal/optional_dependencies.py", "def missing_dependency"),
    ):
        assert name.split()[-1] in text, name
        assert name in (ROOT / module).read_text(encoding="utf-8"), name

    assert "--update-snapshots" in (ROOT / "scripts/audit/run_full_audit.py").read_text(encoding="utf-8")
    assert "use_real_dataset_resolution" in (ROOT / "pytest.ini").read_text(encoding="utf-8")
