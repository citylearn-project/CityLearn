# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Dependabot watches every file that declares Python dependencies."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PYTHON_DEPENDENCY_FILES = ("pyproject.toml", "requirements.txt", "test_requirements.txt", "docs/requirements.txt")


def _pip_update() -> dict:
    updates = yaml.safe_load((ROOT / ".github/dependabot.yml").read_text(encoding="utf-8"))["updates"]
    pip = [update for update in updates if update["package-ecosystem"] == "pip"]
    assert len(pip) == 1

    return pip[0]


def _watching_directories(name: str) -> list:
    # Dependabot reads the requirements files of a watched directory and of its immediate subfolders.
    update = _pip_update()
    watched = update.get("directories") or [update["directory"]]
    parent = (ROOT / name).parent.relative_to(ROOT).as_posix().lstrip(".")
    covering = {"/" + parent}

    if parent:
        covering.add("/" + parent.rpartition("/")[0])

    return [directory for directory in watched if directory in covering]


def test_dependabot_watches_every_python_dependency_file_once():
    # A file that two watched directories cover gets two pull requests for the same update.
    for name in PYTHON_DEPENDENCY_FILES:
        assert (ROOT / name).is_file(), name
        assert len(_watching_directories(name)) == 1, name


def test_dependabot_keeps_requirements_as_ranges():
    # `increase-if-necessary` leaves a range alone while it allows the new release, so the library keeps wide ranges.
    assert _pip_update()["versioning-strategy"] == "increase-if-necessary"


def test_workflows_install_only_requirements_files_that_dependabot_watches():
    workflows = "\n".join(path.read_text(encoding="utf-8") for path in sorted((ROOT / ".github/workflows").glob("*.yml")))
    installed = set(re.findall(r"-r\s+([\w./-]*requirements[\w.-]*\.txt)", workflows))

    assert installed
    assert installed <= set(PYTHON_DEPENDENCY_FILES)
