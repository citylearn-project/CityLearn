# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Which CI jobs a pull request runs: the documentation tests alone, or everything."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/ci/change_scope.py"
SIMULATOR_JOBS = ("test", "test-lowest-deps", "test-windows", "install-smoke", "runtime-audit")


@pytest.fixture(scope="module")
def scope():
    spec = importlib.util.spec_from_file_location("change_scope_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def jobs() -> dict:
    return yaml.safe_load((ROOT / ".github/workflows/run_tests.yml").read_text(encoding="utf-8"))["jobs"]


@pytest.mark.parametrize("paths", [
    ["README.md"],
    ["docs/kpis_reference.md", "docs/source/index.rst"],
    ["docs/source/usage/new_page.rst", "examples/new_page.py", "tests/test_documentation_examples.py"],
    ["docs/source/_templates/layout.html", "scripts/ci/update_versions.py", ".github/workflows/sphinx.yml"],
])
def test_documentation_changes_run_the_documentation_tests_only(scope, paths):
    assert scope.documentation_only(paths)


@pytest.mark.parametrize("path", [
    "citylearn/citylearn.py",
    "citylearn/misc/kpi_catalogue.yml",
    "data/datasets/pt_rec_4/schema.json",
    "data/README.md",
    "pyproject.toml",
    "requirements.txt",
    "scripts/ci/change_scope.py",
    "tests/test_kpi_catalogue.py",
    ".github/workflows/run_tests.yml",
])
def test_one_other_file_runs_everything(scope, path):
    assert not scope.documentation_only(["docs/kpis_reference.md", path])


def test_no_changed_file_runs_everything(scope):
    assert not scope.documentation_only([])


def test_listed_documentation_files_exist(scope):
    assert [path for path in sorted(scope.DOCUMENTATION_FILES) if not (ROOT / path).is_file()] == []


def test_script_prints_the_workflow_output():
    result = subprocess.run(
        [sys.executable, str(SCRIPT)], input="docs/scorecard.md\ncitylearn/data.py\n",
        capture_output=True, text=True, check=True,
    )
    assert result.stdout == "documentation_only=false\n"


def test_documentation_tests_include_the_files_that_check_pages(scope):
    selected = scope.documentation_tests()

    assert {
        "tests/test_agent_guidelines.py", "tests/test_docs_versioning.py", "tests/test_documentation_examples.py",
        "tests/test_kpi_catalogue.py", "tests/test_schema_reference.py", "tests/test_version_compatibility_table.py",
    } <= set(selected)


def test_simulator_jobs_run_unless_only_the_documentation_changed(jobs):
    for name in SIMULATOR_JOBS:
        assert "scope" in jobs[name]["needs"], name
        assert jobs[name]["if"] == "needs.scope.outputs.documentation_only != 'true'", name
    assert jobs["documentation-tests"]["if"] == "needs.scope.outputs.documentation_only == 'true'"
    # The notebooks are part of the documentation, so they always run.
    assert "if" not in jobs["notebooks"]


def test_a_push_to_master_runs_everything(jobs):
    run = next(step["run"] for step in jobs["scope"]["steps"] if step.get("id") == "scope")

    assert 'if [ "$GITHUB_EVENT_NAME" = "pull_request" ]' in run
    assert "--no-renames" in run  # a file moved out of the simulator also counts as a change to it
    assert run.split("else", 1)[1].count('echo "documentation_only=false"') == 1
