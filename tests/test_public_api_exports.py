# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Regression tests for public top-level, comparison and agent exports (#518)."""

import importlib
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_top_level_exports_and_all():
    import citylearn
    from citylearn import (
        CityLearnEnv,
        MultiCommunityEnv,
        __version__,
        compare_exports,
        compare_manifests,
    )
    import citylearn.citylearn
    import citylearn.comparison
    import citylearn.internal.comparison
    import citylearn.multi_community

    assert {
        "CityLearnEnv",
        "MultiCommunityEnv",
        "__version__",
        "compare_exports",
        "compare_manifests",
    } <= set(citylearn.__all__)
    assert isinstance(__version__, str) and __version__
    assert CityLearnEnv is citylearn.citylearn.CityLearnEnv
    assert MultiCommunityEnv is citylearn.multi_community.MultiCommunityEnv
    assert compare_exports is citylearn.comparison.compare_exports
    assert compare_exports is citylearn.internal.comparison.compare_exports
    assert compare_manifests is citylearn.comparison.compare_manifests
    assert compare_manifests is citylearn.internal.comparison.compare_manifests
    assert set(citylearn.comparison.__all__) == {"compare_exports", "compare_manifests"}
    assert compare_manifests({}, {})["status"] == "unknown"


@pytest.mark.parametrize(
    ("attr_name", "canonical_module"),
    [
        ("Agent", "citylearn.agents.base"),
        ("NoControlAgent", "citylearn.agents.base"),
        ("BusinessAsUsualAgent", "citylearn.agents.baseline"),
        ("RBCBasicPolicy", "citylearn.agents.baseline"),
        ("RBCSmartPolicy", "citylearn.agents.baseline"),
        ("RBCCommunityPolicy", "citylearn.agents.baseline"),
        ("ZeroActionAgent", "citylearn.agents.baseline"),
        ("RBC", "citylearn.agents.rbc"),
        ("HourRBC", "citylearn.agents.rbc"),
        ("BasicRBC", "citylearn.agents.rbc"),
        ("OptimizedRBC", "citylearn.agents.rbc"),
        ("BasicBatteryRBC", "citylearn.agents.rbc"),
    ],
)
def test_agents_package_exports(attr_name: str, canonical_module: str):
    import citylearn.agents as agents_pkg

    canonical = importlib.import_module(canonical_module)
    assert attr_name in agents_pkg.__all__
    assert getattr(agents_pkg, attr_name) is getattr(canonical, attr_name)


def test_mobility_package_exports():
    import citylearn.mobility as mobility
    from citylearn.mobility import MobilityInterface, MobilityProvider
    from citylearn.mobility import provider

    assert set(mobility.__all__) == {"MobilityInterface", "MobilityProvider"}
    assert MobilityInterface is provider.MobilityInterface
    assert MobilityProvider is provider.MobilityProvider


@pytest.mark.parametrize(
    "snippet",
    [
        "import sys, citylearn; assert 'citylearn.citylearn' not in sys.modules",
        "from citylearn import CityLearnEnv; assert CityLearnEnv.__name__ == 'CityLearnEnv'",
        "from citylearn import MultiCommunityEnv; assert MultiCommunityEnv.__name__ == 'MultiCommunityEnv'",
        "from citylearn import compare_exports, compare_manifests; assert compare_manifests({}, {})['status'] == 'unknown'",
        "from citylearn.comparison import compare_exports, compare_manifests; assert compare_manifests({}, {})['status'] == 'unknown'",
        "from citylearn.agents import Agent, BusinessAsUsualAgent, RBCBasicPolicy, RBCSmartPolicy, RBCCommunityPolicy, RBC, HourRBC",
    ],
)
def test_fresh_process_public_imports_avoid_circular_imports(snippet: str):
    result = subprocess.run(
        [sys.executable, "-c", snippet],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_public_comparison_docs_do_not_point_to_internal_module():
    api_doc = (ROOT / "docs/source/python_api.rst").read_text(encoding="utf-8")
    assert "citylearn.comparison" in api_doc
    assert "compare_manifests" in api_doc
    assert ":py:mod:`citylearn`" in api_doc

    for rel in ("docs/running_simulations.md",):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "citylearn.internal.comparison" not in text, rel
        assert "from citylearn.comparison import compare_exports" in text, rel
