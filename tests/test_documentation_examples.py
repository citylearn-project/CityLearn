# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Executable onboarding examples and documentation/source consistency."""

import ast
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import textwrap
import xml.etree.ElementTree as ET

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def python_blocks(path):
    return re.findall(r"```python\n(.*?)\n```", path.read_text(encoding="utf-8"), re.S)


def test_readme_sends_readers_to_the_documentation():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    # The README carries no example of its own: the tested examples are on the website.
    assert python_blocks(ROOT / "README.md") == []
    assert "python -m pip install citylearn" in readme
    for page in ("installation.html", "quickstart.html", "getting_help.html"):
        assert f"https://www.citylearn.net/{page}" in readme
    assert "https://www.bestpractices.dev/projects/18396" in readme
    assert "CityLearn v" not in readme
    assert "releases.md" not in readme
    assert "Current source release:" not in readme
    for image in re.findall(r"CityLearn/master/(assets/images/[\w.-]+)", readme):
        assert (ROOT / image).is_file(), image
    contributing = (ROOT / "docs/source/contributing.rst").read_text(encoding="utf-8")
    assert "Tiago Fonseca" in contributing
    assert "lead-developer" not in contributing
    assert "COMMITTERS.csv" in contributing


def test_first_simulation_and_scorecard(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    scope = {}
    exec(compile((ROOT / "examples/first_simulation.py").read_text(encoding="utf-8"), "first_simulation.py", "exec"), scope)
    assert scope["env"].time_step == 23
    assert scope["terminated"] or scope["truncated"]
    assert set(("cost_function", "value", "name", "level")) <= set(scope["kpis"].columns)
    from citylearn.internal.kpi import CityLearnKPIService
    assert set(CityLearnKPIService.SCORECARD_DEFAULT_KPIS) <= set(scope["kpis"]["cost_function"])
    for node in ast.walk(ast.parse(python_blocks(ROOT / "docs/scorecard.md")[0])):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "selected" for t in node.targets):
            assert set(ast.literal_eval(node.value)) <= set(scope["kpis"]["cost_function"])
    exec(compile(python_blocks(ROOT / "docs/scorecard.md")[0], "scorecard.md", "exec"), scope)
    assert (tmp_path / "scorecard.csv").is_file()
    assert len(scope["scorecard"]) == len(scope["selected"])


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("directory", ["docs"])
def test_running_guide_examples(index, directory, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    scope = {}
    try:
        exec(compile(python_blocks(ROOT / directory / "running_simulations.md")[index], "running_simulations.md", "exec"), scope)
        assert "env" in scope
    finally:
        if "env" in scope:
            scope["env"].close()


@pytest.mark.parametrize("directory", ["docs"])
def test_multi_community_example(directory, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    scope = {}
    exec(compile(python_blocks(ROOT / directory / "multi_community_reference.md")[0], "multi_community_reference.md", "exec"), scope)
    assert "portfolio" in set(scope["kpis"]["level"])
    assert scope["terminated"] or scope["truncated"]


FEATURE_PAGES = sorted((ROOT / "docs").glob("feature_*.md"))
# Page -> (dataset, building) that its schema excerpt is taken from; None when no public dataset has the feature.
FEATURE_EXCERPTS = {
    "feature_heating_cooling": ("citylearn_challenge_2023_phase_1", "Building_1"),
    "feature_photovoltaics": ("citylearn_challenge_2022_phase_all_plus_evs", "Building_1"),
    "feature_batteries": ("citylearn_challenge_2022_phase_all_plus_evs", "Building_1"),
    "feature_electric_vehicles": ("citylearn_challenge_2022_phase_all_plus_evs", None),
    "feature_flexible_appliances": ("citylearn_challenge_2022_phase_all_plus_evs", "Building_1"),
    "feature_escalators": None,
    "feature_prices_weather": ("citylearn_challenge_2022_phase_all_plus_evs", "Building_1"),
    "feature_electrical_limits": ("citylearn_three_phase_electrical_service_demo", "Building_15"),
    "feature_demand_response": ("citylearn_challenge_2022_phase_all_demand_response", None),
    "feature_several_communities": None,
    "feature_changing_members": ("citylearn_three_phase_dynamic_topology_demo", None),
    "feature_faults": ("citylearn_challenge_2022_phase_all_robustness", None),
    "feature_power_outages": ("citylearn_challenge_2023_phase_1", "Building_1"),
    "feature_time_resolution": ("citylearn_three_phase_electrical_service_demo_15s_parquet", None),
    "feature_energy_sharing": ("pt_rec_4", None),
}
# Every page of "What you can simulate" has these sections, in this order.
FEATURE_SECTIONS = ("## How it works", "## In the schema", "## What the controller sees and does", "## What it is not",
                    "## How it is measured", "## All the options", "## Next")


def _is_part_of(excerpt, actual, path=""):
    """Whether every key and value of a documentation excerpt is in the real schema (numbers within 1 %)."""
    if isinstance(excerpt, dict):
        assert isinstance(actual, dict), path
        for key, value in excerpt.items():
            assert key in actual, f"{path}.{key}"
            _is_part_of(value, actual[key], f"{path}.{key}")
    elif isinstance(excerpt, list):
        assert isinstance(actual, list) and len(actual) >= len(excerpt), path
        for index, value in enumerate(excerpt):
            _is_part_of(value, actual[index], f"{path}[{index}]")
    elif isinstance(excerpt, bool) or not isinstance(excerpt, (int, float)):
        assert excerpt == actual, path
    else:
        assert actual == pytest.approx(excerpt, rel=0.01), path


def test_feature_examples_are_public():
    assert {path.stem for path in FEATURE_PAGES} == set(FEATURE_EXCERPTS)
    for path in FEATURE_PAGES:
        for name in re.findall(r"`((?:citylearn|pt_rec)_[a-z0-9_]+)`", path.read_text(encoding="utf-8")):
            assert (ROOT / "data/datasets" / name / "schema.json").is_file(), (path.name, name)


@pytest.mark.parametrize("page", sorted(FEATURE_EXCERPTS))
def test_feature_page_shows_a_real_part_of_a_public_schema(page):
    text = (ROOT / "docs" / f"{page}.md").read_text(encoding="utf-8")
    headings = re.findall(r"^## .+$", text, flags=re.M)
    assert tuple(headings) == FEATURE_SECTIONS, (page, headings)
    source = FEATURE_EXCERPTS[page]
    blocks = re.findall(r"```json\n(.*?)```", text, flags=re.S)
    if source is None:
        return
    dataset, building = source
    assert f"`{dataset}`" in text
    schema = json.loads((ROOT / "data/datasets" / dataset / "schema.json").read_text(encoding="utf-8"))
    assert blocks, page
    _is_part_of(json.loads(blocks[0]), schema["buildings"][building] if building else schema)
    # The rows quoted from a requests or events file are rows of that file (printed results come later).
    for block in re.findall(r"```text\n(.*?)```", text.split("## How it is measured")[0], flags=re.S):
        lines = block.strip().splitlines()
        files = [path.read_text(encoding="utf-8") for path in (ROOT / "data/datasets" / dataset).glob("*.csv")]
        assert any(all(line in content for line in lines) for content in files), page


def test_feature_pages_name_kpis_that_exist_and_follow_each_other():
    from citylearn.internal.kpi_catalogue import kpi_entries, load

    names = set(kpi_entries(load()))
    for path in FEATURE_PAGES:
        for name in re.findall(r"`((?:district|building)_[a-z0-9_]+)`", path.read_text(encoding="utf-8")):
            if name.endswith(("_kwh", "_ratio", "_count", "_eur", "_kw", "_c")):
                assert name in names, (path.name, name)
    menu = (ROOT / "docs/source/features.rst").read_text(encoding="utf-8").split(".. toctree::")[1]
    order = [entry.split("<")[-1].rstrip(">").removeprefix("guides/") for entry in re.findall(r"^   (\S.*)$", menu, flags=re.M) if not entry.startswith(":")]
    assert "mobility_modes" not in order  # the traffic simulator page is under the how-to guides
    for current, following in zip(order, order[1:]):
        text = (ROOT / "docs" / f"{current}.md").read_text(encoding="utf-8")
        assert text.split("## Next")[1].count(f"({following}.md)") == 1, (current, following)


def test_kpi_family_pages_list_every_name_once_and_follow_the_menu():
    from citylearn.internal.kpi_catalogue import kpi_entries, load

    spec = importlib.util.spec_from_file_location("citylearn_guides", ROOT / "docs/source/_ext/citylearn_guides.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pages = module.kpi_family_pages()
    listed = [name for text in pages.values() for name in text.split("## Every name")[1].split("```text")[1].split("```")[0].split()]
    assert sorted(listed) == sorted(kpi_entries(load()))
    cards = (ROOT / "docs/source/kpis.rst").read_text(encoding="utf-8")
    titles = dict(re.findall(r"^   guides/(kpi_family_\w+) \| ([^|]+?) \|", cards, flags=re.M))
    sections = list(module.kpi_reference_sections(ROOT))
    order = sorted(titles, key=lambda page: sections.index(titles[page]))
    assert order == list(pages)
    # The family pages are reference pages: their menu is under the KPIs reference, in the order of its sections.
    toctree = module.kpi_family_toctree()
    assert re.findall(r"<(kpi_family_\w+)>", toctree) == order and ":hidden:" in toctree
    assert "kpi_family_" not in cards.split(".. toctree::")[1]
    reference = module.kpi_reference_sections(ROOT)
    for family in load():
        page = pages[f"kpi_family_{family['id']}"]
        # Every family page carries the formulas of its section of the KPI reference.
        assert "## How it is calculated" in page and reference[family["title"]["en"]].splitlines()[0] in page
    for current, following in zip(order, order[1:]):
        assert pages[current].split("## Next")[1].count(f"({following}.md)") == 1
        assert "## Older names" not in pages[current] or pages[current].index("## Older names") > pages[current].index("## The KPIs")


def test_core_concepts_example_prints_what_the_pages_show(capsys):
    """The Core concepts pages show parts of one example and of its output; both must stay true."""
    scope = {"__name__": "__main__"}
    exec(compile((ROOT / "examples/core_concepts.py").read_text(encoding="utf-8"), "core_concepts.py", "exec"), scope)
    assert capsys.readouterr().out == (ROOT / "examples/core_concepts.out").read_text(encoding="utf-8")
    source = (ROOT / "examples/core_concepts.py").read_text(encoding="utf-8")
    pages = ROOT / "docs/source/overview"
    # How CityLearn works reads in this order, and each page names the next one.
    order = ["environment", "schema", "observations", "actions", "agents", "reward_function", "baselines"]
    for page, following in zip(order, order[1:] + ["../kpis"]):
        text = (pages / f"{page}.rst").read_text(encoding="utf-8")
        assert text.rstrip().endswith(f":doc:`{following}`"), page
    for page, tag in (("schema", "schema"), ("environment", "environment"), ("observations", "observations"),
                      ("actions", "actions"), ("agents", "controller"), ("reward_function", "reward")):
        text = (pages / f"{page}.rst").read_text(encoding="utf-8")
        assert f":start-after: # [{tag}]" in text and f"# [{tag}]" in source and f"# [/{tag}]" in source, page
        assert "\nNext\n****\n" in text, page
    shown = "".join((pages / f"{p}.rst").read_text(encoding="utf-8") for p in ("schema", "environment", "observations", "actions", "reward_function"))
    for first in re.findall(r"core_concepts\.out\n   :language: text\n   :start-at: (.+)", shown):
        assert first in (ROOT / "examples/core_concepts.out").read_text(encoding="utf-8"), first


def test_schema_page_shows_a_real_part_of_the_get_started_schema():
    text = (ROOT / "docs/source/overview/schema.rst").read_text(encoding="utf-8")
    block = text.split(".. code-block:: json\n\n")[1].split("\n\n")[0]
    excerpt = json.loads("\n".join(line[3:] for line in block.splitlines()))
    schema = json.loads((ROOT / "data/datasets/citylearn_challenge_2022_phase_all_plus_evs/schema.json").read_text(encoding="utf-8"))
    _is_part_of(excerpt, schema)
    assert f"has {len(schema['buildings'])} buildings, {len(schema['observations'])}\nobservations" in text


def test_publications_summary_counts_the_studies_on_the_page():
    """The numbers at the top of the publications page are counted from its own lists."""
    page = (ROOT / "docs/source/publications.rst").read_text(encoding="utf-8")
    entries = {}
    for entry in re.split(r"\n(?=@\w+\{)", (ROOT / "docs/source/references.bib").read_text(encoding="utf-8")):
        match = re.match(r"@(\w+)\{([^,\s]+),", entry)
        if match:
            year = re.search(r"^\s*year\s*=\s*[{\"]?(\d{4})", entry, flags=re.M | re.I)
            entries[match.group(2).lower()] = (match.group(1).lower(), year.group(1) if year else None)
    studies = page.split("Studies using CityLearn\n")[1].split("Datasets and other references\n")[0]
    groups = re.findall(r":filter: key in \{(.*?)\}", studies, flags=re.S)
    keys = [key.strip().strip('"').lower() for group in groups for key in group.split(",") if key.strip()]
    assert len(keys) == len(set(keys)) and set(keys) <= set(entries)
    summary = page.split(".. usage-summary-start")[1].split(".. usage-summary-end")[0]
    types = [entries[key][0] for key in keys]
    for number, label in (
        (len(keys), "studies that use CityLearn"), (len(groups), "areas of application"),
        (types.count("article"), "journal articles"), (types.count("inproceedings"), "conference papers"),
    ):
        assert f"<strong>{number}</strong><span>{label}</span>" in summary
    for year in sorted({entries[key][1] for key in keys}):
        assert f"{year}: {sum(entries[key][1] == year for key in keys)}" in summary


def test_suggested_scorecard_and_baseline_ladder_name_real_things():
    from citylearn.agents import baseline
    from citylearn.internal.kpi import CityLearnKPIService

    kpis = (ROOT / "docs/source/kpis.rst").read_text(encoding="utf-8").split("A scorecard to start from")[1].split("citylearn-cards")[0]
    names = re.findall(r"``(district_[a-z0-9_]+)``", kpis)
    assert len(names) == 10 and set(names) <= set(CityLearnKPIService.SCORECARD_DEFAULT_KPIS)
    ladder = (ROOT / "docs/source/overview/baselines.rst").read_text(encoding="utf-8").split("From the simplest reference")[1].split("\nIn the KPIs\n")[0]
    agents = re.findall(r"`([A-Z]\w+)`", ladder)
    assert agents == ["BusinessAsUsualAgent", "RBCBasicPolicy", "RBCSmartPolicy", "RBCCommunityPolicy", "RBCMarketPolicy"]
    assert all(hasattr(baseline, agent) for agent in agents)


def test_a_one_second_time_step_runs(tmp_path):
    """The time-step page says that CityLearn runs down to one second."""
    import pandas as pd
    from citylearn.agents.baseline import BusinessAsUsualAgent
    from citylearn.citylearn import CityLearnEnv

    assert "| Shortest time step | 1 second |" in (ROOT / "docs/feature_time_resolution.md").read_text(encoding="utf-8")
    source, rows = ROOT / "data/datasets/citylearn_challenge_2022_phase_1", 120
    for path in source.glob("*.csv"):
        data = pd.read_csv(path).iloc[:rows].copy()
        if {"hour", "month"} <= set(data.columns):
            seconds = pd.Series(range(rows))
            data["hour"], data["minutes"], data["seconds"] = seconds // 3600 + 1, seconds // 60 % 60, seconds % 60
        data.to_csv(tmp_path / path.name, index=False)
    schema = json.loads((source / "schema.json").read_text(encoding="utf-8"))
    schema.update(seconds_per_time_step=1, simulation_start_time_step=0, simulation_end_time_step=rows - 1, root_directory=None)
    (tmp_path / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
    env = CityLearnEnv(str(tmp_path / "schema.json"), interface="entity")
    agent = BusinessAsUsualAgent(env)
    observations, _ = env.reset()
    steps = 0
    while not (env.terminated or env.truncated):
        observations, *_ = env.step(agent.predict(observations))
        steps += 1
    assert env.seconds_per_time_step == 1 and steps == rows - 1


def test_generated_scorecard_uses_runtime_selection():
    spec = importlib.util.spec_from_file_location("citylearn_guides", ROOT / "docs/source/_ext/citylearn_guides.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from citylearn.internal.kpi import CityLearnKPIService
    assert module.scorecard_names(ROOT) == CityLearnKPIService.SCORECARD_DEFAULT_KPIS


def test_website_guides_reach_the_shared_assets_and_omit_retired_datasets():
    spec = importlib.util.spec_from_file_location("citylearn_guides", ROOT / "docs/source/_ext/citylearn_guides.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = "# Guide\n\n![Figure](../assets/images/figure.png)\n"
    assert module.website_guide_content(source) == "# Guide\n\n![Figure](../../../assets/images/figure.png)\n"
    index = (ROOT / "docs/source/index.rst").read_text(encoding="utf-8")
    assert "guides/retired_datasets" not in index


def _markdown_anchors(path):
    """GitHub heading slugs of a Markdown file, ignoring fenced code."""
    anchors, seen, in_code = set(), {}, False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
            continue
        match = None if in_code else re.match(r"#{1,6} (.*)", line)
        if match:
            text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", match.group(1).strip().replace("`", "").lower())
            slug = re.sub(r"[^\w\- ]", "", text).replace(" ", "-")
            anchors.add(slug if slug not in seen else f"{slug}-{seen[slug]}")
            seen[slug] = seen.get(slug, 0) + 1
    return anchors


@pytest.mark.parametrize("path", sorted((ROOT / "docs").glob("*.md")), ids=lambda path: path.name)
def test_guide_links_resolve(path):
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if re.match(r"[a-z]+:", target):
            continue
        file, _, anchor = target.partition("#")
        destination = (path.parent / file).resolve() if file else path
        assert destination.exists(), target
        if anchor and destination.suffix == ".md":
            assert anchor in _markdown_anchors(destination), target


def test_custom_controller_beats_the_reference_and_serves_every_ev(monkeypatch, tmp_path, capsys):
    from examples.custom_controller import run

    monkeypatch.chdir(tmp_path)
    scorecard = run().set_index("cost_function")["value"]
    documented = printed_values((ROOT / "examples/custom_controller.out").read_text(encoding="utf-8"))
    printed = printed_values(capsys.readouterr().out)
    assert printed.keys() == documented.keys()
    for name, value in documented.items():
        assert printed[name] == pytest.approx(value, rel=1.0e-5, abs=1.0e-6), name
    # The page says: 90.40 against 127.66 euros, 37.25 less, about 29%, and every EV served.
    control = scorecard["district_cost_total_control_eur"]
    reference = scorecard["district_cost_total_business_as_usual_eur"]
    assert round(control, 2) == 90.40 and round(reference, 2) == 127.66
    assert round(reference - control, 2) == 37.25 and round(100 * (1 - control / reference)) == 29
    assert scorecard["district_ev_departure_audit_min_acceptable_service_feasible_ratio"] == 1.0
    guide = (ROOT / "docs/source/usage/custom_controller.rst").read_text(encoding="utf-8")
    for name in ("custom_controller.py", "custom_controller.out", "custom_reward.py", "custom_reward.out"):
        assert f"../../../examples/{name}" in guide


def test_get_started_examples_use_the_entity_interface():
    for name in ("first_simulation", "compare_with_business_as_usual", "custom_controller", "custom_reward"):
        text = (ROOT / "examples" / f"{name}.py").read_text(encoding="utf-8")
        assert 'interface="entity"' in text and "flat" not in text, name


@pytest.mark.parametrize("central_agent", [False, True])
def test_custom_reward(central_agent, monkeypatch, tmp_path, capsys):
    from examples.custom_reward import GridImportReward, run

    monkeypatch.chdir(tmp_path)
    rewards = run(central_agent=central_agent)
    assert len(rewards) == (1 if central_agent else 17)
    if not central_agent:
        assert capsys.readouterr().out == (ROOT / "examples/custom_reward.out").read_text(encoding="utf-8")
    reward = GridImportReward({"central_agent": central_agent})
    observations = [
        {"net_electricity_consumption": 2.0},
        {"net_electricity_consumption": -1.0},
    ]
    assert reward.calculate(observations) == ([-2.0] if central_agent else [-2.0, 0.0])


def test_a_week_gives_the_saving_that_read_results_states(monkeypatch, tmp_path):
    from citylearn.agents.baseline import RBCBasicPolicy
    from citylearn.citylearn import CityLearnEnv

    monkeypatch.chdir(tmp_path)
    env = CityLearnEnv(
        "citylearn_challenge_2022_phase_all_plus_evs", episode_time_steps=168, interface="entity", render_mode="none",
    )
    try:
        agent = RBCBasicPolicy(env)
        observations, _ = env.reset(seed=0)
        terminated = truncated = False
        while not (terminated or truncated):
            observations, _, terminated, truncated, _ = env.step(agent.predict(observations))
        scorecard = env.scorecard(level="district").set_index("cost_function")["value"]
    finally:
        env.close()
    saving = 1 - scorecard["district_cost_total_control_eur"] / scorecard["district_cost_total_business_as_usual_eur"]
    assert round(100 * saving) == 18
    assert "about 18% less" in (ROOT / "docs/source/read_results.rst").read_text(encoding="utf-8")


def printed_columns(text):
    """KPI name -> values of a printed table with one column for each run."""
    rows = [line.split() for line in text.strip().splitlines()[2:]]
    return {name: [float(value) for value in values] for name, *values in rows}


def test_ev_charging_example(monkeypatch, tmp_path, capsys):
    from examples.ev_charging import EV_KPIS, run

    monkeypatch.chdir(tmp_path)
    table = run()
    assert list(table.index) == EV_KPIS
    assert list(table.columns) == ["business_as_usual", "cheap_price_rule"]
    documented = printed_columns((ROOT / "examples/ev_charging.out").read_text(encoding="utf-8"))
    printed = printed_columns(capsys.readouterr().out)
    assert printed.keys() == documented.keys() == set(EV_KPIS)
    for name, values in documented.items():
        assert printed[name] == pytest.approx(values, rel=1.0e-5, abs=1.0e-3), name
    page = (ROOT / "docs/source/usage/ev_charging.rst").read_text(encoding="utf-8")
    assert "../../../examples/ev_charging.py" in page
    assert "../../../examples/ev_charging.out" in page
    assert page.rstrip().endswith(":doc:`../guides/feature_electric_vehicles`.")
    index = (ROOT / "docs/source/usage/index.rst").read_text(encoding="utf-8")
    assert "   * - :doc:`ev_charging`" in index
    assert "\n   ev_charging\n" in index


def test_ui_export_example(monkeypatch, tmp_path):
    import pandas as pd
    from examples.export_for_ui import run

    monkeypatch.chdir(tmp_path)
    output = run()
    assert output == tmp_path / "outputs/ui_exports/bau_48h"
    kpis = pd.read_csv(output / "exported_kpis.csv")
    assert {"KPI", "District", "Building_1"} <= set(kpis.columns)
    assert kpis["KPI"].str.contains("business_as_usual").any()
    community = pd.read_csv(output / "exported_data_community_ep0.csv")
    # reset() provides the initial state; 48 states produce 47 step exports.
    assert len(community) == 47
    assert any(output.glob("exported_data_building_*_ep0.csv"))


def test_documented_bau_defaults():
    from citylearn.agents.baseline import BusinessAsUsualAgent

    content = (ROOT / "docs/baselines.md").read_text(encoding="utf-8")
    rows = re.findall(r"\| `([a-z_]+)` \| `([^`]+)` \|", content)
    engine = BusinessAsUsualAgent.ENGINE_CLASS(
        {"algorithm": {"hyperparameters": dict(BusinessAsUsualAgent.DEFAULT_HYPERPARAMETERS)}}
    )
    assert len(rows) == 8
    for name, value in rows:
        assert ast.literal_eval(value) == getattr(engine, name)


def test_kpi_only_ui_export(tmp_path):
    import pandas as pd
    from citylearn.agents.baseline import BusinessAsUsualAgent
    from citylearn.citylearn import CityLearnEnv

    env = CityLearnEnv(
        "citylearn_challenge_2022_phase_all_plus_evs",
        episode_time_steps=4,
        render_mode="none",
        render_directory=tmp_path,
        render_session_name="kpi_only",
        random_seed=0,
    )
    try:
        agent = BusinessAsUsualAgent(env)
        observations, _ = env.reset(seed=0)
        while not env.terminated:
            observations, _, _, _, _ = env.step(agent.predict(observations))
        env.export_final_kpis(export_business_as_usual_timeseries=False)
        output = Path(env.new_folder_path)
        assert {path.name for path in output.iterdir()} == {
            "exported_kpis.csv", "exported_kpis.deferrable_service.json",
            "exported_kpis.manifest.json",
        }
        assert not list(output.glob("exported_data_*"))
        assert json.loads((output / "exported_kpis.manifest.json").read_text(encoding="utf-8"))
        assert "District" in pd.read_csv(output / "exported_kpis.csv").columns
    finally:
        env.close()


def test_navigation_and_current_ui():
    source = ROOT / "docs/source"
    index = (source / "index.rst").read_text(encoding="utf-8")
    sections = ["get_started", "how_it_works", "features", "datasets", "how_to", "reference", "contribute", "project"]
    assert re.findall(r"^   ([a-z_]+)$", index.split(".. toctree::")[1], flags=re.MULTILINE) == sections
    assert ":caption:" not in index
    assert "python -m pip install citylearn" in index
    menu = {name: (source / f"{name}.rst").read_text(encoding="utf-8").split(".. toctree::")[1] for name in sections}
    assert "\n   Home <self>\n   get_started\n" in index
    steps = "\n   installation\n   quickstart\n   read_results\n   usage/custom_controller\n   getting_help\n"
    assert steps in menu["get_started"]
    assert "overview/baselines" in menu["how_it_works"] and "guides/baselines" in menu["reference"]
    assert "guides/interfaces_flat_entity" in menu["reference"] and "rewards_reference" in menu["reference"]
    assert "\n   kpis\n" in menu["how_it_works"]
    assert "guides/feature_photovoltaics" in menu["features"] and "guides/feature_batteries" in menu["features"]
    assert "\n   other_simulators\n" in menu["how_to"]
    assert not (ROOT / "docs/features.md").exists()
    assert "\n   ui\n" in menu["how_to"]
    assert "guides/dataset_catalogue" in menu["datasets"]
    assert "guides/dataset_catalogue" not in menu["reference"]
    assert "guides/schema_reference" in menu["reference"]
    assert "\n   contributing\n   contributing_with_agents\n   guides/developer_guide\n" in menu["contribute"]
    assert "contributing" not in menu["project"]
    assert "\n   citing\n" in menu["project"]
    assert "publications" in menu["project"]
    assert all("guides/migration" not in text for text in menu.values())
    conf = (source / "conf.py").read_text(encoding="utf-8")
    assert "html_logo = '../../assets/images/citylearn-logo.svg'" in conf
    assert "'collapse_navigation': False" in conf
    for name in ("citylearn-logo.svg", "citylearn-operation.png"):
        assert (ROOT / "assets/images" / name).is_file()
    assert "publications" in index
    assert "assets/images/citylearn-v3-overview.png" in index
    assert "CityLearn v3" not in index.split(".. _cite-citylearn:")[0]
    assert index.count("literalinclude:: references.bib") == 1
    assert ":doc:`citing`" in index
    assert "assets/images/dr.jpg" not in index
    assert not (ROOT / "docs/source/overview/index.rst").exists()
    overview = (ROOT / "docs/source/overview/environment.rst").read_text(encoding="utf-8")
    assert ".. figure:: ../../../assets/images/citylearn-operation.png" in overview
    ui = (ROOT / "docs/source/ui.rst").read_text(encoding="utf-8")
    for text in ("Create Schema", "v2.5.0", "/admin/help", "schema-structure.png"):
        assert text not in ui
    for text in ("Choose folders", "Timeseries", "KPIs", "Compare baseline"):
        assert text in ui
    for name in ("v3-timeseries.png", "v3-scorecard.png"):
        assert (ROOT / "docs/source/_static/ui" / name).is_file()


def test_entry_page_cards_point_to_pages_and_icons_that_exist():
    source = ROOT / "docs/source"
    # Two guides are generated when the documentation is built.
    from citylearn.internal.kpi_catalogue import kpi_entries, load

    families = load()
    guides = {path.stem for path in (ROOT / "docs").glob("*.md")} | {"dataset_catalogue", "scorecard_kpi_names"}
    guides |= {f"kpi_family_{family['id']}" for family in families}
    # The KPI page has one card for each family of the catalogue, and states how many names and families there are.
    kpis = (source / "kpis.rst").read_text(encoding="utf-8")
    assert {f"guides/kpi_family_{family['id']}" for family in families} == set(re.findall(r"^   (guides/kpi_family_\w+) \|", kpis, flags=re.M))
    assert f"in {len(families)} families" in kpis and len(kpi_entries(families)) >= 1200 and "more than 1,200 KPI names" in kpis
    cards = 0
    for page in ("index", "get_started", "how_it_works", "kpis", "features", "datasets", "how_to", "reference", "contribute", "project"):
        text = (source / f"{page}.rst").read_text(encoding="utf-8")
        for block in text.split(".. citylearn-cards::")[1:]:
            for line in block.split("\n\n", 2)[1].splitlines():
                fields = [field.strip() for field in line.split("|")]
                assert len(fields) in (3, 4), line
                assert "``" not in line, f"cards show text as it is, without markup: {line}"
                target = fields[0].split("#")[0]
                if target.startswith("guides/"):
                    assert target.removeprefix("guides/") in guides, line
                else:
                    assert (source / f"{target}.rst").is_file(), line
                if len(fields) == 4:
                    assert (source / "_static/icons" / f"{fields[3]}.png").is_file(), line
                cards += 1
        if page != "index":
            # The cards of an entry page are its submenu: every page it lists, and no page of another section.
            folder = page.rpartition("/")[0]
            listed = {entry.split("<")[-1].rstrip(">").strip() for entry in re.findall(r"^   (\S.*)$", text.split(".. toctree::")[1], flags=re.MULTILINE) if not entry.startswith(":")}
            listed = {f"{folder}/{entry}" if folder else entry for entry in listed}
            shown = {line.split("|")[0].strip().split("#")[0] for block in text.split(".. citylearn-cards::")[1:] for line in block.split("\n\n", 2)[1].splitlines()}
            if page == "kpis":
                # The KPI family cards are an index into the reference: their menu is under the KPIs reference.
                shown = {target for target in shown if not target.startswith("guides/kpi_family_")}
            assert shown == listed, (page, shown ^ listed)
    assert cards >= 40


@pytest.mark.parametrize("name", ["pv-storage-flow", "ev-service-window", "mobility-modes-architecture"])
def test_feature_diagrams(name):
    path = ROOT / "assets/images" / (name + ".svg")
    svg = ET.parse(path).getroot()
    assert svg.find("{http://www.w3.org/2000/svg}title") is not None
    page = {
        "pv-storage-flow": "feature_batteries",
        "ev-service-window": "feature_electric_vehicles",
        "mobility-modes-architecture": "mobility_modes",
    }[name]
    assert f"../assets/images/{name}.svg" in (ROOT / "docs" / f"{page}.md").read_text(encoding="utf-8")


def test_load_environment_notebook(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    notebook = json.loads((ROOT / "examples/load_environment.ipynb").read_text(encoding="utf-8"))
    scope = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            code = "".join(cell["source"])
            if code.startswith("%pip"):
                continue
            exec(compile(code, "load_environment.ipynb", "exec"), scope)
            assert not cell["outputs"]
    assert Path(scope["schema_filepath"]).is_file()
    assert scope["env"].central_agent is True


@pytest.mark.parametrize("name", ["controller_examples", "load_environment", "cli", "rl_training", "rllib_training"])
def test_tutorials_have_no_stale_outputs(name):
    notebook = json.loads((ROOT / "examples" / f"{name}.ipynb").read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None


def test_v3_citation_added_alongside_v2():
    bibliography = (ROOT / "docs/source/references.bib").read_text(encoding="utf-8")
    entry = re.search(r"@misc\{fonseca2026citylearnv3,\n(.*?)\n\}", bibliography, re.S)
    assert entry is not None
    fields = dict(re.findall(r"^\s*(\w+)\s*=\s*\{(.*)\},?$", entry[1], re.M))
    assert fields["eprint"] == "2609.21570"
    assert fields["year"] == "2026"
    assert fields["url"] == "https://arxiv.org/abs/2609.21570"
    assert fields["author"].split(" and ") == [
        "Fonseca, Tiago", "Ferreira, Luis Lino", "Sousa, Armando",
        "Mohammadi, Ava", "Nagy, Zoltan",
    ]
    assert "@article{doi:10.1080/19401493.2024.2418813," in bibliography
    index = (ROOT / "docs/source/index.rst").read_text(encoding="utf-8")
    assert ":start-at: @misc{fonseca2026citylearnv3," in index
    assert "@article{doi:10.1080/19401493.2024.2418813," not in index
    citing = (ROOT / "docs/source/citing.rst").read_text(encoding="utf-8")
    assert ":start-at: @misc{fonseca2026citylearnv3," in citing
    assert ":start-at: @article{doi:10.1080/19401493.2024.2418813," in citing
    assert ":start-at: @inproceedings{10.1145/3360322.3360998," in citing
    assert not (ROOT / "docs/source/references.rst").exists()
    assert ".. bibliography::" in (ROOT / "docs/source/publications.rst").read_text(encoding="utf-8")
    assert "fonseca2026citylearnv3" in (ROOT / "docs/source/publications.rst").read_text(encoding="utf-8")


def test_citation_file_matches_the_bibliography():
    """GitHub builds its "Cite this repository" button from CITATION.cff."""
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert citation["cff-version"] == "1.2.0"
    assert {"message", "title", "authors"} <= set(citation)
    paper = citation["preferred-citation"]
    bibliography = (ROOT / "docs/source/references.bib").read_text(encoding="utf-8")
    entry = re.search(r"@misc\{fonseca2026citylearnv3,\n(.*?)\n\}", bibliography, re.S)[1]
    fields = dict(re.findall(r"^\s*(\w+)\s*=\s*\{(.*)\},?$", entry, re.M))
    authors = [f"{author['family-names']}, {author['given-names']}" for author in paper["authors"]]
    assert authors == fields["author"].split(" and ")
    assert paper["title"] == fields["title"].replace("{", "").replace("}", "")
    assert str(paper["year"]) == fields["year"]
    assert paper["url"] == fields["url"]
    assert paper["doi"].endswith(fields["eprint"])


def printed_values(text):
    """KPI name -> value of a printed `cost_function`/`value` table."""
    rows = [line.split() for line in text.strip().splitlines()]
    return {name: float(value) for name, value in rows if (name, value) != ("cost_function", "value")}


@pytest.mark.parametrize("example", ["first_simulation", "compare_with_business_as_usual"])
def test_quickstart_examples_print_the_documented_output(example, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    exec(compile((ROOT / "examples" / (example + ".py")).read_text(encoding="utf-8"), example + ".py", "exec"), {})
    documented = printed_values((ROOT / "examples" / (example + ".out")).read_text(encoding="utf-8"))
    printed = printed_values(capsys.readouterr().out)
    assert printed.keys() == documented.keys()
    for name, value in documented.items():
        assert printed[name] == pytest.approx(value, rel=1.0e-5, abs=1.0e-6), name
    page = {"first_simulation": "quickstart", "compare_with_business_as_usual": "read_results"}[example]
    guide = (ROOT / f"docs/source/{page}.rst").read_text(encoding="utf-8")
    assert f"../../examples/{example}.py" in guide
    assert f"../../examples/{example}.out" in guide


def test_energy_sharing_page_shows_the_example_that_runs(monkeypatch, tmp_path, capsys):
    example = ROOT / "examples/share_energy_in_the_community.py"
    documented_output = example.with_suffix(".out").read_text(encoding="utf-8")
    page = ROOT / "docs/feature_energy_sharing.md"
    assert python_blocks(page) == [example.read_text(encoding="utf-8").strip()]
    assert documented_output.rstrip() in page.read_text(encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    exec(compile(example.read_text(encoding="utf-8"), example.name, "exec"), {})
    documented = printed_values(documented_output)
    printed = printed_values(capsys.readouterr().out)
    assert printed.keys() == documented.keys()
    for name, value in documented.items():
        assert printed[name] == pytest.approx(value, rel=1.0e-5, abs=1.0e-6), name
    # The saving that the page states in words.
    assert documented["district_cost_community_market_savings_total_eur"] == pytest.approx(
        documented["district_cost_community_market_counterfactual_total_eur"]
        - documented["district_cost_community_market_settled_total_eur"]
    )


def test_portugal_page_shows_the_example_that_runs(monkeypatch, tmp_path, capsys):
    example = ROOT / "examples/load_portugal_rec.py"
    code = example.read_text(encoding="utf-8").split('"""', 2)[2].strip()
    page = (ROOT / "docs/portugal_rec_datasets.md").read_text(encoding="utf-8")
    assert python_blocks(ROOT / "docs/portugal_rec_datasets.md") == [code]
    documented = example.with_suffix(".out").read_text(encoding="utf-8")
    assert f"```text\n{documented}```" in page
    monkeypatch.chdir(tmp_path)
    exec(compile(example.read_text(encoding="utf-8"), example.name, "exec"), {})
    assert capsys.readouterr().out == documented


def test_scorecard_selects_the_default_rows_in_order():
    import pandas as pd
    from citylearn.citylearn import CityLearnEnv

    names = CityLearnEnv.SCORECARD_DEFAULT_KPIS
    kpis = pd.DataFrame({
        "cost_function": ["not_a_scorecard_kpi", names[1], names[0], names[0], "building_cost_total_control_eur"],
        "value": [1.0, 2.0, 3.0, 4.0, 5.0],
        "name": ["District", "District", "District", "District", "Building_1"],
        "level": ["district", "district", "district", "district", "building"],
    })
    # scorecard() only reads its argument, so it can be called on the class with any env instance.
    env = object.__new__(CityLearnEnv)
    selected = CityLearnEnv.scorecard(env, kpis)
    assert list(selected.columns) == list(kpis.columns)
    assert list(selected["cost_function"][:3]) == [names[0], names[0], names[1]]
    assert "not_a_scorecard_kpi" not in set(selected["cost_function"])
    assert set(CityLearnEnv.scorecard(env, kpis, level="building")["level"]) == {"building"}
    with pytest.raises(ValueError):
        CityLearnEnv.scorecard(env, kpis, level="portfolio")
    with pytest.raises(TypeError):
        CityLearnEnv.scorecard(env, kpis, include_business_as_usual=False)


def test_dataset_catalogue_lists_every_public_dataset():
    spec = importlib.util.spec_from_file_location("citylearn_guides", ROOT / "docs/source/_ext/citylearn_guides.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = {row["name"]: row for row in module.dataset_catalogue_rows(ROOT)}
    assert set(rows) == {path.parent.name for path in (ROOT / "data/datasets").glob("*/schema.json")}
    plus_evs = rows["citylearn_challenge_2022_phase_all_plus_evs"]
    assert (plus_evs["buildings"], plus_evs["evs"], plus_evs["step"], plus_evs["format"]) == (17, 8, "1 h", "CSV")
    assert {"EVs", "flexible appliances", "batteries"} <= set(plus_evs["features"])
    assert rows["pt_rec_4"]["format"] == "Parquet (pyarrow)" and "energy sharing" in rows["pt_rec_4"]["features"]
    assert "members that change" in rows["citylearn_three_phase_dynamic_topology_demo"]["features"]
    assert "equipment that changes" in rows["citylearn_three_phase_dynamic_assets_only_demo"]["features"]
    assert rows["citylearn_three_phase_dynamic_assets_only_demo"]["buildings"] == 17
    assert "demand response" in rows["citylearn_challenge_2022_phase_all_demand_response"]["features"]
    assert "power outages" in rows["citylearn_challenge_2023_phase_1"]["features"]
    page = module.dataset_catalogue(ROOT)
    assert all(f"| `{name}` |" in page for name in rows)


ENTITY_MAP_PAGES = [
    "docs/interfaces_flat_entity.md", "docs/actions_reference.md",
]


@pytest.fixture(scope="module")
def plus_evs_entity_env():
    from citylearn.citylearn import CityLearnEnv
    env = CityLearnEnv(
        str(ROOT / "data/datasets/citylearn_challenge_2022_phase_all_plus_evs/schema.json"),
        interface="entity", simulation_start_time_step=0, simulation_end_time_step=3, episode_time_steps=4,
    )
    try:
        yield env
    finally:
        env.close()


@pytest.mark.parametrize("page", ENTITY_MAP_PAGES)
def test_documented_entity_action_map_ids_run(page, plus_evs_entity_env):
    """The entity "map" examples use real ids (``<building>/<device>``) that the parser accepts."""
    blocks = [block for block in python_blocks(ROOT / page) if '"map"' in block]
    assert blocks, page
    env = plus_evs_entity_env
    for block in blocks:
        scope = {}
        exec(compile(block, page, "exec"), scope)
        action_map = scope["actions"]["map"]
        for key in action_map:
            kind, entity_id = key.split(":", 1)
            assert entity_id in env.entity_specs["actions"][kind]["ids"], (page, key)
        env.reset()
        env.step(scope["actions"])


def test_markdown_tables_are_not_split_by_blank_lines():
    """A blank line inside a table turns the rows after it into plain text."""
    separator = re.compile(r"^\|\s*:?-{3,}")
    problems = []
    for path in sorted((ROOT / "docs").rglob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        fenced = False
        for index, line in enumerate(lines):
            if line.startswith("```"):
                fenced = not fenced
            if fenced or index < 2:
                continue
            if line.startswith("|") and not lines[index - 1].strip() and lines[index - 2].startswith("|"):
                following = lines[index + 1] if index + 1 < len(lines) else ""
                if not separator.match(following):
                    problems.append(f"{path.relative_to(ROOT)}:{index + 1}")
    assert problems == []


def _synchronization_settings(path, heading):
    section = path.read_text(encoding="utf-8").split(heading, 1)[1].split("\n## ", 1)[0]
    return [re.findall(r"`([a-z_]+)`", line) for line in section.splitlines() if line.startswith("| ")][1:]


def test_multi_community_synchronization_table_lists_the_evaluation_window():
    settings = _synchronization_settings(ROOT / "docs/multi_community_reference.md", "## Synchronization contract")
    assert ["evaluation_window"] in settings


@pytest.mark.parametrize("page, portfolio", [
    ("docs/kpis_reference.md", "**Portfolio.**"),
])
def test_kpi_reference_sections_are_whole(page, portfolio):
    """Each KPI family has one portfolio paragraph, and every heading starts a new block."""
    lines = (ROOT / page).read_text(encoding="utf-8").splitlines()
    fenced = False
    sections = {}
    current = None
    for index, line in enumerate(lines):
        if line.startswith("```"):
            fenced = not fenced
        if fenced:
            continue
        if line.startswith("#"):
            assert index == 0 or not lines[index - 1].strip(), f"{page}:{index + 1} heading without a blank line"
        if line.startswith("## "):
            current = line
        if line.startswith(portfolio):
            sections[current] = sections.get(current, 0) + 1
    assert sections
    assert {name: count for name, count in sections.items() if count > 1} == {}


@pytest.mark.parametrize("directory", ["docs"])
def test_comparison_example_pairs_runs_with_an_experiment_identity(directory, monkeypatch, tmp_path, capsys):
    """compare_exports needs set_experiment_identity(); the documented example must pair its two runs."""
    monkeypatch.chdir(tmp_path)
    block = next(b for b in python_blocks(ROOT / directory / "running_simulations.md") if "compare_exports" in b)
    assert "set_experiment_identity(" in block
    scope = {}
    exec(compile(block, "running_simulations.md", "exec"), scope)
    report = scope["report"]
    assert (report["status"], report["missing_evidence"], report["mismatches"]) == ("paired", [], [])
    assert capsys.readouterr().out.strip() == "paired [] []"


@pytest.mark.parametrize("page", [
    "docs/running_simulations.md", "docs/schema_reference.md", "docs/source/python_api.rst",
])
def test_experiment_identity_is_documented(page):
    assert "set_experiment_identity" in (ROOT / page).read_text(encoding="utf-8")


def test_quickstart_examples_and_scorecard_use_canonical_kpis():
    legacy_ev = "ev_performance_departure_min_acceptable_feasible_ratio"
    canonical_ev = "district_ev_departure_audit_min_acceptable_service_feasible_ratio"
    for rel in ("examples/first_simulation.py", "examples/first_simulation.out", "examples/rl_training.ipynb"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert legacy_ev not in text, rel
        assert canonical_ev in text, rel

    legacy_appliance = "deferrable_appliance_service_service_level_ratio"
    canonical_appliance = "district_deferrable_appliance_audit_resolved_completion_ratio"
    for rel in ("docs/scorecard.md",):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert legacy_appliance not in text, rel
        assert canonical_appliance in text, rel


def test_entity_contract_and_bundles_docs_are_complete():
    from citylearn.internal.entity_interface import CityLearnEntityInterfaceService
    from citylearn.internal.entity_layout import EntityMetaSpace

    contract_rst = (ROOT / "docs/source/overview/entity_v1_contract.rst").read_text(encoding="utf-8")
    assert '"deferrable_appliance"' in contract_rst
    assert '"building_to_deferrable_appliance"' in contract_rst
    for key in EntityMetaSpace.REQUIRED_KEYS:
        assert f'"{key}"' in contract_rst

    expected_bundles = {
        CityLearnEntityInterfaceService.BASE_BUNDLE,
        *CityLearnEntityInterfaceService.DEFAULT_OBSERVATION_BUNDLES.keys(),
    }
    for rel in ("docs/interfaces_flat_entity.md",):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert '"seconds_per_time_step"' in text, rel
        for bundle in expected_bundles:
            assert f"`{bundle}`" in text, (rel, bundle)


def test_quickstart_documents_all_evaluate_v2_columns():
    from citylearn.internal.kpi_catalogue import METADATA_COLUMNS

    guide = (ROOT / "docs/source/read_results.rst").read_text(encoding="utf-8")
    for column in ("cost_function", "value", "name", "level", *METADATA_COLUMNS):
        assert f"``{column}``" in guide


@pytest.mark.parametrize("rel", ["docs/portugal_rec_datasets.md"])
def test_portugal_rec_docs_clarify_contract_version_vs_edition(rel):
    text = (ROOT / rel).read_text(encoding="utf-8")
    assert "dataset_contract_version" in text
    assert "portugal-native-2023-2024-v3.3" in text
    assert "v3.4" in text


def test_peer_to_peer_market_page_has_the_shape_of_the_other_feature_pages():
    text = (ROOT / "docs/community_market_modes.md").read_text(encoding="utf-8")
    assert tuple(re.findall(r"^## .+$", text, flags=re.M)) == FEATURE_SECTIONS
    assert text.startswith("# Peer-to-peer market\n")


def test_p2p_market_auction_example(monkeypatch, tmp_path):
    from examples.p2p_market_auction import run_custom_mechanism, run_uniform_double_auction

    monkeypatch.chdir(tmp_path)
    kpis, clearing_history = run_uniform_double_auction(episode_time_steps=25)
    assert len(clearing_history) == 24
    assert {
        "district_community_market_clearing_rate_ratio",
        "district_community_market_traded_volume_total_kwh",
        "district_cost_community_market_savings_total_eur",
    } <= set(kpis["cost_function"])

    custom_kpis = run_custom_mechanism(episode_time_steps=25, operator_fee_eur_per_kwh=0.01)
    op_balance = float(
        custom_kpis.loc[
            custom_kpis["cost_function"] == "district_cost_community_market_operator_balance_total_eur",
            "value",
        ].iloc[0]
    )
    assert op_balance >= 0.0


def test_p2p_market_page_shows_what_the_example_prints(monkeypatch, tmp_path, capsys):
    import runpy

    example = ROOT / "examples/p2p_market_auction.py"
    documented = printed_values(example.with_suffix(".out").read_text(encoding="utf-8"))
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(example), run_name="__main__")
    printed = printed_values(capsys.readouterr().out)
    assert printed.keys() == documented.keys()
    for name, value in documented.items():
        assert printed[name] == pytest.approx(value, rel=1.0e-5, abs=1.0e-6), name
    page = (ROOT / "docs/source/usage/p2p_market.rst").read_text(encoding="utf-8")
    assert page.count("literalinclude:: ../../../examples/p2p_market_auction.out") == 2


def test_changing_members_page_shows_what_the_example_prints(monkeypatch, tmp_path, capsys):
    import runpy

    example = ROOT / "examples/changing_members.py"
    output = example.with_suffix(".out").read_text(encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(example), run_name="__main__")
    assert capsys.readouterr().out == output
    page = (ROOT / "docs/source/usage/changing_members.rst").read_text(encoding="utf-8")
    assert page.count("literalinclude:: ../../../examples/changing_members.py") == 1
    assert page.count("literalinclude:: ../../../examples/changing_members.out") == 1


def test_read_kpis_page_shows_what_the_example_prints(monkeypatch, tmp_path, capsys):
    from examples.read_kpis import ROWS_TO_READ, run

    documented = (ROOT / "examples/read_kpis.out").read_text(encoding="utf-8").splitlines()
    monkeypatch.chdir(tmp_path)
    run()
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == len(documented)
    for printed_line, documented_line in zip(printed, documented):
        *name, value = printed_line.split() or [""]
        *documented_name, documented_value = documented_line.split() or [""]
        assert name == documented_name
        try:
            expected = float(documented_value)
        except ValueError:
            assert value == documented_value
        else:
            assert float(value) == pytest.approx(expected, rel=1.0e-5, abs=1.0e-6, nan_ok=True), name
    page = (ROOT / "docs/source/usage/read_kpis.rst").read_text(encoding="utf-8")
    assert "literalinclude:: ../../../examples/read_kpis.py" in page
    assert "literalinclude:: ../../../examples/read_kpis.out" in page
    assert all(f"``{name}``" in page for name in ROWS_TO_READ)


def test_mobility_modes_examples_run_without_sumo(monkeypatch, tmp_path, capsys):
    page = (ROOT / "docs/mobility_modes.md").read_text(encoding="utf-8")
    charger_files, recorded, _ = python_blocks(ROOT / "docs/mobility_modes.md")
    monkeypatch.chdir(tmp_path)

    exec(compile(charger_files, "mobility_modes.md", "exec"), {})
    printed = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert len(printed) == 8
    assert all(0 < int(hours) <= 167 and float(energy_kwh) > 0.0 for _, hours, _, energy_kwh, _ in printed)

    recorded_part = page.split("\n## Live SUMO coupling\n")[0]
    stops, battery = re.findall(r"^```xml\n(.*?)^```", recorded_part, re.M | re.S)
    (tmp_path / "stops.xml").write_text(stops, encoding="utf-8")
    (tmp_path / "battery.xml").write_text(battery, encoding="utf-8")
    scope = {}
    exec(compile(recorded, "mobility_modes.md", "exec"), scope)
    documented = re.search(r"```text\n(electric_vehicle_charger_state.*?)```", page, re.S).group(1)
    assert (tmp_path / "charger_depot.csv").read_text(encoding="utf-8").startswith(documented)
    values = scope["kpis"].query("name == 'District'").set_index("cost_function")["value"]
    assert values["district_ev_energy_accounting_unserved_trip_energy_kwh"] == 0.0
    assert values["district_ev_total_charge_kwh"] > 0.0


def test_mobility_modes_page_shows_the_sumo_example():
    page = (ROOT / "docs/mobility_modes.md").read_text(encoding="utf-8")
    source = (ROOT / "examples/sumo_mobility.py").read_text(encoding="utf-8")
    assert (ROOT / "examples/sumo_mobility.out").read_text(encoding="utf-8") in page
    provider = re.search(r"^class SumoParking:.*?(?=^\S)", source, re.M | re.S).group(0)
    live = python_blocks(ROOT / "docs/mobility_modes.md")[2]
    assert provider in live
    compile(live, "mobility_modes.md", "exec")


def _sumo_program():
    """Path of the ``sumo`` program. Skips the test when SUMO or ``traci`` is missing."""
    pytest.importorskip("traci", reason="the live EV mobility example needs the sumo extra")
    from sumolib import checkBinary

    program = shutil.which(checkBinary("sumo"))
    if program is None:
        pytest.skip("the live EV mobility example needs SUMO")
    return Path(program)


def test_sumo_example_prints_what_the_page_shows(monkeypatch, tmp_path, capsys):
    def printed():
        # TraCI prints these lines while SUMO is still starting, so they depend on the computer.
        waiting = (" Retrying in ", "Could not connect to TraCI server at ")
        return "".join(line for line in capsys.readouterr().out.splitlines(True) if not line.startswith(waiting))

    _sumo_program()
    from examples.sumo_mobility import SCENARIO, run

    monkeypatch.chdir(tmp_path)
    run()
    assert printed() == (ROOT / "examples/sumo_mobility.out").read_text(encoding="utf-8")

    # The live example of the page runs on the scenario of the script, whose vehicle the page shows.
    page = (ROOT / "docs/mobility_modes.md").read_text(encoding="utf-8")
    assert textwrap.indent(SCENARIO["trips.rou.xml"], "   ") in page
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    exec(re.search(r'python -c "(import sumo_mobility; .*)"', page).group(1), {})
    live = python_blocks(ROOT / "docs/mobility_modes.md")[2]
    exec(compile(live, "mobility_modes.md", "exec"), {})
    assert printed() == page.split(live)[1].split("```text\n")[1].split("```")[0]


def test_mobility_provider_example_releases_the_vehicle_when_its_charging_ends(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(_sumo_program().parent), prepend=os.pathsep)
    from citylearn.data import DataSet
    from examples.sumo_mobility import CAPACITY_WH, DATASET, EV, LEAVE_SOC, START_WH, STEPS, write_scenario

    # The files that the page asks for: a scenario with the vehicle EV_1, and a schema with its external charger.
    monkeypatch.chdir(tmp_path)
    write_scenario(tmp_path)
    trips = tmp_path / "trips.rou.xml"
    trips.write_text(trips.read_text(encoding="utf-8").replace(EV, "EV_1"), encoding="utf-8")
    schema = DataSet().get_schema(DATASET)
    schema["simulation_end_time_step"] = STEPS
    schema["buildings"] = {"Building_1": schema["buildings"]["Building_1"]}
    schema["buildings"]["Building_1"]["chargers"]["charger_1_1"]["charger_simulation"] = {"source": "external"}
    battery = {"capacity": CAPACITY_WH / 1000, "nominal_power": 50, "initial_soc": START_WH / CAPACITY_WH}
    schema["electric_vehicles_def"] = {
        "EV_1": {"external": True, "battery": {"type": "citylearn.energy_model.Battery", "attributes": battery}}
    }
    (tmp_path / "schema.json").write_text(json.dumps(schema, default=str), encoding="utf-8")

    released_at_s = []

    def release(connection, soc, ac_kwh):
        if soc >= LEAVE_SOC and not released_at_s:
            released_at_s.append(connection.simulation.getTime())
            connection.vehicle.resume("EV_1")

    (example,) = python_blocks(ROOT / "docs/mobility_provider.md")
    assert 'SumoParking("scenario.sumocfg", report)' in example
    scope = {"release": release}
    exec(compile(example.replace('.sumocfg", report)', '.sumocfg", release)'), "mobility_provider.md", "exec"), scope)
    env = scope["env"]
    energy_kwh = env.buildings[0].electric_vehicle_chargers[0].electricity_consumption[: env.time_step]
    last_charging_step = max(step for step, energy in enumerate(energy_kwh) if energy > 0.0)
    assert released_at_s == [(last_charging_step + 1) * env.seconds_per_time_step]


GETTING_HELP_URL = "https://www.citylearn.net/getting_help.html"


def test_getting_help_page_is_linked_where_users_look_for_support():
    start = (ROOT / "docs/source/get_started.rst").read_text(encoding="utf-8")
    assert re.search(r"^ +getting_help$", start, flags=re.MULTILINE)
    assert re.search(r"^   getting_help \| Getting help \|", start, flags=re.MULTILINE)
    assert GETTING_HELP_URL in (ROOT / "README.md").read_text(encoding="utf-8")
    config = yaml.safe_load((ROOT / ".github/ISSUE_TEMPLATE/config.yml").read_text(encoding="utf-8"))
    assert GETTING_HELP_URL in [link["url"] for link in config["contact_links"]]
    support = (ROOT / "SUPPORT.md").read_text(encoding="utf-8")
    assert GETTING_HELP_URL in support


def test_questions_go_to_discussions():
    url = "https://github.com/citylearn-project/CityLearn/discussions/new?category=q-a"
    for path in ("docs/source/getting_help.rst", "SUPPORT.md", ".github/ISSUE_TEMPLATE/config.yml"):
        assert url in (ROOT / path).read_text(encoding="utf-8"), path
    assert not (ROOT / ".github/ISSUE_TEMPLATE/question.md").exists()


def test_home_page_and_readme_open_with_the_same_description():
    description = (
        "CityLearn is an open-source Gymnasium environment for energy coordination and demand response in buildings "
        "and energy communities, with PV, batteries, electric vehicles, thermostats, and flexible loads"
    )
    for path in ("README.md", "docs/source/index.rst"):
        text = " ".join((ROOT / path).read_text(encoding="utf-8").split())
        assert description in text, path


def test_getting_help_page_names_the_issue_templates():
    templates = sorted((ROOT / ".github/ISSUE_TEMPLATE").glob("*.md"))
    names = [yaml.safe_load(path.read_text(encoding="utf-8").split("---")[1])["name"] for path in templates]
    assert names
    text = (ROOT / "docs/source/getting_help.rst").read_text(encoding="utf-8")
    assert [name for name in names if f"**{name}**" not in text] == []
