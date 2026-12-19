# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Executable onboarding examples and documentation/source consistency."""

import ast
import importlib.util
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def python_blocks(path):
    return re.findall(r"```python\n(.*?)\n```", path.read_text(encoding="utf-8"), re.S)


def test_readme_matches_runnable_example():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert python_blocks(ROOT / "README.md") == [
        (ROOT / "examples/first_simulation.py").read_text(encoding="utf-8").strip()
    ]
    assert "releases.md" not in readme
    assert "Current source release:" not in readme
    assert (ROOT / "assets/images/citylearn-v3-overview.png").is_file()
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


def test_feature_examples_are_public():
    content = (ROOT / "docs/features.md").read_text(encoding="utf-8")
    for name in re.findall(r"`(citylearn_[a-z0-9_]+)`", content):
        assert (ROOT / "data/datasets" / name / "schema.json").is_file(), name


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


@pytest.mark.parametrize("central_agent", [False, True])
def test_custom_controller_and_reward(central_agent, monkeypatch, tmp_path):
    from examples.custom_controller import GridImportReward, run

    monkeypatch.chdir(tmp_path)
    kpis = run(central_agent=central_agent)
    assert "district_cost_total_control_eur" in set(kpis["cost_function"])
    reward = GridImportReward({"central_agent": central_agent})
    observations = [
        {"net_electricity_consumption": 2.0},
        {"net_electricity_consumption": -1.0},
    ]
    assert reward.calculate(observations) == ([-2.0] if central_agent else [-2.0, 0.0])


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
    assert "\n   installation\n   quickstart\n   getting_help\n" in menu["get_started"]
    assert "guides/baselines" in menu["how_it_works"]
    assert "\n   kpis\n" in menu["how_it_works"]
    assert "guides/features" in menu["features"]
    assert "\n   ui\n" in menu["how_to"]
    assert "guides/dataset_catalogue" in menu["datasets"]
    assert "guides/dataset_catalogue" not in menu["reference"]
    assert "guides/schema_reference" in menu["reference"]
    assert "\n   contributing\n   guides/developer_guide\n" in menu["contribute"]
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
    assert "assets/images/citylearn-operation.png" in index
    assert "CityLearn v3" not in index.split(".. _cite-citylearn:")[0]
    assert index.count("literalinclude:: references.bib") == 1
    assert ":doc:`citing`" in index
    assert "assets/images/dr.jpg" not in index
    overview = (ROOT / "docs/source/overview/index.rst").read_text(encoding="utf-8")
    assert "Core concepts\n=============" in overview
    assert ".. _overview:" in overview
    assert ".. figure:: ../../../assets/images/dr.jpg" in overview
    assert ".. figure:: ../../../assets/images/citylearn-v3-overview.png" in overview
    assert (ROOT / "assets/images/dr.jpg").is_file()
    ui = (ROOT / "docs/source/ui.rst").read_text(encoding="utf-8")
    for text in ("Create Schema", "v2.5.0", "/admin/help", "schema-structure.png"):
        assert text not in ui
    for text in ("Choose folders", "Timeseries", "KPIs", "Compare baseline"):
        assert text in ui
    for name in ("v3-timeseries.png", "v3-scorecard.png"):
        assert (ROOT / "docs/source/_static/ui" / name).is_file()


def test_entry_page_cards_point_to_pages_and_icons_that_exist():
    source = ROOT / "docs/source"
    guides = {path.stem for path in (ROOT / "docs").glob("*.md")} | {"dataset_catalogue"}
    cards = 0
    for page in ("index", "get_started", "how_it_works", "features", "datasets", "how_to", "reference", "contribute", "project"):
        text = (source / f"{page}.rst").read_text(encoding="utf-8")
        for block in text.split(".. citylearn-cards::")[1:]:
            for line in block.split("\n\n", 2)[1].splitlines():
                fields = [field.strip() for field in line.split("|")]
                assert len(fields) in (3, 4), line
                target = fields[0].split("#")[0]
                if target.startswith("guides/"):
                    assert target.removeprefix("guides/") in guides, line
                else:
                    assert (source / f"{target}.rst").is_file(), line
                if len(fields) == 4:
                    assert (source / "_static/icons" / f"{fields[3]}.png").is_file(), line
                cards += 1
    assert cards >= 40


@pytest.mark.parametrize("name", ["pv-storage-flow", "ev-service-window"])
def test_feature_diagrams(name):
    path = ROOT / "assets/images" / (name + ".svg")
    svg = ET.parse(path).getroot()
    assert svg.find("{http://www.w3.org/2000/svg}title") is not None
    assert f"../assets/images/{name}.svg" in (ROOT / "docs/features.md").read_text(encoding="utf-8")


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
    rows = [line.split() for line in text.strip().splitlines()[1:]]
    return {name: float(value) for name, value in rows}


@pytest.mark.parametrize("example", ["first_simulation", "compare_with_business_as_usual"])
def test_quickstart_examples_print_the_documented_output(example, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    exec(compile((ROOT / "examples" / (example + ".py")).read_text(encoding="utf-8"), example + ".py", "exec"), {})
    documented = printed_values((ROOT / "examples" / (example + ".out")).read_text(encoding="utf-8"))
    printed = printed_values(capsys.readouterr().out)
    assert printed.keys() == documented.keys()
    for name, value in documented.items():
        assert printed[name] == pytest.approx(value, rel=1.0e-5, abs=1.0e-6), name
    quickstart = (ROOT / "docs/source/quickstart.rst").read_text(encoding="utf-8")
    assert f"../../examples/{example}.py" in quickstart
    assert f"../../examples/{example}.out" in quickstart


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
    assert rows["pt_rec_4"]["format"] == "Parquet (pyarrow)" and "community market" in rows["pt_rec_4"]["features"]
    assert "dynamic topology" in rows["citylearn_three_phase_dynamic_topology_demo"]["features"]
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
    settings = _synchronization_settings(ROOT / "docs/multi_community_reference.md", "## Synchronization Contract")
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
    for rel in ("README.md", "examples/first_simulation.py", "examples/first_simulation.out", "examples/rl_training.ipynb"):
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

    quickstart = (ROOT / "docs/source/quickstart.rst").read_text(encoding="utf-8")
    for column in ("cost_function", "value", "name", "level", *METADATA_COLUMNS):
        assert f"``{column}``" in quickstart


@pytest.mark.parametrize("rel", ["docs/portugal_rec_datasets.md"])
def test_portugal_rec_docs_clarify_contract_version_vs_edition(rel):
    text = (ROOT / rel).read_text(encoding="utf-8")
    assert "dataset_contract_version" in text
    assert "portugal-native-2023-2024-v3.3" in text
    assert "v3.4" in text


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("directory", ["docs"])
def test_community_market_modes_guide_examples(index, directory, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    blocks = python_blocks(ROOT / directory / "community_market_modes.md")
    assert len(blocks) == 3
    scope = {}
    try:
        exec(compile(blocks[index], "community_market_modes.md", "exec"), scope)
        assert "kpis" in scope
        assert "district_cost_community_market_savings_total_eur" in set(scope["kpis"]["cost_function"])
    finally:
        if "env" in scope:
            scope["env"].close()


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


GETTING_HELP_URL = "https://www.citylearn.net/getting_help.html"


def test_getting_help_page_is_linked_where_users_look_for_support():
    start = (ROOT / "docs/source/get_started.rst").read_text(encoding="utf-8")
    assert re.search(r"^ +getting_help$", start, flags=re.MULTILINE)
    assert ":doc:`getting_help`" in start
    assert GETTING_HELP_URL in (ROOT / "README.md").read_text(encoding="utf-8")
    config = yaml.safe_load((ROOT / ".github/ISSUE_TEMPLATE/config.yml").read_text(encoding="utf-8"))
    assert GETTING_HELP_URL in [link["url"] for link in config["contact_links"]]
    support = (ROOT / "SUPPORT.md").read_text(encoding="utf-8")
    assert GETTING_HELP_URL in support


def test_getting_help_page_names_the_issue_templates():
    templates = sorted((ROOT / ".github/ISSUE_TEMPLATE").glob("*.md"))
    names = [yaml.safe_load(path.read_text(encoding="utf-8").split("---")[1])["name"] for path in templates]
    assert names
    text = (ROOT / "docs/source/getting_help.rst").read_text(encoding="utf-8")
    assert [name for name in names if f"**{name}**" not in text] == []
