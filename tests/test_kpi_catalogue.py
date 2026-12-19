# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Every KPI name evaluate_v2() emits is in the KPI catalogue, and the catalogue pages are current (#326)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from citylearn.agents.baseline import RBCSmartPolicy
from citylearn.citylearn import CityLearnEnv
from citylearn.internal.kpi import CityLearnKPIService
from citylearn.internal.kpi_catalogue import expand, kpi_definitions
from citylearn.multi_community import MultiCommunityEnv

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "data" / "datasets"

# Together these emit every family: EVs and flexible appliances, phase limits and a community market, demand
# response, robustness events, dynamic topology, outages with LSTM thermal dynamics, and a portfolio.
SCENARIOS = (
    ("citylearn_challenge_2022_phase_all_plus_evs", 24, {"central_agent": True}),
    (
        "citylearn_three_phase_electrical_service_demo",
        24,
        {"district_electrical_service": {"enabled": True, "limits": {"import_kw": 20.0, "export_kw": 10.0}}},
    ),
    ("citylearn_challenge_2022_phase_all_plus_evs", 24, {"central_agent": True, "evaluation_window": {"enabled": True}}),
    ("citylearn_three_phase_electrical_service_demo", 24, {}),
    ("citylearn_challenge_2022_phase_all_demand_response", 24, {}),
    ("citylearn_challenge_2022_phase_all_robustness", 24, {}),
    ("citylearn_three_phase_dynamic_topology_demo", 48, {}),
    ("citylearn_challenge_2023_phase_1", 24, {}),
)


def _catalogue():
    spec = importlib.util.spec_from_file_location("kpi_catalogue", ROOT / "scripts" / "docs" / "kpi_catalogue.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _names(kpis):
    assert list(kpis.columns[:6]) == ["cost_function", "value", "name", "level", "unit", "description"]
    assert kpis[["unit", "description"]].notna().all().all()
    return {(name, level) for name, level in zip(kpis["cost_function"], kpis["level"])}


@pytest.fixture(scope="module")
def emitted(tmp_path_factory):
    """(name, level) of every row evaluate_v2() returns on the scenarios, with the BAU comparison."""
    import shutil
    import pandas as pd

    names = set()
    for dataset, steps, kwargs in SCENARIOS:
        env = CityLearnEnv(str(DATASETS / dataset / "schema.json"), episode_time_steps=steps, render_mode="none", **kwargs)
        try:
            agent = RBCSmartPolicy(env)
            observations, _ = env.reset(seed=0)
            while not env.terminated:
                observations, *_ = env.step(agent.predict(observations))
            names |= _names(env.evaluate_v2())
            if dataset == "citylearn_challenge_2022_phase_all_plus_evs":
                names |= _names(env.evaluate_v2(include_business_as_usual=False, include_battery_health_audit=True))
        finally:
            env.close()

    trip_dir = tmp_path_factory.mktemp("trip_replay") / "minute_ev_demo"
    shutil.copytree(ROOT / "tests" / "data" / "minute_ev_demo", trip_dir)
    charger_csv = trip_dir / "charger_1_1.csv"
    charger_df = pd.read_csv(charger_csv)
    charger_df["electric_vehicle_trip_energy_kwh"] = [10.0] + [np.nan] * (len(charger_df) - 1)
    charger_df.to_csv(charger_csv, index=False)

    trip_env = CityLearnEnv(str(trip_dir / "schema.json"), central_agent=True, episode_time_steps=4, render_mode="none")
    try:
        trip_env.reset(seed=0)
        while not trip_env.terminated:
            trip_env.step([np.zeros(space.shape, dtype="float32") for space in trip_env.action_space])
        names |= _names(trip_env.evaluate_v2())
    finally:
        trip_env.close()

    portfolio = MultiCommunityEnv(communities=[
        {
            "community_id": community_id,
            "schema": str(DATASETS / "citylearn_challenge_2022_phase_all_plus_evs" / "schema.json"),
            "weight": weight,
            "env_kwargs": {"central_agent": True, "episode_time_steps": 24, "render_mode": "none"},
        }
        for community_id, weight in (("a", 1.0), ("b", 2.0))
    ])
    try:
        portfolio.reset(seed=0)
        while not portfolio.terminated:
            portfolio.step({
                community_id: [np.zeros(space.shape, dtype="float32") for space in env.action_space]
                for community_id, env in portfolio.envs.items()
            })
        names |= _names(portfolio.evaluate_v2())
        names |= _names(portfolio.evaluate_v2(include_business_as_usual=False, include_battery_health_audit=True))
    finally:
        portfolio.close()

    trip_portfolio = MultiCommunityEnv(communities=[
        {
            "community_id": "standard",
            "schema": str(ROOT / "tests" / "data" / "minute_ev_demo" / "schema.json"),
            "weight": 1.0,
            "env_kwargs": {"central_agent": True, "episode_time_steps": 4, "render_mode": "none"},
        },
        {
            "community_id": "traced",
            "schema": str(trip_dir / "schema.json"),
            "weight": 1.0,
            "env_kwargs": {"central_agent": True, "episode_time_steps": 4, "render_mode": "none"},
        },
    ])
    try:
        trip_portfolio.reset(seed=0)
        while not trip_portfolio.terminated:
            trip_portfolio.step({
                community_id: [np.zeros(space.shape, dtype="float32") for space in env.action_space]
                for community_id, env in trip_portfolio.envs.items()
            })
        names |= _names(trip_portfolio.evaluate_v2())
    finally:
        trip_portfolio.close()

    from citylearn.agents.baseline import RBCMarketPolicy
    import json

    auction_schema = json.loads((DATASETS / "citylearn_challenge_2022_phase_all_plus_evs" / "schema.json").read_text(encoding="utf-8"))
    auction_schema["root_directory"] = str(DATASETS / "citylearn_challenge_2022_phase_all_plus_evs")
    auction_schema["community_market"] = {
        "enabled": True,
        "type": "uniform_double_auction",
        "attributes": {"price_step": 0.01, "bid_levels": 1},
    }
    auction_env = CityLearnEnv(auction_schema, central_agent=True, episode_time_steps=24, render_mode="none")
    try:
        market_agent = RBCMarketPolicy(auction_env)
        observations, _ = auction_env.reset(seed=0)
        while not auction_env.terminated:
            observations, *_ = auction_env.step(market_agent.predict(observations))
        names |= _names(auction_env.evaluate_v2())
    finally:
        auction_env.close()

    return names


def test_every_emitted_kpi_is_in_the_catalogue(emitted):
    catalogue = _catalogue()
    documented = catalogue.documented_names(catalogue.load())
    missing = sorted(
        name for name, level in emitted
        if (("district_" + name[len("portfolio_"):]) if level == "portfolio" else name) not in documented
    )
    assert not missing, (
        f"{len(missing)} KPI names are not in citylearn/misc/kpi_catalogue.yml; add them and run "
        f"python scripts/docs/kpi_catalogue.py: {missing[:20]}"
    )


def test_every_catalogued_kpi_is_emitted(emitted):
    catalogue = _catalogue()
    names = {name for name, level in emitted if level != "portfolio"}
    stale = sorted(set(catalogue.documented_names(catalogue.load())) - names)
    assert not stale, f"citylearn/misc/kpi_catalogue.yml lists names that no scenario emits: {stale[:20]}"


def test_scorecard_kpis_are_catalogued():
    catalogue = _catalogue()
    documented = catalogue.documented_names(catalogue.load())
    assert set(CityLearnKPIService.SCORECARD_DEFAULT_KPIS) <= set(documented)


def test_catalogue_pages_are_current():
    catalogue = _catalogue()
    families = catalogue.load()
    for language, path in catalogue.PAGES.items():
        assert path.read_text(encoding="utf-8") == catalogue.render(families, language), (
            f"{path.relative_to(ROOT)} is out of date; run python scripts/docs/kpi_catalogue.py"
        )


def test_catalogue_families_have_reference_sections():
    catalogue = _catalogue()
    for family in catalogue.load():
        for language, path in (("en", ROOT / "docs" / "kpis_reference.md"),):
            assert f"\n## {family['title'][language]}\n" in path.read_text(encoding="utf-8"), (family["id"], language)


def test_brace_patterns_expand():
    assert expand("a_{b,c}{,_d}_e") == ["a_b_e", "a_b_d_e", "a_c_e", "a_c_d_e"]
    assert expand("plain") == ["plain"]


def test_manifest_definitions_omit_unknown_extensions():
    name = "district_battery_total_throughput_kwh"
    definitions = kpi_definitions([name, "custom_extension"])
    assert list(definitions) == [name]
    assert definitions[name]["unit"] == "kWh"
    assert definitions[name]["description"]


def test_legacy_and_deprecated_rows_name_their_canonical_row():
    from citylearn.internal.kpi_catalogue import kpi_status, statuses, load

    status = statuses(load())
    for name, (value, replacement) in status.items():
        if value in ("legacy", "deprecated"):
            assert status[replacement] == ("canonical", None), name
    assert kpi_status("district_equity_distribution_gini_benefit_ratio") == (
        "deprecated", "district_equity_audit_positive_benefit_gini_ratio",
    )
    # Flexible appliances point to the audit (#433); their BAU comparison has no audit counterpart.
    assert kpi_status("building_deferrable_appliance_service_service_level_ratio") == (
        "legacy", "building_deferrable_appliance_audit_resolved_completion_ratio",
    )
    assert kpi_status("district_deferrable_appliance_service_service_level_business_as_usual_ratio") == (
        "current", None,
    )
    # The market alias is deprecated at district level only, where import_share exists.
    assert kpi_status("district_solar_self_consumption_community_market_local_share_of_demand_ratio")[0] == "deprecated"
    assert kpi_status("building_solar_self_consumption_community_market_local_share_of_demand_ratio")[0] == "current"
    assert kpi_status("portfolio_ev_performance_departure_success_feasible_ratio") == (
        "legacy", "portfolio_ev_departure_audit_target_service_feasible_ratio",
    )


def test_evaluate_v2_and_export_manifest_carry_the_status(tmp_path):
    import json

    schema = ROOT / "tests" / "data" / "minute_ev_demo" / "schema.json"
    env = CityLearnEnv(str(schema), central_agent=True, episode_time_steps=2, render_mode="none", random_seed=0,
                       render_directory=tmp_path, render_session_name="status")
    try:
        env.reset(seed=0)
        env.step([np.zeros(space.shape, dtype="float32") for space in env.action_space])
        kpis = env.evaluate_v2(include_business_as_usual=False)
        assert list(kpis.columns[:8]) == [
            "cost_function", "value", "name", "level", "unit", "description", "status", "replacement",
        ]
        rows = kpis.set_index(["name", "cost_function"])
        row = rows.loc[("District", "district_equity_distribution_gini_benefit_ratio")]
        assert (row["status"], row["replacement"]) == ("deprecated", "district_equity_audit_positive_benefit_gini_ratio")
        assert rows.loc[("District", "district_equity_audit_positive_benefit_gini_ratio"), "status"] == "canonical"
        assert set(kpis["status"]) <= {"current", "canonical", "legacy", "deprecated"}
        env.export_final_kpis(include_business_as_usual=False, export_business_as_usual_timeseries=False)
        manifest = json.loads((Path(env.new_folder_path) / "exported_kpis.manifest.json").read_text(encoding="utf-8"))
        definition = manifest["kpi_definitions"]["district_deferrable_appliance_service_completed_cycles_count"]
        assert definition["status"] == "legacy"
        assert definition["replacement"] == "district_deferrable_appliance_audit_completed_count"
    finally:
        env.close()
