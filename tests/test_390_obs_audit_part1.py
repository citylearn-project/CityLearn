"""Regression tests for CityLearn 3.9.0 PR3 (#525 Part 1: Priority 0 & Priority 1 audit fixes).

Every test is written to fail against the pre-fix parent commit (3f5b9175) and pass after
the corresponding Priority 0 (items 1, 2, 3, 8) or Priority 1 (items 9-18) fix.
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np
import pandas as pd
import pytest

from citylearn.base import EpisodeTracker
from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet, DeferrableApplianceSimulation, EscalatorSimulation
from citylearn.energy_model import DeferrableAppliance, Escalator
from citylearn.internal import observation_contract
from citylearn.internal.demand_response import CityLearnDemandResponseService
from citylearn.internal.entity_interface import CityLearnEntityInterfaceService
from private_access import entity_service

REPO_ROOT = Path(__file__).resolve().parents[1]
MINUTE_DATASET = REPO_ROOT / "tests" / "data" / "minute_ev_demo"


def _copy_minute_dataset(tmp_path: Path, name: str = "minute") -> Path:
    dest = tmp_path / name
    shutil.copytree(MINUTE_DATASET, dest)
    return dest


def _load_schema(dataset_dir: Path, *, interface: str = "entity", bundles: Mapping[str, bool] | None = None) -> Dict[str, Any]:
    schema = json.loads((dataset_dir / "schema.json").read_text(encoding="utf-8"))
    schema["root_directory"] = str(dataset_dir)
    schema["interface"] = interface
    if bundles is not None:
        schema["observation_bundles"] = {k: {"active": bool(v)} for k, v in bundles.items()}
    return schema


def _add_deferrable_to_schema(dataset_dir: Path, schema: Dict[str, Any], *, profile=None, earliest=0, latest=2) -> None:
    profile = [0.5] if profile is None else profile
    pd.DataFrame([{
        "profile_id": "standard",
        "duration_steps": len(profile),
        "total_energy_kwh": round(sum(profile), 12),
        "load_profile": json.dumps(profile),
    }]).to_csv(dataset_dir / "washer_cycle_profiles.csv", index=False)
    pd.DataFrame([{
        "cycle_id": "c1",
        "profile_id": "standard",
        "earliest_start_time_step": earliest,
        "latest_start_time_step": latest,
        "deadline_time_step": latest + len(profile),
        "priority": 0.8,
        "must_run": True,
    }]).to_csv(dataset_dir / "washer_flexibility_schedule.csv", index=False)
    schema["actions"]["deferrable_appliance"] = {"active": True}
    schema["buildings"]["Building_1"]["deferrable_appliances"] = {
        "washer": {
            "type": "citylearn.energy_model.DeferrableAppliance",
            "cycle_profiles_file": "washer_cycle_profiles.csv",
            "flexibility_schedule_file": "washer_flexibility_schedule.csv",
        }
    }


def _write_escalator_csv(dataset_dir: Path, n: int, *, passengers: float = 10.0, arriving: float = 1.0, departing: float = 3.0) -> None:
    pd.DataFrame({
        "time_step": range(n),
        "passengers_from_trains_15min": np.full(n, passengers * 0.8),
        "background_pedestrians_15min": np.full(n, passengers * 0.2),
        "passengers_expected_15min": np.full(n, passengers),
        "people_detected": np.ones(n) if passengers > 0 else np.zeros(n),
        "arriving_trains": np.full(n, arriving),
        "departing_trains": np.full(n, departing),
        "minutes_to_next_train": np.full(n, 5.0),
        "available": np.ones(n),
    }).to_csv(dataset_dir / "escalator.csv", index=False)


def _zero_entity_actions(env: CityLearnEnv) -> Dict[str, Any]:
    return {
        "tables": {
            name: np.zeros(space.shape, dtype=np.float32)
            for name, space in env.action_space["tables"].items()
        }
    }


def _table_val(env: CityLearnEnv, obs: Mapping[str, Any], table: str, feature: str, row: int = 0) -> float:
    col = env.entity_specs["tables"][table]["features"].index(feature)
    return float(obs["tables"][table][row, col])


def _write_events_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    cols = [
        "event_id", "module", "target_type", "target_id", "target_feature",
        "start_time_step", "end_time_step", "mode", "event_domain",
        "value", "std", "min_value", "max_value", "replacement_value", "delay_steps",
    ]
    df = pd.DataFrame(rows)
    for col in cols:
        if col not in df.columns:
            df[col] = ""
    df[cols].to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Priority 0, Item 1: Unconnected EV live SOC leak
# ---------------------------------------------------------------------------

def test_item01_unconnected_ev_masks_dynamic_telemetry_and_keeps_nameplate(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "ev_mask")
    charger_df = pd.read_csv(ds / "charger_1_1.csv")
    charger_df["electric_vehicle_charger_state"] = 3
    charger_df["electric_vehicle_id"] = ""
    charger_df["electric_vehicle_departure_time"] = -1
    charger_df["electric_vehicle_required_soc_departure"] = -0.1
    charger_df["electric_vehicle_estimated_arrival_time"] = -1
    charger_df["electric_vehicle_estimated_soc_arrival"] = -0.1
    charger_df.loc[1, "electric_vehicle_charger_state"] = 2
    charger_df.loc[1, "electric_vehicle_id"] = "Electric_Vehicle_1"
    charger_df.loc[1, "electric_vehicle_estimated_arrival_time"] = 1
    charger_df.loc[1, "electric_vehicle_estimated_soc_arrival"] = 0.65
    charger_df.loc[2:5, "electric_vehicle_charger_state"] = 1
    charger_df.loc[2:5, "electric_vehicle_id"] = "Electric_Vehicle_1"
    charger_df.loc[2:5, "electric_vehicle_departure_time"] = [4, 3, 2, 1]
    charger_df.loc[2:5, "electric_vehicle_required_soc_departure"] = 0.85
    charger_df.loc[2, "electric_vehicle_estimated_soc_arrival"] = 0.65
    charger_df.to_csv(ds / "charger_1_1.csv", index=False)

    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    env = CityLearnEnv(schema, episode_time_steps=6, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        assert _table_val(env, obs0, "ev", "soc") == pytest.approx(-0.1)
        assert _table_val(env, obs0, "ev", "soc_ratio") == pytest.approx(-0.1)
        assert _table_val(env, obs0, "ev", "energy_available_kwh") == pytest.approx(0.0)
        assert _table_val(env, obs0, "ev", "energy_to_full_kwh") == pytest.approx(0.0)
        assert _table_val(env, obs0, "ev", "battery_capacity_kwh") > 0.0
        assert _table_val(env, obs0, "ev", "depth_of_discharge_ratio") > 0.0
        assert _table_val(env, obs0, "ev", "soc_max_ratio") > 0.0
        assert env.observation_space["tables"]["ev"].contains(obs0["tables"]["ev"])

        obs1, *_ = env.step(_zero_entity_actions(env))
        assert _table_val(env, obs1, "ev", "soc") == pytest.approx(-0.1)
        assert _table_val(env, obs1, "ev", "soc_ratio") == pytest.approx(-0.1)
        assert _table_val(env, obs1, "ev", "energy_available_kwh") == pytest.approx(0.0)
        assert _table_val(env, obs1, "ev", "energy_to_full_kwh") == pytest.approx(0.0)
        assert env.observation_space["tables"]["ev"].contains(obs1["tables"]["ev"])

        obs2, *_ = env.step(_zero_entity_actions(env))
        assert _table_val(env, obs2, "ev", "soc") == pytest.approx(0.65)
        assert _table_val(env, obs2, "ev", "soc_ratio") == pytest.approx(0.65)
        assert _table_val(env, obs2, "ev", "energy_available_kwh") > 0.0
        assert _table_val(env, obs2, "ev", "energy_to_full_kwh") > 0.0
        assert env.observation_space["tables"]["ev"].contains(obs2["tables"]["ev"])
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Priority 0, Item 2: observation_contract.py hidden_faults bypasses
# ---------------------------------------------------------------------------

def test_item02_hidden_faults_fixes_aliases_and_blocks_derived_soc_leaks(tmp_path: Path):
    all_alias_pairs = set().union(*observation_contract.ALIASES)
    assert ("district", "net_power_kw") not in all_alias_pairs
    assert ("storage", "soc_ratio") not in all_alias_pairs
    assert ("district", "community_net_power_kw") in all_alias_pairs
    assert ("district", "community_net_energy_kwh_step") in all_alias_pairs
    assert ("district", "community_net_prev_1_kwh_step") in all_alias_pairs

    def _make_contract_env(sub: str, event: dict[str, Any], selected: dict[str, list[str]]):
        ds = _copy_minute_dataset(tmp_path, sub)
        events_path = ds / "events.csv"
        _write_events_csv(events_path, [event])
        schema = _load_schema(
            ds,
            bundles={
                "entity_core_electrical": True,
                "entity_community_operational": True,
                "entity_temporal_derived": True,
                "entity_forecasts_derived": True,
                "entity_forecasts_existing": True,
                "entity_action_feedback": True,
            },
        )
        schema["robustness"] = {
            "enabled": True,
            "events_file": "events.csv",
            "agent_observation_contract": {"mode": "hidden_faults", "features": selected},
        }
        return CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)

    with pytest.raises(ValueError, match="uncorrupted alternate"):
        _make_contract_env(
            "d_net",
            {"event_id": "e1", "module": "observation", "target_type": "district", "target_id": "*",
             "target_feature": "community_net_power_kw", "start_time_step": 0, "end_time_step": 2, "mode": "noise", "std": 0.1},
            {"district": ["community_net_energy_kwh_step"]},
        )

    with pytest.raises(ValueError, match="uncorrupted alternate"):
        _make_contract_env(
            "b_net_prev",
            {"event_id": "e2", "module": "observation", "target_type": "building", "target_id": "*",
             "target_feature": "net_electricity_consumption", "start_time_step": 0, "end_time_step": 2, "mode": "bias", "value": 0.5},
            {"building": ["net_energy_prev_1_kwh_step"]},
        )

    with pytest.raises(ValueError, match="uncorrupted alternate"):
        _make_contract_env(
            "s_soc_avail",
            {"event_id": "e3", "module": "observation", "target_type": "storage", "target_id": "*",
             "target_feature": "soc", "start_time_step": 0, "end_time_step": 2, "mode": "missing"},
            {"storage": ["available_charge_power_kw"]},
        )
    with pytest.raises(ValueError, match="uncorrupted alternate"):
        _make_contract_env(
            "s_soc_flex",
            {"event_id": "e4", "module": "observation", "target_type": "storage", "target_id": "*",
             "target_feature": "soc", "start_time_step": 0, "end_time_step": 2, "mode": "missing"},
            {"building": ["flexible_energy_to_full_kwh"]},
        )
    with pytest.raises(ValueError, match="uncorrupted alternate"):
        _make_contract_env(
            "ev_soc_avail",
            {"event_id": "e5", "module": "observation", "target_type": "ev", "target_id": "*",
             "target_feature": "soc", "start_time_step": 0, "end_time_step": 2, "mode": "missing"},
            {"charger": ["available_charge_power_kw"]},
        )

    with pytest.raises(ValueError, match="equivalent measurement channels"):
        _make_contract_env(
            "d_imp_twins",
            {"event_id": "e6", "module": "observation", "target_type": "building", "target_id": "*",
             "target_feature": "non_shiftable_load", "start_time_step": 0, "end_time_step": 2, "mode": "noise", "std": 0.1},
            {"district": ["community_import_power_kw", "community_import_energy_kwh_step"]},
        )


def test_item02_asset_telemetry_unavailability_masks_dynamic_edges(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "edge_mask")
    events_path = ds / "events.csv"
    _write_events_csv(
        events_path,
        [{
            "event_id": "charger_down",
            "module": "asset",
            "target_type": "charger",
            "target_id": "*",
            "target_feature": "telemetry",
            "start_time_step": 0,
            "end_time_step": 0,
            "mode": "unavailable",
        }],
    )
    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    schema["robustness"] = {
        "enabled": True,
        "events_file": "events.csv",
        "agent_observation_contract": {"mode": "hidden_faults", "features": {"building": ["non_shiftable_load"]}},
    }
    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        assert np.all(obs0["edges"]["charger_to_ev_connected_mask"] == 0.0)
        assert np.all(obs0["edges"]["charger_to_ev_connected"] == -1)
        assert env.observation_space["edges"].contains(obs0["edges"])

        obs1, *_ = env.step(_zero_entity_actions(env))
        assert np.any(obs1["edges"]["charger_to_ev_connected_mask"] == 1.0)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Priority 0, Item 3: entity_forecasts_existing config bypass
# ---------------------------------------------------------------------------

def test_item03_forecasts_existing_respects_active_false_in_schema(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "fc_bypass")
    schema = _load_schema(ds, bundles={"entity_forecasts_existing": True})
    schema["observations"]["outdoor_dry_bulb_temperature_predicted_1"] = {"active": False, "shared_in_central_agent": True}
    schema["observations"]["electricity_pricing_predicted_1"] = {"active": False, "shared_in_central_agent": True}
    schema["observations"]["electricity_pricing_predicted_2"] = {"active": True, "shared_in_central_agent": True}
    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        district_features = env.entity_specs["tables"]["district"]["features"]
        assert "outdoor_dry_bulb_temperature_predicted_1" not in district_features
        assert "electricity_pricing_predicted_1" not in district_features
        assert "electricity_pricing_predicted_2" in district_features
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Priority 0, Item 8: Broken / always-zero columns
# ---------------------------------------------------------------------------

def test_item08a_escalator_service_counters_read_settled_t_minus_1():
    sim = EscalatorSimulation.from_dataframe(pd.DataFrame({
        "time_step": [0, 1, 2, 3],
        "passengers_from_trains_15min": [10.0, 0.0, 0.0, 0.0],
        "background_pedestrians_15min": [2.0, 0.0, 0.0, 0.0],
        "passengers_expected_15min": [12.0, 0.0, 0.0, 0.0],
        "people_detected": [1.0, 0.0, 0.0, 0.0],
        "arriving_trains": [1.0, 0.0, 0.0, 0.0],
        "departing_trains": [1.0, 0.0, 0.0, 0.0],
        "minutes_to_next_train": [0.0, 15.0, 30.0, 45.0],
        "available": [1.0, 1.0, 1.0, 1.0],
    }))
    tracker = EpisodeTracker(0, 3)
    tracker.next_episode(episode_time_steps=4, rolling_episode_split=False, random_episode_split=False, random_seed=0)
    esc = Escalator(
        escalator_simulation=sim,
        name="esc_1",
        standby_power=1.0,
        slow_power=2.0,
        normal_power=3.0,
        episode_tracker=tracker,
        seconds_per_time_step=900,
    )
    esc.reset()
    obs0 = esc.observations()
    assert obs0["service_required"] == pytest.approx(0.0)
    assert obs0["service_met"] == pytest.approx(1.0)
    assert obs0["unserved_passengers_15min"] == pytest.approx(0.0)

    esc.set_state(0.0)
    esc.next_time_step()
    obs1 = esc.observations()
    assert obs1["service_required"] == pytest.approx(1.0)
    assert obs1["service_met"] == pytest.approx(0.0)
    assert obs1["unserved_passengers_15min"] == pytest.approx(12.0)


def test_item08b_escalator_observations_populated_in_entity_building_table(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "esc_entity")
    n = len(pd.read_csv(ds / "Building_1.csv"))
    _write_escalator_csv(ds, n, passengers=10.0, arriving=1.0, departing=3.0)

    schema = _load_schema(ds, interface="entity", bundles={"entity_core_electrical": True})
    schema["actions"]["escalator"] = {"active": True}
    for feat in (
        "passengers_expected_15min", "people_detected", "passing_trains",
        "available", "state", "power_kw", "service_required", "service_met", "unserved_passengers_15min",
    ):
        schema["observations"][f"escalator_{feat}"] = {"active": True, "shared_in_central_agent": False}
    schema["buildings"]["Building_1"]["escalators"] = {
        "esc_1": {
            "simulation": "escalator.csv",
            "attributes": {"standby_power": 1.0, "slow_power": 2.5, "normal_power": 5.0},
        }
    }
    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        assert _table_val(env, obs0, "building", "escalator_esc_1_passengers_expected_15min") == pytest.approx(10.0)
        assert _table_val(env, obs0, "building", "escalator_esc_1_available") == pytest.approx(1.0)
        assert _table_val(env, obs0, "building", "escalator_esc_1_passing_trains") == pytest.approx(3.0)
        assert env.observation_space["tables"]["building"].contains(obs0["tables"]["building"])

        actions = _zero_entity_actions(env)
        b_acts = env.entity_specs["actions"]["building"]["features"]
        actions["tables"]["building"][0, b_acts.index("escalator_esc_1")] = 1.0
        obs1, *_ = env.step(actions)
        assert _table_val(env, obs1, "building", "escalator_esc_1_state") == pytest.approx(2.0)
        assert _table_val(env, obs1, "building", "escalator_esc_1_power_kw") == pytest.approx(5.0)
        assert _table_val(env, obs1, "building", "escalator_esc_1_service_required") == pytest.approx(1.0)
        assert _table_val(env, obs1, "building", "escalator_esc_1_service_met") == pytest.approx(1.0)
    finally:
        env.close()


def test_item08c_occupant_setpoint_delta_reads_settled_step(monkeypatch):
    from citylearn import utilities

    class _NoInteraction:
        def predict_proba(self, x):
            return np.array([[1.0, 0.0]])

    original = utilities.FileHandler.read_pickle
    monkeypatch.setattr(
        utilities.FileHandler, "read_pickle",
        staticmethod(lambda path, **kwargs: _NoInteraction() if str(path).endswith(".pkl") else original(path, **kwargs)),
    )
    key = "occupant_interaction_indoor_dry_bulb_temperature_set_point_delta"
    schema = DataSet().get_schema("quebec_neighborhood_without_demand_response_set_points")
    schema["observations"][key]["active"] = True
    names = list(schema["buildings"])
    for name in names[1:]:
        schema["buildings"][name]["include"] = False

    env = CityLearnEnv(schema, central_agent=False, episode_time_steps=8, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        b = env.buildings[0]
        idx = b.flat_observation_order.index(key)
        assert obs0[0][idx] == pytest.approx(0.0)

        b.occupant.parameters.occupant_interaction_indoor_dry_bulb_temperature_set_point_delta[0] = 2.0
        b.next_time_step()
        obs1_dict = b.observations(include_all=False, normalize=False, periodic_normalization=False)
        assert obs1_dict[key] == pytest.approx(2.0)
    finally:
        env.close()


def test_item08d_deferrable_and_washing_machine_electricity_consumption_observations(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "def_cons")
    schema = _load_schema(ds, interface="flat")
    schema["observations"]["deferrable_appliance_electricity_consumption"] = {"active": True, "shared_in_central_agent": False}
    schema["observations"]["washing_machine_electricity_consumption"] = {"active": True, "shared_in_central_agent": False}
    _add_deferrable_to_schema(ds, schema, profile=[0.5, 0.5])

    env = CityLearnEnv(schema, central_agent=False, episode_time_steps=6, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        b = env.buildings[0]
        assert "deferrable_appliance_electricity_consumption" in b.active_observations
        assert "washing_machine_electricity_consumption" in b.active_observations
        assert "deferrable_appliance_washer_electricity_consumption" not in b.active_observations
        assert len(obs0[0]) == b.observation_space.shape[0]
        assert b.observation_space.contains(np.asarray(obs0[0], dtype=np.float32))
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Priority 1, Item 9: Drop always-zero storage min power & 7 unused clip_reasons
# ---------------------------------------------------------------------------

def test_item09_always_zero_storage_min_power_and_unused_clip_reasons_removed(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "item09")
    schema = _load_schema(ds, bundles={"entity_core_electrical": True, "entity_action_feedback": True})
    _add_deferrable_to_schema(ds, schema)

    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        tables = env.entity_specs["tables"]
        storage_feats = set(tables["storage"]["features"])
        charger_feats = set(tables["charger"]["features"])
        def_feats = set(tables["deferrable_appliance"]["features"])

        assert "min_charge_power_kw" not in storage_feats
        assert "min_discharge_power_kw" not in storage_feats
        assert "clip_reason_availability" not in storage_feats
        assert "clip_reason_deferrable_window" not in storage_feats
        assert "clip_reason_power_limit" in storage_feats

        assert "clip_reason_deferrable_window" not in charger_feats
        assert "clip_reason_availability" in charger_feats

        for unused in (
            "clip_reason_availability",
            "clip_reason_power_limit",
            "clip_reason_soc_limit",
            "clip_reason_export_headroom",
        ):
            assert unused not in def_feats
        assert "clip_reason_deferrable_window" in def_feats
        assert "clip_reason_building_headroom" in def_feats
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Priority 1, Item 10: building.load_power_kw & pv_surplus_*
# ---------------------------------------------------------------------------

def test_item10_building_load_includes_escalators_and_excludes_v2g_discharge(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "item10")
    b_df = pd.read_csv(ds / "Building_1.csv")
    b_df["non_shiftable_load"] = 1.0  # 4.0 kW
    b_df["solar_generation"] = 1.5    # 6.0 kW (absolute mode)
    b_df["cooling_demand"] = 0.0
    b_df["heating_demand"] = 0.0
    b_df["dhw_demand"] = 0.0
    b_df.to_csv(ds / "Building_1.csv", index=False)

    _write_escalator_csv(ds, len(b_df), passengers=5.0, arriving=1.0, departing=0.0)

    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    schema["buildings"]["Building_1"]["pv"] = {
        "type": "citylearn.energy_model.PV",
        "autosize": False,
        "attributes": {"generation_mode": "absolute", "nominal_power": 10.0},
    }
    schema["buildings"]["Building_1"]["escalators"] = {
        "esc_1": {"simulation": "escalator.csv", "attributes": {"standby_power": 1.0, "slow_power": 2.0, "normal_power": 2.0}}
    }
    schema["actions"]["escalator"] = {"active": True}

    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        actions = _zero_entity_actions(env)
        c_acts = env.entity_specs["actions"]["charger"]["features"]
        b_acts = env.entity_specs["actions"]["building"]["features"]
        actions["tables"]["charger"][0, c_acts.index("electric_vehicle_storage")] = -0.5
        actions["tables"]["building"][0, b_acts.index("escalator_esc_1")] = 1.0
        obs1, *_ = env.step(actions)

        assert _table_val(env, obs1, "building", "ev_charging_power_kw") < 0.0
        assert _table_val(env, obs1, "building", "load_power_kw") == pytest.approx(6.0, abs=1e-4)
        assert _table_val(env, obs1, "building", "pv_surplus_power_kw") == pytest.approx(0.0, abs=1e-4)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Priority 1, Item 11: flexible_* & community_flexible_*
# ---------------------------------------------------------------------------

def test_item11_flexible_capacity_uses_arrival_soc_ev_efficiency_and_outage(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "item11")
    b_df = pd.read_csv(ds / "Building_1.csv")
    b_df["power_outage"] = [0.0, 0.0, 1.0, 1.0] + [0.0] * (len(b_df) - 4)
    b_df["solar_generation"] = 0.0
    b_df.to_csv(ds / "Building_1.csv", index=False)

    charger_df = pd.read_csv(ds / "charger_1_1.csv")
    charger_df["electric_vehicle_charger_state"] = 3
    charger_df["electric_vehicle_id"] = ""
    charger_df["electric_vehicle_departure_time"] = -1
    charger_df["electric_vehicle_required_soc_departure"] = -0.1
    charger_df["electric_vehicle_estimated_arrival_time"] = -1
    charger_df["electric_vehicle_estimated_soc_arrival"] = -0.1
    charger_df.loc[1:3, "electric_vehicle_charger_state"] = 1
    charger_df.loc[1:3, "electric_vehicle_id"] = "Electric_Vehicle_1"
    charger_df.loc[1:3, "electric_vehicle_departure_time"] = [3, 2, 1]
    charger_df.loc[1:3, "electric_vehicle_required_soc_departure"] = 0.95
    charger_df.loc[1, "electric_vehicle_estimated_soc_arrival"] = 0.90
    charger_df.to_csv(ds / "charger_1_1.csv", index=False)

    schema = _load_schema(ds, bundles={"entity_core_electrical": True, "entity_community_operational": True})
    schema["buildings"]["Building_1"]["power_outage"] = {"simulate_power_outage": True, "vehicle_to_building": False}
    schema["buildings"]["Building_1"]["electrical_storage"]["attributes"]["capacity"] = 0.0
    schema["buildings"]["Building_1"]["electrical_storage"]["attributes"]["nominal_power"] = 0.0
    schema["buildings"]["Building_1"]["inactive_actions"] = ["electrical_storage"]
    schema["buildings"]["Building_1"]["pv"] = {
        "type": "citylearn.energy_model.PV", "autosize": False, "attributes": {"nominal_power": 0.0},
    }
    schema["electric_vehicles_def"]["Electric_Vehicle_1"]["battery"]["attributes"]["efficiency"] = 0.81
    schema["electric_vehicles_def"]["Electric_Vehicle_1"]["battery"]["attributes"]["capacity"] = 50.0
    schema["electric_vehicles_def"]["Electric_Vehicle_1"]["battery"]["attributes"]["initial_soc"] = 0.20

    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        obs1, *_ = env.step(_zero_entity_actions(env))
        ev = env.electric_vehicles[0]
        ev.battery._StorageDevice__soc[0] = 0.20
        obs1 = entity_service(env).observation_payload()

        assert _table_val(env, obs1, "building", "flexible_energy_to_full_kwh") == pytest.approx(5.0, abs=1e-4)

        charger = env.buildings[0].electric_vehicle_chargers[0]
        charger.max_charging_power = 50.0
        obs1_eff = entity_service(env).observation_payload()
        charger_eff = charger.get_efficiency(1.0, True)
        ev_one_way = float(ev.battery.get_current_efficiency(50.0 * charger_eff)) ** 0.5
        expected_charge_kw = 5.0 / (charger_eff * ev_one_way * 0.25)
        assert expected_charge_kw > 5.0 / (charger_eff * 0.25) + 1.0
        assert _table_val(env, obs1_eff, "building", "flexible_charge_power_capacity_kw") == pytest.approx(
            expected_charge_kw, rel=1e-4
        )

        obs2, *_ = env.step(_zero_entity_actions(env))
        assert _table_val(env, obs2, "building", "flexible_charge_power_capacity_kw") == pytest.approx(0.0)
        assert _table_val(env, obs2, "building", "flexible_discharge_power_capacity_kw") == pytest.approx(0.0)
        assert _table_val(env, obs2, "district", "community_flexible_charge_power_capacity_kw") == pytest.approx(0.0)
        assert _table_val(env, obs2, "district", "community_flexible_discharge_power_capacity_kw") == pytest.approx(0.0)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Priority 1, Item 12: district.community_import/export_* & community_*_headroom_kw
# ---------------------------------------------------------------------------

def test_item12_community_import_export_uses_feeder_net_and_unlimited_headroom_sentinel(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "item12")
    b1_df = pd.read_csv(ds / "Building_1.csv")
    b1_df["non_shiftable_load"] = 1.0  # +4 kW net import
    b1_df["solar_generation"] = 0.0
    b1_df["cooling_demand"] = 0.0
    b1_df["heating_demand"] = 0.0
    b1_df["dhw_demand"] = 0.0
    b1_df.to_csv(ds / "Building_1.csv", index=False)

    b2_df = b1_df.copy()
    b2_df["non_shiftable_load"] = 0.25  # +1 kW load
    b2_df["solar_generation"] = 1.0     # -4 kW PV -> -3 kW net export
    b2_df.to_csv(ds / "Building_2.csv", index=False)

    schema = _load_schema(ds, bundles={"entity_core_electrical": True, "entity_community_operational": True})
    schema["buildings"]["Building_1"].pop("charging_constraints", None)
    schema["buildings"]["Building_1"].pop("electrical_service", None)
    schema["buildings"]["Building_1"]["pv"] = {
        "type": "citylearn.energy_model.PV", "autosize": False,
        "attributes": {"generation_mode": "absolute", "nominal_power": 10.0},
    }
    b2_schema = copy.deepcopy(schema["buildings"]["Building_1"])
    b2_schema["energy_simulation"] = "Building_2.csv"
    b2_schema["chargers"] = {}
    schema["buildings"]["Building_2"] = b2_schema

    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        for feat in (
            "community_building_headroom_kw",
            "community_building_export_headroom_kw",
            "community_phase_headroom_kw",
            "community_phase_export_headroom_kw",
        ):
            assert _table_val(env, obs0, "district", feat) == pytest.approx(
                CityLearnEntityInterfaceService.UNLIMITED_HEADROOM_KW
            )

        obs1, *_ = env.step(_zero_entity_actions(env))
        assert _table_val(env, obs1, "district", "community_net_power_kw") == pytest.approx(1.0, abs=1e-4)
        assert _table_val(env, obs1, "district", "community_import_power_kw") == pytest.approx(1.0, abs=1e-4)
        assert _table_val(env, obs1, "district", "community_export_power_kw") == pytest.approx(0.0, abs=1e-4)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Priority 1, Item 13: Sub-hourly time_step_ratio != 1 unit & bound mismatch
# ---------------------------------------------------------------------------

def test_item13_sub_hourly_time_step_ratio_aligns_net_and_storage_bounds(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "item13")
    b_df = pd.read_csv(ds / "Building_1.csv")
    b_df["non_shiftable_load"] = 10.0
    b_df["solar_generation"] = 16.0
    b_df["cooling_demand"] = 0.0
    b_df["heating_demand"] = 0.0
    b_df["dhw_demand"] = 0.0
    b_df.to_csv(ds / "Building_1.csv", index=False)

    schema = _load_schema(ds, interface="flat")
    schema["seconds_per_time_step"] = 900
    schema["dataset_seconds_per_time_step"] = 3600
    schema["time_step_ratio_mode"] = "compress"
    schema["buildings"]["Building_1"]["electrical_storage"]["attributes"]["capacity"] = 0.0
    schema["buildings"]["Building_1"]["electrical_storage"]["attributes"]["nominal_power"] = 0.0
    schema["buildings"]["Building_1"]["inactive_actions"] = ["electrical_storage"]
    schema["buildings"]["Building_1"]["chargers"] = {}
    schema["buildings"]["Building_1"]["pv"] = {
        "type": "citylearn.energy_model.PV", "autosize": False,
        "attributes": {"generation_mode": "absolute", "nominal_power": 20.0},
    }
    env = CityLearnEnv(schema, central_agent=False, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        b = env.buildings[0]
        assert b.time_step_ratio == pytest.approx(0.25)
        low, high = b.estimate_observation_space_limits(include_all=True, periodic_normalization=False)
        obs1, *_ = env.step([[0.0] * b.action_space.shape[0]])
        net_val = float(b.net_electricity_consumption[0])
        assert net_val < 0.0
        assert low["net_electricity_consumption"] <= net_val <= high["net_electricity_consumption"]
        assert b.observation_space.contains(np.asarray(obs1[0], dtype=np.float32))
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Priority 1, Item 14: All 7 out-of-bounds observation_space bugs
# ---------------------------------------------------------------------------

def test_item14a_ev_battery_capacity_bound_exceeds_100_kwh(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "item14a")
    schema = _load_schema(ds, interface="flat")
    schema["electric_vehicles_def"]["Electric_Vehicle_1"]["battery"]["attributes"]["capacity"] = 150.0
    env = CityLearnEnv(schema, central_agent=False, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        b = env.buildings[0]
        assert b.observation_space.contains(np.asarray(obs0[0], dtype=np.float32))
    finally:
        env.close()


def test_item14b_flat_deferrable_priority_and_must_run_bounds(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "item14b")
    schema = _load_schema(ds, interface="flat")
    schema["observations"]["deferrable_appliance_priority"] = {"active": True, "shared_in_central_agent": False}
    schema["observations"]["deferrable_appliance_must_run"] = {"active": True, "shared_in_central_agent": False}
    _add_deferrable_to_schema(ds, schema)
    env = CityLearnEnv(schema, central_agent=False, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        b = env.buildings[0]
        low, high = b.estimate_observation_space_limits(include_all=False, periodic_normalization=False)
        delta = b.observation_space_limit_delta
        assert low["deferrable_appliance_washer_priority"] == pytest.approx(0.0 - delta)
        assert high["deferrable_appliance_washer_priority"] == pytest.approx(1.0 + delta)
        assert low["deferrable_appliance_washer_must_run"] == pytest.approx(0.0 - delta)
        assert high["deferrable_appliance_washer_must_run"] == pytest.approx(1.0 + delta)
    finally:
        env.close()


def test_item14c_escalator_passing_trains_bound_includes_departing_trains(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "item14c")
    n = len(pd.read_csv(ds / "Building_1.csv"))
    _write_escalator_csv(ds, n, passengers=0.0, arriving=1.0, departing=5.0)
    schema = _load_schema(ds, interface="flat")
    schema["observations"]["escalator_passing_trains"] = {"active": True, "shared_in_central_agent": False}
    schema["actions"]["escalator"] = {"active": True}
    schema["buildings"]["Building_1"]["escalators"] = {
        "esc_1": {"simulation": "escalator.csv", "attributes": {"standby_power": 1.0, "slow_power": 2.0, "normal_power": 3.0}}
    }
    env = CityLearnEnv(schema, central_agent=False, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        b = env.buildings[0]
        assert b.observation_space.contains(np.asarray(obs0[0], dtype=np.float32))
    finally:
        env.close()


def test_item14d_charging_constraint_violation_bound_includes_base_load_excess(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "item14d")
    b_df = pd.read_csv(ds / "Building_1.csv")
    b_df["non_shiftable_load"] = 5.0
    b_df["solar_generation"] = 0.0
    b_df.to_csv(ds / "Building_1.csv", index=False)
    schema = _load_schema(ds, interface="flat")
    schema["buildings"]["Building_1"]["electrical_storage"]["attributes"]["nominal_power"] = 1.0
    schema["buildings"]["Building_1"]["chargers"] = {}
    schema["buildings"]["Building_1"]["electrical_service"] = {
        "mode": "single_phase",
        "limits": {"total": {"import_kw": 2.0}},
        "observations": {"headroom": True, "violation": True},
    }
    env = CityLearnEnv(schema, central_agent=False, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        b = env.buildings[0]
        obs1, *_ = env.step([[0.0] * b.action_space.shape[0]])
        assert b.observation_space.contains(np.asarray(obs1[0], dtype=np.float32))
    finally:
        env.close()


def test_item14e_pv_observation_bounds_cover_dataset_peaks_above_nominal_power(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "item14e")
    b_df = pd.read_csv(ds / "Building_1.csv")
    b_df["solar_generation"] = 3.0
    b_df.to_csv(ds / "Building_1.csv", index=False)
    schema = _load_schema(ds, interface="entity", bundles={"entity_core_electrical": True})
    schema["buildings"]["Building_1"]["pv"] = {
        "type": "citylearn.energy_model.PV", "autosize": False,
        "attributes": {"generation_mode": "absolute", "nominal_power": 5.0},
    }
    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        obs1, *_ = env.step(_zero_entity_actions(env))
        assert env.observation_space["tables"]["pv"].contains(obs1["tables"]["pv"])
    finally:
        env.close()


def test_item14f_robustness_active_and_asset_unavailable_count_bounds(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "item14f")
    events_path = ds / "events.csv"
    _write_events_csv(
        events_path,
        [
            {"event_id": "a1", "module": "asset", "target_type": "charger", "target_id": "*",
             "target_feature": "telemetry", "start_time_step": 0, "end_time_step": 2, "mode": "unavailable"},
            {"event_id": "a2", "module": "asset", "target_type": "storage", "target_id": "*",
             "target_feature": "telemetry", "start_time_step": 0, "end_time_step": 2, "mode": "unavailable"},
            {"event_id": "a3", "module": "asset", "target_type": "building", "target_id": "*",
             "target_feature": "telemetry", "start_time_step": 0, "end_time_step": 2, "mode": "unavailable"},
        ],
    )
    schema = _load_schema(ds, bundles={"entity_robustness": True})
    schema["robustness"] = {"enabled": True, "events_file": "events.csv"}
    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        features = env.entity_specs["tables"]["district"]["features"]
        space = env.observation_space["tables"]["district"]
        active_col = features.index("robustness_active")
        assert float(space.low[0, active_col]) == pytest.approx(0.0)
        assert float(space.high[0, active_col]) == pytest.approx(1.0)
        assert _table_val(env, obs0, "district", "robustness_asset_unavailable_count") == pytest.approx(3.0)
        assert space.contains(obs0["tables"]["district"])
    finally:
        env.close()


def test_item14g_indoor_temperature_delta_bounds_with_missing_setpoint(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "item14g")
    b_df = pd.read_csv(ds / "Building_1.csv")
    b_df["indoor_dry_bulb_temperature"] = 26.0
    b_df["indoor_dry_bulb_temperature_cooling_set_point"] = 0.0
    b_df["indoor_dry_bulb_temperature_heating_set_point"] = 0.0
    b_df.to_csv(ds / "Building_1.csv", index=False)
    schema = _load_schema(ds, interface="flat")
    schema["observations"]["indoor_dry_bulb_temperature_cooling_delta"] = {"active": True, "shared_in_central_agent": False}
    schema["observations"]["indoor_dry_bulb_temperature_heating_delta"] = {"active": True, "shared_in_central_agent": False}
    env = CityLearnEnv(schema, central_agent=False, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        b = env.buildings[0]
        assert b.observation_space.contains(np.asarray(obs0[0], dtype=np.float32))
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Priority 1, Item 15: can_charge/available_charge_power_kw deadband & outage
# ---------------------------------------------------------------------------

def test_item15_charger_deadband_and_outage_pv_charging_consistency(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "item15")
    b_df = pd.read_csv(ds / "Building_1.csv")
    b_df["non_shiftable_load"] = 0.25   # 1.0 kW load
    b_df["solar_generation"] = 1.25     # 5.0 kW PV -> 4.0 kW surplus
    b_df["cooling_demand"] = 0.0
    b_df["heating_demand"] = 0.0
    b_df["dhw_demand"] = 0.0
    b_df["power_outage"] = [0.0, 1.0, 1.0, 1.0] + [0.0] * (len(b_df) - 4)
    b_df.to_csv(ds / "Building_1.csv", index=False)

    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    schema["buildings"]["Building_1"]["power_outage"] = {"simulate_power_outage": True}
    schema["buildings"]["Building_1"]["pv"] = {
        "type": "citylearn.energy_model.PV", "autosize": False,
        "attributes": {"generation_mode": "absolute", "nominal_power": 10.0},
    }
    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        charger = env.buildings[0].electric_vehicle_chargers[0]
        charger.min_charging_power = 2.0
        charger.min_discharging_power = 2.0
        service = entity_service(env)

        orig_headroom = service._headroom_power_limit_for_connection
        service._headroom_power_limit_for_connection = lambda *args, **kwargs: 0.5
        obs_dead = service.observation_payload()
        assert _table_val(env, obs_dead, "charger", "can_charge") == pytest.approx(0.0)
        assert _table_val(env, obs_dead, "charger", "available_charge_power_kw") == pytest.approx(0.0)
        assert _table_val(env, obs_dead, "charger", "can_discharge") == pytest.approx(0.0)
        assert _table_val(env, obs_dead, "charger", "available_discharge_power_kw") == pytest.approx(0.0)
        service._headroom_power_limit_for_connection = orig_headroom

        obs1, *_ = env.step(_zero_entity_actions(env))
        assert env.buildings[0].power_outage is True
        assert _table_val(env, obs1, "storage", "can_charge") == pytest.approx(1.0)
        assert _table_val(env, obs1, "storage", "available_charge_power_kw") > 0.0
        assert _table_val(env, obs1, "charger", "can_charge") == pytest.approx(1.0)
        assert _table_val(env, obs1, "charger", "available_charge_power_kw") == pytest.approx(4.0, abs=1e-4)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Priority 1, Item 16: DR previous settlement at t_end+1 & invalid baseline sentinel
# ---------------------------------------------------------------------------

def test_item16_dr_previous_settlement_persists_at_t_end_plus_1_and_invalid_baseline_sentinel(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "item16")
    pd.DataFrame([
        {
            "request_id": "dr_invalid", "issuer": "dso", "direction": "down",
            "start_time_step": 0, "end_time_step": 0, "target_power_kw": 1.0,
            "activation_price_eur_per_kwh": 2.0, "shortfall_penalty_eur_per_kwh": 5.0, "tolerance_power_kw": 0.0,
        },
        {
            "request_id": "dr_valid", "issuer": "dso", "direction": "down",
            "start_time_step": 4, "end_time_step": 4, "target_power_kw": 2.0,
            "activation_price_eur_per_kwh": 2.0, "shortfall_penalty_eur_per_kwh": 5.0, "tolerance_power_kw": 0.0,
        },
    ]).to_csv(ds / "dr.csv", index=False)

    schema = _load_schema(ds, bundles={"entity_demand_response": True})
    schema["demand_response"] = {"enabled": True, "requests_file": "dr.csv"}
    env = CityLearnEnv(schema, episode_time_steps=8, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        assert _table_val(env, obs0, "district", "dr_active") == pytest.approx(1.0)
        assert _table_val(env, obs0, "district", "dr_baseline_power_kw") == pytest.approx(
            CityLearnDemandResponseService.INVALID_BASELINE_SENTINEL
        )

        obs = obs0
        for _ in range(4):
            obs, *_ = env.step(_zero_entity_actions(env))
        assert _table_val(env, obs, "district", "dr_active") == pytest.approx(1.0)
        assert _table_val(env, obs, "district", "dr_baseline_power_kw") != pytest.approx(
            CityLearnDemandResponseService.INVALID_BASELINE_SENTINEL
        )

        obs5, *_ = env.step(_zero_entity_actions(env))
        assert _table_val(env, obs5, "district", "dr_active") == pytest.approx(0.0)
        assert (
            abs(_table_val(env, obs5, "district", "dr_previous_delivered_power_kw")) > 0.0
            or _table_val(env, obs5, "district", "dr_previous_shortfall_power_kw") > 0.0
        )

        obs6, *_ = env.step(_zero_entity_actions(env))
        assert _table_val(env, obs6, "district", "dr_previous_delivered_power_kw") == pytest.approx(0.0)
        assert _table_val(env, obs6, "district", "dr_previous_shortfall_power_kw") == pytest.approx(0.0)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Priority 1, Item 17: DeferrableAppliance deadline_missed & slack_steps
# ---------------------------------------------------------------------------

def test_item17_deferrable_deadline_missed_surfaces_with_pending_and_clears_after():
    sim = DeferrableApplianceSimulation(
        cycle_profiles={"p": {"duration_steps": 1, "load_profile": [0.5], "total_energy_kwh": 0.5}},
        flexibility_schedule=[
            {"cycle_id": "c1", "profile_id": "p", "duration_steps": 1, "load_profile": [0.5], "total_energy_kwh": 0.5,
             "earliest_start_time_step": 1, "latest_start_time_step": 1, "deadline_time_step": 2,
             "announced_time_step": 1, "priority": 0.5, "must_run": True},
            {"cycle_id": "c2", "profile_id": "p", "duration_steps": 1, "load_profile": [0.5], "total_energy_kwh": 0.5,
             "earliest_start_time_step": 3, "latest_start_time_step": 4, "deadline_time_step": 5,
             "announced_time_step": 2, "priority": 0.5, "must_run": True},
        ],
    )
    tracker = EpisodeTracker(0, 8)
    tracker.next_episode(episode_time_steps=9, rolling_episode_split=False, random_episode_split=False, random_seed=0)
    app = DeferrableAppliance(deferrable_appliance_simulation=sim, name="w1", episode_tracker=tracker, seconds_per_time_step=900)
    app.reset()

    app.next_time_step()  # t=1
    app.next_time_step()  # t=2: c1 just missed while c2 is already announced
    obs2 = app.observations()
    assert obs2["deadline_missed"] == pytest.approx(1.0)
    assert obs2["pending"] == pytest.approx(1.0)

    app.next_time_step()  # t=3
    assert app.observations()["deadline_missed"] == pytest.approx(0.0)

    app.next_time_step()  # t=4
    app.next_time_step()  # t=5: c2 just missed
    obs5 = app.observations()
    assert obs5["deadline_missed"] == pytest.approx(1.0)
    assert obs5["slack_steps"] == pytest.approx(-1.0)

    app.next_time_step()  # t=6: must clear
    obs6 = app.observations()
    assert obs6["deadline_missed"] == pytest.approx(0.0)
    assert obs6["slack_steps"] == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# Priority 1, Item 18: Remaining config bypasses
# ---------------------------------------------------------------------------

def test_item18a_explicit_active_false_respected_across_legacy_base_deferrable_and_bundles(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "item18a")
    schema = _load_schema(ds, bundles={"entity_core_electrical": True, "entity_temporal_derived": True})
    _add_deferrable_to_schema(ds, schema)

    schema["observations"]["electrical_storage_soc"] = {"active": False, "shared_in_central_agent": False}
    schema["observations"]["connected_electric_vehicle_at_charger_soc"] = {"active": False, "shared_in_central_agent": False}
    schema["observations"]["solar_generation"] = {"active": False, "shared_in_central_agent": False}
    schema["observations"]["deferrable_appliance_priority"] = {"active": False, "shared_in_central_agent": False}

    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        tables = env.entity_specs["tables"]
        assert "soc" not in tables["storage"]["features"]
        assert "electrical_storage_soc_ratio" not in tables["storage"]["features"]
        assert "electrical_storage_soc_ratio" not in tables["building"]["features"]
        assert "connected_ev_soc" not in tables["charger"]["features"]
        assert "soc" not in tables["ev"]["features"]
        assert "pv_power_kw" not in tables["building"]["features"]
        assert "generation_power_kw" not in tables["pv"]["features"]
        assert "priority" not in tables["deferrable_appliance"]["features"]
    finally:
        env.close()


def test_item18b_incoming_ev_features_and_edge_gated_by_dataset_and_config(tmp_path: Path):
    ds_no_s2 = _copy_minute_dataset(tmp_path, "item18b_no_s2")
    charger_df = pd.read_csv(ds_no_s2 / "charger_1_1.csv")
    charger_df.loc[charger_df["electric_vehicle_charger_state"] == 2, "electric_vehicle_charger_state"] = 3
    charger_df.to_csv(ds_no_s2 / "charger_1_1.csv", index=False)
    schema1 = _load_schema(ds_no_s2, bundles={"entity_core_electrical": True})
    schema1["observations"]["incoming_electric_vehicle_at_charger_estimated_soc_arrival"] = {
        "active": True, "shared_in_central_agent": True,
    }
    env1 = CityLearnEnv(schema1, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs1, _ = env1.reset(seed=0)
        assert not any("incoming" in f for f in env1.entity_specs["tables"]["charger"]["features"])
        assert "charger_to_ev_incoming" not in env1.entity_specs["edges"]
        assert "charger_to_ev_incoming" not in obs1["edges"]
    finally:
        env1.close()

    ds_off = _copy_minute_dataset(tmp_path, "item18b_off")
    schema2 = _load_schema(ds_off, bundles={"entity_core_electrical": True})
    schema2["observations"]["electric_vehicle_charger_incoming_state"] = {"active": False, "shared_in_central_agent": True}
    schema2["observations"]["incoming_electric_vehicle_at_charger_estimated_arrival_time"] = {
        "active": False, "shared_in_central_agent": True,
    }
    schema2["observations"]["incoming_electric_vehicle_at_charger_estimated_soc_arrival"] = {
        "active": False, "shared_in_central_agent": True,
    }
    env2 = CityLearnEnv(schema2, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs2, _ = env2.reset(seed=0)
        assert not any("incoming" in f for f in env2.entity_specs["tables"]["charger"]["features"])
        assert "charger_to_ev_incoming" not in env2.entity_specs["edges"]
        assert "charger_to_ev_incoming" not in obs2["edges"]
    finally:
        env2.close()

    ds_on = _copy_minute_dataset(tmp_path, "item18b_on")
    schema3 = _load_schema(ds_on, bundles={"entity_core_electrical": True})
    schema3["observations"]["incoming_electric_vehicle_at_charger_estimated_soc_arrival"] = {
        "active": True, "shared_in_central_agent": True,
    }
    env3 = CityLearnEnv(schema3, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs3, _ = env3.reset(seed=0)
        c_feats = env3.entity_specs["tables"]["charger"]["features"]
        assert "incoming_state" in c_feats
        assert "incoming_ev_estimated_arrival_time_step" in c_feats
        assert "incoming_ev_estimated_soc_arrival" in c_feats
        assert "charger_to_ev_incoming" in env3.entity_specs["edges"]
        assert "charger_to_ev_incoming" in obs3["edges"]
    finally:
        env3.close()


def test_item18c_charging_constraint_violation_respects_active_false(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "item18c")
    schema = _load_schema(ds, interface="flat")
    schema["observations"]["charging_constraint_violation_kwh"] = {"active": False, "shared_in_central_agent": False}
    schema["buildings"]["Building_1"]["charging_constraints"] = {
        "building_limit_kw": 5.0,
        "observations": {"headroom": True, "violation": True},
    }
    env = CityLearnEnv(schema, central_agent=False, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        assert "charging_constraint_violation_kwh" not in env.buildings[0].active_observations
    finally:
        env.close()


def test_item18d_meta_dr_robustness_runtime_status_only_when_enabled(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "item18d")
    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        assert "demand_response" not in obs0["meta"]
        assert "robustness" not in obs0["meta"]
        assert "runtime_status" not in obs0["meta"]
    finally:
        env.close()


def test_item18e_storage_drops_internal_degradation_and_curve_leaks(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "item18e")
    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        storage_feats = set(env.entity_specs["tables"]["storage"]["features"])
        assert "degraded_capacity_kwh" not in storage_feats
        assert "current_efficiency_ratio" not in storage_feats
        assert "one_way_efficiency_ratio" not in storage_feats
        assert "capacity_kwh" in storage_feats
        assert "efficiency_ratio" in storage_feats
    finally:
        env.close()


def test_item2d_derived_channels_block_import_export_district_net_and_building_ev_leaks(tmp_path: Path):
    """High #3: building net -> import/export, district net -> import/export/prev_3_mean, charger applied -> building EV."""
    # 1. Faulted building net_power_kw cannot leak via building import_power_kw / export_power_kw.
    ds1 = _copy_minute_dataset(tmp_path, "item2d_bldg_net")
    schema1 = _load_schema(ds1, bundles={"entity_core_electrical": True})
    events1 = ds1 / "rob_events.csv"
    pd.DataFrame([{
        "event_id": "e_bldg_net",
        "start_time_step": 1,
        "end_time_step": 3,
        "module": "observation",
        "target_type": "building",
        "target_id": "Building_1",
        "target_feature": "net_power_kw",
        "mode": "bias",
        "value": 1.0,
    }]).to_csv(events1, index=False)
    schema1["robustness"] = {
        "enabled": True,
        "events_file": "rob_events.csv",
        "agent_observation_contract": {
            "mode": "hidden_faults",
            "features": {"building": ["net_power_kw", "import_power_kw"]},
        },
    }
    with pytest.raises(ValueError, match="uncorrupted alternate"):
        CityLearnEnv(schema1, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)

    # 2. Faulted district community_net_power_kw cannot leak via community_import_power_kw or community_net_prev_3_mean_kwh_step.
    ds2 = _copy_minute_dataset(tmp_path, "item2d_dist_net")
    schema2 = _load_schema(ds2, bundles={"entity_core_electrical": True, "entity_community_operational": True, "entity_temporal_derived": True})
    events2 = ds2 / "rob_events.csv"
    pd.DataFrame([{
        "event_id": "e_dist_net",
        "start_time_step": 1,
        "end_time_step": 3,
        "module": "observation",
        "target_type": "district",
        "target_id": "district",
        "target_feature": "community_net_power_kw",
        "mode": "bias",
        "value": 1.0,
    }]).to_csv(events2, index=False)
    for leaky_feature in ("community_import_power_kw", "community_export_power_kw", "community_net_prev_3_mean_kwh_step"):
        s = copy.deepcopy(schema2)
        s["robustness"] = {
            "enabled": True,
            "events_file": "rob_events.csv",
            "agent_observation_contract": {
                "mode": "hidden_faults",
                "features": {"district": ["community_net_power_kw", leaky_feature]},
            },
        }
        with pytest.raises(ValueError, match="uncorrupted alternate"):
            CityLearnEnv(s, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)

    # 3. Faulted charger applied_power_kw cannot leak via building ev_charging_power_kw.
    ds3 = _copy_minute_dataset(tmp_path, "item2d_chg_ev")
    schema3 = _load_schema(ds3, bundles={"entity_core_electrical": True})
    events3 = ds3 / "rob_events.csv"
    pd.DataFrame([{
        "event_id": "e_chg_pwr",
        "start_time_step": 1,
        "end_time_step": 3,
        "module": "observation",
        "target_type": "charger",
        "target_id": "Building_1/charger_1_1",
        "target_feature": "applied_power_kw",
        "mode": "bias",
        "value": 1.0,
    }]).to_csv(events3, index=False)
    schema3["robustness"] = {
        "enabled": True,
        "events_file": "rob_events.csv",
        "agent_observation_contract": {
            "mode": "hidden_faults",
            "features": {
                "charger": ["applied_power_kw"],
                "building": ["ev_charging_power_kw"],
            },
        },
    }
    with pytest.raises(ValueError, match="uncorrupted alternate"):
        CityLearnEnv(schema3, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)


def test_item8e_dynamic_topology_preserves_deferrable_appliance_electricity_consumption(tmp_path: Path):
    """Medium #4: _sync_deferrable_appliance_metadata must not overwrite or expand deferrable_appliance_electricity_consumption."""
    ds = _copy_minute_dataset(tmp_path, "item8e_dyn_def")
    schema = _load_schema(ds, interface="entity")
    schema["observations"]["deferrable_appliance_electricity_consumption"] = {
        "active": True, "shared_in_central_agent": False,
    }
    _add_deferrable_to_schema(ds, schema, profile=[0.5, 0.5])
    schema["topology_mode"] = "dynamic"
    schema["topology_events"] = [
        {
            "id": "rm_washer",
            "time_step": 1,
            "operation": "remove_asset",
            "target_member_id": "Building_1",
            "target_asset_type": "deferrable_appliance",
            "target_asset_id": "washer",
        },
    ]
    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        b = env.buildings[0]
        assert b.observation_metadata["deferrable_appliance_electricity_consumption"] is True
        assert "deferrable_appliance_washer_electricity_consumption" not in b.observation_metadata
        env.step(_zero_entity_actions(env))
        assert b.observation_metadata["deferrable_appliance_electricity_consumption"] is True
        assert "deferrable_appliance_washer_electricity_consumption" not in b.observation_metadata
    finally:
        env.close()


def test_item18f_inactive_and_active_overrides_and_district_bundle_filtering(tmp_path: Path):
    """Medium #5: inactive_observations/active_observations filter charger/deferrable keys and district bundle aggregates."""
    # 1. inactive_observations disables charger & deferrable keys even when schema['observations'] has active: true.
    ds1 = _copy_minute_dataset(tmp_path, "item18f_inactive")
    schema1 = _load_schema(
        ds1,
        bundles={
            "entity_core_electrical": True,
            "entity_community_operational": True,
            "entity_temporal_derived": True,
        },
    )
    _add_deferrable_to_schema(ds1, schema1, profile=[0.5, 0.5])
    env1 = CityLearnEnv(
        schema1,
        inactive_observations=[
            "connected_electric_vehicle_at_charger_soc",
            "electric_vehicle_charger_incoming_state",
            "incoming_electric_vehicle_at_charger_estimated_arrival_time",
            "deferrable_appliance_pending",
            "solar_generation",
            "electrical_storage_electricity_consumption",
            "net_electricity_consumption",
        ],
        episode_time_steps=4,
        random_seed=0,
        export_kpis_on_episode_end=False,
    )
    try:
        obs1, _ = env1.reset(seed=0)
        tables1 = env1.entity_specs["tables"]
        assert "connected_ev_soc" not in tables1["charger"]["features"]
        assert "soc" not in tables1["ev"]["features"]
        assert not any("incoming" in f for f in tables1["charger"]["features"])
        assert "charger_to_ev_incoming" not in obs1["edges"]
        assert "pending" not in tables1["deferrable_appliance"]["features"]
        # District bundle aggregates & building service power are also filtered.
        d_feats = set(tables1["district"]["features"])
        b_feats = set(tables1["building"]["features"])
        assert not (d_feats & {"community_pv_power_kw", "community_pv_energy_kwh_step"})
        assert not (d_feats & {"community_bess_power_kw", "community_bess_energy_kwh_step"})
        assert not (d_feats & {
            "community_net_power_kw", "community_net_energy_kwh_step",
            "community_import_power_kw", "community_import_energy_kwh_step",
            "community_export_power_kw", "community_export_energy_kwh_step",
            "community_net_prev_1_kwh_step", "community_net_prev_3_mean_kwh_step",
        })
        assert "charging_total_service_power_kw" not in b_feats
    finally:
        env1.close()

    # 2. Per-building inactive_observations in schema also disables charger keys.
    ds2 = _copy_minute_dataset(tmp_path, "item18f_per_bldg")
    schema2 = _load_schema(ds2, bundles={"entity_core_electrical": True})
    schema2["buildings"]["Building_1"]["inactive_observations"] = ["connected_electric_vehicle_at_charger_soc"]
    env2 = CityLearnEnv(schema2, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env2.reset(seed=0)
        assert "connected_ev_soc" not in env2.entity_specs["tables"]["charger"]["features"]
        assert "soc" not in env2.entity_specs["tables"]["ev"]["features"]
    finally:
        env2.close()

    # 3. active_observations whitelist disables unlisted charger/deferrable keys.
    ds3 = _copy_minute_dataset(tmp_path, "item18f_active_only")
    schema3 = _load_schema(ds3, bundles={"entity_core_electrical": True})
    env3 = CityLearnEnv(
        schema3,
        active_observations=["hour", "net_electricity_consumption"],
        episode_time_steps=4,
        random_seed=0,
        export_kpis_on_episode_end=False,
    )
    try:
        env3.reset(seed=0)
        assert "connected_ev_soc" not in env3.entity_specs["tables"]["charger"]["features"]
        assert "solar_generation" not in env3.entity_specs["tables"]["building"]["features"]
    finally:
        env3.close()


def test_item1_nan_ev_soc_does_not_produce_energy_to_full_exceeding_capacity(tmp_path: Path):
    """Low #6: NaN SOC fallback (-0.1) for a connected EV must yield energy_to_full_kwh == 0.0."""
    ds = _copy_minute_dataset(tmp_path, "item1_nan_soc")
    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        # Force the connected EV's battery SOC to NaN and rebuild observations.
        charger = env.buildings[0].electric_vehicle_chargers[0]
        assert charger.connected_electric_vehicle is not None
        ev = charger.connected_electric_vehicle
        ev.battery._StorageDevice__soc[0] = np.nan
        obs = env.observations
        ev_feats = env.entity_specs["tables"]["ev"]["features"]
        ev_idx = env.entity_specs["tables"]["ev"]["ids"].index(ev.name)
        assert obs["tables"]["ev"][ev_idx, ev_feats.index("soc")] == pytest.approx(-0.1)
        assert obs["tables"]["ev"][ev_idx, ev_feats.index("energy_to_full_kwh")] == pytest.approx(0.0)
        assert obs["tables"]["ev"][ev_idx, ev_feats.index("energy_available_kwh")] == pytest.approx(0.0)
    finally:
        env.close()
