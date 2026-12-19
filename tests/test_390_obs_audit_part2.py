# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Regression tests for CityLearn 3.9.0 PR4 (#525 Part 2: Priority 2 deduplication, sentinels, calendar, units).

Every test for Items 1-7 is written to fail before the PR4 changes (on commit 818cef3e) and pass after.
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

try:
    from gymnasium.wrappers import PassiveEnvChecker
except ImportError:
    from gymnasium.wrappers.env_checker import PassiveEnvChecker

from citylearn.citylearn import CityLearnEnv
from citylearn.data import ChargerSimulation, DataSet
from citylearn.internal import observation_contract
from citylearn.internal.entity_interface import CityLearnEntityInterfaceService

REPO_ROOT = Path(__file__).resolve().parents[1]
MINUTE_DATASET = REPO_ROOT / "tests" / "data" / "minute_ev_demo"
SCHEMA_2022 = REPO_ROOT / "data/datasets/citylearn_challenge_2022_phase_all_plus_evs/schema.json"
ALL_BUNDLES = {
    "entity_core_electrical": True,
    "entity_community_operational": True,
    "entity_forecasts_existing": True,
    "entity_forecasts_derived": True,
    "entity_temporal_derived": True,
    "entity_action_feedback": True,
    "entity_demand_response": True,
    "entity_robustness": True,
}


def _copy_minute_dataset(tmp_path: Path, name: str = "minute") -> Path:
    dest = tmp_path / name
    shutil.copytree(MINUTE_DATASET, dest)
    return dest


def _load_schema(
    dataset_dir: Path,
    *,
    interface: str = "entity",
    bundles: Mapping[str, bool] | None = None,
) -> Dict[str, Any]:
    schema = json.loads((dataset_dir / "schema.json").read_text(encoding="utf-8"))
    schema["root_directory"] = str(dataset_dir)
    schema["interface"] = interface
    if bundles is not None:
        schema["observation_bundles"] = {k: {"active": bool(v)} for k, v in bundles.items()}
    return schema


def _add_deferrable(dataset_dir: Path, schema: Dict[str, Any], *, profile=None, earliest=0, latest=2) -> None:
    profile = [0.5, 0.25] if profile is None else profile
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


# ---------------------------------------------------------------------------
# Item 1: Deduplication of exact copies & linear twins across entity tables
# ---------------------------------------------------------------------------

def test_item1_dedup_all_entity_tables_and_headroom(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "dedup")
    # Ensure incoming EV state == 2 exists so incoming charger columns are also exercised.
    charger_df = pd.read_csv(ds / "charger_1_1.csv")
    charger_df.loc[0, "electric_vehicle_charger_state"] = 2
    charger_df.loc[0, "electric_vehicle_id"] = "Electric_Vehicle_1"
    charger_df.loc[0, "electric_vehicle_estimated_arrival_time"] = 1
    charger_df.loc[0, "electric_vehicle_estimated_soc_arrival"] = 55.0
    charger_df.to_csv(ds / "charger_1_1.csv", index=False)

    schema = _load_schema(ds, interface="entity", bundles=ALL_BUNDLES)
    schema["observations"]["electric_vehicle_charger_incoming_state"] = {"active": True, "shared_in_central_agent": False}
    schema["observations"]["incoming_electric_vehicle_at_charger_estimated_soc_arrival"] = {
        "active": True, "shared_in_central_agent": False,
    }
    schema["observations"]["incoming_electric_vehicle_at_charger_estimated_arrival_time"] = {
        "active": True, "shared_in_central_agent": False,
    }
    schema["buildings"]["Building_1"]["electrical_service"] = {
        "mode": "single_phase",
        "limits": {"total": {"import_kw": 12.0, "export_kw": 8.0}},
        "observations": {"headroom": True, "violation": True},
    }
    _add_deferrable(ds, schema)

    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        tables = env.entity_specs["tables"]

        # 1a. Storage: drop electrical_storage_soc_ratio and *_energy_kwh_step linear twins
        storage_feats = set(tables["storage"]["features"])
        for dropped in (
            "electrical_storage_soc_ratio",
            "max_charge_energy_kwh_step",
            "max_discharge_energy_kwh_step",
            "available_charge_energy_kwh_step",
            "available_discharge_energy_kwh_step",
        ):
            assert dropped not in storage_feats
        for kept in ("soc", "energy_to_full_kwh", "energy_available_kwh", "max_charge_power_kw", "available_charge_power_kw"):
            assert kept in storage_feats

        # 1b. Building: drop electrical_storage_soc_ratio, *_energy_kwh_step twins, prev_1 copies,
        #     calendar duplicates, and legacy charging_building_*_headroom_kw when core is enabled.
        building_feats = set(tables["building"]["features"])
        for dropped in (
            "electrical_storage_soc_ratio",
            "net_energy_kwh_step",
            "import_energy_kwh_step",
            "export_energy_kwh_step",
            "load_energy_kwh_step",
            "pv_energy_kwh_step",
            "pv_surplus_energy_kwh_step",
            "bess_energy_kwh_step",
            "ev_charging_energy_kwh_step",
            "flexible_charge_energy_capacity_kwh_step",
            "flexible_discharge_energy_capacity_kwh_step",
            "net_energy_prev_1_kwh_step",
            "import_energy_prev_1_kwh_step",
            "export_energy_prev_1_kwh_step",
            "hour_sin",
            "hour_cos",
            "day_type_sin",
            "day_type_cos",
            "month_sin",
            "month_cos",
            "seconds_of_day_sin",
            "seconds_of_day_cos",
            "is_weekend",
            "charging_building_headroom_kw",
            "charging_building_export_headroom_kw",
        ):
            assert dropped not in building_feats, f"Unexpected building feature: {dropped}"
        for kept in (
            "net_power_kw",
            "import_power_kw",
            "export_power_kw",
            "load_power_kw",
            "pv_power_kw",
            "pv_surplus_power_kw",
            "bess_power_kw",
            "ev_charging_power_kw",
            "building_import_headroom_kw",
            "building_export_headroom_kw",
            "flexible_energy_to_full_kwh",
            "flexible_energy_available_kwh",
            "net_energy_prev_3_mean_kwh_step",
        ):
            assert kept in building_feats, f"Missing canonical building feature: {kept}"

        # 1c. District: drop community_*_energy_kwh_step twins, community_net_prev_1_kwh_step, seconds_of_day_*
        district_feats = set(tables["district"]["features"])
        for dropped in (
            "community_net_energy_kwh_step",
            "community_import_energy_kwh_step",
            "community_export_energy_kwh_step",
            "community_pv_energy_kwh_step",
            "community_bess_energy_kwh_step",
            "community_ev_energy_kwh_step",
            "community_flexible_charge_energy_capacity_kwh_step",
            "community_flexible_discharge_energy_capacity_kwh_step",
            "community_net_prev_1_kwh_step",
            "seconds_of_day_sin",
            "seconds_of_day_cos",
        ):
            assert dropped not in district_feats, f"Unexpected district feature: {dropped}"
        for kept in (
            "community_net_power_kw",
            "community_import_power_kw",
            "community_export_power_kw",
            "community_pv_power_kw",
            "community_bess_power_kw",
            "community_ev_power_kw",
            "community_flexible_energy_to_full_kwh",
            "community_flexible_energy_available_kwh",
            "community_net_prev_3_mean_kwh_step",
            "hour_sin",
            "hour_cos",
            "day_type_sin",
            "day_type_cos",
            "month_sin",
            "month_cos",
            "is_weekend",
        ):
            assert kept in district_feats

        # 1d. PV: drop generation_energy_kwh_step
        pv_feats = set(tables["pv"]["features"])
        assert "generation_energy_kwh_step" not in pv_feats
        assert pv_feats == {"generation_power_kw", "installed_power_kw", "generation_capacity_factor_ratio"}

        # 1e. EV & Charger: drop ev.soc_ratio, charger.{applied_energy_kwh_step, avg_power_to_departure_kw,
        #     last_charged_kwh, last_applied_power_kw, connected_ev_energy_available_kwh, connected_ev_energy_to_full_kwh}
        ev_feats = set(tables["ev"]["features"])
        assert "soc_ratio" not in ev_feats
        assert {"soc", "energy_available_kwh", "energy_to_full_kwh"}.issubset(ev_feats)

        charger_feats = set(tables["charger"]["features"])
        for dropped in (
            "applied_energy_kwh_step",
            "avg_power_to_departure_kw",
            "last_charged_kwh",
            "last_applied_power_kw",
            "connected_ev_energy_available_kwh",
            "connected_ev_energy_to_full_kwh",
        ):
            assert dropped not in charger_feats, f"Unexpected charger feature: {dropped}"
        for kept in (
            "commanded_power_kw",
            "applied_power_kw",
            "applied_energy_prev_15m_kwh",
            "connected_ev_soc",
            "energy_to_required_soc_kwh",
            "required_average_power_kw",
            "departure_energy_margin_kwh",
        ):
            assert kept in charger_feats

        # 1f. Deferrable appliance: exact clean 21-feature base set (+ action feedback)
        def_feats = set(tables["deferrable_appliance"]["features"])
        for dropped in (
            "earliest_start_time_step",
            "latest_start_time_step",
            "deadline_time_step",
            "slack_ratio",
            "remaining_duration_hours",
            "cycle_remaining_fraction_ratio",
            "start_energy_kwh_step",
            "current_step_energy_kwh",
            "cycle_load_factor_ratio",
            "cycle_peak_step_offset_ratio",
            "remaining_average_power_kw",
        ):
            assert dropped not in def_feats, f"Unexpected deferrable feature: {dropped}"
        expected_base_def = {
            "pending",
            "running",
            "can_start",
            "deadline_missed",
            "hours_until_earliest_start",
            "hours_until_latest_start",
            "hours_until_deadline",
            "start_window_width_hours",
            "slack_steps",
            "urgency_ratio",
            "cycle_duration_steps",
            "remaining_duration_steps",
            "cycle_energy_kwh",
            "remaining_energy_kwh",
            "current_step_power_kw",
            "start_power_kw",
            "cycle_average_power_kw",
            "cycle_peak_power_kw",
            "priority",
            "must_run",
            "must_start_now",
        }
        assert expected_base_def.issubset(def_feats)

        # Verify flat headroom names are untouched!
        flat_schema = copy.deepcopy(schema)
        flat_schema["interface"] = "flat"
        flat_env = CityLearnEnv(flat_schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
        try:
            flat_env.reset(seed=0)
            flat_names = set(flat_env.observation_names[0])
            assert "charging_building_headroom_kw" in flat_names
            assert "charging_building_export_headroom_kw" in flat_names
        finally:
            flat_env.close()

        assert env.observation_space.contains(obs0)
    finally:
        env.close()


def test_item1_hourly_derived_forecasts_omit_15m_horizon_while_subhourly_keeps_it(tmp_path: Path):
    # Hourly schema (seconds_per_time_step=3600) must omit 15m derived forecast features
    hourly_schema = json.loads(SCHEMA_2022.read_text(encoding="utf-8"))
    hourly_schema["root_directory"] = str(SCHEMA_2022.parent)
    hourly_schema["interface"] = "entity"
    hourly_schema["observation_bundles"] = {"entity_forecasts_derived": {"active": True}}
    hourly_env = CityLearnEnv(hourly_schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs, _ = hourly_env.reset(seed=0)
        b_feats = hourly_env.entity_specs["tables"]["building"]["features"]
        d_feats = hourly_env.entity_specs["tables"]["district"]["features"]
        assert not any("_15m" in f for f in b_feats)
        assert not any("_15m" in f for f in d_feats)
        assert "forecast_load_next_1h_kw" in b_feats
        assert "forecast_price_next_1h" in d_feats
        assert obs["meta"]["forecast_config"]["horizons"] == ["1h", "3h", "6h", "24h"]
    finally:
        hourly_env.close()

    # 15-minute schema (seconds_per_time_step=900) must include 15m derived forecast features
    ds = _copy_minute_dataset(tmp_path, "subhourly_fc")
    sub_schema = _load_schema(ds, interface="entity", bundles={"entity_forecasts_derived": True})
    sub_env = CityLearnEnv(sub_schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs, _ = sub_env.reset(seed=0)
        b_feats = sub_env.entity_specs["tables"]["building"]["features"]
        d_feats = sub_env.entity_specs["tables"]["district"]["features"]
        assert "forecast_load_next_15m_kw" in b_feats
        assert "forecast_price_next_15m" in d_feats
        assert obs["meta"]["forecast_config"]["horizons"] == ["15m", "1h", "3h", "6h", "24h"]
    finally:
        sub_env.close()


def test_item1_observation_contract_has_no_dropped_features():
    dropped_pairs = {
        ("storage", "electrical_storage_soc_ratio"),
        ("building", "electrical_storage_soc_ratio"),
        ("storage", "available_charge_energy_kwh_step"),
        ("storage", "available_discharge_energy_kwh_step"),
        ("building", "net_energy_kwh_step"),
        ("building", "import_energy_kwh_step"),
        ("building", "export_energy_kwh_step"),
        ("building", "load_energy_kwh_step"),
        ("building", "pv_energy_kwh_step"),
        ("building", "pv_surplus_energy_kwh_step"),
        ("building", "bess_energy_kwh_step"),
        ("building", "ev_charging_energy_kwh_step"),
        ("building", "flexible_charge_energy_capacity_kwh_step"),
        ("building", "flexible_discharge_energy_capacity_kwh_step"),
        ("building", "net_energy_prev_1_kwh_step"),
        ("building", "import_energy_prev_1_kwh_step"),
        ("building", "export_energy_prev_1_kwh_step"),
        ("pv", "generation_energy_kwh_step"),
        ("charger", "applied_energy_kwh_step"),
        ("charger", "avg_power_to_departure_kw"),
        ("charger", "last_charged_kwh"),
        ("charger", "last_applied_power_kw"),
        ("charger", "connected_ev_energy_available_kwh"),
        ("charger", "connected_ev_energy_to_full_kwh"),
        ("ev", "soc_ratio"),
        ("district", "community_net_energy_kwh_step"),
        ("district", "community_import_energy_kwh_step"),
        ("district", "community_export_energy_kwh_step"),
        ("district", "community_pv_energy_kwh_step"),
        ("district", "community_bess_energy_kwh_step"),
        ("district", "community_ev_energy_kwh_step"),
        ("district", "community_flexible_charge_energy_capacity_kwh_step"),
        ("district", "community_flexible_discharge_energy_capacity_kwh_step"),
        ("district", "community_net_prev_1_kwh_step"),
        ("district", "seconds_of_day_sin"),
        ("district", "seconds_of_day_cos"),
        ("building", "seconds_of_day_sin"),
        ("building", "seconds_of_day_cos"),
        ("building", "hour_sin"),
        ("building", "hour_cos"),
        ("building", "day_type_sin"),
        ("building", "day_type_cos"),
        ("building", "month_sin"),
        ("building", "month_cos"),
        ("building", "is_weekend"),
    }
    referenced = set()
    for group in observation_contract.ALIASES:
        referenced.update(group)
    for sources, derived in observation_contract.DERIVED_CHANNELS:
        referenced.update(sources)
        referenced.update(derived)
    assert dropped_pairs.isdisjoint(referenced), f"Stale contract refs: {sorted(dropped_pairs & referenced)}"


# ---------------------------------------------------------------------------
# Item 2: Unified sentinel standardization (UNAVAILABLE_SENTINEL = -1.0)
# ---------------------------------------------------------------------------

def test_item2_unified_unavailable_sentinel_flat_entity_and_specs(tmp_path: Path):
    # Legacy CSV values containing -0.1 or NaN normalize to -1.0 in ChargerSimulation
    norm = ChargerSimulation.normalize_soc_series([np.nan, -0.1, -1.0, 0.5, 1.0])
    assert norm[0] == pytest.approx(-1.0)
    assert norm[1] == pytest.approx(-1.0)
    assert norm[2] == pytest.approx(-1.0)
    assert norm[3] == pytest.approx(0.5)
    assert norm[4] == pytest.approx(1.0)

    ds = _copy_minute_dataset(tmp_path, "sentinels")
    charger_df = pd.read_csv(ds / "charger_1_1.csv")
    charger_df["electric_vehicle_charger_state"] = 3
    charger_df["electric_vehicle_id"] = ""
    charger_df["electric_vehicle_departure_time"] = -1
    charger_df["electric_vehicle_required_soc_departure"] = -0.1
    charger_df["electric_vehicle_estimated_arrival_time"] = -1
    charger_df["electric_vehicle_estimated_soc_arrival"] = -0.1
    charger_df.loc[2, "electric_vehicle_charger_state"] = 2
    charger_df.loc[2, "electric_vehicle_id"] = "Electric_Vehicle_1"
    charger_df.loc[2, "electric_vehicle_estimated_arrival_time"] = 1
    charger_df.loc[2, "electric_vehicle_estimated_soc_arrival"] = 0.6
    charger_df.to_csv(ds / "charger_1_1.csv", index=False)

    # Entity interface check
    schema = _load_schema(ds, interface="entity", bundles={"entity_core_electrical": True})
    schema["observations"]["electric_vehicle_charger_incoming_state"] = {"active": True, "shared_in_central_agent": False}
    schema["observations"]["incoming_electric_vehicle_at_charger_estimated_soc_arrival"] = {
        "active": True, "shared_in_central_agent": False,
    }
    schema["observations"]["incoming_electric_vehicle_at_charger_estimated_arrival_time"] = {
        "active": True, "shared_in_central_agent": False,
    }

    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        checked = PassiveEnvChecker(env)
        obs0, _ = checked.reset(seed=0)
        assert env.entity_specs["sentinels"] == {
            "unavailable": -1.0,
            "unlimited_headroom_kw": 1.0e6,
            "masked_contract_value": -9999.0,
            "zero_physical": 0.0,
        }
        assert _table_val(env, obs0, "ev", "soc") == pytest.approx(-1.0)
        assert _table_val(env, obs0, "charger", "connected_ev_soc") == pytest.approx(-1.0)
        assert _table_val(env, obs0, "charger", "connected_ev_required_soc_departure") == pytest.approx(-1.0)
        assert _table_val(env, obs0, "charger", "incoming_ev_estimated_soc_arrival") == pytest.approx(-1.0)
        assert _table_val(env, obs0, "charger", "incoming_ev_required_soc_departure") == pytest.approx(-1.0)
        assert env.observation_space.contains(obs0)
        obs1, _, _, _, _ = checked.step(_zero_entity_actions(env))
        assert env.observation_space.contains(obs1)
    finally:
        env.close()

    # Flat interface check
    flat_schema = copy.deepcopy(schema)
    flat_schema["interface"] = "flat"
    flat_env = CityLearnEnv(flat_schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = flat_env.reset(seed=0)
        obs_map = dict(zip(flat_env.observation_names[0], obs0[0]))
        assert obs_map["connected_electric_vehicle_at_charger_charger_1_1_soc"] == pytest.approx(-1.0)
        assert obs_map["connected_electric_vehicle_at_charger_charger_1_1_required_soc_departure"] == pytest.approx(-1.0)
        assert obs_map["incoming_electric_vehicle_at_charger_charger_1_1_estimated_soc_arrival"] == pytest.approx(-1.0)
        assert flat_env.observation_space[0].contains(np.asarray(obs0[0], dtype=np.float32))
    finally:
        flat_env.close()


# ---------------------------------------------------------------------------
# Item 3: Holiday day_type == 8 & flat-vs-entity cyclic phase parity
# ---------------------------------------------------------------------------

def test_item3_holiday_day_type_8_and_flat_entity_cyclic_phase_parity(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "calendar")
    b_df = pd.read_csv(ds / "Building_1.csv")
    # Rows 0..3: minutes=0 with day_type = 1 (Mon), 6 (Sat), 7 (Sun), 8 (Holiday)
    # Rows 4..5: sub-hourly minutes = 15, 30 at same hour to check fractional hour_sin/hour_cos
    b_df.loc[0, ["month", "hour", "minutes", "day_type"]] = [1, 1, 0, 1]
    b_df.loc[1, ["month", "hour", "minutes", "day_type"]] = [6, 12, 0, 6]
    b_df.loc[2, ["month", "hour", "minutes", "day_type"]] = [12, 24, 0, 7]
    b_df.loc[3, ["month", "hour", "minutes", "day_type"]] = [12, 24, 0, 8]
    b_df.loc[4, ["month", "hour", "minutes", "day_type"]] = [3, 6, 15, 2]
    b_df.loc[5, ["month", "hour", "minutes", "day_type"]] = [3, 6, 30, 2]
    b_df.to_csv(ds / "Building_1.csv", index=False)

    ent_schema = _load_schema(ds, interface="entity", bundles={"entity_temporal_derived": True})
    flat_schema = _load_schema(ds, interface="flat")
    ent_schema["dataset_seconds_per_time_step"] = 900
    flat_schema["dataset_seconds_per_time_step"] = 900

    ent_env = CityLearnEnv(ent_schema, episode_time_steps=7, random_seed=0, export_kpis_on_episode_end=False)
    flat_env = CityLearnEnv(flat_schema, episode_time_steps=7, random_seed=0, export_kpis_on_episode_end=False)
    try:
        ent_obs, _ = ent_env.reset(seed=0)
        flat_env.reset(seed=0)

        ent_rows = []
        flat_rows = []
        for step in range(6):
            ent_rows.append({
                f: _table_val(ent_env, ent_obs, "district", f)
                for f in ("hour_sin", "hour_cos", "day_type_sin", "day_type_cos", "month_sin", "month_cos", "is_weekend")
            })
            flat_rows.append(
                flat_env.buildings[0].observations(include_all=True, normalize=False, periodic_normalization=True)
            )
            if step < 5:
                ent_obs, *_ = ent_env.step(_zero_entity_actions(ent_env))
                flat_env.step([np.zeros(s.shape, dtype=np.float32) for s in flat_env.action_space])

        # Exact parity between flat and entity for whole-hour steps 0..3 (zero 1-hour phase shift)
        for step in range(4):
            for key in ("hour_sin", "hour_cos", "day_type_sin", "day_type_cos", "month_sin", "month_cos"):
                assert ent_rows[step][key] == pytest.approx(flat_rows[step][key], abs=1e-6), (
                    f"Mismatch at step {step} for {key}: entity={ent_rows[step][key]} flat={flat_rows[step][key]}"
                )

        # Holiday (day_type == 8 at step 3) must match Sunday (day_type == 7 at step 2), NOT Monday (step 0)
        assert ent_rows[3]["is_weekend"] == pytest.approx(1.0)
        assert ent_rows[0]["is_weekend"] == pytest.approx(0.0)
        assert ent_rows[1]["is_weekend"] == pytest.approx(1.0)
        assert ent_rows[2]["is_weekend"] == pytest.approx(1.0)
        for key in ("day_type_sin", "day_type_cos"):
            assert ent_rows[3][key] == pytest.approx(ent_rows[2][key], abs=1e-6)
            assert flat_rows[3][key] == pytest.approx(flat_rows[2][key], abs=1e-6)
            assert abs(ent_rows[3][key] - ent_rows[0][key]) > 0.05

        # Sub-hourly precision: 06:15 (step 4) and 06:30 (step 5) produce distinct fractional hour angles
        expected_sin_4 = float(np.sin(2.0 * np.pi * 6.25 / 24.0))
        expected_cos_4 = float(np.cos(2.0 * np.pi * 6.25 / 24.0))
        expected_sin_5 = float(np.sin(2.0 * np.pi * 6.50 / 24.0))
        expected_cos_5 = float(np.cos(2.0 * np.pi * 6.50 / 24.0))
        assert ent_rows[4]["hour_sin"] == pytest.approx(expected_sin_4, abs=1e-6)
        assert ent_rows[4]["hour_cos"] == pytest.approx(expected_cos_4, abs=1e-6)
        assert ent_rows[5]["hour_sin"] == pytest.approx(expected_sin_5, abs=1e-6)
        assert ent_rows[5]["hour_cos"] == pytest.approx(expected_cos_5, abs=1e-6)
    finally:
        ent_env.close()
        flat_env.close()


# ---------------------------------------------------------------------------
# Item 4: Exclude *_without_control counterfactual series from observations
# ---------------------------------------------------------------------------

def test_item4_without_control_excluded_from_observation_sources(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "no_wc")
    schema = _load_schema(ds, interface="flat")
    for key in (
        "non_shiftable_load_without_control",
        "cooling_demand_without_control",
        "heating_demand_without_control",
        "dhw_demand_without_control",
        "indoor_dry_bulb_temperature_without_control",
    ):
        schema["observations"][key] = {"active": True, "shared_in_central_agent": False}

    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        b = env.buildings[0]
        source_names = [name for name, _ in b._energy_simulation_observation_sources]
        assert not any(name.endswith("_without_control") for name in source_names)
        all_obs = b._get_observations_data(include_all=True)
        assert not any(name.endswith("_without_control") for name in all_obs)
        assert not any(name.endswith("_without_control") for name in env.observation_names[0])
        assert env.observation_space[0].contains(np.asarray(obs0[0], dtype=np.float32))
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Item 5: Base pv table non-empty by default, respects solar_generation active:false
# ---------------------------------------------------------------------------

def test_item5_pv_table_non_empty_by_default_and_respects_solar_active_false(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "pv_default")
    # Default: ALL optional bundles disabled, Building_1 has a 4 kW PV array
    schema = _load_schema(ds, interface="entity", bundles={})
    schema["buildings"]["Building_1"]["pv"] = {
        "type": "citylearn.energy_model.PV",
        "autosize": False,
        "attributes": {"nominal_power": 4.0},
    }
    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        pv_spec = env.entity_specs["tables"]["pv"]
        assert pv_spec["features"] == ["generation_power_kw", "installed_power_kw", "generation_capacity_factor_ratio"]
        for feat in pv_spec["features"]:
            assert pv_spec["feature_metadata"][feat]["bundle"] == CityLearnEntityInterfaceService.BASE_BUNDLE
        assert obs0["tables"]["pv"].shape == (1, 3)
        assert _table_val(env, obs0, "pv", "installed_power_kw") == pytest.approx(4.0)
        obs1, *_ = env.step(_zero_entity_actions(env))
        assert env.observation_space.contains(obs1)
    finally:
        env.close()

    # Explicitly disabling solar_generation removes dynamic PV telemetry while preserving nameplate
    schema_off = copy.deepcopy(schema)
    schema_off["observations"]["solar_generation"] = {"active": False, "shared_in_central_agent": False}
    env_off = CityLearnEnv(schema_off, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env_off.reset(seed=0)
        assert env_off.entity_specs["tables"]["pv"]["features"] == ["installed_power_kw"]
    finally:
        env_off.close()


# ---------------------------------------------------------------------------
# Item 6: Explicit _infer_unit() map with zero "unknown" units across schemas
# ---------------------------------------------------------------------------

def test_item6_explicit_unit_map_physical_units_and_zero_unknown():
    infer = CityLearnEntityInterfaceService._infer_unit
    expected = {
        "soc": "ratio",
        "non_shiftable_load": "kwh",
        "solar_generation": "kwh",
        "outdoor_dry_bulb_temperature": "deg_c",
        "outdoor_dry_bulb_temperature_predicted_1": "deg_c",
        "indoor_dry_bulb_temperature": "deg_c",
        "indoor_dry_bulb_temperature_cooling_delta": "deg_c",
        "outdoor_relative_humidity": "percent",
        "outdoor_relative_humidity_predicted_2": "percent",
        "direct_solar_irradiance": "w_per_m2",
        "diffuse_solar_irradiance_predicted_3": "w_per_m2",
        "carbon_intensity": "kgco2_per_kwh",
        "electricity_pricing": "currency_per_kwh",
        "electricity_pricing_predicted_1": "currency_per_kwh",
        "forecast_price_next_1h": "currency_per_kwh",
        "forecast_load_next_1h_kw": "kw",
        "forecast_community_net_next_24h_kw": "kw",
        "dr_activation_price_eur_per_kwh": "eur_per_kwh",
        "dr_shortfall_penalty_eur_per_kwh": "eur_per_kwh",
        "dr_active": "flag",
        "dr_direction": "code",
        "dr_issuer_code": "code",
        "pending": "flag",
        "running": "flag",
        "can_start": "flag",
        "deadline_missed": "flag",
        "must_run": "flag",
        "must_start_now": "flag",
        "slack_steps": "time_step",
        "cycle_duration_steps": "time_step",
        "remaining_duration_steps": "time_step",
        "incoming_ev_hours_until_departure": "h",
        "connected_ev_required_soc_departure": "ratio",
        "incoming_ev_estimated_soc_arrival": "ratio",
        "incoming_ev_required_soc_departure": "ratio",
        "robustness_active": "flag",
        "robustness_observation_corruption_count_previous": "count",
        "charging_phase_L1_power_kw": "kw",
        "charging_phase_L1_headroom_kw": "kw",
        "phase_connection_L1": "flag",
        "escalator_esc_1_power_kw": "kw",
        "escalator_esc_1_minutes_to_next_train": "min",
        "escalator_esc_1_people_detected": "flag",
        "escalator_esc_1_passengers_expected_15min": "count",
        "escalator_esc_1_state": "index",
    }
    for feat, unit in expected.items():
        assert infer(feat) == unit, f"{feat}: expected {unit!r}, got {infer(feat)!r}"

    # Verify zero "unknown" or generic "scalar" units across representative bundled schemas with all bundles active
    for dataset_name in (
        "citylearn_challenge_2022_phase_all_plus_evs",
        "citylearn_three_phase_electrical_service_demo",
        "citylearn_three_phase_dynamic_topology_demo",
        "pt_rec_4",
    ):
        schema = DataSet().get_schema(dataset_name)
        schema["interface"] = "entity"
        schema["observation_bundles"] = {k: {"active": True} for k in ALL_BUNDLES}
        env = CityLearnEnv(schema, episode_time_steps=3, random_seed=0, export_kpis_on_episode_end=False)
        try:
            env.reset(seed=0)
            for table_name, table_spec in env.entity_specs["tables"].items():
                for feat, unit in zip(table_spec["features"], table_spec["units"]):
                    assert unit not in {"unknown", "scalar", ""}, (
                        f"{dataset_name} table={table_name} feature={feat} got unit={unit!r}"
                    )
            for action_table, action_spec in env.entity_specs["actions"].items():
                for feat, unit in zip(action_spec["features"], action_spec["units"]):
                    assert unit not in {"unknown", "scalar", ""}, (
                        f"{dataset_name} action={action_table} feature={feat} got unit={unit!r}"
                    )
        finally:
            env.close()


# ---------------------------------------------------------------------------
# Item 7: meta['endogenous_time_step'] == -1 at t = 0
# ---------------------------------------------------------------------------

def test_item7_endogenous_time_step_minus_one_at_t0(tmp_path: Path):
    ds = _copy_minute_dataset(tmp_path, "endo_t0")
    schema = _load_schema(ds, interface="entity", bundles={"entity_core_electrical": True})
    schema["buildings"]["Building_1"]["electrical_storage"]["attributes"]["initial_soc"] = 0.65
    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        assert obs0["meta"]["time_step"] == 0
        assert obs0["meta"]["endogenous_time_step"] == -1
        # Initial SOC at t = 0 must still be read from index 0 (0.65), never index -1 (0.0)!
        assert _table_val(env, obs0, "storage", "soc") == pytest.approx(0.65, abs=1e-5)

        obs1, *_ = env.step(_zero_entity_actions(env))
        assert obs1["meta"]["time_step"] == 1
        assert obs1["meta"]["endogenous_time_step"] == 0

        obs2, *_ = env.step(_zero_entity_actions(env))
        assert obs2["meta"]["time_step"] == 2
        assert obs2["meta"]["endogenous_time_step"] == 1
    finally:
        env.close()
