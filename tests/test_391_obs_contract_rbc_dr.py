# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Fail-before / pass-after regression tests for CityLearn 3.9.1 PR2.

Covers:
1. RBC PV unit bug (`solar_generation -> pv_power_kw`), `_local_pv_surplus_kw`, and stale `phase_headroom_kw`.
2. Closing all 8 remaining `hidden_faults` derived-channel leak vectors.
3. Adding `dr_baseline_valid` and removing the `-1.0 kW` DR baseline sentinel collision.
4. EV departure countdown 0-based vs 1-based consistency.
5. Entity observation precision fixes (multi-charger V2G netting, live `available_grid_power[t]` headroom,
   mixed limited/unlimited community & phase headroom, EV battery power-curve caps on charger available power,
   post-standby storage SOC & float32 ULP guard, and `temporal_semantics` metadata sync).
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gymnasium")

from citylearn.agents._baseline_engine import _OperationalBaselinePolicy, RBCSmartLocalPolicy
from citylearn.agents._entity_observations import EntityObservationFlattener
from citylearn.agents._rule_engine import RulePolicyBase
from citylearn.citylearn import CityLearnEnv
from citylearn.internal.demand_response import CityLearnDemandResponseService
from citylearn.internal.entity_interface import CityLearnEntityInterfaceService
from citylearn.internal.robustness import CityLearnRobustnessService, RobustnessEvent

REPO_ROOT = Path(__file__).resolve().parents[1]
MINUTE_DATASET = Path(__file__).resolve().parent / "data" / "minute_ev_demo"
PT_REC_4_SCHEMA = REPO_ROOT / "data" / "datasets" / "pt_rec_4" / "evaluation" / "rec_4.json"
PLUS_EVS_SCHEMA = REPO_ROOT / "data" / "datasets" / "citylearn_challenge_2022_phase_all_plus_evs" / "schema.json"


def _zero_entity_actions(env: CityLearnEnv) -> dict:
    return {
        "tables": {
            key: np.zeros(space.shape, dtype=np.float32)
            for key, space in env.action_space["tables"].spaces.items()
        }
    }


def _copy_minute(tmp_path: Path, name: str) -> Path:
    ds = tmp_path / name
    shutil.copytree(MINUTE_DATASET, ds)
    return ds


def _load_schema(ds: Path, *, bundles: dict | None = None) -> dict:
    schema = json.loads((ds / "schema.json").read_text(encoding="utf-8"))
    schema["root_directory"] = str(ds)
    schema["interface"] = "entity"
    if bundles is not None:
        schema["observation_bundles"] = {k: {"active": bool(v)} for k, v in bundles.items()}
    return schema


def _table_val(env: CityLearnEnv, obs: dict, table: str, feature: str, row: int = 0) -> float:
    col = env.entity_specs["tables"][table]["features"].index(feature)
    return float(obs["tables"][table][row, col])


# ---------------------------------------------------------------------------
# Group 1: RBC PV unit bug & stale fallbacks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seconds_per_step", [900.0, 15.0])
def test_group1_entity_flattener_solar_generation_alias_scales_by_step_hours(seconds_per_step: float):
    specs = {
        "tables": {
            "district": {"ids": ["district_0"], "features": ["hour"]},
            "building": {"ids": ["B1"], "features": ["pv_power_kw", "load_power_kw"]},
            "storage": {"ids": [], "features": []},
            "pv": {"ids": [], "features": []},
            "deferrable_appliance": {"ids": [], "features": []},
            "charger": {"ids": [], "features": []},
            "ev": {"ids": [], "features": []},
        }
    }
    payload = {
        "tables": {
            "district": np.array([[12.0]], dtype=np.float32),
            "building": np.array([[8.0, 2.0]], dtype=np.float32),
            "storage": np.zeros((0, 0), dtype=np.float32),
            "pv": np.zeros((0, 0), dtype=np.float32),
            "deferrable_appliance": np.zeros((0, 0), dtype=np.float32),
            "charger": np.zeros((0, 0), dtype=np.float32),
            "ev": np.zeros((0, 0), dtype=np.float32),
        },
        "edges": {},
        "meta": {"seconds_per_time_step": seconds_per_step},
    }
    flattener = EntityObservationFlattener(specs)
    names_fast, vals_fast = flattener.flatten(payload)
    names_ref, vals_ref = flattener.flatten_reference(payload)

    assert names_fast == names_ref
    np.testing.assert_allclose(vals_fast[0], vals_ref[0], atol=1e-12)

    expected_kwh = 8.0 * (seconds_per_step / 3600.0)
    solar_idx = names_fast[0].index("solar_generation")
    assert vals_fast[0][solar_idx] == pytest.approx(expected_kwh, rel=1e-6)


def test_group1_rule_engine_pv_and_local_surplus_use_canonical_kw_and_scale_fallbacks():
    policy = object.__new__(RulePolicyBase)
    policy.step_hours = 0.25

    # Even if solar_generation were present with a different value, pv_power_kw (kW) takes precedence.
    obs_map = {"pv_power_kw": 0, "solar_generation": 1}
    obs = np.array([4.0, 1.0], dtype=np.float64)
    assert policy._pv_generation_power_kw(obs, obs_map) == pytest.approx(4.0)

    # If solar_generation mistakenly held unscaled kW (4.0) alongside pv_power_kw (4.0),
    # preferring pv_power_kw still returns 4.0 kW (not 16.0 kW!).
    obs_mismatch = np.array([4.0, 4.0], dtype=np.float64)
    assert policy._pv_generation_power_kw(obs_mismatch, obs_map) == pytest.approx(4.0)

    # _local_pv_surplus_kw fallback to solar_generation / non_shiftable_load (kWh) divides by step_hours.
    obs_map_kwh = {"solar_generation": 0, "non_shiftable_load": 1}
    obs_kwh = np.array([1.5, 0.5], dtype=np.float64)  # 6.0 kW PV - 2.0 kW load = 4.0 kW surplus
    assert policy._local_pv_surplus_kw(obs_kwh, obs_map_kwh) == pytest.approx(4.0)


def test_group1_baseline_engine_headroom_reads_canonical_import_phase_headroom_kw():
    obs_map = {"import_phase_headroom_kw": 0}
    obs = np.array([6.5], dtype=np.float64)

    op = object.__new__(_OperationalBaselinePolicy)
    assert op._get_headroom_kw(obs, obs_map) == pytest.approx(6.5)

    smart = object.__new__(RBCSmartLocalPolicy)
    assert smart._get_headroom_kw(obs, obs_map) == pytest.approx(6.5)


def test_group1_pt_rec_4_without_solar_generation_no_4x_rbc_pv_error():
    schema = json.loads(PT_REC_4_SCHEMA.read_text(encoding="utf-8"))
    schema["root_directory"] = str(PT_REC_4_SCHEMA.parents[1])
    schema["interface"] = "entity"
    schema["observations"] = {k: v for k, v in schema.get("observations", {}).items() if k != "solar_generation"}
    schema.setdefault("observation_bundles", {})["entity_core_electrical"] = {"active": True}

    env = CityLearnEnv(
        schema,
        central_agent=True,
        simulation_start_time_step=5028,
        simulation_end_time_step=5035,
        episode_time_steps=8,
        random_seed=0,
        render_mode="none",
        export_kpis_on_episode_end=False,
    )
    try:
        obs, _ = env.reset(seed=0)
        obs, *_ = env.step(_zero_entity_actions(env))
        flattener = EntityObservationFlattener(env.entity_specs)
        names_list, vecs = flattener.flatten(obs)
        policy = object.__new__(RulePolicyBase)
        policy.step_hours = env.seconds_per_time_step / 3600.0
        for b_idx, building in enumerate(env.buildings):
            expected_pv_kw = abs(float(building.solar_generation[0])) / policy.step_hours
            obs_map = {name: i for i, name in enumerate(names_list[b_idx])}
            assert policy._pv_generation_power_kw(vecs[b_idx], obs_map) == pytest.approx(expected_pv_kw, abs=1e-5)
            assert vecs[b_idx][obs_map["solar_generation"]] == pytest.approx(
                expected_pv_kw * policy.step_hours, abs=1e-5
            )
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Group 2: Close all 8 remaining hidden_faults leak vectors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,event,selected",
    [
        (
            "1a_dep_hours",
            {"target_type": "charger", "target_id": "*", "target_feature": "connected_ev_departure_time_step"},
            {"charger": ["hours_until_departure"]},
        ),
        (
            "1b_dep_ratio",
            {"target_type": "charger", "target_id": "*", "target_feature": "connected_ev_departure_time_step"},
            {"charger": ["time_until_departure_ratio"]},
        ),
        (
            "1c_dep_req_power",
            {"target_type": "charger", "target_id": "*", "target_feature": "connected_ev_departure_time_step"},
            {"charger": ["required_average_power_kw"]},
        ),
        (
            "1d_dep_max_deliv",
            {"target_type": "charger", "target_id": "*", "target_feature": "connected_ev_departure_time_step"},
            {"charger": ["max_deliverable_energy_until_departure_kwh"]},
        ),
        (
            "1e_dep_margin",
            {"target_type": "charger", "target_id": "*", "target_feature": "connected_ev_departure_time_step"},
            {"charger": ["departure_energy_margin_kwh"]},
        ),
        (
            "1f_dep_feas",
            {"target_type": "charger", "target_id": "*", "target_feature": "connected_ev_departure_time_step"},
            {"charger": ["departure_feasibility_ratio"]},
        ),
        (
            "1g_dep_min_act",
            {"target_type": "charger", "target_id": "*", "target_feature": "connected_ev_departure_time_step"},
            {"charger": ["min_required_action_normalized"]},
        ),
        (
            "1h_inc_dep_hours",
            {"target_type": "charger", "target_id": "*", "target_feature": "incoming_ev_departure_time_step"},
            {"charger": ["incoming_ev_hours_until_departure"]},
        ),
        (
            "1i_inc_dep_ratio",
            {"target_type": "charger", "target_id": "*", "target_feature": "incoming_ev_departure_time_step"},
            {"charger": ["incoming_ev_time_until_departure_ratio"]},
        ),
        (
            "2a_indoor_cool_delta",
            {"target_type": "building", "target_id": "*", "target_feature": "indoor_dry_bulb_temperature"},
            {"building": ["indoor_dry_bulb_temperature_cooling_delta"]},
        ),
        (
            "2b_indoor_heat_delta",
            {"target_type": "building", "target_id": "*", "target_feature": "indoor_dry_bulb_temperature"},
            {"building": ["indoor_dry_bulb_temperature_heating_delta"]},
        ),
        (
            "3a_chg_applied_mean15m",
            {"target_type": "charger", "target_id": "*", "target_feature": "applied_power_kw"},
            {"charger": ["applied_power_mean_prev_15m_kw"]},
        ),
        (
            "3b_chg_applied_energy15m",
            {"target_type": "charger", "target_id": "*", "target_feature": "applied_power_kw"},
            {"charger": ["applied_energy_prev_15m_kwh"]},
        ),
        (
            "3c_chg_proj_err",
            {"target_type": "charger", "target_id": "*", "target_feature": "applied_power_kw"},
            {"charger": ["last_projection_error_kw"]},
        ),
        (
            "4a_sto_applied_mean15m",
            {"target_type": "storage", "target_id": "*", "target_feature": "last_applied_power_kw"},
            {"storage": ["applied_power_mean_prev_15m_kw"]},
        ),
        (
            "4b_sto_applied_energy15m",
            {"target_type": "storage", "target_id": "*", "target_feature": "last_applied_power_kw"},
            {"storage": ["applied_energy_prev_15m_kwh"]},
        ),
        (
            "4c_sto_proj_err",
            {"target_type": "storage", "target_id": "*", "target_feature": "last_applied_power_kw"},
            {"storage": ["last_projection_error_kw"]},
        ),
        (
            "5_net_to_phase_power",
            {"target_type": "building", "target_id": "*", "target_feature": "net_power_kw"},
            {"building": ["charging_phase_L1_power_kw"]},
        ),
        (
            "6_conn_state_to_chg_soc",
            {"target_type": "charger", "target_id": "*", "target_feature": "connected_state"},
            {"charger": ["connected_ev_soc"]},
        ),
        (
            "7_conn_state_to_ev_soc",
            {"target_type": "charger", "target_id": "*", "target_feature": "connected_state"},
            {"ev": ["soc"]},
        ),
        (
            "8a_bldg_imp_hd_to_comm",
            {"target_type": "building", "target_id": "*", "target_feature": "building_import_headroom_kw"},
            {"district": ["community_building_headroom_kw"]},
        ),
        (
            "8b_bldg_exp_hd_to_comm",
            {"target_type": "building", "target_id": "*", "target_feature": "building_export_headroom_kw"},
            {"district": ["community_building_export_headroom_kw"]},
        ),
        (
            "8c_bldg_phase_imp_hd_to_comm",
            {"target_type": "building", "target_id": "*", "target_feature": "import_phase_headroom_kw"},
            {"district": ["community_phase_headroom_kw"]},
        ),
        (
            "8d_bldg_phase_exp_hd_to_comm",
            {"target_type": "building", "target_id": "*", "target_feature": "export_phase_headroom_kw"},
            {"district": ["community_phase_export_headroom_kw"]},
        ),
    ],
)
def test_group2_hidden_faults_closes_all_8_leak_vectors(tmp_path: Path, case_name: str, event: dict, selected: dict):
    ds = _copy_minute(tmp_path, f"hf_{case_name}")
    schema = _load_schema(
        ds,
        bundles={
            "entity_core_electrical": True,
            "entity_community_operational": True,
            "entity_action_feedback": True,
        },
    )
    schema["observations"]["indoor_dry_bulb_temperature"] = {"active": True, "shared_in_central_agent": False}
    schema["observations"]["indoor_dry_bulb_temperature_cooling_delta"] = {"active": True, "shared_in_central_agent": False}
    schema["observations"]["indoor_dry_bulb_temperature_heating_delta"] = {"active": True, "shared_in_central_agent": False}
    schema["observations"]["incoming_electric_vehicle_at_charger_estimated_soc_arrival"] = {
        "active": True,
        "shared_in_central_agent": False,
    }
    schema["buildings"]["Building_1"]["electrical_service"] = {
        "mode": "three_phase",
        "default_phase_split": "balanced",
        "limits": {
            "total": {"import_kw": 12.0, "export_kw": 8.0},
            "per_phase": {
                "L1": {"import_kw": 5.0, "export_kw": 3.0},
                "L2": {"import_kw": 5.0, "export_kw": 3.0},
                "L3": {"import_kw": 5.0, "export_kw": 3.0},
            },
        },
        "observations": {"headroom": True, "violation": True, "phase_encoding": True},
    }
    row = {
        "event_id": f"e_{case_name}",
        "module": "observation",
        "start_time_step": 0,
        "end_time_step": 2,
        "mode": "bias",
        "value": 0.5,
        **event,
    }
    pd.DataFrame([row]).to_csv(ds / "events.csv", index=False)
    schema["robustness"] = {
        "enabled": True,
        "events_file": "events.csv",
        "agent_observation_contract": {
            "mode": "hidden_faults",
            "features": selected,
        },
    }
    with pytest.raises(ValueError, match="uncorrupted alternate"):
        CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)


# ---------------------------------------------------------------------------
# Group 3: dr_baseline_valid & removal of -1.0 kW DR baseline sentinel
# ---------------------------------------------------------------------------


def test_group3_dr_baseline_valid_flag_replaces_minus_one_sentinel(tmp_path: Path):
    assert not hasattr(CityLearnDemandResponseService, "INVALID_BASELINE_SENTINEL")
    assert "dr_baseline_valid" in CityLearnEntityInterfaceService.DEMAND_RESPONSE_DISTRICT_FEATURES
    assert CityLearnEntityInterfaceService.FEATURE_UNIT_MAP["dr_baseline_valid"] == "flag"

    ds = _copy_minute(tmp_path, "dr_valid_flag")
    pd.DataFrame([
        {
            "request_id": "dr_invalid",
            "issuer": "dso",
            "direction": "down",
            "start_time_step": 0,
            "end_time_step": 0,
            "target_power_kw": 1.0,
            "activation_price_eur_per_kwh": 2.0,
            "shortfall_penalty_eur_per_kwh": 5.0,
            "tolerance_power_kw": 0.0,
        },
        {
            "request_id": "dr_valid",
            "issuer": "dso",
            "direction": "down",
            "start_time_step": 4,
            "end_time_step": 4,
            "target_power_kw": 1.0,
            "activation_price_eur_per_kwh": 2.0,
            "shortfall_penalty_eur_per_kwh": 5.0,
            "tolerance_power_kw": 0.0,
        },
    ]).to_csv(ds / "dr.csv", index=False)
    schema = _load_schema(ds, bundles={"entity_demand_response": True})
    schema["demand_response"] = {"enabled": True, "requests_file": "dr.csv"}

    env = CityLearnEnv(schema, episode_time_steps=8, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs0)
        # Active at t=0 with insufficient history -> invalid baseline emits valid=0.0, power=0.0 (not -1.0).
        assert _table_val(env, obs0, "district", "dr_active") == pytest.approx(1.0)
        assert _table_val(env, obs0, "district", "dr_baseline_valid") == pytest.approx(0.0)
        assert _table_val(env, obs0, "district", "dr_baseline_power_kw") == pytest.approx(0.0)

        # Inactive at t=1 -> valid=0.0, power=0.0.
        obs1, *_ = env.step(_zero_entity_actions(env))
        assert _table_val(env, obs1, "district", "dr_active") == pytest.approx(0.0)
        assert _table_val(env, obs1, "district", "dr_baseline_valid") == pytest.approx(0.0)
        assert _table_val(env, obs1, "district", "dr_baseline_power_kw") == pytest.approx(0.0)

        # Active at t=4 with 4 settled steps -> valid=1.0 and real baseline.
        obs = obs1
        for _ in range(3):
            obs, *_ = env.step(_zero_entity_actions(env))
        assert env.observation_space.contains(obs)
        assert _table_val(env, obs, "district", "dr_active") == pytest.approx(1.0)
        assert _table_val(env, obs, "district", "dr_baseline_valid") == pytest.approx(1.0)
        assert _table_val(env, obs, "district", "dr_baseline_power_kw") > 0.0
    finally:
        env.close()


def test_group3_dr_negative_export_baseline_minus_one_kw_is_perturbed_under_robustness():
    service = object.__new__(CityLearnRobustnessService)
    service.random_seed = 0
    service.env = None
    service.missing_replacement_value = -9999.0
    service._stuck_values = {}

    assert not service._is_sentinel_bearing_observation("district", "dr_baseline_power_kw")
    assert not service._is_sentinel_bearing_observation("building", "dr_baseline_power_kw")

    event = RobustnessEvent(
        event_id="dr_bias",
        event_domain="SENSOR_CHANNEL",
        module="observation",
        target_type="district",
        target_id="*",
        target_feature="dr_baseline_power_kw",
        start_time_step=0,
        end_time_step=5,
        mode="bias",
        value=5.0,
        std=0.0,
        min_value=None,
        max_value=None,
        replacement_value=None,
        delay_steps=0,
        order=0,
    )
    perturbed = service._apply_observation_value(
        event,
        -1.0,
        "district:district_0:dr_baseline_power_kw",
        1,
        target_type="district",
        feature="dr_baseline_power_kw",
    )
    assert perturbed == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# Group 4: EV departure countdown 0-based vs 1-based consistency
# ---------------------------------------------------------------------------


def test_group4_zero_based_departure_countdown_reports_usable_steps_and_keeps_one_based_unchanged(tmp_path: Path):
    # 1. Zero-based schedule: state=1 on t=0,1 with dep=[1, 0], then state=3 on t=2.
    ds0 = _copy_minute(tmp_path, "ev_zero_based")
    c_df = pd.read_csv(ds0 / "charger_1_1.csv")
    c_df["electric_vehicle_charger_state"] = 3
    c_df["electric_vehicle_departure_time"] = -1.0
    c_df["electric_vehicle_required_soc_departure"] = -1.0
    c_df.loc[0, "electric_vehicle_charger_state"] = 1
    c_df.loc[0, "electric_vehicle_id"] = "Electric_Vehicle_1"
    c_df.loc[0, "electric_vehicle_departure_time"] = 1.0
    c_df.loc[0, "electric_vehicle_required_soc_departure"] = 80.0
    c_df.loc[1, "electric_vehicle_charger_state"] = 1
    c_df.loc[1, "electric_vehicle_id"] = "Electric_Vehicle_1"
    c_df.loc[1, "electric_vehicle_departure_time"] = 0.0
    c_df.loc[1, "electric_vehicle_required_soc_departure"] = 80.0
    c_df.to_csv(ds0 / "charger_1_1.csv", index=False)

    schema0 = _load_schema(ds0, bundles={"entity_core_electrical": True})
    env0 = CityLearnEnv(schema0, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        step_hours = env0.seconds_per_time_step / 3600.0
        obs0, _ = env0.reset(seed=0)
        assert env0.observation_space.contains(obs0)
        # t=0: dep=1 on 0-based -> 2 full usable steps remain.
        assert _table_val(env0, obs0, "charger", "hours_until_departure") == pytest.approx(2.0 * step_hours)

        obs1, *_ = env0.step(_zero_entity_actions(env0))
        assert env0.observation_space.contains(obs1)
        # t=1: dep=0 on 0-based -> 1 full usable step remains (never 0.0 h or 1e6 infeasibility!).
        assert _table_val(env0, obs1, "charger", "hours_until_departure") == pytest.approx(1.0 * step_hours)
        assert _table_val(env0, obs1, "charger", "max_deliverable_energy_until_departure_kwh") > 0.5
        assert _table_val(env0, obs1, "charger", "departure_feasibility_ratio") < 100.0
    finally:
        env0.close()

    # 2. One-based schedule (minute_ev_demo: dep=[4, 3, 2, 1]): 100% unchanged.
    ds1 = _copy_minute(tmp_path, "ev_one_based")
    schema1 = _load_schema(ds1, bundles={"entity_core_electrical": True})
    env1 = CityLearnEnv(schema1, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        step_hours = env1.seconds_per_time_step / 3600.0
        obs, _ = env1.reset(seed=0)
        assert _table_val(env1, obs, "charger", "hours_until_departure") == pytest.approx(4.0 * step_hours)
        obs, *_ = env1.step(_zero_entity_actions(env1))
        assert _table_val(env1, obs, "charger", "hours_until_departure") == pytest.approx(3.0 * step_hours)
    finally:
        env1.close()


# ---------------------------------------------------------------------------
# Group 5: Entity observation precision fixes
# ---------------------------------------------------------------------------


def test_group5a_multi_charger_v2g_does_not_net_out_positive_ev_load(tmp_path: Path):
    ds = _copy_minute(tmp_path, "v2g_netting")
    shutil.copyfile(ds / "charger_1_1.csv", ds / "charger_1_2.csv")
    c2_df = pd.read_csv(ds / "charger_1_2.csv")
    c2_df["electric_vehicle_id"] = "Electric_Vehicle_2"
    c2_df.to_csv(ds / "charger_1_2.csv", index=False)

    b_df = pd.read_csv(ds / "Building_1.csv")
    b_df["non_shiftable_load"] = 0.5  # 2.0 kW at 15-min
    b_df["solar_generation"] = 1.25   # 5.0 kW at 15-min
    b_df.to_csv(ds / "Building_1.csv", index=False)

    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    schema["buildings"]["Building_1"]["pv"] = {
        "type": "citylearn.energy_model.PV",
        "autosize": False,
        "attributes": {"generation_mode": "absolute", "nominal_power": 10.0},
    }
    schema["electric_vehicles_def"]["Electric_Vehicle_2"] = copy.deepcopy(
        schema["electric_vehicles_def"]["Electric_Vehicle_1"]
    )
    schema["electric_vehicles_def"]["Electric_Vehicle_1"]["battery"]["attributes"]["initial_soc"] = 0.5
    schema["electric_vehicles_def"]["Electric_Vehicle_2"]["battery"]["attributes"]["initial_soc"] = 0.5
    schema["buildings"]["Building_1"]["chargers"]["charger_1_2"] = {
        **copy.deepcopy(schema["buildings"]["Building_1"]["chargers"]["charger_1_1"]),
        "charger_simulation": "charger_1_2.csv",
    }
    for cid in ("charger_1_1", "charger_1_2"):
        schema["buildings"]["Building_1"]["chargers"][cid]["attributes"]["min_charging_power"] = 0.0
        schema["buildings"]["Building_1"]["chargers"][cid]["attributes"]["min_discharging_power"] = 0.0
        schema["buildings"]["Building_1"]["chargers"][cid]["attributes"]["max_charging_power"] = 8.0
        schema["buildings"]["Building_1"]["chargers"][cid]["attributes"]["max_discharging_power"] = 8.0
        schema["buildings"]["Building_1"]["chargers"][cid]["attributes"]["efficiency"] = 1.0
        schema["buildings"]["Building_1"]["chargers"][cid]["attributes"]["charge_efficiency_curve"] = [[0.0, 1.0], [1.0, 1.0]]
        schema["buildings"]["Building_1"]["chargers"][cid]["attributes"]["discharge_efficiency_curve"] = [[0.0, 1.0], [1.0, 1.0]]

    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        actions = _zero_entity_actions(env)
        # Charger 1 charges at +4.0 kW (0.5 * 8 kW), Charger 2 discharges V2G at -3.0 kW (-0.375 * 8 kW).
        actions["tables"]["charger"][0, 0] = 0.5
        actions["tables"]["charger"][1, 0] = -0.375
        obs1, *_ = env.step(actions)

        # Gross load must include +4.0 kW from charger 1 (2.0 + 4.0 = 6.0 kW), NOT netted +1.0 kW (3.0 kW).
        assert _table_val(env, obs1, "building", "load_power_kw") == pytest.approx(6.0, abs=0.05)
        assert _table_val(env, obs1, "building", "pv_surplus_power_kw") == pytest.approx(0.0, abs=1e-4)
        # Signed net EV power stays +1.0 kW.
        assert _table_val(env, obs1, "building", "ev_charging_power_kw") == pytest.approx(1.0, abs=0.05)
    finally:
        env.close()


def test_group5b_live_available_grid_power_headroom_no_one_step_lag(tmp_path: Path):
    ds = _copy_minute(tmp_path, "agp_live_hd")
    b_df = pd.read_csv(ds / "Building_1.csv")
    b_df["non_shiftable_load"] = 0.25  # 1.0 kW
    b_df["solar_generation"] = 0.0
    b_df.to_csv(ds / "Building_1.csv", index=False)

    # Dimming at step 1 (12 -> 2.5 kW), release via NaN at step 2 (-> 12.0 kW).
    pd.DataFrame({"Building_1": [12.0, 2.5, np.nan, 12.0, 12.0, 12.0, 12.0, 12.0]}).to_csv(
        ds / "agp.csv", index=False
    )
    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    schema["buildings"]["Building_1"]["electrical_service"] = {
        "mode": "single_phase",
        "limits": {"total": {"import_kw": 12.0}},
        "available_grid_power": {"filename": "agp.csv", "column": "Building_1"},
        "observations": {"headroom": True, "violation": True, "phase_encoding": True},
    }
    schema["buildings"]["Building_1"]["chargers"]["charger_1_1"]["attributes"]["min_charging_power"] = 0.0
    schema["buildings"]["Building_1"]["chargers"]["charger_1_1"]["attributes"]["max_charging_power"] = 7.2

    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        assert _table_val(env, obs0, "building", "building_import_headroom_kw") == pytest.approx(12.0, abs=1e-4)

        # Step 0 -> 1: dimming onset (agp[1] = 2.5 kW, settled load at t=0 was 1.0 kW -> headroom = 1.5 kW).
        obs1, *_ = env.step(_zero_entity_actions(env))
        assert _table_val(env, obs1, "building", "building_import_headroom_kw") == pytest.approx(1.5, abs=1e-4)
        assert _table_val(env, obs1, "charger", "available_charge_power_kw") == pytest.approx(1.5, abs=1e-4)

        # Step 1 -> 2: dimming release (agp[2] = NaN -> static 12.0 kW, settled load 1.0 kW -> headroom = 11.0 kW).
        obs2, *_ = env.step(_zero_entity_actions(env))
        assert _table_val(env, obs2, "building", "building_import_headroom_kw") == pytest.approx(11.0, abs=1e-4)
        assert _table_val(env, obs2, "charger", "available_charge_power_kw") == pytest.approx(7.2, abs=1e-4)
    finally:
        env.close()


def test_group5c_mixed_limited_unlimited_community_and_phase_headroom_reports_unlimited(tmp_path: Path):
    ds = _copy_minute(tmp_path, "mixed_headroom")
    shutil.copyfile(ds / "Building_1.csv", ds / "Building_2.csv")
    schema = _load_schema(
        ds,
        bundles={"entity_core_electrical": True, "entity_community_operational": True},
    )
    # Building 1 has a 12 kW total limit AND only L1 limited (L2, L3 unlimited).
    schema["buildings"]["Building_1"]["electrical_service"] = {
        "mode": "three_phase",
        "default_phase_split": "balanced",
        "limits": {
            "total": {"import_kw": 12.0},
            "per_phase": {"L1": {"import_kw": 5.0}},
        },
        "observations": {"headroom": True},
    }
    # Building 2 is completely unlimited.
    b2 = copy.deepcopy(schema["buildings"]["Building_1"])
    b2["energy_simulation"] = "Building_2.csv"
    b2["chargers"] = {}
    b2.pop("electrical_service", None)
    schema["buildings"]["Building_2"] = b2

    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        unlimited = CityLearnEntityInterfaceService.UNLIMITED_HEADROOM_KW
        assert _table_val(env, obs0, "building", "building_import_headroom_kw", row=0) == pytest.approx(12.0)
        assert _table_val(env, obs0, "building", "building_import_headroom_kw", row=1) == pytest.approx(unlimited)
        # Mixed limited + unlimited building -> community headroom must be UNLIMITED_HEADROOM_KW (not 12.0!).
        assert _table_val(env, obs0, "district", "community_building_headroom_kw") == pytest.approx(unlimited)
        # Mixed limited L1 + unlimited L2/L3 -> phase aggregate must be UNLIMITED_HEADROOM_KW (not 5.0!).
        assert _table_val(env, obs0, "building", "import_phase_headroom_kw", row=0) == pytest.approx(unlimited)
        assert _table_val(env, obs0, "district", "community_phase_headroom_kw") == pytest.approx(unlimited)
    finally:
        env.close()


def test_group5d_charger_available_power_capped_by_ev_battery_power_curve(tmp_path: Path):
    ds = _copy_minute(tmp_path, "ev_bat_cap")
    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    charger_attrs = schema["buildings"]["Building_1"]["chargers"]["charger_1_1"]["attributes"]
    charger_attrs.update(
        max_charging_power=10.0,
        max_discharging_power=10.0,
        min_charging_power=0.0,
        min_discharging_power=0.0,
        efficiency=1.0,
        charge_efficiency_curve=[[0.0, 1.0], [1.0, 1.0]],
        discharge_efficiency_curve=[[0.0, 1.0], [1.0, 1.0]],
    )
    schema["electric_vehicles_def"]["Electric_Vehicle_1"]["battery"]["attributes"] = {
        "capacity": 50.0,
        "nominal_power": 3.0,
        "initial_soc": 0.90,
        "efficiency": 1.0,
        "depth_of_discharge": 1.0,
        "loss_coefficient": 0.0,
        "capacity_loss_coefficient": 0.0,
        "power_efficiency_curve": [[0.0, 1.0], [1.0, 1.0]],
        "capacity_power_curve": [[0.0, 1.0], [0.8, 1.0], [1.0, 0.2]],  # at SOC=0.90 -> 0.6 * 3.0 = 1.8 kW
        "discharge_power_curve": [[0.0, 0.2], [0.5, 1.0], [1.0, 0.5]],  # at SOC=0.90 -> 0.6 * 3.0 = 1.8 kW
    }

    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        # Charger is 10 kW and 5 kWh to full (5 kW over 1h), but EV battery tapers to 1.8 kW!
        assert _table_val(env, obs0, "charger", "available_charge_power_kw") == pytest.approx(1.8, abs=1e-3)
        assert _table_val(env, obs0, "charger", "available_discharge_power_kw") == pytest.approx(1.8, abs=1e-3)
    finally:
        env.close()


def test_group5e_storage_soc_post_standby_and_float32_ulp_guard(tmp_path: Path):
    # Case 1: loss_coefficient=0.0, cap=7.0, clc=0.0007 -> full charge must report can_charge=0.0 (no ULP false positive).
    ds1 = _copy_minute(tmp_path, "sto_ulp")
    schema1 = _load_schema(ds1, bundles={"entity_core_electrical": True})
    schema1["buildings"]["Building_1"]["chargers"] = {}
    schema1["buildings"]["Building_1"]["electrical_storage"]["attributes"] = {
        "capacity": 7.0,
        "nominal_power": 7.0,
        "initial_soc": 0.9,
        "efficiency": 0.9,
        "depth_of_discharge": 1.0,
        "loss_coefficient": 0.0,
        "capacity_loss_coefficient": 0.0007,
        "power_efficiency_curve": [[0.0, 0.9], [1.0, 0.9]],
        "capacity_power_curve": [[0.0, 1.0], [1.0, 1.0]],
    }
    env1 = CityLearnEnv(schema1, episode_time_steps=5, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env1.reset(seed=0)
        act_full = _zero_entity_actions(env1)
        act_full["tables"]["building"][0, 0] = 1.0
        obs1, *_ = env1.step(act_full)
        # Now battery is at degraded_capacity; next +1.0 step will apply 0.0 kWh.
        can_charge_1 = _table_val(env1, obs1, "storage", "can_charge")
        avail_1 = _table_val(env1, obs1, "storage", "available_charge_power_kw")
        env1.step(act_full)
        applied_kwh = float(env1.buildings[0].electrical_storage_electricity_consumption[1])
        assert applied_kwh == pytest.approx(0.0, abs=1e-9)
        assert can_charge_1 == pytest.approx(0.0)
        assert avail_1 == pytest.approx(0.0, abs=1e-9)
    finally:
        env1.close()

    # Case 2: loss_coefficient=0.004 -> after full charge + next_time_step() standby decay,
    # entity storage obs must read post-standby soc[t] and report can_charge=1.0 & positive power.
    ds2 = _copy_minute(tmp_path, "sto_standby")
    schema2 = _load_schema(ds2, bundles={"entity_core_electrical": True})
    schema2["buildings"]["Building_1"]["chargers"] = {}
    schema2["buildings"]["Building_1"]["electrical_storage"]["attributes"] = {
        "capacity": 10.0,
        "nominal_power": 10.0,
        "initial_soc": 0.95,
        "efficiency": 0.9,
        "depth_of_discharge": 1.0,
        "loss_coefficient": 0.004,
        "capacity_loss_coefficient": 0.001,
        "power_efficiency_curve": [[0.0, 0.9], [1.0, 0.9]],
        "capacity_power_curve": [[0.0, 1.0], [1.0, 1.0]],
    }
    env2 = CityLearnEnv(schema2, episode_time_steps=5, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env2.reset(seed=0)
        act_full = _zero_entity_actions(env2)
        act_full["tables"]["building"][0, 0] = 1.0
        obs1, *_ = env2.step(act_full)
        storage = env2.buildings[0].electrical_storage
        assert _table_val(env2, obs1, "storage", "soc") == pytest.approx(float(storage.soc[1]), abs=1e-6)
        assert _table_val(env2, obs1, "storage", "can_charge") == pytest.approx(1.0)
        assert _table_val(env2, obs1, "storage", "available_charge_power_kw") > 0.01
    finally:
        env2.close()


def test_group5f_obs_meta_temporal_semantics_matches_entity_specs(tmp_path: Path):
    ds = _copy_minute(tmp_path, "meta_sync")
    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        assert "event_boundary" in obs0["meta"]["temporal_semantics"]
        assert obs0["meta"]["temporal_semantics"] == env.entity_specs["temporal_semantics"]
    finally:
        env.close()


def test_group5b_agp_nan_to_finite_without_static_limit_updates_both_headroom_columns(tmp_path: Path):
    # Verify _baseline_engine prefers canonical building_import_headroom_kw ahead of charging_building_headroom_kw.
    obs_map = {"charging_building_headroom_kw": 0, "building_import_headroom_kw": 1}
    obs_vec = np.array([12.0, 1.5], dtype=np.float64)
    assert object.__new__(_OperationalBaselinePolicy)._get_headroom_kw(obs_vec, obs_map) == pytest.approx(1.5)
    assert object.__new__(RBCSmartLocalPolicy)._get_headroom_kw(obs_vec, obs_map) == pytest.approx(1.5)

    for core_enabled, col_name in ((True, "building_import_headroom_kw"), (False, "charging_building_headroom_kw")):
        ds = _copy_minute(tmp_path, f"agp_nan_to_fin_{int(core_enabled)}")
        b_df = pd.read_csv(ds / "Building_1.csv")
        b_df["non_shiftable_load"] = 0.25  # 1.0 kW
        b_df["solar_generation"] = 0.0
        b_df.to_csv(ds / "Building_1.csv", index=False)
        pd.DataFrame({"Building_1": [12.0, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5]}).to_csv(
            ds / "agp.csv", index=False
        )
        schema = _load_schema(ds, bundles={"entity_core_electrical": core_enabled})
        schema["buildings"]["Building_1"]["electrical_service"] = {
            "mode": "single_phase",
            "limits": {},
            "available_grid_power": {"filename": "agp.csv", "column": "Building_1"},
            "observations": {"headroom": True, "violation": True},
        }
        env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
        try:
            # Replace step 0 with NaN so t=0 has no limit (state['building_headroom_kw'] is None) and t=1 transitions NaN -> 2.5 kW.
            agp = env.buildings[0]._available_grid_power
            agp.data.replace_column("Building_1", np.array([np.nan, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5]))
            obs0, _ = env.reset(seed=0)
            assert _table_val(env, obs0, "building", col_name) == pytest.approx(
                CityLearnEntityInterfaceService.UNLIMITED_HEADROOM_KW
            )
            obs1, *_ = env.step(_zero_entity_actions(env))
            # t=1: agp[1]=2.5 kW minus settled t=0 load 1.0 kW = 1.5 kW (never 0.0!).
            assert _table_val(env, obs1, "building", col_name) == pytest.approx(1.5, abs=1e-4)
        finally:
            env.close()


def test_group5b_agp_terminal_step_clamps_to_last_row_not_unlimited(tmp_path: Path):
    ds = _copy_minute(tmp_path, "agp_terminal_clamp")
    b_df = pd.read_csv(ds / "Building_1.csv")
    b_df["non_shiftable_load"] = 0.25  # 1.0 kW
    b_df["solar_generation"] = 0.0
    b_df.to_csv(ds / "Building_1.csv", index=False)
    pd.DataFrame({"Building_1": [10.0, 6.0, 4.0, 3.0, 3.0, 3.0, 3.0, 3.0]}).to_csv(
        ds / "agp.csv", index=False
    )
    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    schema["buildings"]["Building_1"]["electrical_service"] = {
        "mode": "single_phase",
        "limits": {},
        "available_grid_power": {"filename": "agp.csv", "column": "Building_1"},
        "observations": {"headroom": True, "violation": True},
    }
    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        for _ in range(3):
            env.step(_zero_entity_actions(env))
        # Simulate a terminal observation past the end of available_grid_power.values.
        building = env.buildings[0]
        last_t = len(building._available_grid_power.values)
        live = env._entity_service._live_building_import_headroom_kw(building, control_t=last_t)
        assert live == pytest.approx(2.0, abs=1e-4)  # last row 3.0 kW - settled 1.0 kW, never UNLIMITED_HEADROOM_KW!
    finally:
        env.close()


def test_group2_hidden_faults_dr_baseline_valid_blocks_power_kw_one_way(tmp_path: Path):
    def _build(sub: str, target_feature: str, selected_features: list[str]):
        ds = _copy_minute(tmp_path, sub)
        pd.DataFrame([{
            "request_id": "dr_1", "issuer": "dso", "direction": "down",
            "start_time_step": 0, "end_time_step": 2, "target_power_kw": 1.0,
            "activation_price_eur_per_kwh": 2.0, "shortfall_penalty_eur_per_kwh": 5.0, "tolerance_power_kw": 0.0,
        }]).to_csv(ds / "dr.csv", index=False)
        pd.DataFrame([{
            "event_id": f"e_{sub}", "module": "observation", "target_type": "district",
            "target_id": "*", "target_feature": target_feature,
            "start_time_step": 0, "end_time_step": 2, "mode": "bias", "value": 1.0,
        }]).to_csv(ds / "events.csv", index=False)
        schema = _load_schema(ds, bundles={"entity_demand_response": True})
        schema["demand_response"] = {"enabled": True, "requests_file": "dr.csv"}
        schema["robustness"] = {
            "enabled": True,
            "events_file": "events.csv",
            "agent_observation_contract": {
                "mode": "hidden_faults",
                "features": {"district": selected_features},
            },
        }
        return CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)

    # Faulting dr_baseline_valid must block uncorrupted dr_baseline_power_kw.
    with pytest.raises(ValueError, match="uncorrupted alternate"):
        _build("dr_valid_fault", "dr_baseline_valid", ["dr_baseline_valid", "dr_baseline_power_kw"])

    # Reverse direction is allowed: faulting dr_baseline_power_kw may still expose dr_baseline_valid (and both are not aliases).
    env = _build("dr_power_fault", "dr_baseline_power_kw", ["dr_baseline_valid", "dr_baseline_power_kw"])
    try:
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)
    finally:
        env.close()
