# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Regression tests for CityLearn v3.9.2 PR 1 (observations, contract, robustness, runtime).

Covers:
- H1 (A5-H1): time_since_last_nonzero_action_hours stale cache at t=0.
- H2 (A5-H2): info['entity_action_execution']['entries'][...]['limitation_reasons'] post-allocation clips.
- H6 (A3-H1): all 6 remaining hidden_faults derived-channel leak vectors + reverse phase-power alias.
- H7 (A3-H2): case-insensitive robustness _feature_matches for named phase targets & contract trigger.
- M2 (A1-M1): post-standby EV SOC in entity charger/ev/building flexible capacity observations.
- M3 + M8 (A3-M1 & A3-M4): partial per-phase limits and signed negative headroom before current-power offset.
- M7 (A1-M2): env-level 0-based EV departure countdown detection in entity interface and RulePolicyBase.
- M10 (A4-M1): gating applied_*_prev_15m_* action-feedback columns on coarse (> 900s) timesteps.
- M11 (A5-M2): complete derived-feature pruning under active: false / inactive_observations.
- M14 (A5-M5): escalator_actions recorded in info['entity_action_execution'].
- M19 (A1-M4): simulate_unconnected_ev_soc does not pre-mutate ev.battery.soc[t] to t+1 arrival SOC.
- Lows: A1-L2 (non_scalable top-off/bottom-off), A3-L2 (post-clip hold), A3-L4(ii) (blackout headroom),
  A4-L1 (aliased solar_generation provenance), A5-L4 (rec_30_robustness DR bundle/meta).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gymnasium")

from citylearn.agents._baseline_engine import _OperationalBaselinePolicy
from citylearn.agents._entity_observations import EntityObservationFlattener
from citylearn.agents.baseline import RBCBasicPolicy
from citylearn.citylearn import CityLearnEnv
from private_access import entity_service

REPO_ROOT = Path(__file__).resolve().parents[1]
MINUTE_DATASET = REPO_ROOT / "tests" / "data" / "minute_ev_demo"
SCHEMA_PLUS_EVS = REPO_ROOT / "data" / "datasets" / "citylearn_challenge_2022_phase_all_plus_evs" / "schema.json"
SCHEMA_THREE_PHASE = REPO_ROOT / "data" / "datasets" / "citylearn_three_phase_demo" / "schema.json"
SCHEMA_REC_30_ROB = REPO_ROOT / "data" / "datasets" / "pt_rec_30" / "evaluation" / "rec_30_robustness.json"


def _copy_minute(tmp_path: Path, name: str) -> Path:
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


def _zero_entity_actions(env: CityLearnEnv) -> Dict[str, Any]:
    return {
        "tables": {
            name: np.zeros(space.shape, dtype=np.float32)
            for name, space in env.action_space["tables"].items()
        }
    }


def _zero_flat_actions(env: CityLearnEnv):
    return [np.zeros(space.shape, dtype=np.float32) for space in env.action_space]


def _table_val(env: CityLearnEnv, obs: Mapping[str, Any], table: str, feature: str, row: int = 0) -> float:
    col = env.entity_specs["tables"][table]["features"].index(feature)
    return float(obs["tables"][table][row, col])


def _add_deferrable(dataset_dir: Path, schema: Dict[str, Any], *, earliest: int = 0, latest: int = 2) -> None:
    profile = [0.5, 0.25]
    pd.DataFrame(
        [
            {
                "profile_id": "standard",
                "duration_steps": len(profile),
                "total_energy_kwh": round(sum(profile), 12),
                "load_profile": json.dumps(profile),
            }
        ]
    ).to_csv(dataset_dir / "washer_cycle_profiles.csv", index=False)
    pd.DataFrame(
        [
            {
                "cycle_id": "c1",
                "profile_id": "standard",
                "earliest_start_time_step": earliest,
                "latest_start_time_step": latest,
                "deadline_time_step": latest + len(profile),
                "priority": 0.8,
                "must_run": True,
            }
        ]
    ).to_csv(dataset_dir / "washer_flexibility_schedule.csv", index=False)
    schema["actions"]["deferrable_appliance"] = {"active": True}
    schema["buildings"]["Building_1"]["deferrable_appliances"] = {
        "washer": {
            "type": "citylearn.energy_model.DeferrableAppliance",
            "cycle_profiles_file": "washer_cycle_profiles.csv",
            "flexibility_schedule_file": "washer_flexibility_schedule.csv",
        }
    }


# ---------------------------------------------------------------------------
# 1. H1 (A5-H1): time_since_last_nonzero_action_hours stale cache at t=0
# ---------------------------------------------------------------------------


def test_h1_time_since_last_nonzero_action_hours_records_step0_action(tmp_path: Path):
    ds = _copy_minute(tmp_path, "h1_stale_cache")
    schema = _load_schema(
        ds,
        bundles={"entity_core_electrical": True, "entity_action_feedback": True},
    )
    env = CityLearnEnv(schema, episode_time_steps=6, random_seed=0, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        step_hours = env.seconds_per_time_step / 3600.0
        service = entity_service(env)

        assert _table_val(env, obs0, "storage", "time_since_last_nonzero_action_hours") == pytest.approx(-1.0)
        assert _table_val(env, obs0, "charger", "time_since_last_nonzero_action_hours") == pytest.approx(-1.0)
        assert len(service._action_feedback_series_cache) == 0

        act0 = _zero_entity_actions(env)
        act0["tables"]["building"][0, 0] = 0.5
        act0["tables"]["charger"][0, 0] = 0.5
        obs1, *_ = env.step(act0)
        assert _table_val(env, obs1, "storage", "last_applied_power_kw") > 0.0
        assert _table_val(env, obs1, "charger", "applied_power_kw") > 0.0
        assert _table_val(env, obs1, "storage", "time_since_last_nonzero_action_hours") == pytest.approx(0.0)
        assert _table_val(env, obs1, "charger", "time_since_last_nonzero_action_hours") == pytest.approx(0.0)

        obs2, *_ = env.step(_zero_entity_actions(env))
        assert _table_val(env, obs2, "storage", "time_since_last_nonzero_action_hours") == pytest.approx(step_hours)
        assert _table_val(env, obs2, "charger", "time_since_last_nonzero_action_hours") == pytest.approx(step_hours)

        obs3, *_ = env.step(_zero_entity_actions(env))
        assert _table_val(env, obs3, "storage", "time_since_last_nonzero_action_hours") == pytest.approx(
            2.0 * step_hours
        )
        assert _table_val(env, obs3, "charger", "time_since_last_nonzero_action_hours") == pytest.approx(
            2.0 * step_hours
        )
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 2. H2 (A5-H2): info['entity_action_execution'] post-allocation clip reasons
# ---------------------------------------------------------------------------


def test_h2_entity_action_execution_includes_post_allocation_clip_reasons(tmp_path: Path):
    # Case A: SOC limit on storage + deadband power_limit on charger
    ds_a = _copy_minute(tmp_path, "h2_soc_deadband")
    schema_a = _load_schema(
        ds_a,
        bundles={"entity_core_electrical": True, "entity_action_feedback": True},
    )
    schema_a["buildings"]["Building_1"]["electrical_storage"]["attributes"]["initial_soc"] = 0.995
    schema_a["buildings"]["Building_1"]["chargers"]["charger_1_1"]["attributes"]["min_charging_power"] = 2.0
    env_a = CityLearnEnv(schema_a, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env_a.reset(seed=0)
        act = _zero_entity_actions(env_a)
        act["tables"]["building"][0, 0] = 1.0
        act["tables"]["charger"][0, 0] = 0.1  # 0.72 kW < 2.0 kW min_charging_power
        obs1, _, _, _, info1 = env_a.step(act)

        assert _table_val(env_a, obs1, "storage", "clip_reason_soc_limit") == pytest.approx(1.0)
        assert _table_val(env_a, obs1, "charger", "clip_reason_power_limit") == pytest.approx(1.0)
        entries = {e["action_name"]: e for e in info1["entity_action_execution"]["entries"]}
        assert "soc_limit" in entries["electrical_storage"]["limitation_reasons"]
        assert "power_limit" in entries["electric_vehicle_storage"]["limitation_reasons"]
    finally:
        env_a.close()

    # Case B: disconnected charger availability + outage discharge on storage
    ds_b = _copy_minute(tmp_path, "h2_avail_outage")
    b_df = pd.read_csv(ds_b / "Building_1.csv")
    b_df["power_outage"] = 1.0
    b_df["non_shiftable_load"] = 0.1  # smaller than 5 kW BESS discharge
    b_df["solar_generation"] = 0.0
    b_df.to_csv(ds_b / "Building_1.csv", index=False)
    c_df = pd.read_csv(ds_b / "charger_1_1.csv")
    c_df["electric_vehicle_charger_state"] = 3
    c_df["electric_vehicle_id"] = ""
    c_df.to_csv(ds_b / "charger_1_1.csv", index=False)
    schema_b = _load_schema(
        ds_b,
        bundles={"entity_core_electrical": True, "entity_action_feedback": True},
    )
    schema_b["buildings"]["Building_1"]["power_outage"] = {"simulate_power_outage": True}
    env_b = CityLearnEnv(schema_b, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env_b.reset(seed=0)
        act = _zero_entity_actions(env_b)
        act["tables"]["building"][0, 0] = -1.0
        act["tables"]["charger"][0, 0] = 0.8
        obs1, _, _, _, info1 = env_b.step(act)

        assert _table_val(env_b, obs1, "storage", "clip_reason_outage") == pytest.approx(1.0)
        assert _table_val(env_b, obs1, "charger", "clip_reason_availability") == pytest.approx(1.0)
        entries = {e["action_name"]: e for e in info1["entity_action_execution"]["entries"]}
        assert "outage" in entries["electrical_storage"]["limitation_reasons"]
        assert "availability" in entries["electric_vehicle_storage"]["limitation_reasons"]
    finally:
        env_b.close()


# ---------------------------------------------------------------------------
# 3 & 4. H6 (A3-H1) & H7 (A3-H2): hidden_faults leak vectors & case-insensitive phase targets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,event,selected",
    [
        # Vector 1: building.available_grid_power -> headroom & charge availability
        (
            "v1_agp_to_bldg_hd",
            {"target_type": "building", "target_id": "*", "target_feature": "available_grid_power"},
            {"building": ["building_import_headroom_kw"]},
        ),
        (
            "v1_agp_to_comm_hd",
            {"target_type": "building", "target_id": "*", "target_feature": "available_grid_power"},
            {"district": ["community_building_headroom_kw"]},
        ),
        (
            "v1_agp_to_storage_avail",
            {"target_type": "building", "target_id": "*", "target_feature": "available_grid_power"},
            {"storage": ["available_charge_power_kw"]},
        ),
        (
            "v1_agp_to_charger_can_charge",
            {"target_type": "building", "target_id": "*", "target_feature": "available_grid_power"},
            {"charger": ["can_charge"]},
        ),
        (
            "v1_agp_to_bldg_flex",
            {"target_type": "building", "target_id": "*", "target_feature": "available_grid_power"},
            {"building": ["flexible_charge_power_capacity_kw"]},
        ),
        (
            "v1_agp_to_chg_max_deliv",
            {"target_type": "building", "target_id": "*", "target_feature": "available_grid_power"},
            {"charger": ["max_deliverable_energy_until_departure_kwh"]},
        ),
        (
            "v1_agp_to_chg_dep_margin",
            {"target_type": "building", "target_id": "*", "target_feature": "available_grid_power"},
            {"charger": ["departure_energy_margin_kwh"]},
        ),
        (
            "v1_agp_to_chg_dep_feas",
            {"target_type": "building", "target_id": "*", "target_feature": "available_grid_power"},
            {"charger": ["departure_feasibility_ratio"]},
        ),
        # Vector 2: charger.commanded_power_kw <-> last_limited_power_kw / last_limited_action_normalized
        (
            "v2_cmd_to_limited_kw",
            {"target_type": "charger", "target_id": "*", "target_feature": "commanded_power_kw"},
            {"charger": ["last_limited_power_kw"]},
        ),
        (
            "v2_cmd_to_limited_act",
            {"target_type": "charger", "target_id": "*", "target_feature": "commanded_power_kw"},
            {"charger": ["last_limited_action_normalized"]},
        ),
        (
            "v2_limited_to_cmd",
            {"target_type": "charger", "target_id": "*", "target_feature": "last_limited_power_kw"},
            {"charger": ["commanded_power_kw"]},
        ),
        # Vector 3: deferrable_appliance derived groups
        (
            "v3_def_deadline_to_slack",
            {"target_type": "deferrable_appliance", "target_id": "*", "target_feature": "hours_until_deadline"},
            {"deferrable_appliance": ["slack_steps"]},
        ),
        (
            "v3_def_deadline_to_urgency",
            {"target_type": "deferrable_appliance", "target_id": "*", "target_feature": "hours_until_deadline"},
            {"deferrable_appliance": ["urgency_ratio"]},
        ),
        (
            "v3_def_deadline_to_must_start",
            {"target_type": "deferrable_appliance", "target_id": "*", "target_feature": "hours_until_deadline"},
            {"deferrable_appliance": ["must_start_now"]},
        ),
        (
            "v3_def_deadline_to_latest",
            {"target_type": "deferrable_appliance", "target_id": "*", "target_feature": "hours_until_deadline"},
            {"deferrable_appliance": ["hours_until_latest_start"]},
        ),
        (
            "v3_def_deadline_to_window_width",
            {"target_type": "deferrable_appliance", "target_id": "*", "target_feature": "hours_until_deadline"},
            {"deferrable_appliance": ["start_window_width_hours"]},
        ),
        (
            "v3_def_pending_to_can_start",
            {"target_type": "deferrable_appliance", "target_id": "*", "target_feature": "pending"},
            {"deferrable_appliance": ["can_start"]},
        ),
        (
            "v3_def_running_to_rem_energy",
            {"target_type": "deferrable_appliance", "target_id": "*", "target_feature": "running"},
            {"deferrable_appliance": ["remaining_energy_kwh"]},
        ),
        (
            "v3_def_rem_energy_to_rem_dur",
            {"target_type": "deferrable_appliance", "target_id": "*", "target_feature": "remaining_energy_kwh"},
            {"deferrable_appliance": ["remaining_duration_steps"]},
        ),
        # Vector 4: connected_ev_required_soc_departure -> energy_to_required_soc_kwh & departure derived
        (
            "v4_req_soc_to_energy",
            {"target_type": "charger", "target_id": "*", "target_feature": "connected_ev_required_soc_departure"},
            {"charger": ["energy_to_required_soc_kwh"]},
        ),
        (
            "v4_req_soc_to_req_avg_power",
            {"target_type": "charger", "target_id": "*", "target_feature": "connected_ev_required_soc_departure"},
            {"charger": ["required_average_power_kw"]},
        ),
        (
            "v4_req_soc_to_slack",
            {"target_type": "charger", "target_id": "*", "target_feature": "connected_ev_required_soc_departure"},
            {"charger": ["charging_slack_kw"]},
        ),
        (
            "v4_req_soc_to_feas",
            {"target_type": "charger", "target_id": "*", "target_feature": "connected_ev_required_soc_departure"},
            {"charger": ["departure_feasibility_ratio"]},
        ),
        # Vector 5: building_import_headroom_kw -> asset charge availability & flex
        (
            "v5_imp_hd_to_storage_avail",
            {"target_type": "building", "target_id": "*", "target_feature": "building_import_headroom_kw"},
            {"storage": ["available_charge_power_kw"]},
        ),
        (
            "v5_imp_hd_to_charger_avail",
            {"target_type": "building", "target_id": "*", "target_feature": "building_import_headroom_kw"},
            {"charger": ["available_charge_power_kw"]},
        ),
        (
            "v5_imp_hd_to_bldg_flex",
            {"target_type": "building", "target_id": "*", "target_feature": "building_import_headroom_kw"},
            {"building": ["flexible_charge_power_capacity_kw"]},
        ),
        # Vector 6: building.power_outage -> asset availability & flex & headroom
        (
            "v6_outage_to_storage_avail_ch",
            {"target_type": "building", "target_id": "*", "target_feature": "power_outage"},
            {"storage": ["available_charge_power_kw"]},
        ),
        (
            "v6_outage_to_charger_avail_dis",
            {"target_type": "building", "target_id": "*", "target_feature": "power_outage"},
            {"charger": ["available_discharge_power_kw"]},
        ),
        (
            "v6_outage_to_storage_can_charge",
            {"target_type": "building", "target_id": "*", "target_feature": "power_outage"},
            {"storage": ["can_charge"]},
        ),
        (
            "v6_outage_to_bldg_flex",
            {"target_type": "building", "target_id": "*", "target_feature": "power_outage"},
            {"building": ["flexible_discharge_power_capacity_kw"]},
        ),
        (
            "v6_outage_to_phase_l1_hd",
            {"target_type": "building", "target_id": "*", "target_feature": "power_outage"},
            {"building": ["charging_phase_L1_headroom_kw"]},
        ),
        (
            "v6_outage_to_imp_phase_hd",
            {"target_type": "building", "target_id": "*", "target_feature": "power_outage"},
            {"building": ["import_phase_headroom_kw"]},
        ),
        (
            "v6_outage_to_comm_phase_hd",
            {"target_type": "building", "target_id": "*", "target_feature": "power_outage"},
            {"district": ["community_phase_headroom_kw"]},
        ),
        # Reverse phase power + 1-hop net dependents + H7 named phase headroom triggers contract
        (
            "v7_phase_power_to_net",
            {"target_type": "building", "target_id": "*", "target_feature": "charging_phase_L1_power_kw"},
            {"building": ["net_power_kw"]},
        ),
        (
            "v7_phase_power_to_import",
            {"target_type": "building", "target_id": "*", "target_feature": "charging_phase_L1_power_kw"},
            {"building": ["import_power_kw"]},
        ),
        (
            "v7_phase_power_to_comm_net",
            {"target_type": "building", "target_id": "*", "target_feature": "charging_phase_L1_power_kw"},
            {"district": ["community_net_power_kw"]},
        ),
        (
            "v7_phase_hd_to_imp_phase_hd",
            {"target_type": "building", "target_id": "*", "target_feature": "charging_phase_L1_headroom_kw"},
            {"building": ["import_phase_headroom_kw"]},
        ),
        (
            "v7_phase_hd_to_comm_phase_hd",
            {"target_type": "building", "target_id": "*", "target_feature": "charging_phase_L1_headroom_kw"},
            {"district": ["community_phase_headroom_kw"]},
        ),
    ],
)
def test_h6_h7_hidden_faults_closes_all_leak_vectors_and_named_phase_targets(
    tmp_path: Path,
    case_name: str,
    event: dict,
    selected: dict,
):
    ds = _copy_minute(tmp_path, f"hf_{case_name}")
    b_df = pd.read_csv(ds / "Building_1.csv")
    b_df["power_outage"] = 0.0
    b_df.to_csv(ds / "Building_1.csv", index=False)
    pd.DataFrame({"Building_1": [6.0] * len(b_df)}).to_csv(ds / "agp.csv", index=False)

    schema = _load_schema(
        ds,
        bundles={
            "entity_core_electrical": True,
            "entity_community_operational": True,
            "entity_action_feedback": True,
        },
    )
    schema["observations"]["power_outage"] = {"active": True, "shared_in_central_agent": False}
    schema["buildings"]["Building_1"]["power_outage"] = {"simulate_power_outage": True}
    schema["buildings"]["Building_1"]["electrical_service"] = {
        "mode": "three_phase",
        "default_phase_split": "balanced",
        "available_grid_power": {"filename": "agp.csv", "column": "Building_1"},
        "limits": {
            "total": {"import_kw": 12.0, "export_kw": 8.0},
            "per_phase": {
                "L1": {"import_kw": 5.0, "export_kw": 3.0},
                "L2": {"import_kw": 5.0, "export_kw": 3.0},
                "L3": {"import_kw": 5.0, "export_kw": 3.0},
            },
        },
        "observations": {"headroom": True, "headroom_export": True, "violation": True, "phase_encoding": True},
    }
    _add_deferrable(ds, schema)

    pd.DataFrame(
        [
            {
                "event_id": f"e_{case_name}",
                "module": "observation",
                "start_time_step": 0,
                "end_time_step": 2,
                "mode": "bias",
                "value": 0.5,
                **event,
            }
        ]
    ).to_csv(ds / "events.csv", index=False)
    schema["robustness"] = {
        "enabled": True,
        "events_file": "events.csv",
        "agent_observation_contract": {
            "mode": "hidden_faults",
            "features": selected,
        },
    }

    with pytest.raises(ValueError, match="uncorrupted alternate|equivalent measurement"):
        env = CityLearnEnv(
        schema,
        episode_time_steps=4,
        random_seed=0,
        time_step_ratio_mode="compress",
        export_kpis_on_episode_end=False,
    )
        try:
            env.reset(seed=0)
        finally:
            env.close()


def test_h7_named_phase_observation_robustness_event_matches_and_perturbs(tmp_path: Path):
    ds = _copy_minute(tmp_path, "h7_named_phase")
    schema = _load_schema(
        ds,
        bundles={"entity_core_electrical": True, "entity_community_operational": True},
    )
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
        "observations": {"headroom": True, "headroom_export": True, "violation": True, "phase_encoding": True},
    }
    pd.DataFrame(
        [
            {
                "event_id": "e_l1_pow",
                "module": "observation",
                "target_type": "building",
                "target_id": "Building_1",
                "target_feature": "charging_phase_L1_power_kw",
                "start_time_step": 0,
                "end_time_step": 2,
                "mode": "bias",
                "value": 2.5,
            },
            {
                "event_id": "e_l1_hd",
                "module": "observation",
                "target_type": "building",
                "target_id": "Building_1",
                "target_feature": "charging_phase_L1_headroom_kw",
                "start_time_step": 0,
                "end_time_step": 2,
                "mode": "bias",
                "value": -1.0,
            },
            {
                "event_id": "e_l2_exp",
                "module": "observation",
                "target_type": "building",
                "target_id": "Building_1",
                "target_feature": "charging_phase_L2_export_headroom_kw",
                "start_time_step": 0,
                "end_time_step": 2,
                "mode": "bias",
                "value": -0.5,
            },
        ]
    ).to_csv(ds / "events.csv", index=False)
    schema["robustness"] = {"enabled": True, "events_file": "events.csv"}

    env = CityLearnEnv(
        schema,
        episode_time_steps=4,
        random_seed=0,
        time_step_ratio_mode="compress",
        export_kpis_on_episode_end=False,
    )
    try:
        obs0, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs0)
        assert _table_val(env, obs0, "building", "charging_phase_L1_power_kw") == pytest.approx(2.5, abs=1e-5)
        assert _table_val(env, obs0, "building", "charging_phase_L1_headroom_kw") == pytest.approx(4.0, abs=1e-5)
        assert _table_val(env, obs0, "building", "charging_phase_L2_export_headroom_kw") == pytest.approx(2.5, abs=1e-5)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 5. M2 (A1-M1): post-standby EV SOC in entity observations & flex capacity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "initial_soc,expected_t1_soc,expect_can_charge,expect_can_discharge",
    [
        (1.0, 0.95, 1.0, 1.0),
        (0.205, 0.19475, 1.0, 0.0),
    ],
)
def test_m2_post_standby_ev_soc_in_entity_observations_and_flexible_capacity(
    tmp_path: Path,
    initial_soc: float,
    expected_t1_soc: float,
    expect_can_charge: float,
    expect_can_discharge: float,
):
    ds = _copy_minute(tmp_path, f"m2_ev_standby_{initial_soc}")
    c_df = pd.read_csv(ds / "charger_1_1.csv")
    c_df["electric_vehicle_charger_state"] = 1
    c_df["electric_vehicle_id"] = "Electric_Vehicle_1"
    c_df["electric_vehicle_estimated_soc_arrival"] = -1.0
    c_df["electric_vehicle_departure_time"] = list(range(len(c_df), 0, -1))
    c_df["electric_vehicle_required_soc_departure"] = 0.8
    c_df.to_csv(ds / "charger_1_1.csv", index=False)

    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    schema["seconds_per_time_step"] = 3600
    schema["actions"]["electrical_storage"] = {"active": False}
    schema["buildings"]["Building_1"]["electrical_storage"] = None
    schema["buildings"]["Building_1"]["chargers"]["charger_1_1"]["attributes"].update(
        {"max_charging_power": 10.0, "max_discharging_power": 10.0, "efficiency": 1.0}
    )
    schema["electric_vehicles_def"]["Electric_Vehicle_1"]["battery"]["attributes"].update(
        {
            "capacity": 50.0,
            "nominal_power": 10.0,
            "initial_soc": initial_soc,
            "loss_coefficient": 0.05,
            "depth_of_discharge": 0.8,
            "efficiency": 1.0,
        }
    )

    env = CityLearnEnv(
        schema,
        episode_time_steps=4,
        random_seed=0,
        time_step_ratio_mode="compress",
        export_kpis_on_episode_end=False,
    )
    try:
        env.reset(seed=0)
        obs1, *_ = env.step(_zero_entity_actions(env))
        assert _table_val(env, obs1, "charger", "connected_ev_soc") == pytest.approx(expected_t1_soc, abs=1e-5)
        assert _table_val(env, obs1, "ev", "soc") == pytest.approx(expected_t1_soc, abs=1e-5)
        assert _table_val(env, obs1, "charger", "can_charge") == pytest.approx(expect_can_charge)
        assert _table_val(env, obs1, "charger", "can_discharge") == pytest.approx(expect_can_discharge)
        if expect_can_charge > 0.5:
            assert _table_val(env, obs1, "charger", "available_charge_power_kw") > 0.0
            assert _table_val(env, obs1, "building", "flexible_charge_power_capacity_kw") > 0.0
            assert _table_val(env, obs1, "building", "flexible_energy_to_full_kwh") == pytest.approx(
                (1.0 - expected_t1_soc) * 50.0, abs=1e-4
            )
        if expect_can_discharge < 0.5:
            assert _table_val(env, obs1, "charger", "available_discharge_power_kw") == pytest.approx(0.0)
            assert _table_val(env, obs1, "building", "flexible_discharge_power_capacity_kw") == pytest.approx(0.0)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 6. M3 + M8 (A3-M1 & A3-M4): partial per-phase & negative signed headroom
# ---------------------------------------------------------------------------


def test_m3_m8_partial_per_phase_and_negative_headroom_limits(tmp_path: Path):
    ds = _copy_minute(tmp_path, "m3_m8_phase_headroom")
    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    schema["buildings"]["Building_1"]["electrical_storage"]["attributes"]["phase_connection"] = "all_phases"
    schema["buildings"]["Building_1"]["electrical_storage"]["attributes"]["nominal_power"] = 5.0
    schema["buildings"]["Building_1"]["electrical_storage"]["attributes"]["capacity_power_curve"] = [[0.0, 1.0], [1.0, 1.0]]
    schema["buildings"]["Building_1"]["electrical_service"] = {
        "mode": "three_phase",
        "default_phase_split": "balanced",
        "limits": {
            "total": {"import_kw": 12.0, "export_kw": 10.0},
            "per_phase": {
                "L1": {"import_kw": 4.0},
                "L2": {},
                "L3": {},
            },
        },
        "observations": {"headroom": True, "headroom_export": True, "violation": True, "phase_encoding": True},
    }
    env = CityLearnEnv(
        schema,
        episode_time_steps=4,
        random_seed=0,
        time_step_ratio_mode="compress",
        export_kpis_on_episode_end=False,
    )
    try:
        obs0, _ = env.reset(seed=0)
        b = env.buildings[0]
        svc = entity_service(env)

        # M3: partial per-phase (L1=4, L2=None, L3=None) under total=12
        assert svc._headroom_power_limit_for_connection(b, "L1", export=False, control_t=0) == pytest.approx(4.0)
        assert svc._headroom_power_limit_for_connection(b, "L2", export=False, control_t=0) == pytest.approx(12.0)
        assert svc._headroom_power_limit_for_connection(b, "all_phases", export=False, control_t=0) == pytest.approx(
            12.0
        )
        # 5 kW 3-phase BESS must not be falsely throttled to 4.0 kW.
        assert _table_val(env, obs0, "storage", "available_charge_power_kw") == pytest.approx(5.0, abs=1e-4)

        # M8: negative signed headroom without available_grid_power
        b._charging_constraints_state["building_headroom_kw"] = -2.0
        b._charging_constraints_state["phase_headroom_kw"] = {"L1": -1.5, "L2": 5.0, "L3": 5.0}
        signed_imp = svc._headroom_power_limit_for_connection(b, "L1", export=False, control_t=1)
        assert signed_imp == pytest.approx(-2.0)
        assert svc._setpoint_power_limit_from_headroom(signed_imp, 3.0, export=False) == pytest.approx(1.0)

        b._charging_constraints_state["building_export_headroom_kw"] = -2.0
        b._charging_constraints_state["phase_export_headroom_kw"] = {"L1": -1.5, "L2": 5.0, "L3": 5.0}
        signed_exp = svc._headroom_power_limit_for_connection(b, "L1", export=True, control_t=1)
        assert signed_exp == pytest.approx(-2.0)
        assert svc._setpoint_power_limit_from_headroom(signed_exp, -3.0, export=True) == pytest.approx(1.0)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 7. M7 (A1-M2): env-level 0-based EV departure countdown & RulePolicyBase
# ---------------------------------------------------------------------------


def test_m7_env_level_zero_based_ev_departure_countdown_and_rbc():
    # Truncated [0..10] slice of plus_evs must classify ALL chargers as 0-based consistently.
    env_slice = CityLearnEnv(
        str(SCHEMA_PLUS_EVS),
        interface="entity",
        central_agent=True,
        simulation_start_time_step=0,
        simulation_end_time_step=10,
        episode_time_steps=11,
        random_seed=0,
        render_mode="none",
        export_kpis_on_episode_end=False,
    )
    try:
        obs0, _ = env_slice.reset(seed=0)
        svc = entity_service(env_slice)
        assert all(svc._charger_departure_zero_based.values())
        raw_dep = _table_val(env_slice, obs0, "charger", "connected_ev_departure_time_step", row=0)
        hud = _table_val(env_slice, obs0, "charger", "hours_until_departure", row=0)
        assert raw_dep == pytest.approx(12.0)
        assert hud == pytest.approx(13.0)
    finally:
        env_slice.close()

    # RulePolicyBase on flat plus_evs and entity without entity_core_electrical returns 1.0h at t=12 (raw_dep=0).
    env_flat = CityLearnEnv(
        str(SCHEMA_PLUS_EVS),
        interface="flat",
        central_agent=False,
        simulation_start_time_step=0,
        simulation_end_time_step=15,
        episode_time_steps=16,
        random_seed=0,
        render_mode="none",
        export_kpis_on_episode_end=False,
    )
    try:
        obs, _ = env_flat.reset(seed=0)
        agent = RBCBasicPolicy(env_flat)
        engine = agent._engine
        assert engine._dataset_info["ev_departure_zero_based"] is True

        # At t=0, flat raw departure_time for charger_1_1 is 12.0 -> 13.0h.
        b0_map = {n: i for i, n in enumerate(env_flat.observation_names[0])}
        assert engine._get_ev_departure_hours(
            np.asarray(obs[0], dtype=float),
            b0_map,
            charger_id="charger_1_1",
            building_name="Building_1",
            default=1.0,
        ) == pytest.approx(13.0)

        for _ in range(12):
            obs, *_ = env_flat.step(_zero_flat_actions(env_flat))

        # At t=12, charger_1_1 raw departure_time is 0.0 (last usable step) -> must report 1.0h, not 0.0h!
        assert engine._get_ev_departure_hours(
            np.asarray(obs[0], dtype=float),
            b0_map,
            charger_id="charger_1_1",
            building_name="Building_1",
            default=1.0,
        ) == pytest.approx(1.0)
    finally:
        env_flat.close()

    # Entity without entity_core_electrical (uses connected_ev_departure_time_step) also reports 1.0h at raw_dep=0.
    schema_nocore = json.loads(SCHEMA_PLUS_EVS.read_text(encoding="utf-8"))
    schema_nocore["root_directory"] = str(SCHEMA_PLUS_EVS.parent)
    schema_nocore["interface"] = "entity"
    schema_nocore["observation_bundles"] = {"entity_core_electrical": False}
    env_ent = CityLearnEnv(
        schema_nocore,
        central_agent=True,
        simulation_start_time_step=0,
        simulation_end_time_step=15,
        episode_time_steps=16,
        random_seed=0,
        render_mode="none",
        export_kpis_on_episode_end=False,
    )
    try:
        obs, _ = env_ent.reset(seed=0)
        agent = RBCBasicPolicy(env_ent)
        for _ in range(12):
            obs, *_ = env_ent.step(_zero_entity_actions(env_ent))
        names_list, vecs = agent._flattener.flatten(obs)
        b0_map = {n: i for i, n in enumerate(names_list[0])}
        assert "charger::Building_1/charger_1_1::hours_until_departure" not in b0_map
        assert agent._engine._get_ev_departure_hours(
            vecs[0],
            b0_map,
            charger_id="charger_1_1",
            building_name="Building_1",
            default=1.0,
        ) == pytest.approx(1.0)
    finally:
        env_ent.close()


# ---------------------------------------------------------------------------
# 8. M10 (A4-M1): applied_*_prev_15m_* gated on coarse (> 900s) timesteps
# ---------------------------------------------------------------------------


def test_m10_prev_15m_action_feedback_gated_on_coarse_timesteps(tmp_path: Path):
    # Hourly (3600s) omits applied_energy_prev_15m_kwh and applied_power_mean_prev_15m_kw.
    schema_hourly = json.loads(SCHEMA_PLUS_EVS.read_text(encoding="utf-8"))
    schema_hourly["root_directory"] = str(SCHEMA_PLUS_EVS.parent)
    schema_hourly["interface"] = "entity"
    schema_hourly["observation_bundles"] = {"entity_core_electrical": True, "entity_action_feedback": True}
    env_h = CityLearnEnv(
        schema_hourly,
        episode_time_steps=4,
        random_seed=0,
        render_mode="none",
        export_kpis_on_episode_end=False,
    )
    try:
        env_h.reset(seed=0)
        for table in ("charger", "storage"):
            feats = set(env_h.entity_specs["tables"][table]["features"])
            assert "applied_energy_prev_15m_kwh" not in feats
            assert "applied_power_mean_prev_15m_kw" not in feats
            assert "time_since_last_nonzero_action_hours" in feats
    finally:
        env_h.close()

    # 15-minute (900s) retains both and reports exact 15-minute energy.
    ds_15m = _copy_minute(tmp_path, "m10_900s")
    schema_15m = _load_schema(ds_15m, bundles={"entity_core_electrical": True, "entity_action_feedback": True})
    env_15m = CityLearnEnv(schema_15m, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env_15m.reset(seed=0)
        act = _zero_entity_actions(env_15m)
        act["tables"]["building"][0, 0] = 0.5  # 2.5 kW on 5 kW BESS
        obs1, *_ = env_15m.step(act)
        assert _table_val(env_15m, obs1, "storage", "applied_power_mean_prev_15m_kw") == pytest.approx(2.5, abs=1e-4)
        assert _table_val(env_15m, obs1, "storage", "applied_energy_prev_15m_kwh") == pytest.approx(0.625, abs=1e-4)
    finally:
        env_15m.close()


# ---------------------------------------------------------------------------
# 9. M11 (A5-M2): complete derived-feature pruning under active:false / inactive_observations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("via_inactive_arg", [False, True])
def test_m11_complete_derived_feature_pruning_under_disabled_observations(tmp_path: Path, via_inactive_arg: bool):
    ds = _copy_minute(tmp_path, f"m11_prune_{via_inactive_arg}")

    def _build_and_specs(disable_key: str):
        schema = _load_schema(
            ds,
            bundles={
                "entity_core_electrical": True,
                "entity_community_operational": True,
                "entity_forecasts_derived": True,
            },
        )
        schema["buildings"]["Building_1"]["electrical_service"] = {
            "mode": "single_phase",
            "limits": {"total": {"import_kw": 12.0}},
            "observations": {"headroom": True},
        }
        kwargs: Dict[str, Any] = {"episode_time_steps": 4, "random_seed": 0, "export_kpis_on_episode_end": False}
        if via_inactive_arg:
            kwargs["inactive_observations"] = [disable_key]
        else:
            schema["observations"][disable_key] = {"active": False, "shared_in_central_agent": False}
        env = CityLearnEnv(schema, **kwargs)
        try:
            env.reset(seed=0)
            return {t: set(spec["features"]) for t, spec in env.entity_specs["tables"].items()}
        finally:
            env.close()

    # electrical_storage_soc
    specs = _build_and_specs("electrical_storage_soc")
    assert not (
        {
            "soc",
            "can_charge",
            "can_discharge",
            "available_charge_power_kw",
            "available_discharge_power_kw",
            "available_charge_action_normalized",
            "available_discharge_action_normalized",
        }
        & specs["storage"]
    )
    assert not ({"flexible_charge_power_capacity_kw", "flexible_energy_to_full_kwh"} & specs["building"])
    assert not (
        {"community_flexible_charge_power_capacity_kw", "community_flexible_energy_to_full_kwh"} & specs["district"]
    )

    # connected_electric_vehicle_at_charger_soc
    specs = _build_and_specs("connected_electric_vehicle_at_charger_soc")
    assert not (
        {
            "connected_ev_soc",
            "can_charge",
            "can_discharge",
            "available_charge_power_kw",
            "available_discharge_power_kw",
            "available_charge_action_normalized",
            "available_discharge_action_normalized",
            "max_deliverable_energy_until_departure_kwh",
        }
        & specs["charger"]
    )
    assert not ({"flexible_charge_power_capacity_kw", "flexible_energy_to_full_kwh"} & specs["building"])
    assert not (
        {"community_flexible_charge_power_capacity_kw", "community_flexible_energy_to_full_kwh"} & specs["district"]
    )

    # charging_building_headroom_kw (use inactive_observations path; schema active:false is fixed in PR 2)
    if via_inactive_arg:
        specs = _build_and_specs("charging_building_headroom_kw")
        assert "building_import_headroom_kw" not in specs["building"]
        assert "community_building_headroom_kw" not in specs["district"]

    # solar_generation -> prunes forecast_pv_next_* and forecast_net_next_*
    specs = _build_and_specs("solar_generation")
    assert not any(f.startswith("forecast_pv_next_") or f.startswith("forecast_net_next_") for f in specs["building"])
    assert not any(
        f.startswith("forecast_community_pv_next_") or f.startswith("forecast_community_net_next_")
        for f in specs["district"]
    )
    assert any(f.startswith("forecast_load_next_") for f in specs["building"])

    # non_shiftable_load -> prunes forecast_load_next_* and forecast_net_next_*
    specs = _build_and_specs("non_shiftable_load")
    assert not any(f.startswith("forecast_load_next_") or f.startswith("forecast_net_next_") for f in specs["building"])
    assert not any(
        f.startswith("forecast_community_load_next_") or f.startswith("forecast_community_net_next_")
        for f in specs["district"]
    )
    assert any(f.startswith("forecast_pv_next_") for f in specs["building"])

    # electricity_pricing -> prunes forecast_price_next_*
    specs = _build_and_specs("electricity_pricing")
    assert not any(f.startswith("forecast_price_next_") for f in specs["district"])


# ---------------------------------------------------------------------------
# 10. M14 (A5-M5): escalator_actions in info['entity_action_execution']
# ---------------------------------------------------------------------------


def test_m14_escalator_actions_recorded_in_entity_action_execution(tmp_path: Path):
    ds = _copy_minute(tmp_path, "m14_escalator")
    b_df = pd.read_csv(ds / "Building_1.csv")
    n_rows = len(b_df)
    pd.DataFrame(
        {
            "time_step": list(range(n_rows)),
            "available": [1] * n_rows,
            "arriving_trains": [1] * n_rows,
            "departing_trains": [0] * n_rows,
            "minutes_to_next_train": [5.0] * n_rows,
            "background_pedestrians_15min": [2.0] * n_rows,
            "passengers_from_trains_15min": [4.0] * n_rows,
            "passengers_expected_15min": [6.0] * n_rows,
            "people_detected": [1] * n_rows,
        }
    ).to_csv(ds / "esc_main.csv", index=False)
    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    schema["actions"]["escalator"] = {"active": True}
    schema["buildings"]["Building_1"]["escalators"] = {
        "esc_main": {
            "type": "citylearn.energy_model.Escalator",
            "simulation": "esc_main.csv",
            "attributes": {
                "standby_power": 0.5,
                "slow_power": 3.0,
                "normal_power": 6.0,
                "minimum_state_steps": 1,
            },
        }
    }
    env = CityLearnEnv(
        schema,
        episode_time_steps=4,
        random_seed=0,
        time_step_ratio_mode="compress",
        export_kpis_on_episode_end=False,
    )
    try:
        env.reset(seed=0)
        act = _zero_entity_actions(env)
        b_feats = env.entity_specs["actions"]["building"]["features"]
        act["tables"]["building"][0, b_feats.index("escalator_esc_main")] = 0.9  # NORMAL -> 6.0 kW
        _, _, _, _, info = env.step(act)

        esc_entries = [
            e for e in info["entity_action_execution"]["entries"] if e["action_name"] == "escalator_esc_main"
        ]
        assert len(esc_entries) == 1
        entry = esc_entries[0]
        assert entry["agent_id"] == "Building_1"
        assert entry["target_entity_id"] == "Building_1/esc_main"
        assert entry["requested_value"] == pytest.approx(0.9, abs=1e-5)
        assert entry["post_channel_value"] == pytest.approx(0.9, abs=1e-5)
        assert entry["applied_value"] == pytest.approx(1.0, abs=1e-5)
        assert entry["applied_power_kw"] == pytest.approx(6.0, abs=1e-4)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 11. M19 (A1-M4): simulate_unconnected_ev_soc must not pre-mutate soc[t]
# ---------------------------------------------------------------------------


def test_m19_simulate_unconnected_ev_soc_does_not_premutate_step_t(tmp_path: Path):
    ds = _copy_minute(tmp_path, "m19_no_premutate")
    c_df = pd.read_csv(ds / "charger_1_1.csv")
    # Disconnected at t=0,1,2 (incoming at t=1,2 with arrival SOC 0.77), connects at t=3.
    c_df["electric_vehicle_charger_state"] = [3, 2, 2, 1, 1, 1, 1, 1]
    c_df["electric_vehicle_id"] = ["", "Electric_Vehicle_1", "Electric_Vehicle_1"] + ["Electric_Vehicle_1"] * 5
    c_df["electric_vehicle_estimated_soc_arrival"] = [-1.0, 0.77, 0.77, -1.0, -1.0, -1.0, -1.0, -1.0]
    c_df["electric_vehicle_estimated_arrival_time"] = [-1, 2, 1, -1, -1, -1, -1, -1]
    c_df["electric_vehicle_departure_time"] = [-1, -1, -1, 5, 4, 3, 2, 1]
    c_df["electric_vehicle_required_soc_departure"] = [-1.0, -1.0, -1.0, 0.9, 0.9, 0.9, 0.9, 0.9]
    c_df.to_csv(ds / "charger_1_1.csv", index=False)

    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    schema["electric_vehicles_def"]["Electric_Vehicle_1"]["battery"]["attributes"]["initial_soc"] = 0.35
    env = CityLearnEnv(
        schema,
        episode_time_steps=6,
        random_seed=0,
        physics_invariant_checks=True,
        export_kpis_on_episode_end=False,
    )
    try:
        env.reset(seed=0)
        ev = env.electric_vehicles[0]
        # Advance to t=2 (EV is still disconnected; connects at t=3 with arrival SOC 0.77).
        env.step(_zero_entity_actions(env))
        env.step(_zero_entity_actions(env))
        assert env.time_step == 2
        assert env.buildings[0].electric_vehicle_chargers[0].connected_electric_vehicle is None
        assert float(ev.battery.soc[2]) != pytest.approx(0.77, abs=1e-3)

        # Advance to t=3: EV connects and NOW receives arrival SOC 0.77.
        env.step(_zero_entity_actions(env))
        assert env.time_step == 3
        charger = env.buildings[0].electric_vehicle_chargers[0]
        assert charger.connected_electric_vehicle is ev
        assert float(ev.battery.soc[3]) == pytest.approx(0.77, abs=1e-5)
        assert charger._topology_connection_soc[3] == pytest.approx(0.77, abs=1e-5)

        # Advance to t=4: reward/observation previous_battery_soc for step 3 reads arrival boundary 0.77,
        # never the prior disconnected step's ev.battery.soc[2].
        env.step(_zero_entity_actions(env))
        charger_dict = env.buildings[0].observations(include_all=True)["electric_vehicles_chargers_dict"]["charger_1_1"]
        assert charger_dict["previous_battery_soc"] == pytest.approx(0.77, abs=1e-5)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 12. Actionable Lows: A1-L2, A3-L2, A3-L4(ii), A4-L1, A5-L4
# ---------------------------------------------------------------------------


def test_low_a1_l2_charger_topoff_and_bottomoff_under_tight_headroom(tmp_path: Path):
    ds = _copy_minute(tmp_path, "low_a1_l2")
    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    schema["seconds_per_time_step"] = 3600
    schema["buildings"]["Building_1"]["chargers"]["charger_1_1"]["attributes"].update(
        {
            "max_charging_power": 10.0,
            "min_charging_power": 4.0,
            "max_discharging_power": 10.0,
            "min_discharging_power": 4.0,
            "efficiency": 1.0,
        }
    )
    schema["electric_vehicles_def"]["Electric_Vehicle_1"]["battery"]["attributes"].update(
        {
            "capacity": 50.0,
            "nominal_power": 10.0,
            "initial_soc": 0.96,
            "depth_of_discharge": 0.8,
            "efficiency": 1.0,
            "power_efficiency_curve": [[0.0, 1.0], [1.0, 1.0]],
            "capacity_power_curve": [[0.0, 1.0], [1.0, 1.0]],
        }
    )
    env = CityLearnEnv(
        schema,
        episode_time_steps=4,
        random_seed=0,
        time_step_ratio_mode="compress",
        export_kpis_on_episode_end=False,
    )
    try:
        env.reset(seed=0)
        svc = entity_service(env)

        # Top-off needs 2.0 kW (< min_charging_power=4.0 kW). Headroom=3.0 kW fits it; 1.5 kW does not.
        svc._headroom_power_limit_for_connection = lambda *args, **kwargs: 3.0
        obs_fit = svc.observation_payload()
        assert _table_val(env, obs_fit, "charger", "can_charge") == pytest.approx(1.0)
        assert _table_val(env, obs_fit, "charger", "available_charge_power_kw") == pytest.approx(2.0, abs=1e-4)
        assert _table_val(env, obs_fit, "charger", "available_charge_action_normalized") == pytest.approx(0.4, abs=1e-4)

        svc._headroom_power_limit_for_connection = lambda *args, **kwargs: 1.5
        obs_tight = svc.observation_payload()
        assert _table_val(env, obs_tight, "charger", "can_charge") == pytest.approx(0.0)
        assert _table_val(env, obs_tight, "charger", "available_charge_power_kw") == pytest.approx(0.0)

        # Symmetrical bottom-off discharge: SOC=0.24 (DoD=0.8 -> min_soc=0.20, 2.0 kWh available = 2.0 kW).
        ev = env.buildings[0].electric_vehicle_chargers[0].connected_electric_vehicle
        ev.battery.force_set_soc(0.24)
        svc._headroom_power_limit_for_connection = lambda *args, **kwargs: 3.0
        obs_dis_fit = svc.observation_payload()
        assert _table_val(env, obs_dis_fit, "charger", "can_discharge") == pytest.approx(1.0)
        assert _table_val(env, obs_dis_fit, "charger", "available_discharge_power_kw") == pytest.approx(2.0, abs=1e-4)
    finally:
        env.close()


def test_low_a3_l2_robustness_dropout_holds_post_clip_action(tmp_path: Path):
    ds = _copy_minute(tmp_path, "low_a3_l2")
    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    pd.DataFrame(
        [
            {
                "event_id": "e_bias_pos",
                "module": "action",
                "target_type": "storage",
                "target_id": "Building_1",
                "target_feature": "electrical_storage",
                "start_time_step": 0,
                "end_time_step": 0,
                "mode": "bias",
                "value": 0.5,
            },
            {
                "event_id": "e_drop",
                "module": "action",
                "target_type": "storage",
                "target_id": "Building_1",
                "target_feature": "electrical_storage",
                "start_time_step": 1,
                "end_time_step": 1,
                "mode": "dropout",
                "value": 0.0,
            },
            {
                "event_id": "e_bias_neg",
                "module": "action",
                "target_type": "storage",
                "target_id": "Building_1",
                "target_feature": "electrical_storage",
                "start_time_step": 1,
                "end_time_step": 1,
                "mode": "bias",
                "value": -1.5,
            },
        ]
    ).to_csv(ds / "events.csv", index=False)
    schema["robustness"] = {"enabled": True, "events_file": "events.csv"}

    env = CityLearnEnv(
        schema,
        episode_time_steps=4,
        random_seed=0,
        time_step_ratio_mode="compress",
        export_kpis_on_episode_end=False,
    )
    try:
        env.reset(seed=0)
        # Step 0: request 0.7 + bias 0.5 = 1.2 -> clipped to 1.0 (must record 1.0, not 1.2).
        act0 = _zero_entity_actions(env)
        act0["tables"]["building"][0, 0] = 0.7
        env.step(act0)

        # Step 1: dropout holds clipped 1.0, then bias -1.5 -> -0.5 (not 1.2 - 1.5 = -0.3).
        act1 = _zero_entity_actions(env)
        act1["tables"]["building"][0, 0] = 0.2
        _, _, _, _, info1 = env.step(act1)
        storage_entry = next(
            e for e in info1["entity_action_execution"]["entries"] if e["action_name"] == "electrical_storage"
        )
        assert storage_entry["post_channel_value"] == pytest.approx(-0.5, abs=1e-5)
    finally:
        env.close()


def test_low_a3_l4_blackout_reports_zero_grid_headroom(tmp_path: Path):
    ds = _copy_minute(tmp_path, "low_a3_l4")
    b_df = pd.read_csv(ds / "Building_1.csv")
    b_df["power_outage"] = 1.0
    b_df.to_csv(ds / "Building_1.csv", index=False)
    schema = _load_schema(
        ds,
        bundles={"entity_core_electrical": True, "entity_community_operational": True},
    )
    schema["buildings"]["Building_1"]["power_outage"] = {"simulate_power_outage": True}
    schema["buildings"]["Building_1"]["electrical_service"] = {
        "mode": "three_phase",
        "default_phase_split": "balanced",
        "limits": {
            "total": {"import_kw": 12.0, "export_kw": 8.0},
            "per_phase": {
                "L1": {"import_kw": 4.0, "export_kw": 3.0},
                "L2": {"import_kw": 4.0, "export_kw": 3.0},
                "L3": {"import_kw": 4.0, "export_kw": 3.0},
            },
        },
        "observations": {"headroom": True, "headroom_export": True, "phase_encoding": True},
    }
    env = CityLearnEnv(
        schema,
        episode_time_steps=4,
        random_seed=0,
        export_kpis_on_episode_end=False,
    )
    try:
        obs0, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs0)
        assert _table_val(env, obs0, "building", "building_import_headroom_kw") == pytest.approx(0.0)
        assert _table_val(env, obs0, "building", "building_export_headroom_kw") == pytest.approx(0.0)
        assert _table_val(env, obs0, "building", "charging_phase_L1_headroom_kw") == pytest.approx(0.0)
        assert _table_val(env, obs0, "building", "charging_phase_L1_export_headroom_kw") == pytest.approx(0.0)
        assert _table_val(env, obs0, "building", "import_phase_headroom_kw") == pytest.approx(0.0)
        assert _table_val(env, obs0, "building", "export_phase_headroom_kw") == pytest.approx(0.0)
        assert _table_val(env, obs0, "district", "community_phase_headroom_kw") == pytest.approx(0.0)
        assert _table_val(env, obs0, "district", "community_phase_export_headroom_kw") == pytest.approx(0.0)
    finally:
        env.close()


def test_low_a4_l1_aliased_solar_generation_detected_in_current_step_passive_net_kw(tmp_path: Path):
    ds = _copy_minute(tmp_path, "low_a4_l1")
    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    schema["buildings"]["Building_1"]["pv"] = {
        "type": "citylearn.energy_model.PV",
        "autosize": False,
        "attributes": {"generation_mode": "absolute", "nominal_power": 5.0},
    }
    env = CityLearnEnv(
        schema,
        episode_time_steps=4,
        random_seed=0,
        time_step_ratio_mode="compress",
        export_kpis_on_episode_end=False,
    )
    try:
        obs0, _ = env.reset(seed=0)
        obs1, *_ = env.step(_zero_entity_actions(env))
        # Strip solar_generation from building specs so EntityObservationFlattener aliases it from pv_power_kw.
        specs = json.loads(json.dumps(env.entity_specs))
        b_feats = specs["tables"]["building"]["features"]
        sg_idx = b_feats.index("solar_generation")
        b_feats.pop(sg_idx)
        payload = {
            **obs1,
            "tables": {
                **obs1["tables"],
                "building": np.delete(obs1["tables"]["building"], sg_idx, axis=1),
            },
        }
        flattener = EntityObservationFlattener(specs)
        names_list, vecs = flattener.flatten(payload)
        assert "solar_generation" in flattener.aliased_features[0]
        assert "solar_generation" in names_list[0].aliased_features

        policy = object.__new__(_OperationalBaselinePolicy)
        policy.step_hours = env.seconds_per_time_step / 3600.0
        policy._obs_index = [{n: i for i, n in enumerate(names_list[0])}]
        policy._aliased_obs_names = [names_list[0].aliased_features]
        policy._obs_match_cache = {}
        assert policy._current_step_passive_net_kw(vecs[0], policy._obs_index[0], 1.0, agent_idx=0) is None
        # Direct call without agent_idx also detects the alias cleanly.
        assert policy._current_step_passive_net_kw(vecs[0], policy._obs_index[0], 1.0) is None
    finally:
        env.close()


def test_low_a5_l4_rec_30_robustness_omits_disabled_dr_meta_while_keeping_uniform_columns():
    schema = json.loads(SCHEMA_REC_30_ROB.read_text(encoding="utf-8"))
    # Uniform district column layout across pt_rec_30 evaluation scenarios is preserved.
    assert schema["observation_bundles"]["entity_demand_response"] is True
    env = CityLearnEnv(
        str(SCHEMA_REC_30_ROB),
        interface="entity",
        central_agent=True,
        simulation_start_time_step=0,
        simulation_end_time_step=5,
        episode_time_steps=6,
        random_seed=0,
        render_mode="none",
        export_kpis_on_episode_end=False,
    )
    try:
        obs0, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs0)
        assert "demand_response" not in obs0["meta"]
        district_feats = env.entity_specs["tables"]["district"]["features"]
        assert any(f.startswith("dr_") for f in district_feats)
    finally:
        env.close()


def test_m14_escalator_availability_and_dwell_during_outage_reasons(tmp_path: Path):
    ds = _copy_minute(tmp_path, "m14_esc_reasons")
    b_df = pd.read_csv(ds / "Building_1.csv")
    b_df["power_outage"] = 1.0
    b_df["non_shiftable_load"] = 0.0
    # Ample PV surplus (20 kWh / 0.25h = 80 kW) so islanded supply sustains NORMAL state.
    b_df["solar_generation"] = 20.0
    b_df.to_csv(ds / "Building_1.csv", index=False)
    n_rows = len(b_df)
    pd.DataFrame(
        {
            "time_step": list(range(n_rows)),
            # Available at t=0,1 (test dwell hold at t=1); unavailable at t=2 (test availability reason under outage).
            "available": [1, 1, 0] + [1] * (n_rows - 3),
            "arriving_trains": [1] * n_rows,
            "departing_trains": [0] * n_rows,
            "minutes_to_next_train": [5.0] * n_rows,
            "background_pedestrians_15min": [2.0] * n_rows,
            "passengers_from_trains_15min": [4.0] * n_rows,
            "passengers_expected_15min": [6.0] * n_rows,
            "people_detected": [1] * n_rows,
        }
    ).to_csv(ds / "esc_main.csv", index=False)

    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    schema["buildings"]["Building_1"]["power_outage"] = {"simulate_power_outage": True}
    schema["buildings"]["Building_1"]["pv"] = {
        "type": "citylearn.energy_model.PV",
        "autosize": False,
        "attributes": {"generation_mode": "absolute", "nominal_power": 100.0},
    }
    schema["actions"]["escalator"] = {"active": True}
    schema["buildings"]["Building_1"]["escalators"] = {
        "esc_main": {
            "type": "citylearn.energy_model.Escalator",
            "simulation": "esc_main.csv",
            "attributes": {
                "standby_power": 0.5,
                "slow_power": 3.0,
                "normal_power": 6.0,
                "minimum_state_steps": 2,
            },
        }
    }
    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        b_feats = env.entity_specs["actions"]["building"]["features"]
        esc_col = b_feats.index("escalator_esc_main")

        # t=0: enter SLOW (state=1) under PV-supplied outage.
        act0 = _zero_entity_actions(env)
        act0["tables"]["building"][0, esc_col] = 0.5
        env.step(act0)

        # t=1: request NORMAL (state=2), held at SLOW by minimum_state_steps=2 dwell (not outage!).
        act1 = _zero_entity_actions(env)
        act1["tables"]["building"][0, esc_col] = 0.9
        _, _, _, _, info1 = env.step(act1)
        entry1 = next(e for e in info1["entity_action_execution"]["entries"] if e["action_name"] == "escalator_esc_main")
        assert entry1["applied_value"] == pytest.approx(0.5)
        assert "outage" not in entry1["limitation_reasons"]

        # t=2: available=0 under PV-supplied outage forces STANDBY -> must report 'availability', not mask with 'outage'.
        act2 = _zero_entity_actions(env)
        act2["tables"]["building"][0, esc_col] = 0.9
        _, _, _, _, info2 = env.step(act2)
        entry2 = next(e for e in info2["entity_action_execution"]["entries"] if e["action_name"] == "escalator_esc_main")
        assert entry2["applied_value"] == pytest.approx(0.0)
        assert "availability" in entry2["limitation_reasons"]
        assert "outage" not in entry2["limitation_reasons"]
    finally:
        env.close()


def test_m7_zero_based_ev_departure_detection_uses_cache(monkeypatch):
    from citylearn.agents import _rule_engine

    _rule_engine._ZERO_BASED_EV_DEPARTURE_CACHE.clear()
    schema = json.loads(SCHEMA_PLUS_EVS.read_text(encoding="utf-8"))
    root_dir = SCHEMA_PLUS_EVS.parent
    first = _rule_engine.RulePolicyBase._detect_zero_based_ev_departure(schema, root_dir)
    assert first is True
    assert len(_rule_engine._ZERO_BASED_EV_DEPARTURE_CACHE) == 1

    # Second call hits cache without opening any CSV files.
    def _fail_open(*args, **kwargs):
        raise AssertionError("Expected cache hit without reading CSV")

    monkeypatch.setattr(Path, "open", _fail_open)
    second = _rule_engine.RulePolicyBase._detect_zero_based_ev_departure(schema, root_dir)
    assert second is True
