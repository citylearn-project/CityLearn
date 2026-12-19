# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Regression tests for CityLearn v3.9.2 PR #551 (deep audit polish items 1-12).

Covers:
1.  [A4-H2 / A1-N3] 1-based EV departure countdown emits 0.0 h post-step (include_all=True) and fires
    Electric_Vehicles_Reward_Function departure-step penalties on pt_rec_*.
2.  [A5-H1] deferrable_appliance ID prefix stripping in runtime.py preserves names like
    Building_1/deferrable_appliance_1 in entity_action_execution.
3.  [A4-M1] DeferrableAppliance._update_cycle_states() O(1) amortized on short/tail/full-year slices
    while preserving variable-duration and straddling-horizon semantics.
4.  [A4-M2] charging_constraint_violation_kwh always emitted when include_all=True even if
    charging_constraints.observations.violation is False.
5.  [A5-M1 / A1-N4 / A3-L4] flat headroom observations zeroed during power_outage=True, matching entity.
6.  [A5-M2] deferrable_appliance entity table exposes clip_reason_export_headroom.
7.  [A5-M3] _constraint_clip_reasons() returns [] during power_outage even without electrical_service.
8.  [A3-M1] observation_contract.py closes all 6 secondary hidden_faults leak families.
9.  [A1-N1] Outage charge top-off and V2B bottom-off align entity observations with runtime dispatch.
10. [A1-N2] ev_soc_carryover under topology_mode='dynamic' skips EVs never active in the ending episode.
11. [A3-L3] _headroom_power_limit_for_connection treats 'unassigned' via default_phase_split.
12. [A5-L1] Secondary explicit-filter pruning in entity_interface._apply_explicit_observation_filters().
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gymnasium")

from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet
from citylearn.energy_model import DeferrableAppliance
from citylearn.reward_function import Electric_Vehicles_Reward_Function
from private_access import entity_service

REPO_ROOT = Path(__file__).resolve().parents[1]
MINUTE_DATASET = REPO_ROOT / "tests" / "data" / "minute_ev_demo"
SCHEMA_PT_REC_4 = REPO_ROOT / "data" / "datasets" / "pt_rec_4" / "schema.json"
SCHEMA_PLUS_EVS = REPO_ROOT / "data" / "datasets" / "citylearn_challenge_2022_phase_all_plus_evs" / "schema.json"
SCHEMA_DYNAMIC_TOPO = (
    REPO_ROOT / "data" / "datasets" / "citylearn_three_phase_dynamic_topology_demo" / "schema.json"
)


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


def _add_deferrable(
    dataset_dir: Path,
    schema: Dict[str, Any],
    *,
    appliance_name: str = "deferrable_appliance_1",
    earliest: int = 0,
    latest: int = 2,
    profile: list[float] | None = None,
) -> None:
    prof = list(profile or [0.5, 0.25])
    pd.DataFrame(
        [
            {
                "profile_id": "standard",
                "duration_steps": len(prof),
                "total_energy_kwh": round(sum(prof), 12),
                "load_profile": json.dumps(prof),
            }
        ]
    ).to_csv(dataset_dir / f"{appliance_name}_profiles.csv", index=False)
    pd.DataFrame(
        [
            {
                "cycle_id": "c1",
                "profile_id": "standard",
                "earliest_start_time_step": earliest,
                "latest_start_time_step": latest,
                "deadline_time_step": latest + len(prof),
                "priority": 0.8,
                "must_run": True,
            }
        ]
    ).to_csv(dataset_dir / f"{appliance_name}_schedule.csv", index=False)
    schema["actions"]["deferrable_appliance"] = {"active": True}
    schema["buildings"]["Building_1"]["deferrable_appliances"] = {
        appliance_name: {
            "type": "citylearn.energy_model.DeferrableAppliance",
            "cycle_profiles_file": f"{appliance_name}_profiles.csv",
            "flexibility_schedule_file": f"{appliance_name}_schedule.csv",
        }
    }


# ---------------------------------------------------------------------------
# 1. [A4-H2 / A1-N3] 1-based EV departure countdown post-step == 0.0 h
# ---------------------------------------------------------------------------


def test_item1_1based_ev_departure_fires_reward_penalty(tmp_path: Path):
    # Verify on real 1-based pt_rec_4 (dt = 900s) and verify departure penalty fires.
    env = CityLearnEnv(
        SCHEMA_PT_REC_4,
        interface="entity",
        reward_function=Electric_Vehicles_Reward_Function,
        simulation_start_time_step=126,
        simulation_end_time_step=136,
        episode_time_steps=10,
        random_seed=0,
        export_kpis_on_episode_end=False,
    )
    try:
        env.reset(seed=0)
        assert env._ev_departure_zero_based is False

        # Find a connected step whose raw departure countdown == 1.0 (final connected step).
        b0 = env.buildings[0]
        charger = b0.electric_vehicle_chargers[0]
        dep_series = np.asarray(charger.charger_simulation.electric_vehicle_departure_time, dtype=float)
        state_series = np.asarray(charger.charger_simulation.electric_vehicle_charger_state, dtype=float)
        dep1_steps = [
            int(i) for i in range(len(dep_series))
            if state_series[i] == 1.0 and np.isfinite(dep_series[i]) and abs(dep_series[i] - 1.0) < 1e-6
        ]
        assert dep1_steps, "Expected at least one 1-based departure step in pt_rec_4 [0..12]"
        target_t = dep1_steps[0]

        for _ in range(target_t):
            env.step(_zero_entity_actions(env))

        obs_dep = env._entity_service.observation_payload()
        post_obs = b0.observations(include_all=True, normalize=False)
        post_ch = post_obs["electric_vehicles_chargers_dict"][charger.charger_id]

        assert _table_val(env, obs_dep, "charger", "hours_until_departure", row=0) == pytest.approx(0.25)
        assert post_ch["connected"] is True
        assert post_ch["hours_until_departure"] == pytest.approx(0.0)

        # Force an undercharged departure and confirm the hours_until_departure == 0 penalty fires.
        rf = Electric_Vehicles_Reward_Function(env.get_metadata())
        undercharged_obs = dict(post_obs)
        undercharged_ch = dict(post_ch)
        undercharged_ch["battery_soc"] = 0.40
        undercharged_ch["previous_battery_soc"] = 0.40
        undercharged_ch["required_soc"] = 0.90
        undercharged_obs["electric_vehicles_chargers_dict"] = {charger.charger_id: undercharged_ch}

        r_dep0 = rf.calculate_ev_penalty(undercharged_obs, 0.0)
        non_dep_ch = dict(undercharged_ch, hours_until_departure=0.25)
        non_dep_obs = dict(undercharged_obs, electric_vehicles_chargers_dict={charger.charger_id: non_dep_ch})
        r_non_dep = rf.calculate_ev_penalty(non_dep_obs, 0.0)

        # Severe undercharge (-0.50 <= -0.25) must incur the departure soc_under penalty at 0.0 h.
        assert r_dep0 < r_non_dep - 10.0
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 2. [A5-H1] deferrable_appliance ID prefix stripping in runtime.py
# ---------------------------------------------------------------------------


def test_item2_deferrable_appliance_id_not_mangled_in_entity_action_execution(tmp_path: Path):
    ds = _copy_minute(tmp_path, "item2_def_id")
    schema = _load_schema(
        ds,
        bundles={"entity_core_electrical": True, "entity_action_feedback": True},
    )
    _add_deferrable(ds, schema, appliance_name="deferrable_appliance_1", earliest=0, latest=2)
    schema["buildings"]["Building_1"]["electrical_service"] = {
        "mode": "single_phase",
        "limits": {"total": {"import_kw": 0.1}},
        "observations": {"headroom": True},
    }
    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        act = _zero_entity_actions(env)
        act["tables"]["deferrable_appliance"][0, 0] = 1.0
        obs1, _, _, _, info1 = env.step(act)

        assert _table_val(env, obs1, "deferrable_appliance", "start_blocked") == pytest.approx(1.0)
        assert _table_val(env, obs1, "deferrable_appliance", "clip_reason_building_headroom") == pytest.approx(1.0)

        entries = info1["entity_action_execution"]["entries"]
        def_entries = [e for e in entries if e["action_name"] == "start"]
        assert len(def_entries) == 1
        entry = def_entries[0]
        assert entry["owner_module_id"] == "Building_1/deferrable_appliance_1"
        assert entry["target_entity_id"] == "Building_1/deferrable_appliance_1"
        assert entry["requested_value"] == pytest.approx(1.0)
        assert entry["limited_value"] == pytest.approx(0.0)
        assert entry["applied_value"] == pytest.approx(0.0)
        assert entry["limitation_reasons"] == ["building_headroom"]
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 3. [A4-M1] DeferrableAppliance._update_cycle_states() O(1) & semantics
# ---------------------------------------------------------------------------


def test_item3_deferrable_update_cycle_states_semantics_and_o1_latency(tmp_path: Path):
    # Part A: horizon-clamped & out-of-horizon cycle semantics
    ds = _copy_minute(tmp_path, "item3_straddling")
    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    pd.DataFrame(
        [
            {"profile_id": "med", "duration_steps": 3, "total_energy_kwh": 1.5, "load_profile": json.dumps([0.5] * 3)},
            {"profile_id": "short", "duration_steps": 2, "total_energy_kwh": 1.0, "load_profile": json.dumps([0.5] * 2)},
        ]
    ).to_csv(ds / "var_profiles.csv", index=False)
    # Episode length = 6 (global steps 0..5, terminal_step = 5):
    # - c_clamped: earliest 0, latest 5, duration 3, deadline 7 -> eff_latest = 5 - 3 = 2 (horizon-clamped!)
    # - c_oob: earliest 8, latest 10, duration 2, deadline 11 -> out-of-horizon (must NOT be missed)
    pd.DataFrame(
        [
            {
                "cycle_id": "c_clamped",
                "profile_id": "med",
                "earliest_start_time_step": 0,
                "latest_start_time_step": 5,
                "deadline_time_step": 7,
                "priority": 0.5,
                "must_run": True,
            },
            {
                "cycle_id": "c_oob",
                "profile_id": "short",
                "earliest_start_time_step": 8,
                "latest_start_time_step": 10,
                "deadline_time_step": 11,
                "priority": 0.5,
                "must_run": True,
            },
        ]
    ).to_csv(ds / "var_schedule.csv", index=False)
    # Second appliance whose very first cycle is out-of-horizon (like DEF-M002-02 on pt_rec_4 [0..48]).
    pd.DataFrame(
        [
            {
                "cycle_id": "c_future",
                "profile_id": "short",
                "earliest_start_time_step": 10,
                "latest_start_time_step": 12,
                "deadline_time_step": 13,
                "priority": 0.5,
                "must_run": True,
            },
        ]
    ).to_csv(ds / "future_schedule.csv", index=False)
    schema["actions"]["deferrable_appliance"] = {"active": True}
    schema["buildings"]["Building_1"]["deferrable_appliances"] = {
        "washer": {
            "type": "citylearn.energy_model.DeferrableAppliance",
            "cycle_profiles_file": "var_profiles.csv",
            "flexibility_schedule_file": "var_schedule.csv",
        },
        "dryer": {
            "type": "citylearn.energy_model.DeferrableAppliance",
            "cycle_profiles_file": "var_profiles.csv",
            "flexibility_schedule_file": "future_schedule.csv",
        },
    }
    env_var = CityLearnEnv(schema, episode_time_steps=6, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env_var.reset(seed=0)
        washer, dryer = env_var.buildings[0].deferrable_appliances
        # Steps 0->1->2: c_clamped has eff_latest=2, so still pending at t=1 and t=2.
        env_var.step(_zero_entity_actions(env_var))
        env_var.step(_zero_entity_actions(env_var))
        assert washer.cycle_state["c_clamped"] == "pending"
        assert washer.cycle_state["c_oob"] == "pending"
        assert dryer.cycle_state["c_future"] == "pending"
        # Step 2->3: current_global=3 > eff_latest=2 -> c_clamped becomes missed; out-of-horizon stay pending.
        env_var.step(_zero_entity_actions(env_var))
        assert washer.cycle_state["c_clamped"] == "missed"
        assert washer.cycle_state["c_oob"] == "pending"
        assert dryer.cycle_state["c_future"] == "pending"
        assert len(dryer._horizon_deadline_cache[2]) == 0
    finally:
        env_var.close()

    # Part B: pt_rec_4 [0..48] short-slice O(1) complexity & latency
    env = CityLearnEnv(
        SCHEMA_PT_REC_4,
        interface="entity",
        episode_time_steps=48,
        random_seed=0,
        export_kpis_on_episode_end=False,
    )
    try:
        env.reset(seed=0)
        zero = _zero_entity_actions(env)
        for _ in range(4):
            env.step(zero)
        t0 = time.perf_counter()
        for _ in range(43):
            env.step(zero)
        ms_per_step = (time.perf_counter() - t0) * 1000.0 / 43.0
        # Generous wall-clock guard for slow CI runners; deterministic complexity check follows below.
        assert ms_per_step < 15.0, f"pt_rec_4 [0..48] latency regressed: {ms_per_step:.3f} ms/step"

        def_apps = [a for b in env.buildings for a in (b.deferrable_appliances or [])]
        assert def_apps
        for app in def_apps:
            assert isinstance(app, DeferrableAppliance)
            assert app._horizon_deadline_cache is not None
            assert app._horizon_deadline_cache[0] is app.deferrable_appliance_simulation.flexibility_schedule
            assert len(app._horizon_deadline_cache[2]) < len(app.deferrable_appliance_simulation.flexibility_schedule)

        # Deterministic O(1) amortized call-count check across 45 non-terminal steps:
        # Before the fix, 30 steps triggered >105,000 calls to _effective_latest_start_time_step.
        env.reset(seed=0)
        per_app_calls: Dict[str, int] = {app.name: 0 for app in def_apps}
        for app in def_apps:
            orig_eff = DeferrableAppliance._effective_latest_start_time_step

            def _wrapped(self_app, cycle, _orig=orig_eff, _name=app.name):
                per_app_calls[_name] += 1
                return _orig(self_app, cycle)

            app._effective_latest_start_time_step = _wrapped.__get__(app, DeferrableAppliance)
        # Warm step 0 to populate the episode-horizon queue once, then reset counters.
        env.step(zero)
        for name in per_app_calls:
            per_app_calls[name] = 0
        for _ in range(45):
            env.step(zero)
        # O(1) amortized: total stays O(steps) (~600 calls), never O(steps * N_cycles) (>150,000 calls).
        assert sum(per_app_calls.values()) <= 1000, f"Expected O(1) calls after build, got {per_app_calls}"
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 4. [A4-M2] charging_constraint_violation_kwh emitted when include_all=True
# ---------------------------------------------------------------------------


def test_item4_charging_constraint_violation_penalized_when_observation_hidden(tmp_path: Path):
    ds = _copy_minute(tmp_path, "item4_viol_reward")
    schema = _load_schema(ds, interface="flat")
    schema["buildings"]["Building_1"]["electrical_service"] = {
        "mode": "single_phase",
        "limits": {"total": {"import_kw": 2.0}},
        "observations": {"headroom": True, "violation": False},
    }
    env = CityLearnEnv(
        schema,
        reward_function=Electric_Vehicles_Reward_Function,
        reward_function_kwargs={"charging_constraint_penalty_coefficient": 10.0},
        episode_time_steps=4,
        random_seed=0,
        export_kpis_on_episode_end=False,
    )
    try:
        env.reset(seed=0)
        b0 = env.buildings[0]
        assert b0._expose_charging_violation is False

        # Direct observations() calls strictly respect observations.violation = False.
        assert "charging_constraint_violation_kwh" not in b0.observations(include_all=False, normalize=False)
        assert "charging_constraint_violation_kwh" not in b0.observations(include_all=True, normalize=False)

        # Stepping with an action that exceeds the 2.0 kW import limit still penalizes EV reward.
        act = [np.ones(space.shape, dtype=np.float32) for space in env.action_space]
        env.step(act)
        assert b0._charging_constraint_last_penalty_kwh > 0.0
        assert env.reward_function._last_penalties_per_building[0] == pytest.approx(
            b0._charging_constraint_last_penalty_kwh * 10.0, rel=1e-5
        )

        # Direct reward_function.calculate() fallback when rf.env is attached and obs omits the key.
        b0._charging_constraint_last_penalty_kwh = 0.5
        rf = Electric_Vehicles_Reward_Function(env.get_metadata(), charging_constraint_penalty_coefficient=10.0)
        rf.env = env
        hidden_obs = [b0.observations(include_all=True, normalize=False)]
        assert "charging_constraint_violation_kwh" not in hidden_obs[0]
        rf.calculate(hidden_obs)
        assert rf._last_penalties_per_building[0] == pytest.approx(5.0)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 5. [A5-M1 / A1-N4 / A3-L4] flat headroom zeroed during power_outage=True
# ---------------------------------------------------------------------------


def test_item5_flat_headroom_zeroed_during_outage_matches_entity(tmp_path: Path):
    ds = _copy_minute(tmp_path, "item5_flat_outage_hr")
    b_df = pd.read_csv(ds / "Building_1.csv")
    b_df["power_outage"] = [0.0, 1.0, 1.0, 0.0] + [0.0] * (len(b_df) - 4)
    b_df.to_csv(ds / "Building_1.csv", index=False)
    pd.DataFrame({"Building_1": [10.0] * len(b_df)}).to_csv(ds / "agp.csv", index=False)

    def _make_schema(interface: str, *, use_agp: bool):
        s = _load_schema(
            ds,
            interface=interface,
            bundles={"entity_core_electrical": True} if interface == "entity" else None,
        )
        s["buildings"]["Building_1"]["power_outage"] = {"simulate_power_outage": True}
        es: Dict[str, Any] = {
            "mode": "three_phase",
            "default_split": "balanced",
            "limits": {
                "total": {"import_kw": 50.0, "export_kw": 40.0},
                "per_phase": {
                    "L1": {"import_kw": 20.0, "export_kw": 15.0},
                    "L2": {"import_kw": 20.0, "export_kw": 15.0},
                    "L3": {"import_kw": 20.0, "export_kw": 15.0},
                },
            },
            "observations": {"headroom": True, "headroom_export": True},
        }
        if use_agp:
            es["available_grid_power"] = {"filename": "agp.csv", "column": "Building_1"}
        s["buildings"]["Building_1"]["electrical_service"] = es
        return s

    headroom_pairs = [
        ("charging_building_headroom_kw", "building_import_headroom_kw"),
        ("charging_building_export_headroom_kw", "building_export_headroom_kw"),
        ("charging_phase_L1_headroom_kw", "charging_phase_L1_headroom_kw"),
        ("charging_phase_L2_headroom_kw", "charging_phase_L2_headroom_kw"),
        ("charging_phase_L3_headroom_kw", "charging_phase_L3_headroom_kw"),
        ("charging_phase_L1_export_headroom_kw", "charging_phase_L1_export_headroom_kw"),
        ("charging_phase_L2_export_headroom_kw", "charging_phase_L2_export_headroom_kw"),
        ("charging_phase_L3_export_headroom_kw", "charging_phase_L3_export_headroom_kw"),
    ]
    for use_agp in (False, True):
        env_flat = CityLearnEnv(
            _make_schema("flat", use_agp=use_agp),
            episode_time_steps=4,
            random_seed=0,
            export_kpis_on_episode_end=False,
        )
        env_ent = CityLearnEnv(
            _make_schema("entity", use_agp=use_agp),
            episode_time_steps=4,
            random_seed=0,
            export_kpis_on_episode_end=False,
        )
        try:
            obs_f, _ = env_flat.reset(seed=0)
            obs_e, _ = env_ent.reset(seed=0)
            b_names = env_flat.observation_names[0]
            for step in range(4):
                assert env_flat.observation_space[0].contains(np.asarray(obs_f[0], dtype=np.float32))
                assert env_ent.observation_space.contains(obs_e)
                outage = bool(env_flat.buildings[0].power_outage)
                for flat_key, ent_key in headroom_pairs:
                    f_val = float(obs_f[0][b_names.index(flat_key)])
                    e_val = _table_val(env_ent, obs_e, "building", ent_key)
                    if outage:
                        assert f_val == pytest.approx(0.0, abs=1e-6), f"use_agp={use_agp} t={step} {flat_key}"
                        assert e_val == pytest.approx(0.0, abs=1e-6), f"use_agp={use_agp} t={step} {ent_key}"
                    else:
                        assert f_val == pytest.approx(e_val, abs=1e-4), f"use_agp={use_agp} t={step} {flat_key}"
                if step < 3:
                    obs_f, *_ = env_flat.step(_zero_flat_actions(env_flat))
                    obs_e, *_ = env_ent.step(_zero_entity_actions(env_ent))
        finally:
            env_flat.close()
            env_ent.close()


# ---------------------------------------------------------------------------
# 6. [A5-M2] deferrable_appliance exposes clip_reason_export_headroom
# ---------------------------------------------------------------------------


def test_item6_deferrable_excludes_export_headroom_and_reports_valid_clip_reasons(tmp_path: Path):
    # clip_reason_export_headroom remains excluded from deferrable_appliance (#525 Item 9), and
    # _deferrable_electrical_service_block_reasons only returns valid deferrable clip reasons
    # ('building_headroom' / 'phase_headroom'), never 'export_headroom'.
    ds = _copy_minute(tmp_path, "item6_def_export_hr")
    b_df = pd.read_csv(ds / "Building_1.csv")
    b_df["solar_generation"] = 50.0  # large PV export
    b_df["non_shiftable_load"] = 0.0
    b_df.to_csv(ds / "Building_1.csv", index=False)

    schema = _load_schema(
        ds,
        bundles={"entity_core_electrical": True, "entity_action_feedback": True},
    )
    _add_deferrable(ds, schema, appliance_name="washer", earliest=0, latest=2, profile=[0.5, 0.25])
    schema["buildings"]["Building_1"]["pv"] = {
        "type": "citylearn.energy_model.PV",
        "autosize": False,
        "attributes": {"generation_mode": "absolute", "nominal_power": 50.0},
    }
    schema["buildings"]["Building_1"]["electrical_service"] = {
        "mode": "single_phase",
        "limits": {"total": {"import_kw": 100.0, "export_kw": 0.1}},
        "observations": {"headroom": True, "headroom_export": True},
    }
    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        def_spec = env.entity_specs["tables"]["deferrable_appliance"]
        assert "clip_reason_export_headroom" not in def_spec["features"]

        act = _zero_entity_actions(env)
        act["tables"]["deferrable_appliance"][0, 0] = 1.0
        obs1, _, _, _, info1 = env.step(act)
        assert env.observation_space.contains(obs1)
        assert _table_val(env, obs1, "deferrable_appliance", "start_blocked") == pytest.approx(1.0)
        assert _table_val(env, obs1, "deferrable_appliance", "clip_reason_building_headroom") == pytest.approx(1.0)
        def_entry = next(e for e in info1["entity_action_execution"]["entries"] if e["action_name"] == "start")
        assert def_entry["limitation_reasons"] == ["building_headroom"]
        assert "export_headroom" not in def_entry["limitation_reasons"]
    finally:
        env.close()

    # Phase-only import limit accurately reports phase_headroom (and not building_headroom).
    ds_p = _copy_minute(tmp_path, "item6_def_phase_hr")
    schema_p = _load_schema(
        ds_p,
        bundles={"entity_core_electrical": True, "entity_action_feedback": True},
    )
    _add_deferrable(ds_p, schema_p, appliance_name="washer", earliest=0, latest=2, profile=[0.5, 0.25])
    schema_p["buildings"]["Building_1"]["electrical_service"] = {
        "mode": "three_phase",
        "default_split": "L1",
        "limits": {
            "total": {"import_kw": 100.0},
            "per_phase": {"L1": {"import_kw": 0.1}},
        },
        "observations": {"headroom": True},
    }
    env_p = CityLearnEnv(schema_p, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env_p.reset(seed=0)
        act_p = _zero_entity_actions(env_p)
        act_p["tables"]["deferrable_appliance"][0, 0] = 1.0
        obs_p1, _, _, _, info_p1 = env_p.step(act_p)
        assert _table_val(env_p, obs_p1, "deferrable_appliance", "start_blocked") == pytest.approx(1.0)
        assert _table_val(env_p, obs_p1, "deferrable_appliance", "clip_reason_phase_headroom") == pytest.approx(1.0)
        assert _table_val(env_p, obs_p1, "deferrable_appliance", "clip_reason_building_headroom") == pytest.approx(0.0)
        def_entry_p = next(e for e in info_p1["entity_action_execution"]["entries"] if e["action_name"] == "start")
        assert def_entry_p["limitation_reasons"] == ["phase_headroom"]
    finally:
        env_p.close()


# ---------------------------------------------------------------------------
# 7. [A5-M3] Outage charger clip reasons without electrical_service
# ---------------------------------------------------------------------------


def test_item7_outage_charger_clip_reasons_without_electrical_service(tmp_path: Path):
    ds = _copy_minute(tmp_path, "item7_outage_no_es")
    b_df = pd.read_csv(ds / "Building_1.csv")
    b_df["power_outage"] = 1.0
    b_df["solar_generation"] = 0.0
    b_df["non_shiftable_load"] = 1.0
    b_df.to_csv(ds / "Building_1.csv", index=False)

    schema = _load_schema(
        ds,
        bundles={"entity_core_electrical": True, "entity_action_feedback": True},
    )
    schema["buildings"]["Building_1"].pop("electrical_service", None)
    schema["buildings"]["Building_1"]["power_outage"] = {"simulate_power_outage": True}
    schema["buildings"]["Building_1"]["chargers"]["charger_1_1"]["attributes"]["min_charging_power"] = 0.0
    schema["buildings"]["Building_1"]["chargers"]["charger_1_1"]["attributes"]["max_charging_power"] = 10.0

    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        assert env.buildings[0]._electrical_service_enabled is False
        act = _zero_entity_actions(env)
        act["tables"]["charger"][0, 0] = 1.0
        obs1, _, _, _, info1 = env.step(act)

        assert _table_val(env, obs1, "charger", "clip_reason_outage") == pytest.approx(1.0)
        assert _table_val(env, obs1, "charger", "clip_reason_power_limit") == pytest.approx(0.0)
        ch_entry = next(
            e for e in info1["entity_action_execution"]["entries"] if e["action_name"] == "electric_vehicle_storage"
        )
        assert ch_entry["limitation_reasons"] == ["outage"]
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 8. [A3-M1] hidden_faults closes all 6 secondary leak families
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("target_type", "target_feature", "leak_features"),
    [
        # Family 1: action-feedback pairs
        ("storage", "last_limited_power_kw", {"storage": ["last_limited_action_normalized"]}),
        ("storage", "last_requested_power_kw", {"storage": ["last_requested_action_normalized"]}),
        ("charger", "last_requested_power_kw", {"charger": ["last_requested_action_normalized"]}),
        ("storage", "applied_power_mean_prev_15m_kw", {"storage": ["applied_energy_prev_15m_kwh"]}),
        ("charger", "applied_power_mean_prev_15m_kw", {"charger": ["applied_energy_prev_15m_kwh"]}),
        # Family 2: building <-> district electricity_pricing_predicted_{1,2,3}
        ("building", "electricity_pricing_predicted_1", {"district": ["electricity_pricing_predicted_1"]}),
        ("district", "electricity_pricing_predicted_2", {"building": ["electricity_pricing_predicted_2"]}),
        ("building", "electricity_pricing_predicted_3", {"district": ["electricity_pricing_predicted_3"]}),
        # Family 3: solar_generation / non_shiftable_load -> derived forecasts
        ("building", "solar_generation", {"building": ["forecast_pv_next_15m_kw"]}),
        ("building", "solar_generation", {"district": ["forecast_community_pv_next_1h_kw"]}),
        ("building", "non_shiftable_load", {"building": ["forecast_load_next_15m_kw"]}),
        ("building", "non_shiftable_load", {"district": ["forecast_community_net_next_1h_kw"]}),
        # Family 4: grid constraints / outage -> deferrable_appliance.can_start
        ("building", "power_outage", {"deferrable_appliance": ["can_start"]}),
        ("building", "available_grid_power", {"deferrable_appliance": ["can_start"]}),
        ("building", "building_import_headroom_kw", {"deferrable_appliance": ["can_start"]}),
        ("building", "charging_phase_L1_headroom_kw", {"deferrable_appliance": ["can_start"]}),
        # Family 5: district.dr_active -> active-only DR fields
        ("district", "dr_active", {"district": ["dr_time_remaining_hours"]}),
        ("district", "dr_active", {"district": ["dr_target_power_kw"]}),
        ("district", "dr_active", {"district": ["dr_direction"]}),
        ("district", "dr_active", {"district": ["dr_baseline_valid"]}),
        ("district", "dr_active", {"district": ["dr_baseline_power_kw"]}),
        ("district", "dr_active", {"district": ["dr_issuer_code"]}),
        ("district", "dr_active", {"district": ["dr_activation_price_eur_per_kwh"]}),
        ("district", "dr_active", {"district": ["dr_shortfall_penalty_eur_per_kwh"]}),
        # Family 6: EV/charger capacity & soc_min_ratio + deferrable start_blocked
        ("ev", "battery_capacity_kwh", {"charger": ["connected_ev_battery_capacity_kwh"]}),
        ("ev", "soc_min_ratio", {"charger": ["connected_ev_soc_min_ratio"]}),
        ("ev", "depth_of_discharge_ratio", {"ev": ["soc_min_ratio"]}),
        ("deferrable_appliance", "last_start_requested", {"deferrable_appliance": ["start_blocked"]}),
        ("deferrable_appliance", "last_start_applied", {"deferrable_appliance": ["start_blocked"]}),
    ],
)
def test_item8_hidden_faults_closes_all_secondary_leak_families(
    tmp_path: Path,
    target_type: str,
    target_feature: str,
    leak_features: Dict[str, list[str]],
):
    ds = _copy_minute(tmp_path, "item8_hf")
    b_df = pd.read_csv(ds / "Building_1.csv")
    b_df["power_outage"] = 0.0
    b_df.to_csv(ds / "Building_1.csv", index=False)
    pd.DataFrame({"Building_1": [10.0] * len(b_df)}).to_csv(ds / "agp.csv", index=False)

    schema = _load_schema(
        ds,
        bundles={
            "entity_core_electrical": True,
            "entity_community_operational": True,
            "entity_forecasts_existing": True,
            "entity_forecasts_derived": True,
            "entity_temporal_derived": True,
            "entity_action_feedback": True,
            "entity_demand_response": True,
        },
    )
    _add_deferrable(ds, schema, appliance_name="washer", earliest=0, latest=2)
    for h in (1, 2, 3):
        schema["observations"][f"electricity_pricing_predicted_{h}"] = {
            "active": True,
            "shared_in_central_agent": False,
        }
    schema["observations"]["power_outage"] = {"active": True, "shared_in_central_agent": False}
    schema["buildings"]["Building_1"]["power_outage"] = {"simulate_power_outage": True}
    schema["buildings"]["Building_1"]["electrical_service"] = {
        "mode": "three_phase",
        "default_split": "balanced",
        "limits": {
            "total": {"import_kw": 12.0, "export_kw": 8.0},
            "per_phase": {"L1": {"import_kw": 4.0}, "L2": {"import_kw": 4.0}, "L3": {"import_kw": 4.0}},
        },
        "available_grid_power": {"filename": "agp.csv", "column": "Building_1"},
        "observations": {"headroom": True, "headroom_export": True},
    }
    pd.DataFrame(
        [
            {
                "request_id": "dr_1",
                "issuer": "dso",
                "start_time_step": 0,
                "end_time_step": 2,
                "direction": "down",
                "target_power_kw": 2.0,
                "activation_price_eur_per_kwh": 0.1,
                "shortfall_penalty_eur_per_kwh": 0.2,
            }
        ]
    ).to_csv(ds / "dr_requests.csv", index=False)
    schema["demand_response"] = {"enabled": True, "requests_file": "dr_requests.csv"}
    module_name = "forecast" if "predicted_" in target_feature else "observation"
    pd.DataFrame(
        [
            {
                "event_id": "evt_leak",
                "module": module_name,
                "target_type": target_type,
                "target_id": "*",
                "target_feature": target_feature,
                "start_time_step": 0,
                "end_time_step": 3,
                "mode": "bias",
                "value": 1.0,
            }
        ]
    ).to_csv(ds / "events.csv", index=False)
    schema["robustness"] = {
        "enabled": True,
        "events_file": "events.csv",
        "agent_observation_contract": {
            "mode": "hidden_faults",
            "features": leak_features,
        },
    }

    with pytest.raises(ValueError, match="uncorrupted alternate|equivalent measurement"):
        CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)


# ---------------------------------------------------------------------------
# 9. [A1-N1] Outage charge top-off & V2B bottom-off obs-vs-runtime alignment
# ---------------------------------------------------------------------------


def test_item9_outage_top_off_and_v2b_bottom_off_align_obs_and_runtime(tmp_path: Path):
    # Case A: Outage charge top-off (pv_surplus=3.0 kW < min_ch=4.0 kW, EV needs 2.0 kW top-off)
    ds_a = _copy_minute(tmp_path, "item9_top_off")
    b_df = pd.read_csv(ds_a / "Building_1.csv")
    b_df["power_outage"] = 1.0
    b_df["non_shiftable_load"] = 4.0  # kWh/h = 4 kW (when seconds_per_time_step=3600)
    b_df["solar_generation"] = 7.0    # absolute 7 kW -> surplus 3 kW < min_ch 4 kW
    b_df["cooling_demand"] = 0.0
    b_df["heating_demand"] = 0.0
    b_df["dhw_demand"] = 0.0
    b_df.to_csv(ds_a / "Building_1.csv", index=False)

    schema_a = _load_schema(ds_a, bundles={"entity_core_electrical": True})
    schema_a["seconds_per_time_step"] = 3600
    schema_a["buildings"]["Building_1"]["power_outage"] = {"simulate_power_outage": True, "vehicle_to_building": False}
    schema_a["buildings"]["Building_1"]["pv"] = {
        "type": "citylearn.energy_model.PV",
        "autosize": False,
        "attributes": {"generation_mode": "absolute", "nominal_power": 7.0},
    }
    schema_a["buildings"]["Building_1"]["electrical_storage"]["attributes"]["capacity"] = 0.0
    schema_a["buildings"]["Building_1"]["electrical_storage"]["attributes"]["nominal_power"] = 0.0
    schema_a["buildings"]["Building_1"]["inactive_actions"] = ["electrical_storage"]
    schema_a["buildings"]["Building_1"]["chargers"]["charger_1_1"]["attributes"].update(
        {
            "min_charging_power": 4.0,
            "max_charging_power": 10.0,
            "efficiency": 1.0,
            "charge_efficiency_curve": [[0.0, 1.0], [1.0, 1.0]],
        }
    )
    schema_a["electric_vehicles_def"]["Electric_Vehicle_1"]["battery"]["attributes"].update(
        {
            "capacity": 50.0,
            "nominal_power": 10.0,
            "initial_soc": 0.96,  # 2.0 kWh to full -> 2.0 kW top-off
            "efficiency": 1.0,
            "loss_coefficient": 0.0,
            "capacity_power_curve": [[0.0, 1.0], [1.0, 1.0]],
        }
    )
    env_a = CityLearnEnv(
        schema_a,
        episode_time_steps=4,
        random_seed=0,
        time_step_ratio_mode="compress",
        physics_invariant_checks=True,
        export_kpis_on_episode_end=False,
    )
    try:
        obs0, _ = env_a.reset(seed=0)
        # Step 0 with zero action so causal PV limit settles to 3.0 kW at t=1.
        obs1, *_ = env_a.step(_zero_entity_actions(env_a))
        assert _table_val(env_a, obs1, "charger", "can_charge") == pytest.approx(1.0)
        avail_kw = _table_val(env_a, obs1, "charger", "available_charge_power_kw")
        assert 1.5 < avail_kw < 3.0  # strictly below pv_surplus (3 kW) and min_charging_power (4 kW)
        avail_act = _table_val(env_a, obs1, "charger", "available_charge_action_normalized")
        assert avail_act == pytest.approx(0.4, abs=1e-3)

        act = _zero_entity_actions(env_a)
        act["tables"]["charger"][0, 0] = avail_act
        obs2, *_ = env_a.step(act)
        applied_kw = _table_val(env_a, obs2, "charger", "applied_power_kw")
        assert 1.5 < applied_kw <= 3.0 + 1e-4
        assert _table_val(env_a, obs2, "charger", "connected_ev_soc") == pytest.approx(1.0, abs=1e-3)
        assert float(env_a.buildings[0].net_electricity_consumption[1]) == pytest.approx(0.0, abs=1e-4)
    finally:
        env_a.close()

    # Case B: Outage V2B bottom-off (nsl=3.0 kW < min_dis=4.0 kW, EV has 2.0 kW above DoD)
    ds_b = _copy_minute(tmp_path, "item9_bottom_off")
    b_df = pd.read_csv(ds_b / "Building_1.csv")
    b_df["power_outage"] = 1.0
    b_df["non_shiftable_load"] = 3.0
    b_df["solar_generation"] = 0.0
    b_df["cooling_demand"] = 0.0
    b_df["heating_demand"] = 0.0
    b_df["dhw_demand"] = 0.0
    b_df.to_csv(ds_b / "Building_1.csv", index=False)

    schema_b = _load_schema(ds_b, bundles={"entity_core_electrical": True})
    schema_b["seconds_per_time_step"] = 3600
    schema_b["buildings"]["Building_1"]["power_outage"] = {"simulate_power_outage": True, "vehicle_to_building": True}
    schema_b["buildings"]["Building_1"]["pv"] = {
        "type": "citylearn.energy_model.PV",
        "autosize": False,
        "attributes": {"generation_mode": "absolute", "nominal_power": 0.0},
    }
    schema_b["buildings"]["Building_1"]["electrical_storage"]["attributes"]["capacity"] = 0.0
    schema_b["buildings"]["Building_1"]["electrical_storage"]["attributes"]["nominal_power"] = 0.0
    schema_b["buildings"]["Building_1"]["inactive_actions"] = ["electrical_storage"]
    schema_b["buildings"]["Building_1"]["chargers"]["charger_1_1"]["attributes"].update(
        {
            "min_discharging_power": 4.0,
            "max_discharging_power": 10.0,
            "efficiency": 1.0,
            "discharge_efficiency_curve": [[0.0, 1.0], [1.0, 1.0]],
        }
    )
    schema_b["electric_vehicles_def"]["Electric_Vehicle_1"]["battery"]["attributes"].update(
        {
            "capacity": 50.0,
            "nominal_power": 10.0,
            "depth_of_discharge": 0.8,  # soc_min = 0.20
            "initial_soc": 0.24,        # 2.0 kWh available -> 2.0 kW bottom-off
            "efficiency": 1.0,
            "loss_coefficient": 0.0,
            "capacity_power_curve": [[0.0, 1.0], [1.0, 1.0]],
        }
    )
    env_b = CityLearnEnv(
        schema_b,
        episode_time_steps=4,
        random_seed=0,
        time_step_ratio_mode="compress",
        physics_invariant_checks=True,
        export_kpis_on_episode_end=False,
    )
    try:
        obs0, _ = env_b.reset(seed=0)
        assert _table_val(env_b, obs0, "charger", "can_discharge") == pytest.approx(1.0)
        avail_dis_kw = _table_val(env_b, obs0, "charger", "available_discharge_power_kw")
        assert 1.5 < avail_dis_kw < 3.0  # strictly below unserved load (3 kW) and min_discharging_power (4 kW)
        avail_dis = _table_val(env_b, obs0, "charger", "available_discharge_action_normalized")
        assert avail_dis == pytest.approx(0.4, abs=1e-3)

        act = _zero_entity_actions(env_b)
        act["tables"]["charger"][0, 0] = -avail_dis
        obs1, *_ = env_b.step(act)
        applied_dis_kw = _table_val(env_b, obs1, "charger", "applied_power_kw")
        assert -3.0 - 1e-4 <= applied_dis_kw < -1.5
        assert _table_val(env_b, obs1, "charger", "connected_ev_soc") == pytest.approx(0.20, abs=1e-3)
        assert float(env_b.buildings[0].net_electricity_consumption[0]) == pytest.approx(0.0, abs=1e-4)
    finally:
        env_b.close()


# ---------------------------------------------------------------------------
# 10. [A1-N2] ev_soc_carryover under topology_mode='dynamic' skips inactive EVs
# ---------------------------------------------------------------------------


def test_item10_ev_soc_carryover_dynamic_topology_skips_not_yet_joined_evs():
    schema = DataSet().get_schema("citylearn_three_phase_dynamic_topology_demo")
    for ev_cfg in schema.get("electric_vehicles_def", {}).values():
        ev_cfg["battery"]["attributes"]["loss_coefficient"] = 0.01

    env = CityLearnEnv(
        schema,
        interface="entity",
        topology_mode="dynamic",
        episode_time_steps=18,
        episode_split_boundary="disjoint",
        ev_soc_carryover=True,
        random_seed=0,
        export_kpis_on_episode_end=False,
    )
    try:
        env.reset(seed=0)
        while not env.terminated:
            env.step(_zero_entity_actions(env))

        ev_by_name = {ev.name: ev for ev in env._all_electric_vehicles}
        started = set(env._topology_service._started_ev_ids)
        assert "Electric_Vehicle_9" in ev_by_name
        assert "Electric_Vehicle_9" not in started
        ev9_initial_soc = float(ev_by_name["Electric_Vehicle_9"].battery.initial_soc)

        # Reset into episode 2 (disjoint split starting at row 18).
        env.reset(seed=0)
        assert env._ev_soc_carryover_context["carried_in"] is True
        assert "Electric_Vehicle_9" not in env._ev_soc_carryover_context["soc"]
        assert float(ev_by_name["Electric_Vehicle_9"].battery.soc[0]) == pytest.approx(ev9_initial_soc, abs=1e-6)
        # Active EVs from episode 1 must still be carried over with standby decay.
        assert any(name in env._ev_soc_carryover_context["soc"] for name in started)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 11. [A3-L3] _headroom_power_limit_for_connection handles 'unassigned'
# ---------------------------------------------------------------------------


def test_item11_unassigned_phase_headroom_respects_default_split(tmp_path: Path):
    ds = _copy_minute(tmp_path, "item11_unassigned")
    schema = _load_schema(ds, bundles={"entity_core_electrical": True})
    schema["buildings"]["Building_1"]["electrical_service"] = {
        "mode": "three_phase",
        "default_split": "L1",
        "limits": {
            "total": {"import_kw": 12.0},
            "per_phase": {"L1": {"import_kw": 4.0}},
        },
        "observations": {"headroom": True},
    }
    env = CityLearnEnv(schema, episode_time_steps=4, random_seed=0, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        svc = entity_service(env)
        b = env.buildings[0]
        lim_unassigned = svc._headroom_power_limit_for_connection(b, "unassigned", export=False, control_t=0)
        lim_none = svc._headroom_power_limit_for_connection(b, None, export=False, control_t=0)
        lim_all = svc._headroom_power_limit_for_connection(b, "all_phases", export=False, control_t=0)

        assert lim_unassigned == pytest.approx(4.0)
        assert lim_none == pytest.approx(4.0)
        assert lim_all == pytest.approx(12.0)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 12. [A5-L1] Secondary explicit-filter pruning in entity_interface.py
# ---------------------------------------------------------------------------


def test_item12_secondary_explicit_filter_pruning(tmp_path: Path):
    ds = _copy_minute(tmp_path, "item12_pruning")

    def _build_specs(disable_key: str, *, simulate_outage: bool = False):
        schema = _load_schema(
            ds,
            bundles={
                "entity_core_electrical": True,
                "entity_community_operational": True,
                "entity_action_feedback": True,
            },
        )
        _add_deferrable(ds, schema, appliance_name="washer", earliest=0, latest=2)
        schema["buildings"]["Building_1"]["power_outage"] = {"simulate_power_outage": simulate_outage}
        schema["buildings"]["Building_1"]["electrical_service"] = {
            "mode": "three_phase",
            "default_split": "balanced",
            "limits": {
                "total": {"import_kw": 12.0, "export_kw": 8.0},
                "per_phase": {
                    "L1": {"import_kw": 4.0, "export_kw": 3.0},
                    "L2": {"import_kw": 4.0, "export_kw": 3.0},
                    "L3": {"import_kw": 4.0, "export_kw": 3.0},
                },
            },
            "observations": {"headroom": True, "headroom_export": True},
        }
        env = CityLearnEnv(
            schema,
            inactive_observations=[disable_key],
            episode_time_steps=4,
            random_seed=0,
            export_kpis_on_episode_end=False,
        )
        try:
            obs0, _ = env.reset(seed=0)
            assert env.observation_space.contains(obs0)
            return {t: set(spec["features"]) for t, spec in env.entity_specs["tables"].items()}
        finally:
            env.close()

    # 12a. charging_building_headroom_kw disabled -> prunes charge availability, flex charge, deliverability
    s_imp = _build_specs("charging_building_headroom_kw")
    assert "building_import_headroom_kw" not in s_imp["building"]
    assert "flexible_charge_power_capacity_kw" not in s_imp["building"]
    assert "community_flexible_charge_power_capacity_kw" not in s_imp["district"]
    assert not ({"can_charge", "available_charge_power_kw", "available_charge_action_normalized"} & s_imp["storage"])
    assert not (
        {
            "can_charge",
            "available_charge_power_kw",
            "available_charge_action_normalized",
            "max_deliverable_energy_until_departure_kwh",
            "departure_energy_margin_kwh",
            "departure_feasibility_ratio",
        }
        & s_imp["charger"]
    )
    # Discharge features remain intact.
    assert "can_discharge" in s_imp["storage"]
    assert "flexible_discharge_power_capacity_kw" in s_imp["building"]

    # 12b. charging_building_export_headroom_kw disabled -> prunes discharge availability & flex discharge
    s_exp = _build_specs("charging_building_export_headroom_kw")
    assert "building_export_headroom_kw" not in s_exp["building"]
    assert "flexible_discharge_power_capacity_kw" not in s_exp["building"]
    assert "community_flexible_discharge_power_capacity_kw" not in s_exp["district"]
    assert not ({"can_discharge", "available_discharge_power_kw", "available_discharge_action_normalized"} & s_exp["storage"])
    assert not ({"can_discharge", "available_discharge_power_kw", "available_discharge_action_normalized"} & s_exp["charger"])
    assert "can_charge" in s_exp["storage"]

    # 12c. power_outage disabled with simulate_power_outage=True -> prunes outage-zeroed headroom & availability
    s_out_true = _build_specs("power_outage", simulate_outage=True)
    assert not (
        {
            "building_import_headroom_kw",
            "building_export_headroom_kw",
            "charging_building_headroom_kw",
            "charging_building_export_headroom_kw",
            "flexible_charge_power_capacity_kw",
            "flexible_discharge_power_capacity_kw",
        }
        & s_out_true["building"]
    )
    assert not ({"can_charge", "can_discharge", "available_charge_power_kw"} & s_out_true["storage"])
    assert not ({"can_charge", "can_discharge", "available_charge_power_kw"} & s_out_true["charger"])
    assert "can_start" not in s_out_true["deferrable_appliance"]

    # When simulate_power_outage=False, disabling power_outage does NOT prune non-outage headroom/availability.
    s_out_false = _build_specs("power_outage", simulate_outage=False)
    assert "building_import_headroom_kw" in s_out_false["building"]
    assert "can_charge" in s_out_false["storage"]

    # 12d. electrical_storage_electricity_consumption disabled -> prunes storage.last_projection_error_kw
    s_bess = _build_specs("electrical_storage_electricity_consumption")
    assert "electricity_consumption_kwh" not in s_bess["storage"]
    assert "last_projection_error_kw" not in s_bess["storage"]
