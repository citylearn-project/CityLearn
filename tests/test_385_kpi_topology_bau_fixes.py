# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Regression tests for CityLearn 3.8.5 KPI, dynamic topology, BAU sidecar and seeding fixes.

Covers issues #512, #513, #514, #515 and #522.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gymnasium")

from citylearn.agents.baseline import BusinessAsUsualAgent, RBCBasicPolicy
from citylearn.citylearn import CityLearnEnv
from citylearn.internal import kpi_equipment
from citylearn.internal.evaluation_window import (
    _step_start_seconds_array,
    compute_evaluation_window_control_records,
)
from citylearn.reward_function import MultiBuildingRewardFunction
from private_access import kpi_service, member_pool

ROOT = Path(__file__).resolve().parents[1]
MINUTE_EV_DATASET = Path(__file__).resolve().parent / "data" / "minute_ev_demo"
DYNAMIC_DEMO_SCHEMA = ROOT / "data" / "datasets" / "citylearn_three_phase_dynamic_topology_demo" / "schema.json"
HVAC_DATASET = ROOT / "data" / "datasets" / "citylearn_challenge_2023_phase_1"


def _kpi_value(df: pd.DataFrame, cost_function: str, *, level: str = "building", name: str = "Building_1"):
    rows = df[(df["level"] == level) & (df["name"] == name) & (df["cost_function"] == cost_function)]
    assert len(rows) == 1, f"Expected 1 row for {(level, name, cost_function)}, got {len(rows)}"
    return rows.iloc[0]["value"]


def _zero_flat_actions(env: CityLearnEnv):
    return [np.zeros(space.shape, dtype="float32") for space in env.flat_action_space]


def _zero_entity_actions(env: CityLearnEnv):
    return {
        "tables": {
            name: np.zeros(space.shape, dtype="float32")
            for name, space in env.action_space["tables"].items()
            if name in {"building", "charger", "deferrable_appliance"}
        }
    }


def _copy_minute_ev_dataset(tmp_path: Path, name: str) -> tuple[Path, dict]:
    dataset_dir = tmp_path / name
    shutil.copytree(MINUTE_EV_DATASET, dataset_dir)
    schema = json.loads((dataset_dir / "schema.json").read_text(encoding="utf-8"))
    schema["root_directory"] = str(dataset_dir)
    return dataset_dir, schema


# ---------------------------------------------------------------------------
# #512: Mid-episode and truncated evaluation bugs
# ---------------------------------------------------------------------------


def test_issue_512_ev_metrics_after_reset_and_mid_episode_ignore_unexecuted_step(tmp_path: Path):
    dataset_dir, schema = _copy_minute_ev_dataset(tmp_path, "ev_mid_episode")
    charger_csv = dataset_dir / "charger_1_1.csv"
    df = pd.read_csv(charger_csv)
    # Connect EV_1 only on step 1 (departs after step 1), with an easily feasible target if step 1 runs.
    df["electric_vehicle_charger_state"] = 0
    df["electric_vehicle_id"] = ""
    df["electric_vehicle_departure_time"] = -1
    df["electric_vehicle_required_soc_departure"] = -0.1
    df["electric_vehicle_estimated_soc_arrival"] = -0.1
    df.loc[1, "electric_vehicle_charger_state"] = 1
    df.loc[1, "electric_vehicle_id"] = "Electric_Vehicle_1"
    df.loc[1, "electric_vehicle_departure_time"] = 1
    df.loc[1, "electric_vehicle_required_soc_departure"] = 0.28
    df.loc[1, "electric_vehicle_estimated_soc_arrival"] = 0.25
    df.to_csv(charger_csv, index=False)

    env = CityLearnEnv(schema, central_agent=False, episode_time_steps=5, random_seed=0)
    try:
        env.reset(seed=0)

        # Immediately after reset(): zero executed steps -> empty EV metrics.
        kpis_reset = env.evaluate_v2(include_business_as_usual=False)
        assert _kpi_value(kpis_reset, "building_ev_events_departure_count") == 0.0
        assert _kpi_value(kpis_reset, "building_ev_departure_audit_departures_count") == 0.0
        assert pd.isna(_kpi_value(kpis_reset, "building_ev_performance_departure_success_ratio"))

        # Execute step 0 only: env.time_step becomes 1 and EV_1 is plugged in at step 1,
        # BEFORE any action executes at step 1. Mid-episode evaluation must not score step 1.
        env.step(_zero_flat_actions(env))
        assert env.time_step == 1
        kpis_mid = env.evaluate_v2(include_business_as_usual=False)
        assert _kpi_value(kpis_mid, "building_ev_events_departure_count") == 0.0
        assert _kpi_value(kpis_mid, "building_ev_departure_audit_departures_count") == 0.0
        assert pd.isna(_kpi_value(kpis_mid, "building_ev_performance_departure_success_feasible_ratio"))

        # Now execute step 1 with full charging and finish the episode: the departure is scored and met.
        full_charge = [np.ones(space.shape, dtype="float32") for space in env.flat_action_space]
        env.step(full_charge)
        while not env.terminated:
            env.step(_zero_flat_actions(env))

        kpis_end = env.evaluate_v2(include_business_as_usual=False)
        assert _kpi_value(kpis_end, "building_ev_events_departure_count") == 1.0
        assert _kpi_value(kpis_end, "building_ev_departure_audit_departures_count") == 1.0
        assert _kpi_value(kpis_end, "building_ev_performance_departure_success_ratio") == pytest.approx(1.0)
    finally:
        env.close()


def test_issue_512_deferrable_service_summary_is_read_only_mid_episode_and_handles_terminal(tmp_path: Path):
    dataset_dir, schema = _copy_minute_ev_dataset(tmp_path, "deferrable_mid_episode")
    pd.DataFrame(
        [{"profile_id": "p2", "duration_steps": 2, "total_energy_kwh": 0.3, "load_profile": "[0.1,0.2]"}]
    ).to_csv(dataset_dir / "washer_profiles.csv", index=False)
    pd.DataFrame(
        [
            {
                "cycle_id": "cycle_1",
                "profile_id": "p2",
                "earliest_start_time_step": 0,
                "latest_start_time_step": 0,
                "deadline_time_step": 1,
                "priority": 1.0,
                "must_run": True,
            }
        ]
    ).to_csv(dataset_dir / "washer_schedule.csv", index=False)

    # Put a power outage on step 1 so we verify live interruption still works after mid-episode evaluation.
    b1_csv = dataset_dir / "Building_1.csv"
    b1_df = pd.read_csv(b1_csv)
    b1_df["power_outage"] = 0
    b1_df.loc[1, "power_outage"] = 1
    b1_df["solar_generation"] = 0.0
    b1_df.to_csv(b1_csv, index=False)

    schema["actions"]["deferrable_appliance"] = {"active": True}
    schema["buildings"]["Building_1"]["electrical_storage"]["attributes"]["initial_soc"] = 0.0
    schema["buildings"]["Building_1"]["electrical_storage"]["attributes"]["depth_of_discharge"] = 0.0
    schema["buildings"]["Building_1"]["deferrable_appliances"] = {
        "washer_1": {
            "type": "citylearn.energy_model.DeferrableAppliance",
            "cycle_profiles_file": "washer_profiles.csv",
            "flexibility_schedule_file": "washer_schedule.csv",
        }
    }
    env = CityLearnEnv(
        schema,
        central_agent=False,
        episode_time_steps=5,
        simulate_power_outage=True,
        random_seed=0,
    )
    try:
        env.reset(seed=0)
        building = env.buildings[0]
        appliance = building.deferrable_appliances[0]
        def_idx = building.active_actions.index("deferrable_appliance_washer_1")

        # Start the 2-step cycle on step 0 (occupies steps 0 and 1).
        actions = _zero_flat_actions(env)
        actions[0][def_idx] = 1.0
        env.step(actions)
        assert env.time_step == 1
        assert appliance.cycle_state["cycle_1"] == "running"

        # Mid-episode evaluation at step 1 (before step 1 executes) must be read-only
        # and must not mark cycle_1 completed prematurely.
        kpis_mid = env.evaluate_v2(include_business_as_usual=False)
        assert appliance.cycle_state["cycle_1"] == "running"
        assert appliance.observations()["running"] == 1.0
        assert appliance.service_summary()["completed_cycles"] == 0.0
        assert _kpi_value(kpis_mid, "building_deferrable_appliance_service_completed_cycles_count") == 0.0

        # Step 1 has an outage with zero PV/BESS: the still-running cycle must be interrupted as missed.
        env.step(_zero_flat_actions(env))
        assert appliance.cycle_state["cycle_1"] == "missed"
        assert appliance.service_summary()["completed_cycles"] == 0.0
        assert appliance.service_summary()["missed_cycles"] == 1.0
    finally:
        env.close()

    # Terminal transition: a 2-step cycle occupying steps 0 and 1 in a 3-step episode (last action step = 1)
    # must still report completed_cycles == 1.0 in service_summary() without mutating cycle_state.
    b1_df["power_outage"] = 0
    b1_df.to_csv(b1_csv, index=False)
    env_term = CityLearnEnv(schema, central_agent=False, episode_time_steps=3, random_seed=0)
    try:
        env_term.reset(seed=0)
        building = env_term.buildings[0]
        appliance = building.deferrable_appliances[0]
        def_idx = building.active_actions.index("deferrable_appliance_washer_1")
        actions = _zero_flat_actions(env_term)
        actions[0][def_idx] = 1.0
        env_term.step(actions)
        env_term.step(_zero_flat_actions(env_term))
        assert env_term.terminated
        state_before = dict(appliance.cycle_state)
        summary = appliance.service_summary()
        assert summary["completed_cycles"] == 1.0
        assert appliance.cycle_state == state_before
    finally:
        env_term.close()


# ---------------------------------------------------------------------------
# #513: Dynamic topology BAU baseline bugs (remove last EV charger, HVAC mode)
# ---------------------------------------------------------------------------


def test_issue_513_remove_last_ev_charger_preserves_pre_removal_bau_ev_charging(tmp_path: Path):
    _, schema = _copy_minute_ev_dataset(tmp_path, "remove_last_charger")
    schema["interface"] = "entity"
    schema["topology_mode"] = "dynamic"
    schema["topology_events"] = [
        {
            "event_id": "remove_only_charger",
            "time_step": 4,
            "operation": "remove_asset",
            "target_member_id": "Building_1",
            "target_asset_type": "charger",
            "target_asset_id": "charger_1_1",
        }
    ]
    env = CityLearnEnv(schema, interface="entity", topology_mode="dynamic", episode_time_steps=8, random_seed=0)
    try:
        obs, _ = env.reset(seed=0)
        agent = BusinessAsUsualAgent(env)
        while not env.terminated:
            actions = agent.predict(obs, deterministic=True)
            obs, *_ = env.step(actions)

        building = env.buildings[0]
        assert building.electric_vehicle_chargers == []
        pre_removal_ev = np.asarray(building.chargers_electricity_consumption[:4], dtype=float)
        assert float(np.sum(pre_removal_ev)) > 0.0

        # Since the controller IS BAU, net_without_storage + electrical_storage == net (BAU EV charging kept).
        expected_without_storage = (
            np.asarray(building.net_electricity_consumption, dtype=float)
            - np.asarray(building.electrical_storage_electricity_consumption, dtype=float)
        )
        actual_without_storage = np.asarray(building.net_electricity_consumption_without_storage, dtype=float)
        np.testing.assert_allclose(actual_without_storage[:4], expected_without_storage[:4], atol=1e-6)
    finally:
        env.close()


def test_issue_513_hvac_mode_detects_removed_and_future_dynamic_topology_hvac_members(tmp_path: Path):
    source_schema = json.loads((HVAC_DATASET / "schema.json").read_text(encoding="utf-8"))
    building_names = [n for n, cfg in source_schema["buildings"].items() if cfg.get("include", True)][:2]
    assert len(building_names) == 2
    b_plain, b_hvac = building_names

    def _make_hvac_dynamic_schema(events, *, hvac_initially_included: bool):
        schema = json.loads(json.dumps(source_schema))
        schema["root_directory"] = str(HVAC_DATASET)
        schema["interface"] = "entity"
        schema["topology_mode"] = "dynamic"
        schema["buildings"] = {
            b_plain: json.loads(json.dumps(source_schema["buildings"][b_plain])),
            b_hvac: json.loads(json.dumps(source_schema["buildings"][b_hvac])),
        }
        # Strip HVAC action from b_plain so ONLY b_hvac has HVAC actions.
        schema["buildings"][b_plain]["type"] = "citylearn.building.Building"
        schema["buildings"][b_plain].pop("dynamics", None)
        schema["buildings"][b_plain]["inactive_actions"] = ["cooling_device", "heating_device", "cooling_or_heating_device"]
        schema["buildings"][b_plain]["include"] = True
        schema["buildings"][b_hvac]["include"] = hvac_initially_included
        schema["topology_events"] = events
        return schema

    # Case 1: HVAC member starts active and is removed before evaluation.
    schema_removed = _make_hvac_dynamic_schema(
        [{"event_id": "rm_hvac", "time_step": 2, "operation": "remove_member", "target_member_id": b_hvac}],
        hvac_initially_included=True,
    )
    env_removed = CityLearnEnv(
        schema_removed,
        interface="entity",
        topology_mode="dynamic",
        simulation_start_time_step=200,
        simulation_end_time_step=206,
        episode_time_steps=6,
        random_seed=0,
    )
    try:
        env_removed.reset(seed=0)
        while not env_removed.terminated:
            env_removed.step(_zero_entity_actions(env_removed))
        assert [b.name for b in env_removed.buildings] == [b_plain]
        assert BusinessAsUsualAgent.hvac_mode_for(env_removed) == "dataset_demand"
        assert RBCBasicPolicy(env_removed)._env_has_hvac_actions() is True
    finally:
        env_removed.close()

    # Case 2: HVAC member is inactive at t=0 and joins via add_member at t=2.
    schema_future = _make_hvac_dynamic_schema(
        [{"event_id": "add_hvac", "time_step": 202, "operation": "add_member", "target_member_id": b_hvac}],
        hvac_initially_included=False,
    )
    env_future = CityLearnEnv(
        schema_future,
        interface="entity",
        topology_mode="dynamic",
        simulation_start_time_step=200,
        simulation_end_time_step=206,
        episode_time_steps=6,
        random_seed=0,
    )
    try:
        env_future.reset(seed=0)
        assert [b.name for b in env_future.buildings] == [b_plain]
        assert BusinessAsUsualAgent.hvac_mode_for(env_future) == "dataset_demand"
        bau = BusinessAsUsualAgent(env_future)
        assert bau.hvac == "dataset_demand"
        assert RBCBasicPolicy(env_future)._env_has_hvac_actions() is True
    finally:
        env_future.close()


# ---------------------------------------------------------------------------
# #514: KPI masking and consistency gaps
# ---------------------------------------------------------------------------


def test_issue_514_export_ratio_matches_masked_export_totals_on_rejoin_and_truncation(tmp_path: Path):
    dataset_dir, schema = _copy_minute_ev_dataset(tmp_path, "export_ratio_masking")
    b1_csv = dataset_dir / "Building_1.csv"
    b1_df = pd.read_csv(b1_csv)
    # Strong solar so every step exports when active.
    b1_df["solar_generation"] = 5000.0
    b1_df["non_shiftable_load"] = 0.1
    b1_df.to_csv(b1_csv, index=False)

    schema["buildings"]["Building_1"]["pv"] = {
        "type": "citylearn.energy_model.PV",
        "autosize": False,
        "attributes": {"nominal_power": 5.0},
    }
    schema["buildings"]["Building_2"] = json.loads(json.dumps(schema["buildings"]["Building_1"]))
    schema["buildings"]["Building_2"]["chargers"] = {}
    schema["interface"] = "entity"
    schema["topology_mode"] = "dynamic"
    schema["topology_events"] = [
        {"event_id": "rm_b1", "time_step": 2, "operation": "remove_member", "target_member_id": "Building_1"},
        {"event_id": "rejoin_b1", "time_step": 5, "operation": "add_member", "target_member_id": "Building_1"},
    ]
    env = CityLearnEnv(schema, interface="entity", topology_mode="dynamic", episode_time_steps=8, random_seed=0)
    try:
        env.reset(seed=0)
        for _ in range(6):
            env.step(_zero_entity_actions(env))

        # Inject a nonzero export value at an absent step (step 3) on the raw series to prove
        # export_total ratio uses the masked _energy_values totals rather than raw net series.
        b1 = member_pool(env)["Building_1"]
        b1._Building__net_electricity_consumption[3] = -100.0
        # Also test mid-episode unexecuted step (step 6).
        b1._Building__net_electricity_consumption[6] = -50.0

        kpis = env.evaluate_v2(include_business_as_usual=False)
        for level, name, prefix in (
            ("building", "Building_1", "building"),
            ("district", "District", "district"),
        ):
            exp_c = _kpi_value(kpis, f"{prefix}_energy_grid_total_export_control_kwh", level=level, name=name)
            exp_b = _kpi_value(kpis, f"{prefix}_energy_grid_total_export_baseline_kwh", level=level, name=name)
            ratio = _kpi_value(kpis, f"{prefix}_energy_grid_ratio_to_baseline_export_total_ratio", level=level, name=name)
            expected = exp_c / exp_b if exp_b > 0 else np.nan
            assert ratio == pytest.approx(expected)
    finally:
        env.close()


def test_issue_514_phase_imbalance_excludes_unexecuted_steps_and_dynamic_topology_gaps():
    schema = json.loads(DYNAMIC_DEMO_SCHEMA.read_text(encoding="utf-8"))
    schema["root_directory"] = str(DYNAMIC_DEMO_SCHEMA.parent)
    schema["interface"] = "entity"
    schema["topology_mode"] = "dynamic"
    # Pick an active three-phase building, remove at step 2, rejoin at step 5.
    target = next(
        name
        for name, cfg in schema["buildings"].items()
        if cfg.get("include", True) and (cfg.get("electrical_service") or {}).get("mode") == "three_phase"
    )
    schema["topology_events"] = [
        {"event_id": "rm", "time_step": 2, "operation": "remove_member", "target_member_id": target},
        {"event_id": "rejoin", "time_step": 5, "operation": "add_member", "target_member_id": target},
    ]
    env = CityLearnEnv(schema, interface="entity", topology_mode="dynamic", episode_time_steps=8, random_seed=0)
    try:
        env.reset(seed=0)
        building = member_pool(env)[target]
        service = kpi_service(env)

        # After reset() (0 executed steps): phase imbalance must be None with count 0.
        m0 = service._compute_phase_metrics(building)
        assert m0["phase_imbalance_ratio_average"] is None
        assert m0["_imbalance_count"] == 0.0

        # Step once (executed step 0 only): count must be 1, not 2.
        env.step(_zero_entity_actions(env))
        m1 = service._compute_phase_metrics(building)
        assert m1["_imbalance_count"] == 1.0

        # Finish episode (executed steps 0..6 = 7 steps; absent on steps 2, 3, 4 -> 4 active steps).
        while not env.terminated:
            env.step(_zero_entity_actions(env))
        # Seed distinct three-phase imbalance on active steps so zero-row dilution is obvious.
        building._charging_phase_power_history_kw["L1"][:7] = [3.0, 3.0, 0.0, 0.0, 0.0, 3.0, 3.0]
        building._charging_phase_power_history_kw["L2"][:7] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        building._charging_phase_power_history_kw["L3"][:7] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        kpis = env.evaluate_v2(include_business_as_usual=False)
        # On every active step: max=3, min=0, mean=1 -> ratio = 3.0.
        # Without masking absent steps 2..4, average would be 12/7 ~= 1.714 instead of 3.0.
        avg = _kpi_value(kpis, "building_electrical_service_phase_imbalance_phase_average_ratio", name=target)
        assert avg == pytest.approx(3.0)
    finally:
        env.close()


def test_issue_514_evaluation_window_masks_absent_dynamic_topology_intervals(tmp_path: Path):
    dataset_dir, schema = _copy_minute_ev_dataset(tmp_path, "eval_window_rejoin")
    b1_csv = dataset_dir / "Building_1.csv"
    b1_df = pd.read_csv(b1_csv)
    b1_df["hour"] = b1_df["hour"] + 1
    b1_df["solar_generation"] = 0.0
    b1_df["non_shiftable_load"] = 1.0  # 1 kWh per 15-min step -> 4.0 kW constant power
    b1_df.to_csv(b1_csv, index=False)

    schema["buildings"]["Building_1"]["chargers"] = {}
    schema["buildings"]["Building_2"] = json.loads(json.dumps(schema["buildings"]["Building_1"]))
    schema["buildings"]["Building_2"]["chargers"] = {}
    schema["interface"] = "entity"
    schema["topology_mode"] = "dynamic"
    schema["topology_events"] = [
        {"event_id": "rm_b1", "time_step": 2, "operation": "remove_member", "target_member_id": "Building_1"},
        {"event_id": "rejoin_b1", "time_step": 4, "operation": "add_member", "target_member_id": "Building_1"},
    ]
    schema["evaluation_window"] = {
        "enabled": True,
        "start": "00:00",
        "end": "23:00",
    }
    env = CityLearnEnv(schema, interface="entity", topology_mode="dynamic", episode_time_steps=7, random_seed=0)
    try:
        env.reset(seed=0)
        while not env.terminated:
            env.step(_zero_entity_actions(env))

        kpis = env.evaluate_v2(include_business_as_usual=False)
        # Active on steps [0, 1, 4, 5] at 1 kWh / 0.25 h = 4.0 kW; absent on [2, 3].
        # Average power over active window hours must be 4.0 kW (not 4 * 4 / 6 = 2.667 kW).
        avg_kw = _kpi_value(kpis, "building_energy_grid_window_average_power_control_kw", name="Building_1")
        assert avg_kw == pytest.approx(4.0, abs=1e-4)
    finally:
        env.close()


@pytest.mark.parametrize("end, repeated_hour, events", [
    (1024, None, None),
    (1024, 990, None),
    (1072, None, [("remove_member", "Building_1", 990), ("add_member", "Building_18", 1024)]),
], ids=["join", "join-after-the-repeated-hour", "gap-without-members"])
def test_district_evaluation_window_does_not_depend_on_the_building_order(tmp_path, end, repeated_hour, events):
    """The series of Building_18 repeat one row, with one hour, until it joins at 15:00."""
    data = pd.read_csv(DYNAMIC_DEMO_SCHEMA.parent / "Building_1.csv")

    if repeated_hour is not None:
        data.loc[:repeated_hour - 1, "hour"] = data["hour"] % 24 + 1

    data.to_csv(tmp_path / "Building_1.csv", index=False)
    kpis = []

    for order in (["Building_1", "Building_18"], ["Building_18", "Building_1"]):
        schema = json.loads(DYNAMIC_DEMO_SCHEMA.read_text(encoding="utf-8"))
        schema["root_directory"] = str(DYNAMIC_DEMO_SCHEMA.parent)
        schema["evaluation_window"] = {"enabled": True, "start": "16:00", "end": "19:00"}
        schema["buildings"]["Building_1"]["energy_simulation"] = str(tmp_path / "Building_1.csv")
        schema["buildings"] = {name: schema["buildings"][name] for name in order}

        if events is not None:
            schema["topology_events"] = [
                {"id": operation, "operation": operation, "target_member_id": member, "time_step": time_step}
                for operation, member, time_step in events
            ]

        env = CityLearnEnv(
            schema, simulation_start_time_step=976, simulation_end_time_step=end, episode_time_steps=end - 975,
            random_seed=0,
        )
        env.reset()

        while not env.terminated:
            env.step(_zero_entity_actions(env))

        table = env.evaluate_v2(include_business_as_usual=False)
        kpis.append([_kpi_value(table, cost_function, level="district", name="District") for cost_function in (
            "district_energy_grid_window_average_power_control_kw", "district_ev_window_net_exchange_control_kwh",
        )])

        if order[0] == "Building_1":
            # Hour 17 starts at 16:00. Steps without a member count with 0 kW.
            net = np.asarray(env.net_electricity_consumption[:env.time_step], dtype="float64")
            expected_kw = float(net[data["hour"].iloc[976:976 + net.size].isin([17, 18, 19])].mean())

        env.close()

    assert kpis[0][0] == pytest.approx(expected_kw, rel=1e-6)
    assert kpis[1] == pytest.approx(kpis[0], rel=1e-6)


def _clock_times(seconds):
    return [f"{int(s) // 3600:02d}:{int(s) % 3600 // 60:02d}:{int(s) % 60:02d}" for s in seconds]


@pytest.mark.parametrize("step_seconds, clock, steps, expected", [
    (900, {"hour": [16, 16, 17, 17, 17, 17]}, 5, ["15:30:00", "15:45:00", "16:00:00", "16:15:00", "16:30:00"]),
    (900, {"hour": [16, 17, 17]}, 1, ["15:45:00"]),
    (900, {"hour": [16, 16, 16, 16, 17]}, 5, ["15:00:00", "15:15:00", "15:30:00", "15:45:00", "16:00:00"]),
    (900, {"hour": [24, 0, 1, 1, 1, 1]}, 3, ["23:30:00", "23:45:00", "00:00:00"]),
    (900, {"hour": [16, 16, np.nan, 17]}, 2, ["15:00:00", "15:15:00"]),
    (900, {"hour": [2] * 8 + [3]}, 9, ["01:00:00", "01:15:00", "01:30:00", "01:45:00"] * 2 + ["02:00:00"]),
    (
        900, {"hour": [1] * 4 + [2] * 8 + [3]}, 13,
        [f"{hour:02d}:{minute:02d}:00" for hour in (0, 1, 1) for minute in (0, 15, 30, 45)] + ["02:00:00"],
    ),
    (900, {"hour": [16, 16, 17], "seconds": [0, 0, 0]}, 3, ["15:30:00", "15:45:00", "16:00:00"]),
    (420, {"hour": [1] * 9 + [2]}, 10, [f"00:{7 * step:02d}:00" for step in range(9)] + ["01:00:00"]),
    (900, {"hour": [16, 16, 17, 18], "mode": "compress"}, 4, ["15:00:00", "15:15:00", "16:00:00", "17:00:00"]),
    (15, {"hour": [16] * 6, "minutes": [30, 30, 31, 31, 31, 31]}, 3, ["15:30:30", "15:30:45", "15:31:00"]),
    (15, {"hour": [16] * 6, "minutes": [30, 30, 31]}, 3, ["15:30:30", "15:30:45", "15:31:00"]),
    (15, {"hour": [16] * 5, "minutes": [60, 60, 0, 0, 1]}, 3, ["15:00:00", "15:00:15", "15:00:30"]),
], ids=[
    "starts-at-15:30", "one-step", "starts-at-15:00", "hours-0-and-24", "missing-hour-after-the-episode",
    "starts-with-the-repeated-hour", "repeated-hour-in-autumn", "seconds-without-minutes",
    "steps-of-7-minutes", "compress", "minutes", "fewer-minutes-than-hours", "minutes-0-and-60",
])
def test_window_clock_counts_the_steps_of_an_hour_or_minute(step_seconds, clock, steps, expected):
    series = {name: np.asarray(values, dtype="float64") for name, values in clock.items() if name != "mode"}
    building = SimpleNamespace(energy_simulation=SimpleNamespace(**series))
    env = SimpleNamespace(seconds_per_time_step=step_seconds, time_step_ratio_mode=clock.get("mode", "reject"))
    actual = _step_start_seconds_array(env, {}, steps, reference_building=building)
    assert _clock_times(actual) == expected


@pytest.mark.parametrize("dataset, columns", [
    ("pt_rec_4", ["hour"]),
    ("citylearn_three_phase_electrical_service_demo_15s_parquet", ["hour", "minutes"]),
])
def test_window_clock_equals_the_exported_timestamps_without_the_finer_calendar_columns(dataset, columns):
    pytest.importorskip("pyarrow")
    schema_path = DYNAMIC_DEMO_SCHEMA.parents[1] / dataset / "schema.json"

    for start in (0, 1, 2, 7):
        env = CityLearnEnv(
            str(schema_path), simulation_start_time_step=start, simulation_end_time_step=start + 9, random_seed=0,
        )
        first = datetime.fromisoformat(env._get_iso_timestamp())
        expected = [(first + timedelta(seconds=env.seconds_per_time_step * step)).time() for step in range(8)]
        series = {column: getattr(env.buildings[0].energy_simulation, column) for column in columns}
        building = SimpleNamespace(energy_simulation=SimpleNamespace(**series))
        actual = _step_start_seconds_array(env, {}, 8, reference_building=building)
        assert [(datetime.min + timedelta(seconds=float(seconds))).time() for seconds in actual] == expected
        env.close()


def test_window_reads_the_hours_of_the_data_when_steps_are_compressed():
    """A step of 15 minutes reads one hour of the data, from its start. Building_18 joins at step 26, at 15:00."""
    schema = json.loads(DYNAMIC_DEMO_SCHEMA.read_text(encoding="utf-8"))
    schema["root_directory"] = str(DYNAMIC_DEMO_SCHEMA.parent)
    env = CityLearnEnv(
        schema, simulation_start_time_step=974, simulation_end_time_step=1072, seconds_per_time_step=900,
        time_step_ratio_mode="compress", evaluation_window={"enabled": True, "start": "15:00", "end": "15:15"},
        random_seed=0,
    )
    env.reset()

    while not env.terminated:
        env.step(_zero_entity_actions(env))

    building = member_pool(env)["Building_18"]
    hour_of_day = np.asarray(building.energy_simulation.hour[26:env.time_step]) - 1
    net = np.asarray(building.net_electricity_consumption[26:env.time_step], dtype="float64")
    assert hour_of_day[0] == 15
    actual = _kpi_value(
        env.evaluate_v2(include_business_as_usual=False), "building_energy_grid_window_average_power_control_kw",
        level="building", name="Building_18",
    )
    assert actual == pytest.approx(net[hour_of_day == 15].mean() / 0.25, rel=1e-6)
    env.close()


def _community_clocks(env, hours, members, expected):
    """Return the window clock of a community, which must be the same for both orders of the buildings.

    `members` holds for each building its first step, the step after its last one, and the first and the last row of its
    file, or `None` for all rows. The other rows repeat the first or the last row of the file. Hour 16 starts at 15:00.
    """
    steps = np.arange(len(expected.split()))
    items = []

    for start, end, rows in members.values():
        first, last = rows or (0, len(hours) - 1)
        # The episode starts at row 5 of the loaded data.
        simulation = SimpleNamespace(
            hour=np.asarray(hours)[np.clip(np.arange(len(hours)), first, last)], start_time_step=5,
            first_data_row=rows and first + 5, last_data_row=rows and last + 5,
        )
        items.append((SimpleNamespace(energy_simulation=simulation), (steps >= start) & (steps < end)))

    clocks = [_clock_times(_step_start_seconds_array(env, {}, steps.size, members=m)) for m in (items, items[::-1])]
    assert clocks[0] == clocks[1]
    return clocks[0]


@pytest.mark.parametrize("step_seconds, hours, members, expected", [
    (3600, [3, 4, 5, 6, 7], {"A": (2, 5, (2, 4))}, "02:00 03:00 04:00 05:00 06:00"),
    (3600, [5, 6, 7, 8, 9], {"A": (0, 3, (0, 2))}, "04:00 05:00 06:00 07:00 08:00"),
    (3600, [5, 6, 7, 8, 9], {"A": (0, 5, (0, 1))}, "04:00 05:00 06:00 07:00 08:00"),
    (3600, [5, 6, 7, 8, 9], {"A": (0, 5, (0, 1)), "B": (0, 5, None)}, "04:00 05:00 06:00 07:00 08:00"),
    (3600, [1, 3, 4], {"A": (1, 2, None)}, "00:00 02:00 03:00"),
    (3600, [2, 2, 3], {"A": (0, 1, (0, 0)), "B": (0, 2, None)}, "01:00 01:00 02:00"),
    (900, [16] * 3 + [17] * 4, {"A": (0, 7, None), "B": (2, 7, (2, 6))}, "15:15 15:30 15:45 16:00 16:15 16:30 16:45"),
    (900, [16] * 2 + [17] * 4, {"A": (0, 3, (0, 2)), "B": (3, 6, (3, 5))}, "15:30 15:45 16:00 16:15 16:30 16:45"),
    (900, [16] + [17] * 4 + [18], {"A": (0, 2, (0, 1)), "B": (3, 6, (3, 5))}, "15:45 16:00 16:15 16:30 16:45 17:00"),
    (900, [24] * 2 + [1] * 4 + [2], {"A": (3, 6, (3, 6))}, "23:30 23:45 00:00 00:15 00:30 00:45"),
    (900, [16] * 4, {"A": (0, 2, (0, 1)), "B": (2, 4, (2, 3))}, "15:00 15:15 15:30 15:45"),
    (900, [16] * 4, {"A": (0, 1, (0, 0)), "B": (2, 4, (2, 3))}, "15:00 15:15 15:30 15:45"),
    (900, [16] * 2 + [17] * 4, {"A": (0, 3, (0, 2)), "B": (4, 6, (4, 5))}, "15:30 15:45 16:00 16:15 16:30 16:45"),
    (
        900, [2] * 8 + [3], {"A": (0, 3, (0, 2)), "B": (3, 9, (3, 8))},
        "01:00 01:15 01:30 01:45 01:00 01:15 01:30 01:45 02:00",
    ),
], ids=[
    "file-starts-at-the-join", "file-ends-at-the-leave", "file-ends-before-the-leave",
    "file-ends-before-the-one-of-another-building", "joins-after-the-skipped-hour", "leaves-in-the-repeated-hour",
    "joins-within-the-first-hour", "joins-in-the-last-hour", "steps-without-a-building", "starts-on-the-day-before",
    "no-start-of-an-hour", "no-start-of-an-hour-and-a-gap", "joins-within-an-hour-after-a-gap",
    "joins-in-the-repeated-hour",
])
def test_community_window_clock_equals_the_complete_hours(step_seconds, hours, members, expected):
    env = SimpleNamespace(seconds_per_time_step=step_seconds, time_step_ratio_mode="reject")
    assert _community_clocks(env, hours, members, expected) == [f"{time}:00" for time in expected.split()]


@pytest.mark.parametrize("rows, expected", [
    (None, "16:00 17:00 18:00 19:00 20:00"), ((0, 0), "16:00 16:15 16:30 19:00 20:00"),
], ids=["a-file-covers-the-steps-without-a-building", "no-file-covers-them"])
def test_community_window_clock_reads_the_hours_of_the_data_when_steps_are_compressed(rows, expected):
    """A step of 15 minutes reads one hour of the data."""
    env = SimpleNamespace(seconds_per_time_step=900, time_step_ratio_mode="compress")
    members = {"A": (0, 1, rows), "B": (3, 5, (3, 4))}
    assert _community_clocks(env, [17, 18, 19, 20, 21], members, expected) == [f"{t}:00" for t in expected.split()]


@pytest.mark.parametrize("step_seconds, members, expected", [
    (3600, {"A": (0, 2, None, [5, 6, 6, 6]), "B": (2, 4, None, [7, 7, 7, 8])}, "04:00 05:00 06:00 07:00"),
    (900, {"A": (0, 4, None, [17] * 4), "B": (0, 2, (0, 1), [17] * 4, [0, 15, 15, 15])}, "16:00 16:15 16:30 16:45"),
    (900, {"A": (0, 2, (0, 1), [17] * 4), "B": (2, 4, (2, 3), [17] * 4, [30, 30, 30, 45])}, "16:00 16:15 16:30 16:45"),
    (3600, {"A": (0, 4, None, [1, 2, 2, 3]), "B": (0, 2, (0, 1), [1, 2, 2, 2], [0] * 4)}, "00:00 01:00 01:00 02:00"),
    (900, {"A": (0, 3, None, [17] * 3), "B": (1, 2, (1, 1), [17] * 3, [30] * 3)}, "16:15 16:30 16:45"),
    (900, {"A": (0, 2, None, [17] * 2), "B": (0, 1, None, [17] * 2, [30, 45])}, "16:30 16:45"),
    (900, {"A": (0, 2, None, [17] * 2), "B": (0, 2, None, [17] * 2, [30, 45])}, "16:30 16:45"),
    (30, {"A": (0, 2, None, [17] * 2), "B": (0, 2, None, [17] * 2, [45] * 2)}, "16:45:00 16:45:30"),
    (30, {"A": (0, 3, None, [17] * 3), "B": (1, 2, (1, 1), [17] * 3, [45] * 3)}, "16:44:30 16:45:00 16:45:30"),
    (420, {"A": (0, 3, None, [17, 17, 18]), "B": (0, 3, None, [17, 17, 18], [50, 57, 4])}, "16:50 16:57 17:04"),
], ids=[
    "repeated-rows-in-complete-files", "building-with-minutes-leaves", "building-with-minutes-joins",
    "hour-occurs-twice-after-the-minutes", "hours-without-their-start", "building-with-minutes-is-inactive",
    "two-active-buildings", "minutes-without-their-start", "minutes-for-one-step", "steps-of-seven-minutes",
])
def test_community_window_clock_reads_the_finest_time_and_then_the_active_building(step_seconds, members, expected):
    """Each building has its first step, the step after its last one, the rows of its file, its hours and minutes."""
    expected = [f"{time}:00"[:8] for time in expected.split()]
    index = np.arange(len(expected))
    env = SimpleNamespace(seconds_per_time_step=step_seconds, time_step_ratio_mode="reject")
    items = []

    for start, end, rows, *columns in members.values():
        first, last = rows or (None, None)
        series = dict(zip(("hour", "minutes"), columns), first_data_row=first, last_data_row=last)
        items.append((SimpleNamespace(energy_simulation=SimpleNamespace(**series)), (index >= start) & (index < end)))

    for order in (items, items[::-1]):
        assert _clock_times(_step_start_seconds_array(env, {}, len(expected), members=order)) == expected


@pytest.mark.parametrize("order, topology_events, has_one_clock", [
    (("Building_3", "Building_1", "Building_2"), [], False),
    (("Building_3", "Building_1", "Building_2"), [{
        "id": "remove", "operation": "remove_asset", "target_member_id": "Building_1", "target_asset_type": "pv",
        "target_asset_id": "pv", "time_step": 1010,
    }], False),
    (("Building_3", "Building_1", "Building_2"), [
        {"id": "leave", "operation": "remove_member", "target_member_id": "Building_3", "time_step": 500},
    ], False),
    (("Building_1", "Building_2", "Building_3"), [
        {"id": "leave", "operation": "remove_member", "target_member_id": "Building_3", "time_step": 1010},
    ], True),
], ids=["no-event", "asset-event", "left-before-the-simulation", "leaves-in-the-episode"])
def test_window_rows_share_one_clock_only_if_a_member_changes(
    tmp_path, order, topology_events, has_one_clock,
):
    """The clocks of Building_2 and Building_3 are one hour ahead, as they can be without dynamic topology."""
    schema = json.loads(DYNAMIC_DEMO_SCHEMA.read_text(encoding="utf-8"))
    schema["root_directory"] = str(DYNAMIC_DEMO_SCHEMA.parent)
    schema["buildings"] = {name: schema["buildings"][name] for name in order}
    schema["topology_events"] = topology_events

    for name in ("Building_2", "Building_3"):
        data = pd.read_csv(DYNAMIC_DEMO_SCHEMA.parent / f"{name}.csv")
        data["hour"] = data["hour"] % 24 + 1
        data.to_csv(tmp_path / f"{name}.csv", index=False)
        schema["buildings"][name]["energy_simulation"] = str(tmp_path / f"{name}.csv")

    env = CityLearnEnv(
        schema, simulation_start_time_step=976, simulation_end_time_step=1047, random_seed=0,
        evaluation_window={"enabled": True, "start": "16:00", "end": "19:00"},
    )
    env.reset()

    while not env.terminated:
        env.step(_zero_entity_actions(env))

    table = env.evaluate_v2(include_business_as_usual=False)

    # The district takes the clock of the first building that is a member, and so do all rows that share one clock.
    first = env.buildings[0]
    for level, name, item, building in (
        ("district", "District", env, first), *(("building", b.name, b, b) for b in env.buildings),
    ):
        net = np.asarray(item.net_electricity_consumption[:env.time_step], dtype="float64")
        clock = first if has_one_clock else building
        in_window = np.isin(clock.energy_simulation.hour[:env.time_step], (17, 18, 19))
        assert _kpi_value(
            table, f"{level}_energy_grid_window_average_power_control_kw", level=level, name=name,
        ) == pytest.approx(net[in_window].mean(), rel=1e-6)

    env.close()


def test_window_rows_of_a_run_and_of_its_reference_have_the_same_clock(tmp_path):
    """The evaluated run loads the whole simulation, and its business-as-usual reference only the episode.

    The file of Building_18 starts at its join, before the episode. Its clock is one hour ahead.
    """
    schema = json.loads(DYNAMIC_DEMO_SCHEMA.read_text(encoding="utf-8"))
    schema["root_directory"] = str(DYNAMIC_DEMO_SCHEMA.parent)
    schema["buildings"] = {
        name: {**schema["buildings"][name], "chargers": {}} for name in ("Building_1", "Building_18")
    }
    schema["topology_events"] = [
        {"id": "join", "operation": "add_member", "target_member_id": "Building_18", "time_step": 1000},
    ]
    data = pd.read_csv(DYNAMIC_DEMO_SCHEMA.parent / "Building_18.csv")
    data["hour"] = data["hour"] % 24 + 1
    data.to_csv(tmp_path / "Building_18.csv", index=False)
    schema["buildings"]["Building_18"]["energy_simulation"] = str(tmp_path / "Building_18.csv")
    env = CityLearnEnv(
        schema, simulation_start_time_step=950, simulation_end_time_step=1150, episode_time_steps=[[1010, 1081]],
        random_seed=0, evaluation_window={"enabled": True, "start": "16:00", "end": "19:00"},
    )
    agent = BusinessAsUsualAgent(env)
    observations, _ = env.reset()

    while not env.terminated:
        observations, *_ = env.step(agent.predict(observations))

    table = env.evaluate_v2()

    for level, name in (("district", "District"), ("building", "Building_1"), ("building", "Building_18")):
        cost_function = f"{level}_energy_grid_window_average_power_delta_to_business_as_usual_kw"
        assert _kpi_value(table, cost_function, level=level, name=name) == pytest.approx(0.0, abs=1e-6)

    env.close()


def test_window_has_no_clock_without_a_building_or_a_row_of_its_file():
    env = SimpleNamespace(seconds_per_time_step=3600, buildings=[])
    simulation = SimpleNamespace(hour=[16, 16, 16], first_data_row=0, last_data_row=-1)
    assert _step_start_seconds_array(env, {}, 3) is None
    assert _step_start_seconds_array(
        env, {}, 3, reference_building=SimpleNamespace(energy_simulation=simulation),
    ) is None


@pytest.mark.parametrize("window, rows", [
    ((0, 1100), (1000, 1100)), ((976, 1024), (24, 48)), ((1010, 1024), (None, None)), ((0, 990), (0, -1)),
], ids=["whole-membership", "joins-later", "joined-before", "joins-after-the-window"])
def test_loader_records_the_rows_that_a_member_file_covers(window, rows):
    """The file of Building_18 starts at its join, at step 1000. The other files are complete."""
    env = CityLearnEnv(
        str(DYNAMIC_DEMO_SCHEMA), simulation_start_time_step=window[0], simulation_end_time_step=window[1],
        random_seed=0,
    )
    simulation = member_pool(env)["Building_18"].energy_simulation
    assert (simulation.first_data_row, simulation.last_data_row) == rows
    simulation = member_pool(env)["Building_1"].energy_simulation
    assert (simulation.first_data_row, simulation.last_data_row) == (None, None)
    env.close()


def test_window_clock_goes_on_after_the_file_of_the_only_building_ends(tmp_path):
    """The file of Building_1 ends at 17:00 in the second episode. Building_2 has a complete file and joins later."""
    data = pd.read_csv(DYNAMIC_DEMO_SCHEMA.parent / "Building_1.csv")
    data.iloc[:43].to_csv(tmp_path / "Building_1.csv", index=False)
    schema = json.loads(DYNAMIC_DEMO_SCHEMA.read_text(encoding="utf-8"))
    schema["root_directory"] = str(DYNAMIC_DEMO_SCHEMA.parent)
    schema["buildings"] = {name: schema["buildings"][name] for name in ("Building_1", "Building_2")}
    schema["buildings"]["Building_1"]["energy_simulation"] = str(tmp_path / "Building_1.csv")
    schema["buildings"]["Building_2"]["include"] = False
    schema["topology_events"] = [
        {"id": "join", "operation": "add_member", "target_member_id": "Building_2", "time_step": 100},
    ]
    env = CityLearnEnv(
        schema, episode_time_steps=[[0, 23], [24, 71]], random_seed=0,
        evaluation_window={"enabled": True, "start": "16:00", "end": "19:00"},
    )

    for start in (0, 24):
        env.reset()

        while not env.terminated:
            env.step(_zero_entity_actions(env))

        net = np.asarray(env.net_electricity_consumption[:env.time_step], dtype="float64")
        in_window = data["hour"].iloc[start:start + net.size].isin([17, 18, 19])
        table = env.evaluate_v2(include_business_as_usual=False)

        for level, name, cost_function in (
            ("district", "District", "district_energy_grid_window_average_power_control_kw"),
            ("building", "Building_1", "building_energy_grid_window_average_power_control_kw"),
        ):
            assert _kpi_value(table, cost_function, level=level, name=name) == pytest.approx(
                net[in_window].mean(), rel=1e-6,
            )

    env.close()


@pytest.mark.parametrize("order, topology_events", [
    (("Building_1", "Building_2"), []),
    (("Building_2", "Building_1"), []),
    (("Building_2", "Building_1"), [
        {"id": "leave", "operation": "remove_member", "target_member_id": "Building_2", "time_step": 0},
    ]),
], ids=["complete-file-last", "complete-file-first", "complete-file-of-an-earlier-member"])
def test_window_clock_reads_another_file_after_the_file_of_a_building_ends(tmp_path, order, topology_events):
    """Building_1 stays, and its file covers the first day. One hour is skipped in the next night.

    The batteries make the consumption of Building_1 vary after its file ends.
    """
    data = {name: pd.read_csv(DYNAMIC_DEMO_SCHEMA.parent / f"{name}.csv") for name in order}
    data["Building_1"] = data["Building_1"].iloc[:24]
    data["Building_2"].loc[26:, "hour"] = data["Building_2"]["hour"] % 24 + 1
    schema = json.loads(DYNAMIC_DEMO_SCHEMA.read_text(encoding="utf-8"))
    schema["root_directory"] = str(DYNAMIC_DEMO_SCHEMA.parent)
    schema["buildings"] = {name: schema["buildings"][name] for name in order}
    schema["topology_events"] = topology_events

    for name in order:
        data[name].to_csv(tmp_path / f"{name}.csv", index=False)
        schema["buildings"][name]["energy_simulation"] = str(tmp_path / f"{name}.csv")

    env = CityLearnEnv(
        schema, episode_time_steps=72, random_seed=0,
        evaluation_window={"enabled": True, "start": "16:00", "end": "19:00"},
    )
    env.reset()

    while not env.terminated:
        actions = _zero_entity_actions(env)
        storage = env.entity_specs["actions"]["building"]["features"].index("electrical_storage")
        actions["tables"]["building"][:, storage] = 0.1 if env.time_step % 24 < 18 else -0.1
        env.step(actions)

    in_window = data["Building_2"]["hour"].iloc[:env.time_step].isin([17, 18, 19])
    table = env.evaluate_v2(include_business_as_usual=False)

    for level, name, item in (("district", "District", env), *(("building", b.name, b) for b in env.buildings)):
        net = np.asarray(item.net_electricity_consumption[:env.time_step], dtype="float64")
        assert _kpi_value(
            table, f"{level}_energy_grid_window_average_power_control_kw", level=level, name=name,
        ) == pytest.approx(net[in_window].mean(), rel=1e-6)

    env.close()


def test_community_window_clock_reads_the_calendar_at_steps_without_a_building():
    """The clocks go back in the second hour."""
    start = datetime(2023, 10, 29, tzinfo=timezone.utc)
    axis = SimpleNamespace(utc=[start], timezone="Europe/Lisbon", at=lambda step: start + timedelta(hours=step))
    building = SimpleNamespace(energy_simulation=SimpleNamespace(hour=[2, 2, 2]))
    env = SimpleNamespace(seconds_per_time_step=3600, _time_axis=axis)
    actual = _step_start_seconds_array(env, {}, 3, members=[(building, np.array([True, False, False]))])
    assert _clock_times(actual) == ["01:00:00", "01:00:00", "02:00:00"]


def test_district_window_has_no_weight_without_buildings():
    """The window rows are undefined, although a building that never joins has hours in the window."""
    building = SimpleNamespace(energy_simulation=SimpleNamespace(hour=[16, 17, 18]))
    env = SimpleNamespace(
        seconds_per_time_step=3600, topology_mode="dynamic", _all_buildings=[building], time_step=3,
        net_electricity_consumption=[0.0] * 3,
        _evaluation_window_parsed={"enabled": True, "start_seconds": 16 * 3600, "end_seconds": 19 * 3600},
    )
    rows = compute_evaluation_window_control_records(SimpleNamespace(env=env), kpi_buildings=[], building_windows={})
    assert [(row["name"], row["value"]) for row in rows] == [("District", None)] * 2


def test_district_window_is_undefined_if_the_only_member_left_before_the_episode():
    """The data of the building go on, so the district had 0 kW in the window."""
    schema = json.loads(DYNAMIC_DEMO_SCHEMA.read_text(encoding="utf-8"))
    schema["root_directory"] = str(DYNAMIC_DEMO_SCHEMA.parent)
    schema["buildings"] = {"Building_1": schema["buildings"]["Building_1"]}
    schema["topology_events"] = [
        {"id": "leave", "operation": "remove_member", "target_member_id": "Building_1", "time_step": 24},
    ]
    env = CityLearnEnv(
        schema, simulation_start_time_step=0, simulation_end_time_step=48, episode_time_steps=25, random_seed=0,
        evaluation_window={"enabled": True, "start": "16:00", "end": "19:00"},
    )
    values = []

    for _ in range(2):
        env.reset()

        while not env.terminated:
            env.step(_zero_entity_actions(env))

        values.append(_kpi_value(
            env.evaluate_v2(include_business_as_usual=False),
            "district_energy_grid_window_average_power_control_kw", level="district", name="District",
        ))

    env.close()
    assert np.isfinite(values[0])
    assert np.isnan(values[1])


def test_issue_514_pv_curtailment_alignment_and_non_finite_safety():
    class _KPI:
        @staticmethod
        def _energy_values(building, values):
            return np.asarray(values, dtype="float64").copy()

        @staticmethod
        def _sum_finite(values):
            arr = np.asarray(values, dtype="float64")
            return float(arr[np.isfinite(arr)].sum())

        @staticmethod
        def _last_executed_step(building):
            return int(max(building.time_step, 0))

    # Part 1: non-outage PV curtailment with battery discharge pushing net export to 5 kWh
    # while generation = 5 kWh and curtailment = 2 kWh (only 3 kWh non-curtailed PV can be exported).
    b = SimpleNamespace(
        name="B1",
        time_step=0,
        solar_generation=np.array([-5.0], dtype="float64"),
        net_electricity_consumption=np.array([-5.0], dtype="float64"),
        pv_curtailment=np.array([2.0], dtype="float64"),
    )
    b_metrics = kpi_equipment.compute_pv_metrics(_KPI, b)
    d_metrics = kpi_equipment.compute_district_pv_metrics(_KPI, [b], {"B1": (0, 0)}, final_t=0)
    assert b_metrics["pv_export_total_kwh"] == pytest.approx(3.0)
    assert d_metrics["pv_export_total_kwh"] == pytest.approx(3.0)
    assert b_metrics["pv_self_consumption_ratio"] == pytest.approx(0.0)
    assert d_metrics["pv_self_consumption_ratio"] == pytest.approx(0.0)

    # Part 2: non-finite pv_curtailment must not poison district PV metrics with NaN.
    b_nan = SimpleNamespace(
        name="B1",
        time_step=1,
        solar_generation=np.array([-4.0, -2.0], dtype="float64"),
        net_electricity_consumption=np.array([-1.0, -1.0], dtype="float64"),
        pv_curtailment=np.array([np.nan, 0.5], dtype="float64"),
    )
    b_nan_metrics = kpi_equipment.compute_pv_metrics(_KPI, b_nan)
    d_nan_metrics = kpi_equipment.compute_district_pv_metrics(_KPI, [b_nan], {"B1": (0, 1)}, final_t=1)
    assert np.isfinite(d_nan_metrics["pv_curtailment_total_kwh"])
    assert d_nan_metrics["pv_curtailment_total_kwh"] == pytest.approx(0.5)
    assert d_nan_metrics["pv_export_total_kwh"] == pytest.approx(b_nan_metrics["pv_export_total_kwh"])
    assert d_nan_metrics["pv_self_consumption_ratio"] == pytest.approx(b_nan_metrics["pv_self_consumption_ratio"])


# ---------------------------------------------------------------------------
# #515: Cloned add_member with MultiBuildingRewardFunction & reset(seed=...)
# ---------------------------------------------------------------------------


def test_issue_515_add_member_clone_works_with_multi_building_reward_function(tmp_path: Path):
    _, schema = _copy_minute_ev_dataset(tmp_path, "clone_multi_rf")
    schema["interface"] = "entity"
    schema["topology_mode"] = "dynamic"
    schema["reward_function"] = {
        "type": {
            "Building_1": "citylearn.reward_function.SolarPenaltyReward",
            "default": "citylearn.reward_function.CostReward",
        },
        "attributes": {
            "Building_1": {},
            "default": {},
        },
    }
    schema["topology_events"] = [
        {
            "event_id": "clone_b1",
            "time_step": 2,
            "operation": "add_member",
            "target_member_id": "Building_Clone",
            "source_member_id": "Building_1",
        }
    ]
    env = CityLearnEnv(
        schema,
        interface="entity",
        topology_mode="dynamic",
        central_agent=False,
        episode_time_steps=6,
        random_seed=0,
    )
    try:
        assert isinstance(env.reward_function, MultiBuildingRewardFunction)
        for ep in range(2):
            env.reset(seed=ep)
            assert "Building_Clone" not in env.reward_function.reward_functions
            while not env.terminated:
                n_before = len(env.buildings)
                _, rewards, *_ = env.step(_zero_entity_actions(env))
                assert len(rewards) == n_before
            assert "Building_Clone" in env.reward_function.reward_functions
            clone_rf = env.reward_function.reward_functions["Building_Clone"]
            assert type(clone_rf) is type(env.reward_function.reward_functions["Building_1"])
            assert [b["name"] for b in clone_rf.env_metadata["buildings"]] == ["Building_Clone"]
    finally:
        env.close()


def test_issue_515_reset_seed_propagates_to_removed_members_dhw_storage_and_evs(tmp_path: Path):
    source_schema = json.loads((HVAC_DATASET / "schema.json").read_text(encoding="utf-8"))
    building_names = [n for n, cfg in source_schema["buildings"].items() if cfg.get("include", True)][:2]
    b1_name, b2_name = building_names

    # Part 1: Static EV env checks dhw_storage, EV, and EV battery random_seed on reset(seed=...).
    _, ev_schema = _copy_minute_ev_dataset(tmp_path, "seed_propagation_ev")
    env_ev = CityLearnEnv(ev_schema, episode_time_steps=4, random_seed=11)
    try:
        env_ev.reset(seed=11)
        env_ev.reset(seed=42)
        for b in env_ev.buildings:
            assert b.random_seed == 42
            assert b.dhw_storage.random_seed == 42
        assert len(env_ev.electric_vehicles) > 0
        for ev in env_ev.electric_vehicles:
            assert ev.random_seed == 42
            assert ev.battery.random_seed == 42
    finally:
        env_ev.close()

    # Part 2: Dynamic topology removed member (including occupant on DynamicsBuilding if present)
    # receives new seed both when setting env.random_seed while removed and across reset(seed=...).
    dyn_schema = json.loads(json.dumps(source_schema))
    dyn_schema["root_directory"] = str(HVAC_DATASET)
    dyn_schema["interface"] = "entity"
    dyn_schema["topology_mode"] = "dynamic"
    dyn_schema["buildings"] = {
        b1_name: json.loads(json.dumps(source_schema["buildings"][b1_name])),
        b2_name: json.loads(json.dumps(source_schema["buildings"][b2_name])),
    }
    dyn_schema["topology_events"] = [
        {"event_id": "rm_b2", "time_step": 201, "operation": "remove_member", "target_member_id": b2_name}
    ]
    env_dyn = CityLearnEnv(
        dyn_schema,
        interface="entity",
        topology_mode="dynamic",
        simulation_start_time_step=200,
        simulation_end_time_step=205,
        episode_time_steps=5,
        random_seed=7,
    )
    try:
        env_dyn.reset(seed=7)
        while not env_dyn.terminated:
            env_dyn.step(_zero_entity_actions(env_dyn))
        assert b2_name not in [b.name for b in env_dyn.buildings]

        # Direct assignment while removed must reach removed members in member_pool / _all_buildings.
        env_dyn.random_seed = 99
        removed_b2 = member_pool(env_dyn)[b2_name]
        assert removed_b2.random_seed == 99
        assert removed_b2.dhw_storage.random_seed == 99
        if hasattr(removed_b2, "occupant") and removed_b2.occupant is not None:
            assert removed_b2.occupant.random_seed == 99

        # reset(seed=...) must also propagate cleanly after restoring from _initial_member_pool.
        env_dyn.reset(seed=123)
        restored_b2 = member_pool(env_dyn)[b2_name]
        assert restored_b2.random_seed == 123
        assert restored_b2.dhw_storage.random_seed == 123
        if hasattr(restored_b2, "occupant") and restored_b2.occupant is not None:
            assert restored_b2.occupant.random_seed == 123
    finally:
        env_dyn.close()


# ---------------------------------------------------------------------------
# #522: Native evaluate_v2() BAU sidecar under robustness faults
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("interface", ["flat", "entity"])
def test_issue_522_native_bau_sidecar_matches_external_bau_under_robustness_faults(tmp_path: Path, interface: str):
    dataset_dir, schema = _copy_minute_ev_dataset(tmp_path, f"bau_robust_{interface}")
    events = [
        # Observation faults that change BAU battery/EV decisions:
        {
            "event_id": "load_bias",
            "module": "observation",
            "target_type": "building",
            "target_id": "Building_1",
            "target_feature": "non_shiftable_load",
            "start_time_step": 0,
            "end_time_step": 7,
            "mode": "bias",
            "value": 5.0,
            "std": None,
        },
        {
            "event_id": "soc_stuck",
            "module": "observation",
            "target_type": "building",
            "target_id": "Building_1",
            "target_feature": "electrical_storage_soc",
            "start_time_step": 1,
            "end_time_step": 7,
            "mode": "stuck",
            "value": None,
            "std": None,
        },
        # Action fault as well:
        {
            "event_id": "storage_dropout",
            "module": "action",
            "target_type": "storage",
            "target_id": "Building_1",
            "target_feature": "electrical_storage",
            "start_time_step": 2,
            "end_time_step": 3,
            "mode": "dropout",
            "value": None,
            "std": None,
        },
    ]
    pd.DataFrame(events).to_csv(dataset_dir / "robustness_events.csv", index=False)
    schema["robustness"] = {"enabled": True, "events_file": "robustness_events.csv", "random_seed": 7}

    # 1. Evaluated env running zero actions + native BAU sidecar.
    eval_env = CityLearnEnv(schema, interface=interface, central_agent=True, episode_time_steps=8, random_seed=0)
    # 2. External BusinessAsUsualAgent rollout on the exact same scenario.
    ext_env = CityLearnEnv(schema, interface=interface, central_agent=True, episode_time_steps=8, random_seed=0)
    # 3. Clean (robustness disabled) BAU rollout to confirm the observation fault genuinely shifts BAU.
    clean_schema = json.loads(json.dumps(schema))
    clean_schema["robustness"]["enabled"] = False
    clean_env = CityLearnEnv(clean_schema, interface=interface, central_agent=True, episode_time_steps=8, random_seed=0)

    try:
        eval_env.reset(seed=0)
        while not eval_env.terminated:
            zero = _zero_entity_actions(eval_env) if interface == "entity" else _zero_flat_actions(eval_env)
            eval_env.step(zero)
        native_bau = eval_env.run_business_as_usual_baseline()

        ext_obs, _ = ext_env.reset(seed=0)
        ext_agent = BusinessAsUsualAgent(ext_env)
        while not ext_env.terminated:
            actions = ext_agent.predict(ext_obs, deterministic=True)
            ext_obs, *_ = ext_env.step(actions)
        ext_kpis = ext_env.evaluate_v2(include_business_as_usual=False)

        clean_obs, _ = clean_env.reset(seed=0)
        clean_agent = BusinessAsUsualAgent(clean_env)
        while not clean_env.terminated:
            actions = clean_agent.predict(clean_obs, deterministic=True)
            clean_obs, *_ = clean_env.step(actions)

        # Ensure the observation fault actually changes the BAU trajectory vs clean.
        assert not np.allclose(
            np.asarray(ext_env.net_electricity_consumption, dtype=float),
            np.asarray(clean_env.net_electricity_consumption, dtype=float),
        )

        # Native BAU trajectory and KPIs must match the external BusinessAsUsualAgent rollout identically.
        np.testing.assert_allclose(
            np.asarray(native_bau.env.net_electricity_consumption, dtype=float),
            np.asarray(ext_env.net_electricity_consumption, dtype=float),
            atol=1e-9,
        )
        np.testing.assert_allclose(
            np.asarray(native_bau.env.buildings[0].electrical_storage_electricity_consumption, dtype=float),
            np.asarray(ext_env.buildings[0].electrical_storage_electricity_consumption, dtype=float),
            atol=1e-9,
        )

        merged = native_bau.kpis_v2.merge(
            ext_kpis, on=["level", "name", "cost_function"], suffixes=("_native", "_ext"), how="outer"
        )
        assert len(merged) == len(ext_kpis)
        for row in merged.itertuples():
            if pd.isna(row.value_native) and pd.isna(row.value_ext):
                continue
            assert row.value_native == pytest.approx(row.value_ext, abs=1e-9), row.cost_function
    finally:
        eval_env.close()
        ext_env.close()
        clean_env.close()
