# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Regression tests for CityLearn 3.8.5 KPI, dynamic topology, BAU sidecar and seeding fixes.

Covers issues #512, #513, #514, #515 and #522.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gymnasium")

from citylearn.agents.baseline import BusinessAsUsualAgent, RBCBasicPolicy
from citylearn.citylearn import CityLearnEnv
from citylearn.internal import kpi_equipment
from citylearn.internal.evaluation_window import step_overlap_weights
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


@pytest.mark.parametrize("end, events", [
    (1024, None),
    (1072, [("remove_member", "Building_1", 990), ("add_member", "Building_18", 1024)]),
], ids=["join", "gap-without-members"])
def test_district_evaluation_window_does_not_depend_on_the_building_order(end, events):
    """The series of Building_18 repeat one row, with one hour, until it joins (at 15:00 in both cases)."""
    kpis = []

    for order in (["Building_1", "Building_18"], ["Building_18", "Building_1"]):
        schema = json.loads(DYNAMIC_DEMO_SCHEMA.read_text(encoding="utf-8"))
        schema["root_directory"] = str(DYNAMIC_DEMO_SCHEMA.parent)
        schema["evaluation_window"] = {"enabled": True, "start": "16:00", "end": "19:00"}

        if events is None:
            schema["buildings"] = {name: schema["buildings"][name] for name in [*order, *schema["buildings"]]}
        else:
            schema["buildings"] = {name: schema["buildings"][name] for name in order}
            schema["topology_events"] = [
                {"id": operation, "operation": operation, "target_member_id": member, "time_step": time_step}
                for operation, member, time_step in events
            ]

        env = CityLearnEnv(
            schema, simulation_start_time_step=976, simulation_end_time_step=end, episode_time_steps=end - 975,
            random_seed=0,
        )
        env.reset()
        members = []

        while not env.terminated:
            members.append(len(env.buildings))
            env.step(_zero_entity_actions(env))

        table = env.evaluate_v2(include_business_as_usual=False)
        kpis.append([_kpi_value(table, name, level="district", name="District") for name in (
            "district_energy_grid_window_average_power_control_kw", "district_ev_window_net_exchange_control_kwh",
        )])

        if order[0] == "Building_1":
            # Step 976 starts at 15:00. Steps without a member do not count.
            net = np.asarray(env.net_electricity_consumption[:len(members)], dtype="float64")
            hour_of_day = (np.arange(net.size) + 15) % 24
            expected_kw = float(net[(hour_of_day >= 16) & (hour_of_day < 19) & (np.asarray(members) > 0)].mean())

        env.close()

    assert kpis[0][0] == pytest.approx(expected_kw, rel=1e-6)
    assert kpis[1] == pytest.approx(kpis[0], rel=1e-6)


@pytest.mark.parametrize("hours, expected", [
    ([16] * 6 + [16] * 4 + [17] * 4, [1, 1, 0, 0, 0, 0, 0, 0]),
    ([16] * 6 + [16] * 2 + [17] * 4, [0, 0, 0, 0, 0, 0]),
    ([15] * 4 + [16] * 4 + [17] * 4, [0, 0, 0, 0, 0, 0]),
], ids=["joins-at-15:00", "joins-at-15:30", "joins-at-15:30-with-earlier-data"])
def test_window_counts_the_quarters_of_the_hour_in_which_a_member_joins(hours, expected):
    # Without a `minutes` column, the member joins at step 6 with hour 16, which starts at 15:00.
    building = SimpleNamespace(energy_simulation=SimpleNamespace(hour=hours))
    env = SimpleNamespace(seconds_per_time_step=900)

    for start, weights in ((15.0, expected), (15.5, np.subtract(np.array(hours[6:]) == 16, expected))):
        window = {"enabled": True, "start_seconds": start * 3600, "end_seconds": (start + 0.5) * 3600}

        # The second evaluation ends before the next hour starts.
        for steps in (len(hours), 8):
            actual = step_overlap_weights(env, window, steps, reference_building=building, first_active_step=6)
            np.testing.assert_array_equal(actual[6:], weights[:steps - 6])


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
