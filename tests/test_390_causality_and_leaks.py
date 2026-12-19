# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Regression tests for CityLearn 3.9.0 causality (#523) and future-information leaks (#524)."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gymnasium")

try:
    from gymnasium.wrappers import PassiveEnvChecker
except ImportError:
    from gymnasium.wrappers.env_checker import PassiveEnvChecker

from citylearn.agents.baseline import (
    BusinessAsUsualAgent,
    RBCBasicPolicy,
    RBCCommunityPolicy,
    RBCSmartPolicy,
)
from citylearn.citylearn import CityLearnEnv
from citylearn.data import DeferrableApplianceSimulation
from citylearn.internal.entity_interface import CityLearnEntityInterfaceService

MINUTE_DATASET = Path(__file__).resolve().parent / "data" / "minute_ev_demo"
SCHEMA_2022 = (
    Path(__file__).resolve().parents[1]
    / "data/datasets/citylearn_challenge_2022_phase_all_plus_evs/schema.json"
)


def _zero_flat_actions(env: CityLearnEnv):
    return [np.zeros(space.shape, dtype="float32") for space in env.action_space]


def _zero_entity_actions(env: CityLearnEnv):
    return {
        "tables": {
            key: np.zeros(space.shape, dtype="float32")
            for key, space in env.action_space["tables"].spaces.items()
        }
    }


def _copy_minute_dataset(
    tmp_path: Path,
    name: str = "case",
    *,
    mutate_step: int | None = None,
    mutate_scale: float = 1.0,
    temp_range: tuple[float, float] | None = None,
    with_electrical_service: bool = False,
    with_deferrable: dict | None = None,
    with_robustness_end: int | None = None,
    enable_derived_forecasts: bool = False,
    derived_forecasts_config: dict | None = None,
) -> Path:
    dataset_dir = tmp_path / name
    shutil.copytree(MINUTE_DATASET, dataset_dir)

    b_path = dataset_dir / "Building_1.csv"
    w_path = dataset_dir / "weather.csv"
    c_path = dataset_dir / "carbon_intensity.csv"

    b_df = pd.read_csv(b_path)
    w_df = pd.read_csv(w_path)
    c_df = pd.read_csv(c_path)

    # Ensure strictly positive non-trivial values across all steps so t=0 leaks are visible.
    n = len(b_df)
    b_df["non_shiftable_load"] = np.linspace(1.2, 2.6, n)
    b_df["solar_generation"] = np.linspace(0.5, 1.9, n)
    b_df["cooling_demand"] = np.linspace(0.3, 1.0, n)
    b_df["heating_demand"] = 0.0
    b_df["dhw_demand"] = np.linspace(0.2, 0.9, n)

    if temp_range is not None:
        w_df["outdoor_dry_bulb_temperature"] = np.linspace(temp_range[0], temp_range[1], len(w_df))
    else:
        w_df["outdoor_dry_bulb_temperature"] = np.linspace(18.0, 25.0, len(w_df))
    w_df["outdoor_relative_humidity"] = np.linspace(45.0, 65.0, len(w_df))
    w_df["diffuse_solar_irradiance"] = np.linspace(30.0, 100.0, len(w_df))
    w_df["direct_solar_irradiance"] = np.linspace(80.0, 220.0, len(w_df))
    c_df["carbon_intensity"] = np.linspace(0.25, 0.45, len(c_df))

    if mutate_step is not None:
        b_df.loc[mutate_step:, "non_shiftable_load"] *= mutate_scale
        b_df.loc[mutate_step:, "solar_generation"] *= mutate_scale
        b_df.loc[mutate_step:, "cooling_demand"] *= mutate_scale
        b_df.loc[mutate_step:, "dhw_demand"] *= mutate_scale
        w_df.loc[mutate_step:, "outdoor_dry_bulb_temperature"] += 11.0 * (mutate_scale - 1.0)
        w_df.loc[mutate_step:, "outdoor_relative_humidity"] = np.clip(
            w_df.loc[mutate_step:, "outdoor_relative_humidity"] + 15.0 * (mutate_scale - 1.0),
            0.0,
            100.0,
        )
        w_df.loc[mutate_step:, "diffuse_solar_irradiance"] *= mutate_scale
        w_df.loc[mutate_step:, "direct_solar_irradiance"] *= mutate_scale
        c_df.loc[mutate_step:, "carbon_intensity"] *= mutate_scale

    b_df.to_csv(b_path, index=False)
    w_df.to_csv(w_path, index=False)
    c_df.to_csv(c_path, index=False)

    schema_path = dataset_dir / "schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema["root_directory"] = str(dataset_dir)

    for obs_name in (
        "cooling_demand",
        "heating_demand",
        "dhw_demand",
        "cooling_device_efficiency",
        "heating_device_efficiency",
        "dhw_device_efficiency",
        "indoor_dry_bulb_temperature",
        "indoor_dry_bulb_temperature_cooling_set_point",
        "indoor_dry_bulb_temperature_heating_set_point",
        "comfort_band",
        "occupant_count",
        "power_outage",
    ):
        schema["observations"][obs_name] = {"active": True, "shared_in_central_agent": False}

    b_schema = schema["buildings"]["Building_1"]
    b_schema["cooling_device"] = {
        "type": "citylearn.energy_model.HeatPump",
        "autosize": False,
        "attributes": {"nominal_power": 5.0, "efficiency": 0.25, "target_cooling_temperature": 8.0},
    }
    b_schema["heating_device"] = {
        "type": "citylearn.energy_model.HeatPump",
        "autosize": False,
        "attributes": {"nominal_power": 5.0, "efficiency": 0.25, "target_heating_temperature": 45.0},
    }
    b_schema["dhw_device"] = {
        "type": "citylearn.energy_model.HeatPump",
        "autosize": False,
        "attributes": {"nominal_power": 4.0, "efficiency": 0.25, "target_heating_temperature": 55.0},
    }
    b_schema["pv"] = {
        "type": "citylearn.energy_model.PV",
        "autosize": False,
        "attributes": {"generation_mode": "absolute", "nominal_power": 10.0},
    }

    if with_electrical_service:
        b_schema["electrical_service"] = {
            "mode": "three_phase",
            "default_phase_split": "balanced",
            "limits": {
                "total": {"import_kw": 12.0, "export_kw": 9.0},
                "per_phase": {
                    "L1": {"import_kw": 5.0, "export_kw": 4.0},
                    "L2": {"import_kw": 5.0, "export_kw": 4.0},
                    "L3": {"import_kw": 5.0, "export_kw": 4.0},
                },
            },
            "observations": {"headroom": True, "violation": True},
        }

    if with_deferrable is not None:
        profile = with_deferrable.get("profile", [0.2, 0.2])
        pd.DataFrame(
            [
                {
                    "profile_id": "std",
                    "duration_steps": len(profile),
                    "total_energy_kwh": round(sum(profile), 12),
                    "load_profile": json.dumps(profile),
                }
            ]
        ).to_csv(dataset_dir / "washer_profiles.csv", index=False)

        cycles = with_deferrable["cycles"]
        pd.DataFrame(cycles).to_csv(dataset_dir / "washer_schedule.csv", index=False)

        for suffix in (
            "pending",
            "running",
            "can_start",
            "deadline_missed",
            "earliest_start_time_step",
            "latest_start_time_step",
            "deadline_time_step",
            "cycle_energy_kwh",
            "cycle_duration_steps",
            "priority",
        ):
            schema["observations"][f"deferrable_appliance_{suffix}"] = {
                "active": True,
                "shared_in_central_agent": False,
            }
        schema["actions"]["deferrable_appliance"] = {"active": True}
        b_schema["deferrable_appliances"] = {
            "washer_1": {
                "type": "citylearn.energy_model.DeferrableAppliance",
                "cycle_profiles_file": "washer_profiles.csv",
                "flexibility_schedule_file": "washer_schedule.csv",
            }
        }

    if with_robustness_end is not None:
        events_path = dataset_dir / "robustness_events.csv"
        pd.DataFrame(
            [
                {
                    "event_id": "fault_1",
                    "event_domain": "SENSOR_CHANNEL",
                    "module": "observation",
                    "mode": "missing",
                    "target_type": "building",
                    "target_id": "Building_1",
                    "target_feature": "non_shiftable_load",
                    "start_time_step": 0,
                    "end_time_step": with_robustness_end,
                    "severity": 1.0,
                }
            ]
        ).to_csv(events_path, index=False)
        schema["robustness"] = {
            "enabled": True,
            "events_file": "robustness_events.csv",
            "agent_observation_contract": {"mode": "known_faults"},
        }

    if enable_derived_forecasts:
        schema["observation_bundles"] = {
            "entity_core_electrical": True,
            "entity_community_operational": True,
            "entity_forecasts_derived": True,
            "entity_temporal_derived": True,
            "entity_action_feedback": True,
        }
    if derived_forecasts_config is not None:
        schema["derived_forecasts"] = derived_forecasts_config

    schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    return schema_path


# ---------------------------------------------------------------------------
# #523.1 & #523.2: Strict t - 1 causality across flat and entity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("temp_range", [(18.0, 25.0), (-15.0, -5.0)])
def test_523_t0_realized_observations_emit_zero_and_pass_space_and_checker(tmp_path: Path, temp_range):
    schema_path = _copy_minute_dataset(
        tmp_path,
        name="t0_check",
        temp_range=temp_range,
        with_electrical_service=True,
        enable_derived_forecasts=True,
    )

    for interface in ("flat", "entity"):
        env = CityLearnEnv(
            str(schema_path),
            interface=interface,
            central_agent=True,
            episode_time_steps=5,
            random_seed=0,
        )
        try:
            obs, _ = env.reset(seed=0)
            if interface == "flat":
                assert env.observation_space[0].contains(np.asarray(obs[0], dtype=np.float32))
            else:
                assert env.observation_space.contains(obs)

            if interface == "flat":
                obs_map = dict(zip(env.observation_names[0], obs[0]))
                for key in (
                    "non_shiftable_load",
                    "solar_generation",
                    "outdoor_dry_bulb_temperature",
                    "outdoor_relative_humidity",
                    "diffuse_solar_irradiance",
                    "direct_solar_irradiance",
                    "carbon_intensity",
                    "cooling_demand",
                    "heating_demand",
                    "dhw_demand",
                    "cooling_device_efficiency",
                    "heating_device_efficiency",
                    "dhw_device_efficiency",
                    "net_electricity_consumption",
                ):
                    assert obs_map[key] == pytest.approx(0.0, abs=1e-6), f"flat t=0 leak in {key}"
                assert obs_map["charging_building_headroom_kw"] == pytest.approx(12.0, abs=1e-5)
                assert obs_map["charging_building_export_headroom_kw"] == pytest.approx(9.0, abs=1e-5)
                assert obs_map["charging_phase_L1_headroom_kw"] == pytest.approx(5.0, abs=1e-5)
                assert obs_map["charging_phase_L1_export_headroom_kw"] == pytest.approx(4.0, abs=1e-5)
            else:
                tables = obs["tables"]
                specs = env.entity_specs["tables"]
                district = dict(zip(specs["district"]["features"], tables["district"][0]))
                building = dict(zip(specs["building"]["features"], tables["building"][0]))
                pv = dict(zip(specs["pv"]["features"], tables["pv"][0]))

                for key in (
                    "outdoor_dry_bulb_temperature",
                    "outdoor_relative_humidity",
                    "diffuse_solar_irradiance",
                    "direct_solar_irradiance",
                    "carbon_intensity",
                    "community_pv_power_kw",
                    "community_net_power_kw",
                ):
                    assert district[key] == pytest.approx(0.0, abs=1e-6), f"entity district t=0 leak in {key}"

                for key in (
                    "non_shiftable_load",
                    "solar_generation",
                    "load_power_kw",
                    "pv_power_kw",
                    "net_power_kw",
                    "cooling_device_efficiency",
                    "heating_device_efficiency",
                    "dhw_device_efficiency",
                    "charging_total_service_power_kw",
                ):
                    assert building[key] == pytest.approx(0.0, abs=1e-6), f"entity building t=0 leak in {key}"

                assert building["building_import_headroom_kw"] == pytest.approx(12.0, abs=1e-5)
                assert building["building_export_headroom_kw"] == pytest.approx(9.0, abs=1e-5)
                assert "charging_building_headroom_kw" not in building
                assert "charging_building_export_headroom_kw" not in building
                assert pv["generation_power_kw"] == pytest.approx(0.0, abs=1e-6)
                assert pv["generation_capacity_factor_ratio"] == pytest.approx(0.0, abs=1e-6)

            # PassiveEnvChecker passes on flat (and entity dict space).
            if interface == "entity":
                checker = PassiveEnvChecker(env)
                obs_chk, _ = checker.reset(seed=0)
                assert env.observation_space.contains(obs_chk)
                obs_chk, *_ = checker.step(_zero_entity_actions(env))
                assert env.observation_space.contains(obs_chk)
        finally:
            env.close()


@pytest.mark.parametrize("interface", ["flat", "entity"])
def test_523_mutating_step_t_realized_series_does_not_change_obs_at_step_t(tmp_path: Path, interface: str):
    """Mutating step t and future realized load/PV/weather/carbon must not change obs at step t."""
    for target_step in (0, 1, 2):
        s_a = _copy_minute_dataset(
            tmp_path,
            name=f"base_{interface}_{target_step}",
            with_electrical_service=True,
            enable_derived_forecasts=True,
        )
        s_b = _copy_minute_dataset(
            tmp_path,
            name=f"mut_{interface}_{target_step}",
            mutate_step=target_step,
            mutate_scale=3.0,
            with_electrical_service=True,
            enable_derived_forecasts=True,
        )
        env_a = CityLearnEnv(str(s_a), interface=interface, central_agent=True, episode_time_steps=5, random_seed=0)
        env_b = CityLearnEnv(str(s_b), interface=interface, central_agent=True, episode_time_steps=5, random_seed=0)
        try:
            obs_a, _ = env_a.reset(seed=0)
            obs_b, _ = env_b.reset(seed=0)
            for _ in range(target_step):
                act_a = _zero_entity_actions(env_a) if interface == "entity" else _zero_flat_actions(env_a)
                act_b = _zero_entity_actions(env_b) if interface == "entity" else _zero_flat_actions(env_b)
                obs_a, *_ = env_a.step(act_a)
                obs_b, *_ = env_b.step(act_b)

            if interface == "flat":
                np.testing.assert_allclose(obs_a[0], obs_b[0], atol=1e-6, rtol=0.0)
            else:
                for table_name in obs_a["tables"]:
                    np.testing.assert_allclose(
                        obs_a["tables"][table_name],
                        obs_b["tables"][table_name],
                        atol=1e-6,
                        rtol=0.0,
                        err_msg=f"Entity table {table_name} leaked step {target_step}",
                    )
        finally:
            env_a.close()
            env_b.close()


def test_523_t_gt_0_realized_values_equal_t_minus_1_and_include_all_stays_at_t(tmp_path: Path):
    schema_path = _copy_minute_dataset(tmp_path, name="lag_check", with_electrical_service=True)
    env = CityLearnEnv(str(schema_path), interface="flat", central_agent=True, episode_time_steps=5, random_seed=0)
    try:
        env.reset(seed=0)
        obs_1, *_ = env.step(_zero_flat_actions(env))
        obs_map = dict(zip(env.observation_names[0], obs_1[0]))
        b = env.buildings[0]
        assert env.time_step == 1

        # Realized measurements reflect settled interval t - 1 = 0.
        assert obs_map["non_shiftable_load"] == pytest.approx(float(b.energy_simulation.non_shiftable_load[0]))
        assert obs_map["solar_generation"] == pytest.approx(float(abs(b.solar_generation[0])))
        assert obs_map["outdoor_dry_bulb_temperature"] == pytest.approx(
            float(b.weather.outdoor_dry_bulb_temperature[0])
        )
        assert obs_map["outdoor_relative_humidity"] == pytest.approx(
            float(b.weather.outdoor_relative_humidity[0])
        )
        assert obs_map["diffuse_solar_irradiance"] == pytest.approx(float(b.weather.diffuse_solar_irradiance[0]))
        assert obs_map["direct_solar_irradiance"] == pytest.approx(float(b.weather.direct_solar_irradiance[0]))
        assert obs_map["carbon_intensity"] == pytest.approx(float(b.carbon_intensity.carbon_intensity[0]))
        assert obs_map["cooling_device_efficiency"] == pytest.approx(
            float(b.cooling_device.get_cop(b.weather.outdoor_dry_bulb_temperature[0], heating=False))
        )

        # Decision-time inputs remain at step t = 1.
        assert obs_map["hour"] == pytest.approx(float(b.energy_simulation.hour[1]))
        assert obs_map["minutes"] == pytest.approx(float(b.energy_simulation.minutes[1]))
        assert obs_map["electricity_pricing"] == pytest.approx(float(b.pricing.electricity_pricing[1]))
        assert obs_map["outdoor_dry_bulb_temperature_predicted_1"] == pytest.approx(
            float(b.weather.outdoor_dry_bulb_temperature_predicted_1[1])
        )

        # include_all=True (used by reward/LSTM) still reads current transition t = 1.
        all_obs = b.observations(include_all=True, normalize=False, periodic_normalization=False)
        assert all_obs["non_shiftable_load"] == pytest.approx(float(b.energy_simulation.non_shiftable_load[1]))
        assert all_obs["outdoor_dry_bulb_temperature"] == pytest.approx(
            float(b.weather.outdoor_dry_bulb_temperature[1])
        )
        assert all_obs["carbon_intensity"] == pytest.approx(float(b.carbon_intensity.carbon_intensity[1]))
    finally:
        env.close()


# ---------------------------------------------------------------------------
# #523.3: deferrable_appliance.can_start does not peek at step t load/PV
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("interface", ["flat", "entity"])
def test_523_deferrable_can_start_does_not_peek_at_step_t_load_or_pv(tmp_path: Path, interface: str):
    cycles = [
        {
            "cycle_id": "c1",
            "profile_id": "std",
            "earliest_start_time_step": 1,
            "latest_start_time_step": 2,
            "deadline_time_step": 3,
            "priority": 0.8,
            "must_run": True,
        }
    ]
    s_a = _copy_minute_dataset(
        tmp_path,
        name=f"def_a_{interface}",
        with_electrical_service=True,
        with_deferrable={"cycles": cycles, "profile": [0.2, 0.2]},
    )
    s_b = _copy_minute_dataset(
        tmp_path,
        name=f"def_b_{interface}",
        mutate_step=1,
        mutate_scale=10.0,  # Massive step-1 load spike exceeding 12 kW limit
        with_electrical_service=True,
        with_deferrable={"cycles": cycles, "profile": [0.2, 0.2]},
    )

    env_a = CityLearnEnv(str(s_a), interface=interface, central_agent=True, episode_time_steps=5, random_seed=0)
    env_b = CityLearnEnv(str(s_b), interface=interface, central_agent=True, episode_time_steps=5, random_seed=0)
    try:
        env_a.reset(seed=0)
        env_b.reset(seed=0)
        obs_a, *_ = env_a.step(_zero_entity_actions(env_a) if interface == "entity" else _zero_flat_actions(env_a))
        obs_b, *_ = env_b.step(_zero_entity_actions(env_b) if interface == "entity" else _zero_flat_actions(env_b))

        if interface == "flat":
            idx = env_a.observation_names[0].index("deferrable_appliance_washer_1_can_start")
            assert float(obs_a[0][idx]) == 1.0
            assert float(obs_b[0][idx]) == 1.0
        else:
            idx = env_a.entity_specs["tables"]["deferrable_appliance"]["features"].index("can_start")
            assert float(obs_a["tables"]["deferrable_appliance"][0, idx]) == 1.0
            assert float(obs_b["tables"]["deferrable_appliance"][0, idx]) == 1.0
    finally:
        env_a.close()
        env_b.close()


# ---------------------------------------------------------------------------
# #523.4: BAU and RBC policies operate strictly causally (_use_current_step_load = False)
# ---------------------------------------------------------------------------


def test_523_bau_and_rbc_use_causal_observations(tmp_path: Path):
    for cls in (BusinessAsUsualAgent, RBCBasicPolicy, RBCSmartPolicy, RBCCommunityPolicy):
        assert cls._use_current_step_load is False

    s_a = _copy_minute_dataset(tmp_path, name="bau_a", enable_derived_forecasts=True)
    s_b = _copy_minute_dataset(tmp_path, name="bau_b", mutate_step=1, mutate_scale=5.0, enable_derived_forecasts=True)

    for agent_cls in (BusinessAsUsualAgent, RBCBasicPolicy, RBCSmartPolicy, RBCCommunityPolicy):
        env_a = CityLearnEnv(str(s_a), interface="entity", central_agent=True, episode_time_steps=5, random_seed=0)
        env_b = CityLearnEnv(str(s_b), interface="entity", central_agent=True, episode_time_steps=5, random_seed=0)
        try:
            agent_a = agent_cls(env_a)
            agent_b = agent_cls(env_b)
            obs_a, _ = env_a.reset(seed=0)
            obs_b, _ = env_b.reset(seed=0)
            act0_a = agent_a.predict(obs_a, deterministic=True)
            act0_b = agent_b.predict(obs_b, deterministic=True)
            np.testing.assert_allclose(act0_a, act0_b, atol=1e-6)

            obs_a, *_ = env_a.step(act0_a)
            obs_b, *_ = env_b.step(act0_b)
            act1_a = agent_a.predict(obs_a, deterministic=True)
            act1_b = agent_b.predict(obs_b, deterministic=True)
            np.testing.assert_allclose(act1_a, act1_b, atol=1e-6)
        finally:
            env_a.close()
            env_b.close()


# ---------------------------------------------------------------------------
# #523.5: temporal_semantics reflects unified t - 1 causality
# ---------------------------------------------------------------------------


def test_523_temporal_semantics_metadata(tmp_path: Path):
    schema_path = _copy_minute_dataset(tmp_path, name="temp_sem")
    env = CityLearnEnv(str(schema_path), interface="entity", central_agent=True, episode_time_steps=4, random_seed=0)
    try:
        obs, _ = env.reset(seed=0)
        for container in (env.entity_specs["temporal_semantics"], obs["meta"]["temporal_semantics"]):
            assert container["decision_time_inputs"] == "t"
            assert container["realized_measurements"] == "t_minus_1_settled"
            assert container["initial_realized_value"] == 0.0
            assert container["endogenous"] == "t_minus_1_settled"
    finally:
        env.close()


# ---------------------------------------------------------------------------
# #524.1: robustness runtime_status strips end_time_step
# ---------------------------------------------------------------------------


def test_524_robustness_runtime_status_strips_end_time_step(tmp_path: Path):
    s_short = _copy_minute_dataset(tmp_path, name="rob_short", with_robustness_end=1)
    s_long = _copy_minute_dataset(tmp_path, name="rob_long", with_robustness_end=6)

    env_short = CityLearnEnv(str(s_short), interface="entity", central_agent=True, episode_time_steps=8, random_seed=0)
    env_long = CityLearnEnv(str(s_long), interface="entity", central_agent=True, episode_time_steps=8, random_seed=0)
    try:
        obs_s, _ = env_short.reset(seed=0)
        obs_l, _ = env_long.reset(seed=0)

        active_s = obs_s["meta"]["runtime_status"]["active_events"]
        active_l = obs_l["meta"]["runtime_status"]["active_events"]
        assert len(active_s) == 1
        assert "end_time_step" not in active_s[0]
        assert active_s == active_l

        # Internal event tracking keeps end_time_step intact.
        assert env_short._robustness_service._events[0].end_time_step == 1
        assert env_long._robustness_service._events[0].end_time_step == 6

        # Stepping past step 1 clears the short event while keeping the long event active.
        for _ in range(2):
            obs_s, *_ = env_short.step(_zero_entity_actions(env_short))
            obs_l, *_ = env_long.step(_zero_entity_actions(env_long))
        assert obs_s["meta"]["runtime_status"]["active_events"] == []
        assert len(obs_l["meta"]["runtime_status"]["active_events"]) == 1
        assert "end_time_step" not in obs_l["meta"]["runtime_status"]["active_events"][0]
    finally:
        env_short.close()
        env_long.close()


# ---------------------------------------------------------------------------
# #524.2: DeferrableAppliance announced_time_step hides unannounced future cycles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("interface", ["flat", "entity"])
def test_524_deferrable_unannounced_future_cycle_is_hidden_until_announced(tmp_path: Path, interface: str):
    # Default: announced_time_step omitted -> defaults to earliest_start_time_step (3).
    cycles_default = [
        {
            "cycle_id": "c1",
            "profile_id": "std",
            "earliest_start_time_step": 3,
            "latest_start_time_step": 4,
            "deadline_time_step": 5,
            "priority": 0.9,
            "must_run": True,
        }
    ]
    schema_path = _copy_minute_dataset(
        tmp_path,
        name=f"def_ann_default_{interface}",
        with_deferrable={"cycles": cycles_default, "profile": [0.25, 0.25]},
    )
    env = CityLearnEnv(str(schema_path), interface=interface, central_agent=True, episode_time_steps=7, random_seed=0)
    try:
        obs, _ = env.reset(seed=0)

        def read(o, key):
            if interface == "flat":
                return float(o[0][env.observation_names[0].index(f"deferrable_appliance_washer_1_{key}")])
            return float(o["tables"]["deferrable_appliance"][0, env.entity_specs["tables"]["deferrable_appliance"]["features"].index(key)])

        # At t=0, 1, 2: cycle is unannounced -> hidden (idle sentinel values).
        for step in range(3):
            assert read(obs, "pending") == 0.0
            assert read(obs, "can_start") == 0.0
            if interface == "flat":
                assert read(obs, "earliest_start_time_step") == -1.0
            else:
                assert read(obs, "hours_until_earliest_start") == -1.0
            assert read(obs, "cycle_energy_kwh") == 0.0
            obs, *_ = env.step(_zero_entity_actions(env) if interface == "entity" else _zero_flat_actions(env))

        # At t=3 (== earliest_start_time_step): cycle becomes visible and startable.
        assert read(obs, "pending") == 1.0
        assert read(obs, "can_start") == 1.0
        if interface == "flat":
            assert read(obs, "earliest_start_time_step") == 3.0
        else:
            assert read(obs, "hours_until_earliest_start") == pytest.approx(0.0)
        assert read(obs, "cycle_energy_kwh") == pytest.approx(0.5)

        # deepcopy mid-episode preserves schedule and visibility.
        cloned = copy.deepcopy(env)
        try:
            assert cloned.buildings[0].deferrable_appliances[0].observations()["earliest_start_time_step"] == 3.0
        finally:
            cloned.close()
    finally:
        env.close()


def test_524_deferrable_explicit_announced_time_step_and_validation(tmp_path: Path):
    cycles_explicit = [
        {
            "cycle_id": "c1",
            "profile_id": "std",
            "announced_time_step": 1,
            "earliest_start_time_step": 3,
            "latest_start_time_step": 4,
            "deadline_time_step": 5,
            "priority": 0.7,
            "must_run": True,
        }
    ]
    schema_path = _copy_minute_dataset(
        tmp_path,
        name="def_ann_explicit",
        with_deferrable={"cycles": cycles_explicit, "profile": [0.2, 0.2]},
    )
    env = CityLearnEnv(str(schema_path), interface="flat", central_agent=True, episode_time_steps=7, random_seed=0)
    try:
        obs, _ = env.reset(seed=0)
        names = env.observation_names[0]
        p_ix = names.index("deferrable_appliance_washer_1_pending")
        cs_ix = names.index("deferrable_appliance_washer_1_can_start")
        e_ix = names.index("deferrable_appliance_washer_1_earliest_start_time_step")

        # t=0 < announced(1): hidden.
        assert obs[0][p_ix] == 0.0
        assert obs[0][e_ix] == -1.0

        # t=1 == announced(1) < earliest(3): visible as pending, not yet startable.
        obs, *_ = env.step(_zero_flat_actions(env))
        assert obs[0][p_ix] == 1.0
        assert obs[0][cs_ix] == 0.0
        assert obs[0][e_ix] == 3.0

        # t=2 < earliest(3): still visible, not startable.
        obs, *_ = env.step(_zero_flat_actions(env))
        assert obs[0][p_ix] == 1.0
        assert obs[0][cs_ix] == 0.0

        # t=3 == earliest(3): startable, start it and finish cycle.
        obs, *_ = env.step(_zero_flat_actions(env))
        assert obs[0][cs_ix] == 1.0

        act = _zero_flat_actions(env)
        act[0][env.action_names[0].index("deferrable_appliance_washer_1")] = 1.0
        env.step(act)
        env.step(_zero_flat_actions(env))
        env.step(_zero_flat_actions(env))

        summary = env.buildings[0].deferrable_appliances[0].service_summary()
        assert summary["completed_cycles"] == 1.0
        assert summary["missed_cycles"] == 0.0
    finally:
        env.close()

    # Invalid announced_time_step > earliest_start_time_step raises ValueError.
    profiles_df = pd.DataFrame(
        [{"profile_id": "p", "duration_steps": 1, "total_energy_kwh": 0.2, "load_profile": "[0.2]"}]
    )
    bad_schedule_df = pd.DataFrame(
        [
            {
                "cycle_id": "bad",
                "profile_id": "p",
                "announced_time_step": 5,
                "earliest_start_time_step": 3,
                "latest_start_time_step": 4,
                "deadline_time_step": 4,
                "priority": 0.5,
                "must_run": True,
            }
        ]
    )
    with pytest.raises(ValueError, match="announced_time_step"):
        DeferrableApplianceSimulation.from_dataframes(
            cycle_profiles=profiles_df, flexibility_schedule=bad_schedule_df
        )


# ---------------------------------------------------------------------------
# #524.3: derived_forecasts default daily_persistence, causal 24h & Day 0
# ---------------------------------------------------------------------------


def test_524_derived_forecasts_default_and_strict_past_indices():
    service = CityLearnEntityInterfaceService.__new__(CityLearnEntityInterfaceService)
    service.env = SimpleNamespace(seconds_per_time_step=900, schema={})

    # Default method is now daily_persistence (not actual_future).
    meta = service._forecast_config_meta()
    assert meta["load_pv_method"] == "daily_persistence"
    assert meta["source"] == "mixed_causal"

    # At t = 0: no past interval exists -> index is -1 (emits 0.0).
    for steps_ahead in (1, 4, 12, 24, 96):
        assert service._derived_forecast_point_index_from_steps(0, steps_ahead, 1000) == -1

    # Day 0 cold start (0 < t < 96): reads t - 1 (never t or future!).
    assert service._derived_forecast_point_index_from_steps(10, 24, 1000) == 9
    assert service._derived_forecast_point_index_from_steps(10, 96, 1000) == 9

    # Day >= 1 (t = 100, steps_per_day = 96):
    # 15m (steps_ahead=1): target=101 -> 101 - 96 = 5 <= 99.
    assert service._derived_forecast_point_index_from_steps(100, 1, 1000) == 5
    # 24h (steps_ahead=96): target=196 -> 196 - 2*96 = 4 == t - 96 (NEVER t=100!).
    assert service._derived_forecast_point_index_from_steps(100, 96, 1000) == 4
    # Exactly at t = 96, 24h reads step 0; at t = 95, 24h cold-starts to t - 1 = 94.
    assert service._derived_forecast_point_index_from_steps(96, 96, 1000) == 0
    assert service._derived_forecast_point_index_from_steps(95, 96, 1000) == 94

    # Explicit actual_future still works when configured.
    service.env.schema = {"derived_forecasts": {"load_pv_method": "actual_future"}}
    assert service._derived_forecast_point_index_from_steps(0, 1, 1000) == 1
    assert service._derived_forecast_point_index_from_steps(100, 96, 1000) == 196


def test_524_derived_forecasts_end_to_end_zero_at_t0_and_causal_at_24h():
    """On a real multi-day dataset, default derived_forecasts emit 0 at t=0 and never leak step t at 24h."""
    env = CityLearnEnv(
        str(SCHEMA_2022),
        interface="entity",
        central_agent=True,
        episode_time_steps=30,
        random_seed=0,
    )
    try:
        obs0, _ = env.reset(seed=0)
        assert obs0["meta"]["forecast_config"]["load_pv_method"] == "daily_persistence"

        b_features = env.entity_specs["tables"]["building"]["features"]
        d_features = env.entity_specs["tables"]["district"]["features"]
        for feat in b_features:
            if feat.startswith("forecast_"):
                idx = b_features.index(feat)
                assert np.allclose(obs0["tables"]["building"][:, idx], 0.0), f"t=0 leak in building {feat}"
        for feat in d_features:
            if feat.startswith("forecast_community_"):
                idx = d_features.index(feat)
                assert obs0["tables"]["district"][0, idx] == pytest.approx(0.0), f"t=0 leak in district {feat}"

        # Step to t = 25 (hourly dataset -> steps_per_day = 24): 24h forecast must read t - 24 = 1, not t = 25.
        for _ in range(25):
            obs, *_ = env.step(_zero_entity_actions(env))
        assert env.time_step == 25

        # Mutate step 25..29 in building 0 and re-read observation payload: derived forecasts must be invariant.
        b0 = env.buildings[0]
        b0.energy_simulation.non_shiftable_load[25:] = 999.0
        b0.energy_simulation.solar_generation[25:] = 999.0
        env._entity_service._forecast_dataset_cache.clear()
        obs_mut = env._entity_service.observation_payload()

        for feat in b_features:
            if feat.startswith("forecast_"):
                idx = b_features.index(feat)
                assert obs_mut["tables"]["building"][0, idx] == pytest.approx(
                    obs["tables"]["building"][0, idx], abs=1e-6
                ), f"24h/horizon derived forecast leaked step 25 in {feat}"
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Review follow-up regressions
# ---------------------------------------------------------------------------


def test_523_without_control_realized_observations_include_zero_in_bounds(tmp_path: Path):
    """*_without_control counterfactual series are excluded from agent observations and sources."""
    schema_path = _copy_minute_dataset(tmp_path, name="without_control_bounds")
    b_path = schema_path.parent / "Building_1.csv"
    df = pd.read_csv(b_path)
    df["non_shiftable_load"] = 1.5
    df["cooling_demand"] = 0.8
    df["heating_demand"] = 0.0
    df["dhw_demand"] = 0.6
    df.to_csv(b_path, index=False)

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    wc_keys = (
        "non_shiftable_load_without_control",
        "cooling_demand_without_control",
        "heating_demand_without_control",
        "dhw_demand_without_control",
    )
    for key in wc_keys:
        schema["observations"][key] = {"active": True, "shared_in_central_agent": False}
    schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")

    env = CityLearnEnv(str(schema_path), interface="flat", central_agent=True, episode_time_steps=4, random_seed=0)
    try:
        obs, _ = env.reset(seed=0)
        obs_names = set(env.observation_names[0])
        all_data = env.buildings[0]._get_observations_data(include_all=True)
        for key in wc_keys:
            assert key not in obs_names
            assert key not in all_data
        assert env.observation_space[0].contains(np.asarray(obs[0], dtype=np.float32))
    finally:
        env.close()


def test_523_deferrable_can_start_recovers_when_available_grid_power_recovers_at_step_t(tmp_path: Path):
    """When available_grid_power drops to 0 at t=0 and recovers at t=1, can_start must be 1.0 at t=1."""
    cycles = [
        {
            "cycle_id": "c1",
            "profile_id": "std",
            "earliest_start_time_step": 0,
            "latest_start_time_step": 2,
            "deadline_time_step": 3,
            "priority": 0.9,
            "must_run": True,
        }
    ]
    schema_path = _copy_minute_dataset(
        tmp_path,
        name="grid_recovery_can_start",
        with_electrical_service=True,
        with_deferrable={"cycles": cycles, "profile": [0.2, 0.2]},
    )
    dataset_dir = schema_path.parent
    b_path = dataset_dir / "Building_1.csv"
    df = pd.read_csv(b_path)
    df["non_shiftable_load"] = 0.25  # 1.0 kW
    df["solar_generation"] = 0.0
    df["cooling_demand"] = 0.0
    df["heating_demand"] = 0.0
    df["dhw_demand"] = 0.0
    df.to_csv(b_path, index=False)

    # Grid power is 0.0 kW at step 0, then recovers to 10.0 kW at step 1+.
    pd.DataFrame({"available_grid_power": [0.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]}).to_csv(
        dataset_dir / "grid_avail.csv", index=False
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema["buildings"]["Building_1"]["electrical_service"]["available_grid_power"] = {
        "filename": "grid_avail.csv",
        "column": "available_grid_power",
    }
    schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")

    env = CityLearnEnv(str(schema_path), interface="flat", central_agent=True, episode_time_steps=5, random_seed=0)
    try:
        obs0, _ = env.reset(seed=0)
        cs_ix = env.observation_names[0].index("deferrable_appliance_washer_1_can_start")
        # Step 0: available_grid_power[0] == 0.0 kW blocks start.
        assert float(obs0[0][cs_ix]) == 0.0

        obs1, *_ = env.step(_zero_flat_actions(env))
        # Step 1: available_grid_power[1] == 10.0 kW > settled_load(1.0) + start(0.8) -> can_start recovers to 1.0.
        assert float(obs1[0][cs_ix]) == 1.0
    finally:
        env.close()


def test_524_derived_forecasts_normalizes_legacy_cold_start_current_step_to_previous_step():
    """Schemas specifying legacy cold_start='current_step' report normalized 'previous_step' in metadata."""
    service = CityLearnEntityInterfaceService.__new__(CityLearnEntityInterfaceService)
    service.env = SimpleNamespace(
        seconds_per_time_step=900,
        schema={
            "derived_forecasts": {
                "load_pv_method": "daily_persistence",
                "cold_start": "current_step",
            }
        },
    )
    meta = service._forecast_config_meta()
    assert meta["cold_start"] == "previous_step"

