"""Regression suite for the post-v3.9.2 first-principles blind audit fixes (H1-H10, M1-M16, L1-L8)."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from citylearn.agents.baseline import RBCBasicPolicy, RBCCommunityPolicy, RBCSmartPolicy
from citylearn.agents.q_learning import TabularQLearning
from citylearn.agents.rbc import (
    BasicBatteryRBC,
    BasicElectricVehicleRBC_ReferenceController,
    BasicRBC,
    HourRBC,
    OptimizedRBC,
)
from citylearn.base import EpisodeTracker
from citylearn.building import Building
from citylearn.citylearn import CityLearnEnv
from citylearn.community_dataset import InventoryBattery
from citylearn.cost_function import CostFunction
from citylearn.data import CarbonIntensity, EnergySimulation, Pricing, Weather
from citylearn.energy_model import Battery, ElectricHeater, HeatPump, StorageTank
from citylearn.internal.balance_audit import BalanceAuditError, IndependentBalanceAudit
from citylearn.internal.electrical_limits import allocate_electrical_service
from citylearn.internal.physics_invariants import PhysicsInvariantError
from citylearn.multi_community import MultiCommunityEnv
from citylearn.reward_function import ComfortReward, Electric_Vehicles_Reward_Function
from citylearn.wrappers import TabularQLearningWrapper
from private_access import citylearn_env

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "data" / "datasets"


def _dataset_schema(name: str) -> dict:
    path = DATASETS / name / "schema.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    schema["root_directory"] = str(path.parent)
    return schema


def _zero_entity_action(env: CityLearnEnv) -> dict:
    return {
        "tables": {
            key: np.zeros(space.shape, dtype=space.dtype)
            for key, space in env.action_space["tables"].spaces.items()
        }
    }


def _write_basic_csvs(
    directory: Path,
    n: int,
    *,
    nsl=1.0,
    outage=None,
    building_filename: str = "b.csv",
    dt_sec: int = 3600,
) -> None:
    nsl_arr = [nsl] * n if isinstance(nsl, (int, float)) else list(nsl)
    b_dict = {
        "month": [1] * n,
        "hour": [((i * dt_sec) // 3600) % 24 + 1 for i in range(n)],
        "day_type": [1] * n,
        "daylight_savings_status": [0] * n,
        "indoor_dry_bulb_temperature": [22.0] * n,
        "average_unmet_cooling_setpoint_difference": [0.0] * n,
        "indoor_relative_humidity": [50.0] * n,
        "non_shiftable_load": nsl_arr,
        "dhw_demand": [0.0] * n,
        "cooling_demand": [0.0] * n,
        "heating_demand": [0.0] * n,
        "solar_generation": [0.0] * n,
    }
    if dt_sec < 3600:
        b_dict["minutes"] = [((i * dt_sec) % 3600) // 60 for i in range(n)]
        b_dict["seconds"] = [(i * dt_sec) % 60 for i in range(n)]
    if outage is not None:
        b_dict["power_outage"] = list(outage)
    pd.DataFrame(b_dict).to_csv(directory / building_filename, index=False)
    pd.DataFrame(
        {
            "outdoor_dry_bulb_temperature": [20.0] * n,
            "outdoor_relative_humidity": [50.0] * n,
            "diffuse_solar_irradiance": [0.0] * n,
            "direct_solar_irradiance": [0.0] * n,
            "outdoor_dry_bulb_temperature_predicted_1": [20.0] * n,
            "outdoor_dry_bulb_temperature_predicted_2": [20.0] * n,
            "outdoor_dry_bulb_temperature_predicted_3": [20.0] * n,
            "outdoor_relative_humidity_predicted_1": [50.0] * n,
            "outdoor_relative_humidity_predicted_2": [50.0] * n,
            "outdoor_relative_humidity_predicted_3": [50.0] * n,
            "diffuse_solar_irradiance_predicted_1": [0.0] * n,
            "diffuse_solar_irradiance_predicted_2": [0.0] * n,
            "diffuse_solar_irradiance_predicted_3": [0.0] * n,
            "direct_solar_irradiance_predicted_1": [0.0] * n,
            "direct_solar_irradiance_predicted_2": [0.0] * n,
            "direct_solar_irradiance_predicted_3": [0.0] * n,
        }
    ).to_csv(directory / "w.csv", index=False)
    pd.DataFrame({"carbon_intensity": [0.2] * n}).to_csv(directory / "c.csv", index=False)
    pd.DataFrame(
        {
            "electricity_pricing": [0.2] * n,
            "electricity_pricing_predicted_1": [0.2] * n,
            "electricity_pricing_predicted_2": [0.2] * n,
            "electricity_pricing_predicted_3": [0.2] * n,
        }
    ).to_csv(directory / "p.csv", index=False)


def test_h1_dynamic_topology_rejoined_bess_preserves_fade_and_single_nominal_capacity():
    schema = _dataset_schema("citylearn_three_phase_dynamic_topology_demo")
    schema["simulation_start_time_step"] = 0
    schema["simulation_end_time_step"] = 15
    for bname in list(schema["buildings"]):
        if bname not in ("Building_1", "Building_2", "Building_3"):
            del schema["buildings"][bname]
            continue
        bcfg = schema["buildings"][bname]
        bcfg["include"] = True
        bcfg["electrical_storage"] = copy.deepcopy(schema["buildings"]["Building_1"]["electrical_storage"])
        bcfg["electrical_storage"]["attributes"]["capacity_loss_coefficient"] = 1e-3
        bcfg["electrical_storage"]["attributes"]["initial_soc"] = 0.5
    schema["topology_events"] = [
        {"id": "rm_b3", "time_step": 5, "operation": "remove_member", "target_member_id": "Building_3"},
        {"id": "add_b3", "time_step": 9, "operation": "add_member", "target_member_id": "Building_3"},
    ]
    env = citylearn_env(schema, physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        while not env.terminated:
            acts = _zero_entity_action(env)
            feats = env.entity_specs["actions"]["building"]["features"]
            if "electrical_storage" in feats and "building" in acts["tables"]:
                step_idx = int(env.time_step)
                acts["tables"]["building"][:, feats.index("electrical_storage")] = 0.8 if step_idx % 2 == 0 else -0.8
            env.step(acts)

        kpi = env.evaluate_v2(include_business_as_usual=False, include_battery_health_audit=True)
        hist_b3 = env._topology_service.historical_storages("Building_3")
        assert len(hist_b3) == 2
        assert hist_b3[1].degraded_capacity < hist_b3[0].degraded_capacity < hist_b3[0].capacity

        b3_rows = kpi[kpi["name"] == "Building_3"].set_index("cost_function")["value"]
        throughput = float(b3_rows["building_battery_total_throughput_kwh"])
        efc = float(b3_rows["building_battery_health_equivalent_full_cycles_count"])
        fade = float(b3_rows["building_battery_health_capacity_fade_ratio"])
        single_cap = float(hist_b3[0].capacity)
        assert efc == pytest.approx(throughput / (2.0 * single_cap), rel=1e-6)
        assert fade == pytest.approx((single_cap - float(hist_b3[1].degraded_capacity)) / single_cap, rel=1e-6)
        assert kpi.attrs["_battery_nominal_capacity_kwh"]["control"] == pytest.approx(3.0 * single_cap, rel=1e-6)
    finally:
        env.close()


def test_h2_and_h3_disjoint_ev_carryover_boundary_departure_and_pre_window_arrival_soc(tmp_path: Path):
    _write_basic_csvs(tmp_path, 20, building_filename="Building_1.csv")
    pd.DataFrame(
        {
            "electric_vehicle_charger_state": [1] * 10 + [0] * 10,
            "electric_vehicle_id": ["EV1"] * 10 + ["nan"] * 10,
            "electric_vehicle_departure_time": [10 - i for i in range(10)] + [-1] * 10,
            "electric_vehicle_required_soc_departure": [0.8] * 10 + [-1.0] * 10,
            "electric_vehicle_estimated_arrival_time": [-1] * 20,
            "electric_vehicle_estimated_soc_arrival": [0.5] + [-1.0] * 19,
        }
    ).to_csv(tmp_path / "ch1.csv", index=False)
    schema = {
        "random_seed": 0,
        "root_directory": str(tmp_path),
        "central_agent": True,
        "simulation_start_time_step": 0,
        "simulation_end_time_step": 19,
        "episode_time_steps": 10,
        "seconds_per_time_step": 3600,
        "episode_split_boundary": "disjoint",
        "ev_soc_carryover": True,
        "observations": {
            "hour": {"active": True, "shared_in_central_agent": True},
            "non_shiftable_load": {"active": True, "shared_in_central_agent": False},
            "net_electricity_consumption": {"active": True, "shared_in_central_agent": False},
            "electric_vehicle_soc": {"active": True, "shared_in_central_agent": False},
        },
        "actions": {"electric_vehicle_storage": {"active": True}},
        "agent": {"type": "citylearn.agents.base.Agent", "attributes": {}},
        "reward_function": {"type": "citylearn.reward_function.RewardFunction", "attributes": {}},
        "buildings": {
            "Building_1": {
                "include": True,
                "energy_simulation": "Building_1.csv",
                "weather": "w.csv",
                "carbon_intensity": "c.csv",
                "pricing": "p.csv",
                "chargers": {
                    "c1": {
                        "type": "citylearn.electric_vehicle_charger.Charger",
                        "attributes": {
                            "nominal_power": 7.0,
                            "max_charging_power": 7.0,
                            "max_discharging_power": 0.0,
                            "efficiency": 1.0,
                        },
                        "charger_simulation": "ch1.csv",
                    }
                },
            }
        },
        "electric_vehicles_def": {
            "EV1": {
                "include": True,
                "battery": {
                    "type": "citylearn.energy_model.Battery",
                    "attributes": {"capacity": 40.0, "nominal_power": 11.0, "initial_soc": 0.5, "efficiency": 1.0},
                },
            }
        },
    }
    env = citylearn_env(copy.deepcopy(schema), physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        while not env.terminated:
            env.step([[0.0]])
        df0 = env.evaluate_v2(include_business_as_usual=True)
        dist = df0[df0["name"] == "District"].set_index("cost_function")["value"]
        assert float(dist["district_ev_events_departure_count"]) == pytest.approx(1.0)
        assert float(dist["district_ev_departure_audit_departures_count"]) == pytest.approx(1.0)
        bau_kpis = env.run_business_as_usual_baseline().kpis_v2
        bau_dist = bau_kpis[bau_kpis["name"] == "District"].set_index("cost_function")["value"]
        assert float(bau_dist["district_ev_events_departure_count"]) == pytest.approx(1.0)
    finally:
        env.close()

    # H3: pre-window state=2 row 9 supplies estimated_soc_arrival=0.20 at ep1 step 0 (row 10).
    pd.DataFrame(
        {
            "electric_vehicle_charger_state": [0] * 9 + [2] + [1] * 6 + [0] * 4,
            "electric_vehicle_id": ["nan"] * 9 + ["EV1"] * 7 + ["nan"] * 4,
            "electric_vehicle_departure_time": [-1] * 9 + [7, 6, 5, 4, 3, 2, 1] + [-1] * 4,
            "electric_vehicle_required_soc_departure": [-1.0] * 9 + [0.8] * 7 + [-1.0] * 4,
            "electric_vehicle_estimated_arrival_time": [-1] * 9 + [1] + [-1] * 10,
            "electric_vehicle_estimated_soc_arrival": [-1.0] * 9 + [0.2] + [-1.0] * 10,
        }
    ).to_csv(tmp_path / "ch1.csv", index=False)
    env2 = citylearn_env(copy.deepcopy(schema), physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        env2.reset(seed=0)
        while not env2.terminated:
            env2.step([[0.0]])
        env2.reset()
        while not env2.terminated:
            env2.step([[0.0]])
        assert float(env2.electric_vehicles[0].battery.soc[0]) == pytest.approx(0.20, abs=1e-6)
    finally:
        env2.close()


def test_h4_and_l2_battery_soc_clamps_and_float32_upper_bound():
    et = EpisodeTracker(0, 9)
    et.next_episode(10, False, False, 0)
    ib = InventoryBattery(
        capacity=40.0,
        max_charge_kw=7.0,
        max_discharge_kw=7.0,
        min_soc=0.20,
        max_soc=0.85,
        initial_soc=0.50,
        seconds_per_time_step=3600,
        episode_tracker=et,
    )
    ib.reset()
    ib.force_set_soc(0.95)
    assert float(ib.soc[0]) <= 0.85
    assert float(ib.soc[0]) == pytest.approx(0.85, abs=1e-6)
    ib.force_set_soc(0.05)
    # Sub-reserve arrivals preserve actual SOC without inventing free energy (#179).
    assert float(ib.soc[0]) == pytest.approx(0.05, abs=1e-6)

    # L2: Battery.charge never rounds 1 ULP above degraded_capacity in float32.
    bat = Battery(
        capacity=1000.0,
        nominal_power=1000.0,
        capacity_loss_coefficient=0.05,
        loss_coefficient=0.0,
        initial_soc=0.5,
        seconds_per_time_step=3600,
        episode_tracker=et,
        capacity_power_curve=[[0.0, 1.0], [1.0, 1.0]],
        power_efficiency_curve=[[0.0, 0.9], [1.0, 0.9]],
    )
    bat.reset()
    for t in range(9):
        bat.charge(500.0 if t % 2 == 0 else -500.0)
        bat.next_time_step()
    bat.charge(500.0)
    assert float(bat.soc[9]) * float(bat.capacity) <= float(bat.degraded_capacity)


def test_h5_lstm_dynamics_building_applies_hvac_action_on_lookback_step():
    schema = _dataset_schema("baeda_3dem")
    schema["episode_time_steps"] = 16
    schema["central_agent"] = True
    for bname, bcfg in schema["buildings"].items():
        bcfg["include"] = bname == "Building_2"

    e0 = citylearn_env(copy.deepcopy(schema), physics_invariant_checks=True, export_kpis_on_episode_end=False)
    e1 = citylearn_env(copy.deepcopy(schema), physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        e0.reset(seed=0)
        e1.reset(seed=0)
        b0, b1 = e0.buildings[0], e1.buildings[0]
        for _ in range(13):
            act0 = np.zeros(len(b0.active_actions), dtype="float32")
            act1 = np.zeros(len(b1.active_actions), dtype="float32")
            for idx, name in enumerate(b0.active_actions):
                if "cooling" in name:
                    act1[idx] = 1.0
            e0.step([act0])
            e1.step([act1])
        # Step 12 == lookback: cooling action 0 vs 1 must diverge immediately on step 12.
        assert float(b0.cooling_demand[12]) == pytest.approx(0.0, abs=1e-6)
        assert float(b1.cooling_demand[12]) > float(b0.cooling_demand_without_partial_load[12])
        assert float(b1.indoor_dry_bulb_temperature[12]) < float(b0.indoor_dry_bulb_temperature[12])
    finally:
        e0.close()
        e1.close()


def test_h6_and_l3_float32_available_nominal_power_and_reset_outage_thermal_clip(tmp_path: Path):
    et = EpisodeTracker(0, 3)
    et.next_episode(4, False, False, 0)
    hp = HeatPump(
        nominal_power=10.3,
        efficiency=0.25,
        target_cooling_temperature=7.0,
        target_heating_temperature=50.0,
        seconds_per_time_step=3600,
        episode_tracker=et,
    )
    hp.reset()
    max_out = hp.get_max_output_power(25.0, heating=False)
    hp.update_electricity_consumption(hp.get_input_power(max_out, 25.0, heating=False))
    assert hp.available_nominal_power >= 0.0

    n = 4
    weather = Weather(
        outdoor_dry_bulb_temperature=[10.0] * n,
        outdoor_relative_humidity=[50.0] * n,
        diffuse_solar_irradiance=[0.0] * n,
        direct_solar_irradiance=[0.0] * n,
        outdoor_dry_bulb_temperature_predicted_1=[10.0] * n,
        outdoor_dry_bulb_temperature_predicted_2=[10.0] * n,
        outdoor_dry_bulb_temperature_predicted_3=[10.0] * n,
        outdoor_relative_humidity_predicted_1=[50.0] * n,
        outdoor_relative_humidity_predicted_2=[50.0] * n,
        outdoor_relative_humidity_predicted_3=[50.0] * n,
        diffuse_solar_irradiance_predicted_1=[0.0] * n,
        diffuse_solar_irradiance_predicted_2=[0.0] * n,
        diffuse_solar_irradiance_predicted_3=[0.0] * n,
        direct_solar_irradiance_predicted_1=[0.0] * n,
        direct_solar_irradiance_predicted_2=[0.0] * n,
        direct_solar_irradiance_predicted_3=[0.0] * n,
    )
    sim = EnergySimulation(
        month=[1] * n,
        hour=[1, 2, 3, 4],
        day_type=[1] * n,
        daylight_savings_status=[0] * n,
        indoor_dry_bulb_temperature=[20.0] * n,
        average_unmet_cooling_setpoint_difference=[0.0] * n,
        indoor_relative_humidity=[50.0] * n,
        non_shiftable_load=[0.0] * n,
        dhw_demand=[1.0] * n,
        cooling_demand=[0.0] * n,
        heating_demand=[100.0] * n,
        solar_generation=[0.0] * n,
    )
    shared_eh = ElectricHeater(nominal_power=10.3, efficiency=0.9, seconds_per_time_step=3600, episode_tracker=et)
    b_shared = Building(
        energy_simulation=sim,
        weather=weather,
        observation_metadata={"hour": True, "net_electricity_consumption": True},
        action_metadata={},
        name="Building_1",
        carbon_intensity=CarbonIntensity([0.2] * n),
        pricing=Pricing([0.2] * n, [0.2] * n, [0.2] * n, [0.2] * n),
        heating_device=shared_eh,
        dhw_device=shared_eh,
        heating_storage=StorageTank(capacity=0.0, seconds_per_time_step=3600, episode_tracker=et),
        dhw_storage=StorageTank(capacity=0.0, seconds_per_time_step=3600, episode_tracker=et),
        seconds_per_time_step=3600,
        episode_tracker=et,
    )
    b_shared.reset()
    b_shared.next_time_step()
    b_shared.apply_actions()
    assert float(b_shared.energy_from_dhw_device[0]) >= 0.0
    assert float(b_shared.energy_from_dhw_device[1]) >= 0.0

    # L3: reset() with power_outage[0]=1 clips energy_from_cooling_device[0] to 0.0.
    _write_basic_csvs(tmp_path, n, nsl=2.0, outage=[1, 0, 0, 0])
    b_df = pd.read_csv(tmp_path / "b.csv")
    b_df["cooling_demand"] = [5.0] * n
    b_df.to_csv(tmp_path / "b.csv", index=False)
    sc = {
        "random_seed": 0,
        "root_directory": str(tmp_path),
        "central_agent": True,
        "simulation_start_time_step": 0,
        "simulation_end_time_step": n - 1,
        "episode_time_steps": n,
        "seconds_per_time_step": 3600,
        "observations": {
            "hour": {"active": True, "shared_in_central_agent": True},
            "net_electricity_consumption": {"active": False, "shared_in_central_agent": False},
        },
        "actions": {},
        "agent": {"type": "citylearn.agents.base.Agent", "attributes": {}},
        "reward_function": {"type": "citylearn.reward_function.RewardFunction", "attributes": {}},
        "buildings": {
            "Building_1": {
                "include": True,
                "energy_simulation": "b.csv",
                "weather": "w.csv",
                "carbon_intensity": "c.csv",
                "pricing": "p.csv",
                "power_outage": {"simulate_power_outage": True},
                "cooling_device": {
                    "type": "citylearn.energy_model.HeatPump",
                    "attributes": {
                        "nominal_power": 10.0,
                        "efficiency": 0.25,
                        "target_cooling_temperature": 7.0,
                        "target_heating_temperature": 50.0,
                    },
                },
            }
        },
    }
    env_out = citylearn_env(sc, physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        env_out.reset(seed=0)
        assert float(env_out.buildings[0].cooling_device.electricity_consumption_at(0)) == 0.0
        assert float(env_out.buildings[0].energy_from_cooling_device[0]) == 0.0
    finally:
        env_out.close()


def test_h7_m8_and_m11_flat_robustness_asset_telemetry_space_and_decentralized_shared_targets(tmp_path: Path):
    s_rob = _dataset_schema("citylearn_challenge_2022_phase_all_robustness")
    s_rob["simulation_start_time_step"] = 0
    s_rob["simulation_end_time_step"] = 98
    env_f = citylearn_env(
        copy.deepcopy(s_rob), interface="flat", physics_invariant_checks=True, export_kpis_on_episode_end=False
    )
    env_e = citylearn_env(
        copy.deepcopy(s_rob), interface="entity", physics_invariant_checks=True, export_kpis_on_episode_end=False
    )
    try:
        obs_f, _ = env_f.reset(seed=0)
        obs_e, _ = env_e.reset(seed=0)
        for step in range(96):
            obs_f, *_ = env_f.step([np.zeros(sp.shape, dtype="float32") for sp in env_f.action_space])
            obs_e, *_ = env_e.step(_zero_entity_action(env_e))
            if step == 23:
                assert env_f.flat_observation_space[0].contains(np.asarray(obs_f[0], dtype=np.float32))
        soc_idx_f = env_f.observation_names[0].index("electrical_storage_soc")
        soc_idx_e = env_e.entity_specs["tables"]["storage"]["features"].index("soc")
        assert float(obs_e["tables"]["storage"][0, soc_idx_e]) == pytest.approx(-9999.0)
        assert float(obs_f[0][soc_idx_f]) == pytest.approx(-9999.0)
    finally:
        env_f.close()
        env_e.close()

    # M11: decentralized flat (central_agent=False) allows targeting Building_2 on shared_in_central_agent=True obs.
    src = DATASETS / "citylearn_challenge_2022_phase_all_robustness"
    for item in src.iterdir():
        if item.is_file():
            shutil.copy2(item, tmp_path / item.name)
    ev_df = pd.read_csv(tmp_path / "robustness_events.csv")
    row = ev_df.iloc[0].to_dict()
    row.update(
        {
            "event_id": "shared_b2_temp",
            "module": "observation",
            "target_type": "building",
            "target_id": "Building_2",
            "target_feature": "outdoor_dry_bulb_temperature",
            "start_time_step": 0,
            "end_time_step": 3,
            "mode": "bias",
            "value": 5.0,
        }
    )
    pd.DataFrame([row])[ev_df.columns].to_csv(tmp_path / "robustness_events.csv", index=False)
    sc_dec = json.loads((tmp_path / "schema.json").read_text(encoding="utf-8"))
    sc_dec["root_directory"] = str(tmp_path)
    sc_dec["interface"] = "flat"
    sc_dec["central_agent"] = False
    sc_dec["simulation_start_time_step"] = 0
    sc_dec["simulation_end_time_step"] = 4
    env_dec = citylearn_env(sc_dec, physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        obs_dec, _ = env_dec.reset(seed=0)
        idx0 = env_dec.observation_names[0].index("outdoor_dry_bulb_temperature")
        idx1 = env_dec.observation_names[1].index("outdoor_dry_bulb_temperature")
        assert float(obs_dec[1][idx1] - obs_dec[0][idx0]) == pytest.approx(5.0, abs=1e-4)
    finally:
        env_dec.close()


def test_h8_and_m7_terminal_power_outage_and_deferrable_must_start_now(tmp_path: Path):
    n = 6
    _write_basic_csvs(tmp_path, n, outage=[0] * (n - 1) + [1])
    pd.DataFrame(
        {"profile_id": ["p1"], "duration_steps": [2], "total_energy_kwh": [2.0], "load_profile": ["[1.0, 1.0]"]}
    ).to_csv(tmp_path / "cp.csv", index=False)
    pd.DataFrame(
        {
            "cycle_id": ["c1"],
            "profile_id": ["p1"],
            "earliest_start_time_step": [4],
            "latest_start_time_step": [5],
            "deadline_time_step": [9],
            "priority": [1.0],
            "must_run": [False],
        }
    ).to_csv(tmp_path / "fs.csv", index=False)
    base_sc = {
        "random_seed": 0,
        "root_directory": str(tmp_path),
        "central_agent": False,
        "simulation_start_time_step": 0,
        "simulation_end_time_step": n - 1,
        "episode_time_steps": n,
        "seconds_per_time_step": 3600,
        "observations": {
            "hour": {"active": True, "shared_in_central_agent": True},
            "net_electricity_consumption": {"active": False, "shared_in_central_agent": False},
            "power_outage": {"active": True, "shared_in_central_agent": False},
            "charging_building_headroom_kw": {"active": True, "shared_in_central_agent": False},
            "charging_building_export_headroom_kw": {"active": True, "shared_in_central_agent": False},
        },
        "actions": {"electrical_storage": {"active": True}, "deferrable_appliance": {"active": True}},
        "agent": {"type": "citylearn.agents.base.Agent", "attributes": {}},
        "reward_function": {"type": "citylearn.reward_function.RewardFunction", "attributes": {}},
        "buildings": {
            "Building_1": {
                "include": True,
                "energy_simulation": "b.csv",
                "weather": "w.csv",
                "carbon_intensity": "c.csv",
                "pricing": "p.csv",
                "power_outage": {"simulate_power_outage": True},
                "electrical_storage": {
                    "type": "citylearn.energy_model.Battery",
                    "attributes": {"capacity": 20.0, "nominal_power": 5.0, "initial_soc": 0.5},
                },
                "electrical_service": {
                    "mode": "single_phase",
                    "limits": {"total": {"import_kw": 10.0, "export_kw": 10.0}},
                    "expose_observations": True,
                },
                "deferrable_appliances": {
                    "d1": {
                        "type": "citylearn.energy_model.DeferrableAppliance",
                        "cycle_profiles_file": "cp.csv",
                        "flexibility_schedule_file": "fs.csv",
                    }
                },
            }
        },
    }
    sc_ent = copy.deepcopy(base_sc)
    sc_ent["interface"] = "entity"
    sc_ent["observation_bundles"] = {"entity_core_electrical": True}
    env_e = citylearn_env(sc_ent, physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        env_e.reset(seed=0)
        while not env_e.terminated:
            obs_e, *_ = env_e.step(_zero_entity_action(env_e))
        assert env_e.buildings[0].power_outage is True
        bf = env_e.entity_specs["tables"]["building"]["features"]
        sf = env_e.entity_specs["tables"]["storage"]["features"]
        df = env_e.entity_specs["tables"]["deferrable_appliance"]["features"]
        assert float(obs_e["tables"]["building"][0, bf.index("power_outage")]) == 1.0
        assert float(obs_e["tables"]["building"][0, bf.index("building_import_headroom_kw")]) == 0.0
        assert float(obs_e["tables"]["building"][0, bf.index("building_export_headroom_kw")]) == 0.0
        assert float(obs_e["tables"]["building"][0, bf.index("flexible_charge_power_capacity_kw")]) == 0.0
        assert float(obs_e["tables"]["storage"][0, sf.index("available_charge_power_kw")]) == 0.0
        assert float(obs_e["tables"]["deferrable_appliance"][0, df.index("hours_until_latest_start")]) == 0.0
        assert float(obs_e["tables"]["deferrable_appliance"][0, df.index("must_start_now")]) == 1.0
    finally:
        env_e.close()

    sc_flt = copy.deepcopy(base_sc)
    sc_flt["interface"] = "flat"
    env_f = citylearn_env(sc_flt, physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        env_f.reset(seed=0)
        while not env_f.terminated:
            obs_f, *_ = env_f.step([np.zeros(sp.shape, dtype=sp.dtype) for sp in env_f.action_space])
        names = env_f.observation_names[0]
        assert float(obs_f[0][names.index("power_outage")]) == 1.0
        assert float(obs_f[0][names.index("charging_building_headroom_kw")]) == 0.0
        assert float(obs_f[0][names.index("charging_building_export_headroom_kw")]) == 0.0
    finally:
        env_f.close()


@pytest.mark.parametrize("agent_cls", [BasicRBC, OptimizedRBC, BasicBatteryRBC])
def test_h9_m14_and_l8_rbc_ev_safety_thermal_storage_and_hour_validation(agent_cls):
    schema = _dataset_schema("citylearn_challenge_2022_phase_all_plus_evs")
    env = citylearn_env(
        schema,
        buildings=["Building_1", "Building_4"],
        episode_time_steps=24,
        interface="flat",
        physics_invariant_checks=True,
        export_kpis_on_episode_end=False,
    )
    try:
        agent = agent_cls(env)
        obs, _ = env.reset(seed=0)
        ev_idx = env.action_names[0].index("electric_vehicle_storage_charger_1_1")
        ev_actions = []
        while not env.terminated:
            acts = agent.predict(obs, deterministic=True)
            ev_actions.append(float(acts[0][ev_idx]))
            obs, *_ = env.step(acts)
        assert min(ev_actions) >= 0.0
        assert float(sum(env.buildings[0].chargers_electricity_consumption)) >= 0.0
    finally:
        env.close()

    if agent_cls is BasicRBC:
        s_2020 = _dataset_schema("citylearn_challenge_2020_climate_zone_1")
        e_2020 = citylearn_env(
            s_2020, buildings=["Building_1"], episode_time_steps=4, export_kpis_on_episode_end=False
        )
        try:
            ref = BasicElectricVehicleRBC_ReferenceController(e_2020)
            assert "cooling_storage" in ref.action_map[0]
            no_hour = HourRBC(e_2020, action_map={a: {h: 0.0 for h in range(1, 25)} for a in e_2020.action_names[0]})
            no_hour.observation_names = [["month"]]
            with pytest.raises(ValueError, match="requires the 'hour' observation"):
                no_hour.predict([[1.0]])
        finally:
            e_2020.close()


def test_h10_and_m13_ev_reward_dc_units_departure_continuity_and_comfort_boundary():
    rf = Electric_Vehicles_Reward_Function({"central_agent": False}, version=2)
    # Continuous departure proximity across (-0.10, +0.10] while keeping exact 110.0 at 0.80.
    vals = []
    for soc_val in (0.799, 0.800, 0.850):
        vals.append(
            rf.calculate_ev_penalty(
                {
                    "net_electricity_consumption": 0.0,
                    "electric_vehicles_chargers_dict": {
                        "c1": {
                            "connected": True,
                            "previous_battery_soc": 0.70,
                            "battery_soc": soc_val,
                            "battery_capacity": 40.0,
                            "degraded_battery_capacity": 40.0,
                            "min_capacity": 0.0,
                            "last_charged_kwh": 4.6,
                            "last_charged_dc_kwh": 4.0,
                            "energy_init_dc_kwh": 28.0,
                            "charger_electricity_consumption_kwh": 0.0,
                            "required_soc": 0.80,
                            "hours_until_departure": 0.0,
                            "max_charging_power": 7.0,
                            "max_discharging_power": 0.0,
                        }
                    },
                },
                0.0,
            )
        )
    assert vals[0] == pytest.approx(109.0, abs=1e-4)
    assert vals[1] == pytest.approx(110.0, abs=1e-4)
    assert vals[2] == pytest.approx(60.0, abs=1e-4)

    # DC battery_limits check: 36 kWh DC + 4.44 kWh AC (== 4.0 kWh DC at 0.90 eff) does not exceed 40 kWh DC.
    no_limit_pen = rf.calculate_ev_penalty(
        {
            "net_electricity_consumption": 4.44,
            "electric_vehicles_chargers_dict": {
                "c1": {
                    "connected": True,
                    "previous_battery_soc": 0.90,
                    "battery_soc": 1.00,
                    "battery_capacity": 40.0,
                    "degraded_battery_capacity": 40.0,
                    "min_capacity": 0.0,
                    "last_charged_kwh": 4.44,
                    "last_charged_dc_kwh": 4.0,
                    "energy_init_dc_kwh": 36.0,
                    "charger_electricity_consumption_kwh": 4.44,
                    "required_soc": None,
                    "hours_until_departure": -1.0,
                    "max_charging_power": 7.0,
                    "max_discharging_power": 0.0,
                }
            },
        },
        0.0,
    )
    assert no_limit_pen == pytest.approx(0.0, abs=1e-6)

    # M13: ComfortReward upper comfort boundary in hvac_mode=3 is continuous (linear -2.0 at T=26.0, not -4.0).
    cr = ComfortReward({"central_agent": False}, band=2.0, lower_exponent=2.0, higher_exponent=2.0)
    c_vals = [
        cr.calculate(
            [
                {
                    "indoor_dry_bulb_temperature": temp,
                    "indoor_dry_bulb_temperature_cooling_set_point": 24.0,
                    "indoor_dry_bulb_temperature_heating_set_point": 20.0,
                    "hvac_mode": 3,
                    "comfort_band": 2.0,
                    "heating_demand": 0.0,
                    "cooling_demand": 1.0,
                }
            ]
        )[0]
        for temp in (25.9999, 26.0, 26.0001)
    ]
    assert c_vals[0] == pytest.approx(-1.9999, abs=1e-4)
    assert c_vals[1] == pytest.approx(-2.0, abs=1e-6)
    assert c_vals[2] == pytest.approx(-(2.0001**2), abs=1e-4)


def test_m1_physics_invariants_and_balance_audit_detect_tampered_standby_loss(tmp_path: Path):
    _write_basic_csvs(tmp_path, 4, nsl=2.0)
    sc = {
        "random_seed": 0,
        "root_directory": str(tmp_path),
        "central_agent": True,
        "simulation_start_time_step": 0,
        "simulation_end_time_step": 3,
        "episode_time_steps": 4,
        "seconds_per_time_step": 3600,
        "observations": {
            "hour": {"active": True, "shared_in_central_agent": True},
            "net_electricity_consumption": {"active": False, "shared_in_central_agent": False},
        },
        "actions": {"electrical_storage": {"active": True}},
        "agent": {"type": "citylearn.agents.base.Agent", "attributes": {}},
        "reward_function": {"type": "citylearn.reward_function.RewardFunction", "attributes": {}},
        "buildings": {
            "Building_1": {
                "include": True,
                "energy_simulation": "b.csv",
                "weather": "w.csv",
                "carbon_intensity": "c.csv",
                "pricing": "p.csv",
                "electrical_storage": {
                    "type": "citylearn.energy_model.Battery",
                    "attributes": {"capacity": 20.0, "nominal_power": 5.0, "initial_soc": 0.8, "loss_coefficient": 0.05},
                },
            }
        },
    }
    env = citylearn_env(copy.deepcopy(sc), physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        bat = env.buildings[0].electrical_storage
        env.step([[0.0]])
        orig_next = bat.next_time_step

        def _tampered_next():
            orig_next()
            t_cur = bat.time_step
            ev = bat.energy_provenance_events[-1]
            bat._StorageDevice__soc[t_cur] = np.float32(0.5 * (ev["before"] / bat.capacity))
            ev["after"] = float(bat.soc[t_cur]) * float(bat.capacity)

        bat.next_time_step = _tampered_next
        env.step([[0.0]])
        bat.next_time_step = orig_next
        with pytest.raises(PhysicsInvariantError, match="standby"):
            env.step([[0.0]])
    finally:
        env.close()

    env2 = citylearn_env(copy.deepcopy(sc), physics_invariant_checks=False, export_kpis_on_episode_end=False)
    try:
        env2.reset(seed=0)
        bat2 = env2.buildings[0].electrical_storage
        with pytest.raises(BalanceAuditError, match="standby loss"):
            with IndependentBalanceAudit(env2) as audit:
                env2.step([[0.0]])
                orig_next2 = bat2.next_time_step

                def _tampered_next2():
                    orig_next2()
                    t_cur = bat2.time_step
                    ev = bat2.energy_provenance_events[-1]
                    bat2._StorageDevice__soc[t_cur] = np.float32(0.5 * (ev["before"] / bat2.capacity))
                    ev["after"] = float(bat2.soc[t_cur]) * float(bat2.capacity)

                bat2.next_time_step = _tampered_next2
                env2.step([[0.0]])
                bat2.next_time_step = orig_next2
                env2.step([[0.0]])
                audit.finish()
    finally:
        env2.close()


def test_m2_m3_and_m4_ev_topoff_feasibility_escalator_headroom_and_double_booking(tmp_path: Path):
    n = 4
    _write_basic_csvs(tmp_path, n, nsl=1.0)
    pd.DataFrame(
        {
            "electric_vehicle_charger_state": [2, 1, 1, 0],
            "electric_vehicle_id": ["EV1", "EV1", "EV1", "nan"],
            "electric_vehicle_departure_time": [3, 2, 1, -1],
            "electric_vehicle_required_soc_departure": [1.0, 1.0, 1.0, -1.0],
            "electric_vehicle_estimated_arrival_time": [1, -1, -1, -1],
            "electric_vehicle_estimated_soc_arrival": [0.975, -1.0, -1.0, -1.0],
        }
    ).to_csv(tmp_path / "ch_top.csv", index=False)
    sc_top = {
        "random_seed": 0,
        "root_directory": str(tmp_path),
        "central_agent": True,
        "simulation_start_time_step": 0,
        "simulation_end_time_step": n - 1,
        "episode_time_steps": n,
        "seconds_per_time_step": 3600,
        "observations": {
            "hour": {"active": True, "shared_in_central_agent": True},
            "net_electricity_consumption": {"active": False, "shared_in_central_agent": False},
        },
        "actions": {"electric_vehicle_storage": {"active": True}},
        "agent": {"type": "citylearn.agents.base.Agent", "attributes": {}},
        "reward_function": {"type": "citylearn.reward_function.RewardFunction", "attributes": {}},
        "buildings": {
            "Building_1": {
                "include": True,
                "energy_simulation": "b.csv",
                "weather": "w.csv",
                "carbon_intensity": "c.csv",
                "pricing": "p.csv",
                "electrical_service": {"mode": "single_phase", "limits": {"total": {"import_kw": 2.5, "export_kw": 2.5}}},
                "chargers": {
                    "c1": {
                        "type": "citylearn.electric_vehicle_charger.Charger",
                        "attributes": {
                            "nominal_power": 11.0,
                            "max_charging_power": 11.0,
                            "min_charging_power": 3.0,
                            "max_discharging_power": 0.0,
                            "efficiency": 1.0,
                        },
                        "charger_simulation": "ch_top.csv",
                    }
                },
            }
        },
        "electric_vehicles_def": {
            "EV1": {
                "include": True,
                "battery": {
                    "type": "citylearn.energy_model.Battery",
                    "attributes": {
                        "capacity": 40.0,
                        "nominal_power": 11.0,
                        "initial_soc": 0.975,
                        "efficiency": 1.0,
                        "loss_coefficient": 0.0,
                    },
                },
            }
        },
    }
    env_top = citylearn_env(sc_top, physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        env_top.reset(seed=0)
        while not env_top.terminated:
            env_top.step([[1.0]])
        kpis = env_top.evaluate_v2(include_business_as_usual=False)
        dist = kpis[kpis["name"] == "District"].set_index("cost_function")["value"]
        assert float(dist["district_ev_events_departure_met_count"]) == 1.0
        assert float(dist["district_ev_events_departure_target_feasible_count"]) == 1.0
        assert float(dist["district_ev_departure_audit_target_feasible_count"]) == 1.0
    finally:
        env_top.close()

    # M3: Escalator normal_power included in headroom observation space bounds.
    pd.DataFrame(
        {
            "time_step": list(range(n)),
            "passengers_from_trains_15min": [10.0] * n,
            "background_pedestrians_15min": [0.0] * n,
            "passengers_expected_15min": [10.0] * n,
            "people_detected": [1.0] * n,
            "arriving_trains": [0.0] * n,
            "departing_trains": [0.0] * n,
            "minutes_to_next_train": [5.0] * n,
            "available": [1] * n,
        }
    ).to_csv(tmp_path / "esc1.csv", index=False)
    sc_esc = copy.deepcopy(sc_top)
    sc_esc["observations"]["charging_building_headroom_kw"] = {"active": True, "shared_in_central_agent": False}
    sc_esc["actions"]["escalator"] = {"active": True}
    sc_esc["buildings"]["Building_1"]["electrical_service"] = {
        "mode": "single_phase",
        "limits": {"total": {"import_kw": 5.0, "export_kw": 5.0}},
        "expose_observations": True,
    }
    sc_esc["buildings"]["Building_1"]["escalators"] = {
        "esc1": {
            "type": "citylearn.energy_model.Escalator",
            "simulation": "esc1.csv",
            "attributes": {"standby_power": 1.0, "slow_power": 5.0, "normal_power": 10.0},
        }
    }
    env_esc = citylearn_env(sc_esc, physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        env_esc.reset(seed=0)
        obs_esc, *_ = env_esc.step([[0.0, 1.0]])
        assert env_esc.observation_space[0].contains(np.asarray(obs_esc[0], dtype=np.float32))
    finally:
        env_esc.close()

    # M4: Dynamic-topology double-booked idle secondary charger does not inflate audit departures.
    s_db = _dataset_schema("citylearn_three_phase_dynamic_topology_demo")
    s_db["simulation_start_time_step"] = 1295
    s_db["simulation_end_time_step"] = 1314
    env_db = citylearn_env(s_db, physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        env_db.reset(seed=0)
        while not env_db.terminated:
            env_db.step(_zero_entity_action(env_db))
        k_db = env_db.evaluate_v2(include_business_as_usual=False)
        dist_db = k_db[k_db["name"] == "District"].set_index("cost_function")["value"]
        assert float(dist_db["district_ev_events_departure_count"]) == float(
            dist_db["district_ev_departure_audit_departures_count"]
        )
    finally:
        env_db.close()


def test_m5_m6_l5_and_l6_deferrable_zero_first_step_and_observation_space_limits(tmp_path: Path):
    n = 6
    _write_basic_csvs(tmp_path, n)
    pd.DataFrame(
        {"profile_id": ["p1"], "duration_steps": [2], "total_energy_kwh": [2.0], "load_profile": ["[0.0, 2.0]"]}
    ).to_csv(tmp_path / "cp.csv", index=False)
    pd.DataFrame(
        {
            "cycle_id": ["c1"],
            "profile_id": ["p1"],
            "earliest_start_time_step": [1],
            "latest_start_time_step": [2],
            "deadline_time_step": [5],
            "priority": [1.0],
            "must_run": [False],
        }
    ).to_csv(tmp_path / "fs.csv", index=False)
    sc = {
        "random_seed": 0,
        "root_directory": str(tmp_path),
        "central_agent": True,
        "simulation_start_time_step": 0,
        "simulation_end_time_step": n - 1,
        "episode_time_steps": n,
        "seconds_per_time_step": 3600,
        "observations": {
            "hour": {"active": True, "shared_in_central_agent": True},
            "deferrable_appliance_hours_until_earliest_start": {"active": True, "shared_in_central_agent": False},
        },
        "actions": {"deferrable_appliance": {"active": True}},
        "agent": {"type": "citylearn.agents.base.Agent", "attributes": {}},
        "reward_function": {"type": "citylearn.reward_function.RewardFunction", "attributes": {}},
        "buildings": {
            "Building_1": {
                "include": True,
                "energy_simulation": "b.csv",
                "weather": "w.csv",
                "carbon_intensity": "c.csv",
                "pricing": "p.csv",
                "deferrable_appliances": {
                    "d1": {
                        "type": "citylearn.energy_model.DeferrableAppliance",
                        "cycle_profiles_file": "cp.csv",
                        "flexibility_schedule_file": "fs.csv",
                    }
                },
            }
        },
    }
    # M6: net_electricity_consumption omitted from schema['observations'] does not raise KeyError.
    env = citylearn_env(sc, physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        obs, _ = env.reset(seed=0)
        # L5: deferrable_appliance_hours_until_earliest_start matches flat observation_space.
        assert len(obs[0]) == env.observation_space[0].shape[0]
        assert env.observation_space[0].contains(np.asarray(obs[0], dtype=np.float32))
        env.step([[0.0]])
        env.step([[1.0]])
        env.step([[0.0]])
        d1 = env.buildings[0].deferrable_appliances[0]
        assert bool(d1.action_feedback_last_start_requested[1]) is True
        assert bool(d1.action_feedback_last_start_applied[1]) is True
        assert bool(d1.action_feedback_start_blocked[1]) is False
        assert float(d1.electricity_consumption[2]) == pytest.approx(2.0)
        # L6: internal limit includes the 2.0 kWh deferrable peak on top of 1.0 kWh base load.
        hi = env.buildings[0].non_periodic_normalized_observation_space_limits[1][
            "net_electricity_consumption_without_storage_and_partial_load_and_pv"
        ]
        assert float(hi) >= 3.0
    finally:
        env.close()


def test_m9_m10_and_l7_tabular_q_learning_overflow_validation_and_step_many_topology():
    s_p1 = _dataset_schema("citylearn_challenge_2022_phase_1")
    raw_env = citylearn_env(
        copy.deepcopy(s_p1), buildings=["Building_1"], episode_time_steps=4, export_kpis_on_episode_end=False
    )
    try:
        with pytest.raises(ValueError, match="TabularQLearningWrapper"):
            TabularQLearning(raw_env)
    finally:
        raw_env.close()

    wrapped_full = TabularQLearningWrapper(
        citylearn_env(
            copy.deepcopy(s_p1), buildings=["Building_1"], episode_time_steps=4, export_kpis_on_episode_end=False
        ),
        default_observation_bin_size=2,
    )
    try:
        obs_q, _ = wrapped_full.reset(seed=0)
        assert wrapped_full.observation_space[0].contains(obs_q[0][0])
        sampled = [sp.sample() for sp in wrapped_full.action_space]
        obs_q2, *_ = wrapped_full.step(sampled)
        assert wrapped_full.observation_space[0].contains(obs_q2[0][0])
    finally:
        wrapped_full.close()

    wrapped_huge = TabularQLearningWrapper(
        citylearn_env(
            copy.deepcopy(s_p1), buildings=["Building_1"], episode_time_steps=4, export_kpis_on_episode_end=False
        ),
        default_observation_bin_size=10,
    )
    try:
        obs_huge, _ = wrapped_huge.reset(seed=0)
        assert isinstance(obs_huge[0][0], int) and obs_huge[0][0] >= 0
        with pytest.raises(ValueError, match="exceeds int64 limit"):
            _ = wrapped_huge.observation_space
    finally:
        wrapped_huge.close()

    # M10: step_many stops safely when dynamic topology changes inside the macro-step.
    s_dyn = _dataset_schema("citylearn_three_phase_dynamic_topology_demo")
    s_dyn["simulation_start_time_step"] = 998
    s_dyn["simulation_end_time_step"] = 1005
    env_sm = citylearn_env(s_dyn, physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        env_sm.reset(seed=0)
        _, _, term, trunc, info = env_sm.step_many(_zero_entity_action(env_sm), repeat_steps=4)
        assert not term and not trunc
        assert info.get("stopped_on_topology_change") is True
        assert int(info["executed_steps"]) == 2
    finally:
        env_sm.close()


def test_m12_m15_m16_l1_and_l4_kpis_cost_function_docs_mixed_portfolio_and_service_order(tmp_path: Path):
    # M12: 15s near-zero net load evaluates shape KPIs in kW (no false <= 1e-6 kWh NaN).
    n = 48
    _write_basic_csvs(tmp_path, n, nsl=[2e-7 if i % 2 == 0 else 8e-7 for i in range(n)], dt_sec=15)
    sc_15 = {
        "random_seed": 0,
        "root_directory": str(tmp_path),
        "central_agent": True,
        "simulation_start_time_step": 0,
        "simulation_end_time_step": n - 1,
        "episode_time_steps": n,
        "seconds_per_time_step": 15,
        "observations": {
            "hour": {"active": True, "shared_in_central_agent": True},
            "net_electricity_consumption": {"active": False, "shared_in_central_agent": False},
        },
        "actions": {},
        "agent": {"type": "citylearn.agents.base.Agent", "attributes": {}},
        "reward_function": {"type": "citylearn.reward_function.RewardFunction", "attributes": {}},
        "buildings": {
            "Building_1": {
                "include": True,
                "energy_simulation": "b.csv",
                "weather": "w.csv",
                "carbon_intensity": "c.csv",
                "pricing": "p.csv",
            }
        },
    }
    env_15 = citylearn_env(sc_15, physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        env_15.reset(seed=0)
        while not env_15.terminated:
            env_15.step([[]])
        k_15 = env_15.evaluate_v2(include_business_as_usual=True)
        dist_15 = k_15[k_15["name"] == "District"].set_index("cost_function")["value"]
        assert float(
            dist_15["district_energy_grid_shape_quality_load_factor_penalty_daily_average_to_baseline_ratio"]
        ) == pytest.approx(1.0)
    finally:
        env_15.close()

    # M15: CostFunction.ramping(..., net_export=False) and one_minus_load_factor zero/negative peak guard.
    assert CostFunction.ramping([-5.0, 3.0, -5.0], net_export=False) == pytest.approx([0.0, 3.0, 3.0])
    assert np.isnan(CostFunction.one_minus_load_factor([0.0, 0.0, 0.0], window=3)[-1])
    assert np.isnan(CostFunction.one_minus_load_factor([-4.0, -2.0, -1.0], window=3)[-1])

    # M16: EN and PT baseline docs agree with strict t - 1 causal rule baselines.
    assert RBCBasicPolicy._use_current_step_load is False
    assert RBCSmartPolicy._use_current_step_load is False
    assert RBCCommunityPolicy._use_current_step_load is False
    en_doc = (ROOT / "docs/baselines.md").read_text(encoding="utf-8")
    pt_doc = (ROOT / "docs/pt/baselines.md").read_text(encoding="utf-8")
    assert "they plan with the\ncurrent-step load and PV" not in en_doc
    assert "planeiam com a carga e o FV do passo atual" not in pt_doc
    assert "_use_current_step_load = False" in en_doc
    assert "_use_current_step_load = False" in pt_doc

    # L1: Mixed-market MultiCommunityEnv clarifies portfolio community-market descriptions.
    s_pt = _dataset_schema("pt_rec_4")
    s_pt["simulation_start_time_step"] = 0
    s_pt["simulation_end_time_step"] = 5
    s_plain = copy.deepcopy(s_pt)
    s_plain["community_market"] = {"enabled": False}
    mc = MultiCommunityEnv(
        communities=[
            {"community_id": "CommA", "schema": copy.deepcopy(s_pt), "env_kwargs": {"export_kpis_on_episode_end": False}},
            {"community_id": "CommB", "schema": s_plain, "env_kwargs": {"export_kpis_on_episode_end": False}},
        ]
    )
    try:
        mc.reset(seed=0)
        while True:
            acts = {
                cid: _zero_entity_action(ce)
                if ce.interface == "entity"
                else [np.zeros(sp.shape, dtype=sp.dtype) for sp in ce.action_space]
                for cid, ce in mc.envs.items()
            }
            _, _, term, trunc, _ = mc.step(acts)
            if term or trunc:
                break
        k_mc = mc.evaluate_v2(include_business_as_usual=False)
        row_desc = k_mc[
            (k_mc["level"] == "portfolio")
            & (k_mc["cost_function"] == "portfolio_energy_grid_community_market_grid_import_after_local_total_kwh")
        ]["description"].iloc[0]
        assert "Communities without a community market" in row_desc
    finally:
        mc.close()

    # L4: Sequential scope precedence (total -> L1 -> L2 -> L3) stays deterministic and within all limits.
    alloc = allocate_electrical_service(
        base_total_kw=0.0,
        base_phase_kw={"L1": 0.0, "L2": 0.0, "L3": 0.0},
        controls={
            "ev3p": {"request_total_kw": 9.0, "request_phase_kw": {"L1": 3.0, "L2": 3.0, "L3": 3.0}},
            "ev1p": {"request_total_kw": 6.0, "request_phase_kw": {"L1": 6.0, "L2": 0.0, "L3": 0.0}},
        },
        total_limits={"import_kw": 12.0, "export_kw": 12.0},
        per_phase_limits={
            "L1": {"import_kw": 4.0, "export_kw": 4.0},
            "L2": {"import_kw": 4.0, "export_kw": 4.0},
            "L3": {"import_kw": 4.0, "export_kw": 4.0},
        },
        phase_names=("L1", "L2", "L3"),
    )
    assert alloc.residual_violation_kw == pytest.approx(0.0, abs=1e-9)
    assert alloc.total_kw <= 12.0 + 1e-9
    assert all(alloc.phase_kw[p] <= 4.0 + 1e-9 for p in ("L1", "L2", "L3"))
