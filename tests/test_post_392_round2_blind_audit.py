"""Regression suite for Round 2 zero-prior-information blind audit fixes (R2-H1..H16, R2-M1..M19, R2-L1..L8)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from citylearn.__main__ import Simulator
from citylearn.agents.base import Agent
from citylearn.agents.marlisa import MARLISA
from citylearn.agents.rbc import (
    BasicBatteryRBC,
    BasicElectricVehicleRBC_ReferenceController,
    BasicRBC,
    OptimizedRBC,
)
from citylearn.base import EpisodeTracker
from citylearn.building import Building
from citylearn.citylearn import CityLearnEnv
from citylearn.cost_function import CostFunction
from citylearn.data import CarbonIntensity, EnergySimulation, Pricing, Weather
from citylearn.dynamics import LSTMDynamics
from citylearn.energy_model import ElectricHeater, StorageTank
from citylearn.internal.balance_audit import BalanceAuditError, IndependentBalanceAudit
from citylearn.internal.electrical_limits import allocate_electrical_service
from citylearn.internal.outage_resilience import SUMMARY_COLUMNS
from citylearn.internal.physics_invariants import CityLearnPhysicsInvariantService, PhysicsInvariantError
from citylearn.multi_community import MultiCommunityEnv
from citylearn.power_outage import ReliabilityMetricsPowerOutage
from citylearn.reward_function import (
    ComfortReward,
    Electric_Vehicles_Reward_Function,
    SolarPenaltyAndComfortReward,
    SolarPenaltyReward,
)
from citylearn.wrappers import (
    NormalizedSpaceWrapper,
    RLlibMultiAgentActionWrapper,
    RLlibMultiAgentObservationWrapper,
    RLlibMultiAgentRewardWrapper,
    StableBaselines3Wrapper,
    TabularQLearningWrapper,
)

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
    pv=0.0,
    outage=None,
    building_filename: str = "b.csv",
    dt_sec: int = 3600,
) -> None:
    nsl_arr = [nsl] * n if isinstance(nsl, (int, float)) else list(nsl)
    pv_arr = [pv] * n if isinstance(pv, (int, float)) else list(pv)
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
        "solar_generation": pv_arr,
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


def _minimal_schema(root: Path, n: int, *, dt_sec: int = 3600) -> dict:
    return {
        "random_seed": 0,
        "root_directory": str(root),
        "central_agent": True,
        "simulation_start_time_step": 0,
        "simulation_end_time_step": n - 1,
        "seconds_per_time_step": dt_sec,
        "observations": {
            "hour": {"active": True, "shared_in_central_agent": True},
            "non_shiftable_load": {"active": True, "shared_in_central_agent": False},
            "net_electricity_consumption": {"active": True, "shared_in_central_agent": False},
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


def test_r2_h1_and_m10_occupant_setpoint_ordering_ignore_occupant_and_reset_summary():
    schema = _dataset_schema("quebec_neighborhood_with_demand_response_set_points")
    for idx, bcfg in enumerate(schema["buildings"].values()):
        bcfg["include"] = idx == 0

    env = CityLearnEnv(copy.deepcopy(schema), episode_time_steps=24, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        b0 = env.buildings[0]
        assert b0.occupant_interaction_indoor_dry_bulb_temperature_set_point_delta_summary == []
        while not env.terminated:
            env.step([np.zeros(sp.shape, dtype="float32") for sp in env.action_space])
            assert float(b0.energy_simulation.indoor_dry_bulb_temperature_heating_set_point[b0.time_step]) <= float(
                b0.energy_simulation.indoor_dry_bulb_temperature_cooling_set_point[b0.time_step]
            )
        kpis = env.evaluate_v2(include_business_as_usual=False)
        rows = kpis[kpis["name"] == b0.name].set_index("cost_function")["value"]
        assert float(rows["building_thermal_service_audit_excluded_occupied_intervals_count"]) == 0.0
        assert float(rows["building_thermal_service_audit_evaluated_occupied_intervals_count"]) == pytest.approx(
            float(rows["building_thermal_service_audit_occupied_intervals_count"])
        )
    finally:
        env.close()

    # R2-M10: ignore_occupant=True skips occupant overrides (even if hvac_mode == 3) and keeps zero deltas.
    env_ign = CityLearnEnv(copy.deepcopy(schema), episode_time_steps=6, export_kpis_on_episode_end=False)
    try:
        env_ign.reset(seed=0)
        b_ign = env_ign.buildings[0]
        b_ign.ignore_occupant = True
        b_ign.energy_simulation.hvac_mode[:] = 3
        while not env_ign.terminated:
            env_ign.step([np.zeros(sp.shape, dtype="float32") for sp in env_ign.action_space])
        deltas = b_ign.occupant.parameters.occupant_interaction_indoor_dry_bulb_temperature_set_point_delta[: b_ign.time_step]
        assert np.allclose(deltas, 0.0)
    finally:
        env_ign.close()


def test_r2_h2_shared_thermal_electric_device_single_consumption_and_clock():
    et = EpisodeTracker(0, 3)
    et.next_episode(4, False, False, 0)
    n = 4
    eh = ElectricHeater(nominal_power=10.0, efficiency=0.9, seconds_per_time_step=3600, episode_tracker=et)
    b = Building(
        energy_simulation=EnergySimulation(
            month=[1] * n,
            hour=[1, 2, 3, 4],
            day_type=[1] * n,
            daylight_savings_status=[0] * n,
            indoor_dry_bulb_temperature=[20.0] * n,
            average_unmet_cooling_setpoint_difference=[0.0] * n,
            indoor_relative_humidity=[50.0] * n,
            non_shiftable_load=[1.0] * n,
            dhw_demand=[0.9] * n,
            cooling_demand=[0.0] * n,
            heating_demand=[1.8] * n,
            solar_generation=[0.0] * n,
        ),
        weather=Weather(*([[10.0] * n] * 16)),
        observation_metadata={"hour": True},
        action_metadata={},
        name="B_shared",
        carbon_intensity=CarbonIntensity([0.2] * n),
        pricing=Pricing([0.2] * n, [0.2] * n, [0.2] * n, [0.2] * n),
        heating_device=eh,
        dhw_device=eh,
        heating_storage=StorageTank(capacity=0.0, seconds_per_time_step=3600, episode_tracker=et),
        dhw_storage=StorageTank(capacity=0.0, seconds_per_time_step=3600, episode_tracker=et),
        seconds_per_time_step=3600,
        episode_tracker=et,
    )
    b.reset()
    for step in range(3):
        b.apply_actions()
        b.update_variables()
        assert float(eh.electricity_consumption[step]) == pytest.approx(3.0, abs=1e-6)
        assert float(b.net_electricity_consumption[step]) == pytest.approx(4.0, abs=1e-6)
        b.next_time_step()
        assert eh.time_step == step + 1
        assert b.time_step == step + 1


def test_r2_h3_battery_discharge_degradation_clamps_stored_energy(tmp_path: Path):
    _write_basic_csvs(tmp_path, 5, nsl=2.0)
    schema = _minimal_schema(tmp_path, 5)
    schema["actions"] = {"electrical_storage": {"active": True}}
    schema["buildings"]["Building_1"]["electrical_storage"] = {
        "type": "citylearn.energy_model.Battery",
        "attributes": {
            "capacity": 10.0,
            "nominal_power": 10.0,
            "capacity_loss_coefficient": 0.50,
            "depth_of_discharge": 0.80,
            "initial_soc": 0.25,
            "efficiency": 0.90,
            "loss_coefficient": 0.0,
        },
    }
    env = CityLearnEnv(schema, physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        bat = env.buildings[0].electrical_storage
        bat._capacity_history[-1] = 2.55
        with IndependentBalanceAudit(env) as audit:
            while not env.terminated:
                env.step([[-0.06]])
                stored = float(bat.soc[max(bat.time_step - 1, 0)]) * float(bat.capacity)
                assert stored <= float(bat.degraded_capacity) + 1e-6
            audit.finish()
    finally:
        env.close()


def test_r2_h4_allocate_electrical_service_converges_on_opposing_3p_and_1p_controls():
    alloc = allocate_electrical_service(
        base_total_kw=0.0,
        base_phase_kw={"L1": 0.0, "L2": 0.0, "L3": 0.0},
        controls={
            "bess": {"request_total_kw": 66.0, "request_phase_kw": {"L1": 22.0, "L2": 22.0, "L3": 22.0}},
            "ch1": {"request_total_kw": -22.0, "request_phase_kw": {"L1": -22.0, "L2": 0.0, "L3": 0.0}},
            "ch2": {"request_total_kw": -22.0, "request_phase_kw": {"L1": 0.0, "L2": -22.0, "L3": 0.0}},
        },
        total_limits={"import_kw": 2.0, "export_kw": None},
        per_phase_limits={
            "L1": {"import_kw": None, "export_kw": 1.0},
            "L2": {"import_kw": None, "export_kw": 1.0},
            "L3": {"import_kw": None, "export_kw": None},
        },
        phase_names=("L1", "L2", "L3"),
    )
    assert alloc.total_kw == pytest.approx(2.0, abs=1e-5)
    assert alloc.residual_violation_kw == pytest.approx(0.0, abs=1e-5)


def test_r2_h5_and_m5_non_monotonic_ev_efficiency_curve_and_v2g_bottom_off_feasibility(tmp_path: Path):
    _write_basic_csvs(tmp_path, 4)
    pd.DataFrame(
        {
            "electric_vehicle_charger_state": [1, 0, 0, 0],
            "electric_vehicle_id": ["EV1", "nan", "nan", "nan"],
            "electric_vehicle_departure_time": [1, -1, -1, -1],
            "electric_vehicle_required_soc_departure": [0.97, -1.0, -1.0, -1.0],
            "electric_vehicle_estimated_arrival_time": [-1, -1, -1, -1],
            "electric_vehicle_estimated_soc_arrival": [-1.0, -1.0, -1.0, -1.0],
        }
    ).to_csv(tmp_path / "ch_nm.csv", index=False)
    schema = _minimal_schema(tmp_path, 4)
    schema["actions"] = {"electric_vehicle_storage": {"active": True}}
    schema["buildings"]["Building_1"]["chargers"] = {
        "c1": {
            "type": "citylearn.electric_vehicle_charger.Charger",
            "attributes": {
                "nominal_power": 10.0,
                "max_charging_power": 10.0,
                "max_discharging_power": 10.0,
                "min_discharging_power": 4.0,
                "charge_efficiency_curve": [[0.0, 0.95], [0.5, 0.95], [1.0, 0.45]],
                "discharge_efficiency_curve": [[0.0, 0.90], [1.0, 0.90]],
            },
            "charger_simulation": "ch_nm.csv",
        }
    }
    schema["electric_vehicles_def"] = {
        "EV1": {
            "include": True,
            "battery": {
                "type": "citylearn.energy_model.Battery",
                "attributes": {
                    "capacity": 100.0,
                    "nominal_power": 20.0,
                    "initial_soc": 0.923,
                    "efficiency": 1.0,
                    "loss_coefficient": 0.0,
                },
            },
        }
    }
    # At action=1.0 (10 kW), DC gain = 4.50 kWh -> SoC 0.968 (< 0.97); at action=0.5 (5 kW), DC gain = 4.75 kWh -> SoC 0.9705 (>= 0.97)!
    env = CityLearnEnv(copy.deepcopy(schema), physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        env.step([[0.5]])
        while not env.terminated:
            env.step([[0.0]])
        kpis = env.evaluate_v2(include_business_as_usual=False)
        dist = kpis[kpis["name"] == "District"].set_index("cost_function")["value"]
        assert float(dist["district_ev_departure_audit_target_infeasible_count"]) == 0.0
        assert float(dist["district_ev_departure_audit_target_service_met_count"]) == 1.0
    finally:
        env.close()

    # Float32 1-ULP near full battery must never jump across decreasing efficiency root to 10 kWh AC.
    schema_full = copy.deepcopy(schema)
    schema_full["electric_vehicles_def"]["EV1"]["battery"]["attributes"]["initial_soc"] = 0.952519
    env_full = CityLearnEnv(schema_full, physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        env_full.reset(seed=0)
        env_full.step([[0.55]])
        ac_used = float(env_full.buildings[0].electric_vehicle_chargers[0].electricity_consumption[0])
        assert ac_used <= 5.5 + 1e-4
    finally:
        env_full.close()

    # R2-M5: V2G bottom-off near DoD below min_discharging_power (4.0 kW) is recognized as feasible in KPI replay.
    pd.DataFrame(
        {
            "electric_vehicle_charger_state": [1, 0, 0, 0],
            "electric_vehicle_id": ["EV1", "nan", "nan", "nan"],
            "electric_vehicle_departure_time": [1, -1, -1, -1],
            "electric_vehicle_required_soc_departure": [0.20, -1.0, -1.0, -1.0],
            "electric_vehicle_estimated_arrival_time": [-1, -1, -1, -1],
            "electric_vehicle_estimated_soc_arrival": [-1.0, -1.0, -1.0, -1.0],
        }
    ).to_csv(tmp_path / "ch_nm.csv", index=False)
    schema_v2g = copy.deepcopy(schema)
    schema_v2g["ev_departure_within_tolerance"] = 0.01
    schema_v2g["electric_vehicles_def"]["EV1"]["battery"]["attributes"]["depth_of_discharge"] = 0.80
    schema_v2g["electric_vehicles_def"]["EV1"]["battery"]["attributes"]["initial_soc"] = 0.225
    env_v2g = CityLearnEnv(schema_v2g, physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        env_v2g.reset(seed=0)
        env_v2g.step([[-1.0]])
        while not env_v2g.terminated:
            env_v2g.step([[0.0]])
        kpis_v2g = env_v2g.evaluate_v2(include_business_as_usual=False)
        dist_v2g = kpis_v2g[kpis_v2g["name"] == "District"].set_index("cost_function")["value"]
        assert float(dist_v2g["district_ev_departure_audit_within_tolerance_infeasible_count"]) == 0.0
    finally:
        env_v2g.close()


def test_r2_h6_h7_m6_m7_m8_and_l3_ev_dc_delta_carryover_drift_feedback_mixed_countdown_and_render(tmp_path: Path):
    # R2-H6: last_charged_dc_kwh matches exact one-way sqrt(eff) delta on 2022_phase_all_plus_evs.
    s_evs = _dataset_schema("citylearn_challenge_2022_phase_all_plus_evs")
    e_evs = CityLearnEnv(
        copy.deepcopy(s_evs), buildings=["Building_1"], episode_time_steps=4, export_kpis_on_episode_end=False
    )
    try:
        e_evs.reset(seed=0)
        ch0 = e_evs.buildings[0].electric_vehicle_chargers[0]
        ev0 = ch0.connected_electric_vehicle
        soc_before = float(ev0.battery.soc[0])
        act = np.zeros(len(e_evs.action_names[0]), dtype="float32")
        act[e_evs.action_names[0].index(f"electric_vehicle_storage_{ch0.charger_id}")] = 0.5
        e_evs.step([act])
        obs_d = e_evs.buildings[0].observations(
            include_all=False, normalize=False, observation_names={"electric_vehicles_chargers_dict"}
        )
        ch_dict = obs_d["electric_vehicles_chargers_dict"][ch0.charger_id]
        actual_dc = (float(ev0.battery.soc[0]) - soc_before) * float(ev0.battery.capacity)
        assert float(ch_dict["last_charged_dc_kwh"]) == pytest.approx(actual_dc, abs=1e-5)

        # R2-L3: render_simulation_end_data() uses past_connected_evs and produces JSON-serializable output.
        while not e_evs.terminated:
            e_evs.step([np.zeros(len(e_evs.action_names[0]), dtype="float32")])
        payload_ch = ch0.render_simulation_end_data()
        payload_ev = ev0.render_simulation_end_data()
        json.dumps(payload_ch)
        json.dumps(payload_ev)
        assert payload_ch["charger_data"][0]["connected_ev"]["name"] == ev0.name
        assert payload_ev["data"][-1]["battery"]["soc"] > 0.0
    finally:
        e_evs.close()

    # R2-H7: ev_soc_carryover ignores include=false inactive buildings in dynamic topology.
    _write_basic_csvs(tmp_path, 10, building_filename="b1.csv")
    _write_basic_csvs(tmp_path, 10, building_filename="b2.csv")
    pd.DataFrame(
        {
            "electric_vehicle_charger_state": [0, 0, 0, 0, 0, 1, 1, 0, 0, 0],
            "electric_vehicle_id": ["nan"] * 5 + ["EV1", "EV1", "nan", "nan", "nan"],
            "electric_vehicle_departure_time": [-1] * 5 + [2, 1, -1, -1, -1],
            "electric_vehicle_required_soc_departure": [-1.0] * 5 + [0.8, 0.8, -1.0, -1.0, -1.0],
            "electric_vehicle_estimated_arrival_time": [-1] * 10,
            "electric_vehicle_estimated_soc_arrival": [-1.0] * 10,
            "electric_vehicle_current_soc": [-1.0] * 5 + [0.25, -1.0, -1.0, -1.0, -1.0],
        }
    ).to_csv(tmp_path / "ch_active.csv", index=False)
    pd.DataFrame(
        {
            "electric_vehicle_charger_state": [1] * 10,
            "electric_vehicle_id": ["EV1"] * 10,
            "electric_vehicle_departure_time": [10 - i for i in range(10)],
            "electric_vehicle_required_soc_departure": [0.8] * 10,
            "electric_vehicle_estimated_arrival_time": [-1] * 10,
            "electric_vehicle_estimated_soc_arrival": [-1.0] * 10,
            "electric_vehicle_current_soc": [0.60] + [-1.0] * 9,
        }
    ).to_csv(tmp_path / "ch_inactive.csv", index=False)
    s_carry = _minimal_schema(tmp_path, 10)
    s_carry["interface"] = "entity"
    s_carry["topology_mode"] = "dynamic"
    s_carry["episode_time_steps"] = 5
    s_carry["episode_split_boundary"] = "disjoint"
    s_carry["ev_soc_carryover"] = True
    s_carry["actions"] = {"electric_vehicle_storage": {"active": True}}
    s_carry["buildings"] = {
        "Building_1": {
            "include": True,
            "energy_simulation": "b1.csv",
            "weather": "w.csv",
            "carbon_intensity": "c.csv",
            "pricing": "p.csv",
            "chargers": {
                "c_act": {
                    "type": "citylearn.electric_vehicle_charger.Charger",
                    "attributes": {"nominal_power": 7.0, "max_charging_power": 7.0, "efficiency": 1.0},
                    "charger_simulation": "ch_active.csv",
                }
            },
        },
        "Building_2": {
            "include": False,
            "energy_simulation": "b2.csv",
            "weather": "w.csv",
            "carbon_intensity": "c.csv",
            "pricing": "p.csv",
            "chargers": {
                "c_inact": {
                    "type": "citylearn.electric_vehicle_charger.Charger",
                    "attributes": {"nominal_power": 7.0, "max_charging_power": 7.0, "efficiency": 1.0},
                    "charger_simulation": "ch_inactive.csv",
                }
            },
        },
    }
    s_carry["electric_vehicles_def"] = {
        "EV1": {
            "include": True,
            "battery": {
                "type": "citylearn.energy_model.Battery",
                "attributes": {"capacity": 40.0, "nominal_power": 11.0, "initial_soc": 0.60, "efficiency": 1.0},
            },
        }
    }
    e_carry = CityLearnEnv(s_carry, export_kpis_on_episode_end=False)
    try:
        e_carry.reset(seed=0)
        while not e_carry.terminated:
            e_carry.step(_zero_entity_action(e_carry))
        e_carry.reset()
        assert float(e_carry.electric_vehicles[0].battery.soc[0]) == pytest.approx(0.25, abs=1e-6)
    finally:
        e_carry.close()

    # R2-M6: Away-from-home trip [1, 3, 0, 1] drifts while unplugged and preserves arrival SOC parity with t-1.
    pd.DataFrame(
        {
            "electric_vehicle_charger_state": [1, 3, 0, 1, 1],
            "electric_vehicle_id": ["EV1", "nan", "nan", "EV1", "EV1"],
            "electric_vehicle_departure_time": [1, -1, -1, 2, 1],
            "electric_vehicle_required_soc_departure": [0.5, -1.0, -1.0, 0.5, 0.5],
            "electric_vehicle_estimated_arrival_time": [-1, -1, 1, -1, -1],
            "electric_vehicle_estimated_soc_arrival": [-1.0, -1.0, -1.0, -1.0, -1.0],
        }
    ).to_csv(tmp_path / "ch_trip.csv", index=False)
    _write_basic_csvs(tmp_path, 5, building_filename="b_trip.csv")
    s_trip = _minimal_schema(tmp_path, 5)
    s_trip["buildings"]["Building_1"]["energy_simulation"] = "b_trip.csv"
    s_trip["actions"] = {"electric_vehicle_storage": {"active": True}}
    s_trip["buildings"]["Building_1"]["chargers"] = {
        "c_trip": {
            "type": "citylearn.electric_vehicle_charger.Charger",
            "attributes": {"nominal_power": 7.0, "max_charging_power": 7.0, "efficiency": 1.0},
            "charger_simulation": "ch_trip.csv",
        }
    }
    s_trip["electric_vehicles_def"] = {
        "EV1": {
            "include": True,
            "battery": {
                "type": "citylearn.energy_model.Battery",
                "attributes": {
                    "capacity": 40.0,
                    "nominal_power": 11.0,
                    "initial_soc": 0.50,
                    "efficiency": 1.0,
                    "loss_coefficient": 0.0,
                },
            },
        }
    }
    e_trip = CityLearnEnv(s_trip, export_kpis_on_episode_end=False)
    try:
        e_trip.reset(seed=7)
        e_trip.step([[0.0]])  # transitions to t=1 (state=3, next state=0): away drift applied at t=1!
        drifted_soc = float(e_trip.electric_vehicles[0].battery.soc[1])
        assert abs(drifted_soc - 0.50) > 1e-4
        e_trip.step([[0.0]])  # transitions to t=2 (pre-arrival before t=3): preserves drifted_soc!
        assert float(e_trip.electric_vehicles[0].battery.soc[2]) == pytest.approx(drifted_soc, abs=1e-6)
        e_trip.step([[0.0]])  # arrival at t=3 matches t-1 SOC!
        assert float(e_trip.electric_vehicles[0].battery.soc[3]) == pytest.approx(drifted_soc, abs=1e-6)
    finally:
        e_trip.close()

    # R2-M7 & R2-M8: InventoryBattery soc_limit feedback + mixed 0-based and 1-based chargers in one env.
    pd.DataFrame(
        {
            "electric_vehicle_charger_state": [1, 1, 0, 0],
            "electric_vehicle_id": ["EV1", "EV1", "nan", "nan"],
            "electric_vehicle_departure_time": [1, 0, -1, -1],  # 0-based: 2 intervals left at t=0
            "electric_vehicle_required_soc_departure": [0.8, 0.8, -1.0, -1.0],
            "electric_vehicle_estimated_arrival_time": [-1] * 4,
            "electric_vehicle_estimated_soc_arrival": [-1.0] * 4,
        }
    ).to_csv(tmp_path / "ch_0b.csv", index=False)
    pd.DataFrame(
        {
            "electric_vehicle_charger_state": [1, 1, 0, 0],
            "electric_vehicle_id": ["EV2", "EV2", "nan", "nan"],
            "electric_vehicle_departure_time": [2, 1, -1, -1],  # 1-based: 2 intervals left at t=0
            "electric_vehicle_required_soc_departure": [0.8, 0.8, -1.0, -1.0],
            "electric_vehicle_estimated_arrival_time": [-1] * 4,
            "electric_vehicle_estimated_soc_arrival": [-1.0] * 4,
        }
    ).to_csv(tmp_path / "ch_1b.csv", index=False)
    s_mix = _minimal_schema(tmp_path, 4)
    s_mix["interface"] = "entity"
    s_mix["observation_bundles"] = {"entity_core_electrical": True, "entity_action_feedback": True}
    s_mix["observations"]["connected_electric_vehicle_at_charger_departure_time"] = {
        "active": True,
        "shared_in_central_agent": False,
    }
    s_mix["buildings"]["Building_1"]["energy_simulation"] = "b1.csv"
    s_mix["actions"] = {"electrical_storage": {"active": True}, "electric_vehicle_storage": {"active": True}}
    s_mix["buildings"]["Building_1"]["electrical_storage"] = {
        "type": "citylearn.community_dataset.InventoryBattery",
        "attributes": {
            "capacity": 20.0,
            "max_charge_kw": 10.0,
            "max_discharge_kw": 10.0,
            "min_soc": 0.20,
            "max_soc": 0.80,
            "initial_soc": 0.78,
        },
    }
    s_mix["buildings"]["Building_1"]["chargers"] = {
        "c0": {
            "type": "citylearn.electric_vehicle_charger.Charger",
            "attributes": {"nominal_power": 7.0, "max_charging_power": 7.0, "efficiency": 1.0},
            "charger_simulation": "ch_0b.csv",
        },
        "c1": {
            "type": "citylearn.electric_vehicle_charger.Charger",
            "attributes": {"nominal_power": 7.0, "max_charging_power": 7.0, "efficiency": 1.0},
            "charger_simulation": "ch_1b.csv",
        },
    }
    s_mix["electric_vehicles_def"] = {
        "EV1": {
            "include": True,
            "battery": {
                "type": "citylearn.community_dataset.InventoryBattery",
                "attributes": {
                    "capacity": 40.0,
                    "max_charge_kw": 7.0,
                    "max_discharge_kw": 7.0,
                    "min_soc": 0.20,
                    "max_soc": 0.85,
                    "initial_soc": 0.50,
                    "charging_efficiency": 0.90,
                    "discharging_efficiency": 0.95,
                },
            },
        },
        "EV2": {
            "include": True,
            "battery": {
                "type": "citylearn.energy_model.Battery",
                "attributes": {"capacity": 40.0, "nominal_power": 11.0, "initial_soc": 0.50, "efficiency": 1.0},
            },
        },
    }
    e_mix = CityLearnEnv(s_mix, export_kpis_on_episode_end=False)
    try:
        obs0, _ = e_mix.reset(seed=0)
        ch_feats = e_mix.entity_specs["tables"]["charger"]["features"]
        h_idx = ch_feats.index("hours_until_departure")
        # Both chargers depart after 2 steps (2.0 h), even though c0 is 0-based and c1 is 1-based!
        assert float(obs0["tables"]["charger"][0, h_idx]) == pytest.approx(2.0)
        assert float(obs0["tables"]["charger"][1, h_idx]) == pytest.approx(2.0)

        acts = _zero_entity_action(e_mix)
        b_feats = e_mix.entity_specs["actions"]["building"]["features"]
        acts["tables"]["building"][0, b_feats.index("electrical_storage")] = 1.0
        obs1, _, _, _, info1 = e_mix.step(acts)
        st_feats = e_mix.entity_specs["tables"]["storage"]["features"]
        assert float(obs1["tables"]["storage"][0, st_feats.index("clip_reason_soc_limit")]) == 1.0
        assert float(obs1["tables"]["storage"][0, st_feats.index("clip_reason_power_limit")]) == 0.0
        st_entry = next(
            entry for entry in info1["entity_action_execution"]["entries"] if entry["action_name"] == "electrical_storage"
        )
        assert "soc_limit" in st_entry["limitation_reasons"]

        # Also check InventoryBattery directional EV reward safety (R2-H6).
        rf_ev = Electric_Vehicles_Reward_Function(e_mix.get_metadata())
        assert np.all(np.isfinite(rf_ev.calculate([e_mix.buildings[0].observations(include_all=True)])))
    finally:
        e_mix.close()


def test_r2_h8_deferrable_appliance_export_headroom_block_contract(tmp_path: Path):
    _write_basic_csvs(tmp_path, 4, nsl=1.0, pv=8.0)
    pd.DataFrame(
        [{"profile_id": "wash_p", "duration_steps": 2, "total_energy_kwh": 3.0, "load_profile": "[1.5, 1.5]"}]
    ).to_csv(tmp_path / "wash_profiles.csv", index=False)
    pd.DataFrame(
        [
            {
                "cycle_id": "c1",
                "profile_id": "wash_p",
                "earliest_start_time_step": 0,
                "latest_start_time_step": 1,
                "deadline_time_step": 3,
                "priority": 1.0,
                "must_run": True,
            }
        ]
    ).to_csv(tmp_path / "wash_schedule.csv", index=False)
    schema = _minimal_schema(tmp_path, 4)
    schema["interface"] = "entity"
    schema["observation_bundles"] = {"entity_action_feedback": True}
    schema["actions"] = {"deferrable_appliance": {"active": True}}
    schema["buildings"]["Building_1"]["pv"] = {
        "type": "citylearn.energy_model.PV",
        "autosize": False,
        "attributes": {"generation_mode": "absolute", "nominal_power": 10.0},
    }
    schema["buildings"]["Building_1"]["electrical_service"] = {
        "mode": "single_phase",
        "limits": {"total": {"import_kw": 10.0, "export_kw": 4.0}},
    }
    schema["buildings"]["Building_1"]["deferrable_appliances"] = {
        "wash": {
            "type": "citylearn.energy_model.DeferrableAppliance",
            "autosize": False,
            "cycle_profiles_file": "wash_profiles.csv",
            "flexibility_schedule_file": "wash_schedule.csv",
            "attributes": {"nominal_power": 2.0},
        }
    }
    env = CityLearnEnv(schema, export_kpis_on_episode_end=False)
    try:
        obs0, _ = env.reset(seed=0)
        d_feats = env.entity_specs["tables"]["deferrable_appliance"]["features"]
        assert float(obs0["tables"]["deferrable_appliance"][0, d_feats.index("can_start")]) == 1.0
        acts = _zero_entity_action(env)
        acts["tables"]["deferrable_appliance"][0, 0] = 1.0
        obs1, _, _, _, info1 = env.step(acts)
        # Locked #525 Item 9 contract: net export (-5.5 kW) exceeding export_kw (4.0 kW) blocks start cleanly.
        assert float(obs1["tables"]["deferrable_appliance"][0, d_feats.index("start_blocked")]) == 1.0
        assert float(obs1["tables"]["deferrable_appliance"][0, d_feats.index("clip_reason_building_headroom")]) == 1.0
        entry = next(e for e in info1["entity_action_execution"]["entries"] if e["action_name"] == "start")
        assert entry["limitation_reasons"] == ["building_headroom"]
    finally:
        env.close()


def test_r2_h9_lstm_post_warmup_outage_unserved_energy_is_action_independent():
    schema = _dataset_schema("baeda_3dem")
    for idx, bcfg in enumerate(schema["buildings"].values()):
        bcfg["include"] = idx == 0
        if idx == 0:
            bcfg["electrical_storage"] = None
            bcfg["pv"] = None
            bcfg["power_outage"] = {"simulate_power_outage": True}
    schema["observations"]["power_outage"] = {"active": True, "shared_in_central_agent": False}
    schema["observations"]["power_outage_unserved_energy"] = {"active": True, "shared_in_central_agent": False}

    def _run_with_action(action_val: float) -> tuple[float, float]:
        env = CityLearnEnv(
            copy.deepcopy(schema),
            episode_time_steps=20,
            solar_generation=False,
            export_kpis_on_episode_end=False,
        )
        try:
            env.reset(seed=0)
            b0 = env.buildings[0]
            b0.energy_simulation.power_outage[:] = 0
            b0.energy_simulation.power_outage[15:19] = 1
            b0._Building__power_outage_signal[:] = 0
            b0._Building__power_outage_signal[15:19] = 1
            b0.cooling_demand_without_partial_load[15:19] = 4.0
            unserved_idx = env.observation_names[0].index("power_outage_unserved_energy")
            unserved_obs = []
            while not env.terminated:
                t = env.time_step
                val = action_val if 15 <= t < 19 else 0.5
                act = np.full(env.action_space[0].shape, val, dtype="float32")
                act = np.clip(act, env.action_space[0].low, env.action_space[0].high)
                obs_step, *_ = env.step([act])
                if 15 <= t < 19:
                    unserved_obs.append(float(obs_step[0][unserved_idx]))
            unserved_sum = float(np.sum(unserved_obs))
            kpis = env.evaluate_v2(include_business_as_usual=False)
            b_rows = kpis[kpis["name"] == b0.name].set_index("cost_function")["value"]
            ratio = float(b_rows["building_comfort_resilience_resilience_unserved_energy_outage_normalized_ratio"])
            return unserved_sum, ratio
        finally:
            env.close()

    unserved_zero, ratio_zero = _run_with_action(0.0)
    unserved_one, ratio_one = _run_with_action(1.0)
    assert unserved_zero > 0.0
    assert unserved_zero == pytest.approx(unserved_one, rel=1e-6)
    assert ratio_zero == pytest.approx(ratio_one, rel=1e-6)


def test_r2_h10_and_l4_escalator_sliced_start_dynamic_topology_availability_and_uncontrolled_obs(tmp_path: Path):
    _write_basic_csvs(tmp_path, 8, dt_sec=900, building_filename="b1.csv")
    _write_basic_csvs(tmp_path, 8, dt_sec=900, building_filename="b2.csv")
    pd.DataFrame(
        {
            "time_step": list(range(8)),
            "passengers_from_trains_15min": [40.0] * 8,
            "background_pedestrians_15min": [20.0] * 8,
            "passengers_expected_15min": [60.0] * 8,
            "people_detected": [1] * 8,
            "arriving_trains": [1] * 8,
            "departing_trains": [1] * 8,
            "minutes_to_next_train": [5.0] * 8,
            "available": [1, 1, 1, 0, 1, 1, 1, 1],
        }
    ).to_csv(tmp_path / "esc.csv", index=False)

    # 1) Flat sliced start (simulation_start_time_step > 0) + terminal padding + available == 0 -> 0 kW + uncontrolled service_met.
    s_flat = _minimal_schema(tmp_path, 8, dt_sec=900)
    s_flat["simulation_start_time_step"] = 2
    s_flat["simulation_end_time_step"] = 6
    s_flat["terminal_observation_padding"] = True
    s_flat["buildings"]["Building_1"]["energy_simulation"] = "b1.csv"
    s_flat["observations"]["escalator_power_kw"] = {"active": True, "shared_in_central_agent": False}
    s_flat["observations"]["escalator_service_met"] = {"active": True, "shared_in_central_agent": False}
    s_flat["actions"] = {"escalator": {"active": True}}
    s_flat["buildings"]["Building_1"]["escalators"] = {
        "esc1": {
            "type": "citylearn.energy_model.Escalator",
            "attributes": {
                "standby_power": 1.2,
                "slow_power": 2.4,
                "normal_power": 4.8,
                "service_threshold_passengers": 30.0,
            },
            "simulation": "esc.csv",
        }
    }
    e_esc = CityLearnEnv(copy.deepcopy(s_flat), physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        e_esc.reset(seed=0)
        esc = e_esc.buildings[0].escalators[0]
        e_esc.step([[1.0]])  # global step 2 (available=1) -> normal_power 4.8 kW (1.2 kWh in 900s)
        assert float(esc.electricity_consumption[0]) == pytest.approx(1.2, abs=1e-6)
        e_esc.step([[1.0]])  # global step 3 (available=0) -> out of service: 0.0 kWh!
        assert float(esc.electricity_consumption[1]) == pytest.approx(0.0, abs=1e-6)
    finally:
        e_esc.close()

    # Uncontrolled escalator reports service_met=1.0 at t=0, and settled t-1 service_met=0.0 at t>=1 when overloaded.
    s_unctrl = copy.deepcopy(s_flat)
    s_unctrl["actions"]["escalator"]["active"] = False
    e_unctrl = CityLearnEnv(s_unctrl, export_kpis_on_episode_end=False)
    try:
        obs0, _ = e_unctrl.reset(seed=0)
        idx_sm = e_unctrl.observation_names[0].index("escalator_esc1_service_met")
        assert float(obs0[0][idx_sm]) == 1.0
        obs1, *_ = e_unctrl.step([[]])
        assert float(obs1[0][idx_sm]) == 0.0
    finally:
        e_unctrl.close()

    # 2) Dynamic topology add_member syncs escalator time_step so net_electricity_consumption includes escalator load.
    s_dyn_esc = _minimal_schema(tmp_path, 6, dt_sec=900)
    s_dyn_esc["interface"] = "entity"
    s_dyn_esc["topology_mode"] = "dynamic"
    s_dyn_esc["actions"] = {"escalator": {"active": True}}
    s_dyn_esc["buildings"] = {
        "Building_1": {
            "include": True,
            "energy_simulation": "b1.csv",
            "weather": "w.csv",
            "carbon_intensity": "c.csv",
            "pricing": "p.csv",
        },
        "Building_2": {
            "include": False,
            "energy_simulation": "b2.csv",
            "weather": "w.csv",
            "carbon_intensity": "c.csv",
            "pricing": "p.csv",
            "escalators": copy.deepcopy(s_flat["buildings"]["Building_1"]["escalators"]),
        },
    }
    s_dyn_esc["topology_events"] = [
        {"id": "join_b2", "time_step": 2, "operation": "add_member", "target_member_id": "Building_2"}
    ]
    e_dyn_esc = CityLearnEnv(s_dyn_esc, physics_invariant_checks=True, export_kpis_on_episode_end=False)
    try:
        e_dyn_esc.reset(seed=0)
        with IndependentBalanceAudit(e_dyn_esc) as audit:
            while not e_dyn_esc.terminated:
                e_dyn_esc.step(_zero_entity_action(e_dyn_esc))
            audit.finish()
        b2 = [b for b in e_dyn_esc.buildings if b.name == "Building_2"][0]
        # At t=2 (available=1, standby 1.2 kW -> 0.3 kWh) + nsl=1.0 -> net=1.3 kWh
        assert float(b2.net_electricity_consumption[2]) == pytest.approx(1.3, abs=1e-6)
    finally:
        e_dyn_esc.close()


def test_r2_h11_and_h13_wrappers_step_many_and_robustness_stuck_fault_accounting(tmp_path: Path):
    s_pt = _dataset_schema("pt_rec_4")
    s_pt["interface"] = "flat"
    s_pt["central_agent"] = True
    s_pt["simulation_start_time_step"] = 0
    s_pt["simulation_end_time_step"] = 4
    w_norm = NormalizedSpaceWrapper(CityLearnEnv(copy.deepcopy(s_pt), export_kpis_on_episode_end=False))
    try:
        w_norm.reset(seed=0)
        obs_sm, rew_sm, term, trunc, _ = w_norm.step_many(
            [np.zeros(w_norm.action_space[0].shape, dtype="float32")], repeat_steps=2
        )
        assert not (term or trunc)
        assert w_norm.observation_space[0].contains(obs_sm[0])
        # Normalized 0.0 maps to -1.0 (full discharge), so battery SoC drops below 0.50!
        assert float(w_norm.unwrapped.buildings[0].electrical_storage.soc[1]) < 0.49
        assert isinstance(rew_sm, list)
    finally:
        w_norm.close()

    # R2-H13: step_many(return_substeps=False) matches step-by-step under a mid-macro-step stuck sensor fault.
    s_rob = _dataset_schema("citylearn_three_phase_electrical_service_demo")
    s_rob["simulation_start_time_step"] = 0
    s_rob["simulation_end_time_step"] = 5
    for idx, bcfg in enumerate(s_rob["buildings"].values()):
        bcfg["include"] = idx == 0
    b0_name = next(k for k, v in s_rob["buildings"].items() if v.get("include"))
    rob_csv = tmp_path / "rob_stuck.csv"
    pd.DataFrame(
        [
            {
                "event_id": "stuck_soc",
                "module": "observation",
                "target_type": "storage",
                "target_id": b0_name,
                "target_feature": "soc",
                "start_time_step": 1,
                "end_time_step": 4,
                "mode": "stuck",
            }
        ]
    ).to_csv(rob_csv, index=False)
    s_rob["robustness"] = {"enabled": True, "events_file": str(rob_csv)}
    e_step = CityLearnEnv(copy.deepcopy(s_rob), export_kpis_on_episode_end=False)
    e_many = CityLearnEnv(copy.deepcopy(s_rob), export_kpis_on_episode_end=False)
    try:
        e_step.reset(seed=0)
        e_many.reset(seed=0)
        act_charge = _zero_entity_action(e_step)
        b_feats = e_step.entity_specs["actions"]["building"]["features"]
        act_charge["tables"]["building"][0, b_feats.index("electrical_storage")] = 0.8

        for _ in range(3):
            obs_ref, _, _, _, info_ref = e_step.step(copy.deepcopy(act_charge))
        obs_macro, _, _, _, info_macro = e_many.step_many(
            copy.deepcopy(act_charge), repeat_steps=3, return_substeps=False
        )
        np.testing.assert_allclose(obs_macro["tables"]["storage"], obs_ref["tables"]["storage"], atol=1e-6)
        assert "entity_action_execution" in info_macro
        assert e_many.get_robustness_audit()["events"][0]["applied_observation_step_count"] == (
            e_step.get_robustness_audit()["events"][0]["applied_observation_step_count"]
        )
    finally:
        e_step.close()
        e_many.close()


def test_r2_h12_h14_and_h15_terminal_ev_swap_entity_asset_fault_and_ghost_member_kpis(tmp_path: Path):
    # R2-H12 & R2-H15: Terminal step N-1 EV swap + topology add_member at t == N-1 (born_at == executed_t -> 0 KPI rows).
    _write_basic_csvs(tmp_path, 4, building_filename="b1.csv")
    _write_basic_csvs(tmp_path, 4, building_filename="b2.csv")
    pd.DataFrame(
        {
            "electric_vehicle_charger_state": [1, 1, 1, 1],
            "electric_vehicle_id": ["EV1", "EV1", "EV1", "EV2"],
            "electric_vehicle_departure_time": [3, 2, 1, 4],
            "electric_vehicle_required_soc_departure": [0.8, 0.8, 0.8, 0.9],
            "electric_vehicle_estimated_arrival_time": [-1, -1, -1, -1],
            "electric_vehicle_estimated_soc_arrival": [-1.0, -1.0, -1.0, -1.0],
            "electric_vehicle_current_soc": [0.4, -1.0, -1.0, 0.25],
        }
    ).to_csv(tmp_path / "ch_swap.csv", index=False)
    s_term = _minimal_schema(tmp_path, 4)
    s_term["interface"] = "entity"
    s_term["topology_mode"] = "dynamic"
    s_term["actions"] = {"electric_vehicle_storage": {"active": True}}
    s_term["buildings"] = {
        "Building_1": {
            "include": True,
            "energy_simulation": "b1.csv",
            "weather": "w.csv",
            "carbon_intensity": "c.csv",
            "pricing": "p.csv",
            "chargers": {
                "c1": {
                    "type": "citylearn.electric_vehicle_charger.Charger",
                    "attributes": {"nominal_power": 7.0, "max_charging_power": 7.0, "efficiency": 1.0},
                    "charger_simulation": "ch_swap.csv",
                }
            },
        },
        "Ghost_Member": {
            "include": False,
            "energy_simulation": "b2.csv",
            "weather": "w.csv",
            "carbon_intensity": "c.csv",
            "pricing": "p.csv",
        },
    }
    s_term["electric_vehicles_def"] = {
        "EV1": {
            "include": True,
            "battery": {
                "type": "citylearn.energy_model.Battery",
                "attributes": {"capacity": 40.0, "nominal_power": 11.0, "initial_soc": 0.4, "efficiency": 1.0},
            },
        },
        "EV2": {
            "include": True,
            "battery": {
                "type": "citylearn.energy_model.Battery",
                "attributes": {"capacity": 75.0, "nominal_power": 11.0, "initial_soc": 0.6, "efficiency": 1.0},
            },
        },
    }
    s_term["topology_events"] = [
        {"id": "add_ghost_terminal", "time_step": 3, "operation": "add_member", "target_member_id": "Ghost_Member"}
    ]
    e_term = CityLearnEnv(s_term, export_kpis_on_episode_end=False)
    try:
        e_term.reset(seed=0)
        obs_last = None
        while not e_term.terminated:
            obs_last, *_ = e_term.step(_zero_entity_action(e_term))
        assert e_term.observation_space.contains(obs_last)
        ch_feats = e_term.entity_specs["tables"]["charger"]["features"]
        # Terminal observation at row 3 reflects EV2 (capacity 75 kWh, arrival current_soc 0.25), not EV1 (40 kWh)!
        assert float(obs_last["tables"]["charger"][0, ch_feats.index("connected_ev_battery_capacity_kwh")]) == pytest.approx(
            75.0
        )
        assert float(obs_last["tables"]["charger"][0, ch_feats.index("connected_ev_soc")]) == pytest.approx(0.25)
        # And EV2's battery state array was not overwritten with 0.25 at unexecuted terminal row 3.
        ev2 = [ev for ev in e_term.electric_vehicles if ev.name == "EV2"][0]
        assert float(ev2.battery.soc[3]) != pytest.approx(0.25, abs=1e-4)

        # R2-H15: Ghost_Member born at t=3 (0 executed steps) has 0.0 executed energy/cost and does not pollute district equity/comfort KPIs.
        kpis = e_term.evaluate_v2(include_business_as_usual=False)
        ghost_map = kpis[kpis["name"] == "Ghost_Member"].set_index("cost_function")["value"]
        assert float(ghost_map["building_cost_total_control_eur"]) == 0.0
        assert float(ghost_map["building_energy_grid_total_import_control_kwh"]) == 0.0
        assert np.isnan(float(ghost_map["building_comfort_resilience_resilience_one_minus_thermal_ratio"]))
        dist_map = kpis[kpis["name"] == "District"].set_index("cost_function")["value"]
        assert float(dist_map["district_equity_audit_population_members_count"]) == 1.0
        assert float(dist_map["district_equity_audit_coverage_ratio"]) == pytest.approx(1.0)
    finally:
        e_term.close()

    # R2-H14: Entity asset unavailability propagates to child tables and linked charger <-> EV telemetry.
    s_asset = _dataset_schema("citylearn_three_phase_electrical_service_demo")
    s_asset["simulation_start_time_step"] = 0
    s_asset["simulation_end_time_step"] = 3
    for idx, bcfg in enumerate(s_asset["buildings"].values()):
        bcfg["include"] = idx == 0
    b_id = next(k for k, v in s_asset["buildings"].items() if v.get("include"))
    rob_asset_csv = tmp_path / "rob_asset.csv"
    pd.DataFrame(
        [
            {
                "event_id": "b_offline",
                "module": "asset",
                "target_type": "building",
                "target_id": b_id,
                "target_feature": "telemetry",
                "start_time_step": 0,
                "end_time_step": 2,
                "mode": "unavailable",
                "event_domain": "ASSET_AVAILABILITY",
            }
        ]
    ).to_csv(rob_asset_csv, index=False)
    s_asset["robustness"] = {"enabled": True, "events_file": str(rob_asset_csv)}
    e_asset = CityLearnEnv(s_asset, export_kpis_on_episode_end=False)
    try:
        obs0, _ = e_asset.reset(seed=0)
        assert e_asset.observation_space.contains(obs0)
        assert np.allclose(obs0["tables"]["storage"][0], -9999.0)
        assert np.allclose(obs0["tables"]["charger"][0], -9999.0)
    finally:
        e_asset.close()


def test_r2_h16_m2_m3_m4_m9_and_m15_rule_engine_multi_community_audits_and_dr(tmp_path: Path):
    # R2-H16: Explicit null in electrical_service.limits and EV battery capacity runs evaluate_v2() cleanly.
    s_null = _dataset_schema("citylearn_three_phase_electrical_service_demo")
    s_null["simulation_start_time_step"] = 0
    s_null["simulation_end_time_step"] = 3
    for idx, bcfg in enumerate(s_null["buildings"].values()):
        bcfg["include"] = idx == 0
        if idx == 0:
            bcfg["electrical_service"] = {
                "mode": "single_phase",
                "limits": {"total": {"import_kw": 10.0, "export_kw": None}},
            }
    e_null = CityLearnEnv(s_null, export_kpis_on_episode_end=False)
    try:
        e_null.reset(seed=0)
        while not e_null.terminated:
            e_null.step(_zero_entity_action(e_null))
        k_null = e_null.evaluate_v2()
        assert not k_null.empty
    finally:
        e_null.close()

    # R2-M3: IndependentBalanceAudit resolves tariff_files from constructor root_directory.
    _write_basic_csvs(tmp_path, 4, nsl=2.0, building_filename="b1.csv")
    _write_basic_csvs(tmp_path, 4, nsl=0.0, pv=3.0, building_filename="b2.csv")
    pd.DataFrame(
        {
            "grid_export_price": [0.05] * 4,
            "community_buy_price": [0.12] * 4,
            "community_sell_price": [0.12] * 4,
        }
    ).to_csv(tmp_path / "tariff_b1.csv", index=False)
    s_mkt = _minimal_schema(tmp_path, 4)
    s_mkt["root_directory"] = None
    s_mkt["buildings"] = {
        "Building_1": {
            "include": True,
            "energy_simulation": "b1.csv",
            "weather": "w.csv",
            "carbon_intensity": "c.csv",
            "pricing": "p.csv",
        },
        "Building_2": {
            "include": True,
            "energy_simulation": "b2.csv",
            "weather": "w.csv",
            "carbon_intensity": "c.csv",
            "pricing": "p.csv",
            "pv": {"type": "citylearn.energy_model.PV", "attributes": {"nominal_power": 1.0}},
        },
    }
    s_mkt["community_market"] = {
        "enabled": True,
        "type": "settlement",
        "attributes": {
            "settlement_version": 2,
            "grid_export_price": 0.05,
            "tariff_files": {"Building_1": "tariff_b1.csv"},
        },
    }
    e_mkt = CityLearnEnv(copy.deepcopy(s_mkt), root_directory=str(tmp_path), export_kpis_on_episode_end=False)
    try:
        e_mkt.reset(seed=0)
        with IndependentBalanceAudit(e_mkt) as audit:
            while not e_mkt.terminated:
                e_mkt.step([[]])
            audit.finish()
    finally:
        e_mkt.close()

    # R2-M2: MultiCommunityEnv rejects heterogeneous community_market.kpis across market-enabled communities.
    s_c1 = copy.deepcopy(s_mkt)
    s_c1["root_directory"] = str(tmp_path)
    s_c1["community_market"]["kpis"] = {"community_local_traded_enabled": False}
    s_c2 = copy.deepcopy(s_mkt)
    s_c2["root_directory"] = str(tmp_path)
    s_c2["community_market"]["kpis"] = {"community_local_traded_enabled": True}
    with pytest.raises(ValueError, match="community_market.kpis"):
        MultiCommunityEnv(
            communities=[{"community_id": "c1", "schema": s_c1}, {"community_id": "c2", "schema": s_c2}]
        )

    # R2-M15: MultiCommunityEnv preserves carried EV SOH on episode 1+ in portfolio_ev_battery_health_terminal_soh_ratio.
    s_ev_mc = _dataset_schema("citylearn_challenge_2022_phase_all_plus_evs")
    for idx, bcfg in enumerate(s_ev_mc["buildings"].values()):
        bcfg["include"] = idx == 0
    for ev_cfg in s_ev_mc["electric_vehicles_def"].values():
        ev_cfg["battery"]["attributes"]["capacity_loss_coefficient"] = 1e-2
    mc_ev = MultiCommunityEnv(
        communities=[
            {
                "community_id": "c_ev",
                "schema": s_ev_mc,
                "env_kwargs": {
                    "simulation_start_time_step": 0,
                    "simulation_end_time_step": 7,
                    "episode_time_steps": 4,
                    "ev_soc_carryover": True,
                    "export_kpis_on_episode_end": False,
                },
            }
        ]
    )
    try:
        mc_ev.reset(seed=0)
        while not mc_ev.terminated:
            mc_ev.step({"c_ev": [np.ones(sp.shape, dtype="float32") for sp in mc_ev.action_space["c_ev"]]})
        mc_ev.reset()
        while not mc_ev.terminated:
            mc_ev.step({"c_ev": [np.zeros(sp.shape, dtype="float32") for sp in mc_ev.action_space["c_ev"]]})
        k_mc = mc_ev.evaluate_v2(include_business_as_usual=False, include_battery_health_audit=True)
        local_soh = float(
            k_mc[(k_mc["level"] == "district") & (k_mc["cost_function"] == "district_ev_battery_health_terminal_soh_ratio")][
                "value"
            ].iloc[0]
        )
        port_soh = float(
            k_mc[(k_mc["level"] == "portfolio") & (k_mc["cost_function"] == "portfolio_ev_battery_health_terminal_soh_ratio")][
                "value"
            ].iloc[0]
        )
        assert local_soh < 1.0
        assert port_soh == pytest.approx(local_soh, abs=1e-9)
    finally:
        mc_ev.close()

    # R2-M4: CityLearnPhysicsInvariantService and IndependentBalanceAudit reject >100% combined charge+discharge step duty.
    s_duty = _minimal_schema(tmp_path, 3)
    s_duty["buildings"]["Building_1"]["energy_simulation"] = "b1.csv"
    s_duty["actions"] = {"electrical_storage": {"active": True}}
    s_duty["buildings"]["Building_1"]["electrical_storage"] = {
        "type": "citylearn.energy_model.Battery",
        "attributes": {"capacity": 20.0, "nominal_power": 5.0, "initial_soc": 0.5, "efficiency": 1.0},
    }
    e_duty = CityLearnEnv(s_duty, physics_invariant_checks=False, export_kpis_on_episode_end=False)
    try:
        e_duty.reset(seed=0)
        svc = CityLearnPhysicsInvariantService(e_duty)
        svc.capture_battery_energy_before_actions(0)
        bat = e_duty.buildings[0].electrical_storage
        bat._energy_event_step = 0
        bat._energy_events = [
            {"kind": "transfer", "before": 10.0, "after": 14.0, "terminal": 4.0},
            {"kind": "transfer", "before": 14.0, "after": 10.0, "terminal": -4.0},
        ]
        bat._Battery__efficiency_history = [1.0, 1.0]
        with pytest.raises(PhysicsInvariantError, match="duty"):
            svc._assert_battery_energy_changes(0)

        e_duty.reset(seed=0)
        bat = e_duty.buildings[0].electrical_storage
        orig_apply = e_duty.buildings[0].apply_actions

        def _tampered_apply(*args, **kwargs):
            orig_apply(*args, **kwargs)
            bat._energy_event_step = 0
            bat._energy_events = [
                {"kind": "transfer", "before": 10.0, "after": 14.0, "terminal": 4.0, "bus": 4.0},
                {"kind": "transfer", "before": 14.0, "after": 10.0, "terminal": -4.0, "bus": -4.0},
            ]

        e_duty.buildings[0].apply_actions = _tampered_apply
        with pytest.raises(BalanceAuditError, match="duty"):
            with IndependentBalanceAudit(e_duty) as audit:
                e_duty.step([[0.0]])
                audit.finish()
    finally:
        e_duty.close()

    # R2-M9: Member over-delivery in DR event 1 cannot mask shortfall in DR event 2 in compliance_ratio.
    _write_basic_csvs(tmp_path, 8, nsl=[4.0, 4.0, 1.0, 4.0, 4.0, 4.0, 4.0, 4.0], building_filename="b_dr1.csv")
    _write_basic_csvs(tmp_path, 8, nsl=[4.0] * 8, building_filename="b_dr2.csv")
    dr_csv = tmp_path / "dr_reqs.csv"
    pd.DataFrame(
        [
            {
                "request_id": "ev1_over",
                "issuer": "dso",
                "direction": "down",
                "start_time_step": 2,
                "end_time_step": 2,
                "target_power_kw": 2.0,
                "activation_price_eur_per_kwh": 0.5,
                "shortfall_penalty_eur_per_kwh": 1.0,
            },
            {
                "request_id": "ev2_miss",
                "issuer": "dso",
                "direction": "down",
                "start_time_step": 5,
                "end_time_step": 5,
                "target_power_kw": 2.0,
                "activation_price_eur_per_kwh": 0.5,
                "shortfall_penalty_eur_per_kwh": 1.0,
            },
        ]
    ).to_csv(dr_csv, index=False)
    s_dr = _minimal_schema(tmp_path, 8)
    s_dr["interface"] = "entity"
    s_dr["buildings"] = {
        "Building_1": {
            "include": True,
            "energy_simulation": "b_dr1.csv",
            "weather": "w.csv",
            "carbon_intensity": "c.csv",
            "pricing": "p.csv",
        },
        "Building_2": {
            "include": True,
            "energy_simulation": "b_dr2.csv",
            "weather": "w.csv",
            "carbon_intensity": "c.csv",
            "pricing": "p.csv",
        },
    }
    s_dr["demand_response"] = {
        "enabled": True,
        "baseline_window_seconds": 7200,
        "requests_file": str(dr_csv),
    }
    e_dr = CityLearnEnv(s_dr, export_kpis_on_episode_end=False)
    try:
        e_dr.reset(seed=0)
        while not e_dr.terminated:
            e_dr.step(_zero_entity_action(e_dr))
        k_dr = e_dr.evaluate_v2(include_business_as_usual=False)
        b_dr_rows = k_dr[k_dr["name"] == "Building_1"].set_index("cost_function")["value"]
        assert float(b_dr_rows["building_demand_response_shortfall_total_kwh"]) > 0.0
        assert float(b_dr_rows["building_demand_response_compliance_ratio"]) == pytest.approx(0.5)
    finally:
        e_dr.close()


def test_r2_m11_m12_m13_and_m14_entity_map_ev_action_validation_inactive_obs_and_discrete_wrappers():
    # R2-M11 & R2-M12: per-building entity map routes electric_vehicle_storage_<cid>; invalid actions raise cleanly; 1e100 clips.
    s_ent = _dataset_schema("citylearn_three_phase_electrical_service_demo")
    s_ent["simulation_start_time_step"] = 0
    s_ent["simulation_end_time_step"] = 3
    s_ent["observation_bundles"] = {"entity_core_electrical": True}
    for idx, bcfg in enumerate(s_ent["buildings"].values()):
        bcfg["include"] = idx < 2
    b_names = [k for k, v in s_ent["buildings"].items() if v.get("include")]
    # R2-M13: Disable carbon_intensity (district feature) & non_shiftable_load only on buildings[0].
    s_ent["buildings"][b_names[0]]["inactive_observations"] = ["carbon_intensity", "non_shiftable_load"]
    e_ent = CityLearnEnv(s_ent, export_kpis_on_episode_end=False)
    try:
        obs0, _ = e_ent.reset(seed=0)
        assert e_ent.observation_space.contains(obs0)
        d_feats = e_ent.entity_specs["tables"]["district"]["features"]
        assert "carbon_intensity" in d_feats
        b_obs_feats = e_ent.entity_specs["tables"]["building"]["features"]
        nsl_idx = b_obs_feats.index("load_power_kw")
        assert float(obs0["tables"]["building"][0, nsl_idx]) == -1.0
        assert float(obs0["tables"]["building"][1, nsl_idx]) >= 0.0

        # Invalid map values reject before advancing time_step.
        with pytest.raises(ValueError):
            e_ent.step({"map": {f"building:{b_names[0]}": {"electrical_storage": "bad"}}})
        with pytest.raises(ValueError):
            e_ent.step({"map": {f"building:{b_names[0]}": {"electrical_storage": True}}})
        assert e_ent.time_step == 0

        # 1e100 in tables clips to 1.0 instead of overflowing float32 to inf.
        big_act = _zero_entity_action(e_ent)
        big_act["tables"]["building"] = np.full(big_act["tables"]["building"].shape, 1.0e100, dtype=np.float64)
        e_ent.step(big_act)
        assert e_ent.time_step == 1

        # Per-building map electric_vehicle_storage_<cid> actually charges the EV!
        cid = e_ent.buildings[0].electric_vehicle_chargers[0].charger_id
        e_ent.step({"map": {f"building:{b_names[0]}": {f"electric_vehicle_storage_{cid}": 0.6}}})
        assert float(e_ent.buildings[0].electric_vehicle_chargers[0].electricity_consumption[1]) > 0.0
    finally:
        e_ent.close()

    # Flat non-numeric action rejects upfront before mutating t=0.
    s_flat = _dataset_schema("citylearn_challenge_2022_phase_1")
    e_flat = CityLearnEnv(s_flat, buildings=["Building_1"], episode_time_steps=3, export_kpis_on_episode_end=False)
    try:
        e_flat.reset(seed=0)
        with pytest.raises(ValueError):
            e_flat.step([["not_a_number"]])
        assert e_flat.time_step == 0
    finally:
        e_flat.close()

    # R2-M14: Discrete action_dimension + StableBaselines3Wrapper(TabularQLearningWrapper) + RLlibMultiAgentEnv.step_many.
    e_tab = TabularQLearningWrapper(
        CityLearnEnv(
            _dataset_schema("citylearn_challenge_2022_phase_1"),
            buildings=["Building_1"],
            central_agent=True,
            active_observations=["hour"],
            episode_time_steps=3,
            export_kpis_on_episode_end=False,
        ),
        observation_bin_sizes=[{"hour": 4}],
        action_bin_sizes=[{"electrical_storage": 3}],
    )
    sb3_tab = StableBaselines3Wrapper(e_tab)
    try:
        ag = Agent(e_tab)
        assert ag.action_dimension == [1]
        obs_sb3, _ = sb3_tab.reset(seed=0)
        assert sb3_tab.observation_space.contains(obs_sb3)
        obs_sb3_next, *_ = sb3_tab.step(0)
        assert sb3_tab.observation_space.contains(obs_sb3_next)
    finally:
        sb3_tab.close()

    rllib_env = RLlibMultiAgentObservationWrapper(
        RLlibMultiAgentActionWrapper(
            RLlibMultiAgentRewardWrapper(
                CityLearnEnv(
                    _dataset_schema("citylearn_challenge_2022_phase_1"),
                    buildings=["Building_1", "Building_2"],
                    central_agent=False,
                    episode_time_steps=4,
                    export_kpis_on_episode_end=False,
                )
            )
        )
    )
    try:
        rllib_env.reset(seed=0)
        obs_r, rew_r, term_r, trunc_r, _ = rllib_env.step_many(
            {"agent_0": np.array([0.2], dtype="float32")}, repeat_steps=2
        )
        assert set(obs_r) == {"agent_0", "agent_1"}
        assert set(rew_r) == {"agent_0", "agent_1"}
        assert not (term_r or trunc_r)
    finally:
        rllib_env.close()


def test_r2_m16_m17_m18_m19_and_l1_l2_l5_l6_l7_l8_utilities_agents_simulator_validators_and_docs(tmp_path: Path):
    # R2-M16: CostFunction.normalized_unserved_energy rolling prefix sum & CostFunction.peak([]).
    nue = CostFunction.normalized_unserved_energy([10.0, 10.0, 10.0, 70.0], [5.0, 10.0, 10.0, 70.0])
    assert nue == pytest.approx([0.5, 0.25, 5.0 / 30.0, 0.05], rel=1e-6)
    assert CostFunction.peak([]) == []

    # R2-M17: MARLISA guards (central_agent=True, missing net_electricity_consumption, zero annual demand).
    e_ca = CityLearnEnv(
        _dataset_schema("citylearn_challenge_2022_phase_1"),
        buildings=["Building_1", "Building_2"],
        central_agent=True,
        episode_time_steps=3,
        export_kpis_on_episode_end=False,
    )
    try:
        with pytest.raises(ValueError, match="central_agent=False"):
            MARLISA(e_ca)
    finally:
        e_ca.close()

    _write_basic_csvs(tmp_path, 4, nsl=0.0, building_filename="b_zero1.csv")
    _write_basic_csvs(tmp_path, 4, nsl=0.0, building_filename="b_zero2.csv")
    s_mar = _minimal_schema(tmp_path, 4)
    s_mar["central_agent"] = False
    s_mar["actions"] = {"electrical_storage": {"active": True}}
    s_mar["buildings"] = {
        f"Building_{i}": {
            "include": True,
            "energy_simulation": f"b_zero{i}.csv",
            "weather": "w.csv",
            "carbon_intensity": "c.csv",
            "pricing": "p.csv",
            "electrical_storage": {
                "type": "citylearn.energy_model.Battery",
                "attributes": {"capacity": 10.0, "nominal_power": 5.0, "initial_soc": 0.5, "efficiency": 0.9},
            },
        }
        for i in (1, 2)
    }
    e_mar = CityLearnEnv(copy.deepcopy(s_mar), export_kpis_on_episode_end=False)
    try:
        ag_mar = MARLISA(e_mar)
        assert len(ag_mar.energy_size_coefficient) == 2
    finally:
        e_mar.close()

    s_mar_no_net = copy.deepcopy(s_mar)
    s_mar_no_net["observations"]["net_electricity_consumption"]["active"] = False
    e_mar_no_net = CityLearnEnv(s_mar_no_net, export_kpis_on_episode_end=False)
    try:
        with pytest.raises(ValueError, match="net_electricity_consumption"):
            MARLISA(e_mar_no_net)
    finally:
        e_mar_no_net.close()

    # R2-M18: RBC classes succeed and predict empty actions when all actions are inactive.
    s_no_act = _dataset_schema("citylearn_challenge_2022_phase_1")
    for k in s_no_act["actions"]:
        s_no_act["actions"][k]["active"] = False
    e_no_act = CityLearnEnv(s_no_act, buildings=["Building_1"], episode_time_steps=3, export_kpis_on_episode_end=False)
    try:
        obs_na, _ = e_no_act.reset(seed=0)
        for cls in (BasicRBC, OptimizedRBC, BasicBatteryRBC, BasicElectricVehicleRBC_ReferenceController):
            ctrl = cls(e_no_act)
            assert ctrl.predict(obs_na) == [[]]
    finally:
        e_no_act.close()

    # R2-M19: Unknown building name raises ValueError; Simulator copies caller dicts and survives empty dynamic buildings.
    with pytest.raises(ValueError, match="Unknown building"):
        CityLearnEnv(_dataset_schema("citylearn_challenge_2022_phase_1"), buildings=["NonExistent_Building"])

    env_kw = {
        "buildings": ["Building_1"],
        "simulation_start_time_step": 0,
        "simulation_end_time_step": 3,
        "episode_time_steps": 4,
        "export_kpis_on_episode_end": False,
    }
    agent_kw: dict = {}
    env_kw_snap = copy.deepcopy(env_kw)
    Simulator.evaluate(
        schema=_dataset_schema("citylearn_challenge_2022_phase_1"),
        agent_name="citylearn.agents.rbc.BasicRBC",
        env_kwargs=env_kw,
        agent_kwargs=agent_kw,
        random_seed=0,
        output_directory=tmp_path / "sim_out",
        business_as_usual=False,
    )
    assert env_kw == env_kw_snap
    assert agent_kw == {}

    # R2-L1 & R2-L2: ReliabilityMetricsPowerOutage validation + SUMMARY_COLUMNS completeness.
    assert "max_building_peak_unserved_power_kw" in SUMMARY_COLUMNS
    with pytest.raises(ValueError):
        ReliabilityMetricsPowerOutage(saifi=-1.0)
    with pytest.raises(ValueError):
        ReliabilityMetricsPowerOutage(start_time_steps=[-3, 5])

    # R2-L5 & R2-L6: LSTMDynamics input_size validation, DR config validation, and observation contract/bundle validation.
    baeda = _dataset_schema("baeda_3dem")
    dyn_attr = baeda["buildings"]["Building_1"]["dynamics"]["attributes"]
    with pytest.raises(ValueError, match="input_size"):
        LSTMDynamics(
            filepath=str(Path(baeda["root_directory"]) / dyn_attr["filename"]),
            input_observation_names=dyn_attr["input_observation_names"],
            input_normalization_minimum=dyn_attr["input_normalization_minimum"],
            input_normalization_maximum=dyn_attr["input_normalization_maximum"],
            input_size=len(dyn_attr["input_observation_names"]) + 5,
            hidden_size=dyn_attr["hidden_size"],
            num_layers=dyn_attr["num_layers"],
            lookback=dyn_attr["lookback"],
        )

    s_bad_bundle = _minimal_schema(tmp_path, 3)
    s_bad_bundle["buildings"]["Building_1"]["energy_simulation"] = "b_zero1.csv"
    s_bad_bundle["interface"] = "entity"
    s_bad_bundle["observation_bundles"] = {"typo_bundle": True}
    with pytest.raises(ValueError, match="observation_bundles"):
        CityLearnEnv(s_bad_bundle)

    s_bad_contract = _minimal_schema(tmp_path, 3)
    s_bad_contract["buildings"]["Building_1"]["energy_simulation"] = "b_zero1.csv"
    s_bad_contract["robustness"] = {"enabled": False, "agent_observation_contract": "not_a_mapping"}
    with pytest.raises(ValueError, match="agent_observation_contract"):
        CityLearnEnv(s_bad_contract)

    s_bad_dr = _minimal_schema(tmp_path, 3)
    s_bad_dr["buildings"]["Building_1"]["energy_simulation"] = "b_zero1.csv"
    s_bad_dr["interface"] = "entity"
    s_bad_dr["demand_response"] = {"enabled": True, "baseline_window_seconds": 0, "events": []}
    with pytest.raises(ValueError, match="baseline_window_seconds"):
        CityLearnEnv(s_bad_dr)

    # R2-L7: SolarPenaltyAndComfortReward preserves float64 precision.
    spc_meta = {
        "central_agent": False,
        "buildings": [
            {
                "name": "B1",
                "cooling_storage": {"capacity": 0.0},
                "heating_storage": {"capacity": 0.0},
                "dhw_storage": {"capacity": 0.0},
                "electrical_storage": {"capacity": 10.0},
            }
        ],
    }
    rf_spc = SolarPenaltyAndComfortReward(spc_meta)
    sample_obs = [
        {
            "net_electricity_consumption": 3.1234567890123,
            "electrical_storage_soc": 0.3333333333333,
            "hvac_mode": 1,
            "indoor_dry_bulb_temperature": 27.1234567890123,
            "indoor_dry_bulb_temperature_cooling_set_point": 24.0,
            "indoor_dry_bulb_temperature_heating_set_point": 20.0,
            "comfort_band": 2.0,
            "heating_demand": 0.0,
            "cooling_demand": 5.0,
        }
    ]
    expected_64 = SolarPenaltyReward(spc_meta).calculate(sample_obs)[0] + ComfortReward(spc_meta).calculate(sample_obs)[0]
    assert rf_spc.calculate(sample_obs)[0] == pytest.approx(expected_64, abs=1e-15)

    # R2-L8: EN/PT docs reflect electric_vehicles selection, -1.0 EV sentinels, and localized PT migration links.
    assert "does not select EVs" not in (ROOT / "docs/running_simulations.md").read_text(encoding="utf-8")
    assert "não escolhe VE" not in (ROOT / "docs/pt/running_simulations.md").read_text(encoding="utf-8")
    assert "-0.1 without EV" not in (ROOT / "docs/schema_reference.md").read_text(encoding="utf-8")
    assert "-0,1 sem VE" not in (ROOT / "docs/pt/schema_reference.md").read_text(encoding="utf-8")
    assert "../migration.md#" not in (ROOT / "docs/pt/releases.md").read_text(encoding="utf-8")
