# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Regression tests for CityLearn 3.8.5 physics, device and audit fixes (#507-#511)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from citylearn.base import EpisodeTracker
from citylearn.building import Building, LSTMDynamicsBuilding
from citylearn.citylearn import CityLearnEnv
from citylearn.data import (
    CarbonIntensity,
    ChargerSimulation,
    EnergySimulation,
    EscalatorSimulation,
    Pricing,
    WashingMachineSimulation,
    Weather,
)
from citylearn.electric_vehicle_charger import Charger
from citylearn.energy_model import (
    ElectricHeater,
    Escalator,
    HeatPump,
    StorageTank,
    WashingMachine,
)
from citylearn.internal.balance_audit import BalanceAuditError, IndependentBalanceAudit
from citylearn.internal.physics_invariants import PhysicsInvariantError
from private_access import physics_invariant_service

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / 'data' / 'datasets'
MINUTE_EV_DEMO = ROOT / 'tests' / 'data' / 'minute_ev_demo'
CHALLENGE_2021 = DATASETS / 'citylearn_challenge_2021' / 'schema.json'
THREE_PHASE_DEMO = DATASETS / 'citylearn_three_phase_electrical_service_demo' / 'schema.json'
THREE_PHASE_15S = DATASETS / 'citylearn_three_phase_electrical_service_demo_15s_parquet' / 'schema.json'
PLUS_EVS = DATASETS / 'citylearn_challenge_2022_phase_all_plus_evs' / 'schema.json'


def _copy_minute_env(tmp_path: Path, name: str = 'minute') -> Path:
    dest = tmp_path / name
    shutil.copytree(MINUTE_EV_DEMO, dest)
    return dest


# ---------------------------------------------------------------------------
# #507: Multi-charger EV transition must not overwrite connected EV SOC at t
# ---------------------------------------------------------------------------

def test_issue_507_connected_ev_soc_not_overwritten_when_connecting_elsewhere_next_step(tmp_path):
    """Building_A (charger_A) precedes Building_B (charger_B).

    EV_1 is connected to charger_B at t=0 and t=1 (departing after t=1) and scheduled to connect
    at charger_A at t=2 with arrival SOC 0.20. At t=1, EV_1 is still plugged into charger_B and
    its SOC after charging at t=0 must not be overwritten with 0.20.
    """
    dataset = _copy_minute_env(tmp_path, 'ev_507')
    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)

    # Build two charger CSVs: charger_A connects EV_1 at t=2 (arrival SOC 0.20);
    # charger_B holds EV_1 at t=0, t=1 (arrival SOC 0.50) and disconnects at t=2.
    base_charger = pd.read_csv(dataset / 'charger_1_1.csv')
    n = len(base_charger)

    charger_a = base_charger.copy()
    charger_a['electric_vehicle_charger_state'] = 3
    charger_a['electric_vehicle_id'] = ''
    charger_a['electric_vehicle_departure_time'] = -1
    charger_a['electric_vehicle_required_soc_departure'] = -0.1
    charger_a['electric_vehicle_estimated_arrival_time'] = -1
    charger_a['electric_vehicle_estimated_soc_arrival'] = -0.1
    charger_a.loc[1, 'electric_vehicle_charger_state'] = 2
    charger_a.loc[1, 'electric_vehicle_id'] = 'Electric_Vehicle_1'
    charger_a.loc[1, 'electric_vehicle_estimated_arrival_time'] = 1
    charger_a.loc[1, 'electric_vehicle_estimated_soc_arrival'] = 0.20
    charger_a.loc[2:n - 1, 'electric_vehicle_charger_state'] = 1
    charger_a.loc[2:n - 1, 'electric_vehicle_id'] = 'Electric_Vehicle_1'
    charger_a.loc[2:n - 1, 'electric_vehicle_departure_time'] = np.arange(n - 2, 0, -1)
    charger_a.loc[2:n - 1, 'electric_vehicle_required_soc_departure'] = 0.80
    charger_a.loc[2, 'electric_vehicle_estimated_soc_arrival'] = 0.20
    charger_a.to_csv(dataset / 'charger_a.csv', index=False)

    charger_b = base_charger.copy()
    charger_b['electric_vehicle_charger_state'] = 3
    charger_b['electric_vehicle_id'] = ''
    charger_b['electric_vehicle_departure_time'] = -1
    charger_b['electric_vehicle_required_soc_departure'] = -0.1
    charger_b['electric_vehicle_estimated_arrival_time'] = -1
    charger_b['electric_vehicle_estimated_soc_arrival'] = -0.1
    charger_b.loc[0:1, 'electric_vehicle_charger_state'] = 1
    charger_b.loc[0:1, 'electric_vehicle_id'] = 'Electric_Vehicle_1'
    charger_b.loc[0, 'electric_vehicle_departure_time'] = 2
    charger_b.loc[1, 'electric_vehicle_departure_time'] = 1
    charger_b.loc[0:1, 'electric_vehicle_required_soc_departure'] = 0.80
    charger_b.loc[0, 'electric_vehicle_estimated_soc_arrival'] = 0.50
    charger_b.to_csv(dataset / 'charger_b.csv', index=False)

    # Order Building_A before Building_B so charger_A is scanned first.
    b_template = schema['buildings']['Building_1']
    building_a = json.loads(json.dumps(b_template))
    building_b = json.loads(json.dumps(b_template))
    building_a['chargers'] = {
        'charger_A': {
            **b_template['chargers']['charger_1_1'],
            'charger_simulation': 'charger_a.csv',
        }
    }
    building_b['chargers'] = {
        'charger_B': {
            **b_template['chargers']['charger_1_1'],
            'charger_simulation': 'charger_b.csv',
        }
    }
    schema['buildings'] = {'Building_A': building_a, 'Building_B': building_b}
    schema['electric_vehicles_def']['Electric_Vehicle_1']['battery']['attributes']['initial_soc'] = 0.50
    schema['electric_vehicles_def']['Electric_Vehicle_1']['battery']['attributes']['loss_coefficient'] = 0.0
    schema_path = dataset / 'schema.json'
    schema_path.write_text(json.dumps(schema), encoding='utf-8')

    env = CityLearnEnv(str(schema_path), central_agent=False, episode_time_steps=5, random_seed=0)
    try:
        env.reset(seed=0)
        ev = env.electric_vehicles[0]
        assert float(ev.battery.soc[0]) == pytest.approx(0.50, abs=1e-5)

        # Charge EV_1 on charger_B at t=0 so its SOC rises well above 0.50.
        actions = []
        for names in env.action_names:
            vec = [0.0] * len(names)
            if 'electric_vehicle_storage_charger_B' in names:
                vec[names.index('electric_vehicle_storage_charger_B')] = 1.0
            actions.append(vec)
        env.step(actions)
        soc_after_t0 = float(ev.battery.soc[0])
        assert soc_after_t0 > 0.52

        # At t=1 (before applying t=1 actions), EV_1 is still connected to charger_B!
        # Its SOC at t=1 must match soc_after_t0, NOT charger_A's t=2 arrival SOC (0.20).
        assert env.buildings[1].electric_vehicle_chargers[0].connected_electric_vehicle is ev
        assert float(ev.battery.soc[1]) == pytest.approx(soc_after_t0, abs=1e-5)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# #508: Battery.charge() degradation on full charge with loss_coefficient=0
# ---------------------------------------------------------------------------

def test_issue_508_battery_full_charge_with_zero_standby_loss_respects_next_step_degraded_capacity(tmp_path):
    """Charging a 50 kWh battery (loss_coefficient=0, capacity_loss_coefficient=1e-4) to full
    must not trip PhysicsInvariantError on the next step even when idle.
    """
    dataset = _copy_minute_env(tmp_path, 'batt_508')
    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    # 900 s step with nominal_power=200 kW -> 50 kWh/step, enough to charge 40 kWh in one step.
    b_attrs = schema['buildings']['Building_1']['electrical_storage']['attributes']
    b_attrs.update(
        capacity=50.0,
        nominal_power=200.0,
        initial_soc=0.2,
        loss_coefficient=0.0,
        capacity_loss_coefficient=1.0e-4,
        efficiency=0.9,
        power_efficiency_curve=[[0.0, 0.9], [1.0, 0.9]],
        capacity_power_curve=[[0.0, 1.0], [1.0, 1.0]],
        discharge_power_curve=[[0.0, 1.0], [1.0, 1.0]],
    )
    schema_path = dataset / 'schema.json'
    schema_path.write_text(json.dumps(schema), encoding='utf-8')

    env = CityLearnEnv(
        str(schema_path),
        central_agent=True,
        episode_time_steps=4,
        random_seed=0,
        physics_invariant_checks=True,
    )
    try:
        env.reset(seed=0)
        names = env.action_names[0]
        full_charge = [0.0] * len(names)
        full_charge[names.index('electrical_storage')] = 1.0
        idle = [0.0] * len(names)

        # Step 0: charge all the way to degraded capacity.
        env.step([full_charge])
        # Step 1: idle step must pass physics_invariant_checks without raising PhysicsInvariantError.
        env.step([idle])
        battery = env.buildings[0].electrical_storage
        assert float(battery.soc[0]) * float(battery.capacity) <= float(battery.degraded_capacity) + 1e-5
        assert float(battery.soc[1]) * float(battery.capacity) <= float(battery.capacity_before_step[1]) + 1e-5
    finally:
        env.close()


# ---------------------------------------------------------------------------
# #509: Thermal storage action bounds in thermal units (not electrical P/C)
# ---------------------------------------------------------------------------

def test_issue_509_thermal_storage_action_space_uses_thermal_units():
    """A heat pump with nominal_power=4 kW_e and COP>=4 charging a 20 kWh_th tank must not be
    throttled to 4/20 = 0.20 in action_space; its upper bound must reflect thermal output and
    its lower bound peak thermal demand, both capped at 1.0.
    """
    n = 6
    tracker = EpisodeTracker(0, n - 1)
    tracker.next_episode(n, False, False, 0)
    energy_sim = EnergySimulation(
        month=np.ones(n),
        hour=np.arange(1, n + 1),
        day_type=np.ones(n),
        daylight_savings_status=np.zeros(n),
        indoor_dry_bulb_temperature=np.full(n, 22.0),
        average_unmet_cooling_setpoint_difference=np.zeros(n),
        indoor_relative_humidity=np.full(n, 50.0),
        non_shiftable_load=np.full(n, 1.0),
        dhw_demand=np.full(n, 1.5),
        cooling_demand=np.full(n, 10.0),
        heating_demand=np.zeros(n),
        solar_generation=np.zeros(n),
    )
    # Outdoor 30 C with target_cooling_temperature 10 C, efficiency 0.2825 -> COP = 0.2825 * 283.15 / 20 ~= 4.0.
    weather = Weather(
        outdoor_dry_bulb_temperature=np.full(n, 30.0),
        outdoor_relative_humidity=np.full(n, 50.0),
        diffuse_solar_irradiance=np.zeros(n),
        direct_solar_irradiance=np.zeros(n),
        outdoor_dry_bulb_temperature_predicted_1=np.full(n, 30.0),
        outdoor_dry_bulb_temperature_predicted_2=np.full(n, 30.0),
        outdoor_dry_bulb_temperature_predicted_3=np.full(n, 30.0),
        outdoor_relative_humidity_predicted_1=np.full(n, 50.0),
        outdoor_relative_humidity_predicted_2=np.full(n, 50.0),
        outdoor_relative_humidity_predicted_3=np.full(n, 50.0),
        diffuse_solar_irradiance_predicted_1=np.zeros(n),
        diffuse_solar_irradiance_predicted_2=np.zeros(n),
        diffuse_solar_irradiance_predicted_3=np.zeros(n),
        direct_solar_irradiance_predicted_1=np.zeros(n),
        direct_solar_irradiance_predicted_2=np.zeros(n),
        direct_solar_irradiance_predicted_3=np.zeros(n),
    )
    pricing = Pricing(
        electricity_pricing=np.ones(n),
        electricity_pricing_predicted_1=np.ones(n),
        electricity_pricing_predicted_2=np.ones(n),
        electricity_pricing_predicted_3=np.ones(n),
    )
    carbon = CarbonIntensity(carbon_intensity=np.zeros(n))

    cooling_hp = HeatPump(
        nominal_power=4.0,
        efficiency=0.2825,
        target_cooling_temperature=10.0,
        target_heating_temperature=45.0,
        episode_tracker=tracker,
    )
    dhw_heater = ElectricHeater(nominal_power=4.0, efficiency=0.9, episode_tracker=tracker)
    cooling_tank = StorageTank(capacity=20.0, efficiency=1.0, loss_coefficient=0.0, episode_tracker=tracker)
    dhw_tank = StorageTank(capacity=10.0, efficiency=1.0, loss_coefficient=0.0, episode_tracker=tracker)

    building = Building(
        energy_simulation=energy_sim,
        weather=weather,
        observation_metadata={'hour': True, 'net_electricity_consumption': True},
        action_metadata={'cooling_storage': True, 'dhw_storage': True},
        episode_tracker=tracker,
        name='B509',
        carbon_intensity=carbon,
        pricing=pricing,
        cooling_storage=cooling_tank,
        cooling_device=cooling_hp,
        dhw_storage=dhw_tank,
        dhw_device=dhw_heater,
        seconds_per_time_step=3600,
    )
    space = building.action_space
    c_idx = building.active_actions.index('cooling_storage')
    d_idx = building.active_actions.index('dhw_storage')

    expected_cop = float(cooling_hp.get_cop(30.0, heating=False))
    expected_cooling_high = min((4.0 * expected_cop) / 20.0, 1.0)
    expected_cooling_low = -min(10.0 / 20.0, 1.0)
    assert float(space.high[c_idx]) == pytest.approx(expected_cooling_high, rel=1e-5)
    assert float(space.low[c_idx]) == pytest.approx(expected_cooling_low, rel=1e-5)
    # Old buggy code returned 4.0 / 20.0 = 0.20, throttling to 1/COP!
    assert float(space.high[c_idx]) > 0.75
    assert float(space.low[c_idx]) == pytest.approx(-0.5, abs=1e-5)

    # ElectricHeater: max thermal output = 4.0 * 0.9 = 3.6 kW_th (not 4.0 kW_e); peak demand = 1.5 kW_th.
    assert float(space.high[d_idx]) == pytest.approx(3.6 / 10.0, rel=1e-5)
    assert float(space.low[d_idx]) == pytest.approx(-1.5 / 10.0, rel=1e-5)


# ---------------------------------------------------------------------------
# #510: PhysicsInvariantService and IndependentBalanceAudit blind spots
# ---------------------------------------------------------------------------

def test_issue_510_directional_charger_power_bound_catches_unidirectional_discharge(tmp_path):
    """A unidirectional charger (max_discharging_power=0) discharging must fail PhysicsInvariantError."""
    dataset = _copy_minute_env(tmp_path, 'dir_510')
    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    schema['buildings']['Building_1']['chargers']['charger_1_1']['attributes']['max_charging_power'] = 22.0
    schema['buildings']['Building_1']['chargers']['charger_1_1']['attributes']['max_discharging_power'] = 0.0
    schema_path = dataset / 'schema.json'
    schema_path.write_text(json.dumps(schema), encoding='utf-8')

    env = CityLearnEnv(str(schema_path), central_agent=True, episode_time_steps=4, random_seed=0,
                       physics_invariant_checks=True)
    try:
        env.reset(seed=0)
        charger = env.buildings[0].electric_vehicle_chargers[0]
        # Inject illegal discharge on a unidirectional charger.
        charger._Charger__electricity_consumption[0] = -1.0
        with pytest.raises(PhysicsInvariantError, match='Charger'):
            physics_invariant_service(env)._assert_charger_power_bounds(env.buildings[0], 0)
    finally:
        env.close()


def test_issue_510_outage_thermal_relaxation_only_at_t0_pre_action(tmp_path):
    """At t > 0 during an outage, a thermal device delivering heat with zero electricity must raise."""
    dataset = tmp_path / 'outage_510'
    shutil.copytree(DATASETS / 'citylearn_challenge_2021', dataset)
    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    start = 4800
    for idx, (name, b_cfg) in enumerate(schema['buildings'].items()):
        b_cfg['include'] = idx == 0
        if idx != 0:
            continue
        frame = pd.read_csv(dataset / b_cfg['energy_simulation'])
        frame['power_outage'] = 0
        frame.loc[start:start + 5, 'power_outage'] = 1
        frame.loc[start:start + 5, 'cooling_demand'] = 10.0
        frame.to_csv(dataset / b_cfg['energy_simulation'], index=False)
        b_cfg['power_outage'] = {'simulate_power_outage': True}
        b_cfg['electrical_storage']['attributes'].update(capacity=2000.0, nominal_power=1000.0, initial_soc=1.0)
    schema_path = dataset / 'schema.json'
    schema_path.write_text(json.dumps(schema), encoding='utf-8')

    env = CityLearnEnv(
        str(schema_path),
        central_agent=True,
        simulation_start_time_step=start,
        simulation_end_time_step=start + 4,
        episode_time_steps=5,
        random_seed=0,
        physics_invariant_checks=True,
    )
    try:
        env.reset(seed=0)
        names = env.action_names[0]
        action = [0.0] * len(names)
        action[names.index('electrical_storage')] = -1.0
        env.step([action])  # t=0
        env.step([action])  # t=1
        building = env.buildings[0]
        assert building.power_outage
        assert float(building.energy_from_cooling_device[1]) > 0.0
        # Zero out cooling electricity at t=1 while heat output remains positive.
        building.cooling_device.set_electricity_consumption(0.0, time_step=1)
        with pytest.raises(PhysicsInvariantError, match='Thermal device conversion mismatch'):
            physics_invariant_service(env)._assert_thermal_device_conversion(building, 1)
    finally:
        env.close()


def test_issue_510_outage_local_balance_catches_netted_charger_flows_and_pv_curtailment(tmp_path):
    """Per-charger gross flows and pv_curtailment must be verified during outages."""
    dataset = _copy_minute_env(tmp_path, 'outage_netted_510')
    frame = pd.read_csv(dataset / 'Building_1.csv')
    frame['power_outage'] = 1
    frame['non_shiftable_load'] = 0.0
    frame['solar_generation'] = 4.0
    frame.to_csv(dataset / 'Building_1.csv', index=False)

    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    b = schema['buildings']['Building_1']
    b['power_outage'] = {'simulate_power_outage': True, 'vehicle_to_building': True}
    b['pv'] = {'type': 'citylearn.energy_model.PV', 'autosize': False,
               'attributes': {'generation_mode': 'absolute', 'nominal_power': 20.0}}
    b['chargers']['charger_1_2'] = json.loads(json.dumps(b['chargers']['charger_1_1']))
    schema_path = dataset / 'schema.json'
    schema_path.write_text(json.dumps(schema), encoding='utf-8')

    env = CityLearnEnv(str(schema_path), central_agent=True, episode_time_steps=4, random_seed=0,
                       physics_invariant_checks=True)
    try:
        env.reset(seed=0)
        building = env.buildings[0]
        c1, c2 = building.electric_vehicle_chargers
        # Netted charger_energy stays 0.0 (-2 + 2), hiding V2B discharge when PV already covers loads!
        c1._Charger__electricity_consumption[0] = -2.0
        c2._Charger__electricity_consumption[0] = 2.0
        building._Building__chargers_electricity_consumption[0] = 0.0
        with pytest.raises(PhysicsInvariantError):
            physics_invariant_service(env)._assert_outage_local_balance(building, 0)

        # Reset chargers to 0, corrupt pv_curtailment: must be caught.
        c1._Charger__electricity_consumption[0] = 0.0
        c2._Charger__electricity_consumption[0] = 0.0
        building._Building__pv_curtailment[0] = 0.0
        with pytest.raises(PhysicsInvariantError, match='curtailment'):
            physics_invariant_service(env)._assert_outage_local_balance(building, 0)
    finally:
        env.close()


def test_issue_510_subhourly_energy_eps_catches_small_15s_imbalance():
    """At 15s steps, a 2e-4 kWh (48 W) balance error must be caught (old fixed 5e-4 kWh missed it)."""
    env = CityLearnEnv(str(THREE_PHASE_15S), central_agent=True, episode_time_steps=4, random_seed=0,
                       physics_invariant_checks=True)
    try:
        env.reset(seed=0)
        building = env.buildings[0]
        # 2e-4 kWh at 15 s = 48 W error: below fixed 5e-4 kWh, well above step-scaled epsilon.
        building._Building__net_electricity_consumption[0] = float(building.net_electricity_consumption[0]) + 2.0e-4
        with pytest.raises(PhysicsInvariantError, match='Net energy balance mismatch'):
            physics_invariant_service(env)._assert_building_energy_balance(building, 0)
    finally:
        env.close()


def test_issue_510_charger_ac_dc_efficiency_and_thermal_storage_and_three_phase_limits(tmp_path):
    """PhysicsInvariantService and IndependentBalanceAudit catch:
    (a) EV charger AC/DC efficiency mismatch,
    (b) thermal storage energy/standby mismatch,
    (c) three-phase electrical-service limit breach by controllable assets.
    """
    # (a) EV charger AC/DC efficiency mismatch in PhysicsInvariantService & IndependentBalanceAudit
    dataset = _copy_minute_env(tmp_path, 'eff_510')
    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    schema_path = dataset / 'schema.json'
    schema_path.write_text(json.dumps(schema), encoding='utf-8')

    env = CityLearnEnv(str(schema_path), central_agent=True, episode_time_steps=4, random_seed=0,
                       physics_invariant_checks=True)
    try:
        env.reset(seed=0)
        names = env.action_names[0]
        charge = [0.0] * len(names)
        charge[names.index('electric_vehicle_storage_charger_1_1')] = 0.8
        env.step([charge])
        building = env.buildings[0]
        charger = building.electric_vehicle_chargers[0]
        ev = charger.connected_electric_vehicle
        assert float(charger.electricity_consumption[0]) > 0.0
        # Corrupt AC consumption so AC/DC ratio violates charger efficiency while staying within power bounds.
        charger._Charger__electricity_consumption[0] = float(ev.battery.electricity_consumption[0]) * 0.5
        with pytest.raises(PhysicsInvariantError, match='efficiency|AC|conversion'):
            physics_invariant_service(env).assert_step_invariants(0)
    finally:
        env.close()

    # (a2) IndependentBalanceAudit catches EV charger AC/DC conversion mismatch
    env_audit = CityLearnEnv(str(schema_path), central_agent=True, episode_time_steps=4, random_seed=0)
    try:
        env_audit.reset(seed=0)
        charger = env_audit.buildings[0].electric_vehicle_chargers[0]
        orig_update = charger.update_connected_electric_vehicle_soc

        def bad_ac_update(action_value):
            orig_update(action_value)
            ev = charger.connected_electric_vehicle
            if ev is not None and ev.battery.energy_provenance_events:
                # Inflate charger AC energy without changing DC terminal energy: loss > 0 so old loss>=0 missed it!
                old_ac = float(charger._Charger__electricity_consumption[charger.time_step])
                if old_ac > 0.0:
                    extra = 0.25
                    charger._Charger__electricity_consumption[charger.time_step] = old_ac + extra
                    ev.battery.energy_provenance_events[-1]['bus'] = old_ac + extra

        charger.update_connected_electric_vehicle_soc = bad_ac_update
        names = env_audit.action_names[0]
        charge = [0.0] * len(names)
        charge[names.index('electric_vehicle_storage_charger_1_1')] = 0.8
        with pytest.raises(BalanceAuditError, match='charger'):
            with IndependentBalanceAudit(env_audit):
                env_audit.step([charge])
    finally:
        env_audit.close()

    # (b) Thermal storage energy/standby balance caught by PhysicsInvariantService
    env_th = CityLearnEnv(
        str(CHALLENGE_2021),
        central_agent=True,
        simulation_start_time_step=4800,
        simulation_end_time_step=4805,
        episode_time_steps=6,
        random_seed=0,
        physics_invariant_checks=True,
    )
    try:
        env_th.reset(seed=0)
        zero = [np.zeros(space.shape, dtype='float32') for space in env_th.action_space]
        env_th.step(zero)
        env_th.step(zero)
        building = env_th.buildings[0]
        # Corrupt cooling_storage SOC at t=1 without changing energy_balance.
        building.cooling_storage._StorageDevice__soc[1] = 0.5
        with pytest.raises(PhysicsInvariantError, match='cooling_storage'):
            physics_invariant_service(env_th).assert_step_invariants(1)
    finally:
        env_th.close()

    # (c) Three-phase electrical-service limit enforcement caught by PhysicsInvariantService
    env_3p = CityLearnEnv(str(THREE_PHASE_DEMO), central_agent=True, episode_time_steps=4, random_seed=0,
                          physics_invariant_checks=True)
    try:
        env_3p.reset(seed=0)
        names = env_3p.action_names[0]
        action = [0.0] * len(names)
        # Charge an EV on a three-phase limited building.
        ev_idx = next(i for i, n in enumerate(names) if n.startswith('electric_vehicle_storage_'))
        action[ev_idx] = 1.0
        env_3p.step([action])
        building = next(b for b in env_3p.buildings if getattr(b, '_electrical_service_enabled', False))
        # Find a charger with a phase limit and push its settled power past the phase import limit.
        charger = building.electric_vehicle_chargers[0]
        step_hours = float(building.seconds_per_time_step) / 3600.0
        extra_kwh = 50.0 * step_hours
        charger._Charger__electricity_consumption[0] = float(charger.electricity_consumption[0]) + extra_kwh
        building._Building__chargers_electricity_consumption[0] = float(building.chargers_electricity_consumption[0]) + extra_kwh
        building._Building__net_electricity_consumption[0] = float(building.net_electricity_consumption[0]) + extra_kwh
        with pytest.raises(PhysicsInvariantError, match='electrical service|phase|limit'):
            physics_invariant_service(env_3p)._assert_electrical_service_limits(building, 0)
    finally:
        env_3p.close()


# ---------------------------------------------------------------------------
# #511: Four small physics edge cases
# ---------------------------------------------------------------------------

def test_issue_511_ev_soc_carryover_applies_standby_loss_at_shared_boundary(tmp_path):
    """With ev.battery.loss_coefficient > 0, shared-boundary carryover must match a single continuous run."""
    dataset = _copy_minute_env(tmp_path, 'carry_511')
    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    ev_batt = schema['electric_vehicles_def']['Electric_Vehicle_1']['battery']['attributes']
    ev_batt['initial_soc'] = 0.80
    ev_batt['loss_coefficient'] = 0.05  # 5% per hour standby loss (~1.27% per 900 s step)
    # Keep EV_1 connected across rows 0..6 so it bridges the shared boundary at row 3.
    charger_df = pd.read_csv(dataset / 'charger_1_1.csv')
    charger_df['electric_vehicle_charger_state'] = 1
    charger_df['electric_vehicle_id'] = 'Electric_Vehicle_1'
    charger_df['electric_vehicle_departure_time'] = np.arange(len(charger_df), 0, -1)
    charger_df['electric_vehicle_required_soc_departure'] = 0.9
    charger_df['electric_vehicle_estimated_soc_arrival'] = -0.1
    charger_df.loc[0, 'electric_vehicle_estimated_soc_arrival'] = 0.80
    charger_df.to_csv(dataset / 'charger_1_1.csv', index=False)
    schema_path = dataset / 'schema.json'
    schema_path.write_text(json.dumps(schema), encoding='utf-8')

    # Single continuous run over rows 0..6
    env_full = CityLearnEnv(str(schema_path), central_agent=True, simulation_start_time_step=0,
                            simulation_end_time_step=6, episode_time_steps=7, random_seed=0)
    try:
        env_full.reset(seed=0)
        zero = [[0.0] * env_full.action_space[0].shape[0]]
        for _ in range(3):
            env_full.step(zero)
        # SOC at start of row 3 (after 3 standby-loss steps: 0->1, 1->2, 2->3)
        expected_soc_at_row_3 = float(env_full.electric_vehicles[0].battery.soc[3])
    finally:
        env_full.close()

    # Two shared episodes: (0, 3) and (3, 6)
    env_split = CityLearnEnv(
        str(schema_path),
        central_agent=True,
        simulation_start_time_step=0,
        simulation_end_time_step=6,
        episode_time_steps=[(0, 3), (3, 6)],
        episode_split_boundary='shared',
        ev_soc_carryover=True,
        random_seed=0,
    )
    try:
        env_split.reset(seed=0)
        zero = [[0.0] * env_split.action_space[0].shape[0]]
        while not env_split.terminated:
            env_split.step(zero)
        env_split.reset(seed=0)
        carried_soc_at_row_3 = float(env_split.electric_vehicles[0].battery.soc[0])
        assert carried_soc_at_row_3 == pytest.approx(expected_soc_at_row_3, abs=1e-6)
    finally:
        env_split.close()


def test_issue_511_charger_applied_ac_energy_converges_and_clamps_on_steep_discharge_curve():
    """On a steep decreasing discharge efficiency curve, _applied_ac_energy must converge and
    never exceed max_discharging_power * dt_h.
    """
    tracker = EpisodeTracker(0, 3)
    tracker.next_episode(4, False, False, 0)
    empty_sim = ChargerSimulation(
        electric_vehicle_charger_state=np.full(4, 3),
        electric_vehicle_id=np.full(4, ''),
        electric_vehicle_departure_time=np.full(4, -1),
        electric_vehicle_required_soc_departure=np.full(4, -0.1),
        electric_vehicle_estimated_arrival_time=np.full(4, -1),
        electric_vehicle_estimated_soc_arrival=np.full(4, -0.1),
    )
    # Steep decreasing discharge curve accepted by validate_curve: eff drops from 0.99 to 0.25 near rated power.
    steep_curve = [[0.0, 0.99], [0.4, 0.98], [0.5, 0.25], [1.0, 0.25]]
    charger = Charger(
        charger_simulation=empty_sim,
        charger_id='c1',
        max_charging_power=10.0,
        max_discharging_power=10.0,
        discharge_efficiency_curve=steep_curve,
        seconds_per_time_step=3600,
        episode_tracker=tracker,
    )
    charger.reset()
    # Commanded at full discharge (-10 kWh AC at eff=0.25 -> -40 kWh DC), battery limits DC to -15 kWh.
    eff_cmd, cmd_ac, cmd_dc = charger._battery_command(-10.0, charging=False)
    assert cmd_ac == pytest.approx(-10.0)
    battery_dc = -15.0
    eff, ac = charger._applied_ac_energy(battery_dc, cmd_dc, charging=False, efficiency=eff_cmd)
    # Must satisfy AC power bound |ac| <= 10.0 kWh AND exact AC/DC efficiency identity ac == battery_dc * eff!
    assert -10.0 - 1e-9 <= ac <= 0.0
    norm_p = abs(ac) / 10.0
    assert eff == pytest.approx(float(charger.get_efficiency(norm_p, False)), abs=1e-9)
    assert ac == pytest.approx(battery_dc * eff, abs=1e-9)


def test_issue_511_time_step_ratio_propagation_and_washing_machine_start_cycle():
    """Building.time_step_ratio.setter must propagate to chargers, deferrables and escalators;
    legacy WashingMachine.start_cycle must divide by time_step_ratio and guard the terminal step.
    """
    n = 4
    tracker = EpisodeTracker(0, n - 1)
    tracker.next_episode(n, False, False, 0)

    empty_sim = ChargerSimulation(
        electric_vehicle_charger_state=np.full(n, 3),
        electric_vehicle_id=np.full(n, ''),
        electric_vehicle_departure_time=np.full(n, -1),
        electric_vehicle_required_soc_departure=np.full(n, -0.1),
        electric_vehicle_estimated_arrival_time=np.full(n, -1),
        electric_vehicle_estimated_soc_arrival=np.full(n, -0.1),
    )
    charger = Charger(charger_simulation=empty_sim, charger_id='c1', max_charging_power=7.0, episode_tracker=tracker)
    wm_sim = WashingMachineSimulation(
        day_type=np.ones(n),
        hour=np.arange(1, n + 1),
        wm_start_time_step=np.array([0, 0, 0, 0]),
        wm_end_time_step=np.array([3, 3, 3, 3]),
        load_profile=[np.array([1.0, 0.5]), np.array([1.0, 0.5]), np.array([1.0, 0.5]), np.array([1.0])],
    )
    wm = WashingMachine(washing_machine_simulation=wm_sim, name='wm1', episode_tracker=tracker)
    esc_sim = EscalatorSimulation.from_dataframe(pd.DataFrame({
        'time_step': np.arange(n),
        'passengers_from_trains_15min': np.zeros(n),
        'background_pedestrians_15min': np.zeros(n),
        'passengers_expected_15min': np.zeros(n),
        'people_detected': np.zeros(n),
        'arriving_trains': np.zeros(n),
        'departing_trains': np.zeros(n),
        'minutes_to_next_train': np.zeros(n),
        'available': np.ones(n),
    }))
    esc = Escalator(escalator_simulation=esc_sim, name='esc1', standby_power=1.0, slow_power=2.0, normal_power=3.0, episode_tracker=tracker)
    energy_sim = EnergySimulation(
        month=np.ones(n), hour=np.arange(1, n + 1), day_type=np.ones(n),
        daylight_savings_status=np.zeros(n), indoor_dry_bulb_temperature=np.full(n, 22.0),
        average_unmet_cooling_setpoint_difference=np.zeros(n), indoor_relative_humidity=np.full(n, 50.0),
        non_shiftable_load=np.ones(n), dhw_demand=np.zeros(n), cooling_demand=np.zeros(n),
        heating_demand=np.zeros(n), solar_generation=np.zeros(n),
    )
    weather = Weather(
        outdoor_dry_bulb_temperature=np.full(n, 20.0), outdoor_relative_humidity=np.full(n, 50.0),
        diffuse_solar_irradiance=np.zeros(n), direct_solar_irradiance=np.zeros(n),
        outdoor_dry_bulb_temperature_predicted_1=np.full(n, 20.0),
        outdoor_dry_bulb_temperature_predicted_2=np.full(n, 20.0),
        outdoor_dry_bulb_temperature_predicted_3=np.full(n, 20.0),
        outdoor_relative_humidity_predicted_1=np.full(n, 50.0),
        outdoor_relative_humidity_predicted_2=np.full(n, 50.0),
        outdoor_relative_humidity_predicted_3=np.full(n, 50.0),
        diffuse_solar_irradiance_predicted_1=np.zeros(n),
        diffuse_solar_irradiance_predicted_2=np.zeros(n),
        diffuse_solar_irradiance_predicted_3=np.zeros(n),
        direct_solar_irradiance_predicted_1=np.zeros(n),
        direct_solar_irradiance_predicted_2=np.zeros(n),
        direct_solar_irradiance_predicted_3=np.zeros(n),
    )
    building = Building(
        energy_simulation=energy_sim,
        weather=weather,
        observation_metadata={'hour': True, 'net_electricity_consumption': True},
        action_metadata={},
        episode_tracker=tracker,
        name='B1',
        electric_vehicle_chargers=[charger],
        washing_machines=[wm],
        escalators=[esc],
        seconds_per_time_step=900,
    )
    building.time_step_ratio = 0.25
    assert charger.time_step_ratio == pytest.approx(0.25)
    assert wm.time_step_ratio == pytest.approx(0.25)
    assert esc.time_step_ratio == pytest.approx(0.25)

    # WashingMachine.start_cycle with time_step_ratio=0.25 must read back the exact profile energy.
    wm.reset()
    wm.start_cycle(1.0)
    assert float(wm.electricity_consumption[0]) == pytest.approx(1.0, abs=1e-6)
    assert float(wm.electricity_consumption[1]) == pytest.approx(0.5, abs=1e-6)

    # Terminal step guard: must not write to step n-1 (terminal index).
    wm.reset()
    wm.next_time_step()  # t=1
    wm.next_time_step()  # t=2
    wm.next_time_step()  # t=3 (terminal step == n-1)
    wm.start_cycle(1.0)
    assert float(wm.electricity_consumption[3]) == 0.0
    assert not wm.initiated


def test_issue_511_lstm_controlled_demand_high_limit_and_zero_range_guard():
    """LSTMDynamicsBuilding._controlled_demand_observation_high_limit must return dataset-resolution kWh
    (not multiplied by time_step_ratio), and _update_dynamics_input must guard max_ == min_.
    """
    n = 6
    tracker = EpisodeTracker(0, n - 1)
    tracker.next_episode(n, False, False, 0)
    energy_sim = EnergySimulation(
        month=np.ones(n), hour=np.arange(1, n + 1), day_type=np.ones(n),
        daylight_savings_status=np.zeros(n), indoor_dry_bulb_temperature=np.full(n, 22.0),
        average_unmet_cooling_setpoint_difference=np.zeros(n), indoor_relative_humidity=np.full(n, 50.0),
        non_shiftable_load=np.ones(n), dhw_demand=np.zeros(n), cooling_demand=np.full(n, 1.0),
        heating_demand=np.zeros(n), solar_generation=np.zeros(n), hvac_mode=np.ones(n),
    )
    weather = Weather(
        outdoor_dry_bulb_temperature=np.full(n, 30.0), outdoor_relative_humidity=np.full(n, 50.0),
        diffuse_solar_irradiance=np.zeros(n), direct_solar_irradiance=np.zeros(n),
        outdoor_dry_bulb_temperature_predicted_1=np.full(n, 30.0),
        outdoor_dry_bulb_temperature_predicted_2=np.full(n, 30.0),
        outdoor_dry_bulb_temperature_predicted_3=np.full(n, 30.0),
        outdoor_relative_humidity_predicted_1=np.full(n, 50.0),
        outdoor_relative_humidity_predicted_2=np.full(n, 50.0),
        outdoor_relative_humidity_predicted_3=np.full(n, 50.0),
        diffuse_solar_irradiance_predicted_1=np.zeros(n),
        diffuse_solar_irradiance_predicted_2=np.zeros(n),
        diffuse_solar_irradiance_predicted_3=np.zeros(n),
        direct_solar_irradiance_predicted_1=np.zeros(n),
        direct_solar_irradiance_predicted_2=np.zeros(n),
        direct_solar_irradiance_predicted_3=np.zeros(n),
    )
    cooling_hp = HeatPump(
        nominal_power=4.0, efficiency=0.2825, target_cooling_temperature=10.0,
        target_heating_temperature=45.0, episode_tracker=tracker, seconds_per_time_step=900,
        time_step_ratio=0.25,
    )
    # Lightweight fake dynamics with constant feature (min == max) to test zero-range guard without weights file.
    fake_dynamics = SimpleNamespace(
        lookback=2,
        input_observation_names=['indoor_dry_bulb_temperature', 'cooling_demand'],
        input_normalization_minimum=[20.0, 5.0],
        input_normalization_maximum=[30.0, 5.0],  # zero range for cooling_demand!
        _model_input=[[None, None, None], [None, None, None]],
        reset=lambda: None,
    )
    building = LSTMDynamicsBuilding(
        energy_simulation=energy_sim,
        weather=weather,
        observation_metadata={
            'cooling_demand': True,
            'indoor_dry_bulb_temperature': True,
            'net_electricity_consumption': True,
        },
        action_metadata={'cooling_device': True},
        episode_tracker=tracker,
        name='LSTM_B1',
        cooling_device=cooling_hp,
        dynamics=fake_dynamics,
        seconds_per_time_step=900,
        time_step_ratio=0.25,
    )
    # Dataset step is 3600 s (900 / 0.25), so nominal output in dataset-resolution kWh is 4.0 * 1.0 * COP (~16 kWh).
    data = building._get_observation_space_limits_data()
    high = building._controlled_demand_observation_high_limit('cooling_demand', data)
    expected = 4.0 * 1.0 * float(cooling_hp.get_cop(30.0, heating=False))
    assert high == pytest.approx(expected, rel=1e-5)

    # _update_dynamics_input must not raise ZeroDivisionError when max_ == min_.
    building.reset()
    building._update_dynamics_input()
    assert np.isfinite(fake_dynamics._model_input[1][-1])
    assert fake_dynamics._model_input[1][-1] == 0.0


def test_issue_510_electrical_service_with_thermal_charging_and_export_limit(tmp_path):
    """Thermal storage charging is part of base power before allocation, so valid export-limited steps
    with simultaneous DHW charging and battery discharge must pass both PhysicsInvariantService and
    IndependentBalanceAudit, while an artificial limit breach must fail IndependentBalanceAudit too.
    """
    dataset = _copy_minute_env(tmp_path, 'es_thermal_510')
    frame = pd.read_csv(dataset / 'Building_1.csv')
    frame['solar_generation'] = 1000.0  # 1000 W/kW * 10 kW PV = 10 kW (2.5 kWh per 900 s)
    frame['non_shiftable_load'] = 0.25  # 1 kW load at 900 s
    frame['dhw_demand'] = 0.0
    frame.to_csv(dataset / 'Building_1.csv', index=False)

    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    schema['physics_invariant_checks'] = True
    schema['actions']['dhw_storage'] = {'active': True}
    schema['actions']['electrical_storage'] = {'active': True}
    bcfg = schema['buildings']['Building_1']
    bcfg['pv'] = {
        'type': 'citylearn.energy_model.PV',
        'autosize': False,
        'attributes': {'nominal_power': 10.0},
    }
    bcfg['dhw_device'] = {
        'type': 'citylearn.energy_model.ElectricHeater',
        'autosize': False,
        'attributes': {'nominal_power': 4.0, 'efficiency': 1.0},
    }
    bcfg['dhw_storage'] = {
        'type': 'citylearn.energy_model.StorageTank',
        'autosize': False,
        'attributes': {'capacity': 20.0, 'efficiency': 1.0, 'loss_coefficient': 0.0, 'initial_soc': 0.0},
    }
    bcfg['electrical_storage'] = {
        'type': 'citylearn.energy_model.Battery',
        'autosize': False,
        'attributes': {
            'capacity': 20.0,
            'nominal_power': 6.0,
            'efficiency': 1.0,
            'loss_coefficient': 0.0,
            'initial_soc': 0.8,
            'depth_of_discharge': 1.0,
        },
    }
    bcfg['electrical_service'] = {
        'mode': 'single_phase',
        'limits': {'total': {'import_kw': 10.0, 'export_kw': 8.0}},
    }
    schema_path = dataset / 'schema.json'
    schema_path.write_text(json.dumps(schema), encoding='utf-8')

    env = CityLearnEnv(str(schema_path), central_agent=True, episode_time_steps=4, random_seed=0,
                       physics_invariant_checks=True)
    try:
        env.reset(seed=0)
        names = env.action_names[0]
        action = [0.0] * len(names)
        action[names.index('dhw_storage')] = 1.0         # charges 4 kW
        action[names.index('electrical_storage')] = -1.0  # discharges up to export_kw = 8 kW
        with IndependentBalanceAudit(env) as audit:
            env.step([action])
            b = env.buildings[0]
            assert float(b.net_electricity_consumption[0]) / 0.25 == pytest.approx(-8.0, abs=1e-4)
            # Artificial export limit breach must also be caught by IndependentBalanceAudit.
            b._Building__net_electricity_consumption[0] = -12.0 * 0.25
            with pytest.raises(BalanceAuditError, match='electrical service'):
                audit._check_electrical_service_limits(b, 0)
    finally:
        env.close()


def test_issue_510_large_thermal_tank_discharge_to_empty_passes_balance_audit(tmp_path):
    """Large thermal tank discharging to empty must not false-fail IndependentBalanceAudit from float32 cancellation."""
    dataset = _copy_minute_env(tmp_path, 'large_tank_510')
    frame = pd.read_csv(dataset / 'Building_1.csv')
    frame['dhw_demand'] = 6000.0  # exceeds 5000 kWh tank capacity
    frame.to_csv(dataset / 'Building_1.csv', index=False)

    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    schema['physics_invariant_checks'] = True
    schema['actions']['dhw_storage'] = {'active': True}
    bcfg = schema['buildings']['Building_1']
    bcfg['dhw_device'] = {
        'type': 'citylearn.energy_model.ElectricHeater',
        'autosize': False,
        'attributes': {'nominal_power': 10000.0, 'efficiency': 1.0},
    }
    bcfg['dhw_storage'] = {
        'type': 'citylearn.energy_model.StorageTank',
        'autosize': False,
        'attributes': {'capacity': 5000.0, 'efficiency': 0.81, 'loss_coefficient': 0.0, 'initial_soc': 0.9999},
    }
    schema_path = dataset / 'schema.json'
    schema_path.write_text(json.dumps(schema), encoding='utf-8')

    env = CityLearnEnv(str(schema_path), central_agent=True, episode_time_steps=5, random_seed=0,
                       physics_invariant_checks=True)
    try:
        env.reset(seed=0)
        names = env.action_names[0]
        action = [0.0] * len(names)
        action[names.index('dhw_storage')] = -1.0
        with IndependentBalanceAudit(env):
            for _ in range(4):
                env.step([action])
        assert float(env.buildings[0].dhw_storage.soc[3]) == pytest.approx(0.0, abs=1e-6)
    finally:
        env.close()


def test_issue_509_dynamics_building_max_input_power_does_not_throttle_discharge_limit():
    """On a DynamicsBuilding, storage.max_input_power must only bound charge_limit, not discharge_limit."""
    tracker = EpisodeTracker(0, 3)
    tracker.next_episode(4, False, False, 0)
    n = 4
    energy_sim = EnergySimulation(
        month=np.full(n, 7), hour=np.arange(n), day_type=np.full(n, 1),
        daylight_savings_status=np.zeros(n), indoor_dry_bulb_temperature=np.full(n, 24.0),
        average_unmet_cooling_setpoint_difference=np.zeros(n),
        indoor_relative_humidity=np.full(n, 50.0), non_shiftable_load=np.full(n, 1.0),
        dhw_demand=np.zeros(n), cooling_demand=np.zeros(n), heating_demand=np.zeros(n),
        solar_generation=np.zeros(n),
    )
    weather = Weather(
        outdoor_dry_bulb_temperature=np.full(n, 30.0), outdoor_relative_humidity=np.full(n, 50.0),
        diffuse_solar_irradiance=np.zeros(n), direct_solar_irradiance=np.zeros(n),
        outdoor_dry_bulb_temperature_predicted_1=np.full(n, 30.0),
        outdoor_dry_bulb_temperature_predicted_2=np.full(n, 30.0),
        outdoor_dry_bulb_temperature_predicted_3=np.full(n, 30.0),
        outdoor_relative_humidity_predicted_1=np.full(n, 50.0),
        outdoor_relative_humidity_predicted_2=np.full(n, 50.0),
        outdoor_relative_humidity_predicted_3=np.full(n, 50.0),
        diffuse_solar_irradiance_predicted_1=np.zeros(n),
        diffuse_solar_irradiance_predicted_2=np.zeros(n),
        diffuse_solar_irradiance_predicted_3=np.zeros(n),
        direct_solar_irradiance_predicted_1=np.zeros(n),
        direct_solar_irradiance_predicted_2=np.zeros(n),
        direct_solar_irradiance_predicted_3=np.zeros(n),
    )
    cooling_hp = HeatPump(
        nominal_power=4.0, efficiency=0.2825, target_cooling_temperature=10.0,
        target_heating_temperature=45.0, episode_tracker=tracker, seconds_per_time_step=3600,
    )
    tank = StorageTank(
        capacity=20.0, efficiency=1.0, loss_coefficient=0.0,
        max_input_power=2.0, max_output_power=10.0, episode_tracker=tracker,
    )
    fake_dynamics = SimpleNamespace(
        lookback=2, input_observation_names=[], input_normalization_minimum=[],
        input_normalization_maximum=[], _model_input=[], reset=lambda: None,
    )
    building = LSTMDynamicsBuilding(
        energy_simulation=energy_sim, weather=weather,
        observation_metadata={'net_electricity_consumption': True},
        action_metadata={'cooling_device': True, 'cooling_storage': True},
        episode_tracker=tracker, name='Dyn_509',
        cooling_device=cooling_hp, cooling_storage=tank,
        dynamics=fake_dynamics, ignore_dynamics=False, seconds_per_time_step=3600,
    )
    idx = building.active_actions.index('cooling_storage')
    assert float(building.action_space.high[idx]) == pytest.approx(2.0 / 20.0, abs=1e-6)
    assert float(building.action_space.low[idx]) == pytest.approx(-10.0 / 20.0, abs=1e-6)
