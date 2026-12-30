# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Regression tests for deferrable appliances (#505) and escalators (#506) during outages and service limits."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from citylearn.base import EpisodeTracker
from citylearn.citylearn import CityLearnEnv
from citylearn.data import DeferrableApplianceSimulation
from citylearn.energy_model import DeferrableAppliance, Escalator
from citylearn.internal.balance_audit import IndependentBalanceAudit

MINUTE_DATASET = Path(__file__).resolve().parent / 'data' / 'minute_ev_demo'


def _step_actions(env: CityLearnEnv, **named_actions: float):
    names = env.action_names[0]
    action = np.zeros(len(names), dtype='float32')
    for name, value in named_actions.items():
        action[names.index(name)] = value
    env.step([action.tolist()])


def _build_env(
    tmp_path: Path,
    *,
    steps: int = 6,
    outage_steps: tuple[int, ...] = (),
    non_shiftable_load=0.0,
    solar_generation=0.0,
    battery_initial_soc: float = 0.0,
    battery_nominal_power: float = 5.0,
    battery_capacity: float = 5.0,
    vehicle_to_building: bool = False,
    with_dhw_storage: bool = False,
    electrical_service: dict | None = None,
    cycles: list[dict] | None = None,
    profiles: list[dict] | None = None,
    escalator_attrs: dict | None = None,
    escalator_passengers: float = 12.0,
    escalator_type: str = 'citylearn.energy_model.Escalator',
    leave_and_rejoin: tuple[int, int] | None = None,
) -> CityLearnEnv:
    dataset = tmp_path / 'case'
    shutil.copytree(MINUTE_DATASET, dataset)

    frame = pd.read_csv(dataset / 'Building_1.csv')
    n = len(frame)
    outage = np.zeros(n, dtype=int)
    for idx in outage_steps:
        if 0 <= idx < n:
            outage[idx] = 1
    frame['power_outage'] = outage
    frame['cooling_demand'] = 0.0
    frame['heating_demand'] = 0.0
    frame['dhw_demand'] = 0.0
    if isinstance(non_shiftable_load, (int, float)):
        frame['non_shiftable_load'] = float(non_shiftable_load)
    else:
        frame['non_shiftable_load'] = 0.0
        frame.loc[: len(non_shiftable_load) - 1, 'non_shiftable_load'] = list(non_shiftable_load)
    if isinstance(solar_generation, (int, float)):
        frame['solar_generation'] = float(solar_generation)
    else:
        frame['solar_generation'] = 0.0
        frame.loc[: len(solar_generation) - 1, 'solar_generation'] = list(solar_generation)
    frame.to_csv(dataset / 'Building_1.csv', index=False)

    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    schema['physics_invariant_checks'] = True
    building = schema['buildings']['Building_1']
    building['power_outage'] = {
        'simulate_power_outage': True,
        'vehicle_to_building': bool(vehicle_to_building),
    }
    building['electrical_storage']['attributes']['initial_soc'] = float(battery_initial_soc)
    building['electrical_storage']['attributes']['nominal_power'] = float(battery_nominal_power)
    building['electrical_storage']['attributes']['capacity'] = float(battery_capacity)
    building['pv'] = {
        'type': 'citylearn.energy_model.PV',
        'autosize': False,
        'attributes': {'generation_mode': 'absolute', 'nominal_power': 50.0},
    }

    if with_dhw_storage:
        schema['actions']['dhw_storage'] = {'active': True}
        building['dhw_device'] = {
            'type': 'citylearn.energy_model.ElectricHeater',
            'autosize': False,
            'attributes': {'nominal_power': 30.0, 'efficiency': 1.0},
        }
        building['dhw_storage'] = {
            'type': 'citylearn.energy_model.StorageTank',
            'autosize': False,
            'attributes': {'capacity': 20.0, 'loss_coefficient': 0.0},
        }

    if electrical_service is not None:
        building['electrical_service'] = electrical_service

    if cycles is not None:
        assert profiles is not None
        pd.DataFrame(profiles).to_csv(dataset / 'washer_cycle_profiles.csv', index=False)
        pd.DataFrame(cycles).to_csv(dataset / 'washer_flexibility_schedule.csv', index=False)
        schema['actions']['deferrable_appliance'] = {'active': True}
        building['deferrable_appliances'] = {
            'washer_1': {
                'type': 'citylearn.energy_model.DeferrableAppliance',
                'cycle_profiles_file': 'washer_cycle_profiles.csv',
                'flexibility_schedule_file': 'washer_flexibility_schedule.csv',
            }
        }

    if escalator_attrs is not None:
        pd.DataFrame({
            'time_step': range(n),
            'passengers_from_trains_15min': [float(escalator_passengers)] * n,
            'background_pedestrians_15min': [0.0] * n,
            'passengers_expected_15min': [float(escalator_passengers)] * n,
            'people_detected': [1.0] * n,
            'arriving_trains': [1.0] * n,
            'departing_trains': [0.0] * n,
            'minutes_to_next_train': [5.0] * n,
            'available': [1.0] * n,
        }).to_csv(dataset / 'escalator.csv', index=False)
        schema['actions']['escalator'] = {'active': True}
        building['escalators'] = {
            'esc_1': {
                'type': escalator_type,
                'simulation': 'escalator.csv',
                'attributes': dict(escalator_attrs),
            }
        }

    topology = {}
    if leave_and_rejoin is not None:
        # A second building stays in the community while the first one is away.
        schema['buildings']['Building_2'] = {**building, 'chargers': {}, 'escalators': {}}
        schema['topology_events'] = [
            {'id': operation, 'time_step': time_step, 'operation': operation, 'target_member_id': 'Building_1'}
            for operation, time_step in zip(('remove_member', 'add_member'), leave_and_rejoin)
        ]
        topology = {'interface': 'entity', 'topology_mode': 'dynamic'}

    env = CityLearnEnv(
        schema,
        central_agent=True,
        episode_time_steps=steps,
        random_seed=0,
        offline=True,
        render_mode='none',
        export_kpis_on_episode_end=False,
        **topology,
    )
    env.reset(seed=0)
    return env


def _profile_row(profile_id: str, values: list[float]) -> dict:
    return {
        'profile_id': profile_id,
        'duration_steps': len(values),
        'total_energy_kwh': round(sum(values), 12),
        'load_profile': json.dumps(values),
    }


def _cycle_row(cycle_id: str, profile_id: str, earliest: int, latest: int, duration: int) -> dict:
    return {
        'cycle_id': cycle_id,
        'profile_id': profile_id,
        'earliest_start_time_step': earliest,
        'latest_start_time_step': latest,
        'deadline_time_step': latest + duration - 1,
        'priority': 1.0,
        'must_run': True,
    }


# ---------------------------------------------------------------------------------------------------------------------
# #505 (a): Suspended running deferrable load must not be diverted by charging devices during outages
# ---------------------------------------------------------------------------------------------------------------------

def test_outage_suspended_deferrable_not_diverted_by_charging_dhw_or_ev(tmp_path):
    """#505(a): battery backup reserved for a running deferrable cycle must not be stolen by charging DHW or EV."""
    env = _build_env(
        tmp_path,
        steps=5,
        outage_steps=(1,),
        non_shiftable_load=0.2,
        solar_generation=0.0,
        battery_initial_soc=0.8,
        with_dhw_storage=True,
        profiles=[_profile_row('p1', [0.3, 0.4])],
        cycles=[_cycle_row('c1', 'p1', 0, 0, 2)],
    )
    try:
        building = env.buildings[0]
        appliance = building.deferrable_appliances[0]
        charger = building.electric_vehicle_chargers[0]

        with IndependentBalanceAudit(env):
            # Step 0 (normal grid): start c1 (0.3 kWh at step 0, 0.4 kWh booked at step 1).
            _step_actions(env, deferrable_appliance_washer_1=1.0)
            assert float(appliance.electricity_consumption[0]) == pytest.approx(0.3, abs=1e-6)

            # Step 1 (outage): battery discharges to cover non-shiftable (0.2) + running c1 (0.4),
            # while DHW storage and EV both request full charging (+1.0).
            _step_actions(
                env,
                electrical_storage=-1.0,
                dhw_storage=1.0,
                electric_vehicle_storage_charger_1_1=1.0,
            )

            # Running cycle must receive its full 0.4 kWh and NOT be interrupted; charging devices take 0.
            assert float(appliance.electricity_consumption[1]) == pytest.approx(0.4, abs=1e-5)
            assert float(building.dhw_storage.energy_balance[1]) == pytest.approx(0.0, abs=1e-5)
            assert float(charger.electricity_consumption[1]) == pytest.approx(0.0, abs=1e-5)
            assert float(building.electrical_storage.electricity_consumption[1]) == pytest.approx(-0.6, abs=1e-5)

            summary = appliance.service_summary()
            assert summary['completed_cycles'] == 1.0
            assert summary['missed_cycles'] == 0.0
            (row,) = [r for r in appliance.service_audit()['records'] if r['included']]
            assert (row['state'], row['reason']) == ('completed', 'profile_delivered')
    finally:
        env.close()


def test_outage_suspended_deferrable_not_diverted_by_charging_bess_with_v2b(tmp_path):
    """#505(a): V2B backup reserved for a running deferrable cycle must not be stolen by charging BESS or DHW."""
    env = _build_env(
        tmp_path,
        steps=5,
        outage_steps=(1,),
        non_shiftable_load=0.2,
        solar_generation=0.0,
        battery_initial_soc=0.0,
        vehicle_to_building=True,
        with_dhw_storage=True,
        profiles=[_profile_row('p1', [0.3, 0.4])],
        cycles=[_cycle_row('c1', 'p1', 0, 0, 2)],
    )
    try:
        building = env.buildings[0]
        appliance = building.deferrable_appliances[0]
        charger = building.electric_vehicle_chargers[0]

        with IndependentBalanceAudit(env):
            _step_actions(env, deferrable_appliance_washer_1=1.0)
            assert float(appliance.electricity_consumption[0]) == pytest.approx(0.3, abs=1e-6)

            # Step 1 (outage): V2B discharges to cover non-shiftable (0.2) + running c1 (0.4),
            # while stationary battery and DHW tank both request charging (+1.0).
            _step_actions(
                env,
                electric_vehicle_storage_charger_1_1=-1.0,
                electrical_storage=1.0,
                dhw_storage=1.0,
            )

            assert float(appliance.electricity_consumption[1]) == pytest.approx(0.4, abs=1e-5)
            assert float(building.electrical_storage.electricity_consumption[1]) == pytest.approx(0.0, abs=1e-5)
            assert float(building.dhw_storage.energy_balance[1]) == pytest.approx(0.0, abs=1e-5)
            assert float(charger.electricity_consumption[1]) == pytest.approx(-0.6, abs=1e-5)

            summary = appliance.service_summary()
            assert summary['completed_cycles'] == 1.0
            assert summary['missed_cycles'] == 0.0
    finally:
        env.close()


# ---------------------------------------------------------------------------------------------------------------------
# #505 (b): ServiceLedger updated on interrupt_running_cycles()
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('outage_pv', [0.0, 0.05], ids=['zero_pv', 'partial_pv'])
def test_outage_interrupted_cycle_resolves_immediately_in_service_audit(tmp_path, outage_pv):
    """#505(b): interrupting C1 during an outage resolves C1 as missed immediately (not running) with zero residuals."""
    env = _build_env(
        tmp_path,
        steps=6,
        outage_steps=(1,),
        non_shiftable_load=0.0,
        solar_generation=[0.0, outage_pv, 0.0, 0.0, 0.0, 0.0],
        battery_initial_soc=0.0,
        profiles=[_profile_row('long', [0.1, 0.2, 0.2, 0.2])],
        cycles=[_cycle_row('c1', 'long', 0, 0, 4)],
    )
    try:
        building = env.buildings[0]
        appliance = building.deferrable_appliances[0]

        with IndependentBalanceAudit(env):
            # Step 0: start c1 (original span: steps 0..3).
            _step_actions(env, deferrable_appliance_washer_1=1.0)
            assert float(appliance.electricity_consumption[0]) == pytest.approx(0.1, abs=1e-6)

            # Step 1: outage with 0.0 or 0.05 kWh PV (< 0.2 kWh needed) interrupts c1.
            _step_actions(env)
            assert float(appliance.electricity_consumption[1]) == pytest.approx(outage_pv, abs=1e-6)

            # Before c1's original end step (step 3), c1 must ALREADY be resolved as missed, not running.
            mid_audit = env.get_deferrable_service_audit()
            (row,) = mid_audit['records']
            assert (row['state'], row['reason']) == ('missed', 'profile_energy_shortfall')
            assert row['served_energy_kwh'] == pytest.approx(0.1 + outage_pv, abs=1e-6)
            assert row['final_unserved_energy_kwh'] == pytest.approx(0.7 - (0.1 + outage_pv), abs=1e-6)
            assert row['outstanding_energy_kwh'] == pytest.approx(0.0, abs=1e-6)
            assert 'c1' not in appliance._service_ledger.active
            assert mid_audit['district']['physical_balance_residual_kwh'] == pytest.approx(0.0, abs=1e-6)
            assert mid_audit['district']['service_balance_residual_kwh'] == pytest.approx(0.0, abs=1e-6)
    finally:
        env.close()


def test_interrupt_running_cycles_does_not_steal_later_cycle_consumption():
    """#505(b): a later cycle starting before start(C1) + duration(C1) must not have its energy split with dead C1."""
    tracker = EpisodeTracker(0, 7)
    tracker.next_episode(8, False, False, 0)
    # Build a schedule directly so C2 can start at step 2 while C1's original end would have been step 3.
    sim = DeferrableApplianceSimulation.__new__(DeferrableApplianceSimulation)
    sim.cycle_profiles = {
        'long': {'profile_id': 'long', 'duration_steps': 4, 'total_energy_kwh': 0.7, 'load_profile': np.array([0.1, 0.2, 0.2, 0.2], dtype='float32')},
        'short': {'profile_id': 'short', 'duration_steps': 2, 'total_energy_kwh': 0.6, 'load_profile': np.array([0.3, 0.3], dtype='float32')},
    }
    sim.flexibility_schedule = [
        {'cycle_id': 'c1', 'profile_id': 'long', 'earliest_start_time_step': 0, 'latest_start_time_step': 0,
         'deadline_time_step': 3, 'duration_steps': 4, 'total_energy_kwh': 0.7,
         'load_profile': np.array([0.1, 0.2, 0.2, 0.2], dtype='float32'), 'priority': 1.0, 'must_run': True},
        {'cycle_id': 'c2', 'profile_id': 'short', 'earliest_start_time_step': 2, 'latest_start_time_step': 2,
         'deadline_time_step': 3, 'duration_steps': 2, 'total_energy_kwh': 0.6,
         'load_profile': np.array([0.3, 0.3], dtype='float32'), 'priority': 1.0, 'must_run': True},
    ]
    appliance = DeferrableAppliance(
        deferrable_appliance_simulation=sim,
        name='washer_1',
        episode_tracker=tracker,
        seconds_per_time_step=900,
    )
    appliance.reset()

    # Step 0: start c1 and record step 0.
    appliance.start_cycle(1.0)
    appliance.record_service_interval()

    # Step 1: interrupt c1 with 0.05 kWh partial delivery and record step 1.
    appliance.next_time_step()
    appliance.set_electricity_consumption(0.05, time_step=1)
    assert appliance.interrupt_running_cycles() == 1
    appliance.record_service_interval()

    # Step 2 (< start(c1) + duration(c1) == 4): start c2 and run to completion.
    appliance.next_time_step()
    appliance.start_cycle(1.0)
    appliance.record_service_interval()

    appliance.next_time_step()
    appliance.start_cycle(0.0)
    appliance.record_service_interval()

    records = {r['cycle_id']: r for r in appliance.service_audit()['records']}
    assert (records['c1']['state'], records['c1']['reason']) == ('missed', 'profile_energy_shortfall')
    assert records['c1']['served_energy_kwh'] == pytest.approx(0.15, abs=1e-6)
    assert (records['c2']['state'], records['c2']['reason']) == ('completed', 'profile_delivered')
    assert records['c2']['served_energy_kwh'] == pytest.approx(0.6, abs=1e-6)


# ---------------------------------------------------------------------------------------------------------------------
# #505 (c): Start feasibility during outages (battery & V2B backup) and under electrical-service limits
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('source', ['battery', 'v2b'])
def test_outage_new_deferrable_start_allowed_with_backup_discharge(tmp_path, source):
    """#505(c): stationary battery or V2B backup discharge can supply a new deferrable start during an outage."""
    env = _build_env(
        tmp_path,
        steps=5,
        outage_steps=(0,),
        non_shiftable_load=0.2,
        solar_generation=0.0,
        battery_initial_soc=0.8 if source == 'battery' else 0.0,
        vehicle_to_building=(source == 'v2b'),
        profiles=[_profile_row('p1', [0.3, 0.3])],
        cycles=[_cycle_row('c1', 'p1', 0, 0, 2)],
    )
    try:
        building = env.buildings[0]
        appliance = building.deferrable_appliances[0]

        with IndependentBalanceAudit(env):
            if source == 'battery':
                _step_actions(env, electrical_storage=-1.0, deferrable_appliance_washer_1=1.0)
                assert float(building.electrical_storage.electricity_consumption[0]) == pytest.approx(-0.5, abs=1e-5)
            else:
                _step_actions(env, electric_vehicle_storage_charger_1_1=-1.0, deferrable_appliance_washer_1=1.0)
                assert float(building.electric_vehicle_chargers[0].electricity_consumption[0]) == pytest.approx(-0.5, abs=1e-5)

            assert float(building.non_shiftable_load_device.electricity_consumption[0]) == pytest.approx(0.2, abs=1e-5)
            assert float(appliance.electricity_consumption[0]) == pytest.approx(0.3, abs=1e-5)
            assert float(building.net_electricity_consumption[0]) == pytest.approx(0.0, abs=1e-6)

            # Finish step 1 on normal grid.
            _step_actions(env)
            assert float(appliance.electricity_consumption[1]) == pytest.approx(0.3, abs=1e-5)
            (row,) = [r for r in appliance.service_audit()['records'] if r['included']]
            assert (row['state'], row['reason']) == ('completed', 'profile_delivered')
    finally:
        env.close()


def test_outage_new_deferrable_start_rejected_when_backup_insufficient_without_wasted_discharge(tmp_path):
    """#505(c): if backup discharge cannot cover non-shiftable + profile[0], reject start without excess discharge."""
    env = _build_env(
        tmp_path,
        steps=4,
        outage_steps=(0,),
        non_shiftable_load=0.2,
        solar_generation=0.0,
        # 1.6 kW nominal power -> at most 0.4 kWh per 900 s step; 0.2 + 0.3 = 0.5 kWh does not fit.
        battery_initial_soc=0.8,
        battery_nominal_power=1.6,
        profiles=[_profile_row('p1', [0.3, 0.3])],
        cycles=[_cycle_row('c1', 'p1', 0, 0, 2)],
    )
    try:
        building = env.buildings[0]
        appliance = building.deferrable_appliances[0]

        with IndependentBalanceAudit(env):
            _step_actions(env, electrical_storage=-1.0, deferrable_appliance_washer_1=1.0)

            assert float(appliance.electricity_consumption[0]) == pytest.approx(0.0, abs=1e-6)
            assert float(building.non_shiftable_load_device.electricity_consumption[0]) == pytest.approx(0.2, abs=1e-5)
            assert float(building.electrical_storage.electricity_consumption[0]) == pytest.approx(-0.2, abs=1e-5)
            assert bool(appliance.action_feedback_start_blocked[0]) is True
            assert bool(appliance.action_feedback_clip_reason_outage[0]) is True
    finally:
        env.close()


def test_electrical_service_deferrable_feasibility_sees_settled_base_loads_and_frees_ev_headroom(tmp_path):
    """#505(c): under electrical-service limits, deferrable start feasibility runs after _BASE_LOAD_ACTION_KEYS."""
    env = _build_env(
        tmp_path,
        steps=4,
        non_shiftable_load=0.0,
        solar_generation=0.0,
        with_dhw_storage=True,
        electrical_service={
            'mode': 'single_phase',
            'limits': {'total': {'import_kw': 6.0, 'export_kw': 10.0}},
            'observations': {'headroom': True, 'violation': True},
        },
        # 0.5 kWh over 900 s = 2.0 kW.
        profiles=[_profile_row('p1', [0.5, 0.5])],
        cycles=[_cycle_row('c1', 'p1', 1, 1, 2)],
    )
    try:
        building = env.buildings[0]
        appliance = building.deferrable_appliances[0]
        charger = building.electric_vehicle_chargers[0]

        with IndependentBalanceAudit(env):
            # Step 0: idle (move to step 1 where base loads are zero before _BASE_LOAD_ACTION_KEYS run).
            _step_actions(env)

            # Step 1: dhw_storage = 0.25 -> 0.25 * 20 kWh * 0.25 h = 1.25 kWh = 5.0 kW.
            # Import limit is 6.0 kW -> remaining headroom is 1.0 kW.
            # Washer wants 2.0 kW (exceeds 1.0 kW -> must be blocked BEFORE EV allocation).
            # EV wants 7.2 kW -> must receive the full 1.0 kW headroom (0.25 kWh), not 0!
            _step_actions(
                env,
                dhw_storage=0.25,
                deferrable_appliance_washer_1=1.0,
                electric_vehicle_storage_charger_1_1=1.0,
            )

            assert float(building.dhw_device.electricity_consumption[1]) == pytest.approx(1.25, abs=1e-5)
            assert float(appliance.electricity_consumption[1]) == pytest.approx(0.0, abs=1e-6)
            assert float(charger.electricity_consumption[1]) == pytest.approx(0.25, abs=1e-5)
            assert float(building.net_electricity_consumption[1]) / 0.25 == pytest.approx(6.0, abs=1e-4)
            assert bool(appliance.action_feedback_start_blocked[1]) is True
            assert bool(appliance.action_feedback_clip_reason_building_headroom[1]) is True
            assert bool(appliance.action_feedback_clip_reason_outage[1]) is False
    finally:
        env.close()


def test_electrical_service_deferrable_feasibility_includes_prospective_escalator_power(tmp_path):
    """#505(c): under electrical-service limits, deferrable start feasibility includes prospective escalator power."""
    env = _build_env(
        tmp_path,
        steps=4,
        non_shiftable_load=0.0,
        solar_generation=0.0,
        electrical_service={
            'mode': 'single_phase',
            'limits': {'total': {'import_kw': 6.0, 'export_kw': 10.0}},
            'observations': {'headroom': True, 'violation': True},
        },
        # Washer needs 2.0 kW (0.5 kWh / 0.25 h); escalator normal power is 5.0 kW -> 7.0 kW > 6.0 kW.
        profiles=[_profile_row('p1', [0.5, 0.5])],
        cycles=[_cycle_row('c1', 'p1', 0, 0, 2)],
        escalator_attrs={'standby_power': 0.5, 'slow_power': 2.0, 'normal_power': 5.0},
    )
    try:
        building = env.buildings[0]
        appliance = building.deferrable_appliances[0]
        escalator = building.escalators[0]

        with IndependentBalanceAudit(env):
            _step_actions(env, escalator_esc_1=1.0, deferrable_appliance_washer_1=1.0)

            assert float(escalator.electricity_consumption[0]) / 0.25 == pytest.approx(5.0, abs=1e-5)
            assert float(appliance.electricity_consumption[0]) == pytest.approx(0.0, abs=1e-6)
            assert float(building.net_electricity_consumption[0]) / 0.25 == pytest.approx(5.0, abs=1e-5)
            assert bool(appliance.action_feedback_start_blocked[0]) is True
            assert bool(appliance.action_feedback_clip_reason_building_headroom[0]) is True
            assert bool(appliance.action_feedback_clip_reason_outage[0]) is False
    finally:
        env.close()


# ---------------------------------------------------------------------------------------------------------------------
# #506: Escalator during power outages
# ---------------------------------------------------------------------------------------------------------------------

def test_escalator_outage_bypasses_minimum_state_steps_clips_standby_and_records_unserved(tmp_path):
    """#506: escalator with standby_power > 0 and minimum_state_steps > 1 respects islanded supply during outages."""
    env = _build_env(
        tmp_path,
        steps=5,
        outage_steps=(1, 2, 3),
        non_shiftable_load=0.0,
        # Step 1: 0.0 PV (blackout while held in STATE_NORMAL by minimum_state_steps=4).
        # Step 2: 0.0 PV (blackout while in STATE_STANDBY with standby_power=0.5 kW -> 0.125 kWh).
        # Step 3: 0.05 kWh PV (< 0.125 kWh standby energy -> clip to 0.05 kWh).
        solar_generation=[0.0, 0.0, 0.0, 0.05, 0.0],
        battery_initial_soc=0.0,
        escalator_attrs={
            'standby_power': 0.5,
            'slow_power': 2.0,
            'normal_power': 4.0,
            'minimum_state_steps': 4,
            'service_threshold_passengers': 0.5,
        },
        escalator_passengers=12.0,
    )
    try:
        building = env.buildings[0]
        escalator = building.escalators[0]

        with IndependentBalanceAudit(env):
            # Step 0 (normal grid): command STATE_NORMAL (4.0 kW = 1.0 kWh).
            _step_actions(env, escalator_esc_1=1.0)
            assert escalator.state == Escalator.STATE_NORMAL
            assert float(escalator.electricity_consumption[0]) == pytest.approx(1.0, abs=1e-6)
            assert bool(escalator.service_met[0]) is True
            assert float(escalator.unserved_passengers[0]) == pytest.approx(0.0)

            # Step 1 (outage, 0 PV, elapsed=1 < minimum_state_steps=4):
            # must bypass minimum_state_steps, drop to STATE_STANDBY, draw 0 kWh and record unserved passengers.
            _step_actions(env, escalator_esc_1=1.0)
            assert escalator.state == Escalator.STATE_STANDBY
            assert float(escalator.electricity_consumption[1]) == pytest.approx(0.0, abs=1e-6)
            assert float(building.escalators_electricity_consumption[1]) == pytest.approx(0.0, abs=1e-6)
            assert float(building.net_electricity_consumption[1]) == pytest.approx(0.0, abs=1e-6)
            assert bool(escalator.service_met[1]) is False
            assert float(escalator.unserved_passengers[1]) == pytest.approx(12.0)

            # Step 2 (outage, 0 PV, already in STATE_STANDBY): must clip standby_power to 0 kWh.
            _step_actions(env, escalator_esc_1=1.0)
            assert escalator.state == Escalator.STATE_STANDBY
            assert float(escalator.electricity_consumption[2]) == pytest.approx(0.0, abs=1e-6)
            assert bool(escalator.service_met[2]) is False
            assert float(escalator.unserved_passengers[2]) == pytest.approx(12.0)

            # Step 3 (outage, 0.05 kWh PV < 0.125 kWh standby energy): clip to 0.05 kWh, still unserved.
            _step_actions(env, escalator_esc_1=1.0)
            assert escalator.state == Escalator.STATE_STANDBY
            assert float(escalator.electricity_consumption[3]) == pytest.approx(0.05, abs=1e-6)
            assert float(building.net_electricity_consumption[3]) == pytest.approx(0.0, abs=1e-6)
            assert bool(escalator.service_met[3]) is False
            assert float(escalator.unserved_passengers[3]) == pytest.approx(12.0)
    finally:
        env.close()


def test_escalator_outage_sustains_minimum_state_steps_when_islanded_pv_sufficient(tmp_path):
    """#506: when islanded PV covers the held state, minimum_state_steps stays respected and energy balances."""
    env = _build_env(
        tmp_path,
        steps=4,
        outage_steps=(1,),
        non_shiftable_load=0.0,
        solar_generation=[0.0, 1.5, 0.0, 0.0],
        battery_initial_soc=0.0,
        escalator_attrs={
            'standby_power': 0.5,
            'slow_power': 2.0,
            'normal_power': 4.0,
            'minimum_state_steps': 3,
            'service_threshold_passengers': 0.5,
        },
        escalator_passengers=12.0,
    )
    try:
        building = env.buildings[0]
        escalator = building.escalators[0]

        with IndependentBalanceAudit(env):
            _step_actions(env, escalator_esc_1=1.0)
            assert escalator.state == Escalator.STATE_NORMAL

            # Step 1 (outage, 1.5 kWh PV >= 1.0 kWh normal energy): minimum_state_steps holds STATE_NORMAL.
            _step_actions(env, escalator_esc_1=0.0)
            assert escalator.state == Escalator.STATE_NORMAL
            assert float(escalator.electricity_consumption[1]) == pytest.approx(1.0, abs=1e-6)
            assert bool(escalator.service_met[1]) is True
            assert float(escalator.unserved_passengers[1]) == pytest.approx(0.0)
            assert float(building.pv_curtailment[1]) == pytest.approx(0.5, abs=1e-6)
    finally:
        env.close()


def test_fast_path_matches_general_path_under_electrical_service_with_escalator_and_deferrable(tmp_path):
    """#505(c): non-outage fast path and general dispatch path match bit-for-bit with electrical service + escalator."""
    kwargs = dict(
        steps=4,
        non_shiftable_load=0.1,
        solar_generation=0.0,
        with_dhw_storage=True,
        electrical_service={
            'mode': 'single_phase',
            'limits': {'total': {'import_kw': 6.0, 'export_kw': 10.0}},
            'observations': {'headroom': True, 'violation': True},
        },
        profiles=[_profile_row('p1', [0.5, 0.5])],
        cycles=[_cycle_row('c1', 'p1', 0, 1, 2)],
        escalator_attrs={'standby_power': 0.5, 'slow_power': 2.0, 'normal_power': 5.0},
    )
    env_fast = _build_env(tmp_path / 'fast', **kwargs)
    env_gen = _build_env(tmp_path / 'general', **kwargs)
    try:
        # Force env_gen onto _apply_actions_general by setting an instance hook attribute.
        ops_gen = env_gen.buildings[0]._ops_service
        ops_gen._outage_supply_order = ops_gen._outage_supply_order

        # Step 0: escalator at normal (5 kW) blocks washer (2 kW) under 6 kW limit; EV takes remaining headroom.
        step0 = dict(escalator_esc_1=1.0, deferrable_appliance_washer_1=1.0, electric_vehicle_storage_charger_1_1=1.0)
        _step_actions(env_fast, **step0)
        _step_actions(env_gen, **step0)

        # Step 1: escalator at standby (0.5 kW) allows washer (2 kW) and EV shares remaining headroom.
        step1 = dict(escalator_esc_1=0.0, deferrable_appliance_washer_1=1.0, electric_vehicle_storage_charger_1_1=1.0)
        _step_actions(env_fast, **step1)
        _step_actions(env_gen, **step1)

        bf, bg = env_fast.buildings[0], env_gen.buildings[0]
        np.testing.assert_array_equal(bf.net_electricity_consumption, bg.net_electricity_consumption)
        np.testing.assert_array_equal(
            bf.deferrable_appliances[0].electricity_consumption,
            bg.deferrable_appliances[0].electricity_consumption,
        )
        np.testing.assert_array_equal(
            bf.escalators[0].electricity_consumption,
            bg.escalators[0].electricity_consumption,
        )
        np.testing.assert_array_equal(
            bf.electric_vehicle_chargers[0].electricity_consumption,
            bg.electric_vehicle_chargers[0].electricity_consumption,
        )
        np.testing.assert_array_equal(
            bf.deferrable_appliances[0].action_feedback_start_blocked,
            bg.deferrable_appliances[0].action_feedback_start_blocked,
        )
        np.testing.assert_array_equal(
            bf.deferrable_appliances[0].action_feedback_clip_reason_building_headroom,
            bg.deferrable_appliances[0].action_feedback_clip_reason_building_headroom,
        )
        np.testing.assert_array_equal(
            bf.deferrable_appliances[0].action_feedback_clip_reason_outage,
            bg.deferrable_appliances[0].action_feedback_clip_reason_outage,
        )
    finally:
        env_fast.close()
        env_gen.close()


def test_outage_prospective_start_respects_non_flat_battery_efficiency_curve(tmp_path):
    """#505(c): non-flat battery efficiency curve must not cause unconsumed discharge at clamped outage power."""
    env = _build_env(
        tmp_path,
        steps=4,
        outage_steps=(0,),
        non_shiftable_load=0.0,
        solar_generation=0.0,
        battery_initial_soc=0.28,
        battery_nominal_power=4.0,
        battery_capacity=5.0,
        profiles=[_profile_row('p1', [0.361, 0.361])],
        cycles=[_cycle_row('c1', 'p1', 0, 1, 2)],
    )
    try:
        building = env.buildings[0]
        building.electrical_storage.depth_of_discharge = 0.8
        building.electrical_storage.power_efficiency_curve = [[0.0, 0.70], [0.5, 0.85], [1.0, 0.95]]
        with IndependentBalanceAudit(env):
            _step_actions(env, electrical_storage=-1.0, deferrable_appliance_washer_1=1.0)
            # Clamped discharge cannot cover 0.361 kWh under the lower partial-load efficiency,
            # so neither the washer starts nor does the battery emit unconsumed discharge.
            assert float(building.deferrable_appliances[0].electricity_consumption[0]) == pytest.approx(0.0, abs=1e-6)
            assert float(building.electrical_storage.electricity_consumption[0]) == pytest.approx(0.0, abs=1e-6)
    finally:
        env.close()


def _step_escalator(env: CityLearnEnv, action: float) -> dict:
    """Send `action` to the escalator while its building is a member. Return the info of the step."""

    tables = {name: np.zeros(space.shape, dtype='float32') for name, space in env.action_space['tables'].items()}
    features = env.entity_specs['actions']['building']['features']
    if 'escalator_esc_1' in features:
        tables['building'][:, features.index('escalator_esc_1')] = action
    return env.step({'tables': tables})[-1]


class _EscalatorWithOtherArrays(Escalator):
    """A user class with a read-only array, one that grows with each action and two that a reset removes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weights = np.ones(8)
        self.weights.flags.writeable = False

    def reset(self):
        super().reset()
        self.actions = np.zeros(0)
        self.forecast = self.electricity_consumption_forecast = None

    def set_state(self, action_value, **kwargs):
        super().set_state(action_value, **kwargs)
        self.actions = np.append(self.actions, action_value)
        self.forecast = self.electricity_consumption_forecast = np.zeros(8)


@pytest.mark.parametrize('leave_and_rejoin, member_steps, escalator_class', [
    ((2, 5), 4, Escalator), ((2, 2), 7, Escalator), ((2, 5), 4, _EscalatorWithOtherArrays),
])
def test_escalator_kpis_keep_the_steps_before_a_member_rejoins(
    tmp_path, leave_and_rejoin, member_steps, escalator_class,
):
    """A rejoin resets the member. The escalator KPIs then counted only the steps after it."""

    env = _build_env(
        tmp_path,
        steps=8,
        escalator_attrs={'standby_power': 0.0, 'slow_power': 2.0, 'normal_power': 6.0},
        escalator_passengers=10.0,
        escalator_type=f'{escalator_class.__module__}.{escalator_class.__name__}',
        leave_and_rejoin=leave_and_rejoin,
    )
    try:
        # The building is a member in the steps 0 and 1 and from its rejoin to step 6. The escalator stands still in
        # step 1.
        for action in (1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0):
            _step_escalator(env, action)
        assert env.terminated

        escalator = next(building for building in env.buildings if building.name == 'Building_1').escalators[0]
        assert type(escalator) is escalator_class
        for history in (escalator.state_history, escalator.requested_state_history):
            assert history[:2].tolist() == [Escalator.STATE_NORMAL, Escalator.STATE_STANDBY]
        assert escalator.service_required[:2].tolist() == [True, True]
        assert escalator.service_met[:2].tolist() == [True, False]

        kpis = env.evaluate_v2(include_business_as_usual=False)
        values = kpis[kpis['name'] == 'Building_1'].set_index('cost_function')['value']
        running_steps = member_steps - 1
        # 6 kW for a quarter of an hour in each step in which the escalator runs.
        assert values['building_escalator_energy_electricity_consumption_total_kwh'] == pytest.approx(
            1.5 * running_steps
        )
        assert values['building_escalator_service_served_passengers_total_count'] == pytest.approx(
            10.0 * running_steps
        )
        assert values['building_escalator_service_unserved_passengers_total_count'] == pytest.approx(10.0)
        assert values['building_escalator_service_service_level_ratio'] == pytest.approx(running_steps / member_steps)
        assert values['building_escalator_operation_state_changes_count'] == pytest.approx(3.0)
    finally:
        env.close()


def test_escalator_observations_show_the_step_before_only_to_a_member_that_was_there(tmp_path):
    env = _build_env(
        tmp_path,
        steps=8,
        escalator_attrs={'standby_power': 0.0, 'slow_power': 2.0, 'normal_power': 6.0},
        leave_and_rejoin=(6, 7),
    )
    try:
        _step_escalator(env, 1.0)
        # A controller of the user can also ask for the demand of a later row.
        for time_step in (None, 2):
            assert env.buildings[0].escalators[0].observations(time_step=time_step)['power_kw'] == 6.0

        for _ in range(6):
            _step_escalator(env, 1.0)
        assert env.terminated

        # The member was away in the last step.
        escalator = next(building for building in env.buildings if building.name == 'Building_1').escalators[0]
        observations = escalator.observations(time_step=env.time_step)
        assert observations['power_kw'] == observations['service_met'] == 0.0
        assert observations['unserved_passengers_15min'] == pytest.approx(12.0)

        # The rejoin has no effect on the next episode.
        env.reset(seed=0)
        _step_escalator(env, 1.0)
        assert env.buildings[0].escalators[0].observations()['power_kw'] == 6.0
    finally:
        env.close()


def test_escalator_observations_show_the_step_before_to_a_member_that_rejoins_at_once(tmp_path):
    env = _build_env(
        tmp_path,
        steps=8,
        escalator_attrs={'standby_power': 0.0, 'slow_power': 2.0, 'normal_power': 6.0},
        leave_and_rejoin=(2, 2),
    )
    try:
        for _ in range(2):
            _step_escalator(env, 1.0)

        escalator = next(building for building in env.buildings if building.name == 'Building_1').escalators[0]
        observations = escalator.observations()
        assert observations['power_kw'] == 6.0
        assert observations['service_met'] == 1.0
    finally:
        env.close()


@pytest.mark.parametrize('leave_and_rejoin, expected', [
    # The escalator runs slowly since step 0, so its minimum duration of three steps ends before step 3.
    ((6, 7), [['outage'], ['outage'], ['outage']]),
    # The rejoin in step 3 resets the escalator. It starts to run slowly in this step, which holds it afterwards.
    ((3, 3), [['outage'], [], []]),
])
def test_action_feedback_names_an_outage_that_allows_only_the_slow_state(tmp_path, leave_and_rejoin, expected):
    env = _build_env(
        tmp_path,
        steps=8,
        outage_steps=(2, 3, 4, 5, 6),
        # 0.75 kWh in 15 minutes are 3 kW.
        solar_generation=0.75,
        escalator_attrs={'standby_power': 0.0, 'slow_power': 2.0, 'normal_power': 6.0, 'minimum_state_steps': 3},
        leave_and_rejoin=leave_and_rejoin,
    )
    try:
        entries = [
            entry
            for action in (0.5, 0.5, 0.5, 1.0, 1.0, 1.0)
            for entry in _step_escalator(env, action)['entity_action_execution']['entries']
            if entry['action_name'] == 'escalator_esc_1'
        ]
        assert [entry['applied_value'] for entry in entries] == [0.5]*6
        assert [entry['limitation_reasons'] for entry in entries[3:]] == expected
    finally:
        env.close()


@pytest.mark.parametrize('knows_the_start_of_its_state', [True, False])
def test_action_feedback_names_an_outage_after_a_member_rejoins(tmp_path, monkeypatch, knows_the_start_of_its_state):
    """A rejoin clears the minimum duration of the state, so the outage alone keeps the escalator in standby."""

    if not knows_the_start_of_its_state:
        # An escalator class of the user that was written for an earlier release.
        monkeypatch.delattr(Escalator, 'state_start_time_step', raising=False)

    env = _build_env(
        tmp_path,
        steps=8,
        outage_steps=(5, 6),
        escalator_attrs={'standby_power': 0.0, 'slow_power': 2.0, 'normal_power': 6.0, 'minimum_state_steps': 6},
        leave_and_rejoin=(2, 5),
    )
    try:
        reasons = [
            entry['limitation_reasons']
            for _ in range(7)
            for entry in _step_escalator(env, 1.0)['entity_action_execution']['entries']
            if entry['action_name'] == 'escalator_esc_1'
        ]
        assert reasons == [[], [], ['outage'], ['outage']]
    finally:
        env.close()
