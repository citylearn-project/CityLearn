import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from citylearn.citylearn import CityLearnEnv
from citylearn.internal import ev_departure_audit
from private_access import kpi_service


FIXTURE = Path(__file__).parent / 'data' / 'minute_ev_demo'
TRIP_COLUMN = 'electric_vehicle_trip_energy_kwh'


def make_schema(directory, trips=None):
    shutil.copytree(FIXTURE, directory)
    schema_path = directory / 'schema.json'
    schema = json.loads(schema_path.read_text(encoding='utf-8'))
    ev = schema['electric_vehicles_def']['Electric_Vehicle_1']
    ev['battery']['attributes']['loss_coefficient'] = 0.0
    schema_path.write_text(json.dumps(schema), encoding='utf-8')

    csv_path = directory / 'charger_1_1.csv'
    schedule = pd.read_csv(csv_path)
    schedule['electric_vehicle_charger_state'] = [1, 1, 3, 3, 3, 1, 1, 3]
    schedule['electric_vehicle_departure_time'] = [2, 1, np.nan, np.nan, np.nan, 2, 1, np.nan]
    schedule['electric_vehicle_current_soc'] = [.4, np.nan, np.nan, np.nan, np.nan, .55, np.nan, np.nan]
    if trips is not None:
        schedule[TRIP_COLUMN] = trips
    schedule.to_csv(csv_path, index=False)
    return schema_path


@pytest.mark.parametrize('second_trip', [3.0, -2.0, 99.0, -99.0, None])
def test_replay_applies_trip_energy_to_policy_dependent_soc(tmp_path, second_trip):
    path = make_schema(tmp_path / 'trace', [2.0, None, None, None, None, second_trip, None, None])
    arrivals = []
    for charge in (0.0, 1.0):
        env = CityLearnEnv(str(path), central_agent=True, random_seed=0)
        try:
            env.reset()
            charger = env.buildings[0].electric_vehicle_chargers[0]
            ev = charger.connected_electric_vehicle
            assert ev.battery.soc[0] == pytest.approx(.3)

            actions = [[charge if name == 'electric_vehicle_storage_charger_1_1' else 0.0
                        for name in env.action_names[0]]]
            while env.time_step < 5:
                env.step(actions)

            departure = float(ev.battery.soc[1])
            np.testing.assert_allclose(ev.battery.soc[2:5], departure, atol=1e-6)
            expected = .55 if second_trip is None else np.clip(
                departure - second_trip / ev.battery.capacity,
                0.0,
                ev.battery.degraded_capacity / ev.battery.capacity,
            )
            arrivals.append(float(ev.battery.soc[5]))
            assert arrivals[-1] == pytest.approx(expected, abs=1e-6)

            service = kpi_service(env)
            simulation = charger.charger_simulation
            states = simulation.electric_vehicle_charger_state
            start, kpi_soc = service._ev_kpi_connection_boundary(charger, simulation, ev, states, 6)
            reason, audit_soc = ev_departure_audit.prerequisites(service, charger, simulation, ev, states, start, .8)
            assert start == 5
            assert reason is None
            assert kpi_soc == pytest.approx(expected, abs=1e-6)
            assert audit_soc == pytest.approx(expected, abs=1e-6)
        finally:
            env.close()

    if second_trip in (3.0, -2.0):
        assert arrivals[1] > arrivals[0]


@pytest.mark.parametrize('current, estimated, expected', [(.55, .7, .55), (None, .7, .7), (None, None, .25)])
def test_replay_initializes_independent_slices_from_recorded_soc(tmp_path, current, estimated, expected):
    path = make_schema(tmp_path / 'trace', [2.0, None, None, None, None, 3.0, None, None])
    csv_path = path.parent / 'charger_1_1.csv'
    schedule = pd.read_csv(csv_path)
    schedule.loc[5, 'electric_vehicle_current_soc'] = current
    schedule.loc[5, 'electric_vehicle_estimated_soc_arrival'] = None if estimated is None else estimated * 100
    schedule.to_csv(csv_path, index=False)
    env = CityLearnEnv(str(path), simulation_start_time_step=5, simulation_end_time_step=7, episode_time_steps=3)
    try:
        env.reset()
        ev = env.buildings[0].electric_vehicle_chargers[0].connected_electric_vehicle
        assert ev.battery.soc[0] == pytest.approx(expected)
    finally:
        env.close()


@pytest.mark.parametrize('row, value', [(3, 0.0), (0, 'bad'), (0, 'inf'), (0, '-inf')])
def test_replay_rejects_invalid_trip_energy(tmp_path, row, value):
    trips = [None] * 8
    trips[row] = value
    path = make_schema(tmp_path / 'trace', trips)
    with pytest.raises(ValueError, match=TRIP_COLUMN):
        CityLearnEnv(str(path), central_agent=True, random_seed=0)


def test_blank_trip_energy_preserves_standard_csv(tmp_path):
    original = make_schema(tmp_path / 'ordinary')
    blank = make_schema(tmp_path / 'blank', [None] * 8)

    def run(path):
        env = CityLearnEnv(str(path), central_agent=True, random_seed=0)
        try:
            observations, _ = env.reset()
            history = [(observations, None)]
            while not env.terminated:
                observations, rewards, *_ = env.step([[.5] * len(env.action_names[0])])
                history.append((observations, rewards))
            return history, env.evaluate_v2()
        finally:
            env.close()

    standard_history, standard_kpis = run(original)
    blank_history, blank_kpis = run(blank)
    for standard, with_blanks in zip(standard_history, blank_history):
        np.testing.assert_array_equal(standard[0], with_blanks[0])
        np.testing.assert_array_equal(standard[1], with_blanks[1])
    pd.testing.assert_frame_equal(standard_kpis, blank_kpis)


def _zero_action(env):
    if env.interface == 'entity':
        return {'tables': {
            key: np.zeros(space.shape, dtype='float32')
            for key, space in env.action_space['tables'].items()
            if key in {'building', 'charger', 'deferrable_appliance'}
        }}
    return [np.zeros(space.shape, dtype='float32') for space in env.action_space]


@pytest.mark.parametrize('boundary,dynamic', [('disjoint', False), ('shared', True)])
def test_carryover_accounts_for_a_trip_on_the_uncontrolled_row(tmp_path, boundary, dynamic):
    path = make_schema(tmp_path / 'trace', [2.0, None, None, None, None, 3.0, None, None])
    if dynamic:
        schema = json.loads(path.read_text(encoding='utf-8'))
        schema['topology_events'] = [{
            'id': 'remove_storage', 'time_step': 5, 'operation': 'remove_asset',
            'target_member_id': 'Building_1', 'target_asset_type': 'electrical_storage',
            'target_asset_id': 'electrical_storage',
        }]
        path.write_text(json.dumps(schema), encoding='utf-8')
    next_start = 5 if boundary == 'shared' else 6
    env = CityLearnEnv(
        str(path), ev_soc_carryover=True, episode_split_boundary=boundary,
        episode_time_steps=[(0, 5), (next_start, 7)],
        interface='entity' if dynamic else 'flat', topology_mode='dynamic' if dynamic else 'static',
    )
    try:
        env.reset(options={'episode_index': 0})
        while not env.terminated:
            env.step(_zero_action(env))
        if dynamic:
            assert env._topology_service.topology_version == 1
        env.reset(options={'episode_index': 1})
        assert env._ev_soc_carryover_context['carried_in']
        ev = env.electric_vehicles[0]
        assert ev.battery.soc[0] == pytest.approx(.15)
    finally:
        env.close()


def test_episode_windowed_bau_preserves_trip_fleet_drift_eligibility(tmp_path):
    path = make_schema(tmp_path / 'trace', [None, None, None, None, None, 3.0, None, None])
    csv_path = path.parent / 'charger_1_1.csv'
    schedule = pd.read_csv(csv_path)
    schedule.loc[:4, 'electric_vehicle_charger_state'] = 3
    schedule.to_csv(csv_path, index=False)

    env = CityLearnEnv(str(path), episode_time_steps=[(0, 4), (4, 7)])
    try:
        env.reset(options={'episode_index': 0})
        while not env.terminated:
            env.step(_zero_action(env))
        reference = env._business_as_usual_baseline_service.run().env
        assert reference.episode_tracker.simulation_end_time_step == 4
        np.testing.assert_array_equal(env.electric_vehicles[0].battery.soc, reference.electric_vehicles[0].battery.soc)
    finally:
        env.close()


@pytest.mark.parametrize('countdown', [0, 1])
def test_recorded_trip_separates_one_step_session_without_session_id(tmp_path, countdown):
    path = make_schema(tmp_path / 'trace', [2.0, 3.0, None, None, None, None, None, None])
    csv_path = path.parent / 'charger_1_1.csv'
    schedule = pd.read_csv(csv_path)
    schedule.loc[:1, 'electric_vehicle_departure_time'] = countdown
    schedule.to_csv(csv_path, index=False)

    env = CityLearnEnv(str(path))
    try:
        env.reset()
        env.step(_zero_action(env))
        charger = env.buildings[0].electric_vehicle_chargers[0]
        assert charger.connected_electric_vehicle.battery.soc[1] == pytest.approx(.15)
        assert charger._topology_connection_soc[1] == pytest.approx(.15)
        while not env.terminated:
            env.step(_zero_action(env))
        kpis = env.evaluate_v2(include_business_as_usual=False)
        district = kpis.set_index(['name', 'cost_function'])['value']
        assert district.loc[('District', 'district_ev_events_departure_count')] == 2
    finally:
        env.close()


def test_trip_soc_honors_inventory_battery_upper_limit(tmp_path):
    path = make_schema(tmp_path / 'trace', [-99.0, None, None, None, None, None, None, None])
    schema = json.loads(path.read_text(encoding='utf-8'))
    battery = schema['electric_vehicles_def']['Electric_Vehicle_1']['battery']
    battery['type'] = 'citylearn.community_dataset.InventoryBattery'
    battery['attributes'].update(max_soc=.65, max_charge_kw=7.2, max_discharge_kw=7.2)
    path.write_text(json.dumps(schema), encoding='utf-8')

    env = CityLearnEnv(str(path))
    try:
        assert env.electric_vehicles[0].battery.soc[0] == pytest.approx(.65)
    finally:
        env.close()


def test_trip_energy_checks_preceding_vehicle_identity(tmp_path):
    path = make_schema(tmp_path / 'trace', [2.0, None, None, None, None, 3.0, None, None])
    csv_path = path.parent / 'charger_1_1.csv'
    schedule = pd.read_csv(csv_path)
    schedule.loc[4, 'electric_vehicle_id'] = 'Different_EV'
    schedule.to_csv(csv_path, index=False)

    env = CityLearnEnv(str(path))
    try:
        while env.time_step < 4:
            env.step(_zero_action(env))
        with pytest.raises(ValueError, match='Charger dataset EV mismatch'):
            env.step(_zero_action(env))
    finally:
        env.close()


def test_evaluate_v2_compares_feasibility_from_each_policy_arrival(tmp_path):
    path = make_schema(tmp_path / 'trace', [2.0, None, None, None, None, 3.0, None, None])
    csv_path = path.parent / 'charger_1_1.csv'
    schedule = pd.read_csv(csv_path)
    schedule['electric_vehicle_required_soc_departure'] = [.28, .28, np.nan, np.nan, np.nan, .43, .43, np.nan]
    schedule.to_csv(csv_path, index=False)

    env = CityLearnEnv(str(path))
    try:
        env.reset()
        while not env.terminated:
            env.step(_zero_action(env))
        frame = env.evaluate_v2()
        kpis = frame.set_index(['name', 'cost_function'])
        reference = env._business_as_usual_baseline_service.run().kpis_v2.set_index(['name', 'cost_function'])
        feasible = ('District', 'district_ev_departure_audit_target_feasible_count')
        assert kpis.loc[feasible, 'value'] == 1
        assert reference.loc[feasible, 'value'] == 2
        departure = kpis.loc[('District', 'district_ev_departure_audit_target_service_feasible_ratio')]
        assert departure['value'] == pytest.approx(1.0)
    finally:
        env.close()
