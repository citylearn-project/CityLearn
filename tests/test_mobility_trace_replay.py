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


def test_replay_reads_trip_energy_in_a_sliced_simulation(tmp_path):
    path = make_schema(tmp_path / 'trace', [2.0, None, None, None, None, 3.0, None, None])
    env = CityLearnEnv(str(path), simulation_start_time_step=5, simulation_end_time_step=7, episode_time_steps=3)
    try:
        env.reset()
        ev = env.buildings[0].electric_vehicle_chargers[0].connected_electric_vehicle
        assert ev.battery.soc[0] == pytest.approx(.25)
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
