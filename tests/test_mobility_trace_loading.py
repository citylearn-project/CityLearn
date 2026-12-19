# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from citylearn.citylearn import CityLearnEnv
from citylearn.data import ChargerSimulation
from citylearn.internal.loading import CityLearnLoadingService, MemberWindow


FIXTURE = Path(__file__).parent / 'data' / 'minute_ev_demo'
TRIP = 'electric_vehicle_trip_energy_kwh'
STATE = 'electric_vehicle_charger_state'
DEPARTURE = 'electric_vehicle_departure_time'


def _copy_schedule(path):
    shutil.copytree(FIXTURE, path)
    schema = json.loads((path / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(path)
    schedule_path = path / 'charger_1_1.csv'
    return schema, schedule_path, pd.read_csv(schedule_path)


@pytest.mark.parametrize('countdown, terminal_state', [(1, 3), (2, 1)])
def test_padded_terminal_row_has_no_trip_energy(tmp_path, countdown, terminal_state):
    schema, schedule_path, schedule = _copy_schedule(tmp_path / 'trace')
    schema['terminal_observation_padding'] = True
    schedule.loc[7, [STATE, DEPARTURE]] = [1, countdown]
    schedule[TRIP] = [np.nan] * 7 + [0.5]
    schedule.to_csv(schedule_path, index=False)

    env = CityLearnEnv(schema, simulation_end_time_step=8, episode_time_steps=9)
    try:
        env.reset()
        simulation = env.buildings[0].electric_vehicle_chargers[0].charger_simulation
        assert simulation.electric_vehicle_charger_state[-1] == terminal_state
        np.testing.assert_allclose(simulation.electric_vehicle_trip_energy_kwh[-2:], [0.5, np.nan])
    finally:
        env.close()


def test_padding_a_sliced_integer_trip_column_preserves_missing_terminal_value(tmp_path):
    _, schedule_path, schedule = _copy_schedule(tmp_path / 'trace')
    schedule = schedule.iloc[:1].copy()
    schedule[DEPARTURE] = 1
    schedule[TRIP] = 2
    schedule.to_csv(schedule_path, index=False)
    loader = CityLearnLoadingService(None)
    schema = {'simulation_start_time_step': 0, 'simulation_end_time_step': 1, 'terminal_observation_padding': True}

    padded = loader._read_simulation_dataframe(schema, schedule_path, charger_source=True)

    assert padded[STATE].tolist() == [1, 3]
    np.testing.assert_allclose(padded[TRIP], [2, np.nan])


def test_early_ending_dynamic_charger_keeps_only_recorded_trip_energy(tmp_path):
    schema, schedule_path, schedule = _copy_schedule(tmp_path / 'trace')
    schema.update(interface='entity', topology_mode='dynamic', topology_events=[{
        'event_id': 'remove_charger',
        'time_step': 4,
        'operation': 'remove_asset',
        'target_member_id': 'Building_1',
        'target_asset_type': 'charger',
        'target_asset_id': 'charger_1_1',
    }])
    schedule = schedule.iloc[:4].copy()
    schedule[TRIP] = [2.0, np.nan, np.nan, np.nan]
    schedule.loc[2:, STATE] = 3
    schedule.to_csv(schedule_path, index=False)

    env = CityLearnEnv(schema)
    try:
        env.reset()
        simulation = env.buildings[0].electric_vehicle_chargers[0].charger_simulation
        np.testing.assert_allclose(simulation.electric_vehicle_trip_energy_kwh, [2.0, *([np.nan] * 7)])
    finally:
        env.close()


def test_dynamic_member_window_preserves_trip_column_and_source_start(tmp_path):
    schema, schedule_path, schedule = _copy_schedule(tmp_path / 'trace')
    schedule = schedule.iloc[:3].copy()
    schedule[TRIP] = [0.5, np.nan, np.nan]
    schedule.to_csv(schedule_path, index=False)
    loader = CityLearnLoadingService(None)
    loader._dynamic_mode = True

    aligned = loader._read_member_timeseries(
        schema, schedule_path, expected_rows=8, window=MemberWindow(3, 6),
        source_label='charger', charger_source=True,
    )
    simulation = _charger_simulation(aligned[TRIP], aligned)

    np.testing.assert_allclose(simulation.electric_vehicle_trip_energy_kwh, [np.nan] * 3 + [0.5] + [np.nan] * 4)
    assert set(simulation.trip_energy_vehicle_ids) == {'Electric_Vehicle_1'}


@pytest.mark.parametrize('missing_column', [STATE, 'electric_vehicle_id'])
def test_dynamic_alignment_cannot_make_a_trip_record_valid_by_filling_blanks(tmp_path, missing_column):
    schema, schedule_path, schedule = _copy_schedule(tmp_path / 'trace')
    schedule = schedule.iloc[:3].copy()
    schedule.loc[0, missing_column] = np.nan
    schedule[TRIP] = [0.5, np.nan, np.nan]
    schedule.to_csv(schedule_path, index=False)
    loader = CityLearnLoadingService(None)
    loader._dynamic_mode = True

    aligned = loader._read_member_timeseries(
        schema, schedule_path, expected_rows=8, window=MemberWindow(3, 6),
        source_label='charger', charger_source=True,
    )

    with pytest.raises(ValueError, match=rf'{TRIP}.*connected row with a vehicle ID.*data row 1'):
        _charger_simulation(aligned[TRIP], aligned)


@pytest.mark.parametrize('start', [0, 1])
def test_rejects_trip_energy_on_continuing_row_even_when_window_starts_there(tmp_path, start):
    schema, schedule_path, schedule = _copy_schedule(tmp_path / 'trace')
    schedule.loc[:1, DEPARTURE] = [2, 1]
    schedule[TRIP] = [np.nan, 3.0, *([np.nan] * 6)]
    schedule.to_csv(schedule_path, index=False)

    with pytest.raises(ValueError, match=rf'{TRIP}.*first connected row.*charger_1_1\.csv.*data row 2'):
        CityLearnEnv(schema, simulation_start_time_step=start, episode_time_steps=8 - start)


@pytest.mark.parametrize('values', [np.array([True, False]), pd.Series([True, None]), [False, 1.0], ['True', '']])
def test_rejects_boolean_trip_energy(values):
    with pytest.raises(ValueError, match=rf'{TRIP}.*finite number.*row 1'):
        _charger_simulation(values)


@pytest.mark.parametrize('values', [np.array([-2.0, np.nan]), ['-2.0', '  ']])
def test_accepts_signed_trip_energy_and_blank_values(values):
    simulation = _charger_simulation(values)
    np.testing.assert_allclose(simulation.electric_vehicle_trip_energy_kwh, [-2.0, np.nan])


def test_strips_whitespace_vehicle_and_session_ids_and_rejects_fractional_state():
    simulation = ChargerSimulation(
        [1, 1], ['  ev_1  ', 'ev_1'], [2, 1], [np.nan] * 2, [np.nan] * 2, [np.nan] * 2,
        electric_vehicle_trip_energy_kwh=[1.5, np.nan],
        electric_vehicle_session_id=[' s1 ', 's1'],
    )
    assert simulation.trip_energy_vehicle_ids == frozenset({'ev_1'})

    nan_label_sim = ChargerSimulation(
        [1, 1], ['ev_1', 'ev_1'], [2, 1], [np.nan] * 2, [np.nan] * 2, [np.nan] * 2,
        electric_vehicle_trip_energy_kwh=[1.5, np.nan],
        electric_vehicle_session_id=['NaN', '  '],
    )
    assert nan_label_sim.trip_energy_vehicle_ids == frozenset({'ev_1'})

    with pytest.raises(ValueError, match=rf'{TRIP}.*connected row'):
        ChargerSimulation(
            [1.5, 1], ['ev_1', 'ev_1'], [2, 1], [np.nan] * 2, [np.nan] * 2, [np.nan] * 2,
            electric_vehicle_trip_energy_kwh=[1.0, np.nan],
        )


def _charger_simulation(values, schedule=None):
    if schedule is None:
        return ChargerSimulation([1, 1], ['ev', 'ev'], [2, 1], [np.nan] * 2, [np.nan] * 2, [np.nan] * 2,
                                 electric_vehicle_trip_energy_kwh=values)

    columns = (
        STATE, 'electric_vehicle_id', DEPARTURE, 'electric_vehicle_required_soc_departure',
        'electric_vehicle_estimated_arrival_time', 'electric_vehicle_estimated_soc_arrival',
    )
    return ChargerSimulation(*(schedule[column].to_numpy() for column in columns),
                             electric_vehicle_trip_energy_kwh=values,
                             trip_energy_source=schedule.attrs['trip_energy_source'])
