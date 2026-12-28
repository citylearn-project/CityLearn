# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from citylearn.agents.baseline import BusinessAsUsualAgent
from citylearn.citylearn import CityLearnEnv
from citylearn.power_outage import ReliabilityMetricsPowerOutage


@pytest.mark.parametrize('time_steps', [1, 11, 24, 25, 49, 50, 721, 8760])
def test_signals_for_partial_days(time_steps):
    model = ReliabilityMetricsPowerOutage(saifi=200.0, caidi=120.0, random_seed=3)
    signals = model.get_signals(time_steps, 3600.0)

    assert signals.shape == (time_steps,)
    assert set(np.unique(signals)) <= {0, 1}


def test_environment_with_stochastic_outages_and_partial_day_episode_resets():
    env = CityLearnEnv(
        'citylearn_challenge_2023_phase_2_local_evaluation', central_agent=True,
        simulation_start_time_step=0, simulation_end_time_step=48,
    )
    assert any(b.stochastic_power_outage for b in env.buildings)
    observations, _ = env.reset()
    assert len(observations) == 1


@pytest.mark.parametrize('model_name', [None, 'ReliabilityMetricsPowerOutage'])
def test_unseeded_outages_are_reproducible_and_match_native_bau(model_name):
    root = Path(__file__).resolve().parents[2] / 'data/datasets/citylearn_challenge_2023_phase_1'
    schema = json.loads((root / 'schema.json').read_text())
    schema['root_directory'] = str(root)
    for building in schema['buildings'].values():
        outage = {'simulate_power_outage': True, 'stochastic_power_outage': True}
        if model_name is not None:
            outage['stochastic_power_outage_model'] = {
                'type': f'citylearn.power_outage.{model_name}',
                'attributes': {'saifi': 365.0, 'caidi': 240.0},
            }
        building['power_outage'] = outage

    env = CityLearnEnv(
        schema, buildings=[1, 0], central_agent=True, random_seed=7,
        simulation_start_time_step=0, simulation_end_time_step=143,
        episode_time_steps=72, offline=True, physics_invariant_checks=True,
    )
    reference = None
    global_state = np.random.get_state()
    try:
        # Change the process RNG and reset the same, nonzero episode with a
        # seed different from the constructor's. The sidecar starts at index 0.
        np.random.seed(1)
        env.reset(seed=23, options={'episode_index': 1})
        initial = [b.power_outage_signal.copy() for b in env.buildings]
        np.random.seed(12)
        observations, _ = env.reset(seed=23, options={'episode_index': 1})
        for expected, building in zip(initial, env.buildings):
            np.testing.assert_array_equal(building.power_outage_signal, expected)

        agent = BusinessAsUsualAgent(env)
        while not env.terminated:
            observations, *_ = env.step(agent.predict(observations, deterministic=True))

        reference = env.run_business_as_usual_baseline().env
        for actual, baseline in zip(env.buildings, reference.buildings):
            assert actual.name == baseline.name
            assert np.any(actual.power_outage_signal)
            np.testing.assert_array_equal(actual.power_outage_signal, baseline.power_outage_signal)

        kpis = env.evaluate_v2()
        ratio = kpis.loc[kpis.cost_function == 'district_energy_grid_ratio_to_business_as_usual_import_total_ratio', 'value']
        assert ratio.item() == pytest.approx(1.0)
    finally:
        np.random.set_state(global_state)
        if reference is not None:
            reference.close()
        env.close()


def test_v2_explicit_outage_seed_is_the_root_of_each_building_and_episode_stream():
    model = ReliabilityMetricsPowerOutage(saifi=200.0, caidi=120.0, random_seed=3)
    model._set_episode_seed(23, 'Building_1', 720, 1439, random_stream_version='v2', random_stream_episode=0)
    first = model.get_signals(720, 3600.0)
    other_root = ReliabilityMetricsPowerOutage(saifi=200.0, caidi=120.0, random_seed=4)
    other_root._set_episode_seed(23, 'Building_1', 720, 1439, random_stream_version='v2', random_stream_episode=0)
    assert not np.array_equal(other_root.get_signals(720, 3600.0), first)
    # The environment seed (23) does not enter a seeded model's stream.
    model._set_episode_seed(99, 'Building_1', 720, 1439, random_stream_version='v2', random_stream_episode=0)
    np.testing.assert_array_equal(model.get_signals(720, 3600.0), first)


def _outage_starts(signal):
    return np.flatnonzero(np.diff(signal, prepend=0) == 1)


@pytest.mark.parametrize('dataset, first_time_step, start_time_steps, expected', [
    # The data start at hour 1.
    ('citylearn_challenge_2023_phase_1', 0, [16, 17, 18], {(17, 0), (18, 0), (19, 0)}),
    # The data start at hour 24.
    ('citylearn_challenge_2022_phase_1', 0, [16, 17, 18], {(17, 0), (18, 0), (19, 0)}),
    # Steps of 15 minutes, and the clock moves from 01:00 to 02:00 at time step 8068.
    ('pt_rec_4', 7950, [66], {(17, 30)}),
    # On the day of that change there is no 01:00, and the outage starts at 02:00.
    ('pt_rec_4', 7950, [4], {(2, 0), (3, 0)}),
])
def test_start_time_steps_count_from_midnight_in_every_episode(dataset, first_time_step, start_time_steps, expected):
    root = Path(__file__).resolve().parents[2] / 'data/datasets' / dataset
    schema = json.loads((root / 'schema.json').read_text())
    schema['root_directory'] = str(root)
    for building in schema['buildings'].values():
        building['power_outage'] = {
            'simulate_power_outage': True,
            'stochastic_power_outage': True,
            'stochastic_power_outage_model': {
                'type': 'citylearn.power_outage.ReliabilityMetricsPowerOutage',
                'attributes': {'saifi': 365.0, 'caidi': 120.0, 'start_time_steps': start_time_steps},
            },
        }

    env = CityLearnEnv(
        schema, central_agent=True, interface='flat', random_seed=7, offline=True, episode_time_steps=200,
        simulation_start_time_step=first_time_step, simulation_end_time_step=first_time_step + 399,
    )
    starts = set()
    try:
        for _ in range(2):
            env.reset()
            # `power_outage_signal` holds the time steps simulated so far.
            while not env.terminated:
                env.step([np.zeros(space.shape) for space in env.action_space])
            for building in env.buildings:
                data = building.energy_simulation
                minutes = np.zeros(200) if data.minutes is None else data.minutes
                for step in _outage_starts(building.power_outage_signal):
                    starts.add((int(data.hour[step]), int(minutes[step])))
    finally:
        env.close()

    assert starts == expected


def test_a_member_that_joins_and_leaves_has_the_outages_of_the_clock_of_the_episode():
    # The first row is hour 24. The member joins at row 1000 and leaves after row 1299.
    hours = (23 + np.arange(1500)) % 24 + 1
    # The loader fills the other rows with the first and the last row of the member.
    member_hours = hours[np.clip(np.arange(1500), 1000, 1299)]
    signals = []
    for hour in (hours, member_hours):
        model = ReliabilityMetricsPowerOutage(saifi=365.0, caidi=120.0, start_time_steps=[17], random_seed=3)
        model._set_episode_seed(
            23, 'Building_18', 0, 1499, random_stream_episode=0, calendar=SimpleNamespace(hour=hour),
        )
        signals.append(model.get_signals(1500, 3600.0))

    assert set(hours[_outage_starts(signals[0])]) == {18}
    np.testing.assert_array_equal(signals[1], signals[0])


def test_start_time_steps_cover_the_first_and_the_last_row_of_an_episode():
    # The 48 hours from 23:00 lie on three days.
    hours = (23 + np.arange(48)) % 24 + 1
    model = ReliabilityMetricsPowerOutage(saifi=365.0, caidi=120.0, start_time_steps=[22, 23], random_seed=4)
    model._set_episode_seed(23, 'Building_1', 0, 47, random_stream_episode=0, calendar=SimpleNamespace(hour=hours))

    assert _outage_starts(model.get_signals(48, 3600.0)).tolist() == [0, 23, 47]


@pytest.mark.parametrize('seconds_per_time_step, hour, minutes, start_time_step, expected', [
    # The clock moves from 01:30 back to 01:00. The episode ends in the repeated hour, or after it.
    (1800.0, [1, 2, 2, 2], [30, 0, 30, 0], 3, 2),
    (1800.0, [1, 2, 2, 2, 2], [30, 0, 30, 0, 30], 3, 2),
    (1800.0, [1, 2, 2, 2, 2, 3], [30, 0, 30, 0, 30, 0], 3, 2),
    # Step 14 of the day starts at 14:30, and step 16 at 16:30. A fraction is rounded down.
    (3600.0, [15, 16, 17], [30, 30, 30], 14, 0),
    (3600.0, [15, 16, 17], [30, 30, 30], 16, 2),
    (3600.0, [15, 16, 17], [30, 30, 30], 15.75, 1),
    # The two steps of a day start at 07:00 and 19:00.
    (43200.0, [8, 20, 8], [0, 0, 0], 1, 1),
])
def test_an_outage_starts_in_the_first_row_in_which_the_clock_reaches_the_start_step(
    seconds_per_time_step, hour, minutes, start_time_step, expected,
):
    model = ReliabilityMetricsPowerOutage(
        saifi=365.0, caidi=6000.0, start_time_steps=[start_time_step], random_seed=3,
    )
    model._set_episode_seed(
        23, 'Building_1', 0, len(hour) - 1, random_stream_episode=0,
        calendar=SimpleNamespace(hour=np.array(hour), minutes=np.array(minutes)),
    )

    assert _outage_starts(model.get_signals(len(hour), seconds_per_time_step)).tolist() == [expected]


@pytest.mark.parametrize('calendar', [None, SimpleNamespace(hour=np.arange(24) + 1)])
def test_start_time_steps_accept_a_signal_without_time_steps(calendar):
    model = ReliabilityMetricsPowerOutage(start_time_steps=[16])
    model._set_episode_seed(23, 'Building_1', 0, 23, random_stream_episode=0, calendar=calendar)
    assert model.get_signals(0, 3600.0).size == 0


def test_outages_without_start_time_steps_do_not_depend_on_the_clock():
    from_midnight, from_23 = (SimpleNamespace(hour=(first + np.arange(480)) % 24 + 1) for first in (0, 23))
    # Without the option, an outage can start at every step of a day that begins with the first row.
    models = [(range(24), from_midnight), (None, from_midnight), (None, from_23), (None, None)]
    signals = []
    for start_time_steps, calendar in models:
        model = ReliabilityMetricsPowerOutage(
            saifi=365.0, caidi=120.0, start_time_steps=start_time_steps, random_seed=3,
        )
        model._set_episode_seed(23, 'Building_1', 10, 489, random_stream_episode=0, calendar=calendar)
        signals.append(model.get_signals(480, 3600.0))

    assert signals[0].any()
    for signal in signals[1:]:
        np.testing.assert_array_equal(signal, signals[0])


# The member joins with the first row of the episode, or later.
@pytest.mark.parametrize('first_member_row', [0, 200])
@pytest.mark.parametrize('seconds_per_time_step, data_step, stored_step, first_row_time', [
    # Compressed time steps: one row of hourly data in each minute, from 23:00. The stored step of the data is the
    # control step if CityLearn infers it from rows that repeat their times, as they do before a member joins.
    (60.0, 3600.0, 3600.0, 23*3600.0),
    (60.0, 3600.0, 60.0, 23*3600.0),
    # Quarter-hourly and half-hourly data without a `minutes` column, from 23:15 and 23:30.
    (900.0, 900.0, 900.0, 23.25*3600.0),
    (1800.0, 1800.0, 1800.0, 23.5*3600.0),
    # Both: one row of quarter-hourly data without a `minutes` column in each hour, from 23:00.
    (3600.0, 900.0, 900.0, 23*3600.0),
    (3600.0, 900.0, 3600.0, 23*3600.0),
])
def test_start_time_steps_count_from_midnight_when_the_clock_does_not_follow_the_steps(
    seconds_per_time_step, data_step, stored_step, first_row_time, first_member_row,
):
    steps_per_day, days = int(86400/seconds_per_time_step), 20
    rows = np.maximum(np.arange(days*steps_per_day), first_member_row)
    calendar = SimpleNamespace(
        hour=(first_row_time + rows*data_step)//3600 % 24 + 1, dataset_seconds_per_time_step=stored_step,
    )
    candidates = [16*steps_per_day//24, 17*steps_per_day//24]
    model = ReliabilityMetricsPowerOutage(saifi=365.0, caidi=120.0, start_time_steps=candidates, random_seed=3)
    model._set_episode_seed(23, 'Building_1', 0, rows.size - 1, random_stream_episode=0, calendar=calendar)
    starts = _outage_starts(model.get_signals(rows.size, seconds_per_time_step))

    assert days//2 < starts.size <= days
    assert set((starts + first_row_time/seconds_per_time_step) % steps_per_day) == set(candidates)


# No clock, or one that ends before the episode does.
@pytest.mark.parametrize('calendar', [None, SimpleNamespace(hour=np.full(5, 24)), SimpleNamespace(hour=np.array([]))])
@pytest.mark.parametrize('seconds_per_time_step', [3600.0, 900.0])
@pytest.mark.parametrize('episode_start_hour', [0, 10, 17, 100])
def test_start_time_steps_count_from_the_first_time_step_of_the_data_without_a_clock(
    episode_start_hour, seconds_per_time_step, calendar,
):
    steps_per_hour = int(3600/seconds_per_time_step)
    start, time_steps = episode_start_hour*steps_per_hour, 20*24*steps_per_hour
    candidates = [hour*steps_per_hour for hour in (16, 17, 18)]
    model = ReliabilityMetricsPowerOutage(saifi=365.0, caidi=60.0, start_time_steps=candidates, random_seed=3)
    model._set_episode_seed(
        23, 'Building_1', start, start + time_steps - 1, random_stream_episode=0, calendar=calendar,
    )
    starts = _outage_starts(model.get_signals(time_steps, seconds_per_time_step))

    assert starts.size > 5
    assert set((starts + start) % (24*steps_per_hour)) <= set(candidates)
