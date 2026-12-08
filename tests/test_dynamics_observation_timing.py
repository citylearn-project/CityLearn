"""Indoor temperature observation timing for LSTM dynamics buildings (CityLearn #165).

The LSTM prediction for the controlled interval is written at ``time_step``; the
agent's observation is assembled after the clock advances. These tests pin that
the observation returned by ``step()`` is the latest simulated temperature (so it
responds to the HVAC action), while the simulated trajectory itself, which the
reward and KPIs read, does not depend on the placeholder held for the next step.
"""

import numpy as np
import pytest

from citylearn.citylearn import CityLearnEnv

DATASET = 'citylearn_challenge_2023_phase_2_local_evaluation'
OBSERVATION = 'indoor_dry_bulb_temperature'
STEPS = 40


def _actions(env, level):
    return [[
        level if name == 'cooling_device' else (-level if name == 'cooling_or_heating_device' else 0.0)
        for name in building.active_actions
    ] for building in env.buildings]


def _run(level, restore_dataset_placeholder=False):
    env = CityLearnEnv(DATASET, central_agent=False, random_seed=0)
    env.reset()
    observed, simulated = [], []

    for _ in range(STEPS):
        observations = env.step(_actions(env, level))[0]

        for building, values in zip(env.buildings, observations):
            if not building.simulate_dynamics or OBSERVATION not in building.active_observations:
                continue

            t = building.time_step
            series = building.energy_simulation.indoor_dry_bulb_temperature
            observed.append(values[list(building.active_observations).index(OBSERVATION)])
            simulated.append(series[t - 1])

            if restore_dataset_placeholder:
                # Pre-#165 state of the next slot: the uncontrolled dataset value.
                series[t] = building.energy_simulation.indoor_dry_bulb_temperature_without_control[t]

    trajectories = [b.energy_simulation.indoor_dry_bulb_temperature[:b.time_step].copy() for b in env.buildings]
    return np.asarray(observed), np.asarray(simulated), trajectories


def test_observation_is_latest_simulated_temperature_and_responds_to_action():
    idle_observed, idle_simulated, _ = _run(0.0)
    full_observed, full_simulated, _ = _run(1.0)

    assert idle_observed.size > 0
    np.testing.assert_allclose(idle_observed, idle_simulated, rtol=0.0, atol=1.0e-5)
    np.testing.assert_allclose(full_observed, full_simulated, rtol=0.0, atol=1.0e-5)
    # Full cooling must be visible to the agent, not only to the reward/KPIs.
    assert np.mean(full_observed) < np.mean(idle_observed) - 1.0


def test_simulated_trajectory_does_not_read_next_step_placeholder():
    _, _, held = _run(1.0)
    _, _, restored = _run(1.0, restore_dataset_placeholder=True)

    for held_series, restored_series in zip(held, restored):
        np.testing.assert_array_equal(held_series, restored_series)


class _NoInteraction:
    def predict(self, x):
        return [0]


def _quebec_temperatures(monkeypatch, steps=30):
    import citylearn.utilities as utilities

    original = utilities.FileHandler.read_pickle
    monkeypatch.setattr(
        utilities.FileHandler, 'read_pickle',
        staticmethod(lambda path, **kwargs: _NoInteraction() if str(path).endswith('.pkl') else original(path, **kwargs)),
    )
    env = CityLearnEnv('quebec_neighborhood_without_demand_response_set_points', central_agent=True, random_seed=0)
    env.reset()

    for _ in range(steps):
        env.step([[0.5] * env.action_space[0].shape[0]])

    assert all(not b.dynamics.training for b in env.buildings), 'dynamics must run in inference mode'
    return np.concatenate([b.energy_simulation.indoor_dry_bulb_temperature[:b.time_step].copy() for b in env.buildings])


def test_lstm_input_preprocessing_versions_keep_legacy_behavior_available():
    from citylearn.building import LSTMDynamicsBuilding
    from citylearn.dynamics import LSTMDynamics

    def dynamics(**kwargs):
        return LSTMDynamics(
            filepath='unused.pth', input_observation_names=['direct_solar_irradiance'],
            input_normalization_minimum=[0.0], input_normalization_maximum=[100.0],
            hidden_size=1, num_layers=1, lookback=1, **kwargs,
        )

    building = object.__new__(LSTMDynamicsBuilding)
    legacy = dynamics()
    building.dynamics = legacy
    assert legacy.input_preprocessing_version == 1
    assert building._normalize_dynamics_input('direct_solar_irradiance', -999.0, 0.0, 100.0) == pytest.approx(-9.99)

    current = dynamics(input_preprocessing_version='2')
    building.dynamics = current
    assert current.input_preprocessing_version == 2
    assert building._normalize_dynamics_input('direct_solar_irradiance', -999.0, 0.0, 100.0) == 0.0
    assert building._normalize_dynamics_input('direct_solar_irradiance', 50.0, 0.0, 100.0) == 0.5


def test_quebec_lstm_maps_missing_solar_sentinel_to_zero(monkeypatch):
    """Quebec LSTM v2 must not normalize its -999 irradiance sentinel as physical weather.

    This covers the row-4475 crash in #486. The separate 75252 underprediction at row 4394
    uses valid in-range inputs and is not fixed by this sentinel correction.
    """
    import torch

    import citylearn.utilities as utilities
    from citylearn.agents.baseline import RBCSmartPolicy

    original = utilities.FileHandler.read_pickle
    monkeypatch.setattr(
        utilities.FileHandler, 'read_pickle',
        staticmethod(lambda path, **kwargs: _NoInteraction() if str(path).endswith('.pkl') else original(path, **kwargs)),
    )

    original_thread_count = torch.get_num_threads()
    torch.set_num_threads(1)
    env = None

    try:
        env = CityLearnEnv('quebec_neighborhood_without_demand_response_set_points', central_agent=True, random_seed=0)
        observations, _ = env.reset(options={'episode_index': 2})
        agent = RBCSmartPolicy(env, hvac='dataset_demand')
        building = next(b for b in env.buildings if b.name == 'resstock-amy2018-2021-release-1-430942')
        dynamics = building.dynamics
        assert dynamics.input_preprocessing_version == 2

        direct_index = dynamics.input_observation_names.index('direct_solar_irradiance')
        diffuse_index = dynamics.input_observation_names.index('diffuse_solar_irradiance')
        start = env.episode_tracker.episode_start_time_step
        samples = {}

        for _ in range(156):
            observations, _, _, _, _ = env.step(agent.predict(observations))
            row = start + building.time_step - 1

            if row in (4455, 4475):
                time_step = building.time_step - 1
                samples[row] = {
                    'direct': float(building.weather.direct_solar_irradiance[time_step]),
                    'diffuse': float(building.weather.diffuse_solar_irradiance[time_step]),
                    'direct_input': float(dynamics._model_input[direct_index][-1]),
                    'diffuse_input': float(dynamics._model_input[diffuse_index][-1]),
                    'temperature': float(building.energy_simulation.indoor_dry_bulb_temperature[time_step]),
                    'source_temperature': float(building.energy_simulation.indoor_dry_bulb_temperature_without_control[time_step]),
                    'heating_demand': float(building.energy_simulation.heating_demand[time_step]),
                    'source_heating_demand': float(building.energy_simulation.heating_demand_without_control[time_step]),
                }

        assert set(samples) == {4455, 4475}
        valid = samples[4455]
        for name, value, index in (
            ('direct', valid['direct'], direct_index),
            ('diffuse', valid['diffuse'], diffuse_index),
        ):
            expected = (value - dynamics.input_normalization_minimum[index]) / (
                dynamics.input_normalization_maximum[index] - dynamics.input_normalization_minimum[index]
            )
            assert valid[f'{name}_input'] == pytest.approx(expected)

        missing = samples[4475]
        assert missing['direct'] == -999.0
        assert missing['diffuse'] == -999.0
        assert missing['direct_input'] == 0.0
        assert missing['diffuse_input'] == 0.0
        assert missing['heating_demand'] == pytest.approx(missing['source_heating_demand'], abs=1.0e-6)
        assert missing['temperature'] > 15.0
        assert abs(missing['temperature'] - missing['source_temperature']) < 1.0
    finally:
        if env is not None:
            env.close()
        torch.set_num_threads(original_thread_count)


def test_lstm_dynamics_with_dropout_are_deterministic(monkeypatch):
    # Quebec dynamics models are configured with dropout 0.1-0.5, which must not act during simulation.
    np.testing.assert_array_equal(_quebec_temperatures(monkeypatch), _quebec_temperatures(monkeypatch))
