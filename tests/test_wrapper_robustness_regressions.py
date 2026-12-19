# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Regression tests for Gymnasium wrappers under robustness, LSTMDynamicsBuilding action clamping,
RLlib config copying and flat observation cache isolation (CityLearn #516).
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import warnings

from gymnasium import Env
try:
    from gymnasium.wrappers import PassiveEnvChecker
except ImportError:
    from gymnasium.wrappers.env_checker import PassiveEnvChecker
import numpy as np
import pandas as pd
import pytest

from citylearn.citylearn import CityLearnEnv
from citylearn import wrappers
from citylearn.wrappers import (
    DiscreteObservationWrapper,
    NormalizedObservationWrapper,
    NormalizedSpaceWrapper,
    RLlibMultiAgentEnv,
    RLlibSingleAgentWrapper,
    StableBaselines3Wrapper,
    TabularQLearningWrapper,
)

DATASET_2022 = Path(__file__).resolve().parents[1] / 'data' / 'datasets' / 'citylearn_challenge_2022_phase_all'
DATASET_2023 = Path(__file__).resolve().parents[1] / 'data' / 'datasets' / 'citylearn_challenge_2023_phase_2_local_evaluation'


def _schema_with_robustness(
    tmp_path: Path,
    events: list[dict],
    *,
    dataset: Path = DATASET_2022,
    buildings: list[str] | None = None,
    observations: list[str] | None = None,
    actions: list[str] | None = None,
    missing_replacement_value: float = -9999.0,
) -> dict:
    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    schema['interface'] = 'flat'

    if buildings is not None:
        keep = set(buildings)
        for name, cfg in schema['buildings'].items():
            cfg['include'] = name in keep

    if observations is not None:
        active_obs = set(observations)
        for name in schema['observations']:
            schema['observations'][name]['active'] = name in active_obs

    if actions is not None:
        active_act = set(actions)
        for name in schema['actions']:
            schema['actions'][name]['active'] = name in active_act

    events_file = tmp_path / f'events_{len(list(tmp_path.glob("events_*.csv")))}.csv'
    pd.DataFrame(events).to_csv(events_file, index=False)
    schema['robustness'] = {
        'enabled': True,
        'events_file': str(events_file),
        'random_seed': 7,
        'missing_replacement_value': missing_replacement_value,
        'modules': {
            'observations': {'enabled': True},
            'forecasts': {'enabled': True},
            'actions': {'enabled': True},
            'assets': {'enabled': True},
        },
    }
    return schema


def _event(**overrides) -> dict:
    row = {
        'event_id': 'evt_1',
        'module': 'observation',
        'target_type': 'district',
        'target_id': '*',
        'target_feature': 'outdoor_dry_bulb_temperature',
        'start_time_step': 0,
        'end_time_step': 5,
        'mode': 'missing',
        'value': '',
        'std': '',
        'min_value': '',
        'max_value': '',
        'replacement_value': '',
        'delay_steps': '',
    }
    row.update(overrides)
    return row


def _zero_actions(env) -> list[np.ndarray]:
    return [np.zeros(space.shape, dtype=np.float32) for space in env.action_space]


# --- 1. NormalizedObservationWrapper.observation_space under robustness -------------------------------------------


@pytest.mark.parametrize('central_agent', [True, False])
@pytest.mark.parametrize(
    'event_kwargs',
    [
        {'event_id': 'obs_missing', 'mode': 'missing'},
        {'event_id': 'obs_bias_neg', 'mode': 'bias', 'value': -50.0},
        {'event_id': 'obs_bias_pos', 'mode': 'bias', 'value': 75.0},
        {'event_id': 'obs_noise', 'mode': 'noise', 'std': 15.0},
        {'event_id': 'obs_clip_high', 'mode': 'clip', 'min_value': 100.0, 'max_value': 120.0},
        {
            'event_id': 'asset_telem',
            'module': 'asset',
            'target_type': 'building',
            'target_id': 'Building_1',
            'target_feature': 'telemetry',
            'mode': 'unavailable',
        },
    ],
    ids=lambda d: d['event_id'],
)
def test_normalized_observation_wrapper_space_contains_robustness_faults(tmp_path, central_agent, event_kwargs):
    schema = _schema_with_robustness(
        tmp_path,
        [_event(**event_kwargs)],
        buildings=['Building_1', 'Building_2'],
        observations=['hour', 'day_type', 'outdoor_dry_bulb_temperature', 'non_shiftable_load'],
    )
    env = NormalizedObservationWrapper(
        CityLearnEnv(schema, central_agent=central_agent, episode_time_steps=4, random_seed=0)
    )
    try:
        obs, _ = env.reset(seed=0)
        spaces_list = env.observation_space
        for _ in range(3):
            for values, space in zip(obs, spaces_list):
                arr = np.asarray(values, dtype=np.float32)
                assert space.contains(arr), f'normalized obs outside space for {event_kwargs["event_id"]}'
            obs, _, terminated, truncated, _ = env.step(_zero_actions(env))
            if terminated or truncated:
                break
    finally:
        env.close()


def test_normalized_observation_wrapper_space_contains_corrupted_odd_periodic_feature(tmp_path):
    # `day_type` has an odd cycle length (7), so discrete cos/sin limits are strictly inside [-1, 1];
    # a non-integer bias can produce cos=-1.0 or sin=+-1.0 outside [0, 1] after normalization.
    schema = _schema_with_robustness(
        tmp_path,
        [_event(event_id='day_bias', target_feature='day_type', mode='bias', value=0.5)],
        buildings=['Building_1'],
        observations=['day_type', 'outdoor_dry_bulb_temperature'],
    )
    env = NormalizedObservationWrapper(
        CityLearnEnv(schema, central_agent=True, episode_time_steps=4, random_seed=0)
    )
    try:
        env.reset(seed=0)
        space = env.observation_space[0]
        names = env.observation_names[0]
        # Force day_type=3.5 -> cos(2*pi*3.5/7) = cos(pi) = -1.0, below nominal day_type_cos min (~ -0.901).
        raw_day_type_idx = env.unwrapped.observation_names[0].index('day_type')
        raw = [list(env.unwrapped.observations[0])]
        raw[0][raw_day_type_idx] = 3.5
        norm = np.asarray(env.observation(raw)[0], dtype=np.float32)
        cos_idx = names.index('day_type_cos')
        assert norm[cos_idx] < 0.0
        assert space.contains(norm)
    finally:
        env.close()


def test_normalized_observation_wrapper_passes_passive_env_checker_under_robustness(tmp_path):
    schema = _schema_with_robustness(
        tmp_path,
        [_event(event_id='obs_missing', mode='missing')],
        buildings=['Building_1'],
        observations=['hour', 'outdoor_dry_bulb_temperature', 'non_shiftable_load'],
    )
    env = PassiveEnvChecker(
        StableBaselines3Wrapper(
            NormalizedObservationWrapper(
                CityLearnEnv(schema, central_agent=True, episode_time_steps=4, random_seed=0)
            )
        )
    )
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            obs, _ = env.reset(seed=0)
            assert env.observation_space.contains(obs)
            for _ in range(2):
                obs, _, _, _, _ = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
                assert env.observation_space.contains(obs)
        out_of_space = [w for w in caught if 'observation space' in str(w.message).lower()]
        assert not out_of_space, [str(w.message) for w in out_of_space]
    finally:
        env.close()


# --- 2. DiscreteObservationWrapper & TabularQLearningWrapper under robustness noise -------------------------------


@pytest.mark.parametrize('central_agent', [True, False])
def test_discrete_observation_wrapper_uses_finite_bin_edges_under_robustness_noise(tmp_path, central_agent):
    schema = _schema_with_robustness(
        tmp_path,
        [_event(event_id='obs_noise', mode='noise', std=5.0)],
        buildings=['Building_1', 'Building_2'],
        observations=['hour', 'outdoor_dry_bulb_temperature'],
    )
    env = DiscreteObservationWrapper(
        CityLearnEnv(schema, central_agent=central_agent, episode_time_steps=4, random_seed=0),
        default_bin_size=5,
    )
    try:
        env.reset(seed=0)
        all_edges = env._bin_edges()
        for building_bins in all_edges:
            for edges, n in building_bins:
                assert len(edges) == n
                assert np.all(np.isfinite(edges)), f'non-finite bin edges: {edges}'

        # Confirm distinct observations along the noisy channel map to distinct bins, not one collapsed bin.
        nominal_space = env.unwrapped._get_flat_observation_space()[0]
        low_obs = [list(nominal_space.low)] * len(env.observation_space)
        mid_obs = [list(0.5 * (nominal_space.low + nominal_space.high))] * len(env.observation_space)
        high_obs = [list(nominal_space.high)] * len(env.observation_space)
        temp_idx = env.unwrapped.observation_names[0].index('outdoor_dry_bulb_temperature')

        b_low = env.observation(low_obs)[0][temp_idx]
        b_mid = env.observation(mid_obs)[0][temp_idx]
        b_high = env.observation(high_obs)[0][temp_idx]
        assert len({b_low, b_mid, b_high}) == 3
        assert b_low < b_mid < b_high

        # Extreme noisy values stay inside MultiDiscrete bounds.
        extreme_low = [[-1e6] * len(nominal_space.low)] * len(env.observation_space)
        extreme_high = [[1e6] * len(nominal_space.high)] * len(env.observation_space)
        assert env.observation_space[0].contains(np.asarray(env.observation(extreme_low)[0]))
        assert env.observation_space[0].contains(np.asarray(env.observation(extreme_high)[0]))
    finally:
        env.close()


def test_discrete_over_normalized_observation_wrapper_under_robustness_noise(tmp_path):
    schema = _schema_with_robustness(
        tmp_path,
        [_event(event_id='obs_noise', mode='noise', std=5.0)],
        buildings=['Building_1'],
        observations=['hour', 'outdoor_dry_bulb_temperature'],
    )
    normalized = NormalizedObservationWrapper(
        CityLearnEnv(schema, central_agent=True, episode_time_steps=4, random_seed=0)
    )
    wrapper = DiscreteObservationWrapper(normalized, default_bin_size=5)
    try:
        obs, _ = wrapper.reset(seed=0)
        assert wrapper.observation_space[0].contains(np.asarray(obs[0]))
        temp_idx = normalized.observation_names[0].index('outdoor_dry_bulb_temperature')
        edges, n = wrapper._bin_edges()[0][temp_idx]
        assert np.all(np.isfinite(edges))
        np.testing.assert_allclose(edges, np.linspace(0.0, 1.0, n))
        # Normalized values in [0, 1] must span distinct bins.
        row_low = [0.0] * len(normalized.observation_names[0])
        row_mid = [0.5] * len(normalized.observation_names[0])
        row_high = [1.0] * len(normalized.observation_names[0])
        assert wrapper.observation([row_low])[0][temp_idx] == 0
        assert wrapper.observation([row_mid])[0][temp_idx] == 2
        assert wrapper.observation([row_high])[0][temp_idx] == 4
    finally:
        wrapper.close()


def test_tabular_q_learning_wrapper_produces_distinct_states_under_robustness_noise(tmp_path):
    schema = _schema_with_robustness(
        tmp_path,
        [_event(event_id='obs_noise', mode='noise', std=5.0)],
        buildings=['Building_1'],
        observations=['outdoor_dry_bulb_temperature'],
        actions=['electrical_storage'],
    )
    env = TabularQLearningWrapper(
        CityLearnEnv(schema, central_agent=True, episode_time_steps=4, random_seed=0),
        default_observation_bin_size=5,
        default_action_bin_size=3,
    )
    try:
        obs, _ = env.reset(seed=0)
        assert env.observation_space[0].contains(obs[0][0])
        # Probe low/mid/high raw values through the observation wrapper stack.
        nominal = env.unwrapped._get_flat_observation_space()[0]
        cur = env
        while not isinstance(cur, wrappers.TabularQLearningObservationWrapper):
            cur = cur.env
        obs_wrapper = cur
        disc_wrapper = obs_wrapper.env
        states = {
            obs_wrapper.observation(disc_wrapper.observation([[val]]))[0][0]
            for val in (float(nominal.low[0]), 0.5 * float(nominal.low[0] + nominal.high[0]), float(nominal.high[0]))
        }
        assert len(states) == 3
    finally:
        env.close()


# --- 3. LSTMDynamicsBuilding action clamping under robustness action noise/bias -----------------------------------


@pytest.mark.parametrize(
    'event_kwargs',
    [
        {'event_id': 'cool_bias_neg', 'mode': 'bias', 'value': -0.8},
        {'event_id': 'cool_bias_pos', 'mode': 'bias', 'value': 1.5},
        {'event_id': 'cool_noise', 'mode': 'noise', 'std': 2.0},
    ],
    ids=lambda d: d['event_id'],
)
def test_lstm_dynamics_building_handles_unclipped_robustness_cooling_action_faults(tmp_path, event_kwargs):
    pytest.importorskip('torch')
    schema = _schema_with_robustness(
        tmp_path,
        [
            _event(
                module='action',
                target_type='building',
                target_id='Building_1',
                target_feature='cooling_device',
                start_time_step=0,
                end_time_step=20,
                **event_kwargs,
            )
        ],
        dataset=DATASET_2023,
        buildings=['Building_1'],
    )
    env = CityLearnEnv(
        schema,
        central_agent=True,
        simulation_start_time_step=0,
        simulation_end_time_step=18,
        random_seed=0,
    )
    try:
        env.reset(seed=0)
        building = env.buildings[0]
        building.energy_simulation.hvac_mode[:] = 1  # Ensure cooling mode is active after lookback warm-up.
        cool_idx = env.action_names[0].index('cooling_device')
        simulated_steps = 0

        for _ in range(17):
            action = np.zeros(env.action_space[0].shape, dtype=np.float32)
            action[cool_idx] = 0.2
            if building.simulate_dynamics:
                simulated_steps += 1
            _, _, terminated, truncated, _ = env.step([action])
            if terminated or truncated:
                break

        assert simulated_steps > 0, 'expected LSTM dynamics to be active after lookback warm-up'
        assert np.all(building.cooling_electricity_consumption >= -1e-9)
        assert np.all(building.cooling_demand >= -1e-9)
    finally:
        env.close()


def test_lstm_dynamics_building_direct_cooling_and_heating_demand_clamps_action():
    pytest.importorskip('torch')
    schema = json.loads((DATASET_2023 / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(DATASET_2023)
    for name, cfg in schema['buildings'].items():
        cfg['include'] = name == 'Building_1'

    env = CityLearnEnv(
        schema,
        central_agent=True,
        simulation_start_time_step=0,
        simulation_end_time_step=18,
        random_seed=0,
    )
    try:
        env.reset(seed=0)
        building = env.buildings[0]
        for _ in range(13):
            env.step(_zero_actions(env))
        assert building.simulate_dynamics

        # Direct negative and >1.0 actions on update_cooling_demand.
        building.energy_simulation.hvac_mode[building.time_step] = 1
        building.update_cooling_demand(-0.5)
        assert building.energy_simulation.cooling_demand[building.time_step] == pytest.approx(0.0)
        building.update_cooling_demand(1.0)
        demand_at_one = float(building.energy_simulation.cooling_demand[building.time_step])
        building.update_cooling_demand(2.5)
        assert building.energy_simulation.cooling_demand[building.time_step] == pytest.approx(demand_at_one)

        # Direct negative and >1.0 actions on update_heating_demand.
        building.action_metadata['cooling_device'] = False
        building.action_metadata['heating_device'] = True
        building.energy_simulation.hvac_mode[building.time_step] = 2
        building.update_heating_demand(-0.5)
        assert building.energy_simulation.heating_demand[building.time_step] == pytest.approx(0.0)
        building.update_heating_demand(1.0)
        heat_at_one = float(building.energy_simulation.heating_demand[building.time_step])
        building.update_heating_demand(2.5)
        assert building.energy_simulation.heating_demand[building.time_step] == pytest.approx(heat_at_one)
    finally:
        env.close()


# --- 4. RLlib env_kwargs copy & flat CityLearnEnv.observations cache copy -----------------------------------------


def test_rllib_single_agent_wrapper_does_not_mutate_caller_env_kwargs():
    env_kwargs = {
        'schema': str(DATASET_2022 / 'schema.json'),
        'buildings': ['Building_1'],
        'episode_time_steps': 4,
        'central_agent': False,
    }
    env_config = {'env_kwargs': env_kwargs}
    snapshot = deepcopy(env_config)

    env = RLlibSingleAgentWrapper(env_config)
    try:
        assert env.unwrapped.central_agent is True
        assert env_config == snapshot
        assert env_kwargs['central_agent'] is False
    finally:
        env.close()


def test_rllib_multi_agent_env_does_not_mutate_caller_env_kwargs(monkeypatch):
    class _StubMultiAgentEnv(Env):
        pass

    monkeypatch.setattr(wrappers, 'MultiAgentEnv', _StubMultiAgentEnv)
    env_kwargs = {
        'schema': str(DATASET_2022 / 'schema.json'),
        'buildings': ['Building_1', 'Building_2'],
        'episode_time_steps': 4,
        'central_agent': True,
    }
    env_config = {'env_kwargs': env_kwargs}
    snapshot = deepcopy(env_config)

    env = RLlibMultiAgentEnv(env_config)
    try:
        assert env.env.unwrapped.central_agent is False
        assert env_config == snapshot
        assert env_kwargs['central_agent'] is True
    finally:
        env.env.close()


@pytest.mark.parametrize('central_agent', [True, False])
def test_flat_observations_property_returns_copy_not_live_cache(central_agent):
    env = CityLearnEnv(
        str(DATASET_2022 / 'schema.json'),
        buildings=['Building_1', 'Building_2'],
        central_agent=central_agent,
        episode_time_steps=4,
        random_seed=0,
    )
    try:
        env.reset(seed=0)
        first = env.observations
        expected = [list(row) for row in first]

        # Mutate both inner row and outer list returned on the initial cache-miss call.
        first[0][0] = -777777.0
        first.append([12345.0])

        second = env.observations
        assert second == expected

        # Mutate again on a cache-hit call.
        second[0][0] = -888888.0
        second.clear()

        third = env.observations
        assert third == expected
    finally:
        env.close()


def test_flat_observations_property_with_robustness_returns_copy_without_reapplying(tmp_path):
    schema = _schema_with_robustness(
        tmp_path,
        [_event(event_id='obs_bias', mode='bias', value=10.0)],
        buildings=['Building_1'],
        observations=['outdoor_dry_bulb_temperature'],
    )
    env = CityLearnEnv(schema, central_agent=True, episode_time_steps=4, random_seed=0)
    try:
        env.reset(seed=0)
        first = env.observations
        expected = [list(row) for row in first]
        first[0][0] = -999999.0
        second = env.observations
        assert second == expected
    finally:
        env.close()


@pytest.mark.parametrize('use_fast_step', [False, True])
def test_step_reclips_robustness_perturbed_actions_to_action_space(tmp_path, monkeypatch, use_fast_step):
    from private_access import runtime_service

    schema = _schema_with_robustness(
        tmp_path,
        [
            _event(
                event_id='storage_bias_high',
                module='action',
                target_type='storage',
                target_id='Building_1',
                target_feature='electrical_storage',
                start_time_step=0,
                end_time_step=3,
                mode='bias',
                value=0.9,
            )
        ],
        buildings=['Building_1'],
        actions=['electrical_storage'],
    )
    env = CityLearnEnv(schema, central_agent=True, episode_time_steps=4, random_seed=0)
    seen = []
    orig_apply = env.buildings[0].apply_actions

    def spy_apply_actions(**kwargs):
        seen.append(dict(kwargs))
        return orig_apply(**kwargs)

    monkeypatch.setattr(env.buildings[0], 'apply_actions', spy_apply_actions)
    try:
        env.reset(seed=0)
        if use_fast_step:
            runtime_service(env).step_without_feedback([[0.8]])
        else:
            env.step([[0.8]])
        assert len(seen) == 1
        assert seen[0]['electrical_storage_action'] == pytest.approx(1.0)
    finally:
        env.close()


def test_normalized_observation_wrapper_invalidates_cache_when_building_limits_change(tmp_path):
    schema = _schema_with_robustness(
        tmp_path,
        [_event(event_id='missing_temp', mode='missing', value=0.0)],
        buildings=['Building_1'],
        observations=['outdoor_dry_bulb_temperature'],
    )
    env = CityLearnEnv(schema, central_agent=True, episode_time_steps=4, random_seed=0)
    wrapped = NormalizedObservationWrapper(env)
    try:
        obs0, _ = wrapped.reset(seed=0)
        assert wrapped.observation_space[0].contains(np.asarray(obs0[0], dtype=np.float32))
        building = env.buildings[0]
        building.observation_space_limit_delta = 0.0
        obs1, _, _, _, _ = wrapped.step(_zero_actions(env))
        assert wrapped.observation_space[0].contains(np.asarray(obs1[0], dtype=np.float32))
    finally:
        wrapped.close()


def test_discrete_over_normalized_space_wrapper_handles_infinite_noise_bounds(tmp_path):
    schema = _schema_with_robustness(
        tmp_path,
        [_event(event_id='noise_temp', mode='noise', std=2.0)],
        buildings=['Building_1'],
        observations=['outdoor_dry_bulb_temperature'],
    )
    env = CityLearnEnv(schema, central_agent=True, episode_time_steps=4, random_seed=0)
    wrapped = DiscreteObservationWrapper(NormalizedSpaceWrapper(env), default_bin_size=8)
    try:
        obs, _ = wrapped.reset(seed=0)
        assert wrapped.observation_space[0].contains(obs[0])
        for _ in range(3):
            obs, _, terminated, truncated, _ = wrapped.step(_zero_actions(env))
            assert wrapped.observation_space[0].contains(obs[0])
            if terminated or truncated:
                break
    finally:
        wrapped.close()


@pytest.mark.parametrize('interface', ['flat', 'entity'])
def test_step_reclips_robustness_perturbed_actions_multi_agent_and_entity(tmp_path, monkeypatch, interface):
    schema = _schema_with_robustness(
        tmp_path,
        [
            _event(
                event_id='storage_bias_high',
                module='action',
                target_type='storage',
                target_id='Building_1',
                target_feature='electrical_storage',
                start_time_step=0,
                end_time_step=3,
                mode='bias',
                value=0.9,
            )
        ],
        buildings=['Building_1', 'Building_2'],
        actions=['electrical_storage'],
    )
    env = CityLearnEnv(
        schema,
        central_agent=False,
        interface=interface,
        episode_time_steps=4,
        random_seed=0,
    )
    seen = []
    orig_apply = env.buildings[0].apply_actions

    def spy_apply_actions(**kwargs):
        seen.append(dict(kwargs))
        return orig_apply(**kwargs)

    monkeypatch.setattr(env.buildings[0], 'apply_actions', spy_apply_actions)
    try:
        env.reset(seed=0)
        if interface == 'entity':
            actions = {
                'tables': {
                    'building': np.array([[0.8], [0.0]], dtype=np.float32),
                }
            }
        else:
            actions = [[0.8], [0.0]]
        env.step(actions)
        assert len(seen) == 1
        assert seen[0]['electrical_storage_action'] == pytest.approx(1.0)
    finally:
        env.close()

