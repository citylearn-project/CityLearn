"""CityLearnParallelEnv reproduces the list-based decentralised mode of CityLearn 3.x.

tests/data/multi_agent_equivalence/reference.json.gz holds a rollout with fixed actions recorded with
`CityLearnEnv(central_agent=False)` before CityLearn 4.0 removed that mode (see generate.py next to it). The same
actions through CityLearnParallelEnv must give the same observations, rewards and KPIs.
"""

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest

from citylearn.parallel_env import CityLearnParallelEnv

REFERENCE = Path(__file__).resolve().parent / 'data' / 'multi_agent_equivalence' / 'reference.json.gz'


def _fixed_action(time_step: int, index: int, low: float, high: float) -> float:
    # Same rule as generate.py.
    fraction = 0.5 + 0.4 * math.sin(0.7 * time_step + 1.3 * index)
    return float(low + (high - low) * fraction)


def _kpis(frame):
    rows = {}

    for record in frame.to_dict(orient='records'):
        value = record['value']
        value = None if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)
        rows[(record['cost_function'], record['level'], record['name'])] = value

    return rows


def _assert_same_kpis(actual, expected_rows):
    expected = {(c, level, name): value for c, level, name, value in expected_rows}
    assert set(actual) == set(expected)

    for key, value in expected.items():
        if value is None:
            assert actual[key] is None, key
        else:
            assert actual[key] == pytest.approx(value, rel=1.0e-9, abs=1.0e-12), key


@pytest.fixture(scope='module')
def rollout():
    with gzip.open(REFERENCE, 'rt', encoding='utf-8') as f:
        reference = json.load(f)

    env = CityLearnParallelEnv(
        reference['dataset'], buildings=reference['buildings'], episode_time_steps=reference['episode_time_steps'],
        random_seed=0, render_mode='none',
    )
    observations, _ = env.reset()
    record = {'observations': [observations], 'simulation_observations': [env.simulation.observations], 'rewards': []}
    time_step = 0

    while env.agents:
        actions = {
            agent: np.array([
                _fixed_action(time_step, j, float(lo), float(hi))
                for j, (lo, hi) in enumerate(zip(env.action_space(agent).low, env.action_space(agent).high))
            ])
            for agent in env.agents
        }
        observations, rewards, _, _, _ = env.step(actions)
        record['observations'].append(observations)
        record['simulation_observations'].append(env.simulation.observations)
        record['rewards'].append(rewards)
        time_step += 1

    return env, reference, record


def test_agents_and_names_follow_the_buildings(rollout):
    env, reference, _ = rollout
    assert env.possible_agents == reference['buildings']
    assert list(env.observation_names.values()) == reference['observation_names']
    assert list(env.action_names.values()) == reference['action_names']


def test_observations_match_the_decentralised_3x_mode(rollout):
    env, reference, record = rollout
    assert len(record['observations']) == len(reference['observations'])

    for expected, simulation, observed in zip(reference['observations'], record['simulation_observations'], record['observations']):
        # The simulation's values are the 3.x lists; the agents get them as float32 arrays.
        assert simulation == expected

        for agent, values in zip(env.possible_agents, expected):
            assert observed[agent].dtype == np.float32
            np.testing.assert_array_equal(observed[agent], np.asarray(values, dtype=np.float32))


def test_rewards_match_the_decentralised_3x_mode(rollout):
    env, reference, record = rollout
    assert [[r[a] for a in env.possible_agents] for r in record['rewards']] == reference['rewards']


def test_kpis_match_the_decentralised_3x_mode(rollout):
    env, reference, _ = rollout
    _assert_same_kpis(_kpis(env.evaluate()), reference['evaluate'])
    _assert_same_kpis(_kpis(env.evaluate_v2()), reference['evaluate_v2'])
