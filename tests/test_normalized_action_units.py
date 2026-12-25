# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Agents and wrappers that request zero from a device behind a wrapper that rescales the actions."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from citylearn.agents.baseline import BusinessAsUsualAgent, RBCBasicPolicy, ZeroActionAgent
from citylearn.agents.rbc import BasicBatteryRBC, BasicRBC, HourRBC
from citylearn.citylearn import CityLearnEnv
from citylearn.wrappers import (
    DiscreteActionWrapper,
    DiscreteSpaceWrapper,
    NormalizedActionWrapper,
    NormalizedSpaceWrapper,
    RLlibMultiAgentActionWrapper,
    TabularQLearningActionWrapper,
)

DATASET = Path(__file__).resolve().parents[1] / 'data' / 'datasets' / 'citylearn_challenge_2022_phase_1'


def _env():
    schema = json.loads((DATASET / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(DATASET)
    return CityLearnEnv(
        schema, central_agent=False, buildings=['Building_1', 'Building_2'], episode_time_steps=12, random_seed=0,
    )


@pytest.mark.parametrize('wrapper', [
    NormalizedActionWrapper, NormalizedSpaceWrapper, DiscreteActionWrapper, DiscreteSpaceWrapper,
    TabularQLearningActionWrapper,
])
@pytest.mark.parametrize('agent_class', [
    BusinessAsUsualAgent, RBCBasicPolicy, ZeroActionAgent, BasicRBC, BasicBatteryRBC,
])
def test_agents_with_physical_actions_reject_wrappers_that_change_the_units(agent_class, wrapper):
    env = _env()

    with pytest.raises(ValueError, match=f'{agent_class.__name__} does not work with '):
        agent_class(wrapper(env))

    agent = agent_class(env)

    with pytest.raises(ValueError, match=f'{agent_class.__name__} does not work with '):
        agent.env = wrapper(env)

    # A saved agent does not need its environment.
    agent.env = None
    env.close()


@pytest.mark.parametrize('agent_class', [BusinessAsUsualAgent, BasicRBC])
def test_a_learner_rejects_a_guide_with_physical_actions_behind_normalized_actions(agent_class):
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SACRBC

    env = _env()
    guide = agent_class(env)
    SACRBC(env, rbc=guide)

    with pytest.raises(ValueError, match=f'{agent_class.__name__} does not work with NormalizedActionWrapper'):
        SACRBC(NormalizedActionWrapper(env), rbc=guide)

    env.close()


@pytest.mark.parametrize('agent_class', [BusinessAsUsualAgent, ZeroActionAgent, BasicRBC])
def test_normalizing_actions_that_range_from_0_to_1_changes_nothing(agent_class):
    path = DATASET.parent / 'quebec_neighborhood_without_demand_response_set_points' / 'schema.json'
    actions = []

    for wrapper in (lambda env: env, NormalizedActionWrapper):
        env = wrapper(CityLearnEnv(path, central_agent=False, episode_time_steps=6, random_seed=0))
        agent = agent_class(env)
        observations, _ = env.reset()
        actions.append([])

        while not (env.unwrapped.terminated or env.unwrapped.truncated):
            actions[-1].append(agent.predict(observations))
            observations, *_ = env.step(actions[-1][-1])

        env.close()

    assert actions[0] == actions[1]


def test_a_baseline_on_a_plain_environment_does_not_import_the_wrappers():
    """`citylearn.wrappers` imports Ray where it is installed, which every evaluate_v2() call would then load."""

    code = (
        'import sys; from citylearn.citylearn import CityLearnEnv; from citylearn.agents.baseline import '
        'BusinessAsUsualAgent; BusinessAsUsualAgent(CityLearnEnv(sys.argv[1], episode_time_steps=4)); '
        'sys.exit("citylearn.wrappers" in sys.modules)'
    )
    subprocess.run([sys.executable, '-c', code, str(DATASET / 'schema.json')], check=True)


def test_a_user_action_map_may_hold_normalized_actions(monkeypatch):
    env = _env()
    received = []
    monkeypatch.setattr(env, 'step', lambda actions: received.append(actions) or ([], [], False, False, {}))
    wrapped = NormalizedActionWrapper(env)
    agent = HourRBC(wrapped, action_map={hour: 0.75 for hour in range(1, 25)})
    observations, _ = wrapped.reset()
    wrapped.step(agent.predict(observations))
    expected = [[0.25*space.low[0] + 0.75*space.high[0]] for space in env.action_space]
    np.testing.assert_allclose(received[0], expected, rtol=1e-6)
    env.close()


@pytest.mark.parametrize('wrappers', [
    (), (NormalizedActionWrapper,), (DiscreteActionWrapper,), (NormalizedActionWrapper, DiscreteActionWrapper),
    (TabularQLearningActionWrapper,),
], ids=lambda wrappers: '-'.join(w.__name__ for w in wrappers) or 'none')
def test_missing_rllib_agent_leaves_its_battery_idle(monkeypatch, wrappers):
    env = wrapped = _env()
    received = []
    monkeypatch.setattr(env, 'step', lambda actions: received.append(actions) or ([], [], False, False, {}))

    for wrapper in (*wrappers, RLlibMultiAgentActionWrapper):
        wrapped = wrapper(wrapped)

    wrapped.step({'agent_0': wrapped.action_space['agent_0'].sample()})
    assert float(env.action_space[1].low[0]) < 0.0
    np.testing.assert_array_equal(np.asarray(received[0][1], dtype='float64'), [0.0])
    env.close()
