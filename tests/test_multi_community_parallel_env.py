"""MultiCommunityParallelEnv: several communities as one PettingZoo ParallelEnv, one agent per community member."""

import json
from pathlib import Path

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

from citylearn import MultiCommunityParallelEnv
from citylearn.multi_community import MultiCommunityEnv
from citylearn.parallel_env import CityLearnParallelEnv

DATASETS = Path(__file__).resolve().parents[1] / 'data' / 'datasets'
MINUTE_SCHEMA = Path(__file__).resolve().parent / 'data/minute_ev_demo/schema.json'


def _schema(name):
    path = DATASETS / name / 'schema.json'
    schema = json.loads(path.read_text(encoding='utf-8'))
    schema['root_directory'] = str(path.parent)
    return schema


def _community(community_id, schema, weight=1.0, **env_kwargs):
    return {
        'community_id': community_id,
        'schema': schema,
        'env_kwargs': {'episode_time_steps': 6, 'render_mode': 'none', 'random_seed': 0, **env_kwargs},
        'weight': weight,
    }


def _entity_communities():
    return [_community('rec_a', _schema('pt_rec_4')), _community('rec_b', _schema('pt_rec_4'), weight=2.0)]


def _actions(env, time_step):
    """Fixed actions, the same for an agent in the portfolio and in its community alone."""

    actions = {}

    for agent in env.agents:
        space = env.action_space(agent)
        boxes = space.spaces if hasattr(space, 'spaces') else {None: space}
        values = {
            key: (box.low + (box.high - box.low) * (0.5 + 0.4 * np.sin(0.7 * time_step + np.arange(box.low.size).reshape(box.shape))))
            for key, box in boxes.items()
        }
        actions[agent] = values if None not in values else values[None]

    return actions


@pytest.mark.parametrize('communities', [
    lambda: _entity_communities(),
    lambda: [_community('flat_a', str(MINUTE_SCHEMA), interface='flat'), _community('flat_b', str(MINUTE_SCHEMA), interface='flat')],
], ids=['entity', 'flat'])
def test_parallel_api_test_passes(communities):
    env = MultiCommunityParallelEnv(communities=communities())

    try:
        parallel_api_test(env, num_cycles=20)

    finally:
        env.close()


def test_agent_ids_name_the_community_and_the_member():
    env = MultiCommunityParallelEnv(communities=_entity_communities())

    try:
        members = ['Member_001', 'Member_002', 'Member_003', 'Member_004']
        assert env.possible_agents == [f'rec_a/{m}' for m in members] + [f'rec_b/{m}' for m in members]
        assert list(env.communities) == env.community_ids == ['rec_a', 'rec_b']
        assert env.observation_space('rec_b/Member_002') is env.communities['rec_b'].observation_space('Member_002')

        with pytest.raises(KeyError, match='Missing'):
            env.reset()
            env.step({'rec_a/Member_001': env.action_space('rec_a/Member_001').sample()})

    finally:
        env.close()


def test_each_community_runs_as_its_own_parallel_env_and_the_portfolio_adds_its_rows():
    env = MultiCommunityParallelEnv(communities=_entity_communities())
    alone = {
        community_id: CityLearnParallelEnv(
            _schema('pt_rec_4'), episode_time_steps=6, render_mode='none', random_seed=0,
            random_stream_namespace=community_id,
        )
        for community_id in ('rec_a', 'rec_b')
    }

    try:
        observations, _ = env.reset()
        alone_observations = {c: e.reset()[0] for c, e in alone.items()}
        time_step = 0

        while env.agents:
            for community_id, community in alone.items():
                for member, observation in alone_observations[community_id].items():
                    for key, value in observation.items():
                        assert np.array_equal(observations[f'{community_id}/{member}'][key], value)

            actions = _actions(env, time_step)
            observations, rewards, terminations, truncations, infos = env.step(actions)

            for community_id, community in alone.items():
                community_actions = {a.split('/', 1)[1]: v for a, v in actions.items() if a.startswith(community_id + '/')}
                alone_observations[community_id], alone_rewards, *_ = community.step(community_actions)

                for member, reward in alone_rewards.items():
                    assert rewards[f'{community_id}/{member}'] == reward

            assert env.portfolio_info['reward_total'] == pytest.approx(
                sum(rewards[a] for a in rewards if a.startswith('rec_a/'))
                + 2.0 * sum(rewards[a] for a in rewards if a.startswith('rec_b/'))
            )
            time_step += 1

        assert all(truncations.values())
        kpis = env.evaluate_v2()
        assert set(kpis['community_id']) == {'rec_a', 'rec_b', MultiCommunityEnv.PORTFOLIO_COMMUNITY_ID}

        for community_id, community in alone.items():
            expected = community.evaluate_v2().reset_index(drop=True)
            actual = kpis[kpis['community_id'] == community_id].drop(columns='community_id').reset_index(drop=True)
            assert actual.equals(expected)

        assert not env.scorecard(level='portfolio').empty

    finally:
        env.close()

        for community in alone.values():
            community.close()


def _dynamic_community(start, end, extra_events=()):
    schema = _schema('citylearn_three_phase_dynamic_topology_demo')
    schema['simulation_start_time_step'], schema['simulation_end_time_step'] = start, end
    schema['topology_events'] = [*schema['topology_events'], *extra_events]

    return {'community_id': 'demo', 'schema': schema, 'env_kwargs': {'render_mode': 'none', 'random_seed': 0}}


def test_a_dynamic_community_has_members_that_join():
    env = MultiCommunityParallelEnv(communities=[_dynamic_community(996, 1003)])

    try:
        observations, _ = env.reset()
        # Under 'mask', a member out of the community is an agent with the active flag 0.
        assert env.agents == env.possible_agents and 'demo/Building_18' in env.agents
        assert observations['demo/Building_18']['active'].tolist() == [0.0]

        while not observations['demo/Building_18']['active'][0]:
            observations, rewards, *_ = env.step({a: env.action_space(a).sample() for a in env.agents})

        assert rewards['demo/Building_18'] == 0.0

    finally:
        env.close()


def test_a_member_that_comes_back_is_a_new_stint_under_terminate():
    events = [
        {'id': 'leave_5', 'time_step': 3199, 'operation': 'remove_member', 'target_member_id': 'Building_5'},
        {'id': 'rejoin_5', 'time_step': 3203, 'operation': 'add_member', 'target_member_id': 'Building_5'},
    ]
    env = MultiCommunityParallelEnv(communities=[_dynamic_community(3196, 3207, events)], departed_members='terminate')

    try:
        assert 'demo/Building_5#2' in env.possible_agents
        parallel_api_test(env, num_cycles=20)
        env.reset()

        while 'demo/Building_5#2' not in env.agents:
            observations, rewards, terminations, _, infos = env.step({a: env.action_space(a).sample() for a in env.agents})

        assert rewards['demo/Building_5#2'] == 0.0
        assert infos['demo/Building_5#2']['member_id'] == 'Building_5' and infos['demo/Building_5#2']['stint'] == 2

    finally:
        env.close()

    with pytest.raises(TypeError, match='departed_members'):
        MultiCommunityParallelEnv(communities=[_community('rec_a', _schema('pt_rec_4'), departed_members='terminate')])

    with pytest.raises(ValueError, match='departed_members'):
        MultiCommunityParallelEnv(communities=[_community('rec_a', _schema('pt_rec_4'))], departed_members='drop')


def test_central_agent_picks_the_environment():
    with pytest.raises(TypeError, match='MultiCommunityEnv'):
        MultiCommunityParallelEnv(communities=[_community('rec_a', _schema('pt_rec_4'), central_agent=True)])

    with pytest.raises(ValueError, match='MultiCommunityParallelEnv'):
        MultiCommunityEnv(communities=[_community('rec_a', _schema('pt_rec_4'), central_agent=False)])

    # The central mode keeps one agent per community.
    env = MultiCommunityEnv(communities=_entity_communities())

    try:
        assert env.central_agent is True
        observations, _ = env.reset()
        assert set(observations) == {'rec_a', 'rec_b'}

    finally:
        env.close()
