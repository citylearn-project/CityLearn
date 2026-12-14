"""CityLearnParallelEnv: the PettingZoo Parallel API of CityLearn 4.0, and the removal of the list-based mode."""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

from citylearn import CityLearnParallelEnv
from citylearn.__main__ import Simulator
from citylearn.agents.base import Agent
from citylearn.agents.rbc import BasicElectricVehicleRBC_ReferenceController, BasicRBC
from citylearn.citylearn import CityLearnEnv
from citylearn.wrappers import ClippedObservationWrapper, NormalizedObservationWrapper

DATASETS = Path(__file__).resolve().parents[1] / 'data' / 'datasets'
# Buildings of citylearn_challenge_2022_phase_all_plus_evs with different observation and action spaces.
HETEROGENEOUS = ('citylearn_challenge_2022_phase_all_plus_evs', [0, 1, 3, 14])


def _schema(name):
    # Read the schema in place: loading the dataset by name copies it into the shared cache, which races under xdist.
    path = DATASETS / name / 'schema.json'
    schema = json.loads(path.read_text(encoding='utf-8'))
    schema['root_directory'] = str(path.parent)
    return schema


def _env(name=HETEROGENEOUS[0], buildings=HETEROGENEOUS[1], **kwargs):
    kwargs = {'episode_time_steps': 24, 'random_seed': 0, 'render_mode': 'none', **kwargs}
    return CityLearnParallelEnv(_schema(name), buildings=buildings, **kwargs)


def _zero_actions(env):
    return {a: np.zeros(env.action_space(a).shape, dtype='float32') for a in env.agents}


def test_parallel_api_test_passes_with_heterogeneous_buildings():
    env = _env()
    observation_shapes = {env.observation_space(a).shape for a in env.possible_agents}
    action_shapes = {env.action_space(a).shape for a in env.possible_agents}
    assert len(observation_shapes) > 1 and len(action_shapes) > 1

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        parallel_api_test(env, num_cycles=30)


def test_agents_are_building_names_with_their_own_spaces():
    env = _env()
    simulation = env.simulation
    assert env.possible_agents == env.agents == [b.name for b in simulation.buildings]
    assert env.buildings is simulation.buildings
    assert simulation.central_agent is False

    for agent, building, observation_space, action_space in zip(
        env.possible_agents, simulation.buildings, simulation.observation_space, simulation.action_space
    ):
        assert env.observation_space(agent) is observation_space
        assert env.action_space(agent) is action_space is building.action_space
        assert env.observation_names[agent] == list(building.observations().keys())
        assert env.action_names[agent] == building.active_actions


def test_reset_and_step_return_dictionaries_keyed_by_agent():
    env = _env(episode_time_steps=3)
    observations, infos = env.reset(seed=0)
    assert set(observations) == set(infos) == set(env.possible_agents)

    for agent, observation in observations.items():
        assert observation.dtype == np.float32
        assert observation.shape == env.observation_space(agent).shape

    step = 0

    while env.agents:
        observations, rewards, terminations, truncations, infos = env.step(_zero_actions(env))
        step += 1

        for result in (observations, rewards, terminations, truncations, infos):
            assert set(result) == set(env.possible_agents)

        assert all(isinstance(r, float) for r in rewards.values())
        assert not any(terminations.values())

    # A CityLearn episode only ends at its time limit: every agent is truncated together.
    assert step == env.time_steps - 1 == 2
    assert all(truncations.values()) and env.terminated and env.agents == []

    with pytest.raises(RuntimeError, match='reset'):
        env.step({a: np.zeros(env.action_space(a).shape) for a in env.possible_agents})

    env.reset()
    assert env.agents == env.possible_agents


def test_step_rejects_missing_and_unknown_agents():
    env = _env(episode_time_steps=3)
    env.reset()
    actions = _zero_actions(env)

    with pytest.raises(TypeError, match='mapping'):
        env.step(list(actions.values()))

    with pytest.raises(KeyError, match='Missing'):
        env.step({a: v for a, v in list(actions.items())[1:]})

    with pytest.raises(KeyError, match='Unknown'):
        env.step({**actions, 'agent_0': np.zeros(1)})

    assert env.time_step == 0


def test_actions_reach_their_own_building():
    env = _env(episode_time_steps=3)
    env.reset()
    actions = {a: np.full(env.action_space(a).shape, 0.25 if i == 1 else 0.0) for i, a in enumerate(env.agents)}
    env.step(actions)

    for agent, parsed in zip(env.possible_agents, env.simulation._last_parsed_actions):
        expected = 0.25 if agent == env.possible_agents[1] else 0.0
        # Charger and appliance actions are dictionaries keyed by device.
        values = [w for v in parsed.values() for w in (v.values() if isinstance(v, dict) else [v])]
        assert values and set(values) <= {expected}


def test_rewards_are_the_reward_function_values_per_building():
    env = _env(episode_time_steps=3)
    env.reset()
    _, rewards, *_ = env.step(_zero_actions(env))
    assert [rewards[a] for a in env.possible_agents] == env.simulation.rewards[-1]


def test_observation_wrappers_apply_to_every_agent():
    env = _env(
        'citylearn_challenge_2022_phase_all', [0, 1, 2],
        wrappers=[NormalizedObservationWrapper, ClippedObservationWrapper],
    )

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        parallel_api_test(env, num_cycles=10)

    observations, _ = env.reset()

    for agent, observation in observations.items():
        assert env.observation_space(agent).contains(observation)
        assert len(env.observation_names[agent]) == observation.shape[0]
        assert 'hour_cos' in env.observation_names[agent]


def test_step_many_holds_the_actions():
    env = _env(episode_time_steps=6)
    env.reset()
    _, rewards, _, truncations, infos = env.step_many(_zero_actions(env), repeat_steps=3, return_substeps=True)
    assert env.time_step == 3
    assert set(rewards) == set(env.possible_agents)
    assert not any(truncations.values())
    substeps = infos[env.possible_agents[0]]['substep_rewards']
    assert len(substeps) == 3 and all(set(r) == set(env.possible_agents) for r in substeps)


def test_evaluate_and_metadata_come_from_the_simulation():
    env = _env(episode_time_steps=3)
    env.reset()

    while env.agents:
        env.step(_zero_actions(env))

    assert env.evaluate().equals(env.simulation.evaluate())
    assert env.get_metadata()['central_agent'] is False
    assert len(env.get_metadata()['buildings']) == len(env.possible_agents)


def test_central_agent_is_not_accepted():
    with pytest.raises(TypeError, match='central_agent'):
        _env(central_agent=False)


# --- entity interface and dynamic topology ---------------------------------------------------------------------------

def _dynamic_schema(start, end):
    schema = _schema('citylearn_three_phase_dynamic_topology_demo')
    schema['simulation_start_time_step'], schema['simulation_end_time_step'] = start, end
    return schema


def _rejoin_schema():
    """The dynamic demo around Building_18 leaving at 3200, with Building_5 leaving at 3199 and coming back at 3203."""

    schema = _dynamic_schema(3196, 3207)
    schema['topology_events'] = [
        *schema['topology_events'],
        {'id': 'leave_5', 'time_step': 3199, 'operation': 'remove_member', 'target_member_id': 'Building_5'},
        {'id': 'rejoin_5', 'time_step': 3203, 'operation': 'add_member', 'target_member_id': 'Building_5'},
    ]
    return schema


def _sample(env, agents=None):
    return {a: env.action_space(a).sample() for a in (env.agents if agents is None else agents)}


def test_parallel_api_test_passes_on_the_entity_interface():
    env = CityLearnParallelEnv(_schema('pt_rec_4'), episode_time_steps=24, random_seed=0, render_mode='none')
    parallel_api_test(env, num_cycles=30)


@pytest.mark.parametrize('departed_members', ['mask', 'terminate'])
@pytest.mark.parametrize('schema', [
    lambda: _dynamic_schema(996, 1007), lambda: _dynamic_schema(1497, 1504), lambda: _dynamic_schema(3196, 3207),
    _rejoin_schema,
], ids=['join', 'assets', 'leave', 'rejoin'])
def test_parallel_api_test_passes_on_a_dynamic_topology(schema, departed_members):
    env = CityLearnParallelEnv(schema(), random_seed=0, render_mode='none', departed_members=departed_members)
    parallel_api_test(env, num_cycles=30)


def test_departed_members_must_be_mask_or_terminate():
    with pytest.raises(ValueError, match='departed_members'):
        CityLearnParallelEnv(_dynamic_schema(996, 1000), departed_members='drop')


def test_entity_agents_observe_their_own_rows_and_masks():
    env = CityLearnParallelEnv(_schema('pt_rec_4'), episode_time_steps=4, random_seed=0, render_mode='none')
    observations, _ = env.reset()

    assert env.possible_agents == ['Member_001', 'Member_002', 'Member_003', 'Member_004']
    # Member_004 has no assets: it observes the district, its building and its active flag only.
    assert set(env.observation_space('Member_004').spaces) == {'district', 'building', 'active'}
    assert set(env.action_space('Member_002').spaces) == {'building', 'deferrable_appliance'}
    assert env.entity_slots('Member_002') == {
        'deferrable_appliance': ['Member_002/DEF-M002-01', 'Member_002/DEF-M002-02'],
    }
    assert env.observation_names['Member_001']['connected_ev'] == env.simulation.entity_specs['tables']['ev']['features']
    assert 'active' not in env.observation_names['Member_001']

    payload = env.simulation.observations
    building_ids = env.simulation.entity_specs['tables']['building']['ids']

    for agent, observation in observations.items():
        assert env.observation_space(agent).contains(observation)
        assert observation['active'].tolist() == [1.0]
        assert np.array_equal(observation['district'][0], payload['tables']['district'][0])
        assert np.array_equal(observation['building'][0], payload['tables']['building'][building_ids.index(agent)])

    assert observations['Member_001']['storage_mask'].tolist() == [1.0]


def test_entity_actions_reach_their_own_assets():
    env = CityLearnParallelEnv(_schema('pt_rec_4'), episode_time_steps=4, random_seed=0, render_mode='none')
    env.reset()
    actions = {a: {k: np.zeros(box.shape, dtype='float32') for k, box in env.action_space(a).spaces.items()} for a in env.agents}
    actions['Member_001']['building'][0, 0] = -0.25
    actions['Member_001']['charger'][0, 0] = 0.5
    env.step(actions)
    parsed = dict(zip([b.name for b in env.buildings], env.simulation._last_parsed_actions))

    assert parsed['Member_001']['electrical_storage_action'] == -0.25
    assert parsed['Member_001']['electric_vehicle_storage_actions'] == {'CHG-M001-01': 0.5}
    assert parsed['Member_003']['electric_vehicle_storage_actions'] == {'CHG-M003-01': 0.0}


def test_masked_members_stay_agents_while_out_of_the_community():
    env = CityLearnParallelEnv(_dynamic_schema(996, 1003), random_seed=0, render_mode='none')
    observations, _ = env.reset()

    assert env.departed_members == 'mask'
    assert env.agents == env.possible_agents and 'Building_18' in env.agents
    assert observations['Building_18']['active'].tolist() == [0.0]
    assert not observations['Building_18']['charger_mask'].any() and not observations['Building_18']['building'].any()
    assert np.array_equal(observations['Building_18']['district'], observations['Building_1']['district'])

    # The action of a member out of the community is ignored and can be left out.
    while 'Building_18' not in [b.name for b in env.buildings]:
        observations, rewards, terminations, truncations, _ = env.step(_sample(env, [a for a in env.agents if a != 'Building_18']))
        assert env.agents == env.possible_agents
        assert not any(terminations.values()) and not any(truncations.values())

    assert observations['Building_18']['active'].tolist() == [1.0]
    assert observations['Building_18']['charger_mask'].tolist() == [1.0]
    assert rewards['Building_18'] == 0.0

    with pytest.raises(KeyError, match='Missing actions'):
        env.step(_sample(env, [a for a in env.agents if a != 'Building_18']))

    env = CityLearnParallelEnv(_rejoin_schema(), random_seed=0, render_mode='none')
    env.reset()
    seen = []

    while env.agents:
        observations, rewards, terminations, truncations, _ = env.step(_sample(env))
        seen.append(observations['Building_5']['active'][0])
        assert set(observations) == set(env.possible_agents)

        if not observations['Building_5']['active'][0]:
            assert not observations['Building_5']['building'].any()

    # Building_5 leaves at 3199 and comes back at 3203 under the same agent ID; the episode ends with truncations.
    assert seen == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    assert all(truncations.values()) and not any(terminations.values())


def test_terminated_members_end_and_come_back_as_a_new_stint():
    env = CityLearnParallelEnv(_dynamic_schema(996, 1003), random_seed=0, render_mode='none', departed_members='terminate')
    env.reset()
    assert 'Building_18' in env.possible_agents and 'Building_18' not in env.agents

    while 'Building_18' not in env.agents:
        observations, rewards, terminations, truncations, _ = env.step(_sample(env))

    assert observations['Building_18']['charger_mask'].tolist() == [1.0]
    assert rewards['Building_18'] == 0.0 and terminations['Building_18'] is False

    env = CityLearnParallelEnv(_rejoin_schema(), random_seed=0, render_mode='none', departed_members='terminate')
    assert [a for a in env.possible_agents if a.startswith('Building_5')] == ['Building_5', 'Building_5#2']
    assert env.observation_space('Building_5#2') is env.observation_space('Building_5')
    env.reset()

    while 'Building_5' in env.agents:
        observations, rewards, terminations, truncations, infos = env.step(_sample(env))

    assert terminations['Building_5'] is True and truncations['Building_5'] is False
    assert observations['Building_5']['active'].tolist() == [0.0] and not observations['Building_5']['building'].any()
    assert 'Building_5' in rewards and infos['Building_5']['member_id'] == 'Building_5'

    with pytest.raises(KeyError, match='not active'):
        env.step(_sample(env, env.possible_agents))

    with pytest.raises(NotImplementedError, match='step_many'):
        env.step_many(_sample(env), repeat_steps=2)

    while 'Building_5#2' not in env.agents:
        observations, rewards, terminations, truncations, infos = env.step(_sample(env))

    assert observations['Building_5#2']['active'].tolist() == [1.0]
    assert rewards['Building_5#2'] == 0.0
    assert infos['Building_5#2']['member_id'] == 'Building_5' and infos['Building_5#2']['stint'] == 2
    assert env.action_names['Building_5#2'] == list(next(b for b in env.buildings if b.name == 'Building_5').active_actions)


def test_departed_members_does_not_change_the_simulation():
    """The same actions give the same simulation, rewards and KPIs in both modes."""

    results = {}

    for mode in ['mask', 'terminate']:
        env = CityLearnParallelEnv(_rejoin_schema(), random_seed=0, render_mode='none', departed_members=mode)
        env.reset()
        rewards, tables, time_step = [], [], 0

        while env.agents:
            members = env._member_agents()
            actions = {
                agent: np.full(len(env.action_names[agent]), 0.4 * np.sin(time_step + i), dtype='float32')
                for i, agent in enumerate(members.values())
            }
            _, step_rewards, _, _, _ = env.step(actions)
            rewards.append({member: step_rewards[agent] for member, agent in members.items()})
            tables.append({k: np.array(v) for k, v in env.simulation.observations['tables'].items()})
            time_step += 1

        results[mode] = rewards, tables, env.evaluate_v2()
        env.close()

    (mask_rewards, mask_tables, mask_kpis), (terminate_rewards, terminate_tables, terminate_kpis) = results.values()
    assert mask_rewards == terminate_rewards
    assert all(
        np.array_equal(a[k], b[k], equal_nan=True) for a, b in zip(mask_tables, terminate_tables, strict=True) for k in a
    )
    assert mask_kpis.equals(terminate_kpis)


@pytest.mark.parametrize('departed_members', ['mask', 'terminate'])
def test_entity_agents_predict_take_and_return_agent_dictionaries(departed_members):
    from citylearn.agents.baseline import BusinessAsUsualAgent

    env = CityLearnParallelEnv(_rejoin_schema(), random_seed=0, render_mode='none', departed_members=departed_members)
    agent = BusinessAsUsualAgent(env)
    observations, _ = env.reset()

    while env.agents:
        actions = agent.predict(observations)
        assert set(actions) == set(env._member_agents().values())
        observations, _, _, _, _ = env.step(actions)


# --- CityLearnEnv is central-only ---------------------------------------------------------------------------------

def test_citylearn_env_rejects_the_removed_decentralised_mode():
    with pytest.raises(ValueError, match='CityLearnParallelEnv'):
        CityLearnEnv(_schema('citylearn_challenge_2022_phase_1'), central_agent=False, episode_time_steps=4)


def test_central_agent_true_is_deprecated():
    with pytest.warns(DeprecationWarning, match='central_agent'):
        env = CityLearnEnv(_schema('citylearn_challenge_2022_phase_1'), central_agent=True, episode_time_steps=4)

    assert env.central_agent is True


def test_the_schema_central_agent_key_no_longer_changes_citylearn_env():
    schema = _schema('citylearn_challenge_2022_phase_1')
    assert schema['central_agent'] is False

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        env = CityLearnEnv(schema, episode_time_steps=4)

    assert not [w for w in caught if 'central_agent' in str(w.message)]
    assert env.central_agent is True
    assert len(env.observation_space) == len(env.action_space) == 1
    assert env.action_space[0].shape[0] == sum(len(b.active_actions) for b in env.buildings)

    with pytest.raises(AttributeError):
        env.central_agent = False


# --- CLI -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('dataset, env_kwargs, environment', [
    ('citylearn_challenge_2022_phase_1', {}, CityLearnParallelEnv),
    ('citylearn_challenge_2022_phase_1', {'central_agent': True}, CityLearnEnv),
    # pt_rec_4 sets central_agent to false on the entity interface.
    ('pt_rec_4', {}, CityLearnParallelEnv),
    ('pt_rec_4', {'central_agent': True}, CityLearnEnv),
])
def test_cli_picks_the_environment_from_central_agent(tmp_path, dataset, env_kwargs, environment):
    simulator = Simulator(
        schema=_schema(dataset), agent_name='citylearn.agents.base.Agent', env_kwargs={'episode_time_steps': 4, **env_kwargs},
        output_directory=str(tmp_path), simulation_id='layout',
    )
    assert type(simulator.env) is environment


# --- built-in agents ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('agent_class', [Agent, BasicRBC, BasicElectricVehicleRBC_ReferenceController])
def test_agents_predict_take_and_return_agent_dictionaries(agent_class):
    env = _env(episode_time_steps=4)
    agent = agent_class(env)
    observations, _ = env.reset()

    while env.agents:
        actions = agent.predict(observations, deterministic=True)
        assert list(actions) == env.possible_agents
        observations, *_ = env.step(actions)


def test_agents_learn_on_the_parallel_env_as_on_its_simulation():
    # learn() steps the simulation's unrounded lists, which CityLearnEnv(central_agent=False) returned up to 3.x.
    env = _env(episode_time_steps=6)
    agent = BasicElectricVehicleRBC_ReferenceController(env)
    agent.learn(episodes=1)
    from private_access import per_building_env

    reference_env = per_building_env(_schema(HETEROGENEOUS[0]), buildings=HETEROGENEOUS[1], episode_time_steps=6, random_seed=0)
    reference = BasicElectricVehicleRBC_ReferenceController(reference_env)
    reference.learn(episodes=1)
    assert env.simulation.rewards == reference_env.rewards
    assert env.evaluate().equals(reference_env.evaluate())


def test_list_based_rllib_wrappers_explain_their_replacement():
    from citylearn import wrappers

    for name in ('RLlibMultiAgentObservationWrapper', 'RLlibMultiAgentActionWrapper', 'RLlibMultiAgentRewardWrapper'):
        with pytest.raises(TypeError, match='CityLearnParallelEnv'):
            getattr(wrappers, name)(None)
