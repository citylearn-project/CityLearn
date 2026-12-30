# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Generic and SAC-based agents on the entity interface, and rule baselines as SACRBC/MARLISARBC exploration (#250)."""

import json
from pathlib import Path
import pickle
from threading import Lock
from types import SimpleNamespace

import numpy as np
import pytest

from citylearn.agents.base import Agent, NoControlAgent
from citylearn.agents.baseline import BusinessAsUsualAgent, RBCBasicPolicy, RBCCommunityPolicy, ZeroActionAgent
from citylearn.agents.rbc import RBC, BasicRBC
from citylearn.citylearn import CityLearnEnv
from citylearn.wrappers import NormalizedObservationWrapper
from private_access import remove_attributes

DATASET = 'citylearn_challenge_2022_phase_all_plus_evs'
SAC_HYPERPARAMETERS = dict(
    hidden_dimension=[8, 8], batch_size=4, lr=1e-3, replay_buffer_capacity=100,
    standardize_start_time_step=20, end_exploration_time_step=20,
)


def _schema(dataset=DATASET):
    # Read the schema in place: loading the dataset by name copies it into the shared cache, which races under xdist.
    path = Path(__file__).resolve().parents[1] / 'data' / 'datasets' / dataset / 'schema.json'
    schema = json.loads(path.read_text(encoding='utf-8'))
    schema['root_directory'] = str(path.parent)
    return schema


def _env(interface, central_agent=False, **kwargs):
    return CityLearnEnv(
        _schema(), interface=interface, central_agent=central_agent, buildings=[0, 1],
        episode_time_steps=6, random_seed=0, **kwargs,
    )


def _run(env, agent, steps=3):
    observations, _ = env.reset()
    actions = []

    for _ in range(steps):
        action = agent.predict(observations)
        actions.append(action)
        observations, *_ = env.step(action)

    return actions


@pytest.mark.parametrize('central_agent', [False, True])
@pytest.mark.parametrize('agent_class', [Agent, ZeroActionAgent])
def test_generic_agents_act_on_the_entity_interface(agent_class, central_agent):
    env = _env('entity', central_agent=central_agent)
    agent = agent_class(env)
    flat = env.flat_action_space

    assert [s.shape for s in agent.action_space] == [s.shape for s in flat]

    for action in _run(env, agent):
        assert [len(a) for a in action] == [s.shape[0] for s in flat]

        if agent_class is ZeroActionAgent:
            assert all(v == 0.0 for a in action for v in a)

    env.close()


def test_generic_agents_keep_the_flat_spaces_on_the_flat_interface():
    env = _env('flat')
    agent = ZeroActionAgent(env)

    for agent_spaces, env_spaces in ((agent.action_space, env.action_space), (agent.observation_space, env.observation_space)):
        assert isinstance(agent_spaces, list) and agent_spaces == env_spaces
    env.close()


def test_reinforcement_learning_agents_require_the_flat_interface():
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.marlisa import MARLISA
    from citylearn.agents.q_learning import TabularQLearning
    from citylearn.agents.sac import SAC, SACRBC

    env = _env('entity')

    for agent_class in (SAC, SACRBC, MARLISA, TabularQLearning):
        with pytest.raises(ValueError, match="requires interface='flat'"):
            agent_class(env)

    env.close()


def _exploration_actions(agent, env, steps=3):
    observations, _ = env.reset()
    actions = []

    for _ in range(steps):
        action = agent.predict(observations)
        actions.append(np.asarray([v for vector in action for v in vector], dtype='float64'))
        observations, *_ = env.step(action)

    return actions


@pytest.mark.parametrize('learner', ['SACRBC', 'MARLISARBC'])
@pytest.mark.parametrize('form', ['instance', 'class', 'path'])
def test_rule_baselines_guide_sac_exploration(learner, form):
    torch = pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.marlisa import MARLISARBC
    from citylearn.agents.sac import SACRBC

    learner_class = {'SACRBC': SACRBC, 'MARLISARBC': MARLISARBC}[learner]
    torch.manual_seed(0)
    env = _env('flat')
    rbc = {
        'instance': RBCBasicPolicy(env, basic_price_policy='forecast_relative'),
        'class': RBCBasicPolicy,
        'path': 'citylearn.agents.baseline.RBCBasicPolicy',
    }[form]
    rbc_kwargs = {} if form == 'instance' else {'basic_price_policy': 'forecast_relative'}
    # The learner's hyperparameters stay with the learner; the rest reaches the baseline.
    # MARLISA's PCA needs fewer components than the short replay buffer holds.
    learner_kwargs = {'pca_compression': 0.1} if learner == 'MARLISARBC' else {}
    agent = learner_class(env, rbc=rbc, **SAC_HYPERPARAMETERS, **learner_kwargs, **rbc_kwargs)

    assert isinstance(agent.rbc, RBCBasicPolicy)
    assert agent.rbc.hyperparameters == {'basic_price_policy': 'forecast_relative'}
    assert agent.lr == SAC_HYPERPARAMETERS['lr']

    guided = _exploration_actions(agent, env)
    env.close()

    reference_env = _env('flat')
    reference = RBCBasicPolicy(reference_env, basic_price_policy='forecast_relative')
    observations, _ = reference_env.reset()
    expected = []

    for _ in range(len(guided)):
        action = reference.predict(observations)
        expected.append(np.asarray([v for vector in action for v in vector], dtype='float64'))
        observations, *_ = reference_env.step(action)

    reference_env.close()
    np.testing.assert_array_equal(np.concatenate(guided, axis=None), np.concatenate(expected, axis=None))


@pytest.mark.parametrize('agent_class', [BusinessAsUsualAgent, ZeroActionAgent, NoControlAgent])
def test_a_learner_and_its_guide_can_be_detached_from_their_environment(agent_class):
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SACRBC

    env = _env('flat')
    guide = agent_class(env)
    agent = SACRBC(env, rbc=guide, **SAC_HYPERPARAMETERS)
    agent.env = None
    assert agent.env is None and guide.env is env
    agent.get_exploration_prediction(env.reset()[0])
    guide.env = None
    assert guide.env is None
    agent.env = env
    _exploration_actions(agent, env)
    assert agent.rbc.env.unwrapped is env
    env.close()


def test_a_baseline_with_a_reassigned_environment_reads_its_step_length():
    actions = []
    schema = {**_schema(), 'seconds_per_time_step': 900, 'time_step_ratio_mode': 'compress'}

    for reassign in (False, True):
        env = CityLearnEnv(schema, central_agent=False, buildings=[0, 1], episode_time_steps=28, random_seed=0)
        first_env = _env('flat') if reassign else env
        agent = BusinessAsUsualAgent(first_env)

        if reassign:
            agent.env = env
            first_env.close()

        actions.append(_exploration_actions(agent, env, steps=27))
        env.close()

    assert np.any(np.concatenate([np.ravel(a) for a in actions[0]]) != 0.0)
    np.testing.assert_array_equal(*actions)


@pytest.mark.parametrize('agent_class', [BusinessAsUsualAgent, RBCBasicPolicy])
@pytest.mark.parametrize('interface, central_agent', [('flat', False), ('flat', True), ('entity', False)])
def test_a_baseline_with_a_reassigned_environment_equals_a_new_agent(agent_class, interface, central_agent):
    """A baseline kept the spaces and the action history of its first environment: here an `IndexError`."""

    first_env = _env('flat')
    agent = agent_class(first_env)
    _run(first_env, agent)
    first_env.close()
    schema = {**_schema(), 'seconds_per_time_step': 900, 'time_step_ratio_mode': 'compress'}
    env, other_env = [CityLearnEnv(
        schema, interface=interface, central_agent=central_agent, buildings=[3], episode_time_steps=5, random_seed=1,
    ) for _ in range(2)]
    agent.env = env
    # The spaces are compared without their generators, which a new agent would seed if this one did not.
    generators = [space.np_random.bit_generator.state for space in agent.action_space]
    expected = agent_class(env)

    for name in (
        'action_names', 'observation_names', 'action_space', 'observation_space', 'building_metadata', 'actions',
        'episode_time_steps', 'episode_tracker', 'seconds_per_time_step', 'time_step_ratio', 'random_seed', 'time_step',
    ):
        assert getattr(agent, name) == getattr(expected, name), name

    expected = agent_class(other_env)
    assert generators == [space.np_random.bit_generator.state for space in expected.action_space]
    actions = _run(env, agent, steps=4)
    assert actions == _run(other_env, expected, steps=4) and np.any(actions)
    assert agent.actions == expected.actions
    env.close()
    other_env.close()


def test_a_baseline_with_a_reassigned_environment_starts_its_random_streams_anew():
    env = _env('flat')
    agent = RBCBasicPolicy(env)
    first = agent.random_generator('test').random()
    assert agent.random_generator('test').random() != first
    env.close()
    env = _env('flat')
    agent.env = env
    assert agent.random_generator('test').random() == first
    env.close()


def test_a_baseline_reads_the_equipment_of_the_new_environment():
    """The engine takes the data of the chargers and of the electrical service from the schema."""

    env = _env('flat')
    agent = RBCCommunityPolicy(env)
    env.close()
    env, other_env = [CityLearnEnv(
        _schema('citylearn_three_phase_electrical_service_demo'), interface='entity', episode_time_steps=48,
        random_seed=0,
    ) for _ in range(2)]
    agent.env = env
    actions = _exploration_actions(agent, env, steps=47)
    assert np.any(actions)
    np.testing.assert_array_equal(actions, _exploration_actions(RBCCommunityPolicy(other_env), other_env, steps=47))
    env.close()
    other_env.close()


def test_a_baseline_keeps_its_history_when_it_gets_the_same_environment_again():
    env = _env('flat')
    agent = RBCBasicPolicy(env)
    actions = _run(env, agent)
    agent.env = env
    assert agent.time_step == len(actions) and agent.actions[0][:len(actions)] == [a[0] for a in actions]
    env.close()


def test_a_baseline_that_was_saved_without_its_environment_gets_a_new_one():
    """A class of the user can leave out the environment when it is saved."""

    env, new_env, other_env = _env('flat'), _env('flat'), _env('flat')
    agent = RBCBasicPolicy(env)
    remove_attributes(agent, '_Agent__env')
    agent = pickle.loads(pickle.dumps(agent))
    agent.env = new_env
    actions = _exploration_actions(agent, new_env)
    np.testing.assert_array_equal(actions, _exploration_actions(RBCBasicPolicy(other_env), other_env))

    for closed_env in (env, new_env, other_env):
        closed_env.close()


def test_a_baseline_can_assign_its_environment_before_the_base_constructor():
    class EarlyEnvironment(RBCBasicPolicy):
        def __init__(self, env):
            self.env = env
            super().__init__(env)

    env, other_env = _env('flat'), _env('flat')
    assert _run(env, EarlyEnvironment(env)) == _run(other_env, RBCBasicPolicy(other_env))
    env.close()
    other_env.close()


@pytest.mark.parametrize('hvac', [None, 'off'])
def test_a_business_as_usual_agent_takes_its_default_hvac_behaviour_from_the_new_environment(hvac):
    pytest.importorskip('torch')
    dataset_with_hvac = 'quebec_neighborhood_without_demand_response_set_points'
    env = _env('flat')
    agent = BusinessAsUsualAgent(env, hvac=hvac)
    env.close()

    for dataset in (dataset_with_hvac, DATASET):
        env, other_env = [CityLearnEnv(
            _schema(dataset), central_agent=False, buildings=[0], episode_time_steps=6, random_seed=0,
        ) for _ in range(2)]
        agent.env = env
        expected = BusinessAsUsualAgent(other_env, hvac=hvac)
        heats = hvac is None and dataset == dataset_with_hvac
        assert agent.hvac == expected.hvac == ('dataset_demand' if heats else 'off')
        assert agent.comparison_identity() == expected.comparison_identity()
        actions = _run(env, agent)
        assert actions == _run(other_env, expected)
        assert np.any(actions) == (heats or dataset == DATASET)
        env.close()
        other_env.close()


def test_an_agent_of_an_older_release_keeps_its_hvac_behaviour():
    pytest.importorskip('torch')
    env = _env('flat')
    agent = BusinessAsUsualAgent(env)
    env.close()
    remove_attributes(agent, '_hvac_follows_environment')
    env = CityLearnEnv(
        _schema('quebec_neighborhood_without_demand_response_set_points'), central_agent=False, buildings=[0],
        episode_time_steps=6, random_seed=0,
    )
    agent.env = env
    assert agent.hvac == 'off' and not np.any(_run(env, agent))
    env.close()


def test_a_learner_is_evaluated_on_an_environment_that_its_guide_refuses():
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SACRBC

    class ShortEpisodes(ZeroActionAgent):
        @ZeroActionAgent.env.setter
        def env(self, env):
            ZeroActionAgent.env.fset(self, env)

            if env.unwrapped.time_steps > 6:
                raise ValueError('This guide needs episodes of 6 time steps or fewer.')

    env = NormalizedObservationWrapper(_env('flat'))
    hyperparameters = {**SAC_HYPERPARAMETERS, 'batch_size': 2, 'standardize_start_time_step': 3}
    guide = ShortEpisodes(env.unwrapped)
    guide_env = guide.env
    agent = SACRBC(env, rbc=guide, **hyperparameters)
    agent.learn(episodes=1)
    env.close()
    env = NormalizedObservationWrapper(
        CityLearnEnv(_schema(), central_agent=False, buildings=[0, 1], episode_time_steps=8, random_seed=0)
    )
    agent.env = env
    observations, _ = env.reset()
    assert np.isfinite(np.concatenate(agent.predict(observations, deterministic=True))).all()

    # The guide stores the environment before it refuses it. A second attempt must not use it.
    for _ in range(2):
        with pytest.raises(ValueError, match='episodes of 6 time steps or fewer'):
            agent.get_exploration_prediction(observations)

    assert agent.rbc is guide and guide.env is guide_env
    env.close()

    env = NormalizedObservationWrapper(_env('flat'))
    agent.env = env
    assert not np.concatenate(agent.get_exploration_prediction(env.reset()[0])).any()
    env.close()


@pytest.mark.parametrize('guide_class', [RBCBasicPolicy, RBC])
def test_learners_can_share_a_guide(guide_class):
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SACRBC

    env, other_env, new_env = _env('flat'), _env('flat'), _env('flat')
    guide = guide_class(env)
    first, second = [SACRBC(env, rbc=guide, **SAC_HYPERPARAMETERS) for _ in range(2)]
    first.env = new_env
    expected = _exploration_actions(guide_class(other_env), other_env)
    history = str(guide.actions)
    np.testing.assert_array_equal(_exploration_actions(first, new_env), expected)
    assert first.rbc.env is new_env
    # The guide itself is unchanged, and a new learner can use it too.
    assert guide.env is env and guide.time_step == 0 and str(guide.actions) == history
    np.testing.assert_array_equal(_exploration_actions(second, env), expected)
    assert second.rbc is guide
    SACRBC(env, rbc=guide, **SAC_HYPERPARAMETERS)

    for closed_env in (env, other_env, new_env):
        closed_env.close()


class _GuideWithReferences(Agent):
    """A guide of the user that refers to itself. It has an attribute that can be neither copied nor saved."""

    def __init__(self, env):
        super().__init__(env)
        self.environments = [env]
        self.rule = self._charge
        self.helper = SimpleNamespace(guide=self)
        self.resource = SimpleNamespace(lock=Lock())
        self.same_resource = self.resource

    def __getstate__(self):
        return {name: value for name, value in vars(self).items() if 'resource' not in name}

    def _charge(self):
        return 0.01*(self.helper.guide.env.unwrapped.time_step + 1)

    def predict(self, observations, deterministic=None):
        with self.same_resource.lock:
            return [[self.rule()]*space.shape[0] for space in self.action_space]


def test_a_learner_moves_a_guide_that_refers_to_itself():
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SACRBC

    env, new_env = _env('flat'), _env('flat')
    guide = _GuideWithReferences(env)
    agent = SACRBC(env, rbc=guide, **SAC_HYPERPARAMETERS)
    guide.learner = agent
    guide.environments.append(new_env)

    for agent_env in (env, new_env):
        agent.env = agent_env
        actions = _exploration_actions(agent, agent_env)
        np.testing.assert_allclose([a[0] for a in actions], [0.01, 0.02, 0.03])
        assert agent.rbc.env is agent_env and agent.rbc.learner is agent
        assert all(a is b for a, b in zip(agent.rbc.environments, (env, new_env)))

    assert guide.env is env and guide.helper.guide is guide
    env.close()
    new_env.close()


@pytest.mark.parametrize('moved', ['guide first', 'learner first', 'guide only'])
def test_a_learner_keeps_a_guide_that_the_user_moves(moved):
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SACRBC

    env, new_env = [NormalizedObservationWrapper(_env('flat')) for _ in range(2)]
    guide = RBCBasicPolicy(env.unwrapped)
    agent = SACRBC(env, rbc=guide, **SAC_HYPERPARAMETERS)

    if moved == 'learner first':
        agent.env = new_env

    guide.env = new_env.unwrapped

    if moved == 'guide first':
        agent.env = new_env

    _exploration_actions(agent, new_env)
    assert agent.rbc is guide and guide.env is new_env.unwrapped
    env.close()
    new_env.close()


def _saved_by_an_earlier_release(agent):
    """Return the learner as if a release that does not move the guide had saved it."""

    remove_attributes(agent, '_rbc_follows_env', '_rbc_env_is_unwrapped', '_rbc_env_is_outdated')
    return pickle.loads(pickle.dumps(agent))


@pytest.mark.parametrize('is_loaded', [False, True])
def test_a_guide_on_an_environment_of_its_own_keeps_it(is_loaded):
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SACRBC

    env, new_env, model = _env('flat'), _env('flat'), _env('flat')
    guide = ZeroActionAgent(model)
    agent = SACRBC(env, rbc=guide, **SAC_HYPERPARAMETERS)

    if is_loaded:
        agent = _saved_by_an_earlier_release(agent)
        guide = agent.rbc
        model = guide.env

    agent.env = new_env
    _exploration_actions(agent, new_env)
    assert agent.rbc is guide and guide.env is model

    for closed_env in (env, new_env, model):
        closed_env.close()


def test_a_loaded_learner_moves_a_rule_baseline_that_an_earlier_release_left_behind():
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SACRBC

    env, new_env, other_env = _env('flat'), _env('flat'), _env('flat')
    agent = SACRBC(env, rbc=RBCBasicPolicy(env), **SAC_HYPERPARAMETERS)
    agent.env = new_env
    agent = _saved_by_an_earlier_release(agent)
    assert agent.rbc.env is not agent.env
    actions = _exploration_actions(agent, agent.env)
    np.testing.assert_array_equal(actions, _exploration_actions(RBCBasicPolicy(other_env), other_env))
    assert agent.rbc.env is agent.env

    for closed_env in (env, new_env, other_env):
        closed_env.close()


@pytest.mark.parametrize('leaves_out_env', [False, True])
def test_a_learner_that_an_earlier_release_saved_without_its_environment_gets_a_new_one(leaves_out_env):
    """The user detached it, or a class of the user leaves out the environment when it is saved."""

    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SACRBC

    env, new_env, other_env = _env('flat'), _env('flat'), _env('flat')
    agent = SACRBC(env, rbc=BasicRBC, **SAC_HYPERPARAMETERS)
    agent.env = None

    if leaves_out_env:
        remove_attributes(agent, '_Agent__env')

    agent = _saved_by_an_earlier_release(agent)
    agent.env = new_env
    actions = _exploration_actions(agent, new_env)
    np.testing.assert_array_equal(actions, _exploration_actions(BasicRBC(other_env), other_env))
    assert agent.rbc.env is new_env

    for closed_env in (env, new_env, other_env):
        closed_env.close()


@pytest.mark.parametrize('is_saved_by_an_earlier_release', [False, True])
@pytest.mark.parametrize('learner_keeps_env', [False, True])
def test_a_guide_that_was_saved_without_its_environment_gets_a_new_one(
    learner_keeps_env, is_saved_by_an_earlier_release,
):
    """A class of the user leaves out the environment when it is saved."""

    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SACRBC

    env, new_env, other_env = _env('flat'), _env('flat'), _env('flat')
    agent = SACRBC(env, rbc=RBCBasicPolicy, **SAC_HYPERPARAMETERS)
    remove_attributes(agent.rbc, '_Agent__env')

    if not learner_keeps_env:
        remove_attributes(agent, '_Agent__env')

    if is_saved_by_an_earlier_release:
        agent = _saved_by_an_earlier_release(agent)
    else:
        agent = pickle.loads(pickle.dumps(agent))

    agent.env = new_env
    actions = _exploration_actions(agent, new_env)
    np.testing.assert_array_equal(actions, _exploration_actions(RBCBasicPolicy(other_env), other_env))
    assert agent.rbc.env is new_env

    for closed_env in (env, new_env, other_env):
        closed_env.close()


def test_a_learner_class_can_have_its_guide_in_its_own_property():
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SAC, SACRBC

    class OwnGuide(SACRBC):
        """A learner of the user that does not call the constructor of `SACRBC`."""

        def __init__(self, env, **kwargs):
            SAC.__init__(self, env, **kwargs)
            self.guide = RBCBasicPolicy(env)

        @property
        def rbc(self):
            return self.guide

    env, other_env = _env('flat'), _env('flat')
    actions = _exploration_actions(OwnGuide(env, **SAC_HYPERPARAMETERS), env)
    np.testing.assert_array_equal(actions, _exploration_actions(RBCBasicPolicy(other_env), other_env))
    env.close()
    other_env.close()


def test_a_rule_baseline_on_another_environment_cannot_guide_a_learner():
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SACRBC

    env, new_env, other_env = _env('flat'), _env('flat'), _env('flat')

    with pytest.raises(ValueError, match='must be built on the same environment'):
        agent = SACRBC(env, rbc=lambda env: RBCBasicPolicy(other_env), **SAC_HYPERPARAMETERS)
        agent.env = new_env
        agent.get_exploration_prediction(new_env.reset()[0])

    for closed_env in (env, new_env, other_env):
        closed_env.close()


@pytest.mark.parametrize('is_moved', [False, True])
def test_a_learner_that_gets_the_same_environment_again_keeps_its_guide(is_moved):
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SACRBC

    env, other_env = _env('flat'), _env('flat')
    guide = RBCBasicPolicy(NormalizedObservationWrapper(env))
    agent = SACRBC(env, rbc=guide, **SAC_HYPERPARAMETERS)

    if is_moved:
        guide.env = other_env

    guide_env = guide.env
    agent.env = env
    _exploration_actions(agent, env)
    assert agent.rbc is guide and guide.env is guide_env
    # The guide starts anew in each step if its own environment stays at step 0.
    assert guide.time_step == (1 if is_moved else 3)
    env.close()
    other_env.close()


@pytest.mark.parametrize('base', [Agent, object])
def test_a_guide_class_needs_no_environment(base):
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SACRBC

    class Guide(base):
        """A guide of the user that does not call the constructor of Agent."""

        def __init__(self, env):
            self._actions = [[0.1]*space.shape[0] for space in env.action_space]

        def predict(self, observations):
            return self._actions

    env, new_env = _env('flat'), _env('flat')
    agent = SACRBC(env, rbc=Guide, **SAC_HYPERPARAMETERS)

    for agent_env in (env, new_env):
        agent.env = agent_env
        assert set(np.concatenate(_exploration_actions(agent, agent_env), axis=None)) == {0.1}
        assert not hasattr(agent.rbc, 'env')
        agent_env.close()


def test_a_guide_class_can_set_nothing_but_its_environment():
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SACRBC

    class Guide(Agent):
        """A guide of the user that does not call the constructor of Agent."""

        def __init__(self, env):
            self.env = env

        def predict(self, observations):
            return [[0.01*(self.env.time_step + 1)]*space.shape[0] for space in self.env.action_space]

    env, new_env = _env('flat'), _env('flat')
    agent = SACRBC(env, rbc=Guide, **SAC_HYPERPARAMETERS)
    agent.env = new_env
    actions = _exploration_actions(agent, new_env)
    np.testing.assert_allclose([a[0] for a in actions], [0.01, 0.02, 0.03])
    assert agent.rbc.env is new_env
    env.close()
    new_env.close()


def test_a_guide_that_is_not_an_agent_keeps_its_environment():
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SACRBC

    class Guide:
        """A guide of the user, whose environment cannot be replaced."""

        def __init__(self, env):
            self._agent = RBCBasicPolicy(env)

        @property
        def env(self):
            return self._agent.env

        def predict(self, observations):
            return self._agent.predict(observations)

    env, other_env = _env('flat'), _env('flat')
    agent = SACRBC(env, rbc=lambda env: Guide(env), **SAC_HYPERPARAMETERS)
    agent.env = other_env
    _exploration_actions(agent, other_env)
    assert agent.rbc.env is env
    env.close()
    other_env.close()


@pytest.mark.parametrize('learner', ['SACRBC', 'MARLISARBC'])
def test_loaded_learner_and_its_guide_use_the_new_environment(learner, tmp_path):
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.marlisa import MARLISARBC
    from citylearn.agents.sac import SACRBC
    from citylearn.utilities import FileHandler

    learner_class = {'SACRBC': SACRBC, 'MARLISARBC': MARLISARBC}[learner]
    learner_kwargs = {'pca_compression': 0.1} if learner == 'MARLISARBC' else {}
    env = _env('flat')
    agent = learner_class(env, rbc=RBCBasicPolicy, **SAC_HYPERPARAMETERS, **learner_kwargs)
    # Earlier releases save an agent without these attributes.
    remove_attributes(agent, '_rbc_follows_env', '_rbc_env_is_unwrapped', '_rbc_env_is_outdated')
    FileHandler.write_pickle(tmp_path / 'agent.pkl', agent)
    env.close()

    # `citylearn simulate schema.json -fa agent.pkl train` assigns the environment of the new run in the same way.
    env = _env('flat')
    agent = FileHandler.read_pickle(tmp_path / 'agent.pkl')
    agent.env = env
    guided = _exploration_actions(agent, env)
    assert agent.rbc.env.unwrapped is env
    env.close()

    env = _env('flat')
    expected = _exploration_actions(RBCBasicPolicy(env), env)
    env.close()
    np.testing.assert_array_equal(guided, expected)


@pytest.mark.parametrize('learner', ['SACRBC', 'MARLISARBC'])
@pytest.mark.parametrize('learner_is_wrapped, guide_is_wrapped', [(True, True), (True, False), (False, False)])
def test_a_guide_on_an_environment_without_wrappers_stays_without_them(
    learner, learner_is_wrapped, guide_is_wrapped, tmp_path,
):
    """A guide of the user can read attributes of the environment that a wrapper does not have."""

    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.marlisa import MARLISARBC
    from citylearn.agents.sac import SACRBC
    from citylearn.utilities import FileHandler

    learner_class = {'SACRBC': SACRBC, 'MARLISARBC': MARLISARBC}[learner]
    learner_kwargs = {'pca_compression': 0.1} if learner == 'MARLISARBC' else {}
    first_env, *new_envs = [NormalizedObservationWrapper(_env('flat')) for _ in range(3)]
    agent = learner_class(
        first_env if learner_is_wrapped else first_env.unwrapped,
        rbc=RBCBasicPolicy(first_env if guide_is_wrapped else first_env.unwrapped),
        **SAC_HYPERPARAMETERS, **learner_kwargs,
    )

    for new_env, detaches_guide in zip(new_envs, (False, True)):
        agent.env = None

        if detaches_guide:
            agent.rbc.env = None

        FileHandler.write_pickle(tmp_path / 'agent.pkl', agent)
        agent = FileHandler.read_pickle(tmp_path / 'agent.pkl')
        agent.env = new_env
        # MARLISA fits its regression in the update after an action, so more steps need one.
        _exploration_actions(agent, new_env, steps=1)
        assert agent.rbc.env is (new_env if guide_is_wrapped else new_env.unwrapped)

    for env in (first_env, *new_envs):
        env.close()


def test_rule_baseline_instance_must_share_the_environment():
    pytest.importorskip('torch')
    from citylearn.agents.sac import SACRBC

    env, other = _env('flat'), _env('flat')

    with pytest.raises(ValueError, match='same environment'):
        SACRBC(env, rbc=RBCBasicPolicy(other), **SAC_HYPERPARAMETERS)

    env.close()
    other.close()
