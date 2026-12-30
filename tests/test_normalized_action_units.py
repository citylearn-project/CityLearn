# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Agents and wrappers that request zero from a device behind a wrapper that rescales the actions."""

import json
from pathlib import Path
import re
import subprocess
import sys

from gymnasium import ActionWrapper, ObservationWrapper, RewardWrapper, Wrapper, spaces
import numpy as np
import pytest

from citylearn.agents.baseline import BusinessAsUsualAgent, RBCBasicPolicy, ZeroActionAgent
from citylearn.agents.rbc import (
    BasicBatteryRBC,
    BasicElectricVehicleRBC_ReferenceController,
    BasicRBC,
    HourRBC,
    OptimizedRBC,
)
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
EV_DATASET = DATASET.with_name('citylearn_challenge_2022_phase_all_plus_evs')


def _env(dataset=DATASET, buildings=('Building_1', 'Building_2')):
    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    return CityLearnEnv(
        schema, central_agent=False, buildings=list(buildings), episode_time_steps=12, random_seed=0,
    )


def _received_actions(env, agent):
    """Run one episode and return the actions that `CityLearnEnv` receives behind the wrappers of `env`."""

    received = []
    unwrapped = env.unwrapped
    step = unwrapped.step
    unwrapped.step = lambda actions: received.append(np.concatenate(actions)) or step(actions)
    observations, _ = env.reset()

    while not (unwrapped.terminated or unwrapped.truncated):
        observations, *_ = env.step(agent.predict(observations))

    env.close()
    return np.asarray(received, dtype='float64')


def _normalize(actions, env):
    return [
        [(a - low)/(high - low) for a, low, high in zip(values, s.low, s.high)]
        for values, s in zip(actions, env.unwrapped.action_space)
    ]


@pytest.mark.parametrize('wrapper', [
    NormalizedActionWrapper, NormalizedSpaceWrapper, DiscreteActionWrapper, DiscreteSpaceWrapper,
    TabularQLearningActionWrapper,
])
@pytest.mark.parametrize('agent_class', [
    BusinessAsUsualAgent, RBCBasicPolicy, ZeroActionAgent, BasicRBC, OptimizedRBC, BasicBatteryRBC,
    BasicElectricVehicleRBC_ReferenceController,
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


class _LoggedSubclass(NormalizedActionWrapper):
    """A wrapper of the user that reads the actions and does not convert them."""

    def step(self, actions):
        print(actions)
        return super().step(actions)


class _Logged(Wrapper):
    """The same as a wrapper of its own."""

    def step(self, actions):
        print(actions)
        return super().step(actions)


class _SameSpace(Wrapper):
    """A wrapper of the user that repeats the action space. It has no `step()` in which it could convert actions."""

    @property
    def action_space(self):
        return self.env.action_space


class _ScaledObservations(ObservationWrapper):
    """A wrapper of the user that repeats the action space and changes the observations."""

    def __init__(self, env):
        super().__init__(env)
        self.action_space = env.action_space

    def observation(self, observations):
        return [[0.5*value for value in values] for values in observations]


class _ScaledReward(RewardWrapper):
    """The same for the reward."""

    def __init__(self, env):
        super().__init__(env)
        self.action_space = env.action_space

    def reward(self, reward):
        return [0.5*value for value in reward]


@pytest.mark.parametrize('wrapper, name', [
    (_LoggedSubclass, '_LoggedSubclass'),
    (lambda env: _Logged(NormalizedActionWrapper(env)), 'NormalizedActionWrapper'),
    (lambda env: _SameSpace(NormalizedActionWrapper(env)), 'NormalizedActionWrapper'),
    (lambda env: _ScaledObservations(NormalizedActionWrapper(env)), 'NormalizedActionWrapper'),
    (lambda env: _ScaledReward(NormalizedActionWrapper(env)), 'NormalizedActionWrapper'),
], ids=['subclass', 'step', 'space', 'observations', 'reward'])
def test_a_wrapper_that_does_not_convert_the_actions_is_checked(wrapper, name):
    env = _env()

    with pytest.raises(ValueError, match=f'does not work with {name}'):
        BusinessAsUsualAgent(wrapper(env))

    env.close()


@pytest.mark.parametrize('agent_class', [BusinessAsUsualAgent, BasicRBC])
def test_a_learner_rejects_a_guide_with_physical_actions_behind_normalized_actions(agent_class):
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SACRBC

    env = _env()
    guide = agent_class(env)

    # A callable can return an agent that was built on the environment without the wrapper.
    for rbc in (guide, lambda env: guide):
        SACRBC(env, rbc=rbc)

        with pytest.raises(ValueError, match=f'{agent_class.__name__} does not work with NormalizedActionWrapper'):
            SACRBC(NormalizedActionWrapper(env), rbc=rbc)

    env.close()


@pytest.mark.parametrize('agent_class', [BusinessAsUsualAgent, ZeroActionAgent, BasicRBC])
def test_normalizing_actions_that_range_from_0_to_1_changes_nothing(agent_class):
    path = DATASET.with_name('quebec_neighborhood_without_demand_response_set_points') / 'schema.json'
    received = []

    for wrapper in (lambda env: env, NormalizedActionWrapper):
        env = wrapper(CityLearnEnv(path, central_agent=False, episode_time_steps=6, random_seed=0))
        received.append(_received_actions(env, agent_class(env)))

    # The wrapper computes in float32.
    np.testing.assert_allclose(received[1], received[0], rtol=1e-6)


@pytest.mark.parametrize('high, accepted', [(0.0, True), (1.0, True), (0.5, False)])
def test_normalizing_is_accepted_only_where_it_keeps_every_action(high, accepted):
    env = _env()

    for building in env.buildings:
        building.action_space = spaces.Box(0.0, high, (1,), dtype=np.float32)

    if accepted:
        ZeroActionAgent(NormalizedActionWrapper(env))
    else:
        with pytest.raises(ValueError, match='ZeroActionAgent does not work with NormalizedActionWrapper'):
            ZeroActionAgent(NormalizedActionWrapper(env))

    env.close()


@pytest.mark.parametrize('agent_class, dataset, buildings', [
    (BusinessAsUsualAgent, DATASET, ('Building_1', 'Building_2')),
    (BasicRBC, DATASET, ('Building_1', 'Building_2')),
    # The schedule of this controller discharges electric vehicles.
    (BasicElectricVehicleRBC_ReferenceController, EV_DATASET, ('Building_1', 'Building_4')),
])
@pytest.mark.parametrize('converter', ['agent', 'guide', 'learner'])
def test_a_subclass_can_convert_its_actions(agent_class, dataset, buildings, converter):
    class Converting(agent_class):
        converts_action_units = True

        def predict(self, observations, deterministic=None):
            return _normalize(super().predict(observations, deterministic), self.env)

    plain, wrapped = _env(dataset, buildings), NormalizedActionWrapper(_env(dataset, buildings))

    if converter == 'agent':
        reference, agent = agent_class(plain), Converting(wrapped)
    else:
        pytest.importorskip('torch')
        pytest.importorskip('sklearn')
        from citylearn.agents.sac import SACRBC

        class ConvertingLearner(SACRBC):
            converts_action_units = True

            def get_exploration_prediction(self, observations):
                return _normalize(super().get_exploration_prediction(observations), self.env)

        reference = SACRBC(plain, rbc=agent_class)
        agent = SACRBC(wrapped, rbc=Converting) if converter == 'guide' else ConvertingLearner(
            wrapped, rbc=agent_class(wrapped.unwrapped)
        )

    expected = _received_actions(plain, reference)
    assert expected.min() < 0.0 if agent_class is not BusinessAsUsualAgent else np.any(expected)
    np.testing.assert_allclose(_received_actions(wrapped, agent), expected, rtol=0.0, atol=1e-6)


def test_the_learner_in_the_guide_sends_the_actions_of_its_rule_baseline():
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    guide = (Path(__file__).resolve().parents[1] / 'docs' / 'baselines.md').read_text(encoding='utf-8')
    examples = re.findall(r'```python\n(.*?)\n```', guide, re.DOTALL)
    scope = {}
    exec(next(example for example in examples if 'converts_action_units' in example), scope)
    scope['env'].close()
    env = NormalizedSpaceWrapper(_env())
    agent = scope['ScaledGuideSACRBC'](env, rbc=RBCBasicPolicy(env.unwrapped))
    plain = _env()
    expected = _received_actions(plain, RBCBasicPolicy(plain))
    assert np.any(expected)
    np.testing.assert_allclose(_received_actions(env, agent), expected, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize('agent_class', [BusinessAsUsualAgent, BasicRBC])
def test_a_subclass_can_choose_the_bins_of_a_discrete_action_wrapper(agent_class):
    class Converting(agent_class):
        converts_action_units = True

        def predict(self, observations, deterministic=None):
            return [
                [
                    int(np.argmin(np.abs(self.env.action_grid(low, high, d.n) - a)))
                    for a, low, high, d in zip(values, s.low, s.high, bins)
                ]
                for values, s, bins in zip(
                    super().predict(observations, deterministic), self.env.unwrapped.action_space,
                    self.env.action_space,
                )
            ]

    plain, wrapped = _env(), DiscreteActionWrapper(_env(), default_bin_size=2001)
    np.testing.assert_allclose(
        _received_actions(wrapped, Converting(wrapped)), _received_actions(plain, agent_class(plain)),
        rtol=0.0, atol=1e-3,
    )


class _Symmetric(ActionWrapper):
    """A wrapper of the user. It takes actions between -1 and 1 for an environment whose actions are 0 to 1."""

    @property
    def action_space(self):
        return [spaces.Box(-1.0, 1.0, s.shape, dtype=np.float32) for s in self.env.action_space]

    def action(self, actions):
        return [[(a + 1.0)/2.0 for a in values] for values in actions]


class _Signed(NormalizedActionWrapper):
    """A subclass of a CityLearn wrapper with its own conversion: 0 leaves a battery idle."""

    @property
    def action_space(self):
        return [spaces.Box(-1.0, 1.0, s.shape, dtype=np.float32) for s in self.env.action_space]

    def action(self, actions):
        return [
            [a*(high if a > 0.0 else -low) for a, low, high in zip(values, s.low, s.high)]
            for values, s in zip(actions, self.env.action_space)
        ]


class _SignedInStep(NormalizedActionWrapper):
    """The same conversion in `step()`."""

    action_space = _Signed.action_space

    def step(self, actions):
        return self.env.step(_Signed.action(self, actions))


class _SameRangeInStep(Wrapper):
    """A wrapper of the user around `NormalizedActionWrapper` with the same range of 0 to 1. Here 0 is idle."""

    @property
    def action_space(self):
        return [spaces.Box(0.0, 1.0, s.shape, dtype=np.float32) for s in self.env.action_space]

    def step(self, actions):
        return self.env.step(_Symmetric.action(self, actions))


class _SameRangeAssigned(Wrapper):
    """The same wrapper, but it assigns its action space."""

    def __init__(self, env):
        super().__init__(env)
        self.action_space = env.action_space

    step = _SameRangeInStep.step


@pytest.mark.parametrize('wrapper', [
    lambda env: _Symmetric(NormalizedActionWrapper(env)), _Signed, _SignedInStep,
    lambda env: _SameRangeInStep(NormalizedActionWrapper(env)),
    lambda env: _SameRangeAssigned(NormalizedActionWrapper(env)),
], ids=['action', 'subclass', 'subclass with step', 'step', 'step with an assigned space'])
@pytest.mark.parametrize('agent_class', [BusinessAsUsualAgent, BasicRBC])
def test_a_wrapper_of_the_user_can_restore_the_units(agent_class, wrapper):
    plain, wrapped = _env(), wrapper(_env())
    np.testing.assert_allclose(
        _received_actions(wrapped, agent_class(wrapped)), _received_actions(plain, agent_class(plain)),
        rtol=0.0, atol=1e-6,
    )


def test_a_guide_that_contains_a_baseline_can_convert_its_actions():
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SACRBC

    class Converting:
        """A guide of the user that is not an `Agent`. It has the attributes of the baseline inside."""

        def __init__(self, agent):
            self.agent = agent

        def __getattr__(self, name):
            return getattr(self.agent, name)

        def predict(self, observations):
            return _normalize(self.agent.predict(observations), self.agent.env)

    env, plain = NormalizedActionWrapper(_env()), _env()
    learner = SACRBC(env, rbc=lambda env: Converting(RBCBasicPolicy(env.unwrapped)))
    expected = _received_actions(plain, RBCBasicPolicy(plain))
    assert np.any(expected)
    np.testing.assert_allclose(_received_actions(env, learner), expected, rtol=0.0, atol=1e-6)


def test_a_callable_may_return_a_guide_without_an_environment():
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SACRBC

    env = _env()
    guide = RBCBasicPolicy(env)
    guide.env = None
    assert SACRBC(env, rbc=lambda env: guide).rbc is guide
    env.close()


def test_a_baseline_that_a_callable_returns_must_share_the_environment():
    pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from citylearn.agents.sac import SACRBC

    env, other_env = _env(), _env()

    with pytest.raises(ValueError, match='must be built on the same environment'):
        SACRBC(env, rbc=lambda env: RBCBasicPolicy(other_env))

    env.close()
    other_env.close()


def test_a_baseline_on_a_plain_environment_does_not_import_the_wrappers():
    """`citylearn.wrappers` imports Ray where it is installed, which every evaluate_v2() call would then load."""

    code = (
        'import sys; from citylearn.citylearn import CityLearnEnv; from citylearn.agents.baseline import '
        'BusinessAsUsualAgent; BusinessAsUsualAgent(CityLearnEnv(sys.argv[1], episode_time_steps=4)); '
        'sys.exit("citylearn.wrappers" in sys.modules)'
    )
    subprocess.run([sys.executable, '-c', code, str(DATASET / 'schema.json')], check=True)


@pytest.mark.parametrize('agent_class', [HourRBC, BasicRBC])
def test_a_user_action_map_may_hold_normalized_actions(monkeypatch, agent_class):
    env = _env()
    received = []
    monkeypatch.setattr(env, 'step', lambda actions: received.append(actions) or ([], [], False, False, {}))
    wrapped = NormalizedActionWrapper(env)
    agent = agent_class(wrapped, action_map={hour: 0.75 for hour in range(1, 25)})
    observations, _ = wrapped.reset()
    wrapped.step(agent.predict(observations))
    expected = [[0.25*space.low[0] + 0.75*space.high[0]] for space in env.action_space]
    np.testing.assert_allclose(received[0], expected, rtol=1e-6)
    env.close()


def test_a_user_action_map_for_vehicles_stays_inside_the_normalized_bounds():
    env = NormalizedActionWrapper(_env(EV_DATASET, ('Building_1', 'Building_4')))
    agent = HourRBC(env, action_map={hour: -0.2 for hour in range(1, 25)})
    actions = np.concatenate(agent.predict(env.reset()[0]))
    is_vehicle = [name.startswith('electric_vehicle_storage_') for names in agent.action_names for name in names]
    assert any(is_vehicle)
    np.testing.assert_array_equal(actions, np.where(is_vehicle, 0.0, -0.2))
    env.close()


class _ChargeAndDischarge(ActionWrapper):
    """A wrapper that CityLearn does not know. It has two actions for the battery."""

    @property
    def action_space(self):
        return [spaces.Box(0.0, 1.0, (2,), dtype=np.float32) for _ in self.env.action_space]

    def action(self, actions):
        return [[charge - discharge] for charge, discharge in actions]


class _ChargeAndDischargeInStep(Wrapper):
    """The same wrapper without the base class for actions."""

    action_space = _ChargeAndDischarge.action_space

    def step(self, actions):
        return self.env.step([[charge - discharge] for charge, discharge in actions])


class _ChargeAndDischargeBins(Wrapper):
    """A wrapper around the 11 bins of a CityLearn wrapper, of which bin 5 is idle. It has two bins for the battery."""

    @property
    def action_space(self):
        return [spaces.MultiDiscrete([11, 11]) for _ in self.env.action_space]

    def step(self, actions):
        return self.env.step([[5 + charge//2 - discharge//2] for charge, discharge in actions])


class _ChargeOnly(DiscreteActionWrapper):
    """A subclass of a CityLearn wrapper with its own bins: 0 is idle, 1 is half power, 2 is full power."""

    @property
    def action_space(self):
        return [spaces.MultiDiscrete([3]*s.shape[0]) for s in self.env.action_space]

    def action(self, actions):
        return [[(0.0, 0.5, 1.0)[int(a)] for a in values] for values in actions]


@pytest.mark.parametrize('wrappers, bounds', [
    ((), None), ((NormalizedActionWrapper,), None), ((DiscreteActionWrapper,), None),
    ((NormalizedActionWrapper, DiscreteActionWrapper), None), ((TabularQLearningActionWrapper,), None),
    ((_ChargeAndDischarge,), None), ((_ChargeAndDischargeInStep,), None), ((_Signed,), None), ((_ChargeOnly,), None),
    ((_SignedInStep,), None), ((DiscreteActionWrapper, _ChargeAndDischargeBins), None),
    ((NormalizedActionWrapper, _SameRangeInStep), None), ((NormalizedActionWrapper, _SameRangeAssigned), None),
    ((NormalizedActionWrapper, _SameSpace), None), ((NormalizedActionWrapper, _Logged), None),
    ((NormalizedActionWrapper, _ScaledObservations), None), ((NormalizedActionWrapper, _ScaledReward), None),
    ((_LoggedSubclass,), None),
    # With these bounds, float32 arithmetic misses zero by 6e-8.
    ((), (-1.0, 0.7)), ((NormalizedActionWrapper,), (-1.0, 0.7)), ((DiscreteActionWrapper,), (-1.0, 0.7)),
    ((NormalizedActionWrapper,), (0.0, 0.0)),
], ids=lambda value: '-'.join(getattr(v, '__name__', str(v)) for v in value or ()) or 'none')
def test_missing_rllib_agent_leaves_its_battery_idle(monkeypatch, wrappers, bounds):
    env = wrapped = _env()
    received = []

    if bounds is None:
        assert float(env.action_space[1].low[0]) < 0.0
    else:
        env.buildings[1].action_space = spaces.Box(*(np.array([bound], 'float32') for bound in bounds))
        assert env.action_space[1] == env.buildings[1].action_space

    monkeypatch.setattr(env, 'step', lambda actions: received.append(actions) or ([], [], False, False, {}))

    for wrapper in (*wrappers, RLlibMultiAgentActionWrapper):
        wrapped = wrapper(wrapped)

    wrapped.step({'agent_0': wrapped.action_space['agent_0'].sample()})
    np.testing.assert_array_equal(np.asarray(received[0][1], dtype='float64'), [0.0])
    env.close()


@pytest.mark.parametrize('space', [spaces.Discrete(3), spaces.MultiDiscrete([3])], ids=['Discrete', 'MultiDiscrete'])
def test_missing_rllib_agent_sends_zero_to_an_environment_with_its_own_bins(monkeypatch, space):
    env = _env()
    received = []
    monkeypatch.setattr(CityLearnEnv, 'action_space', property(lambda self: [space for _ in self.buildings]))
    monkeypatch.setattr(env, 'step', lambda actions: received.append(actions) or ([], [], False, False, {}))
    RLlibMultiAgentActionWrapper(env).step({'agent_0': space.sample()})
    assert received[0][1] == [0]
    env.close()
