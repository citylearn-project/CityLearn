# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""SAC and MARLISA on an environment whose observation bounds a `noise` fault makes infinite."""

import json
from pathlib import Path

from gymnasium import ObservationWrapper, spaces
import numpy as np
import pytest

pytest.importorskip('torch')
pytest.importorskip('sklearn')

from citylearn.agents.base import get_env_attr
from citylearn.agents.marlisa import MARLISA
from citylearn.agents.sac import SAC
from citylearn.citylearn import CityLearnEnv
from citylearn.wrappers import NormalizedObservationWrapper

DATASET = Path(__file__).resolve().parents[1] / 'data' / 'datasets' / 'citylearn_challenge_2022_phase_all_robustness'
HYPERPARAMETERS = dict(
    hidden_dimension=[8, 8], batch_size=4, replay_buffer_capacity=100, standardize_start_time_step=20,
    end_exploration_time_step=20,
)


def _env(tmp_path, target_feature, mode='noise', building='Building_1', central_agent=False):
    schema = json.loads((DATASET / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(DATASET)
    events_file = tmp_path / f'{target_feature}_{mode}.csv'
    events_file.write_text(
        'event_id,module,target_type,target_id,target_feature,start_time_step,end_time_step,mode,std\n'
        f'event,observation,building,{building},{target_feature},10,12,{mode},{0.1 if mode == "noise" else ""}\n',
        encoding='utf-8',
    )
    schema['robustness']['events_file'] = str(events_file)
    return CityLearnEnv(
        schema, interface='flat', central_agent=central_agent, buildings=['Building_1', 'Building_2'],
        episode_time_steps=40, random_seed=0,
    )


@pytest.mark.parametrize('wrapper', [None, NormalizedObservationWrapper])
@pytest.mark.parametrize('agent_class, kwargs', [(SAC, {}), (MARLISA, {'pca_compression': 0.1})])
def test_learners_train_with_a_noise_fault(tmp_path, agent_class, kwargs, wrapper):
    env = _env(tmp_path, 'non_shiftable_load')
    env = env if wrapper is None else wrapper(env)
    assert any(np.isinf(s.high).any() for s in env.observation_space)
    agent = agent_class(env, **HYPERPARAMETERS, **kwargs)
    agent.learn(episodes=2)

    for encoders in agent.encoders:
        assert all(np.isfinite([e.x_min, e.x_max]).all() for e in encoders if hasattr(e, 'x_min'))

    actions = [np.ravel(a) for row in agent.actions for a in row[:env.unwrapped.time_step]]
    assert np.isfinite(np.concatenate(actions)).all()
    env.close()


@pytest.mark.parametrize('agent_class, kwargs, method', [
    (SAC, {}, 'set_encoders'), (MARLISA, {'pca_compression': 0.1}, 'set_regression_encoders'),
])
def test_a_noise_fault_on_the_hour_keeps_its_encoding(tmp_path, agent_class, kwargs, method):
    encoded = []

    for mode in ('noise', 'missing'):
        env = _env(tmp_path, 'hour', mode)
        agent = agent_class(env, **HYPERPARAMETERS, **kwargs)
        encoder = getattr(agent, method)()[0][agent.observation_names[0].index('hour')]
        encoded.append([encoder*hour for hour in (1, 6, 12, 18)])
        env.close()

    np.testing.assert_array_equal(*encoded)


class _StepCount(ObservationWrapper):
    """A wrapper of the user. Its additional observation has no upper bound."""

    @property
    def observation_names(self):
        return [[*names, 'step_count'] for names in get_env_attr(self.env, 'observation_names')]

    @property
    def observation_space(self):
        return [
            spaces.Box(np.append(s.low, 0.0), np.append(s.high, np.inf), dtype=np.float32)
            for s in self.env.observation_space
        ]

    def observation(self, observations):
        return [[*values, self.env.unwrapped.time_step] for values in observations]


class _StepCountWithArrays(_StepCount):
    """The same wrapper with NumPy arrays of observation names, which `SAC` accepts."""

    @property
    def observation_names(self):
        return [np.array(names) for names in super().observation_names]


class _Chosen(ObservationWrapper):
    """A wrapper that chooses its observations by their bounds: here those with finite bounds."""

    def _kept(self):
        return [np.isfinite(s.high) for s in self.env.observation_space]

    @property
    def observation_names(self):
        return [
            [name for name, keep in zip(names, kept) if keep]
            for names, kept in zip(get_env_attr(self.env, 'observation_names'), self._kept())
        ]

    @property
    def observation_space(self):
        return [
            spaces.Box(s.low[kept], s.high[kept], dtype=np.float32)
            for s, kept in zip(self.env.observation_space, self._kept())
        ]

    def observation(self, observations):
        return [[v for v, keep in zip(values, kept) if keep] for values, kept in zip(observations, self._kept())]


class _LargeValues(_Chosen):
    """The observations with an upper bound of 100 or more. The noisy load is one of them only with the event."""

    def _kept(self):
        return [s.high >= 100.0 for s in self.env.observation_space]


class _LargestValues(_Chosen):
    """The eight observations with the largest upper bound, always the same number."""

    def _kept(self):
        return [np.isin(np.arange(s.shape[0]), np.argsort(-s.high)[:8]) for s in self.env.observation_space]


@pytest.mark.parametrize('agent_class, kwargs, wrappers', [
    (SAC, {}, (_StepCount,)), (MARLISA, {'pca_compression': 0.1}, (_StepCount,)),
    (SAC, {}, (_Chosen, _StepCount)), (MARLISA, {'pca_compression': 0.1}, (_Chosen, _StepCount)),
    (SAC, {}, (_Chosen, _StepCountWithArrays)),
])
def test_learners_train_behind_a_wrapper_that_adds_an_unbounded_observation(tmp_path, agent_class, kwargs, wrappers):
    env = _env(tmp_path, 'non_shiftable_load')

    # Behind `_Chosen`, the environment has no unbounded observation except for the one of the user.
    for wrapper in wrappers:
        env = wrapper(env)

    agent = agent_class(env, **HYPERPARAMETERS, **kwargs)
    agent.learn(episodes=2)
    actions = [np.ravel(a) for row in agent.actions for a in row[:env.unwrapped.time_step]]
    assert np.isfinite(np.concatenate(actions)).all()
    env.close()


class _Reversed(ObservationWrapper):
    """A wrapper that changes the order of the observations."""

    @property
    def observation_names(self):
        return [names[::-1] for names in self.env.unwrapped.observation_names]

    @property
    def observation_space(self):
        return [spaces.Box(s.low[::-1], s.high[::-1], dtype=np.float32) for s in self.env.observation_space]

    def observation(self, observations):
        return [values[::-1] for values in observations]


class _LoadInWattHours(ObservationWrapper):
    """A wrapper that changes the unit of the noisy observation alone."""

    def _factors(self):
        return [
            np.where(np.array(names) == 'non_shiftable_load', 1000.0, 1.0)
            for names in self.env.unwrapped.observation_names
        ]

    @property
    def observation_space(self):
        return [
            spaces.Box((factors*s.low).astype('float32'), (factors*s.high).astype('float32'), dtype=np.float32)
            for factors, s in zip(self._factors(), self.env.observation_space)
        ]

    def observation(self, observations):
        return [list(factors*values) for factors, values in zip(self._factors(), observations)]


class _WithoutTheMonth(NormalizedObservationWrapper):
    """A subclass of a CityLearn wrapper that leaves out two observations."""

    def _kept(self):
        return [[i for i, n in enumerate(names) if not n.startswith('month')] for names in super().observation_names]

    @property
    def observation_names(self):
        return [[names[i] for i in kept] for names, kept in zip(super().observation_names, self._kept())]

    @property
    def observation_space(self):
        return [
            spaces.Box(s.low[kept], s.high[kept], dtype=np.float32)
            for s, kept in zip(super().observation_space, self._kept())
        ]

    def observation(self, observations):
        return [[values[i] for i in kept] for values, kept in zip(super().observation(observations), self._kept())]


class _FromMinusOneToOne(NormalizedObservationWrapper):
    """A subclass of a CityLearn wrapper with another scale."""

    @property
    def observation_space(self):
        return [spaces.Box(2.0*s.low - 1.0, 2.0*s.high - 1.0, dtype=np.float32) for s in super().observation_space]

    def observation(self, observations):
        return [[2.0*value - 1.0 for value in values] for values in super().observation(observations)]


@pytest.mark.parametrize('wrapper, central_agent', [
    (NormalizedObservationWrapper, False), (NormalizedObservationWrapper, True), (_Reversed, False),
    (_LoadInWattHours, False), (_WithoutTheMonth, False), (_FromMinusOneToOne, False),
])
def test_encoders_use_the_bounds_that_the_wrapped_environment_has_without_the_event(tmp_path, wrapper, central_agent):
    bounds = []

    for mode in ('noise', 'stuck'):
        env = wrapper(_env(tmp_path, 'non_shiftable_load', mode, 'Building_2', central_agent))
        space = env.observation_space
        assert any(np.isinf(s.high).any() for s in space) == (mode == 'noise')
        agent = SAC(env, **HYPERPARAMETERS)
        bounds.append([[(e.x_min, e.x_max) for e in row if hasattr(e, 'x_min')] for row in agent.encoders])
        # The environment reports the event as before.
        assert env.observation_space == space
        env.close()

    assert bounds[0] == bounds[1] and np.isfinite(np.concatenate(bounds[0])).all()


def test_a_learner_leaves_the_normalized_space_as_it_is(tmp_path):
    env = NormalizedObservationWrapper(_env(tmp_path, 'non_shiftable_load'))
    space = env.observation_space[0]
    SAC(env, **HYPERPARAMETERS)
    # The same object also keeps the random state of a space that the user seeded.
    assert env.observation_space[0] is space
    env.close()


class _OnlyWithTheEvent(ObservationWrapper):
    """A wrapper whose space depends on the infinite bound."""

    @property
    def observation_space(self):
        space = self.env.observation_space

        if not any(np.isinf(s.high).any() for s in space):
            raise RuntimeError('no infinite bound')

        return space

    def observation(self, observations):
        return observations


@pytest.mark.parametrize('wrapper, error, message', [
    (_OnlyWithTheEvent, RuntimeError, 'no infinite bound'),
    (_LargeValues, ValueError, 'SAC found no bounds .* other observations'),
    (_LargestValues, ValueError, 'SAC found no bounds .* other observations'),
])
def test_the_events_stay_active_after_an_error(tmp_path, wrapper, error, message):
    env = _env(tmp_path, 'non_shiftable_load')

    with pytest.raises(error, match=message):
        SAC(wrapper(env), **HYPERPARAMETERS)

    assert any(np.isinf(s.high).any() for s in env.observation_space)
    env.close()


@pytest.mark.parametrize('low, high, expected', [
    (-np.inf, np.inf, 'nominal'), (-3.0, np.inf, 'low'), (-np.inf, 3.0, 'high'), (1.0e6, np.inf, 'nominal'),
    (-np.inf, -3.0, 'nominal'),
])
def test_encoders_use_the_nominal_bounds_where_a_finite_bound_lies_beyond_them(tmp_path, low, high, expected):
    env = _env(tmp_path, 'non_shiftable_load', 'stuck')
    agent = SAC(env, **HYPERPARAMETERS)
    index = agent.observation_names[0].index('non_shiftable_load')
    nominal = agent.set_encoders()[0][index]
    space = agent.observation_space[0]
    lows, highs = space.low.copy(), space.high.copy()
    lows[index], highs[index] = low, high
    agent.observation_space = [spaces.Box(lows, highs, dtype=space.dtype), *agent.observation_space[1:]]

    encoder = agent.set_encoders()[0][index]
    assert encoder.x_min == (low if expected == 'low' else nominal.x_min)
    assert encoder.x_max == (high if expected == 'high' else nominal.x_max)
    env.close()
