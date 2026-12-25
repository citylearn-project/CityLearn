# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""SAC and MARLISA on an environment whose observation bounds a `noise` fault makes infinite."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('torch')
pytest.importorskip('sklearn')

from citylearn.agents.marlisa import MARLISA
from citylearn.agents.sac import SAC
from citylearn.citylearn import CityLearnEnv
from citylearn.wrappers import NormalizedObservationWrapper

DATASET = Path(__file__).resolve().parents[1] / 'data' / 'datasets' / 'citylearn_challenge_2022_phase_all_robustness'
HYPERPARAMETERS = dict(
    hidden_dimension=[8, 8], batch_size=4, replay_buffer_capacity=100, standardize_start_time_step=20,
    end_exploration_time_step=20,
)


def _env(tmp_path, target_feature, mode='noise'):
    schema = json.loads((DATASET / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(DATASET)
    events_file = tmp_path / f'{target_feature}_{mode}.csv'
    events_file.write_text(
        'event_id,module,target_type,target_id,target_feature,start_time_step,end_time_step,mode,std\n'
        f'event,observation,building,Building_1,{target_feature},10,12,{mode},{0.1 if mode == "noise" else ""}\n',
        encoding='utf-8',
    )
    schema['robustness']['events_file'] = str(events_file)
    return CityLearnEnv(
        schema, interface='flat', central_agent=False, buildings=['Building_1', 'Building_2'], episode_time_steps=40,
        random_seed=0,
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
