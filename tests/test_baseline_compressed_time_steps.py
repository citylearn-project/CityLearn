# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""The rule baselines read the load of a control step that is shorter than the dataset step."""

import json
from pathlib import Path

import numpy as np
import pytest

from citylearn.agents.baseline import BusinessAsUsualAgent, RBCMarketPolicy, RBCSmartPolicy
from citylearn.citylearn import CityLearnEnv

DATASET = Path(__file__).resolve().parents[1] / 'data' / 'datasets' / 'citylearn_challenge_2022_phase_1'


def _env(**kwargs):
    schema = json.loads((DATASET / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(DATASET)
    schema.update(kwargs)

    if schema['seconds_per_time_step'] != 3600:
        schema['time_step_ratio_mode'] = 'compress'

    return CityLearnEnv(schema, episode_time_steps=49, random_seed=0)


@pytest.mark.parametrize('seconds_per_time_step', [3600, 900])
def test_engine_load_power_is_the_power_of_the_control_step(seconds_per_time_step):
    env = _env(seconds_per_time_step=seconds_per_time_step)
    agent = BusinessAsUsualAgent(env)
    observations, _ = env.reset()
    agent.reset()
    observed = {}
    predict = agent._engine.predict
    agent._engine.predict = lambda values: observed.update(values=values) or predict(values)

    for _ in range(12):
        actions = agent.predict(observations)
        engine_loads_kw = [
            agent._engine._get_load_power(vector, obs_map)
            for vector, obs_map in zip(observed['values'], agent._engine._obs_index)
        ]

        # The observation at step t describes the settled step t - 1.
        if env.time_step > 0:
            loads_kwh = [b.non_shiftable_load_electricity_consumption[env.time_step - 1] for b in env.buildings]
            np.testing.assert_allclose(engine_loads_kw, np.divide(loads_kwh, seconds_per_time_step/3600.0), rtol=1e-5)

        observations, *_ = env.step(actions)

    env.close()


@pytest.mark.parametrize('agent_class', [BusinessAsUsualAgent, RBCSmartPolicy, RBCMarketPolicy])
def test_battery_stores_the_same_energy_with_and_without_measured_powers(agent_class):
    charged = []

    for bundles in ({}, {'entity_core_electrical': True}):
        env = _env(seconds_per_time_step=900, observation_bundles=bundles)
        agent = agent_class(env)
        observations, _ = env.reset()

        while not (env.terminated or env.truncated):
            observations, *_ = env.step(agent.predict(observations))

        charged.append([
            float(np.clip(b.electrical_storage_electricity_consumption[:env.time_step], 0.0, None).sum())
            for b in env.buildings
        ])
        env.close()

    assert sum(charged[0]) > 1.0
    np.testing.assert_allclose(*charged, rtol=1e-4)
