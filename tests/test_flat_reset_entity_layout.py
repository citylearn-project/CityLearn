# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""The flat interface builds the entity layout only when something reads it."""

from pathlib import Path

import numpy as np
import pytest

from citylearn.agents.baseline import BusinessAsUsualAgent
from citylearn.citylearn import CityLearnEnv
from citylearn.internal import entity_layout
from private_access import entity_service

SCHEMA = (
    Path(__file__).resolve().parents[1] / 'data' / 'datasets' / 'citylearn_challenge_2022_phase_all_plus_evs'
    / 'schema.json'
)


def _env(interface='flat'):
    return CityLearnEnv(SCHEMA, interface=interface, episode_time_steps=8, random_seed=0)


@pytest.mark.parametrize('interface, builds', [('flat', 0), ('entity', 1)])
def test_reset_builds_the_layout_only_for_the_entity_interface(monkeypatch, interface, builds):
    env = _env(interface)
    calls = []
    build_specs = entity_layout.build_specs
    monkeypatch.setattr(entity_layout, 'build_specs', lambda service: calls.append(1) or build_specs(service))
    env.reset()
    assert len(calls) == builds
    env.close()


def test_a_layout_built_during_a_flat_episode_equals_one_built_at_its_start():
    layouts = []

    for first_read in (0, 5):
        env = _env()
        env.reset()

        for time_step in range(6):
            if time_step == first_read:
                env.entity_specs
            env.step([space.high.tolist() for space in env.action_space])

        payload = entity_service(env).observation_payload()
        layouts.append((env.entity_specs, payload['tables']))
        env.close()

    (specs, tables), (late_specs, late_tables) = layouts
    assert specs == late_specs
    np.testing.assert_equal(late_tables, tables)


def test_a_rule_baseline_acts_alike_on_both_interfaces_after_a_reset():
    runs = []

    for interface in ('flat', 'entity'):
        env = _env(interface)
        agent = BusinessAsUsualAgent(env)
        actions = []

        for _ in range(2):
            observations, _ = env.reset()

            while not (env.terminated or env.truncated):
                actions.append(agent.predict(observations))
                observations, *_ = env.step(actions[-1])

        runs.append(actions)
        env.close()

    assert np.any(np.concatenate([np.ravel(a) for step in runs[0] for a in step]) > 0.0)
    assert runs[0] == runs[1]
