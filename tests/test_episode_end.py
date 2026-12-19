# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""The end of an episode is a time limit, reported as truncation by default (#435)."""

from pathlib import Path

import numpy as np
import pytest

from citylearn.agents.base import Agent
from citylearn.citylearn import CityLearnEnv
from citylearn.multi_community import MultiCommunityEnv

SCHEMA = Path(__file__).resolve().parent / "data/minute_ev_demo/schema.json"


def _env(**kwargs) -> CityLearnEnv:
    return CityLearnEnv(str(SCHEMA), central_agent=True, episode_time_steps=4, random_seed=0, **kwargs)


def _zero(env: CityLearnEnv):
    return [np.zeros(env.action_space[0].shape[0], dtype="float32")]


def _run(env: CityLearnEnv):
    env.reset(seed=0)
    flags = []
    terminated = truncated = False
    while not (terminated or truncated):
        _, _, terminated, truncated, _ = env.step(_zero(env))
        flags.append((terminated, truncated))
    return flags


def test_default_episode_end_is_reported_as_truncation():
    env = _env()
    try:
        flags = _run(env)
        assert flags[:-1] == [(False, False)] * (len(flags) - 1)
        assert flags[-1] == (False, True)
        # The properties: `done` and the legacy `terminated` say the episode is over; `truncated` says why.
        assert env.done and env.terminated and env.truncated
        with pytest.raises(RuntimeError, match="reset"):
            env.step(_zero(env))
    finally:
        env.close()


def test_step_many_reports_the_same_end_flags():
    env = _env()
    try:
        env.reset(seed=0)
        _, _, terminated, truncated, _ = env.step_many(_zero(env), repeat_steps=10)
        assert (terminated, truncated) == (False, True)
    finally:
        env.close()


class _RecordingAgent(Agent):
    def __init__(self, env, **kwargs):
        super().__init__(env, **kwargs)
        self.flags = []

    def update(self, *args, terminated=None, truncated=None, **kwargs):
        self.flags.append((terminated, truncated))


def test_agent_learn_passes_the_truncation_to_update():
    env = _env()
    try:
        agent = _RecordingAgent(env)
        agent.learn(episodes=1)
        assert agent.flags[-1] == (False, True)
        assert all(flag == (False, False) for flag in agent.flags[:-1])
    finally:
        env.close()


def _community(community_id, **env_kwargs):
    kwargs = {"central_agent": True, "episode_time_steps": 2, "render_mode": "none", "random_seed": 0}
    kwargs.update(env_kwargs)
    return {"community_id": community_id, "schema": str(SCHEMA), "env_kwargs": kwargs}


def test_multi_community_follows_the_children():
    env = MultiCommunityEnv(communities=[_community("a"), _community("b")])
    try:
        env.reset(seed=0)
        actions = {
            community_id: [np.zeros(child.action_space[0].shape[0], dtype="float32")]
            for community_id, child in env.envs.items()
        }
        _, _, terminated, truncated, info = env.step(actions)
        assert (terminated, truncated) == (False, True)
        assert env.done and env.terminated and env.truncated
        assert info["truncated_by_community"] == {"a": True, "b": True}
    finally:
        env.close()
