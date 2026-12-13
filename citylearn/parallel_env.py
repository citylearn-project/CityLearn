"""Multi-agent CityLearn: one agent per building through the PettingZoo Parallel API."""

from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Tuple, Union

from gymnasium import Env, spaces
import numpy as np
import pandas as pd
from pettingzoo import ParallelEnv

from citylearn.building import Building
from citylearn.citylearn import CityLearnEnv

__all__ = ['CityLearnParallelEnv']

AgentID = str


class _UnsupportedLayoutError(ValueError):
    """The schema needs the entity interface or a dynamic topology, which CityLearnParallelEnv does not support yet."""


class _PerBuildingCityLearnEnv(CityLearnEnv):
    """The simulation that :class:`CityLearnParallelEnv` runs: a `CityLearnEnv` with one agent per building.

    It returns one observation vector, action space and reward per building, in the order of `buildings`, as
    `CityLearnEnv(central_agent=False)` did up to CityLearn 3.x. It is private: use :class:`CityLearnParallelEnv`.
    """

    _CENTRAL_AGENT_LAYOUT = False


class CityLearnParallelEnv(ParallelEnv):
    r"""CityLearn with one agent per building, as a PettingZoo ``ParallelEnv``.

    Every agent acts at every step. Agent IDs are the building names, in the order of :py:attr:`buildings`.
    :py:meth:`observation_space` and :py:meth:`action_space` return each building's own space, so agents can have
    different spaces. :py:meth:`reset` and :py:meth:`step` return dictionaries keyed by agent ID. The simulation is
    the same as :py:class:`citylearn.citylearn.CityLearnEnv`'s, whose single agent controls every building: each
    building's reward comes from the same reward function, called with one value per building.

    Parameters
    ----------
    schema: Union[str, Path, Mapping[str, Any]]
        Name of a CityLearn data set, path to a schema file or schema :code:`dict`, as for
        :py:class:`citylearn.citylearn.CityLearnEnv`.
    wrappers: Sequence[Callable], optional
        CityLearn Gymnasium wrappers, such as :py:class:`citylearn.wrappers.NormalizedObservationWrapper` or
        :py:class:`citylearn.wrappers.ClippedObservationWrapper`, applied in order to the per-building simulation
        before it is exposed as a ``ParallelEnv``. They see the per-building lists that the simulation returns.
    **kwargs: Any
        Other :py:class:`citylearn.citylearn.CityLearnEnv` arguments, e.g. `buildings`, `episode_time_steps`,
        `reward_function` or `random_seed`. `central_agent` is not accepted.

    Notes
    -----
    Only the flat interface with a static topology is supported: `interface='entity'` and `topology_mode='dynamic'`
    raise a ``ValueError``. Observations are ``float32`` arrays, as the observation spaces declare; the simulation's
    unrounded values stay available in ``simulation.observations``. `terminations` are always False and
    `truncations` become True for every agent at the end of the episode, after which :py:attr:`agents` is empty.
    """

    metadata = {'name': 'citylearn_parallel_v0', 'render_modes': ['none', 'during', 'end'], 'is_parallelizable': True}

    def __init__(self, schema: Any, *, wrappers: Sequence[Callable[[Env], Env]] = None, **kwargs: Any):
        if 'central_agent' in kwargs:
            raise TypeError(
                'CityLearnParallelEnv has one agent per building and does not take central_agent. '
                'For one central agent, use citylearn.CityLearnEnv.'
            )

        simulation = _PerBuildingCityLearnEnv(schema, **kwargs)
        self._require_supported_layout(simulation)
        env: Env = simulation

        for wrapper in [] if wrappers is None else list(wrappers):
            env = wrapper(env)

        self._env = env
        self._simulation = simulation
        self.render_mode = simulation.render_mode
        self.possible_agents: List[AgentID] = [b.name for b in simulation.buildings]

        if len(set(self.possible_agents)) != len(self.possible_agents):
            raise ValueError(f'Building names must be unique to serve as agent IDs, got {self.possible_agents}.')

        self.agents: List[AgentID] = list(self.possible_agents)
        self.observation_spaces: Dict[AgentID, spaces.Space] = {}
        self.action_spaces: Dict[AgentID, spaces.Space] = {}
        self._sync_spaces()

    @staticmethod
    def _require_supported_layout(simulation: CityLearnEnv):
        # TODO(4.x): support the entity interface and dynamic topologies, whose agents join and leave the episode.
        if simulation.interface != 'flat' or simulation.topology_mode != 'static':
            interface, topology_mode = simulation.interface, simulation.topology_mode
            simulation.close()
            raise _UnsupportedLayoutError(
                f"CityLearnParallelEnv supports interface='flat' with topology_mode='static' only, got "
                f"interface='{interface}' and topology_mode='{topology_mode}'. Several bundled datasets, such as "
                "pt_rec_* and the three-phase demos, default to the entity interface: pass interface='flat'. "
                "Entity tables and dynamic topologies, whose agents change during an episode, are available with one "
                "central agent in citylearn.CityLearnEnv."
            )

    # ------------------------------------------------------------------
    # PettingZoo API
    # ------------------------------------------------------------------

    def observation_space(self, agent: AgentID) -> spaces.Space:
        """Observation space of `agent`'s building; the same object on every call."""

        return self.observation_spaces[agent]

    def action_space(self, agent: AgentID) -> spaces.Space:
        """Action space of `agent`'s building; the same object on every call."""

        return self.action_spaces[agent]

    def reset(self, seed: int = None, options: Mapping[str, Any] = None) -> Tuple[Dict[AgentID, np.ndarray], Dict[AgentID, dict]]:
        """Reset the simulation and return each agent's first observation and info."""

        observations, info = self._env.reset(seed=seed, options=options)
        self.agents = list(self.possible_agents)
        self._sync_spaces()

        return self._observation_dict(observations), self._info_dict(info)

    def step(self, actions: Mapping[AgentID, Any]) -> Tuple[
        Dict[AgentID, np.ndarray], Dict[AgentID, float], Dict[AgentID, bool], Dict[AgentID, bool], Dict[AgentID, dict]
    ]:
        """Apply one action per agent and advance the simulation by one control step.

        `actions` maps every agent in :py:attr:`agents` to an action in its :py:meth:`action_space`.
        """

        observations, rewards, terminated, truncated, info = self._env.step(self._action_list(actions))

        return self._transition(observations, rewards, terminated, truncated, info)

    def _reset_lists(self, seed: int = None, options: Mapping[str, Any] = None) -> Tuple[List[List[float]], dict]:
        """:py:meth:`reset` with the simulation's per-building lists, unrounded; used by the built-in agents."""

        observations, info = self._env.reset(seed=seed, options=options)
        self.agents = list(self.possible_agents)
        self._sync_spaces()

        return observations, info

    def _step_lists(self, actions: List[Any]) -> Tuple[List[List[float]], List[float], bool, bool, dict]:
        """:py:meth:`step` with the simulation's per-building lists, unrounded; used by the built-in agents."""

        if not self.agents:
            raise RuntimeError('The episode is over: call reset() before step().')

        observations, rewards, terminated, truncated, info = self._env.step(actions)

        if terminated or truncated:
            self.agents = []

        return observations, rewards, terminated, truncated, info

    def step_many(
        self, actions: Mapping[AgentID, Any], repeat_steps: int = 1, stop_on_done: bool = True, return_substeps: bool = False,
    ) -> Tuple[
        Dict[AgentID, np.ndarray], Dict[AgentID, float], Dict[AgentID, bool], Dict[AgentID, bool], Dict[AgentID, dict]
    ]:
        """Hold the same actions for up to `repeat_steps` steps, as :py:meth:`citylearn.citylearn.CityLearnEnv.step_many`."""

        observations, rewards, terminated, truncated, info = self._env.step_many(
            self._action_list(actions),
            repeat_steps=repeat_steps,
            stop_on_done=stop_on_done,
            return_substeps=return_substeps,
        )

        if isinstance(info, Mapping) and 'substep_rewards' in info:
            info = dict(info)
            info['substep_rewards'] = [self._reward_dict(r) for r in info['substep_rewards']]

        return self._transition(observations, rewards, terminated, truncated, info)

    def render(self):
        """Write the current step's render rows, as :py:meth:`citylearn.citylearn.CityLearnEnv.render`."""

        return self._env.render()

    def close(self):
        """Close the simulation and flush its exports."""

        return self._env.close()

    def state(self) -> np.ndarray:
        """Global state: every agent's observation, concatenated in :py:attr:`possible_agents` order."""

        observations = self._env.unwrapped.observations if self._env is self._simulation else None

        if observations is None:
            raise NotImplementedError('state() is only available without wrappers.')

        return np.concatenate([np.asarray(o, dtype='float32').reshape(-1) for o in observations])

    # ------------------------------------------------------------------
    # CityLearn conveniences
    # ------------------------------------------------------------------

    @property
    def simulation(self) -> CityLearnEnv:
        """The underlying simulation, without wrappers: buildings, KPIs, metadata and per-building lists."""

        return self._simulation

    @property
    def buildings(self) -> List[Building]:
        """Buildings in agent order."""

        return self._simulation.buildings

    @property
    def time_step(self) -> int:
        """Current time step of the simulation."""

        return self._simulation.time_step

    @property
    def time_steps(self) -> int:
        """Number of time steps in the current episode."""

        return self._simulation.time_steps

    @property
    def terminated(self) -> bool:
        """Whether the episode is over, as :py:attr:`citylearn.citylearn.CityLearnEnv.terminated`."""

        return self._simulation.terminated

    @property
    def truncated(self) -> bool:
        """Whether the episode ended at its time limit, as :py:attr:`citylearn.citylearn.CityLearnEnv.truncated`."""

        return self._simulation.truncated

    @property
    def observation_names(self) -> Dict[AgentID, List[str]]:
        """Names of each agent's observations, in vector order, as the wrappers return them."""

        return dict(zip(self.possible_agents, self._wrapper_attr('observation_names')))

    @property
    def action_names(self) -> Dict[AgentID, List[str]]:
        """Names of each agent's actions, in vector order."""

        return dict(zip(self.possible_agents, self._simulation.action_names))

    def evaluate(self, **kwargs) -> pd.DataFrame:
        """KPIs of the episode, as :py:meth:`citylearn.citylearn.CityLearnEnv.evaluate`."""

        return self._simulation.evaluate(**kwargs)

    def evaluate_v2(self, **kwargs) -> pd.DataFrame:
        """KPIs of the episode, as :py:meth:`citylearn.citylearn.CityLearnEnv.evaluate_v2`."""

        return self._simulation.evaluate_v2(**kwargs)

    def scorecard(self, *args, **kwargs) -> pd.DataFrame:
        """Default KPI selection, as :py:meth:`citylearn.citylearn.CityLearnEnv.scorecard`."""

        return self._simulation.scorecard(*args, **kwargs)

    def get_metadata(self) -> Mapping[str, Any]:
        """Simulation metadata, as :py:meth:`citylearn.citylearn.CityLearnEnv.get_metadata`."""

        return self._simulation.get_metadata()

    def load_agent(self, agent: Union[str, type] = None, **kwargs: Any) -> Any:
        """Agent defined by `agent` or the schema, initialized on this environment, as
        :py:meth:`citylearn.citylearn.CityLearnEnv.load_agent`."""

        kwargs.setdefault('env', self)

        return self._simulation.load_agent(agent, **kwargs)

    def __str__(self) -> str:
        return f'CityLearnParallelEnv({len(self.possible_agents)} agents)'

    # ------------------------------------------------------------------
    # Conversions between agent dictionaries and the simulation's lists
    # ------------------------------------------------------------------

    def _wrapper_attr(self, name: str) -> Any:
        getter = getattr(self._env, 'get_wrapper_attr', None)

        return getter(name) if callable(getter) else getattr(self._env, name)

    def _sync_spaces(self):
        """Read the agents' spaces from the simulation, keeping the cached objects of unchanged spaces."""

        for cache, current in ((self.observation_spaces, self._env.observation_space), (self.action_spaces, self._env.action_space)):
            current = list(current)

            if len(current) != len(self.possible_agents):
                raise RuntimeError('The simulation returned one space per building; the wrappers changed that count.')

            for agent, space in zip(self.possible_agents, current):
                cached = cache.get(agent)

                if cached is None or (cached is not space and not _same_space(cached, space)):
                    cache[agent] = space

    def _action_list(self, actions: Mapping[AgentID, Any]) -> List[List[float]]:
        if not isinstance(actions, Mapping):
            raise TypeError(f'CityLearnParallelEnv.step expects a mapping of agent ID to action, got {type(actions).__name__}.')

        if not self.agents:
            raise RuntimeError('The episode is over: call reset() before step().')

        unknown = sorted(set(actions) - set(self.possible_agents), key=str)
        missing = [a for a in self.agents if a not in actions]

        if unknown:
            raise KeyError(f'Unknown agent ID(s) in actions: {unknown}. Agents are the building names: {self.possible_agents}.')

        if missing:
            raise KeyError(f'Missing actions for agent(s) {missing}: every agent acts at every step.')

        return [_as_action_vector(actions[agent]) for agent in self.possible_agents]

    def _observation_dict(self, observations: Iterable[Any]) -> Dict[AgentID, np.ndarray]:
        observations = list(observations)

        return {
            agent: np.asarray(observation, dtype=getattr(self.observation_spaces[agent], 'dtype', None) or 'float32')
            for agent, observation in zip(self.possible_agents, observations)
        }

    def _reward_dict(self, rewards: Iterable[Any]) -> Dict[AgentID, float]:
        return {agent: float(reward) for agent, reward in zip(self.possible_agents, rewards)}

    def _info_dict(self, info: Mapping[str, Any]) -> Dict[AgentID, dict]:
        # Every agent gets its own dictionary with the step's shared information.
        return {agent: dict(info) for agent in self.possible_agents}

    def _transition(self, observations, rewards, terminated, truncated, info):
        terminated, truncated = bool(terminated), bool(truncated)
        observations = self._observation_dict(observations)
        rewards = self._reward_dict(rewards)
        terminations = dict.fromkeys(self.possible_agents, terminated)
        truncations = dict.fromkeys(self.possible_agents, truncated)
        infos = self._info_dict(info)

        if terminated or truncated:
            self.agents = []

        return observations, rewards, terminations, truncations, infos


def _as_action_vector(action: Any) -> List[float]:
    """An agent's action as the flat list of numbers that the simulation expects."""

    if isinstance(action, np.generic):
        return [action.item()]

    if np.ndim(action) == 0:
        return [action]

    return np.asarray(action).reshape(-1).tolist()


def _same_space(a: spaces.Space, b: spaces.Space) -> bool:
    try:
        return bool(a == b)

    except (TypeError, ValueError):
        return False
