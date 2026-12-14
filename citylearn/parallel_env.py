"""Multi-agent CityLearn: one agent per community member through the PettingZoo Parallel API."""

from bisect import bisect_right
from typing import Any, Callable, Dict, Iterable, List, Literal, Mapping, Sequence, Tuple, Union

from gymnasium import Env, spaces
import numpy as np
import pandas as pd
from pettingzoo import ParallelEnv

from citylearn.building import Building
from citylearn.citylearn import CityLearnEnv

__all__ = ['CityLearnParallelEnv']

AgentID = str
DEPARTED_MEMBERS = ('mask', 'terminate')


class _PerBuildingCityLearnEnv(CityLearnEnv):
    """The simulation that :class:`CityLearnParallelEnv` runs: a `CityLearnEnv` with one agent per building.

    It returns one observation vector, action space and reward per building, in the order of `buildings`, as
    `CityLearnEnv(central_agent=False)` did up to CityLearn 3.x. It is private: use :class:`CityLearnParallelEnv`.
    """

    _CENTRAL_AGENT_LAYOUT = False


class CityLearnParallelEnv(ParallelEnv):
    r"""CityLearn with one agent per community member (building or household), as a PettingZoo ``ParallelEnv``.

    Agent IDs are the member (building) names. :py:meth:`observation_space` and :py:meth:`action_space` return each
    member's own space, so agents can have different spaces. :py:meth:`reset` and :py:meth:`step` return
    dictionaries keyed by agent ID. The simulation is the same as :py:class:`citylearn.citylearn.CityLearnEnv`'s,
    whose single agent controls every member: each member's reward comes from the same reward function, called with
    one value per member.

    With the flat interface, an agent observes its building's observation vector and acts with its building's
    action vector. With the entity interface, an agent observes a ``gymnasium.spaces.Dict`` with the district row,
    its own building row and the rows of its own assets, and acts on its own building and assets; see Notes. Equipment
    such as chargers, electric vehicles, batteries and deferrable appliances is not an agent.

    Parameters
    ----------
    schema: Union[str, Path, Mapping[str, Any]]
        Name of a CityLearn data set, path to a schema file or schema :code:`dict`, as for
        :py:class:`citylearn.citylearn.CityLearnEnv`.
    wrappers: Sequence[Callable], optional
        CityLearn Gymnasium wrappers, such as :py:class:`citylearn.wrappers.NormalizedObservationWrapper` or
        :py:class:`citylearn.wrappers.ClippedObservationWrapper`, applied in order to the per-building simulation
        before it is exposed as a ``ParallelEnv``. They see the per-building lists that the simulation returns, and
        need the flat interface.
    departed_members: {'mask', 'terminate'}, default: 'mask'
        How a dynamic topology shows a member that is not in the community, because it has not joined yet or has
        left: as an agent whose ``active`` flag is 0 (``'mask'``), or by ending its agent (``'terminate'``). See
        Notes. It changes only the agents' view; the simulation and KPIs are the same.
    **kwargs: Any
        Other :py:class:`citylearn.citylearn.CityLearnEnv` arguments, e.g. `buildings`, `episode_time_steps`,
        `reward_function`, `random_seed`, `interface` or `topology_mode`. `central_agent` is not accepted.

    Notes
    -----
    Observations are ``float32`` arrays, as the observation spaces declare; the simulation's unrounded values stay
    available in ``simulation.observations``. `truncations` become True for every agent at the end of the episode,
    after which :py:attr:`agents` is empty.

    **Entity interface.** An agent's observation has these keys, each a ``float32`` array with one row per entity
    and the columns of the simulation's entity table of the same name (``simulation.entity_specs['tables']``):

    * ``district``: the district row, shared by every agent (weather, prices, community totals).
    * ``building``: the member's own building row.
    * ``charger``, ``storage``, ``pv`` and ``deferrable_appliance``: one row per slot of that asset type.
    * ``connected_ev`` and ``incoming_ev``: one row per charger slot, with the electric vehicle plugged into, or
      arriving at, that charger (``incoming_ev`` only when the data set has arrival information).

    Every table except ``district`` and ``building`` comes with a ``<table>_mask`` of one value per slot: 1 if the
    slot holds an entity at this step, 0 otherwise, and a masked row is zeros. A member has as many slots as assets it
    can hold during the episode, so its spaces do not change; :py:meth:`entity_slots` names the asset of each slot.
    A table without slots is left out. An agent's action is a ``Dict`` with ``building`` (one row) and its
    ``charger`` and ``deferrable_appliance`` slots, with the action columns of ``simulation.entity_specs['actions']``;
    rows of empty slots are ignored. An action can also be the member's flat action vector, in the order of
    :py:attr:`action_names`, as the entity interface of :py:class:`citylearn.citylearn.CityLearnEnv` accepts.
    Observation bounds are the simulation's for each entity under a static topology, and unbounded under a dynamic
    one, whose future assets are not known in advance; the entity interface does not normalize observations.

    Every entity observation also has ``active``, one value: 1 while the member is in the community, 0 otherwise, in
    which case the observation holds only the district row and every mask is 0.

    **Dynamic topology** (``topology_mode='dynamic'``). Members join and leave the community during the episode.
    Assets that come and go inside a member only change that member's masks. The simulation, KPIs and district series
    keep the history of members that have left. `departed_members` sets how the agents see a member that is not in
    the community:

    * ``'mask'`` (default): :py:attr:`possible_agents` and :py:attr:`agents` hold every member that can take part in
      the episode, for the whole episode, as libraries with a fixed set of agents expect. While a member is not in
      the community, its ``active`` flag is 0, its reward is 0 and its action is ignored (it can be left out), and
      `terminations` and `truncations` stay False until the episode ends. A member that joins or comes back keeps its
      agent ID, with ``active`` 1 again.
    * ``'terminate'``: :py:attr:`agents` holds the members in the community. A member that leaves gets
      `terminations` True in the step that removes it, with a last observation whose ``active`` flag is 0, and leaves
      :py:attr:`agents`. A member that joins is in :py:attr:`agents` from the step that adds it, whose return holds
      its first observation and a reward of 0. Each stay of a member in the community (a stint) is its own agent,
      because PettingZoo does not let an agent come back: the member's name for its first stint in the simulation
      period (from `simulation_start_time_step` to `simulation_end_time_step`), then ``'<member>#2'``,
      ``'<member>#3'``... :py:attr:`possible_agents` holds every stint that the topology events allow, so a stint has
      the same ID in every episode, and every info has the member's name, ``member_id``, and its stint, ``stint``.
    """

    metadata = {'name': 'citylearn_parallel_v0', 'render_modes': ['none', 'during', 'end'], 'is_parallelizable': True}

    def __init__(
        self, schema: Any, *, wrappers: Sequence[Callable[[Env], Env]] = None,
        departed_members: Literal['mask', 'terminate'] = 'mask', **kwargs: Any,
    ):
        if 'central_agent' in kwargs:
            raise TypeError(
                'CityLearnParallelEnv has one agent per building and does not take central_agent. '
                'For one central agent, use citylearn.CityLearnEnv.'
            )

        _check_departed_members(departed_members)
        self._attach(_PerBuildingCityLearnEnv(schema, **kwargs), wrappers, departed_members)

    @classmethod
    def _from_simulation(
        cls, simulation: _PerBuildingCityLearnEnv, wrappers: Sequence[Callable[[Env], Env]] = None,
        departed_members: Literal['mask', 'terminate'] = 'mask',
    ) -> 'CityLearnParallelEnv':
        """A CityLearnParallelEnv over an existing per-building simulation, e.g. a community of MultiCommunityEnv."""

        env = cls.__new__(cls)
        env._attach(simulation, wrappers, departed_members)

        return env

    def _attach(
        self, simulation: _PerBuildingCityLearnEnv, wrappers: Sequence[Callable[[Env], Env]] = None,
        departed_members: str = 'mask',
    ):
        env: Env = simulation

        try:
            for wrapper in [] if wrappers is None else list(wrappers):
                env = wrapper(env)

            self._env = env
            self._simulation = simulation
            self.render_mode = simulation.render_mode
            self.departed_members = departed_members
            self._entity = _EntityAgentLayout(simulation) if simulation.interface == 'entity' else None
            members = [b.name for b in simulation.buildings] if self._entity is None else list(self._entity.members)
            # Under 'terminate', the time steps at which each member enters the community, which number its stints.
            self._entries = (
                _member_entries(simulation, members)
                if departed_members == 'terminate' and simulation.topology_mode == 'dynamic' else None
            )
            pairs = [
                (_stint_agent(member, stint), member)
                for member in members
                for stint in range(1, 1 + (1 if self._entries is None else max(1, len(self._entries[member]))))
            ]
            self.possible_agents: List[AgentID] = [agent for agent, _ in pairs]

            if len(set(self.possible_agents)) != len(self.possible_agents):
                raise ValueError(f'Building names must be unique to serve as agent IDs, got {self.possible_agents}.')

            self._member_of: Dict[AgentID, str] = dict(pairs)

        except Exception:
            simulation.close()
            raise

        self.agents: List[AgentID] = self._active_agents()
        self.observation_spaces: Dict[AgentID, spaces.Space] = {}
        self.action_spaces: Dict[AgentID, spaces.Space] = {}
        self._sync_spaces()

    # ------------------------------------------------------------------
    # PettingZoo API
    # ------------------------------------------------------------------

    def observation_space(self, agent: AgentID) -> spaces.Space:
        """Observation space of `agent`; the same object on every call."""

        return self.observation_spaces[agent]

    def action_space(self, agent: AgentID) -> spaces.Space:
        """Action space of `agent`; the same object on every call."""

        return self.action_spaces[agent]

    def reset(self, seed: int = None, options: Mapping[str, Any] = None) -> Tuple[Dict[AgentID, Any], Dict[AgentID, dict]]:
        """Reset the simulation and return each active agent's first observation and info."""

        observations, info = self._env.reset(seed=seed, options=options)

        return self._after_reset(observations, info)

    def step(self, actions: Mapping[AgentID, Any]) -> Tuple[
        Dict[AgentID, Any], Dict[AgentID, float], Dict[AgentID, bool], Dict[AgentID, bool], Dict[AgentID, dict]
    ]:
        """Apply one action per agent and advance the simulation by one control step.

        `actions` maps every agent in :py:attr:`agents` to an action in its :py:meth:`action_space`; the action of a
        member that is not in the community is ignored and can be left out.
        """

        acting = self._member_agents()
        observations, rewards, terminated, truncated, info = self._env.step(self._simulation_actions(actions))

        return self._transition(acting, observations, rewards, terminated, truncated, info)

    def _after_reset(self, observations: Any, info: Mapping[str, Any]) -> Tuple[Dict[AgentID, Any], Dict[AgentID, dict]]:
        if self._entity is not None:
            self._entity.reset()

        self.agents = self._active_agents()
        self._sync_spaces()
        current = self._member_agents()
        observations = self._observation_dict(observations, self.agents, current)

        return observations, self._info_dict(info, self.agents)

    def _reset_lists(self, seed: int = None, options: Mapping[str, Any] = None) -> Tuple[Any, dict]:
        """:py:meth:`reset` with the simulation's per-building lists, unrounded; used by the built-in agents."""

        observations, info = self._env.reset(seed=seed, options=options)

        if self._entity is not None:
            self._entity.reset()

        self.agents = self._active_agents()
        self._sync_spaces()

        return observations, info

    def _step_lists(self, actions: List[Any]) -> Tuple[Any, List[float], bool, bool, dict]:
        """:py:meth:`step` with the simulation's per-building lists, unrounded; used by the built-in agents."""

        if not self.agents:
            raise RuntimeError('The episode is over: call reset() before step().')

        observations, rewards, terminated, truncated, info = self._env.step(actions)
        self.agents = [] if terminated or truncated else self._active_agents()

        return observations, rewards, terminated, truncated, info

    def step_many(
        self, actions: Mapping[AgentID, Any], repeat_steps: int = 1, stop_on_done: bool = True, return_substeps: bool = False,
    ) -> Tuple[
        Dict[AgentID, Any], Dict[AgentID, float], Dict[AgentID, bool], Dict[AgentID, bool], Dict[AgentID, dict]
    ]:
        """Hold the same actions for up to `repeat_steps` steps, as :py:meth:`citylearn.citylearn.CityLearnEnv.step_many`.

        Not available with a dynamic topology, whose members can change between the steps: call :py:meth:`step`.
        """

        if self._simulation.topology_mode == 'dynamic':
            raise NotImplementedError(
                "step_many is not available with topology_mode='dynamic', whose members can change between the "
                'repeated steps: call step() once per step.'
            )

        acting = self._member_agents()
        observations, rewards, terminated, truncated, info = self._env.step_many(
            self._simulation_actions(actions),
            repeat_steps=repeat_steps,
            stop_on_done=stop_on_done,
            return_substeps=return_substeps,
        )

        if isinstance(info, Mapping) and 'substep_rewards' in info:
            info = dict(info)
            info['substep_rewards'] = [self._reward_dict(list(acting.values()), r) for r in info['substep_rewards']]

        return self._transition(acting, observations, rewards, terminated, truncated, info)

    def render(self):
        """Write the current step's render rows, as :py:meth:`citylearn.citylearn.CityLearnEnv.render`."""

        return self._env.render()

    def close(self):
        """Close the simulation and flush its exports."""

        return self._env.close()

    def state(self) -> np.ndarray:
        """Global state: every possible agent's last observation, flattened and concatenated in
        :py:attr:`possible_agents` order. Under the entity interface, an agent whose member is not in the community,
        or is in it as another stint, contributes an observation whose ``active`` flag is 0."""

        if self._entity is not None:
            observations = self._observation_dict(
                self._simulation.observations, self.possible_agents, self._member_agents(),
            )

            return np.concatenate([
                spaces.flatten(self.observation_spaces[a], observations[a]).astype('float32') for a in self.possible_agents
            ])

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
        """Active buildings, in agent order."""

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
    def observation_names(self) -> Dict[AgentID, Any]:
        """Names of each agent's observations: in vector order, as the wrappers return them, under the flat interface;
        the columns of each table of its observation under the entity interface."""

        if self._entity is not None:
            return {agent: self._entity.observation_columns(self._member_of[agent]) for agent in self.possible_agents}

        return dict(zip(self.possible_agents, self._wrapper_attr('observation_names')))

    @property
    def action_names(self) -> Dict[AgentID, List[str]]:
        """Names of the actions of each agent whose member is in the community, in the order of its flat action
        vector."""

        agents = self._member_agents()

        return {agents[b.name]: list(b.active_actions) for b in self._simulation.buildings}

    def entity_slots(self, agent: AgentID) -> Dict[str, List[Union[str, None]]]:
        """Under the entity interface, the canonical ID of the asset in each slot of `agent`'s asset tables, None for
        a slot no asset has used yet in this episode."""

        if self._entity is None:
            raise ValueError("entity_slots is only available with interface='entity'.")

        return self._entity.slot_ids(self._member_of[agent])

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

    def _active_agents(self) -> List[AgentID]:
        if self._simulation.terminated or self._simulation.truncated:
            return []

        if self.departed_members == 'mask':
            return list(self.possible_agents)

        return list(self._member_agents().values())

    def _member_agents(self) -> Dict[str, AgentID]:
        """The agent of every member in the community, in the order of the simulation's buildings."""

        members = [b.name for b in self._simulation.buildings]

        if self._entries is None:
            return {member: member for member in members}

        time_step = self._simulation.episode_tracker.episode_start_time_step + self._simulation.time_step

        return {member: _stint_agent(member, bisect_right(self._entries[member], time_step)) for member in members}

    def _wrapper_attr(self, name: str) -> Any:
        getter = getattr(self._env, 'get_wrapper_attr', None)

        return getter(name) if callable(getter) else getattr(self._env, name)

    def _sync_spaces(self):
        """Read the agents' spaces, keeping the cached objects of unchanged spaces."""

        if self._entity is not None:
            for agent in self.possible_agents:
                self.observation_spaces[agent] = self._entity.observation_spaces[self._member_of[agent]]
                self.action_spaces[agent] = self._entity.action_spaces[self._member_of[agent]]

            return

        for cache, current in ((self.observation_spaces, self._env.observation_space), (self.action_spaces, self._env.action_space)):
            current = list(current)

            if len(current) != len(self.possible_agents):
                raise RuntimeError('The simulation returned one space per building; the wrappers changed that count.')

            for agent, space in zip(self.possible_agents, current):
                cached = cache.get(agent)

                if cached is None or (cached is not space and not _same_space(cached, space)):
                    cache[agent] = space

    def _check_actions(self, actions: Mapping[AgentID, Any]):
        if not isinstance(actions, Mapping):
            raise TypeError(f'CityLearnParallelEnv.step expects a mapping of agent ID to action, got {type(actions).__name__}.')

        if not self.agents:
            raise RuntimeError('The episode is over: call reset() before step().')

        unknown = sorted(set(actions) - set(self.possible_agents), key=str)
        inactive = sorted((set(actions) & set(self.possible_agents)) - set(self.agents), key=str)
        missing = [a for a in self._member_agents().values() if a not in actions]

        if unknown:
            raise KeyError(f'Unknown agent ID(s) in actions: {unknown}. Agents are the building names: {self.possible_agents}.')

        if inactive:
            raise KeyError(f'Actions for agent(s) {inactive}, which are not active at this step; active agents: {self.agents}.')

        if missing:
            raise KeyError(f'Missing actions for agent(s) {missing}: every agent acts at every step.')

    def _simulation_actions(self, actions: Mapping[AgentID, Any]) -> Any:
        """The actions of the members in the community, as the simulation takes them."""

        self._check_actions(actions)
        member_actions = {member: actions[agent] for member, agent in self._member_agents().items()}

        if self._entity is not None:
            return self._entity.simulation_actions(member_actions)

        return [_as_action_vector(member_actions[b.name]) for b in self._simulation.buildings]

    def _actions_by_agent(self, actions: Sequence[Any]) -> Dict[AgentID, Any]:
        """One action per member in the community, in the order of the simulation's buildings, keyed by agent."""

        return dict(zip(self._member_agents().values(), actions))

    def _observation_dict(
        self, observations: Any, agents: Sequence[AgentID], current: Mapping[str, AgentID],
    ) -> Dict[AgentID, Any]:
        """Each of `agents`' observation; `current` maps every member in the community to its agent."""

        if self._entity is not None:
            # An agent whose member is not in the community, or is in it as another stint, sees itself as inactive.
            present = {a: self._member_of[a] for a in agents if current.get(self._member_of[a]) == a}
            absent = {a: self._member_of[a] for a in agents if a not in present}
            present_observations = self._entity.observations(observations, list(present.values()))
            absent_observations = self._entity.observations(observations, list(set(absent.values())), active=False)

            return {
                a: present_observations[present[a]] if a in present else absent_observations[absent[a]]
                for a in agents
            }

        observations = list(observations)

        return {
            agent: np.asarray(observation, dtype=getattr(self.observation_spaces[agent], 'dtype', None) or 'float32')
            for agent, observation in zip(self.possible_agents, observations)
        }

    def _reward_dict(self, agents: Sequence[AgentID], rewards: Iterable[Any]) -> Dict[AgentID, float]:
        rewards = list(rewards)

        if len(rewards) != len(agents):
            raise RuntimeError(f'The simulation returned {len(rewards)} rewards for {len(agents)} acting agents.')

        return {agent: float(reward) for agent, reward in zip(agents, rewards)}

    def _info_dict(self, info: Mapping[str, Any], agents: Sequence[AgentID]) -> Dict[AgentID, dict]:
        # Every agent gets its own dictionary with the step's shared information; under 'terminate', also its
        # member and stint.
        if self.departed_members == 'mask':
            return {agent: dict(info) for agent in agents}

        return {
            agent: {**info, 'member_id': self._member_of[agent], 'stint': _stint_number(agent, self._member_of[agent])}
            for agent in agents
        }

    def _transition(self, acting: Mapping[str, AgentID], observations, rewards, terminated, truncated, info):
        """The per-agent return of a step; `acting` maps every member that was in the community at the start of the
        step, and acted, to its agent."""

        terminated, truncated = bool(terminated), bool(truncated)
        current = self._member_agents()
        rewards = self._reward_dict(list(acting.values()), rewards)

        if self.departed_members == 'mask':
            agents = list(self.possible_agents)
            departed = set()

        else:
            departed = {agent for member, agent in acting.items() if current.get(member) != agent}
            agents = list(acting.values()) + [a for a in current.values() if a not in rewards]

        observations = self._observation_dict(observations, agents, current)
        rewards = {agent: rewards.get(agent, 0.0) for agent in agents}
        terminations = {agent: terminated or agent in departed for agent in agents}
        truncations = dict.fromkeys(agents, truncated)
        infos = self._info_dict(info, agents)
        self.agents = [] if terminated or truncated else self._active_agents()

        return observations, rewards, terminations, truncations, infos


class _EntityAgentLayout:
    """Splits the entity tables of the per-building simulation into one observation and one action per member; its
    spaces, slots, observations and actions are keyed by member (building) name.

    Each member has a fixed number of slots per asset table: the assets it has under a static topology, or every
    asset it can hold during the episode under a dynamic one. An asset keeps its slot for the whole episode; the
    slots are assigned again at every reset.
    """

    ASSET_TABLES = ('charger', 'storage', 'pv', 'deferrable_appliance')
    ACTION_ASSET_TABLES = ('charger', 'deferrable_appliance')
    EV_RELATIONS = (('connected_ev', 'charger_to_ev_connected'), ('incoming_ev', 'charger_to_ev_incoming'))

    def __init__(self, simulation: CityLearnEnv):
        self.simulation = simulation
        self.dynamic = simulation.topology_mode == 'dynamic'
        specs = simulation.entity_specs
        self.features = {name: list(table['features']) for name, table in specs['tables'].items()}
        self.action_features = {name: list(table['features']) for name, table in specs['actions'].items()}
        observation_space = simulation.observation_space
        self.ev_relations = [
            (key, edge) for key, edge in self.EV_RELATIONS if edge in observation_space['edges'].spaces
        ]
        self.members, capacity = self._members_and_capacity()
        self.capacity = capacity
        self._slots: Dict[AgentID, Dict[str, Dict[str, int]]] = {}
        self._topology_version = None
        self.reset()
        self.observation_spaces = {m: self._observation_space(m) for m in self.members}
        self.action_spaces = {m: self._action_space(m) for m in self.members}

    # Layout -------------------------------------------------------------

    def _members_and_capacity(self) -> Tuple[List[AgentID], Dict[AgentID, Dict[str, int]]]:
        """The members that can take part in the episode and the number of slots of each asset table."""

        if not self.dynamic:
            service = self._service()
            members = [b.name for b in self.simulation.buildings]
            capacity = {m: dict.fromkeys(self.ASSET_TABLES, 0) for m in members}

            for table, refs in self._refs(service).items():
                for ref in refs:
                    capacity[ref.building_name][table] += 1

            return members, capacity

        topology = self.simulation._topology_service
        structures = topology._initial_building_structures
        members = list(topology._initial_member_order)
        assets = {}

        for member in members:
            structure = structures[member]
            assets[member] = {
                'charger': len(structure.electric_vehicle_chargers or []),
                'deferrable_appliance': len(structure.deferrable_appliances or []),
            }

        end = self.simulation.episode_tracker.simulation_end_time_step

        for event in topology._events:
            if event.time_step > end:
                continue

            member = event.target_member_id

            if event.operation == 'add_member' and member not in assets:
                # A member that is not in the schema is a copy of its source member.
                members.append(member)
                assets[member] = dict(assets.get(event.source_member_id, {'charger': 0, 'deferrable_appliance': 0}))

            elif event.operation == 'add_asset' and event.target_asset_type in ('charger', 'deferrable_appliance'):
                counts = assets.setdefault(member, {'charger': 0, 'deferrable_appliance': 0})
                counts[event.target_asset_type] += 1

        # Any member can get a battery or PV during the episode.
        capacity = {m: {**assets[m], 'storage': 1, 'pv': 1} for m in members}

        return members, capacity

    def _service(self):
        service = self.simulation._entity_service
        service._ensure_initialized()

        return service

    @staticmethod
    def _refs(service) -> Dict[str, Sequence[Any]]:
        return {
            'charger': service._charger_refs,
            'storage': service._storage_refs,
            'pv': service._pv_refs,
            'deferrable_appliance': service._deferrable_appliance_refs,
        }

    def reset(self):
        self._slots = {m: {t: {} for t in self.ASSET_TABLES} for m in self.members}
        self._topology_version = None
        self._update_slots()

    def _update_slots(self):
        """Give a slot to every asset that has none yet; runs when the topology changes."""

        version = int(getattr(self.simulation, 'topology_version', 0))

        if version == self._topology_version:
            return

        service = self._service()
        self._rows: Dict[str, Dict[int, Tuple[AgentID, int]]] = {}

        for table, refs in self._refs(service).items():
            rows = {}

            for ref in refs:
                slots = self._slots[ref.building_name][table]

                if ref.global_id not in slots:
                    if len(slots) >= self.capacity[ref.building_name][table]:
                        raise RuntimeError(
                            f"Member '{ref.building_name}' has more {table} assets than the "
                            f"{self.capacity[ref.building_name][table]} slots its agent was given."
                        )

                    slots[ref.global_id] = len(slots)

                rows[ref.row] = (ref.building_name, slots[ref.global_id])

            self._rows[table] = rows

        self._building_rows = {name: row for row, name in enumerate(service._building_ids)}
        self._topology_version = version

    def slot_ids(self, agent: AgentID) -> Dict[str, List[Union[str, None]]]:
        ids = {}

        for table in self._observed_asset_tables(agent):
            names = [None] * self.capacity[agent][table]

            for global_id, slot in self._slots[agent][table].items():
                names[slot] = global_id

            ids[table] = names

        return ids

    def _observed_asset_tables(self, agent: AgentID) -> List[str]:
        return [t for t in self.ASSET_TABLES if self.capacity[agent][t] > 0 and t in self.features]

    # Spaces -------------------------------------------------------------

    def _bounds(self, space: spaces.Box, rows: Sequence[int], count: int) -> Tuple[np.ndarray, np.ndarray]:
        """Bounds of `count` slots: the simulation's rows `rows` under a static topology, unbounded otherwise."""

        columns = space.shape[1]

        if self.dynamic:
            return np.full((count, columns), -np.inf, dtype=np.float32), np.full((count, columns), np.inf, dtype=np.float32)

        low = np.zeros((count, columns), dtype=np.float32)
        high = np.zeros((count, columns), dtype=np.float32)

        for slot, row in enumerate(rows):
            low[slot], high[slot] = space.low[row], space.high[row]

        return low, high

    def _union_bounds(self, space: spaces.Box, count: int, observation: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Bounds of `count` slots that can hold any row of `space`: its smallest and largest bound per column.

        Observation bounds are unbounded under a dynamic topology, and so are the bounds of an empty table.
        """

        columns = space.shape[1]

        if (self.dynamic and observation) or space.shape[0] == 0:
            return np.full((count, columns), -np.inf, dtype=np.float32), np.full((count, columns), np.inf, dtype=np.float32)

        low = np.repeat(space.low.min(axis=0, keepdims=True), count, axis=0).astype(np.float32)
        high = np.repeat(space.high.max(axis=0, keepdims=True), count, axis=0).astype(np.float32)

        return low, high

    def _slot_rows(self, agent: AgentID, table: str) -> List[int]:
        rows = {slot: row for row, (owner, slot) in self._rows.get(table, {}).items() if owner == agent}

        return [rows[slot] for slot in sorted(rows)]

    def _observation_space(self, agent: AgentID) -> spaces.Dict:
        tables = self.simulation.observation_space['tables']
        building_row = self._building_rows.get(agent)
        items = {
            'district': spaces.Box(*self._bounds(tables['district'], [0], 1), dtype=np.float32),
            'building': spaces.Box(
                *self._bounds(tables['building'], [] if building_row is None else [building_row], 1), dtype=np.float32,
            ),
            'active': _mask_space(1),
        }

        for table in self._observed_asset_tables(agent):
            count = self.capacity[agent][table]
            items[table] = spaces.Box(*self._bounds(tables[table], self._slot_rows(agent, table), count), dtype=np.float32)
            items[f'{table}_mask'] = _mask_space(count)

            if table == 'charger':
                for key, _ in self.ev_relations:
                    items[key] = spaces.Box(*self._union_bounds(tables['ev'], count), dtype=np.float32)
                    items[f'{key}_mask'] = _mask_space(count)

        return spaces.Dict(items)

    def _action_space(self, agent: AgentID) -> spaces.Dict:
        tables = self.simulation.action_space['tables']
        building_row = self._building_rows.get(agent)
        items = {}

        if self.action_features.get('building'):
            space = tables['building']
            low, high = (
                self._union_bounds(space, 1, observation=False) if self.dynamic or building_row is None
                else self._bounds(space, [building_row], 1)
            )
            items['building'] = spaces.Box(*_finite_action_bounds(low, high), dtype=np.float32)

        for table in self.ACTION_ASSET_TABLES:
            count = self.capacity[agent][table]

            if count == 0 or not self.action_features.get(table):
                continue

            space = tables[table]
            low, high = (
                self._union_bounds(space, count, observation=False) if self.dynamic
                else self._bounds(space, self._slot_rows(agent, table), count)
            )
            items[table] = spaces.Box(*_finite_action_bounds(low, high), dtype=np.float32)

        return spaces.Dict(items)

    def observation_columns(self, agent: AgentID) -> Dict[str, List[str]]:
        columns = {}

        for key in self.observation_spaces[agent].spaces:
            if key.endswith('_mask') or key == 'active':
                continue

            table = 'ev' if key in dict(self.ev_relations) else key
            columns[key] = list(self.features[table])

        return columns

    # Observations -------------------------------------------------------

    def observations(
        self, payload: Mapping[str, Any], agents: Sequence[AgentID], active: bool = True,
    ) -> Dict[AgentID, Dict[str, np.ndarray]]:
        """Each member's observation from the simulation's entity payload. A member that is not in the community, or
        every member when `active` is False, gets only the district row, with the ``active`` flag and masks 0."""

        self._update_slots()
        tables = payload['tables']
        edges = payload.get('edges', {})
        observations = {}
        wanted = set()

        for agent in agents:
            space = self.observation_spaces[agent]
            observation = {key: np.zeros(box.shape, dtype=np.float32) for key, box in space.spaces.items()}
            observation['district'][0] = tables['district'][0]
            building_row = self._building_rows.get(agent) if active else None

            if building_row is not None:
                observation['building'][0] = tables['building'][building_row]
                observation['active'][0] = 1.0
                wanted.add(agent)

            observations[agent] = observation

        for table in self.ASSET_TABLES:
            for row, (owner, slot) in self._rows.get(table, {}).items():
                if owner not in wanted or table not in observations[owner]:
                    continue

                observation = observations[owner]
                observation[table][slot] = tables[table][row]
                observation[f'{table}_mask'][slot] = 1.0

                if table != 'charger':
                    continue

                for key, edge in self.ev_relations:
                    mask = edges.get(f'{edge}_mask')

                    if mask is not None and mask[row] > 0.5:
                        observation[key][slot] = tables['ev'][int(edges[edge][row][1])]
                        observation[f'{key}_mask'][slot] = 1.0

        return observations

    # Actions ------------------------------------------------------------

    def simulation_actions(self, actions: Mapping[AgentID, Any]) -> List[List[float]]:
        """One flat action vector per active member, in `simulation.buildings` order, as the simulation takes them.

        An action table cell is read as the action of the same name, at full precision, so a table and the flat
        vector with the same values act the same.
        """

        self._update_slots()
        service = self._service()
        vectors = []

        for index, building in enumerate(self.simulation.buildings):
            action = actions[building.name]

            if not isinstance(action, Mapping):
                vectors.append(_as_action_vector(action))
                continue

            tables = {
                table: np.asarray(value, dtype=np.float64).reshape(-1, max(len(self.action_features.get(table, [])), 1))
                for table, value in action.items()
            }
            vector = []

            for name in building.active_actions:
                location = None

                if name in service._building_action_col_by_name:
                    location = ('building', 0, service._building_action_col_by_name[name])

                else:
                    for table, rows in (
                        ('charger', service._charger_row_by_ev_action_name),
                        ('deferrable_appliance', service._deferrable_appliance_row_by_action_name),
                    ):
                        row = rows.get((index, name))

                        if row is not None and row >= 0:
                            location = (table, self._rows[table][row][1], 0)
                            break

                table, slot, column = (None, 0, 0) if location is None else location
                values = tables.get(table)
                vector.append(0.0 if values is None else float(values[slot, column]))

            vectors.append(vector)

        return vectors


def _check_departed_members(value: Any):
    if value not in DEPARTED_MEMBERS:
        raise ValueError(f'departed_members must be one of {list(DEPARTED_MEMBERS)}, got {value!r}.')


def _stint_agent(member: str, stint: int) -> AgentID:
    """The agent ID of a member's `stint`-th stay in the community: its name, then '<member>#2', '<member>#3'..."""

    return member if stint <= 1 else f'{member}#{stint}'


def _stint_number(agent: AgentID, member: str) -> int:
    return 1 if agent == member else int(agent[len(member) + 1:])


def _member_entries(simulation: CityLearnEnv, members: Sequence[str]) -> Dict[str, List[int]]:
    """The time steps, in the data set's timeline, at which each member enters the community during the simulation
    period: its start for a member that is in the community then, and every applied ``add_member`` event after it.

    It replays the topology events as the simulation applies them: events up to `simulation_start_time_step` set the
    community at its start, and ``add_member`` and ``remove_member`` only change a member that is out, or in.
    """

    topology = simulation._topology_service
    tracker = simulation.episode_tracker
    start, end = tracker.simulation_start_time_step, tracker.simulation_end_time_step
    active = set(topology._initial_active_member_ids)
    entries = {member: [] for member in members}
    started = False

    for event in [*topology._events, None]:
        if not started and (event is None or event.time_step > start):
            for member in active:
                entries[member].append(start)

            started = True

        if event is None or event.time_step > end:
            break

        member = event.target_member_id

        if event.operation == 'add_member' and member not in active:
            active.add(member)

            if started:
                entries[member].append(event.time_step)

        elif event.operation == 'remove_member':
            active.discard(member)

    return entries


def _mask_space(count: int) -> spaces.Box:
    return spaces.Box(low=np.zeros(count, dtype=np.float32), high=np.ones(count, dtype=np.float32), dtype=np.float32)


def _finite_action_bounds(low: np.ndarray, high: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Action bounds that can be sampled: [-1, 1] where the simulation has no row to take them from."""

    unknown = ~(np.isfinite(low) & np.isfinite(high))

    return np.where(unknown, -1.0, low).astype(np.float32), np.where(unknown, 1.0, high).astype(np.float32)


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
