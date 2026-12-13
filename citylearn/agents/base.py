import functools
import logging
from typing import Any, List, Mapping, Tuple
from gymnasium import spaces
import numpy as np
from citylearn.base import Environment
from citylearn.citylearn import CityLearnEnv

LOGGER = logging.getLogger(__name__)


def get_env_attr(env, name: str):
    """Read an attribute from the outermost wrapper that defines it, else from the base environment.

    Gymnasium 1.x removed implicit attribute forwarding through wrappers; ``get_wrapper_attr`` replaces it
    (older gymnasium versions forward attributes through ``Wrapper.__getattr__``).
    """

    getter = getattr(env, 'get_wrapper_attr', None)
    return getter(name) if callable(getter) else getattr(env, name)


def parallel_env(env):
    """The :py:class:`citylearn.parallel_env.CityLearnParallelEnv` behind `env`, or None for a `CityLearnEnv`."""

    from citylearn.parallel_env import CityLearnParallelEnv

    unwrapped = getattr(env, 'unwrapped', env)

    return unwrapped if isinstance(unwrapped, CityLearnParallelEnv) else None


def simulation_env(env) -> CityLearnEnv:
    """The `CityLearnEnv` simulation behind `env`: ``env.unwrapped``, or the per-building simulation of a
    :py:class:`citylearn.parallel_env.CityLearnParallelEnv`."""

    parallel = parallel_env(env)

    return env.unwrapped if parallel is None else parallel.simulation


def _accept_agent_mappings(predict):
    """Let `predict` take the per-agent observation dictionary of a CityLearnParallelEnv and return actions keyed
    by agent ID; the agents themselves work with one list entry per building, in agent order."""

    if getattr(predict, '_accepts_agent_mappings', False):
        return predict

    @functools.wraps(predict)
    def wrapper(self, observations, *args, **kwargs):
        parallel = parallel_env(self.env) if isinstance(observations, Mapping) else None

        if parallel is None or not set(observations) <= set(parallel.possible_agents):
            # A list, or the entity payload of the simulation.
            return predict(self, observations, *args, **kwargs)

        if is_entity_interface(parallel):
            # The agents read the simulation's entity payload and return one flat vector per active member, which
            # CityLearnParallelEnv also takes.
            actions = predict(self, parallel.simulation.observations, *args, **kwargs)

            return dict(zip([b.name for b in parallel.buildings], actions))

        agents = parallel.possible_agents
        actions = predict(self, [list(map(float, observations[a])) for a in agents], *args, **kwargs)

        return dict(zip(agents, actions))

    wrapper._accepts_agent_mappings = True

    return wrapper


class _ParallelListAdapter:
    """Steps a (PettingZoo-wrapped) CityLearnParallelEnv with the per-building lists the agents use."""

    def __init__(self, env, parallel):
        if is_entity_interface(parallel):
            raise TypeError(
                'The built-in agents step a CityLearnParallelEnv on the entity interface through its simulation: '
                'pass the CityLearnParallelEnv itself, not a PettingZoo wrapper around it.'
            )

        self.env = env
        self.agents = list(parallel.possible_agents)

    def reset(self) -> Tuple[List[List[float]], dict]:
        observations, infos = self.env.reset()

        return [list(map(float, observations[a])) for a in self.agents], infos

    def step(self, actions: List[List[float]]):
        observations, rewards, terminations, truncations, infos = self.env.step(dict(zip(self.agents, actions)))

        return (
            [list(map(float, observations[a])) for a in self.agents],
            [float(rewards[a]) for a in self.agents],
            any(terminations.values()),
            any(truncations.values()),
            infos,
        )


def is_entity_interface(env) -> bool:
    """Whether ``env`` (or the environment it wraps) uses the entity interface."""

    return str(getattr(simulation_env(env), 'interface', 'flat')).lower() == 'entity'


def require_flat_interface(env, agent_name: str):
    """Raise a clear error for agents that read flat observation vectors."""

    if is_entity_interface(env):
        raise ValueError(
            f"{agent_name} requires interface='flat': it reads flat observation vectors, while the entity "
            "interface returns entity tables. Use interface='flat', or a controller from "
            "citylearn.agents.baseline, which works with both interfaces."
        )


class Agent(Environment):
    r"""Base agent class.

    Under the entity interface, the environment's ``action_space`` and
    ``observation_space`` are ``spaces.Dict`` objects keyed by entity table. The
    agent then keeps the flat spaces (``flat_action_space`` and
    ``flat_observation_space``) in :attr:`action_space` and
    :attr:`observation_space` and returns flat-like action vectors in
    ``env.action_names`` order, which the entity interface also accepts. Agents
    that read flat observation vectors, such as the reinforcement learning
    controllers, require the flat interface.

    With a :py:class:`citylearn.parallel_env.CityLearnParallelEnv`, the agent keeps one entry per building, in
    agent order, in its spaces, names and action vectors. :meth:`predict` then also takes the environment's
    observation dictionary and returns actions keyed by agent ID, so it can drive ``env.step`` directly.

    Parameters
    ----------
    env : Union[CityLearnEnv, CityLearnParallelEnv]
        CityLearn environment: one central agent, or one agent per building.

    Other Parameters
    ----------------
    **kwargs : dict
        Other keyword arguments used to initialize super class.
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

        if 'predict' in cls.__dict__:
            cls.predict = _accept_agent_mappings(cls.__dict__['predict'])

    def __init__(self, env: CityLearnEnv, **kwargs: Any):
        self.env = env
        simulation = simulation_env(self.env)
        self.observation_names = get_env_attr(self._list_env, 'observation_names')
        self.action_names = simulation.action_names

        if is_entity_interface(self.env):
            self.observation_space = simulation.flat_observation_space
            self.action_space = simulation.flat_action_space
        else:
            self.observation_space = list(self._list_env.observation_space)
            self.action_space = list(self._list_env.action_space)

        self.episode_time_steps = simulation.time_steps
        self.building_metadata = simulation.get_metadata()['buildings']
        super().__init__(
            seconds_per_time_step=simulation.seconds_per_time_step,
            random_seed=simulation.random_seed,
            episode_tracker=simulation.episode_tracker,
            time_step_ratio=simulation.time_step_ratio
        )
        # Random actions follow `random_seed`; a space the caller has already seeded keeps its stream. The layout
        # generation is stored only once a dynamic topology changes it, so agents load as saved by older releases.
        self._seed_action_spaces()
        self.reset()

    @property
    def env(self) -> CityLearnEnv:
        """CityLearn environment."""

        return self.__env

    @property
    def _list_env(self):
        """The Gymnasium environment with the per-building lists: `env`, or the wrapped simulation of a
        CityLearnParallelEnv."""

        parallel = parallel_env(self.env)

        return self.env if parallel is None else parallel._env

    def _rollout(self):
        """The `(reset, step)` pair of the learning loop, which step with one list entry per agent.

        A bare CityLearnParallelEnv is stepped through its simulation's unrounded lists, as the decentralised
        mode of CityLearn 3.x was, so results do not change; a PettingZoo-wrapped one through its dictionaries.
        """

        parallel = parallel_env(self.env)

        if parallel is None:
            return self.env.reset, self.env.step

        elif parallel is self.env:
            return parallel._reset_lists, parallel._step_lists

        else:
            adapter = _ParallelListAdapter(self.env, parallel)

            return adapter.reset, adapter.step

    @property
    def observation_names(self) -> List[List[str]]:
        """Names of active observations that can be used to map observation values."""

        return self.__observation_names
    
    @property
    def action_names(self) -> List[List[str]]:
        """Names of active actions that can be used to map action values."""

        return self.__action_names

    @property
    def observation_space(self) -> List[spaces.Box]:
        """Format of valid observations."""

        return self.__observation_space

    @property
    def action_space(self) -> List[spaces.Box]:
        """Format of valid actions."""

        return self.__action_space
    
    @property
    def episode_time_steps(self) -> int:
        return self.__episode_time_steps

    @property
    def building_metadata(self) -> List[Mapping[str, Any]]:
        """Building(s) metadata."""

        return self.__building_metadata

    @property
    def action_dimension(self) -> List[int]:
        """Number of returned actions."""

        return [1 if len(s.shape) == 0 else int(s.shape[0]) for s in self.action_space]

    @property
    def actions(self) -> List[List[List[Any]]]:
        """Action history; dynamic rows follow :attr:`action_history_ids`."""

        return self.__actions

    @property
    def action_history_ids(self) -> List[str]:
        """Stable row identities, retaining departed members and appending arrivals.

        An empty vector marks a step without an action for that member. A
        centralized history has a single ``central_agent`` row.
        """
        return list(self.__action_history_ids)
    
    @env.setter
    def env(self, env: CityLearnEnv):
        self.__env = env

    @observation_names.setter
    def observation_names(self, observation_names: List[List[str]]):
        self.__observation_names = observation_names

    @action_names.setter
    def action_names(self, action_names: List[List[str]]):
        self.__action_names = action_names

    @observation_space.setter
    def observation_space(self, observation_space: List[spaces.Box]):
        self.__observation_space = observation_space

    @action_space.setter
    def action_space(self, action_space: List[spaces.Box]):
        self.__action_space = action_space

    @episode_time_steps.setter
    def episode_time_steps(self, episode_time_steps: int):
        """Number of time steps in one episode."""

        self.__episode_time_steps = episode_time_steps

    @building_metadata.setter
    def building_metadata(self, building_metadata: List[Mapping[str, Any]]):
        self.__building_metadata = building_metadata

    @actions.setter
    def actions(self, actions: List[List[Any]]):
        env = simulation_env(self.env)
        if getattr(env, 'topology_mode', 'static') == 'dynamic':
            ids = ['central_agent'] if env.central_agent else [b.name for b in env.buildings]
            if len(actions) != len(ids):
                raise ValueError('Action vectors must match the current active members.')
            for member_id, action in zip(ids, actions):
                if member_id not in self.__action_history_ids:
                    self.__action_history_ids.append(member_id)
                    self.__actions.append([[] for _ in range(self.time_step + 1)])
                row = self.__actions[self.__action_history_ids.index(member_id)]
                row[self.time_step] = list(action)
            return
        for i in range(len(self.action_space)):
            self.__actions[i][self.time_step] = actions[i]

    def learn(self, episodes: int = None, deterministic: bool = None, deterministic_finish: bool = None, logging_level: int = None):
        """Train agent.

        Parameters
        ----------
        episodes: int, default: 1
            Number of training episode >= 1.
        deterministic: bool, default: False
            Indicator to take deterministic actions i.e. strictly exploit the learned policy.
        deterministic_finish: bool, default: False
            Indicator to take deterministic actions in the final episode.
        logging_level: int, default: 30
            Logging level where increasing the number silences lower level information.
        """
        
        episodes = 1 if episodes is None else episodes
        deterministic_finish = False if deterministic_finish is None else deterministic_finish
        deterministic = False if deterministic is None else deterministic
        self.__set_logger(logging_level)

        env = simulation_env(self.env)
        reset, step = self._rollout()
        previous_final_export_episode_index = (
            env.plan_final_episode_exports(episodes)
            if hasattr(env, 'plan_final_episode_exports') else None
        )

        try:
            for episode in range(episodes):
                deterministic = deterministic or (deterministic_finish and episode >= episodes - 1)
                observations, _ = reset()
                self.episode_time_steps = self.episode_tracker.episode_time_steps
                terminated, truncated = env._episode_end_flags()
                time_step = 0
                rewards_list = []
                rewards_by_member = {}
                dynamic = getattr(env, 'topology_mode', 'static') == 'dynamic'

                while not (terminated or truncated):
                    actions = self.predict(observations, deterministic=deterministic)
                    reward_ids = ['central_agent'] if env.central_agent else [b.name for b in env.buildings]

                    # apply actions to citylearn_env
                    next_observations, rewards, terminated, truncated, _ = step(actions)
                    rewards_list.append(rewards)
                    if dynamic:
                        # Rewards belong to the members that executed the step,
                        # before next-step topology events change the live view.
                        for member_id, reward in zip(reward_ids, rewards):
                            rewards_by_member.setdefault(member_id, []).append(float(reward))

                    # update
                    if not deterministic:
                        self.update(observations, actions, rewards, next_observations, terminated=terminated, truncated=truncated)
                    else:
                        pass

                    observations = next_observations

                    LOGGER.debug(
                        f'Time step: {time_step + 1}/{self.episode_time_steps},'\
                            f' Episode: {episode + 1}/{episodes},'\
                                f' Actions: {actions},'\
                                    f' Rewards: {rewards}'
                    )

                    time_step += 1

                if dynamic and rewards_by_member:
                    rewards_summary = {
                        label: {name: float(reduce(values)) for name, values in rewards_by_member.items()}
                        for label, reduce in [('min', np.min), ('max', np.max), ('sum', np.sum), ('mean', np.mean)]
                    }
                elif len(rewards_list) > 0:
                    rewards = np.array(rewards_list, dtype='float')
                    rewards_summary = {
                        'min': rewards.min(axis=0),
                        'max': rewards.max(axis=0),
                        'sum': rewards.sum(axis=0),
                        'mean': rewards.mean(axis=0)
                    }
                else:
                    reward_length = len(self.action_space)
                    empty = np.zeros(reward_length, dtype='float')
                    rewards_summary = {
                        'min': empty,
                        'max': empty,
                        'sum': empty,
                        'mean': empty,
                    }
                LOGGER.info(f'Completed episode: {episode + 1}/{episodes}, Reward: {rewards_summary}')
        finally:
            if hasattr(env, 'plan_final_episode_exports'):
                env._final_export_episode_index = previous_final_export_episode_index

    @_accept_agent_mappings
    def predict(self, observations: List[List[float]], deterministic: bool = None) -> List[List[float]]:
        """Provide actions for current time step.

        Return randomly sampled actions from `action_space`.
        
        Parameters
        ----------
        observations: List[List[float]]
            Environment observations
        deterministic: bool, default: False
            Wether to return purely exploitatative deterministic actions.

        Returns
        -------
        actions: List[List[float]]
            Action values
        """
        
        self._follow_entity_topology()
        actions = [list(s.sample()) for s in self.action_space]
        self.actions = actions
        self.next_time_step()
        return actions
    
    def _follow_entity_topology(self):
        """Refresh the flat action layout after dynamic topology changes under the entity interface."""

        env = simulation_env(self.env)
        if is_entity_interface(env) and getattr(env, 'topology_mode', 'static') == 'dynamic':
            action_space = env.flat_action_space
            if any(new is not old for new, old in zip(action_space, self.action_space)) or len(action_space) != len(self.action_space):
                # A new layout gets new spaces, seeded from a stream of their own so they do not repeat earlier draws.
                self._action_space_generation = getattr(self, '_action_space_generation', 0) + 1
            self.action_space = action_space
            self.action_names = env.action_names
            self._seed_action_spaces()

    def __set_logger(self, logging_level: int = None):
        """Set logging level."""

        if logging_level is None:
            return
        assert logging_level >= 0, 'logging_level must be >= 0'
        # Level of the package logger only; configure handlers (e.g. logging.basicConfig) to see the messages.
        logging.getLogger('citylearn').setLevel(logging_level)

    def update(self, *args, **kwargs):
        """Update replay buffer and networks.
        
        Notes
        -----
        This implementation does nothing but is kept to keep the API for all agents similar during simulation.
        """

        pass

    def _get_seed(self, *key: int) -> int:
        """Seed of one of the agent's random streams, derived from :attr:`random_seed` and `key`.

        Keys in use: ``(0, i)`` for action space ``i`` (``(0, i, g)`` after the ``g``-th dynamic-topology layout
        change, see :meth:`_seed_action_spaces`), ``(1, i)`` for the SAC
        replay buffer of action space ``i``, ``(2,)`` for the SAC policy noise and ``(3, i)`` for the MARLISA PCA of
        action space ``i``.
        """

        return int(np.random.SeedSequence(int(self.random_seed), spawn_key=key).generate_state(1)[0])

    def _seed_action_spaces(self):
        """Seed the action spaces that exploration samples from, unless they are already seeded.

        An unseeded gymnasium space seeds itself from OS entropy on first use, so its samples would differ between
        runs with the same :attr:`random_seed`. Space ``i`` is seeded with :meth:`_get_seed` ``(0, i)``. Spaces the
        caller has seeded keep their stream.
        """

        generation = int(getattr(self, '_action_space_generation', 0) or 0)

        for i, space in enumerate(self.action_space):
            if getattr(space, '_np_random', None) is None:
                key = (0, i) if generation == 0 else (0, i, generation)
                space.seed(self._get_seed(*key))

    def episode_random_generator(self, purpose: str) -> np.random.Generator:
        """Generator of `purpose` for the current episode.

        The generator is derived from :py:attr:`random_seed`, `purpose` and the episode key of the shared
        episode tracker, and persists for the rest of the episode, so draws within an episode come from one
        stream and every episode starts a new, independent stream. Generators of earlier episodes are dropped.
        """

        episode = self.episode_tracker.random_stream_episode
        generators = getattr(self, '_random_generators', None) or {}

        for key in [k for k in generators if k[0] == purpose and k[1:] != (episode,)]:
            del generators[key]

        return self.random_generator(purpose, episode)

    def next_time_step(self):
        super().next_time_step()

        for history in self.__actions:
            history.append([])

    def reset(self):
        super().reset()
        env = simulation_env(self.env)
        self.__action_history_ids = (
            ['central_agent'] if env.central_agent else [b.name for b in env.buildings]
        )
        count = len(self.__action_history_ids) if getattr(env, 'topology_mode', 'static') == 'dynamic' else len(self.action_space)
        self.__actions = [[[]] for _ in range(count)]

class NoControlAgent(Agent):
    r"""Passive no-control agent: every active control action is disabled.

    Up to CityLearn 3.6.0 this class was called ``BaselineAgent``; that alias was removed in CityLearn 3.8.1. In
    CityLearn, "baseline" names the KPI counterfactual (the same buildings without storage, with PV), while this
    agent controls nothing.

    This agent will provide results for when there is no storage for load shifting and no heat pump partial load. 
    The storage actions prescribed will be 0.0 and the heat pump will have no action, i.e. `None`, causing it to 
    deliver the ideal load in the building time series files. 
    
    To ensure that the environment does not expect non-zero and non-null actions, the buildings in the parsed `env` 
    will be set to have no active actions. This means that you must initialize a new `env` if you want to simulate
    with a new agent type. 
    
    Use :class:`citylearn.agents.baseline.BusinessAsUsualAgent` for the native operational
    business-as-usual baseline that charges EVs, starts deferrables, and controls BESS.

    Parameters
    ----------
    env : CityLearnEnv
        CityLearn environment.

    Other Parameters
    ----------------
    **kwargs : dict
        Other keyword arguments used to initialize super class.
    """

    def __init__(self, env: CityLearnEnv, **kwargs: Any):
        super().__init__(env, **kwargs)

    @Agent.env.setter
    def env(self, env: CityLearnEnv):
        Agent.env.fset(self, self.__deactivate_actions(env))

    def __deactivate_actions(self, env: CityLearnEnv) -> CityLearnEnv:
        unwrapped = simulation_env(env)
        buildings = {id(b): b for b in list(getattr(unwrapped, '_all_buildings', None) or []) + list(unwrapped.buildings)}
        changed = False

        for b in buildings.values():
            if not b.active_actions:
                continue

            # The native BAU reference is rebuilt with the loaded actions; its configuration check compares them.
            if getattr(b, '_no_control_loaded_active_actions', None) is None:
                b._no_control_loaded_active_actions = sorted(b.active_actions)

            for a in b.action_metadata:
                b.action_metadata[a] = False

            b.action_space = b.estimate_action_space()
            b.observation_space = b.estimate_observation_space()
            changed = True

        if changed and hasattr(unwrapped, '_refresh_action_cache'):
            unwrapped._refresh_action_cache()

            if getattr(unwrapped, '_entity_service', None) is not None:
                unwrapped._entity_service.invalidate()

            parallel = parallel_env(env)

            if parallel is not None:
                parallel._sync_spaces()

        return env

    def predict(self, observations: List[List[float]], deterministic: bool = None) -> List[List[float]]:
        # A dynamic topology restores the schema's actions at reset and enables those of members and assets that
        # join; disable them again before acting (CityLearn #309).
        self.__deactivate_actions(self.env)
        self._follow_entity_topology()
        actions = [[] for _ in self.action_names]
        self.actions = actions
        self.next_time_step()
        
        return actions
