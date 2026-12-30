# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

import itertools
from collections.abc import Sequence
from typing import Any, List, Mapping, Tuple, Union
from gymnasium import (
    ActionWrapper as _GymActionWrapper,
    Env,
    ObservationWrapper as _GymObservationWrapper,
    RewardWrapper as _GymRewardWrapper,
    spaces,
    Wrapper as _GymWrapper,
)
import numpy as np
import pandas as pd


class Wrapper(_GymWrapper):
    def step_many(self, action, repeat_steps: int = 1, stop_on_done: bool = True, return_substeps: bool = False):
        return self.env.step_many(
            action,
            repeat_steps=repeat_steps,
            stop_on_done=stop_on_done,
            return_substeps=return_substeps,
        )


class ObservationWrapper(_GymObservationWrapper):
    def step_many(self, action, repeat_steps: int = 1, stop_on_done: bool = True, return_substeps: bool = False):
        observation, reward, terminated, truncated, info = self.env.step_many(
            action,
            repeat_steps=repeat_steps,
            stop_on_done=stop_on_done,
            return_substeps=return_substeps,
        )
        return self.observation(observation), reward, terminated, truncated, info


class ActionWrapper(_GymActionWrapper):
    def step_many(self, action, repeat_steps: int = 1, stop_on_done: bool = True, return_substeps: bool = False):
        return self.env.step_many(
            self.action(action),
            repeat_steps=repeat_steps,
            stop_on_done=stop_on_done,
            return_substeps=return_substeps,
        )


class RewardWrapper(_GymRewardWrapper):
    def step_many(self, action, repeat_steps: int = 1, stop_on_done: bool = True, return_substeps: bool = False):
        observation, reward, terminated, truncated, info = self.env.step_many(
            action,
            repeat_steps=repeat_steps,
            stop_on_done=stop_on_done,
            return_substeps=return_substeps,
        )
        if return_substeps and isinstance(info, Mapping) and 'substep_rewards' in info:
            info = dict(info)
            info['substep_rewards'] = [self.reward(r) for r in info['substep_rewards']]
        return observation, self.reward(reward), terminated, truncated, info

try:
    from ray.rllib.env import MultiAgentEnv
except (ModuleNotFoundError, ImportError):
    from gymnasium import Env as MultiAgentEnv

from citylearn.citylearn import CityLearnEnv
from citylearn.building import Building
from citylearn.internal.building_ops import BuildingOpsService

_BASE_BUILDING_OBSERVATIONS = Building.observations
_BASE_BUILDING_FLAT_OBSERVATION_ORDER = Building.flat_observation_order
_BASE_BUILDING_OPS_OBSERVATIONS = BuildingOpsService.observations


def _raw_observation_names(building) -> List[str]:
    """Return a building's flat raw observation keys without recomputing values when safe."""

    b_cls = type(building)
    b_dict = getattr(building, '__dict__', None)
    if (
        isinstance(building, Building)
        and b_cls.__getattribute__ is object.__getattribute__
        and not hasattr(b_cls, '__getattr__')
        and b_dict is not None
        and b_cls.observations is _BASE_BUILDING_OBSERVATIONS
        and b_cls.flat_observation_order is _BASE_BUILDING_FLAT_OBSERVATION_ORDER
        and 'observations' not in b_dict
        and 'flat_observation_order' not in b_dict
    ):
        ops = getattr(building, '_ops_service', None)
        ops_cls = type(ops) if ops is not None else None
        ops_dict = getattr(ops, '__dict__', None) if ops is not None else None
        if (
            ops is not None
            and ops_cls is BuildingOpsService
            and ops_cls.__getattribute__ is object.__getattribute__
            and ops_dict is not None
            and ops_cls.observations is _BASE_BUILDING_OPS_OBSERVATIONS
            and 'observations' not in ops_dict
        ):
            return list(building.flat_observation_order)

    return list(building.observations(normalize=False, periodic_normalization=False).keys())


def _observation_space_key(env: CityLearnEnv, *, include_robustness: bool = True) -> Tuple[Any, ...]:
    """What the flat observation spaces derived by the wrappers depend on: buildings, active observations and robustness."""

    robustness_key = None
    if include_robustness:
        robustness = getattr(env, '_robustness_service', None)
        if robustness is not None and robustness.enabled:
            robustness_key = (
                float(robustness.missing_replacement_value),
                tuple(sorted(robustness.modules_enabled.items())),
                tuple(robustness.events),
            )

    return (
        bool(env.central_agent),
        tuple(env.shared_observations),
        tuple((id(b), tuple(b.active_observations), id(b.periodic_normalized_observation_space_limits)) for b in env.buildings),
        robustness_key,
    )


def _require_flat_interface(env: Env, wrapper_name: str) -> None:
    """Raise a clear error when a flat-vector wrapper is put around an entity-interface environment.

    These wrappers read and return the flat lists of :py:class:`citylearn.citylearn.CityLearnEnv`. With
    `interface='entity'` the environment returns dictionaries of tables instead, which they would misread.
    """

    interface = getattr(env.unwrapped, 'interface', 'flat')

    if interface != 'flat':
        raise ValueError(
            f"{wrapper_name} needs interface='flat', but the environment uses interface='{interface}'. "
            "Several bundled datasets, such as pt_rec_* and the three-phase demos, default to the entity interface. "
            "Create the environment with CityLearnEnv(schema, interface='flat', ...), or pass "
            "-ke '{\"interface\": \"flat\"}' to the CLI. Dynamic topology and demand response need the entity "
            "interface, so these wrappers cannot be used with them."
        )


class DiscreteCombinations(Sequence):
    """All combinations of discrete values, in `itertools.product` order, without materializing them.

    Indexing and :py:meth:`index` map between a combination and its position with
    :py:func:`numpy.unravel_index` and :py:func:`numpy.ravel_multi_index`, which follow the same order.

    Parameters
    ----------
    sizes: List[int]
        Number of values of each discrete dimension.
    """

    def __init__(self, sizes: List[int]):
        self.sizes = tuple(int(n) for n in sizes)
        self.__length = int(np.prod(self.sizes, dtype=object)) if self.sizes else 1

    @property
    def size(self) -> int:
        return self.__length

    def __len__(self) -> int:
        return self.__length

    def __getitem__(self, position: int) -> Tuple[int, ...]:
        position = int(position)

        if position < 0:
            position += self.__length

        if not 0 <= position < self.__length:
            raise IndexError('combination index out of range')

        if not self.sizes:
            return ()

        coords = [0] * len(self.sizes)
        remaining = position
        for idx in range(len(self.sizes) - 1, -1, -1):
            remaining, coords[idx] = divmod(remaining, self.sizes[idx])
        return tuple(coords)

    def __iter__(self):
        return itertools.product(*[range(n) for n in self.sizes])

    def __contains__(self, combination) -> bool:
        try:
            self.index(combination)
        except ValueError:
            return False

        return True

    def index(self, combination, *args) -> int:
        """Position of `combination`, as `list.index` returns it."""

        if args:
            raise TypeError('DiscreteCombinations.index does not take start or stop arguments.')

        try:
            values = tuple(combination)
        except TypeError:
            raise ValueError(f'{combination!r} is not in combinations') from None

        positions = []

        for v, n in zip(values, self.sizes):
            try:
                p = int(v)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f'{values!r} is not in combinations') from None

            # Same membership as the list of tuples: equal values match, e.g. 2.0 matches 2.
            if p != v or not 0 <= p < n:
                raise ValueError(f'{values!r} is not in combinations')

            positions.append(p)

        if len(values) != len(self.sizes):
            raise ValueError(f'{values!r} is not in combinations')

        if not self.sizes:
            return 0

        flat_index = 0
        for pos, size in zip(positions, self.sizes):
            flat_index = flat_index * size + pos
        return flat_index

    def count(self, combination) -> int:
        return int(combination in self)

    def __eq__(self, other) -> bool:
        if isinstance(other, DiscreteCombinations):
            return self.sizes == other.sizes

        return NotImplemented

    def __repr__(self) -> str:
        return f'DiscreteCombinations({list(self.sizes)})'

class ClippedObservationWrapper(ObservationWrapper):
    """Wrapper for observations min-max and periodic normalization.
    
    Observations are clipped to be within the observation space limits.

    Parameters
    ----------
    env: CityLearnEnv
        CityLearn environment.
    """

    def __init__(self, env: CityLearnEnv) -> None:
        _require_flat_interface(env, type(self).__name__)
        super().__init__(env)
        self.env: CityLearnEnv

    def observation(self, observations: List[List[float]]) -> List[List[float]]:
        """Returns clipped observations.

        Returns new lists: the environment caches the observation lists it returns, so clipping them in place
        would change what `env.observations` returns for the rest of the time step.
        """

        return [
            [min(max(o_, l), u) for o_, l, u in zip(o, s.low, s.high)]
            for o, s in zip(observations, self.observation_space)
        ]

class NormalizedObservationWrapper(ObservationWrapper):
    """Wrapper for observations min-max and periodic normalization.
    
    Temporal observations including `hour`, `day_type` and `month` are periodically normalized using sine/cosine 
    transformations and then all observations are min-max normalized between 0 and 1.

    Parameters
    ----------
    env: CityLearnEnv
        CityLearn environment.
    """

    def __init__(self, env: CityLearnEnv) -> None:
        _require_flat_interface(env, type(self).__name__)
        super().__init__(env)
        self.env: CityLearnEnv

    @property
    def shared_observations(self) -> List[str]:
        """Names of common observations across all buildings i.e. observations that have the same value irrespective of the building.
        
        Includes extra three observations added during cyclic transformation of :code:`hour`, :code:`day_type` and :code:`month`.
        """

        shared_observations = []
        periodic_observation_names = list(Building.get_periodic_observation_metadata().keys())

        for o in self.env.unwrapped.shared_observations:
            if o in periodic_observation_names:
                shared_observations += [f'{o}_cos', f'{o}_sin']
            
            else:
                shared_observations.append(o)

        return shared_observations
    
    @property
    def observation_names(self) -> List[List[str]]:
        """Names of returned observations.

        Includes extra three observations added during cyclic transformation of :code:`hour`, :code:`day_type` and :code:`month`.

        Notes
        -----
        If `central_agent` is True, a list of 1 sublist containing all building observation names is returned in the same order as `buildings`. 
        The `shared_observations` names are only included in the first building's observation names. If `central_agent` is False, a list of sublists 
        is returned where each sublist is a list of 1 building's observation names and the sublist in the same order as `buildings`.
        """

        if self.env.unwrapped.central_agent:
            observation_names = []

            for i, b in enumerate(self.env.unwrapped.buildings):
                for k, _ in b.observations(normalize=True, periodic_normalization=True).items():
                    if i == 0 or k not in self.shared_observations or k not in observation_names:
                        observation_names.append(k)
                    
                    else:
                        pass

            observation_names = [observation_names]
        
        else:
            observation_names = [list(b.observations(normalize=True, periodic_normalization=True).keys()) for b in self.env.unwrapped.buildings]

        return observation_names


    @property
    def observation_space(self) -> List[spaces.Box]:
        """Returns observation space for normalized observations.

        The space is cached: estimating it reads every building's data window, which is too slow to repeat each
        step. Nominal normalized limits are 0 and 1, widened when robustness telemetry faults are active, so the
        space only changes with the building set, active observations and robustness configuration.
        """

        robustness = getattr(self.env.unwrapped, '_robustness_service', None)

        if robustness is None or not robustness.enabled:
            # An own cache, so that the space with the events stays the same object while they are disabled.
            return self._nominal_observation_space()

        key = _observation_space_key(self.env.unwrapped)
        cache = self.__dict__.get('_normalized_observation_space_cache')

        if cache is None or cache[0] != key:
            cache = (key, self._estimate_normalized_observation_space())
            self._normalized_observation_space_cache = cache

        return list(cache[1])

    def _nominal_observation_space(self) -> List[spaces.Box]:
        """Returns finite nominal [0, 1] normalized observation spaces without robustness widening."""

        key = _observation_space_key(self.env.unwrapped, include_robustness=False)
        cache = self.__dict__.get('_nominal_normalized_observation_space_cache')

        if cache is None or cache[0] != key:
            cache = (key, self._estimate_normalized_observation_space(include_robustness=False))
            self._nominal_normalized_observation_space_cache = cache

        return list(cache[1])

    def _estimate_normalized_observation_space(self, *, include_robustness: bool = True) -> List[spaces.Box]:
        low_limit = []
        high_limit = []

        if self.env.unwrapped.central_agent:
            shared_observations = []

            for i, b in enumerate(self.env.unwrapped.buildings):
                s = b.estimate_observation_space(normalize=True)
                o = b.observations(normalize=True, periodic_normalization=True)

                for k, lv, hv in zip(o, s.low, s.high):                    
                    if i == 0 or k not in self.shared_observations or k not in shared_observations:
                        low_limit.append(lv)
                        high_limit.append(hv)

                    else:
                        pass

                    if k in self.shared_observations and k not in shared_observations:
                        shared_observations.append(k)
                    
                    else:
                        pass
            
            observation_space = [spaces.Box(low=np.array(low_limit), high=np.array(high_limit), dtype=np.float32)]

        else:
            observation_space = [b.estimate_observation_space(normalize=True) for b in self.env.unwrapped.buildings]

        if include_robustness:
            robustness = getattr(self.env.unwrapped, '_robustness_service', None)
            if robustness is not None and robustness.enabled:
                observation_space = robustness.adjust_normalized_observation_space(observation_space)

        return observation_space

    def observation(self, observations: List[List[float]]) -> List[List[float]]:
        """Returns normalized observations.

        Normalizes the values received from the wrapped environment, so changes made upstream (robustness
        sensor faults, other wrappers) reach the agent instead of being replaced by fresh building values.
        """

        env = self.env.unwrapped
        buildings = env.buildings
        raw_names = [_raw_observation_names(b) for b in buildings]

        if env.central_agent:
            values = list(observations[0])
            env_shared_observations = set(env.shared_observations)
            shared_values = {}
            building_observations = []
            cursor = 0

            # Mirror CityLearnEnv.observations: shared values appear once, in the first building that has them.
            for i, names in enumerate(raw_names):
                building_values = {}

                for k in names:
                    if i == 0 or k not in env_shared_observations or k not in shared_values:
                        if cursor >= len(values):
                            raise ValueError('Observation vector is shorter than the environment observation names.')

                        building_values[k] = values[cursor]
                        cursor += 1

                        if k in env_shared_observations:
                            shared_values.setdefault(k, building_values[k])

                    else:
                        building_values[k] = shared_values[k]

                building_observations.append(building_values)

            if cursor != len(values):
                raise ValueError('Observation vector is longer than the environment observation names.')

        else:
            building_observations = [dict(zip(names, values)) for names, values in zip(raw_names, observations)]

        normalized = [
            b.transform_observations(o, normalize=True, periodic_normalization=True)
            for b, o in zip(buildings, building_observations)
        ]

        if env.central_agent:
            norm_observations = []
            wrapper_shared_observations = set(self.shared_observations)
            seen_shared_observations = set()

            for i, building_values in enumerate(normalized):
                for k, v in building_values.items():
                    if i == 0 or k not in wrapper_shared_observations or k not in seen_shared_observations:
                        norm_observations.append(v)

                    if k in wrapper_shared_observations and k not in seen_shared_observations:
                        seen_shared_observations.add(k)

            norm_observations = [norm_observations]

        else:
            norm_observations = [list(building_values.values()) for building_values in normalized]

        return norm_observations
    
class NormalizedActionWrapper(ActionWrapper):
    """Wrapper for action min-max normalization.
    
    All observations are min-max normalized between 0 and 1.

    Parameters
    ----------
    env: CityLearnEnv
        CityLearn environment.
    """

    def __init__(self, env: CityLearnEnv) -> None:
        _require_flat_interface(env, type(self).__name__)
        super().__init__(env)
        self.env: CityLearnEnv
        
    @property
    def action_space(self) -> List[spaces.Box]:
        """Returns action space for normalized actions.

        The same spaces are returned while the action sizes do not change, so seeding them lasts.
        """

        if self.env.unwrapped.central_agent:
            sizes = (sum(b.action_space.low.size for b in self.env.unwrapped.buildings),)
        else:
            sizes = tuple(b.action_space.low.size for b in self.env.unwrapped.buildings)

        cached = getattr(self, '_normalized_action_space_cache', None)
        if cached is None or cached[0] != sizes:
            action_space = [spaces.Box(low=np.zeros(n), high=np.ones(n), dtype=np.float32) for n in sizes]
            cached = (sizes, action_space)
            self._normalized_action_space_cache = cached

        return cached[1]

    def action(self, actions: List[float]) -> List[List[float]]:
        """Returns denormalized actions."""

        transformed_actions = []

        for i, s in enumerate(self.env.unwrapped.action_space):
            transformed_actions_ = []
            
            for j, (l, h) in enumerate(zip(s.low, s.high)):
                a = actions[i][j]*(h - l) + l
                transformed_actions_.append(a)
            
            transformed_actions.append(transformed_actions_)

        return transformed_actions
    
class NormalizedSpaceWrapper(Wrapper):
    """Wrapper for normalized observation and action spaces.

    Wraps `env` in :py:class:`citylearn.wrappers.NormalizedObservationWrapper` and :py:class:`citylearn.wrappers.NormalizedActionWrapper`.

    Parameters
    ----------
    env: CityLearnEnv
        CityLearn environment.
    """

    def __init__(self, env: CityLearnEnv):
        env = NormalizedObservationWrapper(env)
        env = NormalizedActionWrapper(env)
        super().__init__(env)
        self.env: CityLearnEnv
    
class DiscreteObservationWrapper(ObservationWrapper):
    """Wrapper for observation space discretization.

    Parameters
    ----------
    env: CityLearnEnv
        CityLearn environment.
    bin_sizes: List[Mapping[str, int]], optional
        Then number of bins for each active observation in each building.
    default_bin_size: int, default = 10
        The default number of bins if `bin_sizes` is unspecified for any active building observation.
    """

    def __init__(self, env: CityLearnEnv, bin_sizes: List[Mapping[str, int]] = None, default_bin_size: int = None):
        _require_flat_interface(env, type(self).__name__)
        super().__init__(env)
        self.env: CityLearnEnv
        assert bin_sizes is None or len(bin_sizes) == len(self.env.unwrapped.buildings), 'length of bin_size must equal number of buildings.'
        self.bin_sizes = [{} for _ in self.env.unwrapped.buildings] if bin_sizes is None else bin_sizes
        self.default_bin_size = 10 if default_bin_size is None else default_bin_size
        building_observation_names, self.__shared_observations = self.__get_wrapped_observation_names()
        self.bin_sizes = [
            {o: s.get(o, self.default_bin_size) for o in names} 
            for names, s in zip(building_observation_names, self.bin_sizes)
        ]

    def __get_wrapped_observation_names(self) -> Tuple[List[List[str]], List[str]]:
        # Bin the observations the wrapped env returns: NormalizedObservationWrapper replaces each periodic
        # observation with its cos and sin.
        env = self.env

        while env is not env.unwrapped:
            if isinstance(env, NormalizedObservationWrapper):
                return [
                    list(b.observations(normalize=True, periodic_normalization=True).keys())
                    for b in env.unwrapped.buildings
                ], env.shared_observations

            env = env.env

        return [list(b.flat_observation_order) for b in env.buildings], env.shared_observations
        
    @property
    def observation_space(self) -> List[spaces.MultiDiscrete]:
        """Returns observation space for discretized observations."""

        return list(self._discrete_observation_space())

    def _discrete_observation_space(self) -> List[spaces.MultiDiscrete]:
        # The discrete space depends only on the bin sizes and the agent layout.
        key = (bool(self.env.unwrapped.central_agent), tuple(tuple(b.items()) for b in self.bin_sizes))
        cache = self.__dict__.get('_discrete_observation_space_cache')

        if cache is None or cache[0] != key:
            cache = (key, self._build_observation_space())
            self._discrete_observation_space_cache = cache

        return cache[1]

    def _nominal_observation_space(self) -> List[spaces.Box]:
        """Finite nominal observation spaces matching the wrapped env's observation layout."""

        env = self.env

        while isinstance(env, _GymWrapper):
            if isinstance(env, NormalizedObservationWrapper):
                return env._nominal_observation_space()

            env = env.env

        return env._get_flat_observation_space()

    def _bin_edges(self) -> List[List[Tuple[np.ndarray, int]]]:
        # Bin edges for every observation, rebuilt only when the wrapped limits or the bin sizes change.
        wrapped_space = self.env.observation_space
        discrete_space = self._discrete_observation_space()
        has_nonfinite = any(
            not (np.all(np.isfinite(cs.low)) and np.all(np.isfinite(cs.high)))
            for cs in wrapped_space
        )
        nominal_space = self._nominal_observation_space() if has_nonfinite else None
        key = (
            self._discrete_observation_space_cache[0],
            tuple((cs.low.tobytes(), cs.high.tobytes()) for cs in wrapped_space),
            None if nominal_space is None else tuple((ns.low.tobytes(), ns.high.tobytes()) for ns in nominal_space),
        )
        cache = self.__dict__.get('_bin_edges_cache')

        if cache is None or cache[0] != key:
            edges = []
            for idx, (cs, ds) in enumerate(zip(wrapped_space, discrete_space)):
                ns = nominal_space[idx] if nominal_space is not None else None
                building_edges = []
                for feat_idx, (ll, hl, b) in enumerate(zip(cs.low, cs.high, ds)):
                    low = float(ll)
                    high = float(hl)
                    if not np.isfinite(low) or not np.isfinite(high):
                        nom_low = float(ns.low[feat_idx])
                        nom_high = float(ns.high[feat_idx])
                        if not np.isfinite(low):
                            low = nom_low
                        if not np.isfinite(high):
                            high = nom_high
                        if low > high:
                            low, high = nom_low, nom_high
                    if not (np.isfinite(low) and np.isfinite(high)):
                        raise ValueError(
                            f'DiscreteObservationWrapper requires finite bounds for discretization, got [{low}, {high}].'
                        )
                    building_edges.append((np.linspace(low, high, b.n), b.n))
                edges.append(building_edges)
            cache = (key, edges)
            self._bin_edges_cache = cache

        return cache[1]

    def _build_observation_space(self) -> List[spaces.MultiDiscrete]:
        if self.env.unwrapped.central_agent:
            bin_sizes = []
            shared_observations = []

            for i, b in enumerate(self.bin_sizes):
                for k, v in b.items():
                    if i == 0 or k not in self.__shared_observations or k not in shared_observations:
                        bin_sizes.append(v)

                    else:
                        pass

                    if k in self.__shared_observations and k not in shared_observations:
                        shared_observations.append(k)

                    else:
                        pass
            
            observation_space = [spaces.MultiDiscrete(bin_sizes)]

        else:
            observation_space = [spaces.MultiDiscrete(list(b.values())) for b in self.bin_sizes]
        
        return observation_space
    
    def observation(self, observations: List[List[float]]) -> np.ndarray:
        """Returns discretized observations."""

        transformed_observations = []

        for i, building_bins in enumerate(self._bin_edges()):
            transformed_observations_ = []

            for j, (edges, n) in enumerate(building_bins):
                # Values above the space's high would get bin n, outside MultiDiscrete(n): use the top bin.
                o = min(np.digitize(observations[i][j], edges, right=True), n - 1)
                transformed_observations_.append(o)

            transformed_observations.append(transformed_observations_)
                
        return transformed_observations
    
class DiscreteActionWrapper(ActionWrapper):
    """Wrapper for action space discretization.

    Parameters
    ----------
    env: CityLearnEnv
        CityLearn environment.
    bin_sizes: List[Mapping[str, int]], optional
        Then number of bins for each active action in each building.
    default_bin_size: int, default = 11
        The default number of bins if `bin_sizes` is unspecified for any active building action.

    Notes
    -----
    Bin `k` of an action with bounds `[low, high]` and `n` bins maps to `np.linspace(low, high, n)[k]`. When
    `low < 0 < high`, the grid point closest to 0 is set to exactly 0, so a discrete agent can always leave a
    battery, a thermal storage or a V2G charger idle; with the default 11 bins on [-1, 1] the grid is
    -1, -0.8, ..., 0, ..., 0.8, 1.
    """

    def __init__(self, env: CityLearnEnv, bin_sizes: List[Mapping[str, int]] = None, default_bin_size: int = None):
        _require_flat_interface(env, type(self).__name__)
        super().__init__(env)
        self.env: CityLearnEnv
        assert bin_sizes is None or len(bin_sizes) == len(self.env.unwrapped.buildings), 'length of bin_size must equal number of buildings.'
        self.bin_sizes = [{} for _ in self.env.unwrapped.buildings] if bin_sizes is None else bin_sizes
        self.default_bin_size = 11 if default_bin_size is None else default_bin_size
        self.bin_sizes = [
            {a: s.get(a, self.default_bin_size) for a in b.active_actions} 
            for b, s in zip(self.env.unwrapped.buildings, self.bin_sizes)
        ]
        
    @property
    def action_space(self) -> List[spaces.MultiDiscrete]:
        """Returns action space for discretized actions.

        The same spaces are returned while the bins do not change, so seeding them lasts.
        """

        central = bool(self.env.unwrapped.central_agent)
        key = (central, tuple(tuple(b.items()) for b in self.bin_sizes))
        cached = getattr(self, '_discrete_action_space_cache', None)

        if cached is None or cached[0] != key:
            if central:
                action_space = [spaces.MultiDiscrete([v for b in self.bin_sizes for v in b.values()])]
            else:
                action_space = [spaces.MultiDiscrete(list(b.values())) for b in self.bin_sizes]
            cached = (key, action_space)
            self._discrete_action_space_cache = cached

        return cached[1]

    @staticmethod
    def action_grid(low: float, high: float, n: int) -> np.ndarray:
        """Action values of the `n` bins of an action with bounds `[low, high]`, with 0 included when `low < 0 < high`."""

        grid = np.linspace(low, high, n)
        if low < 0.0 < high and n > 1:
            grid[int(np.argmin(np.abs(grid)))] = 0.0
        return grid

    def action(self, actions: List[float]) -> List[List[float]]:
        """Returns undiscretized actions."""

        transformed_actions = []

        for i, (cs, ds) in enumerate(zip(self.env.action_space, self.action_space)):
            transformed_actions_ = []
            
            for j, (ll, hl, b) in enumerate(zip(cs.low, cs.high, ds)):
                a = self.action_grid(ll, hl, b.n)[actions[i][j]]
                transformed_actions_.append(a)
            
            transformed_actions.append(transformed_actions_)

        return transformed_actions
    
class DiscreteSpaceWrapper(Wrapper):
    """Wrapper for observation and action spaces discretization.

    Wraps `env` in :py:class:`citylearn.wrappers.DiscreteObservationWrapper` and :py:class:`citylearn.wrappers.DiscreteActionWrapper`.

    Parameters
    ----------
    env: CityLearnEnv
        CityLearn environment.
    observation_bin_sizes: List[Mapping[str, int]], optional
        Then number of bins for each active observation in each building.
    action_bin_sizes: List[Mapping[str, int]], optional
        Then number of bins for each active action in each building.
    default_observation_bin_size: int, default = 10
        The default number of bins if `bin_sizes` is unspecified for any active building observation.
    default_action_bin_size: int, default = 11
        The default number of bins if `bin_sizes` is unspecified for any active building action.
    """

    def __init__(self, env: CityLearnEnv, observation_bin_sizes: List[Mapping[str, int]] = None, action_bin_sizes: List[Mapping[str, int]] = None, default_observation_bin_size: int = None, default_action_bin_size: int = None):
        env = DiscreteObservationWrapper(env, bin_sizes=observation_bin_sizes, default_bin_size=default_observation_bin_size)
        env = DiscreteActionWrapper(env, bin_sizes=action_bin_sizes, default_bin_size=default_action_bin_size)
        super().__init__(env)
        self.env: CityLearnEnv

class TabularQLearningObservationWrapper(ObservationWrapper):
    """Observation wrapper for :py:class:`citylearn.agents.q_learning.TabularQLearning` agent.

    Wraps `env` in :py:class:`citylearn.wrappers.DiscreteObservationWrapper`.
    
    Parameters
    ----------
    env: CityLearnEnv
        CityLearn environment.
    bin_sizes: List[Mapping[str, int]], optional
        Then number of bins for each active observation in each building.
    default_bin_size: int, default = 10
        The default number of bins if `bin_sizes` is unspecified for any active building observation.
    """

    def __init__(self, env: CityLearnEnv, bin_sizes: List[Mapping[str, int]] = None, default_bin_size: int = None) -> None:
        _require_flat_interface(env, type(self).__name__)
        env = DiscreteObservationWrapper(env, bin_sizes=bin_sizes, default_bin_size=default_bin_size)
        super().__init__(env)
        self.env: CityLearnEnv
        self.combinations = self.set_combinations()

    @property
    def observation_space(self) -> List[spaces.Discrete]:
        """Returns observation space for discretized observations."""

        observation_space = []
        max_int64 = int(np.iinfo(np.int64).max)

        for c in self.combinations:
            if c.size > max_int64:
                raise ValueError(
                    f"Combined discrete observation space size ({c.size}) exceeds int64 limit; "
                    "reduce active observations or bin_sizes."
                )
            observation_space.append(spaces.Discrete(c.size))
        
        return observation_space
    
    def observation(self, observations: List[List[int]]) -> List[List[int]]:
        """Returns discretized observations."""

        return [[c.index(tuple(o))] for o, c in zip(observations, self.combinations)]
    
    def set_combinations(self) -> List['DiscreteCombinations']:
        """Returns all combinations of discrete observations.

        Each item behaves like the list of `itertools.product` tuples it used to be, without materializing it.
        """

        return [DiscreteCombinations([d.n for d in s]) for s in self.env.observation_space]
    
class TabularQLearningActionWrapper(ActionWrapper):
    """Action wrapper for :py:class:`citylearn.agents.q_learning.TabularQLearning` agent.

    Wraps `env` in :py:class:`citylearn.wrappers.DiscreteActionWrapper`.
    
    Parameters
    ----------
    env: CityLearnEnv
        CityLearn environment.
    bin_sizes: List[Mapping[str, int]], optional
        Then number of bins for each active action in each building.
    default_bin_size: int, default = 11
        The default number of bins if `bin_sizes` is unspecified for any active building action.
    """

    def __init__(self, env: CityLearnEnv, bin_sizes: List[Mapping[str, int]] = None, default_bin_size: int = None) -> None:
        _require_flat_interface(env, type(self).__name__)
        env = DiscreteActionWrapper(env, bin_sizes=bin_sizes, default_bin_size=default_bin_size)
        super().__init__(env)
        self.env: CityLearnEnv
        self.combinations = self.set_combinations()

    @property
    def action_space(self) -> List[spaces.Discrete]:
        """Returns action space for discretized actions."""

        action_space = []
        max_int64 = int(np.iinfo(np.int64).max)

        for c in self.combinations:
            if c.size > max_int64:
                raise ValueError(
                    f"Combined discrete action space size ({c.size}) exceeds int64 limit; "
                    "reduce active actions or bin_sizes."
                )
            action_space.append(spaces.Discrete(c.size))
        
        return action_space
    
    def action(self, actions: List[float]) -> List[List[int]]:
        """Returns discretized actions."""

        resolved = []
        for a, c in zip(actions, self.combinations):
            if isinstance(a, (int, np.integer)):
                idx = int(a)
            elif isinstance(a, np.ndarray) and a.ndim == 0:
                idx = int(a.item())
            else:
                idx = int(a[0])
            resolved.append(list(c[idx]))
        return resolved
    
    def set_combinations(self) -> List['DiscreteCombinations']:
        """Returns all combinations of discrete actions.

        Each item behaves like the list of `itertools.product` tuples it used to be, without materializing it.
        """

        return [DiscreteCombinations([d.n for d in s]) for s in self.env.action_space]
    
class TabularQLearningWrapper(Wrapper):
    """Wrapper for :py:class:`citylearn.agents.q_learning.TabularQLearning` agent.

    Discretizes observation and action spaces.

    Parameters
    ----------
    env: CityLearnEnv
        CityLearn environment.
    observation_bin_sizes: List[Mapping[str, int]], optional
        Then number of bins for each active observation in each building.
    action_bin_sizes: List[Mapping[str, int]], optional
        Then number of bins for each active action in each building.
    default_observation_bin_size: int, default = 10
        The default number of bins if `bin_sizes` is unspecified for any active building observation.
    default_action_bin_size: int, default = 11
        The default number of bins if `bin_sizes` is unspecified for any active building action.
    """

    def __init__(self, env: CityLearnEnv, observation_bin_sizes: List[Mapping[str, int]] = None, action_bin_sizes: List[Mapping[str, int]] = None, default_observation_bin_size: int = None, default_action_bin_size: int = None):
        env = TabularQLearningObservationWrapper(env, bin_sizes=observation_bin_sizes, default_bin_size=default_observation_bin_size)
        env = TabularQLearningActionWrapper(env, bin_sizes=action_bin_sizes, default_bin_size=default_action_bin_size)
        super().__init__(env)
        self.env: CityLearnEnv

def _observation_in_space(observation: List[float], space: spaces.Space) -> Union[np.ndarray, int]:
    """Return the observation of one agent as its space declares it: an `int` for Discrete, otherwise an array."""

    if isinstance(space, spaces.Discrete):
        return int(np.asarray(observation).reshape(-1)[0])

    return np.array(observation, dtype=getattr(space, 'dtype', None) or 'float32')

class StableBaselines3ObservationWrapper(ObservationWrapper):
    """Observation wrapper for :code:`stable-baselines3` algorithms.

    Wraps observations so that they are returned in a 1-dimensional numpy array.
    This wrapper is only compatible when the environment is controlled by a central agent
    i.e., :py:attr:`citylearn.citylearn.CityLearnEnv.central_agent` = True.
    
    Parameters
    ----------
    env: CityLearnEnv
        CityLearn environment.
    """

    def __init__(self, env: CityLearnEnv):
        _require_flat_interface(env, type(self).__name__)
        assert env.unwrapped.central_agent, 'StableBaselines3ObservationWrapper is compatible only when env.central_agent = True.'\
            ' First set env.central_agent = True to use this wrapper.'
        
        super().__init__(env)
        self.env: CityLearnEnv
        
    @property
    def observation_space(self) -> spaces.Box:
        """Returns single spaces Box object."""

        return self.env.observation_space[0]
    
    def observation(self, observations: List[List[float]]):
        """Returns observations as 1-dimensional numpy array (or scalar int for Discrete spaces)."""

        return _observation_in_space(observations[0], self.observation_space)

class StableBaselines3ActionWrapper(ActionWrapper):
    """Action wrapper for :code:`stable-baselines3` algorithms.

    Wraps actions so that they are returned in a 1-dimensional numpy array.
    This wrapper is only compatible when the environment is controlled by a central agent
    i.e., :py:attr:`citylearn.citylearn.CityLearnEnv.central_agent` = True.
    
    Parameters
    ----------
    env: CityLearnEnv
        CityLearn environment.
    """

    def __init__(self, env: CityLearnEnv):
        _require_flat_interface(env, type(self).__name__)
        assert env.unwrapped.central_agent, 'StableBaselines3ActionWrapper is compatible only when env.central_agent = True.'\
            ' First set env.central_agent = True to use this wrapper.'
        
        super().__init__(env)
        self.env: CityLearnEnv

    @property
    def action_space(self) -> spaces.Box:
        """Returns single spaces Box object."""

        return self.env.action_space[0]

    def action(self, actions: List[float]) -> List[List[float]]:
        """Returns actions as 1-dimensional numpy array."""

        return [actions]
    
class StableBaselines3RewardWrapper(RewardWrapper):
    """Reward wrapper for :code:`stable-baselines3` algorithms.

    Wraps rewards so that it is returned as float value.
    This wrapper is only compatible when the environment is controlled by a central agent
    i.e., :py:attr:`citylearn.citylearn.CityLearnEnv.central_agent` = True.
    
    Parameters
    ----------
    env: CityLearnEnv
        CityLearn environment.
    """

    def __init__(self, env: CityLearnEnv):
        _require_flat_interface(env, type(self).__name__)
        assert env.unwrapped.central_agent, 'StableBaselines3RewardWrapper is compatible only when env.central_agent = True.'\
            ' First set env.central_agent = True to use this wrapper.'
        
        super().__init__(env)
        self.env: CityLearnEnv

    def reward(self, reward: List[float]) -> float:
        """Returns reward as float value."""

        return reward[0]

class StableBaselines3Wrapper(Wrapper):
    """Wrapper for :code:`stable-baselines3` algorithms.

    Wraps observations so that they are returned in a 1-dimensional numpy array.
    Wraps actions so that they are returned in a 1-dimensional numpy array.
    Wraps rewards so that it is returned as float value.
    
    Parameters
    ----------
    env: CityLearnEnv
        CityLearn environment.
    """

    def __init__(self, env: CityLearnEnv):
        env = StableBaselines3ActionWrapper(env)
        env = StableBaselines3RewardWrapper(env)
        env = StableBaselines3ObservationWrapper(env)
        super().__init__(env)
        self.env: CityLearnEnv

class RLlibSingleAgentWrapper(StableBaselines3Wrapper):
    """Wrapper for :code:`RLlib` single-agent algorithms.

    Uses the same wrapper as :code:`stable-baselines3` by wrapping
    `env` in :py:class:`citylearn.wrappers.StableBaselines3Wrapper`.
    
    Parameters
    ----------
    env_config: Mapping[str, Any]
        Dictionary providing initialization parameters for the environment.
        Must contain `env_kwargs` as a key where `env_kwargs` is a `dict` used to 
        initialize :py:class:`citylearn.citylearn.CityLearnEnv`. Thus it must 
        contain all with positional arguments needed for intialization and 
        optionally contain optional  intialization arguments. `env_config` can also 
        contain a `wrappers` key that is a list of :py:mod:`citylearn.wrappers` 
        classes to wrap :py:class:`citylearn.citylearn.CityLearnEnv` with. Wrapping
        with :py:class:`citylearn.wrappers.ClippedObservationWrapper` is recommended
        to avoid having the simulation terminating prematurely with an error due to
        out of bound observations relative to the observation space.

    Notes
    -----
    This wrapper is only compatible with an environment where 
    :py:attr:`citylearn.citylearn.central_agent`=`True` and will initialize the 
    environment as such, overriding any value for `central_agent` in `env_kwargs`.
    """

    def __init__(self, env_config: Mapping[str, Any]):
        env_kwargs = dict(env_config['env_kwargs'])
        env_kwargs['central_agent'] = True
        assert 'schema' in env_kwargs, 'missing schema key in env_kwargs.'
        env = CityLearnEnv(**env_kwargs)

        wrappers = env_config.get('wrappers')
        wrappers = [] if wrappers is None else wrappers

        for w in wrappers:
            env = w(env)

        super().__init__(env)

class RLlibMultiAgentObservationWrapper(ObservationWrapper):
    """Observation wrapper for :code:`RLlib` multi-agent algorithms.

    Wraps observation space and observations so that they are returned 
    as :py:class:`gymnasium.spaces.Dict` and `dict` objects respectively.
    The keys in these objects correspond to the agent IDs i.e., 
    policy IDs in the multi-agent.
    
    Parameters
    ----------
    env: CityLearnEnv
        CityLearn environment.
    """

    def __init__(self, env: CityLearnEnv):
        _require_flat_interface(env, type(self).__name__)
        assert not env.unwrapped.central_agent, 'RLlibMultiAgentObservationWrapper is'\
            ' compatible only when env.central_agent = False.'\
                ' First set env.central_agent = False to use this wrapper.'

        super().__init__(env)
        self.env: CityLearnEnv
        # Read once, because the environment builds its spaces again at every access.
        self._agent_spaces = list(self.env.observation_space)

    @property
    def observation_space(self) -> spaces.Dict:
        """Parses observation space into a :py:class:`gymnasium.spaces.Dict`."""

        return spaces.Dict({f'agent_{i}': s for i, s in enumerate(self.env.observation_space)})

    def observation(
        self, observations: List[List[float]]
    ) -> Mapping[str, Union[np.ndarray, int]]:
        """Parses observation into a dictionary, with the data type of each agent's space."""

        return {
            f'agent_{i}': _observation_in_space(o, s)
            for i, (o, s) in enumerate(zip(observations, self._agent_spaces))
        }

def _converts_actions_in_own_way(env: Env) -> bool:
    """Return whether the wrapper `env` can convert actions in a way that CityLearn does not know.

    This is a wrapper of the user: an `ActionWrapper`, a subclass of a CityLearn wrapper with its own `action()` or
    with its own `step()` and action space, or a `gymnasium.Wrapper` that changes the action space or states one and
    has its own `step()`.
    """

    if isinstance(env, _GymActionWrapper):
        wrapper = type(env)
        known = (NormalizedActionWrapper, DiscreteActionWrapper, TabularQLearningActionWrapper)
        return wrapper.action not in [k.action for k in known] or (
            wrapper.step is not _GymActionWrapper.step and wrapper.action_space not in [k.action_space for k in known]
        )

    # Gymnasium 0.28 compares MultiDiscrete spaces of different lengths by broadcasting, so the shapes come first.
    space, inner_space = [
        [(s.shape, s) for s in e.action_space] if isinstance(e.action_space, list) else e.action_space
        for e in (env, env.env)
    ]
    # The space can have the values of the inner one and another meaning, for example 0 to 1 with 0 as idle.
    states_space = type(env).action_space is not _GymWrapper.action_space or env._action_space is not None
    # The `step()` of these classes of Gymnasium passes the actions on.
    has_own_step = type(env).step not in (_GymWrapper.step, _GymObservationWrapper.step, _GymRewardWrapper.step)
    return space != inner_space or (states_space and has_own_step)


def _idle_actions(env: Env) -> List[List[float]]:
    """Return the action of each agent, as `env` expects it, that is closest to requesting nothing from its devices.

    Zero is this action only in the units of `CityLearnEnv`. The normalising and discretising wrappers map 0 to
    the lower bound, which is full discharge for a battery. The bins of a discretising wrapper can miss zero, so
    its closest bin is used. Behind a wrapper of the user that converts actions, the meaning of zero is unknown and the
    number of actions can differ from the inner environment. Zeros are used there.
    """

    if env is env.unwrapped or _converts_actions_in_own_way(env):
        return [
            [0] if isinstance(s, spaces.Discrete) else np.zeros(s.shape, dtype=s.dtype).reshape(-1).tolist()
            for s in env.action_space
        ]

    actions = _idle_actions(env.env)

    if isinstance(env, NormalizedActionWrapper):
        # NormalizedActionWrapper.action() multiplies by the float32 `high - low`, so this divides by the same value.
        # The result is a np.float64, because NumPy 2 multiplies a Python float with a float32 in float32.
        return [
            [
                np.float64(a - float(low))/np.float64(high - low) if high > low else np.float64(0.0)
                for a, low, high in zip(values, s.low, s.high)
            ]
            for values, s in zip(actions, env.unwrapped.action_space)
        ]

    if isinstance(env, DiscreteActionWrapper):
        return [
            [
                int(np.argmin(np.abs(env.action_grid(low, high, d.n) - a)))
                for a, low, high, d in zip(values, s.low, s.high, ds)
            ]
            for values, s, ds in zip(actions, env.env.action_space, env.action_space)
        ]

    if isinstance(env, TabularQLearningActionWrapper):
        return [
            [int(np.ravel_multi_index(values, [d.n for d in s]))] for values, s in zip(actions, env.env.action_space)
        ]

    return actions


class RLlibMultiAgentActionWrapper(ActionWrapper):
    """Action wrapper for :code:`RLlib` multi-agent algorithms.

    Wraps action space so that it is returned as :py:class:`gymnasium.spaces.Dict`. 
    The keys correspond to the agent IDs i.e., policy IDs in the multi-agent. 
    Also converts agent actions from `dict` to  data structure need by 
    :py:meth:`citylearn.citylearn.CityLearnEnv.step`.
    
    Parameters
    ----------
    env: CityLearnEnv
        CityLearn environment.
    """

    def __init__(self, env: CityLearnEnv):
        _require_flat_interface(env, type(self).__name__)
        assert not env.unwrapped.central_agent, 'RLlibMultiAgentActionWrapper is'\
            ' compatible only when env.central_agent = False.'\
                ' First set env.central_agent = False to use this wrapper.'

        super().__init__(env)
        self.env: CityLearnEnv

    @property
    def action_space(self) -> spaces.Dict:
        """Parses action space into a :py:class:`gymnasium.spaces.Dict`."""

        return spaces.Dict({f'agent_{i}': s for i, s in enumerate(self.env.action_space)})

    def action(self, actions: Mapping[str, np.ndarray]) -> List[List[float]]:
        """Parses actions into data structure for :py:meth:`citylearn.citylearn.CityLearnEnv.step`."""

        if not isinstance(actions, Mapping):
            raise TypeError('RLlibMultiAgentActionWrapper expects a mapping of agent_id -> action.')
        agent_spaces = list(self.env.action_space)
        unknown = sorted(set(actions.keys()) - {f'agent_{i}' for i in range(len(agent_spaces))})
        if unknown:
            raise KeyError(f'Unknown agent id(s) in action mapping: {unknown}.')
        parsed = []
        idle = _idle_actions(self.env) if len(actions) < len(agent_spaces) else None
        for i in range(len(agent_spaces)):
            key = f'agent_{i}'
            if key not in actions:
                parsed.append(idle[i])
                continue
            raw = actions[key]
            if np.ndim(raw) == 0:
                parsed.append([raw.item() if isinstance(raw, np.generic) else raw])
            else:
                parsed.append(np.asarray(raw).reshape(-1).tolist())
        return parsed

class RLlibMultiAgentRewardWrapper(RewardWrapper):
    """Action wrapper for :code:`RLlib` multi-agent algorithms.

    Wraps action space so that it is returned as a `dict` mapping agent IDs to reward values.
    
    Parameters
    ----------
    env: CityLearnEnv
        CityLearn environment.
    """

    def __init__(self, env: CityLearnEnv):
        _require_flat_interface(env, type(self).__name__)
        assert not env.unwrapped.central_agent, 'RLlibMultiAgentRewardWrapper is'\
            ' compatible only when env.central_agent = False.'\
                ' First set env.central_agent = False to use this wrapper.'

        super().__init__(env)
        self.env: CityLearnEnv

    def reward(self, reward: List[float]) -> Mapping[str, float]:
        """Parses reward into a `dict`."""

        return {f'agent_{i}': r for i, r in enumerate(reward)}

class RLlibMultiAgentEnv(MultiAgentEnv):
    """Wrapper for :code:`RLlib` multi-agent algorithms.

    Converts, observation and action spaces to :py:class:`gymnasium.spaces.Dict`.
    Also converts `observations`, `actions`, `rewards`, `terminated`, and `truncated`
    to dictionaries where necessary. The dictionary keys correspond to the agent IDs i.e., 
    policy IDs in the multi-agent. Agent IDs are accessible through the `_agent_ids` property. 
    The initialized environment is a :py:class:`ray.rllib.env.MultiAgentEnv` object 
    and has an `env` attribute that is :py:class:`citylearn.citylearn.CityLearnEnv` object.
    
    Parameters
    ----------
    env_config: Mapping[str, Any]
        Dictionary providing initialization parameters for the environment.
        Must contain `env_kwargs` as a key where `env_kwargs` is a `dict` used to 
        initialize :py:class:`citylearn.citylearn.CityLearnEnv`. Thus it must 
        contain all with positional arguments needed for intialization and 
        optionally contain optional  intialization arguments. `env_config` can also 
        contain a `wrappers` key that is a list of :py:mod:`citylearn.wrappers` 
        classes to wrap :py:class:`citylearn.citylearn.CityLearnEnv` with. Wrapping
        with :py:class:`citylearn.wrappers.ClippedObservationWrapper` is recommended
        to avoid having the simulation terminating prematurely with an error due to
        out of bound observations relative to the observation space.

    Notes
    -----
    This wrapper is only compatible with an environment where 
    :py:attr:`citylearn.citylearn.central_agent`=`False` and will initialize the 
    environment as such, overriding any value for `central_agent` in `env_kwargs`.

    The default models of RLlib accept discrete observations, such as those of
    :py:class:`citylearn.wrappers.DiscreteSpaceWrapper`, only through a connector:
    ``env_runners(env_to_module_connector=lambda *args, **kwargs: FlattenObservations(multi_agent=True))``, with
    ``FlattenObservations`` from ``ray.rllib.connectors.env_to_module``.
    """
    
    def __init__(self, env_config: Mapping[str, Any]):
        if MultiAgentEnv == Env:
            raise ImportError(
                'RLlibMultiAgentEnv needs Ray RLlib, which CityLearn does not install. Install a Ray release that '
                'supports your Python and gymnasium versions, for example: pip install "ray[rllib]". See '
                'https://docs.ray.io/en/latest/rllib/index.html.'
            )
        
        else:
            pass

        super().__init__()
        env_kwargs = dict(env_config['env_kwargs'])
        env_kwargs['central_agent'] = False
        assert 'schema' in env_kwargs, 'missing schema key in env_kwargs.'
        env = CityLearnEnv(**env_kwargs)

        wrappers = env_config.get('wrappers')
        wrappers = [] if wrappers is None else wrappers

        for w in wrappers:
            env = w(env)

        env = RLlibMultiAgentActionWrapper(env)
        env = RLlibMultiAgentObservationWrapper(env)
        env = RLlibMultiAgentRewardWrapper(env)
        self.env: CityLearnEnv = env
        self._agent_ids = [f'agent_{i}' for i in range(len(self.buildings))]
        # RLlib's new API stack reads the agent IDs and the per-agent spaces from these attributes.
        self.agents = list(self._agent_ids)
        self.possible_agents = list(self._agent_ids)
        self.observation_space: spaces.Dict = self.env.observation_space
        self.action_space: spaces.Dict = self.env.action_space
        self.observation_spaces = dict(self.observation_space.spaces)
        self.action_spaces = dict(self.action_space.spaces)

    @property
    def time_step(self) -> int:
        """Convenience property for :py:meth:`citylearn.citylearn.CityLearnEnv.time_step`."""

        return self.env.unwrapped.time_step

    @property
    def buildings(self) -> List[Building]:
        """Convenience property for :py:meth:`citylearn.citylearn.CityLearnEnv.buildings`."""

        return self.env.unwrapped.buildings
    
    @property
    def terminated(self) -> bool:
        """Convenience property for :py:meth:`citylearn.citylearn.CityLearnEnv.terminated`."""

        return self.env.unwrapped.terminated

    def step(
            self, action_dict: Mapping[str, np.ndarray]
    ) -> Tuple[
        Mapping[str, Union[np.ndarray, int]], Mapping[str, float], Mapping[str, bool], Mapping[str, bool],
        Mapping[str, dict],
    ]:
        """Calls :py:meth:`citylearn.citylearn.CityLearnEnv.step` and parses returned values into dictionaries."""

        observations, reward, terminated, truncated, info = self.env.step(action_dict)
        terminated = {'__all__': terminated, **{a: terminated for a in self._agent_ids}}
        truncated = {'__all__': truncated, **{a: truncated for a in self._agent_ids}}
        info = {a: info for a in self._agent_ids}

        return observations, reward, terminated, truncated, info

    def step_many(
        self,
        action_dict: Mapping[str, np.ndarray],
        repeat_steps: int = 1,
        stop_on_done: bool = True,
        return_substeps: bool = False,
    ):
        observations, reward, terminated, truncated, info = self.env.step_many(
            action_dict,
            repeat_steps=repeat_steps,
            stop_on_done=stop_on_done,
            return_substeps=return_substeps,
        )
        terminated = {'__all__': terminated, **{a: terminated for a in self._agent_ids}}
        truncated = {'__all__': truncated, **{a: truncated for a in self._agent_ids}}
        info = {a: info for a in self._agent_ids}
        return observations, reward, terminated, truncated, info

    def evaluate(self, **kwargs) -> pd.DataFrame:
        """Convenience method for :py:meth:`citylearn.citylearn.CityLearnEnv.evaluate`."""

        return self.env.unwrapped.evaluate(**kwargs)

    def evaluate_v2(self, **kwargs) -> pd.DataFrame:
        """Convenience method for :py:meth:`citylearn.citylearn.CityLearnEnv.evaluate_v2`."""

        return self.env.unwrapped.evaluate_v2(**kwargs)

    def reset(
        self, *, seed: int = None, options: Mapping[str, Any] = None
    ) -> Tuple[Mapping[str, Union[np.ndarray, int]], Mapping[str, dict]]:
        """Calls :py:meth:`citylearn.citylearn.CityLearnEnv.reset` and parses returned values into dictionaries."""

        observations, info = self.env.reset(seed=seed, options=options)
        info = {a: info for a in self._agent_ids}

        return observations, info

    def render(self):
        """Calls :py:meth:`citylearn.citylearn.CityLearnEnv.render`."""

        return self.env.render()

    def close(self):
        """Calls :py:meth:`citylearn.citylearn.CityLearnEnv.close`, which writes the export rows still in memory."""

        self.env.close()
