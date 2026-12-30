# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

from copy import deepcopy
import inspect
import random
from typing import Any, Callable, Dict, List, Mapping, Set, Union
import numpy as np
import numpy.typing as npt

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except ImportError as error:
    from citylearn.internal.optional_dependencies import missing_dependency
    raise missing_dependency('SAC', 'PyTorch', 'rl') from error

from citylearn.agents.base import Agent, require_physical_action_units
from citylearn.agents.rbc import RBC
from citylearn.agents.rlc import RLC
from citylearn.citylearn import CityLearnEnv
from citylearn.preprocessing import Encoder, RemoveFeature
from citylearn.rl import PolicyNetwork, ReplayBuffer, SoftQNetwork

class SAC(RLC):
    def __init__(self, env: CityLearnEnv, **kwargs: Any):
        r"""Custom soft actor-critic algorithm.

        Parameters
        ----------
        env: CityLearnEnv
            CityLearn environment.
        
        Other Parameters
        ----------------
        **kwargs : Any
            Other keyword arguments used to initialize super class.

        Notes
        -----
        Defaults adapt to short episodes. If the default schedule cannot standardize the replay buffer before
        exploration ends, the default `batch_size` shrinks to the transitions collected by
        `standardize_start_time_step`, and the default `end_exploration_time_step` (and, for MARLISA's PCA, the
        default `standardize_start_time_step`) moves later as needed. Given values are never changed; an
        inconsistent combination raises :py:class:`ValueError` (see :meth:`set_training_schedule`).

        Exploration actions (from action spaces that are not already seeded), replay mini-batches and policy noise
        are drawn from generators derived from :attr:`random_seed`, the environment's seed, so runs are repeatable.
        """

        super().__init__(env, **kwargs)

        # internally defined
        self.normalized = [False for _ in self.action_space]
        self.soft_q_criterion = nn.SmoothL1Loss()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._seed_action_spaces()
        self.replay_buffer = [
            ReplayBuffer(int(self.replay_buffer_capacity), seed=self._get_seed(1, i)) for i in range(len(self.action_space))
        ]
        self._torch_generator = torch.Generator(device=self.device).manual_seed(self._get_seed(2))
        self.soft_q_net1 = [None for _ in self.action_space]
        self.soft_q_net2 = [None for _ in self.action_space]
        self.target_soft_q_net1 = [None for _ in self.action_space]
        self.target_soft_q_net2 = [None for _ in self.action_space]
        self.policy_net = [None for _ in self.action_space]
        self.soft_q_optimizer1 = [None for _ in self.action_space]
        self.soft_q_optimizer2 = [None for _ in self.action_space]
        self.policy_optimizer = [None for _ in self.action_space]
        self.target_entropy = [None for _ in self.action_space]
        self.norm_mean = [None for _ in self.action_space]
        self.norm_std = [None for _ in self.action_space]
        self.r_norm_mean = [None for _ in self.action_space]
        self.r_norm_std = [None for _ in self.action_space]
        self.set_networks()
        self.set_training_schedule(
            batch_size=kwargs.get('batch_size'), standardize_start_time_step=kwargs.get('standardize_start_time_step'),
            end_exploration_time_step=kwargs.get('end_exploration_time_step'),
        )

    def update(self, observations: List[List[float]], actions: List[List[float]], reward: List[float], next_observations: List[List[float]], terminated: bool, truncated: bool):
        r"""Update replay buffer.

        Parameters
        ----------
        observations : List[List[float]]
            Previous time step observations.
        actions : List[List[float]]
            Previous time step actions.
        reward : List[float]
            Current time step reward.
        next_observations : List[List[float]]
            Current time step observations.
        terminated : bool
            Indication that episode has ended.
        truncated : bool
            If episode truncates due to a time limit or a reason that is not defined as part of the task MDP.
        """

        # Run once the regression model has been fitted
        # Normalize all the observations using periodical normalization, one-hot encoding, or -1, 1 scaling. It also removes observations that are not necessary (solar irradiance if there are no solar PV panels).

        for i, (o, a, r, n) in enumerate(zip(observations, actions, reward, next_observations)):
            o = self.get_encoded_observations(i, o)
            n = self.get_encoded_observations(i, n)

            if self.normalized[i]:
                o = self.get_normalized_observations(i, o)
                n = self.get_normalized_observations(i, n)
                r = self.get_normalized_reward(i, r)
            else:
                pass
        
            self.replay_buffer[i].push(o, a, r, n, terminated)

            if self.time_step >= self.standardize_start_time_step and self.batch_size <= len(self.replay_buffer[i]):
                if not self.normalized[i]:
                    # calculate normalized observations and rewards
                    X = np.array([j[0] for j in self.replay_buffer[i].buffer], dtype = float)
                    self.norm_mean[i] = np.nanmean(X, axis=0)
                    self.norm_std[i] = self.get_normalization_scale(np.nanstd(X, axis=0))
                    R = np.array([j[2] for j in self.replay_buffer[i].buffer], dtype = float)
                    self.r_norm_mean[i] = np.nanmean(R, dtype = float)
                    self.r_norm_std[i] = self.get_normalization_scale(np.nanstd(R, dtype = float)/self.reward_scaling)
                    
                    # update buffer with normalization
                    self.replay_buffer[i].buffer = [(
                        np.hstack(self.get_normalized_observations(i, o).reshape(1,-1)[0]),
                        a,
                        self.get_normalized_reward(i, r),
                        np.hstack(self.get_normalized_observations(i, n).reshape(1,-1)[0]),
                        d
                    ) for o, a, r, n, d in self.replay_buffer[i].buffer]
                    self.normalized[i] = True
                
                else:
                    pass

                for _ in range(self.update_per_time_step):
                    o, a, r, n, d = self.replay_buffer[i].sample(self.batch_size)
                    tensor = torch.cuda.FloatTensor if self.device.type == 'cuda' else torch.FloatTensor
                    o = tensor(o).to(self.device)
                    n = tensor(n).to(self.device)
                    a = tensor(a).to(self.device)
                    r = tensor(r).unsqueeze(1).to(self.device)
                    d = tensor(d).unsqueeze(1).to(self.device)

                    with torch.no_grad():
                        # Update Q-values. First, sample an action from the Gaussian policy/distribution for the current (next) observation and its associated log probability of occurrence.
                        new_next_actions, new_log_pi, _ = self.policy_net[i].sample(n)

                        # The updated Q-value is found by subtracting the logprob of the sampled action (proportional to the entropy) to the Q-values estimated by the target networks.
                        target_q_values = torch.min(
                            self.target_soft_q_net1[i](n, new_next_actions),
                            self.target_soft_q_net2[i](n, new_next_actions),
                        ) - self.alpha*new_log_pi
                        q_target = r + (1 - d)*self.discount*target_q_values

                    # Update Soft Q-Networks
                    q1_pred = self.soft_q_net1[i](o, a)
                    q2_pred = self.soft_q_net2[i](o, a)
                    q1_loss = self.soft_q_criterion(q1_pred, q_target)
                    q2_loss = self.soft_q_criterion(q2_pred, q_target)
                    self.soft_q_optimizer1[i].zero_grad()
                    q1_loss.backward()
                    self.soft_q_optimizer1[i].step()
                    self.soft_q_optimizer2[i].zero_grad()
                    q2_loss.backward()
                    self.soft_q_optimizer2[i].step()

                    # Update Policy
                    new_actions, log_pi, _ = self.policy_net[i].sample(o)
                    q_new_actions = torch.min(
                        self.soft_q_net1[i](o, new_actions),
                        self.soft_q_net2[i](o, new_actions)
                    )
                    policy_loss = (self.alpha*log_pi - q_new_actions).mean()
                    self.policy_optimizer[i].zero_grad()
                    policy_loss.backward()
                    self.policy_optimizer[i].step()

                    # Soft Updates
                    for target_param, param in zip(self.target_soft_q_net1[i].parameters(), self.soft_q_net1[i].parameters()):
                        target_param.data.copy_(target_param.data*(1.0 - self.tau) + param.data*self.tau)

                    for target_param, param in zip(self.target_soft_q_net2[i].parameters(), self.soft_q_net2[i].parameters()):
                        target_param.data.copy_(target_param.data*(1.0 - self.tau) + param.data*self.tau)

            else:
                pass

    def predict(self, observations: List[List[float]], deterministic: bool = None):
        r"""Provide actions for current time step.

        Will return randomly sampled actions from `action_space` if :attr:`end_exploration_time_step` <= :attr:`time_step` 
        else will use policy to sample actions.

        Parameters
        ----------
        observations: List[List[float]]
            Environment observations
        deterministic: bool, default: False
            Wether to return purely exploitatative deterministic actions.

        Returns
        -------
        actions: List[float]
            Action values
        """

        deterministic = False if deterministic is None else deterministic

        if self.time_step > self.end_exploration_time_step or deterministic:
            actions = self.get_post_exploration_prediction(observations, deterministic)
            
        else:
            actions = self.get_exploration_prediction(observations)

        self.actions = actions
        self.next_time_step()
        return actions

    def get_post_exploration_prediction(self, observations: List[List[float]], deterministic: bool) -> List[List[float]]:
        """Action sampling using policy, post-exploration time step"""

        actions = []

        for i, o in enumerate(observations):
            o = self.get_encoded_observations(i, o)
            o = self.get_normalized_observations(i, o)
            o = torch.FloatTensor(o).unsqueeze(0).to(self.device)
            result = self.policy_net[i].sample(o)
            a = result[2] if deterministic else result[0]
            actions.append(a.detach().cpu().numpy()[0])

        return actions
            
    def get_exploration_prediction(self, observations: List[List[float]]) -> List[List[float]]:
        """Return randomly sampled actions from `action_space` multiplied by :attr:`action_scaling_coefficient`."""

        # random actions
        return [list(self.action_scaling_coefficient*s.sample()) for s in self.action_space]

    def get_normalized_reward(self, index: int, reward: float) -> float:
        return (reward - self.r_norm_mean[index])/self.r_norm_std[index]

    def get_normalized_observations(self, index: int, observations: List[float]) -> npt.NDArray[np.float64]:
        if self.norm_mean[index] is None:
            raise RuntimeError(
                f'{type(self).__name__} cannot use its policy at time step {self.time_step}: the policy needs observations'
                f' standardized with statistics from the replay buffer, which are computed once time step >='
                f' standardize_start_time_step ({self.standardize_start_time_step}) and the buffer holds batch_size'
                f' ({self.batch_size}) transitions, i.e. at time step {self._get_standardization_time_step()} when learning'
                ' from every time step. Learn with deterministic=False until then.'
            )

        return (np.array(observations, dtype = float) - self.norm_mean[index])/self.norm_std[index]

    @staticmethod
    def get_normalization_scale(std: Union[float, npt.NDArray[np.float64]]) -> Union[float, npt.NDArray[np.float64]]:
        r"""Divisor used to standardize observations and rewards: `std` + 1e-5, or 1 where `std` <= 1e-5.

        A feature (or reward) that does not vary in the replay buffer when the statistics are computed, e.g. `month`
        in a warm-up that stays within one month, has no usable scale. Dividing by ~1e-5 would turn any later change
        into a z-score of ~1e5 and saturate the policy, so such features are centred but not rescaled.
        """

        std = np.asarray(std, dtype=float)
        return np.where(std > 1e-5, std + 1e-5, 1.0)[()]

    def __setstate__(self, state: Mapping[str, Any]):
        self.__dict__.update(state)

        if '_torch_generator' not in state:
            # Saved before the agent had its own random streams (CityLearn <= 3.2.0): derive them from random_seed as
            # __init__ does, so that training resumed from the checkpoint is repeatable.
            self._seed_action_spaces()
            self._torch_generator = torch.Generator(device=self.device).manual_seed(self._get_seed(2))

            for i, (buffer, policy) in enumerate(zip(self.replay_buffer, self.policy_net)):
                buffer.random = random.Random(self._get_seed(1, i))
                policy.generator = self._torch_generator

    @property
    def _replay_buffer_delay(self) -> int:
        """Number of initial :meth:`update` calls that add no transition to the replay buffer."""

        return 0

    @property
    def _minimum_standardization_size(self) -> int:
        """Fewest transitions the replay buffer must hold when it is standardized."""

        return 1

    def _get_standardization_time_step(self) -> int:
        """Time step of the :meth:`update` that standardizes the replay buffer, when every time step is learned from."""

        return max(self.standardize_start_time_step, self.batch_size + self._replay_buffer_delay)

    def set_training_schedule(
        self, batch_size: int = None, standardize_start_time_step: int = None, end_exploration_time_step: int = None
    ):
        r"""Adapt the default training schedule to the episode, then validate it.

        The policy acts from time step `end_exploration_time_step` + 1 and needs the standardization statistics,
        which :meth:`update` computes at the first time step >= `standardize_start_time_step` at which the replay
        buffer holds `batch_size` transitions (and, for MARLISA, at least as many as its PCA has components).
        Only if the schedule cannot meet this are defaults adapted, in order: the default
        `standardize_start_time_step` waits for the minimum number of transitions, the default `batch_size` shrinks
        to the transitions collected by `standardize_start_time_step`, and the default `end_exploration_time_step`
        moves to the time step before standardization. Schedules that already meet it are left unchanged.

        Parameters
        ----------
        batch_size: int, optional
            User-given batch size, None if it is the default.
        standardize_start_time_step: int, optional
            User-given earliest standardization time step, None if it is the default.
        end_exploration_time_step: int, optional
            User-given end of exploration, None if it is the default.

        Raises
        ------
        ValueError
            If the schedule cannot be met without changing given values.
        """

        delay = self._replay_buffer_delay
        minimum = self._minimum_standardization_size
        capacity = int(self.replay_buffer_capacity)

        def is_consistent() -> bool:
            time_step = self._get_standardization_time_step()

            return 1 <= self.batch_size <= capacity\
                and time_step <= self.end_exploration_time_step + 1\
                    and min(time_step - delay, capacity) >= minimum

        if standardize_start_time_step is None and not is_consistent():
            self.standardize_start_time_step = max(self.standardize_start_time_step, minimum + delay)

        if batch_size is None and not is_consistent():
            self.batch_size = int(min(self.batch_size, capacity, max(self.standardize_start_time_step - delay, 1)))

        if end_exploration_time_step is None and not is_consistent():
            self.end_exploration_time_step = max(self.end_exploration_time_step, self._get_standardization_time_step() - 1)

        name = type(self).__name__
        time_step = self._get_standardization_time_step()

        if not 1 <= self.batch_size <= capacity:
            raise ValueError(f'{name}: batch_size ({self.batch_size}) must be between 1 and replay_buffer_capacity ({capacity}).')

        if time_step > self.end_exploration_time_step + 1:
            raise ValueError(
                f'{name} uses its policy after end_exploration_time_step ({self.end_exploration_time_step}) but cannot'
                f' standardize observations before time step {time_step}: that needs time step >= standardize_start_time_step'
                f' ({self.standardize_start_time_step}) and batch_size ({self.batch_size}) transitions in the replay buffer'
                + (f', which receives its first transition at time step {delay + 1}' if delay > 0 else '')
                + f'. Set end_exploration_time_step >= {time_step - 1}, or lower standardize_start_time_step or batch_size.'
            )

        if min(time_step - delay, capacity) < minimum:
            raise ValueError(
                f'{name} would standardize its replay buffer at time step {time_step} with'
                f' {min(time_step - delay, capacity)} transitions, but needs at least {minimum} (PCA n_components).'
                ' Raise standardize_start_time_step, batch_size or replay_buffer_capacity, or lower pca_compression.'
            )

    def get_encoded_observations(self, index: int, observations: List[float]) -> npt.NDArray[np.float64]:
        return np.array([j for j in np.hstack(self.encoders[index]*np.array(observations, dtype=float)) if j != None], dtype = float)

    def set_networks(self, internal_observation_count: int = None, observation_dimensions: List[int] = None):
        internal_observation_count = 0 if internal_observation_count is None else internal_observation_count

        for i in range(len(self.action_dimension)):
            observation_dimension = (
                self.observation_dimension[i] + internal_observation_count
                if observation_dimensions is None else observation_dimensions[i]
            )
            # init networks
            self.soft_q_net1[i] = SoftQNetwork(observation_dimension, self.action_dimension[i], self.hidden_dimension).to(self.device)
            self.soft_q_net2[i] = SoftQNetwork(observation_dimension, self.action_dimension[i], self.hidden_dimension).to(self.device)
            self.target_soft_q_net1[i] = SoftQNetwork(observation_dimension, self.action_dimension[i], self.hidden_dimension).to(self.device)
            self.target_soft_q_net2[i] = SoftQNetwork(observation_dimension, self.action_dimension[i], self.hidden_dimension).to(self.device)

            for target_param, param in zip(self.target_soft_q_net1[i].parameters(), self.soft_q_net1[i].parameters()):
                target_param.data.copy_(param.data)

            for target_param, param in zip(self.target_soft_q_net2[i].parameters(), self.soft_q_net2[i].parameters()):
                target_param.data.copy_(param.data)

            # Policy
            self.policy_net[i] = PolicyNetwork(observation_dimension, self.action_dimension[i], self.action_space[i], self.action_scaling_coefficient, self.hidden_dimension, generator=self._torch_generator).to(self.device)
            self.soft_q_optimizer1[i] = optim.Adam(self.soft_q_net1[i].parameters(), lr=self.lr)
            self.soft_q_optimizer2[i] = optim.Adam(self.soft_q_net2[i].parameters(), lr=self.lr)
            self.policy_optimizer[i] = optim.Adam(self.policy_net[i].parameters(), lr=self.lr)
            self.target_entropy[i] = -np.prod(self.action_space[i].shape).item()

    def set_encoders(self) -> List[List[Encoder]]:
        encoders = super().set_encoders()

        for i, o in enumerate(self.observation_names):
            for j, n in enumerate(o):
                if n == 'net_electricity_consumption':
                    encoders[i][j] = RemoveFeature()
            
                else:
                    pass

        return encoders

class SACRBC(SAC):
    r"""Uses a rule-based controller to select actions during exploration before using :py:class:`citylearn.agents.sac.SAC`.

    If a wrapper of `env` rescales the actions, the baselines of :py:mod:`citylearn.agents.baseline` and the default
    schedules of the hour-based controllers raise a `ValueError`. Other controllers are not checked and must return the
    actions that the wrapper expects. A subclass of the learner can convert the actions of its controller, as
    `docs/baselines.md` shows.

    Parameters
    ----------
    env: CityLearnEnv
        CityLearn environment.
    rbc: Union[Agent, type, str], optional
        Controller used to select actions during exploration: an :py:class:`citylearn.agents.base.Agent` instance
        built on the same `env`, an agent class, or the import path of an agent class, e.g.
        `'citylearn.agents.baseline.RBCBasicPolicy'`. Any agent qualifies, including
        :py:class:`citylearn.agents.rbc.RBC` and its subclasses and the rule baselines of
        :py:mod:`citylearn.agents.baseline`. Defaults to :py:class:`citylearn.agents.rbc.RBC`.

        If the `env` of the learner is replaced, the learner explores with a copy of its guide that has the new
        environment, without the wrappers if the environment of the guide had none. It makes the copy when the guide
        has to act. The guide itself stays as it is, because other learners can use it too. Assign `rbc.env` as well
        to keep the same guide. A guide that was built on another environment than that of the learner keeps it.

        An agent class of your own must therefore have an assignable `env` and keep its state in ordinary attributes,
        without `__slots__`. It must read the buildings and their devices through `env`, or take them again when `env`
        is assigned. The class can refuse an environment by raising an error. The learner can still be evaluated there,
        and it raises the error when the guide has to act.

    Other Parameters
    ----------------
    **kwargs : Any
        Other keyword arguments used to initialize super class. When `rbc` is a class or an import path, the
        keyword arguments that the learner's own constructors do not declare, such as `action_map` for
        :py:class:`citylearn.agents.rbc.HourRBC` or the hyperparameters of a rule baseline, are also passed to
        the `rbc` constructor. The learner's hyperparameters (e.g. `lr`, `batch_size`, `hidden_dimension`) are not.
    """

    # Whether the guide follows the learner to another environment. A guide that was built on an environment of its own
    # keeps it. Learners that an older release saved do not have these attributes.
    _rbc_follows_env = True
    # Whether the guide was built on the environment without its wrappers.
    _rbc_env_is_unwrapped = False
    _rbc_env_is_outdated = False
    # A learner class of the user can have its guide in a property `rbc` of its own.
    __rbc = None

    def __init__(self, env: CityLearnEnv, rbc: Union[Agent, type, str] = None, **kwargs: Any):
        super().__init__(env, **kwargs)
        self.__set_rbc(rbc, **kwargs)

    @Agent.env.setter
    def env(self, env: CityLearnEnv):
        if env is not getattr(self, 'env', None):
            # The guide gets the environment when it has to act, because it can refuse one that only evaluates the
            # learner.
            self._rbc_env_is_outdated = True

        Agent.env.fset(self, env)

    def __setstate__(self, state: Mapping[str, Any]):
        super().__setstate__(state)

        if '_rbc_follows_env' not in state and getattr(self, 'env', None) is not None:
            from citylearn.agents.baseline import _RuleBaselineAgent

            # An older release saved the learner. A rule baseline must have the environment of the learner. It has
            # another one if that release left it behind when the environment was replaced.
            self._rbc_follows_env = isinstance(self.__rbc, _RuleBaselineAgent) or self.__shares_env(self.__rbc)
            self._rbc_env_is_outdated = True

    def __shares_env(self, rbc: Any) -> bool:
        """Return whether the guide has the environment of the learner, or none."""

        rbc_env = getattr(rbc, 'env', None)
        return rbc_env is None or getattr(rbc_env, 'unwrapped', None) is self.env.unwrapped

    def __update_rbc(self):
        """Continue with a copy of the guide on the environment of the learner, unless the guide has it already."""

        rbc = self.__rbc
        # A guide has no `env` if its class leaves out the environment when it is saved, or if it never had one. The
        # constructor of Agent sets a `uid`. A guide without both usually needs no environment, so it stays as it is.
        needs_env = isinstance(rbc, Agent) and (hasattr(rbc, 'env') or hasattr(rbc, 'uid'))
        rbc_env = getattr(rbc, 'env', None)

        if self._rbc_follows_env and needs_env and (rbc_env is None or rbc_env.unwrapped is not self.env.unwrapped):
            is_unwrapped = self._rbc_env_is_unwrapped if rbc_env is None else rbc_env is rbc_env.unwrapped
            rbc = self.__copy_rbc()
            rbc.env = self.env.unwrapped if is_unwrapped else self.env

        self.__validate_rbc_instance(rbc)
        self.__rbc = rbc
        self._rbc_env_is_outdated = False

    def __copy_rbc(self) -> Agent:
        """Return an independent copy of the guide, because other learners can have the same guide."""

        guide = self.__rbc
        environments = (self.env, getattr(guide, 'env', None))
        shared = [self, *(e for env in environments if env is not None for e in (env, env.unwrapped))]

        while True:
            rbc = object.__new__(type(guide))
            memo = {id(guide): rbc, **{id(value): value for value in shared}}

            try:
                for name, value in vars(guide).items():
                    vars(rbc)[name] = deepcopy(value, memo)
            except Exception:
                # The copy shares an attribute that cannot be copied, for example a lock. The other attributes are
                # copied anew, because they can refer to parts of this one.
                shared.append(value)
            else:
                return rbc

    @property
    def rbc(self) -> Agent:
        """Controller used to select actions during exploration."""

        return self.__rbc

    @classmethod
    def _learner_parameter_names(cls) -> Set[str]:
        """Keyword arguments declared by the learner's constructors, which are not forwarded to the RBC."""

        names = set()

        for klass in cls.__mro__:
            if not (isinstance(klass, type) and issubclass(klass, Agent)) or '__init__' not in vars(klass):
                continue

            for name, parameter in inspect.signature(vars(klass)['__init__']).parameters.items():
                if parameter.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
                    names.add(name)

        return names - {'self', 'env', 'rbc'}

    def __set_rbc(self, rbc: Union[Agent, type, str, Callable[..., Agent]], **kwargs):
        learner_parameters = self._learner_parameter_names()
        rbc_kwargs: Dict[str, Any] = {k: v for k, v in kwargs.items() if k not in learner_parameters}

        if rbc is None:
            rbc = RBC(self.env, **rbc_kwargs)
        
        elif isinstance(rbc, Agent):
            pass

        elif isinstance(rbc, str):
            rbc = self.env.unwrapped.load_agent(rbc, env=self.env, **rbc_kwargs)

        elif callable(rbc):
            rbc = rbc(self.env, **rbc_kwargs)

        else:
            raise TypeError(
                'rbc must be an Agent instance, an Agent class or the import path of an Agent class, '
                f'got {type(rbc).__name__}.'
            )

        self.__validate_rbc_instance(rbc)
        self.__rbc = rbc
        self._rbc_follows_env = self.__shares_env(rbc)
        rbc_env = getattr(rbc, 'env', None)
        self._rbc_env_is_unwrapped = rbc_env is not None and rbc_env is getattr(rbc_env, 'unwrapped', None)
        self._rbc_env_is_outdated = False

    def __validate_rbc_instance(self, rbc: Agent):
        # The rule baselines read the entity observations of their own environment, not the observations passed
        # to predict(), so one built on another environment would act on that environment's state.
        from citylearn.agents.baseline import _RuleBaselineAgent

        if (
            isinstance(rbc, _RuleBaselineAgent)
            and rbc.env is not None
            and rbc.env.unwrapped is not self.env.unwrapped
        ):
            raise ValueError(f'{type(rbc).__name__} passed as rbc must be built on the same environment as the agent.')

        # The actions of the guide pass through the wrappers of the learner's environment. A callable may return an
        # object that is not an Agent.
        if isinstance(rbc, Agent) and rbc._physical_action_units and not (
            rbc.converts_action_units or self.converts_action_units
        ):
            require_physical_action_units(self.env, type(rbc).__name__)

    def get_exploration_prediction(self, observations: List[float]) -> List[float]:
        """Return the actions of :attr:`rbc`."""

        if self._rbc_env_is_outdated and self.env is not None:
            self.__update_rbc()

        return self.rbc.predict(observations)