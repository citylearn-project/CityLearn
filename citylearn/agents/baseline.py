# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Non-learning reference controllers: business-as-usual (BAU) and rule-based baselines.

All controllers in this module read the same named, unnormalized observations,
built from the entity observation payload (see
:mod:`citylearn.agents._entity_observations`). They work with the flat and the
entity interface and return flat-like action vectors in
``env.action_names`` order.

==========================================  ==========================================================
Agent                                       Behaviour
==========================================  ==========================================================
:class:`BusinessAsUsualAgent`               Reference BAU. Charges a connected EV at once, at full
                                            power, to 100% (default) or up to the user's requested
                                            departure SOC (``ev_charge_target='requested'``);
                                            starts appliances at the first admissible step; the
                                            home battery stores PV surplus and serves local import.
                                            With ``hvac='dataset_demand'`` (default on datasets
                                            with HVAC actions) the HVAC delivers the dataset's
                                            heating and cooling demand.
:class:`RBCBasicPolicy`                     Current price and service urgency for EVs and
                                            appliances; battery self-consumption.
:class:`RBCSmartPolicy`                     Price and local PV-surplus forecasts schedule EVs and
                                            appliances; battery combines self-consumption,
                                            arbitrage and reserve. Uses only building-local and
                                            public observations.
:class:`RBCCommunityPolicy`                 Smart plus energy shareable between members. When the
                                            community market is enabled, batteries support expensive
                                            periods once community import reaches a trigger
                                            (15 kW by default). Without a market it shares no energy.
:class:`RBCMarketPolicy`                    Smart local equipment dispatch plus rational peer-to-peer
                                            bidding and cleared-contract battery delivery when a
                                            bid-based ``community_market`` mechanism is active.
==========================================  ==========================================================

The four RBCs also run the HVAC (``heating_device``, ``cooling_device``,
``cooling_or_heating_device``) at the dataset's heating and cooling demand, as the
BAU does (``hvac='dataset_demand'``, the default; pass ``hvac='off'`` for zero HVAC actions).
They do not optimise the HVAC.
On datasets without HVAC actions this changes nothing.

The policies are ported from the Soft-CPS Algorithms baselines and keep their
audited defaults. Keyword arguments override the engine hyperparameters, for
example ``RBCCommunityPolicy(env, community_import_threshold_kw=10.0)``.
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from gymnasium import spaces

from citylearn.agents import _baseline_engine as engines
from citylearn.agents._entity_observations import EntityObservationFlattener
from citylearn.agents.base import Agent
from citylearn.citylearn import CityLearnEnv


class _RuleBaselineAgent(Agent):
    """CityLearn agent wrapper around a rule-based baseline engine."""

    ENGINE_CLASS: ClassVar[type] = engines.NormalTargetPolicy
    DEFINITION_VERSION: ClassVar[str] = ''
    _physical_action_units = True
    #: HVAC behaviours: ``'off'`` sends zero, ``'dataset_demand'`` delivers the dataset demand.
    HVAC_MODES: ClassVar[Tuple[str, ...]] = ('off', 'dataset_demand')
    _HVAC_ACTIONS: ClassVar[Tuple[str, ...]] = ('heating_device', 'cooling_device', 'cooling_or_heating_device')
    #: HVAC behaviour; subclasses set it before the base constructor runs.
    hvac: str = 'off'
    #: Groups of entity observations (:py:attr:`citylearn.internal.entity_interface.CityLearnEntityInterfaceService.
    #: OPTIONAL_OBSERVATION_GROUPS`) whose features the engine never reads. The payload the agent builds itself leaves
    #: them out; the layout, and with it the observation names the engine sees, does not change.
    UNREAD_OBSERVATION_GROUPS: ClassVar[Tuple[str, ...]] = ()
    _use_current_step_load = False
    # There is no engine before the constructor builds it, and none in agents that release 3.3 or older saved.
    _engine = None
    # Values the Algorithms configuration layer resolves for every rule policy;
    # without them the engines fall back to the BAU self-consumption threshold.
    DEFAULT_HYPERPARAMETERS: ClassVar[Mapping[str, Any]] = {
        'community_surplus_threshold_kw': 0.25,
        'storage_discharge_import_threshold_kw': 0.25,
    }

    def __init__(self, env: CityLearnEnv, *, random_seed: Optional[int] = None, **hyperparameters: Any):
        # Like every CityLearn agent, the rule agents take their seed from the environment, and they draw no
        # random numbers. `random_seed` is accepted for the same keywords as the other agents (the CLI's
        # -rs passes it) and is not an engine hyperparameter.
        self._hyperparameters: Dict[str, Any] = dict(hyperparameters)
        self._engine = None
        self._flattener: Optional[EntityObservationFlattener] = None
        self._layouts: List[Any] = []
        self._load_positions: List[Optional[int]] = []
        self._attached_topology_version: Optional[int] = None
        super().__init__(env)
        self._start_engine()

    @Agent.env.setter
    def env(self, env: CityLearnEnv):
        """Assign an environment. The agent starts anew on another one; None detaches it, for example to save it."""

        # A class of the user can leave out the environment when it is saved.
        keep = self._engine is None or env is None or env is getattr(self, 'env', None)
        Agent.env.fset(self, env)

        if keep:
            return

        self._read_environment_layout()
        self.seconds_per_time_step = env.unwrapped.seconds_per_time_step
        self.time_step_ratio = env.unwrapped.time_step_ratio
        self.episode_tracker = env.unwrapped.episode_tracker
        self.random_seed = env.unwrapped.random_seed
        # The random streams start anew too, as in a new agent.
        self.__dict__.pop('_random_generators', None)
        self._seed_action_spaces()
        self._start_engine()

    def _start_engine(self):
        """Build the engine for :attr:`env` and clear the action history."""

        # Entity-interface envs also accept flat-like action payloads. Keep
        # agent bookkeeping in flat space so the policy works in both modes.
        self.observation_space = self.env.unwrapped.flat_observation_space
        self.action_space = self.env.unwrapped.flat_action_space
        self.reset()
        # The engine parses the schema and the EV files once; resets keep it.
        self._engine = self._build_engine()
        # No observation payload exists yet, so the first attach builds one.
        # Later attaches reuse the payload passed to predict().
        self._attach(None)

    @property
    def hyperparameters(self) -> Dict[str, Any]:
        """Hyperparameters passed to the policy engine (explicit overrides only)."""

        return dict(self._hyperparameters)

    def _build_engine(self):
        env = self.env.unwrapped
        config = {
            'algorithm': {'hyperparameters': {**self.DEFAULT_HYPERPARAMETERS, **self._hyperparameters}},
            'simulator': {
                'schema': env.schema if isinstance(env.schema, dict) else None,
                'root_directory': getattr(env, 'root_directory', None),
            },
        }
        engine = self.ENGINE_CLASS(config)
        unknown = sorted(key for key in self._hyperparameters if not hasattr(engine, key))
        if unknown:
            raise ValueError(f'{type(self).__name__} got unknown hyperparameters: {unknown}.')
        return engine

    def _attach(self, payload: Optional[Mapping[str, Any]]):
        env = self.env.unwrapped
        if getattr(env, 'topology_mode', 'static') == 'dynamic':
            # Members and assets can change between steps and episodes.
            self.action_space = env.flat_action_space
            self.action_names = env.action_names
            self.observation_space = env.flat_observation_space
            self.observation_names = env.observation_names
            self.building_metadata = env.get_metadata()['buildings']
        self._flattener = EntityObservationFlattener(env.entity_specs)
        names, _ = self._flattener.flatten(self._payload(payload))
        buildings = env.buildings
        # The engines control batteries, EV chargers and flexible appliances.
        # Other active actions (thermal storage, ...) receive zero, clipped to
        # their bounds, as in earlier CityLearn baselines. The HVAC actions are
        # zero too unless `hvac` is 'dataset_demand' (_set_uncontrolled_actions).
        self._layouts = []
        engine_names, engine_spaces = [], []
        for building in buildings:
            active = list(building.active_actions)
            low = np.asarray(building.action_space.low, dtype='float64')
            high = np.asarray(building.action_space.high, dtype='float64')
            controlled = [i for i, name in enumerate(active) if self._is_controlled_action(name)]
            idx = np.asarray(controlled, dtype=int)
            self._layouts.append((controlled, np.clip(0.0, low, high)))
            engine_names.append([active[i] for i in controlled])
            engine_spaces.append(spaces.Box(low=low[idx], high=high[idx], dtype='float64'))
        metadata = {
            'seconds_per_time_step': env.seconds_per_time_step,
            'building_names': [b.name for b in buildings],
            'community_market': {
                'enabled': bool(getattr(env, 'community_market_enabled', False)),
                'local_price_ratio_to_grid_import': getattr(env, 'community_market_sell_ratio', 1.0),
                'grid_export_price': getattr(env, 'community_market_grid_export_price', 0.0),
            },
        }
        if self._use_current_step_load:
            # The engine receives the loads as energies per control step (_with_control_step_loads).
            metadata['current_step_load_ratios'] = tuple(1.0 for _ in buildings)
        self._load_positions = [n.index('non_shiftable_load') if 'non_shiftable_load' in n else None for n in names]
        self._engine.attach_environment(
            observation_names=names,
            action_names=engine_names,
            action_space=engine_spaces,
            observation_space=[None for _ in buildings],
            metadata=metadata,
        )
        self._attached_topology_version = int(getattr(env, 'topology_version', 0))

    @staticmethod
    def _is_controlled_action(name: str) -> bool:
        return (
            name == 'electrical_storage'
            or name.startswith('electric_vehicle_storage')
            or name.startswith('deferrable_appliance')
        )

    def _payload(self, observations: Any) -> Mapping[str, Any]:
        if isinstance(observations, Mapping) and 'tables' in observations:
            return observations
        env = self.env.unwrapped
        # None is used only by _attach(None) during initialization to discover the layout.
        # Under robustness, predict() applies the environment's observation view (both for flat
        # observations and for predict([])), keeping all BAU and rule baselines aligned with an
        # external rollout; when robustness is disabled, unread groups stay skipped (#498).
        robust = observations is not None and bool(getattr(getattr(env, '_robustness_service', None), 'enabled', False))
        skip = () if robust else self._unread_observation_groups(env)
        payload = env._entity_service.observation_payload(skip=skip)
        if robust:
            payload = env._robustness_service.entity_observation_view(payload)
        return payload

    def _unread_observation_groups(self, env) -> Tuple[str, ...]:
        """:py:attr:`UNREAD_OBSERVATION_GROUPS` that `env`'s observation names keep apart from the ones the engine reads."""

        groups = self.UNREAD_OBSERVATION_GROUPS
        if 'charger_action_feedback' in groups and any(
            str(charger.charger_id).endswith('electrical_storage')
            for building in env.buildings for charger in building.electric_vehicle_chargers or []
        ):
            # The engines read the storage action feedback by names that end in 'electrical_storage::<feature>',
            # which the action feedback of a charger with such an id also ends in.
            groups = tuple(group for group in groups if group != 'charger_action_feedback')
        return groups

    def predict(self, observations: Any, deterministic: bool = None) -> List[List[float]]:
        env = self.env.unwrapped
        if env.time_step == 0 and self.time_step != 0:
            self.reset()
        payload = self._payload(observations)
        if int(getattr(env, 'topology_version', 0)) != self._attached_topology_version:
            self._attach(payload)

        _, values = self._flattener.flatten(payload)
        values = self._with_control_step_loads(values)
        per_building = []
        # The layouts follow env.buildings, attached again above when the topology changes.
        for building, (controlled, zeros), vector in zip(env.buildings, self._layouts, self._engine.predict(values)):
            full = [float(v) for v in zeros]
            for position, value in zip(controlled, vector):
                full[position] = float(value)
            self._set_uncontrolled_actions(building, full)
            per_building.append(full)
        actions = [[v for vector in per_building for v in vector]] if env.central_agent else per_building
        self.actions = actions
        self.next_time_step()
        return actions

    def _with_control_step_loads(self, values: Sequence[np.ndarray]) -> List[np.ndarray]:
        """Return `values` with each `non_shiftable_load` as the energy of one control step (kWh), for the engine.

        The observation holds the energy of one dataset step, while the engines divide it by the length of the
        control step to get a power. The steps differ only with ``time_step_ratio_mode='compress'``. Values
        that are not positive, such as the default replacement of a missing observation, stay as they are.
        """

        converted = []

        for building, position, vector in zip(self.env.unwrapped.buildings, self._load_positions, values):
            ratio = float(building.time_step_ratio or 1.0)

            if position is not None and ratio != 1.0 and vector[position] > 0.0:
                vector = vector.copy()
                vector[position] *= ratio

            converted.append(vector)

        return converted

    @classmethod
    def _validate_hvac(cls, hvac: str) -> str:
        if hvac not in cls.HVAC_MODES:
            raise ValueError(f'hvac must be one of {list(cls.HVAC_MODES)}, got {hvac!r}.')

        return hvac

    def _set_uncontrolled_actions(self, building: Any, actions: List[float]):
        """Set the actions the engine does not control in `actions`, the building's vector.

        With ``hvac='dataset_demand'`` the HVAC actions deliver the dataset demand (see
        :meth:`dataset_demand_hvac_action`), clipped to the action bounds. Every other one stays zero.
        """

        if self.hvac == 'off':
            return

        active = list(building.active_actions)
        low, high = building.action_space.low, building.action_space.high

        for position, name in enumerate(active):
            if name in self._HVAC_ACTIONS:
                value = self.dataset_demand_hvac_action(building, name)
                actions[position] = float(np.clip(value, low[position], high[position]))

    @staticmethod
    def dataset_demand_hvac_action(building: Any, name: str) -> float:
        """Action of HVAC action `name` that delivers the building's dataset demand at its current time step.

        The LSTM buildings turn an action `a` into the output of the device run at ``a*nominal_power`` over
        the dataset step, so `a` is the device input for the demand over the nominal input over that step.
        The value is not clipped. Zero when there is no demand, no device or the ``hvac_mode`` excludes the
        service; for ``cooling_or_heating_device`` the larger of the two services sets the sign.
        """

        from citylearn.energy_model import HeatPump

        time_step = building.time_step
        simulation = building.energy_simulation
        mode = int(simulation.hvac_mode[time_step])
        temperature = float(building.weather.outdoor_dry_bulb_temperature[time_step])
        hours = building._dataset_step_hours()

        def fraction(heating: bool) -> float:
            if mode not in ((2, 3) if heating else (1, 3)):
                return 0.0

            series = simulation.heating_demand_without_control if heating else simulation.cooling_demand_without_control
            demand = float(series[time_step])
            device = building.heating_device if heating else building.cooling_device
            nominal = float(getattr(device, 'nominal_power', 0.0) or 0.0)

            if not demand > 0.0 or not nominal > 0.0 or not hours > 0.0:
                return 0.0

            if isinstance(device, HeatPump):
                electricity = device.get_input_power(demand, temperature, heating)
            else:
                electricity = device.get_input_power(demand)

            value = float(electricity)/(nominal*hours)
            return value if np.isfinite(value) and value > 0.0 else 0.0

        if name == 'heating_device':
            return fraction(True)

        if name == 'cooling_device':
            return fraction(False)

        heating, cooling = fraction(True), fraction(False)
        return heating if heating >= cooling else -cooling

    @classmethod
    def _env_has_hvac_actions_for(cls, env: Any) -> bool:
        env = getattr(env, 'unwrapped', env)
        topology = getattr(env, '_topology_service', None)
        pool = getattr(topology, 'member_pool', None) or {}
        seen = set()
        for building in (
            *(getattr(env, 'buildings', None) or ()),
            *(getattr(env, '_all_buildings', None) or ()),
            *pool.values(),
        ):
            if building is None or id(building) in seen:
                continue
            seen.add(id(building))
            if any(name in cls._HVAC_ACTIONS for name in (getattr(building, 'active_actions', None) or ())):
                return True
        return False

    def _env_has_hvac_actions(self) -> bool:
        return self._env_has_hvac_actions_for(self.env)

    def _identity_hvac(self) -> Optional[str]:
        """HVAC value recorded in :meth:`comparison_identity`, or None to leave it out."""

        return None if self.hvac == 'off' else self.hvac

    def comparison_identity(self):
        from citylearn import __version__
        parameters = {'definition_version': self.DEFINITION_VERSION}
        if hasattr(self, 'ev_charge_target'):
            parameters['ev_charge_target'] = self.ev_charge_target
        hvac = self._identity_hvac()
        if hvac is not None:
            # Only when it acts, so the identity without HVAC is the one of earlier releases.
            parameters['hvac'] = hvac
        for key, value in sorted(vars(self._engine).items()):
            if key.startswith('_') or not isinstance(value, (bool, int, float, str)):
                continue
            if isinstance(value, float) and not np.isfinite(value):
                continue
            parameters[key] = value
        return dict(
            implementation=type(self).__module__ + '.' + type(self).__qualname__,
            version=__version__, parameters=parameters, observation_access='entity_observations',
        )

    def reset(self):
        super().reset()
        engine = self._engine
        if engine is None:
            return
        # The dataset info and the attachment depend on the schema and the
        # observation layout, not on the episode. Clear only the caches.
        engine._dispatch_budgets = {}
        engine._obs_match_cache = {}
        engine._storage_suffix_cache = {}
        if getattr(self.env.unwrapped, 'topology_mode', 'static') == 'dynamic':
            # Reset restores the initial members and assets and replays the
            # topology events, so attach again to the next observation payload.
            self._attached_topology_version = None


class BusinessAsUsualAgent(_RuleBaselineAgent):
    """Reference BAU: immediate EV charging, earliest appliance start, PV self-consumption.

    A connected EV is charged at once and at maximum power. With
    ``ev_charge_target='full'`` (default, ``immediate-full-charge-v4``) it charges
    to 100%, as the BAU of CityLearn 3.1–3.3 did. With
    ``ev_charge_target='requested'`` (``immediate-user-target-v3``) it stops at the
    user's requested departure SOC: the last command is limited to the remaining
    energy gap, and when that command is below the charger minimum the last step
    charges at the minimum and crosses the target slightly. Appliances start at the first admissible
    step and the home battery uses settled previous-step demand and PV when
    estimating local surplus or import.

    The HVAC follows `hvac`. With ``'off'`` the ``heating_device``, ``cooling_device`` and
    ``cooling_or_heating_device`` actions are zero, as in CityLearn 3.6.0, so on datasets with HVAC actions
    the BAU buildings are neither heated nor cooled (#362). With
    ``'dataset_demand'`` each step the HVAC action is the fraction of the device's nominal power that
    delivers the dataset's own heating or cooling demand (``heating_demand_without_control`` and
    ``cooling_demand_without_control`` of the energy simulation, the as-simulated demand of the building
    file), clipped to the action bounds; the device limits (nominal power, outage supply) cap it as for any
    action. That is a thermostat that meets the
    load without optimisation. The demand is used only in the steps whose ``hvac_mode`` allows that service.
    The default, ``None``, is ``'dataset_demand'`` when the environment has HVAC actions, and ``'off'``
    without HVAC actions, which keeps the definition and identity of earlier releases there. With ``None``, the agent
    chooses again when its `env` is replaced, also if :py:attr:`hvac` was changed in between. Pass the mode here to
    keep it.

    Choose the BAU that ``evaluate_v2()`` uses with the environment's
    ``business_as_usual_ev_charge_target`` and ``baseline_version``.
    """

    #: Suffix of the definition identifier when the BAU delivers the dataset HVAC demand.
    HVAC_DEFINITION_SUFFIX: ClassVar[str] = '+hvac-dataset-demand-v1'

    EV_CHARGE_TARGETS: ClassVar[Mapping[str, Tuple[type, str]]] = {
        'requested': (engines.NormalTargetPolicy, 'immediate-user-target-v3'),
        'full': (engines.NormalPolicy, 'immediate-full-charge-v4'),
    }
    ENGINE_CLASS = engines.NormalPolicy
    DEFINITION_VERSION = 'immediate-full-charge-v4'
    _use_current_step_load = False
    # Whether `hvac` was left at None, so that it follows the environment. An agent that an older release saved keeps
    # the behaviour that it was saved with.
    _hvac_follows_environment = False
    # NormalPolicy and NormalTargetPolicy read no derived forecast, temporal or flexible-capacity feature and no action
    # feedback of the chargers and appliances: building these features was the largest part of the BAU sidecar's
    # observation time (#498). They read the storage action feedback, which stays.
    UNREAD_OBSERVATION_GROUPS = (
        'derived_forecasts', 'temporal', 'flexible_capacity', 'charger_action_feedback', 'deferrable_action_feedback',
    )

    def __init__(self, env: CityLearnEnv, ev_charge_target: str = 'full', hvac: Optional[str] = None,
                 **hyperparameters: Any):
        self._hvac_follows_environment = hvac is None
        self.hvac = self.hvac_mode_for(env) if hvac is None else self._validate_hvac(hvac)
        self.ev_charge_target = str(ev_charge_target)
        super().__init__(env, **hyperparameters)

    def _start_engine(self):
        if self._hvac_follows_environment:
            self.hvac = self.hvac_mode_for(self.env)

        self.ENGINE_CLASS, self.DEFINITION_VERSION = self.definition(self.ev_charge_target, self.hvac)
        super()._start_engine()

    @classmethod
    def definition(cls, ev_charge_target: str, hvac: str = 'off') -> Tuple[type, str]:
        """Return the engine and the reproducible BAU definition identifier."""

        try:
            engine, identifier = cls.EV_CHARGE_TARGETS[str(ev_charge_target)]
        except KeyError:
            raise ValueError(
                f"ev_charge_target must be one of {sorted(cls.EV_CHARGE_TARGETS)}, got {ev_charge_target!r}."
            ) from None

        if cls._validate_hvac(hvac) == 'dataset_demand':
            identifier += cls.HVAC_DEFINITION_SUFFIX

        return engine, identifier

    @classmethod
    def hvac_mode_for(cls, env: Any) -> str:
        """Default HVAC behaviour of the BAU on `env`.

        ``'dataset_demand'`` on an environment with HVAC actions, ``'off'`` otherwise: where no building has an
        HVAC action both run the same, and ``'off'`` keeps the BAU definition and identity of earlier releases.
        """

        return 'dataset_demand' if cls._env_has_hvac_actions_for(env) else 'off'


class _RuleBasedPolicy(_RuleBaselineAgent):
    """Rule-based controller: the engine dispatches storage, EVs and appliances, the HVAC meets the dataset demand.

    With ``hvac='dataset_demand'`` (default) the HVAC actions deliver the dataset's own heating and cooling
    demand at each step, as the BAU does: a thermostat that meets the load,
    without optimisation. ``hvac='off'`` sends zero, as these controllers did before. On datasets without
    HVAC actions both give the same results.
    """

    #: Suffix of the definition identifier when the HVAC delivers the dataset demand on a dataset with HVAC.
    HVAC_DEFINITION_SUFFIX: ClassVar[str] = '+hvac-dataset-demand-v1'
    # Plan the battery, EV and appliance budget from settled previous-step load and PV,
    # matching the causal RL/MPC observation boundary (#523).
    _use_current_step_load = False

    def __init__(self, env: CityLearnEnv, hvac: str = 'dataset_demand', **hyperparameters: Any):
        self.hvac = self._validate_hvac(hvac)
        super().__init__(env, **hyperparameters)

    def _identity_hvac(self) -> Optional[str]:
        # Recorded only where it acts, so runs without HVAC actions keep the identity of earlier releases.
        return super()._identity_hvac() if self._env_has_hvac_actions() else None

    def comparison_identity(self):
        identity = super().comparison_identity()
        if self._identity_hvac() is not None:
            identity['parameters']['definition_version'] += self.HVAC_DEFINITION_SUFFIX
        return identity


class RBCBasicPolicy(_RuleBasedPolicy):
    """Current-price and service-urgency scheduling with battery self-consumption.

    EVs receive the minimum charge that meets their departure target, raised to
    ``ev_price_charge_rate`` when the current price is cheap. Appliances start
    when urgent or cheap. The default price thresholds
    (``basic_cheap_price_eur_kwh=0.0765``, ``basic_expensive_price_eur_kwh=0.1078``)
    are the terciles of the 2023 Portuguese day-ahead price; set them for other
    tariffs, or use ``basic_price_policy='forecast_relative'`` to compare the
    current price with the price forecast instead.
    """

    ENGINE_CLASS = engines.RBCBasicPolicy
    DEFINITION_VERSION = 'basic-v4'


class RBCSmartPolicy(_RuleBasedPolicy):
    """Forecast-aware, strictly building-local rule-based controller.

    Price and local PV-surplus forecasts schedule EV charging and appliance
    starts; the home battery combines self-consumption, price arbitrage and a
    service reserve. Community observations are ignored.
    """

    ENGINE_CLASS = engines.RBCSmartLocalPolicy
    DEFINITION_VERSION = 'smart-local-v4'


class RBCCommunityPolicy(_RuleBasedPolicy):
    """Smart controller extended with community energy sharing.

    With the community market enabled, shareable surplus from other members is
    treated as discounted energy, and batteries help during expensive periods
    once community import reaches ``community_import_threshold_kw`` (15 kW by
    default; a trigger, not a hard cap). Without a community market it uses the
    same economic rules as :class:`RBCSmartPolicy`, without sharing energy, but it
    is not restricted to building-local observations.
    """

    ENGINE_CLASS = engines.RBCCommunityPolicy
    DEFINITION_VERSION = 'community-v4'


class RBCMarketPolicy(RBCSmartPolicy):
    """Rule-based controller for bid-based peer-to-peer electricity markets.

    Combines :class:`RBCSmartPolicy` device scheduling (BESS, EV chargers,
    deferrable appliances, and ``dataset_demand`` HVAC) with:

    1. **Contract-aware battery dispatch for step** ``t``: when a positive P2P
       sale ``q_{i,t} < 0`` cleared at ``t - 1 -> t``, discharges available
       battery energy to back the contracted export rather than paying the
       higher grid import price on a shortfall; when a positive P2P purchase
       ``q_{i,t} > 0`` exceeds local demand, charges the battery to absorb the
       contracted energy instead of curtailing it.
    2. **Causal P2P bidding for step** ``t + 1``: submits normalized
       ``(market_bid_quantity, market_bid_price)`` (or stepped levels ``1..K``
       when ``bid_levels > 1``) offering expected passive PV surplus near the
       export floor, bidding expected passive load deficit below the grid
       import tariff, and placing optional storage charge/discharge arbitrage
       offers according to current battery state of charge.

    Works identically under both ``flat`` and ``entity`` interfaces and with
    ``central_agent=True`` or ``central_agent=False``. When no bid-based market
    is active, reduces identically to :class:`RBCSmartPolicy`.
    """

    DEFINITION_VERSION = 'market-p2p-v1'
    MARKET_HYPERPARAMETER_DEFAULTS: ClassVar[Mapping[str, Any]] = {
        'surplus_sell_price_ratio': 0.08,
        'deficit_buy_price_ratio': 0.92,
        'battery_buy_price_ratio': 0.35,
        'battery_sell_price_ratio': 0.68,
        'battery_buy_soc_threshold': 0.85,
        'battery_sell_soc_threshold': 0.45,
        'deliver_cleared_contracts': True,
    }

    def __init__(self, env: CityLearnEnv, hvac: str = 'dataset_demand', **hyperparameters: Any):
        market_params: Dict[str, Any] = {}
        remaining: Dict[str, Any] = {}
        for key, value in hyperparameters.items():
            if key in self.MARKET_HYPERPARAMETER_DEFAULTS:
                market_params[key] = value
            else:
                remaining[key] = value
        merged_market = {**self.MARKET_HYPERPARAMETER_DEFAULTS, **market_params}
        self.surplus_sell_price_ratio = float(np.clip(float(merged_market['surplus_sell_price_ratio']), 0.0, 1.0))
        self.deficit_buy_price_ratio = float(np.clip(float(merged_market['deficit_buy_price_ratio']), 0.0, 1.0))
        self.battery_buy_price_ratio = float(np.clip(float(merged_market['battery_buy_price_ratio']), 0.0, 1.0))
        self.battery_sell_price_ratio = float(np.clip(float(merged_market['battery_sell_price_ratio']), 0.0, 1.0))
        self.battery_buy_soc_threshold = float(np.clip(float(merged_market['battery_buy_soc_threshold']), 0.0, 1.0))
        self.battery_sell_soc_threshold = float(np.clip(float(merged_market['battery_sell_soc_threshold']), 0.0, 1.0))
        self.deliver_cleared_contracts = bool(merged_market['deliver_cleared_contracts'])
        self._explicit_market_hyperparameters = dict(market_params)
        super().__init__(env, hvac=hvac, **remaining)

    @property
    def hyperparameters(self) -> Dict[str, Any]:
        return {**super().hyperparameters, **self._explicit_market_hyperparameters}

    def comparison_identity(self):
        identity = super().comparison_identity()
        identity['parameters'].update({
            'surplus_sell_price_ratio': self.surplus_sell_price_ratio,
            'deficit_buy_price_ratio': self.deficit_buy_price_ratio,
            'battery_buy_price_ratio': self.battery_buy_price_ratio,
            'battery_sell_price_ratio': self.battery_sell_price_ratio,
            'battery_buy_soc_threshold': self.battery_buy_soc_threshold,
            'battery_sell_soc_threshold': self.battery_sell_soc_threshold,
            'deliver_cleared_contracts': self.deliver_cleared_contracts,
        })
        return identity

    def predict(self, observations: Any, deterministic: bool = None) -> List[List[float]]:
        env = self.env.unwrapped
        if env.time_step == 0 and self.time_step != 0:
            self.reset()
        payload = self._payload(observations)
        if int(getattr(env, 'topology_version', 0)) != self._attached_topology_version:
            self._attach(payload)

        names_per_building, values_per_building = self._flattener.flatten(payload)
        market_service = getattr(env, '_community_market_service', None)
        uses_bids = bool(getattr(market_service, 'uses_bids', False))
        step_hours = max(float(getattr(env, 'seconds_per_time_step', 3600.0) or 3600.0) / 3600.0, 1.0e-6)

        per_building = []
        for idx, (building, (controlled, zeros), vector) in enumerate(
            zip(
                env.buildings,
                self._layouts,
                self._engine.predict(self._with_control_step_loads(values_per_building)),
            )
        ):
            full = [float(v) for v in zeros]
            for position, value in zip(controlled, vector):
                full[position] = float(value)
            self._set_uncontrolled_actions(building, full)
            if uses_bids and market_service is not None:
                obs_map = dict(
                    zip(
                        names_per_building[idx] if idx < len(names_per_building) else (),
                        values_per_building[idx].tolist() if idx < len(values_per_building) else (),
                    )
                )
                if (
                    getattr(env, 'interface', 'flat') == 'flat'
                    and not env.central_agent
                    and isinstance(observations, (list, tuple, np.ndarray))
                    and idx < len(observations)
                    and idx < len(env.observation_names)
                    and len(observations[idx]) == len(env.observation_names[idx])
                ):
                    for k_flat, v_flat in zip(env.observation_names[idx], observations[idx]):
                        if str(k_flat).startswith('market_') and str(k_flat) not in obs_map:
                            obs_map[str(k_flat)] = float(np.float32(v_flat))
                self._apply_market_rules(
                    building=building,
                    actions=full,
                    obs_map=obs_map,
                    market_service=market_service,
                    step_hours=step_hours,
                )
            per_building.append(full)

        actions = [[v for vector in per_building for v in vector]] if env.central_agent else per_building
        self.actions = actions
        self.next_time_step()
        return actions

    def _apply_market_rules(
        self,
        *,
        building: Any,
        actions: List[float],
        obs_map: Mapping[str, float],
        market_service: Any,
        step_hours: float,
    ) -> None:
        active = list(building.active_actions)
        pos_by_name = {name: i for i, name in enumerate(active)}
        low = building.action_space.low
        high = building.action_space.high

        obs_meta = getattr(building, 'observation_metadata', None) or {}
        rob_svc = getattr(self.env.unwrapped, '_robustness_service', None)
        missing_val = float(getattr(rob_svc, 'missing_replacement_value', -9999.0))

        def _valid_obs(key: str) -> Optional[float]:
            if key not in obs_map:
                return None
            if key in obs_meta and not bool(obs_meta[key]):
                return None
            val = float(obs_map[key])
            if not np.isfinite(val) or abs(val - missing_val) <= 1.0e-6 or abs(val - (-9999.0)) <= 1.0e-6:
                return None
            return val

        # Causal estimate of passive non-battery net load (kWh/step): prefer derived 1h forecast when active,
        # falling back to settled previous-step non-shiftable load minus PV generation.
        ts_ratio = float(getattr(building, 'time_step_ratio', 1.0) or 1.0)
        f_net = _valid_obs('forecast_net_next_1h_kw')
        if f_net is not None and f_net != -1.0:
            passive_net_kwh = f_net * step_hours
        else:
            ns_load = _valid_obs('non_shiftable_load')
            lp_kw = _valid_obs('load_power_kw')
            if ns_load is not None:
                load_prev = ns_load * ts_ratio
            elif lp_kw is not None and lp_kw >= 0.0:
                load_prev = lp_kw * step_hours
            else:
                load_prev = 0.0
            pv_val = _valid_obs('solar_generation')
            pv_prev = pv_val if pv_val is not None and pv_val >= 0.0 else 0.0
            passive_net_kwh = load_prev - pv_prev
        if not np.isfinite(passive_net_kwh):
            passive_net_kwh = 0.0

        # Add planned HVAC electrical consumption at step t when controlled.
        hvac_kwh = 0.0
        for h_name in self._HVAC_ACTIONS:
            h_pos = pos_by_name.get(h_name)
            if h_pos is None:
                continue
            act_val = float(actions[h_pos])
            if h_name == 'cooling_device':
                if act_val > 0.0:
                    nom = float(getattr(getattr(building, 'cooling_device', None), 'nominal_power', 0.0) or 0.0)
                    hvac_kwh += act_val * nom * step_hours
            elif h_name == 'heating_device':
                if act_val > 0.0:
                    nom = float(getattr(getattr(building, 'heating_device', None), 'nominal_power', 0.0) or 0.0)
                    hvac_kwh += act_val * nom * step_hours
            else:
                if act_val > 0.0:
                    nom = float(getattr(getattr(building, 'heating_device', None), 'nominal_power', 0.0) or 0.0)
                    hvac_kwh += act_val * nom * step_hours
                elif act_val < 0.0:
                    nom = float(getattr(getattr(building, 'cooling_device', None), 'nominal_power', 0.0) or 0.0)
                    hvac_kwh += abs(act_val) * nom * step_hours

        battery = getattr(building, 'electrical_storage', None)
        bess_cap_kwh = float(getattr(battery, 'capacity', 0.0) or 0.0)
        bess_nom_kw = float(getattr(battery, 'nominal_power', 0.0) or 0.0)
        bess_step_max_kwh = bess_nom_kw * step_hours
        soc = float(obs_map.get('electrical_storage_soc', -1.0))
        if not np.isfinite(soc) or soc < 0.0:
            for obs_k, obs_v in obs_map.items():
                if str(obs_k).startswith('storage::') and str(obs_k).endswith('::soc'):
                    cand_soc = float(obs_v)
                    if np.isfinite(cand_soc) and cand_soc >= 0.0:
                        soc = cand_soc
                        break
        if not np.isfinite(soc) or soc < 0.0:
            soc = 0.0
        dod = float(getattr(battery, 'depth_of_discharge', 1.0) or 1.0)
        min_soc = max(0.0, 1.0 - dod)

        # 1. Step t contract backing via electrical_storage action (strictly from agent observation payload).
        q_obs = _valid_obs('market_cleared_quantity_kwh')
        q_cleared_t = q_obs if q_obs is not None and abs(q_obs) < 1.0e6 else 0.0
        bess_pos = pos_by_name.get('electrical_storage')
        if (
            self.deliver_cleared_contracts
            and bess_pos is not None
            and bess_step_max_kwh > 1.0e-6
            and bess_cap_kwh > 1.0e-6
            and abs(q_cleared_t) > 1.0e-6
        ):
            est_non_bess_kwh = passive_net_kwh + hvac_kwh
            desired_bess_kwh = q_cleared_t - est_non_bess_kwh
            desired_action = float(np.clip(desired_bess_kwh / bess_step_max_kwh, low[bess_pos], high[bess_pos]))
            current_action = float(actions[bess_pos])
            if q_cleared_t < -1.0e-6:
                actions[bess_pos] = float(np.clip(min(current_action, desired_action), low[bess_pos], high[bess_pos]))
            elif q_cleared_t > 1.0e-6:
                actions[bess_pos] = float(np.clip(max(current_action, desired_action), low[bess_pos], high[bess_pos]))

        # 2. Step t + 1 causal bid generation.
        planned_bess_kwh = (
            float(actions[bess_pos]) * bess_step_max_kwh
            if bess_pos is not None and bess_step_max_kwh > 0.0
            else 0.0
        )
        projected_soc = (
            float(np.clip(soc + 0.90 * planned_bess_kwh / bess_cap_kwh, min_soc, 1.0))
            if bess_cap_kwh > 1.0e-6
            else 0.0
        )
        charge_room_kwh = (
            min(bess_step_max_kwh, max(0.0, (0.95 - projected_soc) * bess_cap_kwh))
            if bess_cap_kwh > 1.0e-6 and bess_step_max_kwh > 1.0e-6 and projected_soc < self.battery_buy_soc_threshold
            else 0.0
        )
        discharge_avail_kwh = (
            min(bess_step_max_kwh, max(0.0, (projected_soc - max(min_soc, 0.10)) * 0.90 * bess_cap_kwh))
            if bess_cap_kwh > 1.0e-6 and bess_step_max_kwh > 1.0e-6 and projected_soc > self.battery_sell_soc_threshold
            else 0.0
        )

        need_next_kwh = passive_net_kwh + hvac_kwh
        scale_kwh = max(float(market_service.bid_quantity_scale_kwh(building.name)), 1.0e-6)
        levels = max(int(getattr(market_service.mechanism, 'bid_levels', 1) or 1), 1)

        def _set_bid(q_name: str, p_name: str, qty_kwh: float, price_ratio: float) -> None:
            q_idx = pos_by_name.get(q_name)
            p_idx = pos_by_name.get(p_name)
            if q_idx is not None:
                actions[q_idx] = float(np.clip(qty_kwh / scale_kwh, low[q_idx], high[q_idx]))
            if p_idx is not None:
                actions[p_idx] = float(np.clip(price_ratio, low[p_idx], high[p_idx]))

        if levels == 1:
            if need_next_kwh < -1.0e-6:
                _set_bid('market_bid_quantity', 'market_bid_price', need_next_kwh, self.surplus_sell_price_ratio)
            elif need_next_kwh > 1.0e-6:
                _set_bid('market_bid_quantity', 'market_bid_price', need_next_kwh, self.deficit_buy_price_ratio)
            elif charge_room_kwh > 1.0e-6:
                _set_bid('market_bid_quantity', 'market_bid_price', charge_room_kwh, self.battery_buy_price_ratio)
            elif discharge_avail_kwh > 1.0e-6:
                _set_bid('market_bid_quantity', 'market_bid_price', -discharge_avail_kwh, self.battery_sell_price_ratio)
            else:
                _set_bid('market_bid_quantity', 'market_bid_price', 0.0, 0.5)
        else:
            step_bids: List[Tuple[float, float]] = []
            if abs(need_next_kwh) > 1.0e-6:
                step_bids.append((
                    need_next_kwh,
                    self.deficit_buy_price_ratio if need_next_kwh > 0.0 else self.surplus_sell_price_ratio,
                ))
            if charge_room_kwh > 1.0e-6:
                step_bids.append((charge_room_kwh, self.battery_buy_price_ratio))
            if discharge_avail_kwh > 1.0e-6:
                step_bids.append((-discharge_avail_kwh, self.battery_sell_price_ratio))
            for level in range(1, levels + 1):
                if level <= len(step_bids):
                    qty_l, prc_l = step_bids[level - 1]
                else:
                    qty_l, prc_l = 0.0, 0.0
                _set_bid(f'market_bid_quantity_{level}', f'market_bid_price_{level}', qty_l, prc_l)


class ZeroActionAgent(Agent):
    """Agent that requests zero for every action dimension.

    Up to CityLearn 3.6.0 this class was called ``ZeroActionBaselineAgent``; that alias was removed in CityLearn
    3.8.1. In CityLearn, "baseline" names the KPI counterfactual, while this agent requests zero actions.

    Under the entity interface it returns flat-like zero vectors in
    ``env.action_names`` order, which the entity interface accepts.
    """

    _physical_action_units = True

    def predict(self, observations: List[List[float]], deterministic: bool = None) -> List[List[float]]:
        self._follow_entity_topology()
        actions = [np.zeros(space.shape, dtype='float32').tolist() for space in self.action_space]
        self.actions = actions
        self.next_time_step()
        return actions




__all__ = [
    'BusinessAsUsualAgent',
    'RBCBasicPolicy',
    'RBCSmartPolicy',
    'RBCCommunityPolicy',
    'RBCMarketPolicy',
    'ZeroActionAgent',
]
