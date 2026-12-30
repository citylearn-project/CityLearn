# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

from __future__ import annotations

import gc
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


if TYPE_CHECKING:
    from citylearn.citylearn import CityLearnEnv


@dataclass
class BusinessAsUsualBaselineResult:
    """Cached result for an operational business-as-usual sidecar run."""

    env: "CityLearnEnv"
    kpis_v2: pd.DataFrame
    episode: int
    time_step: int
    ev_charge_target: str = 'full'
    #: HVAC behaviour of the BAU, see :py:class:`citylearn.agents.baseline.BusinessAsUsualAgent`.
    hvac: str = 'off'


# EV charging targets of the native BAU, kept here so the environment can
# validate its setting without importing the agents.
BUSINESS_AS_USUAL_EV_CHARGE_TARGETS = ('full', 'requested')


def validate_business_as_usual_ev_charge_target(value) -> str:
    value = str(value)
    if value not in BUSINESS_AS_USUAL_EV_CHARGE_TARGETS:
        raise ValueError(
            f"ev_charge_target must be one of {sorted(BUSINESS_AS_USUAL_EV_CHARGE_TARGETS)}, got {value!r}."
        )
    return value


class BaselineEVChargingSource:
    """Gives a building the EV charging that the KPI baseline adds back, from its environment.

    Copying one building (a member cloned by a topology event) keeps the same environment; copying the whole
    environment points the copy's buildings at the copied environment.
    """

    def __init__(self, env: "CityLearnEnv"):
        self.env = env

    def __call__(self, building) -> np.ndarray:
        return self.env._baseline_ev_charging(building)

    def __deepcopy__(self, memo):
        env = memo.get(id(self.env))
        return self if env is None else BaselineEVChargingSource(env)


class CityLearnBusinessAsUsualBaselineService:
    """Runs and caches the native business-as-usual baseline for an env."""

    def __init__(self, env: "CityLearnEnv"):
        self.env = env
        # Set by `evaluation` while evaluate_v2 runs.
        self._progress = None
        self._reference_wanted = False

    def __getstate__(self):
        # A copy made during an evaluation is outside of it, so it checks the input files itself.
        return {**self.__dict__, '_inputs_checked': None}

    #: Whether the input files were checked in the current :py:meth:`single_input_check` context, None outside of
    #: one. Environments that an earlier release saved read this default.
    _inputs_checked = None

    #: Cache of the charger consumption of a lean ``'full'`` BAU run (:py:meth:`ev_charging`): the episode and
    #: time step it was run to, the HVAC behaviour, each building's series and the run's native reference
    #: metadata, which the export manifests record. The run itself is released.
    EV_CHARGING_CACHE = '_business_as_usual_ev_charging_cache'

    #: Entity observation bundles that the BAU agent does not read, left out of a lean sidecar.
    LEAN_UNREAD_OBSERVATION_BUNDLES = (
        'entity_forecasts_existing',
        'entity_forecasts_derived',
        'entity_temporal_derived',
        'entity_market',
    )

    #: Cache of the BAU run with the ``'full'`` target when the env's own BAU uses another target. The KPI
    #: baseline takes its EV charging from that run.
    FULL_CHARGING_CACHE = '_business_as_usual_full_charging_cache'

    INPUTS_CHANGED = 'Native BAU inputs changed since loading; restore inputs or evaluate without the native reference'

    def run(self, force: bool = False, ev_charge_target: str = None) -> BusinessAsUsualBaselineResult:
        """Run or return the cached BAU sidecar, with the env's EV charge target unless `ev_charge_target` is given."""

        with self.single_input_check():
            return self._run(force, ev_charge_target)

    def _run(self, force: bool, ev_charge_target: Optional[str]) -> BusinessAsUsualBaselineResult:
        from citylearn.agents.baseline import BusinessAsUsualAgent

        env = self.env
        own_target = getattr(env, 'business_as_usual_ev_charge_target', 'full')
        ev_charge_target = own_target if ev_charge_target is None else validate_business_as_usual_ev_charge_target(
            ev_charge_target)
        # The env's own target keeps the cache that the comparison metadata reads; another target has its own,
        # so that evaluating both does not rebuild each sidecar in turn.
        cache_name = '_business_as_usual_baseline_cache' if ev_charge_target == own_target else self.FULL_CHARGING_CACHE
        self._raise_if_inputs_changed()
        target_time_step = int(getattr(env, 'time_step', 0))
        episode = int(getattr(env.episode_tracker, 'episode', 0))
        cache_key = (episode, target_time_step)
        cache: Dict[Tuple[int, int], BusinessAsUsualBaselineResult] = getattr(env, cache_name, {})

        # The HVAC behaviour follows the baseline version, which can be set after a cached run.
        hvac = BusinessAsUsualAgent.hvac_mode_for(env)

        if (not force and cache_key in cache and cache[cache_key].ev_charge_target == ev_charge_target
                and cache[cache_key].hvac == hvac):
            return cache[cache_key]

        # Keep only the latest result. Within an episode the time step only moves forward and reset
        # clears the cache, so an earlier entry is never read again, yet each holds a whole sidecar
        # env. Release it before building the next one, this frame's handle on the cache included,
        # so at most one sidecar per target is alive. An env holds reference cycles, so dropping the last
        # reference does not free it; collect now rather than when the collector next runs.
        released = bool(cache)
        del cache
        setattr(env, cache_name, {})
        if released:
            gc.collect()
        baseline_env = self._roll_out(ev_charge_target, hvac, target_time_step)
        kpis_v2 = baseline_env.evaluate_v2(include_business_as_usual=False)
        result = BusinessAsUsualBaselineResult(
            env=baseline_env,
            kpis_v2=kpis_v2,
            episode=episode,
            time_step=target_time_step,
            ev_charge_target=ev_charge_target,
            hvac=hvac,
        )
        setattr(env, cache_name, {cache_key: result})
        return result

    def _roll_out(self, ev_charge_target: str, hvac: str, target_time_step: int, lean: bool = False) -> "CityLearnEnv":
        """Build, check and run a BAU sidecar with `ev_charge_target` up to `target_time_step`.

        A `lean` sidecar only supplies the charger consumption of the KPI baseline: it keeps the simulation of the
        full sidecar and leaves out the checks and records that do not change it (:py:meth:`_new_sidecar_env`).
        """

        from citylearn.agents.baseline import BusinessAsUsualAgent

        env = self.env
        selection = self._lean_selection() if lean else None
        baseline_env = self._new_sidecar_env(lean=True, selection=selection) if lean else self._new_sidecar_env()
        # A file can change after the check of the evaluation and before the sidecar loads it.
        inputs = getattr(env, '_input_snapshot', {})
        if any(row['sha256'] != inputs.get(name, row)['sha256']
               for name, row in getattr(baseline_env, '_input_snapshot', {}).items()):
            raise ValueError(self.INPUTS_CHANGED)
        baseline_env.random_seed = env.random_seed
        # A freshly constructed sidecar has a different episode index: take the episode key of the
        # evaluated episode, so its occupant, outage and away-EV streams are the same.
        baseline_env._random_stream_episode_override = env.episode_tracker.random_stream_episode
        # The sidecar may load only the evaluated episode. Preserve the source fleet's
        # schema trace eligibility so an EV with a trip elsewhere also skips random drift here,
        # while dynamic topology events refresh active chargers at their scheduled steps.
        schema_trace_ids = getattr(env, '_schema_trip_energy_vehicle_ids', env._trip_energy_vehicle_ids)
        baseline_env._schema_trip_energy_vehicle_ids = schema_trace_ids
        baseline_env._trip_energy_vehicle_ids = schema_trace_ids
        baseline_env._business_as_usual_sidecar_ev_charge_target = ev_charge_target
        if ev_charge_target != 'full':
            # Its own baseline takes the EV charging from this env's 'full' run (`ev_charging`).
            baseline_env._baseline_ev_charging_parent = env
        # Start from the same carried EV SOC and count departures as the evaluated episode does.
        baseline_env._ev_soc_carryover_inherited = deepcopy(getattr(env, '_ev_soc_carryover_context', None))
        next_start_fn = getattr(env, '_ev_soc_carryover_next_start', None)
        if callable(next_start_fn):
            baseline_env._inherited_next_episode_start = next_start_fn()
        agent = BusinessAsUsualAgent(baseline_env, ev_charge_target=ev_charge_target, hvac=hvac)
        observations, _ = baseline_env.reset()
        from citylearn import __version__
        from citylearn.internal.comparison import (
            configuration_differences, equipment, equipment_differences, inventory, reference_configuration,
            saved_by_earlier_release,
        )
        # A sidecar of some members and EVs is compared with those members and EVs of the evaluated env.
        loaded = None if selection is None else set(selection[0]) | set(selection[1])
        left_out = set() if selection is None else {
            *(b.name for b in (getattr(env, '_all_buildings', None) or env.buildings)),
            *(ev.name for ev in (getattr(env, '_all_electric_vehicles', None) or env.electric_vehicles)),
        } - loaded
        initial_inventory = env._comparison_initial_inventory if loaded is None else [
            row for row in env._comparison_initial_inventory if row['id'] not in left_out]
        if inventory(baseline_env) != initial_inventory:
            raise ValueError('Native BAU initial inventory differs from the evaluated episode')
        initial_configuration = env._comparison_initial_configuration if loaded is None else [
            row for row in env._comparison_initial_configuration if row['name'] not in left_out]
        differences = configuration_differences(initial_configuration, reference_configuration(baseline_env))
        if differences:
            shown = '; '.join(differences[:3]) + ('; ...' if len(differences) > 3 else '')
            raise ValueError(
                f'Native BAU configuration differs from the evaluated env, as captured at its last reset, in '
                f'{len(differences)} setting(s) (evaluated vs reference): {shown}. The reference is rebuilt from '
                'the schema and the constructor arguments, so it cannot follow buildings, outage settings or actions '
                'changed after loading; evaluate without the native reference '
                '(include_business_as_usual=False) in that case.'
            )
        # The inventory covers batteries and EVs only; heat pumps, heaters and storage tanks are sized too.
        initial_equipment = env._comparison_initial_equipment if loaded is None else {
            key: value for key, value in env._comparison_initial_equipment.items()
            if key.split('/', 1)[0] not in left_out}
        # An environment that an earlier release saved has no record of the devices of members that join later.
        reference_equipment = equipment(baseline_env, later_members=not saved_by_earlier_release(env))
        differences = equipment_differences(initial_equipment, reference_equipment)
        if differences:
            shown = '; '.join(differences[:3]) + ('; ...' if len(differences) > 3 else '')
            raise ValueError(
                f'Native BAU equipment differs from the evaluated env, as captured at its last reset, in '
                f'{len(differences)} parameter(s) (evaluated vs reference): {shown}. The reference rebuilds devices '
                'from the schema, so it cannot follow devices changed after loading; evaluate without the native reference '
                '(include_business_as_usual=False) in that case.'
            )
        # Market attributes set on the env after construction (ratio, export price, weights, tariffs, ...)
        # settle the evaluated episode but not the reference, which reads the schema (#366). Compare the
        # values at the last reset and now, since either may have been changed.
        from citylearn.internal.market_config import market_configuration, market_differences
        def members_only(market):
            if market is None or not left_out:
                return market
            return {key: ({k: v for k, v in value.items() if k not in left_out} if isinstance(value, dict) else value)
                    for key, value in market.items()}

        reference_market = members_only(market_configuration(baseline_env))
        differences = []
        for label, market in (('at its last reset', getattr(env, '_comparison_initial_market', None)),
                              ('now', market_configuration(env))):
            market = members_only(market)
            if market is not None:
                differences += [f'{d} {label}' for d in market_differences(market, reference_market)]
        if differences:
            shown = '; '.join(differences[:3]) + ('; ...' if len(differences) > 3 else '')
            raise ValueError(
                f'Native BAU community market settings differ from the evaluated env in {len(differences)} '
                f'setting(s) (evaluated vs reference): {shown}. The reference reads them from the schema, so it '
                "cannot follow market attributes changed after loading; change env.schema['community_market'] and "
                'rebuild the env, or evaluate without the native reference (include_business_as_usual=False).'
            )
        identity = agent.comparison_identity()
        baseline_env._native_reference_metadata = dict(
            implementation='citylearn.agents.baseline.BusinessAsUsualAgent', simulator_version=__version__,
            definition_version=agent.DEFINITION_VERSION, observation_access=identity['observation_access'],
            resolved_parameters=identity['parameters'],
        )

        robust = bool(getattr(getattr(baseline_env, '_robustness_service', None), 'enabled', False))
        progress = self._progress
        context = nullcontext() if progress is None else progress.span(
            'business_as_usual_sidecar', ev_charge_target=ev_charge_target, sidecar_purpose='ev_charging' if lean else 'reference')
        with context:
            start = int(baseline_env.time_step)
            # About twenty reports per run, at fixed time steps, so a long run shows that it advances.
            report_every = max(1, (target_time_step - start + 19)//20)
            while int(baseline_env.time_step) < target_time_step and not (baseline_env.terminated or baseline_env.truncated):
                actions = agent.predict(observations if robust else [], deterministic=True)
                baseline_env._runtime_service.step_without_feedback(actions)
                if robust:
                    observations = baseline_env.observations
                time_step = int(baseline_env.time_step)
                if progress is not None and ((time_step - start) % report_every == 0 or time_step >= target_time_step):
                    progress.emit('business_as_usual_sidecar', 'running', time_step=time_step,
                                  target_time_step=target_time_step)
        return baseline_env


    def ev_charging(self, building) -> np.ndarray:
        """Charger consumption of `building` in the BAU with the ``'full'`` target, the KPI baseline's EV charging.

        In a sidecar that already charges to full it is the building's own charging; a sidecar with another
        target asks the env it was built for. Otherwise the ``'full'`` sidecar is run (or read from its cache) up
        to the env's current time step.
        """

        env = self.env

        if getattr(env, '_business_as_usual_sidecar', False):
            if getattr(env, '_business_as_usual_sidecar_ev_charge_target', 'full') == 'full':
                return np.asarray(building.chargers_electricity_consumption)

            parent = getattr(env, '_baseline_ev_charging_parent', None)

            if parent is not None:
                return parent._business_as_usual_baseline_service.ev_charging(building)

        series = self._full_charging_series()

        if building.name not in series:
            raise ValueError(f'The native BAU run has no building {building.name!r} to take the baseline EV charging from.')

        return series[building.name]

    @contextmanager
    def evaluation(self, include_business_as_usual: bool, progress=None):
        """Context of one evaluate_v2 call: its progress reporter, and whether it also wants the BAU reference.

        When it does and the env's own BAU charges to full, the baseline EV charging is read from that reference
        run, which is then simulated once for both.
        """

        previous = self._progress, self._reference_wanted
        self._progress = progress
        self._reference_wanted = bool(include_business_as_usual) and (
            getattr(self.env, 'business_as_usual_ev_charge_target', 'full') == 'full')
        try:
            with self.single_input_check():
                yield self
        finally:
            self._progress, self._reference_wanted = previous

    @contextmanager
    def single_input_check(self):
        """Context in which only the first check compares the input files with those that were loaded.

        One evaluation reads the baseline EV charging of every building and the BAU reference. Each of these reads
        asks for the check, which takes the status of every input file.
        """

        if self._inputs_checked is not None:
            # A nested context shares the check of the outer one.
            yield
            return

        self._inputs_checked = False
        try:
            yield
        finally:
            self._inputs_checked = None

    def _raise_if_inputs_changed(self):
        """Raise when an input file changed since loading, once per :py:meth:`single_input_check` context."""

        from citylearn.internal.temporal import input_changes

        if self._inputs_checked:
            return

        if input_changes(getattr(self.env, '_input_snapshot', {})):
            raise ValueError(self.INPUTS_CHANGED)

        if self._inputs_checked is not None:
            self._inputs_checked = True

    def _full_charging_series(self) -> Dict[str, np.ndarray]:
        """Charger consumption of every building of the ``'full'`` BAU run up to the env's time step, by name.

        A cached full run (the env's own BAU when it charges to full) is read. Otherwise, unless the evaluation
        also wants that run, a lean sidecar is run, its series are kept and the sidecar is released.
        """

        from citylearn.agents.baseline import BusinessAsUsualAgent

        env = self.env
        key = (int(getattr(env.episode_tracker, 'episode', 0)), int(getattr(env, 'time_step', 0)))
        hvac = BusinessAsUsualAgent.hvac_mode_for(env)
        own_target = getattr(env, 'business_as_usual_ev_charge_target', 'full')
        full_cache = getattr(env, '_business_as_usual_baseline_cache' if own_target == 'full' else self.FULL_CHARGING_CACHE, {})
        cached = full_cache.get(key)

        try:
            self._raise_if_inputs_changed()

            if cached is not None and cached.ev_charge_target == 'full' and cached.hvac == hvac:
                return self._result_series(cached)

            if self._reference_wanted:
                return self._result_series(self.run(ev_charge_target='full'))

            entry = getattr(env, self.EV_CHARGING_CACHE, {}).get(key)
            if entry is not None and entry[0] == hvac:
                return entry[1]

            # Keep one entry: release the previous one before running the next.
            setattr(env, self.EV_CHARGING_CACHE, {})
            reference = self._roll_out('full', hvac, key[1], lean=True)
            series = self._charger_series(reference)
            metadata = dict(getattr(reference, '_native_reference_metadata', {}))
            # The sidecar holds reference cycles: drop it and collect now, so that its histories are freed before
            # the evaluation goes on.
            del reference
            gc.collect()
            setattr(env, self.EV_CHARGING_CACHE, {key: (hvac, series, metadata)})
            return series
        except ValueError as error:
            message = str(error).rstrip('.')
            raise ValueError(
                f'{message}. The KPI baseline takes the EV charging of buildings with chargers from this BAU run.'
            ) from error

    @classmethod
    def _result_series(cls, result: BusinessAsUsualBaselineResult) -> Dict[str, np.ndarray]:
        """:py:meth:`_charger_series` of a cached full run, read once per run."""

        series = result.__dict__.get('_charger_series')

        if series is None:
            series = result._charger_series = cls._charger_series(result.env)

        return series

    @staticmethod
    def _charger_series(reference) -> Dict[str, np.ndarray]:
        """Read-only copies of the charger consumption of the buildings of `reference`, by name."""

        # Active members first, then every member the reference loaded: departed members and members cloned by
        # topology events are only in the topology member pool. The first building of a name is taken.
        pool = getattr(getattr(reference, '_topology_service', None), 'member_pool', None) or {}
        series = {}

        for b in [*reference.buildings, *pool.values(), *(getattr(reference, '_all_buildings', None) or [])]:
            if b.name not in series:
                values = np.array(b.chargers_electricity_consumption, copy=True)
                values.setflags(write=False)
                series[b.name] = values

        return series

    def clear(self):
        self.env._business_as_usual_baseline_cache = {}
        setattr(self.env, self.FULL_CHARGING_CACHE, {})
        setattr(self.env, self.EV_CHARGING_CACHE, {})

    def _lean_selection(self) -> Optional[Tuple[List[str], List[str]]]:
        """Members and EVs a lean sidecar loads, each in the env's order, or None to load all of them.

        The BAU charging of a member's chargers depends on that member and on the EVs that visit its chargers: the
        BAU agent decides each member's actions from its own observations, the electrical service limits apply per
        member, an EV interacts with the members only at their chargers, and each EV and member draws from its own
        random streams. District feeder limits and the community market settle without changing dispatch. A lean
        sidecar therefore loads only the members with chargers (now or at the last reset) and the EVs that appear
        at their chargers, unless something couples or changes members or EVs: dynamic topology, demand
        response, robustness events, EV SOC carried over between episodes, or per-member constructor arguments,
        whose lists follow the env's members.
        """

        env = self.env
        buildings = list(getattr(env, '_all_buildings', None) or env.buildings)
        evs = list(getattr(env, '_all_electric_vehicles', None) or env.electric_vehicles)
        schema = env.schema if isinstance(env.schema, dict) else {}
        robustness = schema.get('robustness')
        overrides = getattr(env, '_constructor_overrides', None) or {}

        if (getattr(env, 'topology_mode', 'static') == 'dynamic'
                or bool(getattr(getattr(env, '_demand_response_service', None), 'enabled', False))
                or bool(getattr(getattr(env, '_robustness_service', None), 'enabled', False))
                or (isinstance(robustness, dict) and bool(robustness.get('enabled', False)))
                or bool(getattr(env, 'ev_soc_carryover', False))
                or any(overrides.get(key) is not None for key in (
                    'active_observations', 'inactive_observations', 'active_actions', 'inactive_actions',
                    'simulate_power_outage', 'solar_generation'))):
            return None

        initial = {key.split('/', 1)[0] for key in (getattr(env, '_comparison_initial_equipment', None) or {})
                   if '/charger ' in key}
        members = [
            b.name for b in buildings
            if b.electric_vehicle_chargers or getattr(b, '_had_electric_vehicle_chargers', False) or b.name in initial
        ]
        # Every EV that the loaded data connects or announces at these chargers, over the whole loaded window.
        visiting = set()

        for building in buildings:
            for charger in building.electric_vehicle_chargers or []:
                visiting.update(str(ev_id) for ev_id in charger.charger_simulation.electric_vehicle_id
                                if isinstance(ev_id, str))

        # Without any visiting EV, load them all rather than none (an empty selection loads every EV).
        fleet = [ev.name for ev in evs if ev.name in visiting] or [ev.name for ev in evs]

        if not members or (len(members) == len(buildings) and len(fleet) == len(evs)):
            return None

        return members, fleet

    def _new_sidecar_env(self, lean: bool = False, selection: Optional[Tuple[List[str], List[str]]] = None) -> "CityLearnEnv":
        """Sidecar env of the BAU reference.

        A `lean` sidecar, which only supplies the baseline EV charging, runs without the physics invariant checks,
        the energy provenance ledger and the observation bundles of :py:attr:`LEAN_UNREAD_OBSERVATION_BUNDLES`.
        They only check, account for or observe the simulation and do not change the BAU actions or physics
        (``energy_provenance=False`` keeps the trajectory, tests/test_energy_provenance_toggle.py; the BAU agent
        reads no forecast or temporal feature, tests/test_business_as_usual_ev_charging.py). `selection` loads only
        those members and EVs (:py:meth:`_lean_selection`)."""

        env = self.env
        schema = deepcopy(env.schema)
        if isinstance(schema, dict):
            schema['render'] = False
            schema['render_mode'] = 'none'
            schema['export_kpis_on_episode_end'] = False
            schema['debug_timing'] = False
            schema['metrics_log_interval'] = 0
            robustness = schema.get('robustness')
            robust = isinstance(robustness, dict) and bool(robustness.get('enabled', False))
            if lean and not robust:
                # The BAU agent reads none of these entity observations; building them each step was a large part
                # of the sidecar's time. Robustness events can target their features, so they stay with events.
                bundles = schema.get('observation_bundles')
                bundles = dict(bundles) if isinstance(bundles, dict) else {}
                bundles.update({name: False for name in self.LEAN_UNREAD_OBSERVATION_BUNDLES})
                schema['observation_bundles'] = bundles

        source_buildings = list(getattr(env, '_all_buildings', None) or env.buildings)
        source_evs = list(getattr(env, '_all_electric_vehicles', None) or env.electric_vehicles)
        if selection is not None:
            # Only these members and EVs (:py:meth:`_lean_selection`), in the env's order. The loader reads the EVs
            # from the schema's `electric_vehicles_def`, so the others are excluded there.
            members, fleet = set(selection[0]), set(selection[1])
            source_buildings = [building for building in source_buildings if building.name in members]
            source_evs = [ev for ev in source_evs if ev.name in fleet]
            definitions = schema.get('electric_vehicles_def') if isinstance(schema, dict) else None
            if isinstance(definitions, dict):
                schema['electric_vehicles_def'] = {
                    name: definition if name in fleet or not isinstance(definition, dict) else {**definition, 'include': False}
                    for name, definition in definitions.items()}
        building_names: Optional[List[str]] = [building.name for building in source_buildings] if source_buildings else None
        ev_names: Optional[List[str]] = [ev.name for ev in source_evs] if source_evs else None
        # Per-building constructor overrides are lists in the evaluated env's building order, but
        # `buildings=` names load in schema order. Indices keep the given order, so each list entry
        # reaches the same building and the reference steps its buildings in the same order.
        building_selection = self._schema_indices(schema, building_names)

        tracker = env.episode_tracker
        start = int(getattr(tracker, 'episode_start_time_step', 0) or 0)
        end = int(getattr(tracker, 'episode_end_time_step', max(start, getattr(env, 'time_steps', 1) - 1)) or start)
        simulation_start, simulation_end = start, end

        env_sim_start = int(getattr(tracker, 'simulation_start_time_step', start))
        env_sim_end = int(getattr(tracker, 'simulation_end_time_step', end))
        has_trip_replay = bool(
            getattr(env, '_schema_trip_energy_vehicle_ids', None)
            or getattr(env, '_trip_energy_vehicle_ids', None)
        )
        is_disjoint = getattr(env, 'episode_split_boundary', 'shared') == 'disjoint'
        needs_trip_pre_rows = has_trip_replay and env_sim_start < start
        needs_trip_post_rows = has_trip_replay and is_disjoint and end < env_sim_end
        solar_generation = (getattr(env, '_constructor_overrides', None) or {}).get('solar_generation')
        if (
            self._autosizes_equipment(schema, building_names, solar_generation)
            or (
                getattr(env, 'topology_mode', 'static') == 'dynamic'
                and (needs_trip_pre_rows or needs_trip_post_rows)
            )
        ):
            # Autosizing (batteries, PV, heat pumps, storage) reads the whole loaded data window, so
            # loading only this episode sizes different equipment than the evaluated env. Load the
            # source's window instead; the one explicit split still restricts the run to the episode.
            simulation_start = env_sim_start
            simulation_end = env_sim_end
        elif (
            (
                bool(getattr(env, 'ev_soc_carryover', False))
                or needs_trip_pre_rows
                or needs_trip_post_rows
            )
            and getattr(env, 'topology_mode', 'static') != 'dynamic'
            and any(
                getattr(b, 'electric_vehicle_chargers', None) or getattr(b, '_had_electric_vehicle_chargers', False)
                for b in source_buildings
            )
        ):
            # Keep pre-start incoming rows (for arrival SOC lookback) and post-end boundary rows (for
            # disjoint departure accounting) within the evaluated simulation window.
            day_steps = max(int(round(86400.0 / max(float(getattr(env, 'seconds_per_time_step', 3600.0)), 1.0))), 24)
            if bool(getattr(env, 'ev_soc_carryover', False)) or needs_trip_pre_rows:
                simulation_start = max(env_sim_start, start - day_steps)
            if bool(getattr(env, 'ev_soc_carryover', False)) or needs_trip_post_rows:
                simulation_end = min(env_sim_end, end + 2)

        # Follow the evaluated env's interface: robustness events can target entity tables
        # (EV, storage, PV) that the flat layout does not expose, so a flat reference would
        # reject a schema the evaluated env accepted. The BAU agent reads simulator state
        # directly, so the interface does not change its actions.
        requires_entity_interface = (
            getattr(env, 'interface', 'flat') == 'entity'
            or getattr(env, 'topology_mode', None) == 'dynamic'
            or bool(getattr(getattr(env, '_demand_response_service', None), 'enabled', False))
        )

        baseline_env = env.__class__(
            schema,
            root_directory=getattr(env, 'root_directory', None),
            buildings=building_selection,
            electric_vehicles=ev_names,
            simulation_start_time_step=simulation_start,
            simulation_end_time_step=simulation_end,
            episode_time_steps=[(start, end)],
            episode_split_boundary=getattr(env, 'episode_split_boundary', 'shared'),
            rolling_episode_split=False,
            random_episode_split=False,
            seconds_per_time_step=float(getattr(env, 'seconds_per_time_step', 3600.0)),
            central_agent=True,
            random_seed=getattr(env, '_initialization_seed', env.random_seed),
            random_stream_version=env.random_stream_version,
            random_stream_namespace=getattr(env, 'random_stream_namespace', None),
            offline=getattr(env, 'offline', False),
            time_step_ratio=getattr(env, 'time_step_ratio', None),
            time_step_ratio_mode=getattr(env, 'time_step_ratio_mode', None),
            interface='entity' if requires_entity_interface else 'flat',
            topology_mode=getattr(env, 'topology_mode', None),
            render_mode='none',
            export_kpis_on_episode_end=False,
            ev_departure_within_tolerance=env.ev_departure_within_tolerance,
            ev_departure_service_tolerance=env.ev_departure_service_tolerance,
            check_observation_limits=False,
            physics_invariant_checks=False if lean else bool(getattr(env, 'physics_invariant_checks', False)),
            physics_version=getattr(env, 'physics_version', None),
            baseline_version=getattr(env, 'baseline_version', None),
            ev_soc_carryover=bool(getattr(env, 'ev_soc_carryover', False)),
            # The effective setting, which a constructor override may have changed from the schema's.
            energy_provenance=False if lean else bool(getattr(env, 'energy_provenance', True)),
            **deepcopy(getattr(env, '_constructor_overrides', {})),
        )
        baseline_env._business_as_usual_sidecar = True
        mobility = getattr(env, '_mobility_service', None)
        replay = mobility.replay_provider() if mobility is not None and mobility.active else None
        if replay is not None:
            # The reference sees the same connections and driving consumption as the evaluated episode.
            baseline_env.mobility_provider = replay
        return baseline_env

    @staticmethod
    def _autosizes_equipment(schema, building_names: Optional[List[str]], solar_generation=None) -> bool:
        """Whether a building the sidecar loads sizes a device from its data.

        Without autosizing, equipment does not depend on the loaded window, so the sidecar can
        load just the episode, which is much cheaper for long or fine-grained datasets. PV that the
        `solar_generation` constructor argument disables is not loaded, so it sizes nothing.
        `building_names` are in the evaluated env's order, which `solar_generation` lists follow.
        """
        from citylearn.internal.loading_components import solar_generation_enabled
        from citylearn.utilities import parse_bool

        buildings = schema.get('buildings', {}) if isinstance(schema, dict) else {}
        for index, name in enumerate(buildings if building_names is None else building_names):
            config = buildings.get(name)
            if not isinstance(config, dict):
                return True  # Unknown configuration: load the source's window to be safe.
            try:
                pv_loaded = solar_generation_enabled(solar_generation, index)
            except (IndexError, TypeError):
                pv_loaded = True  # Unknown setting: count the PV, which loads the source's window.
            for device_name, device in config.items():
                if not isinstance(device, dict) or (device_name == 'pv' and not pv_loaded):
                    continue
                try:
                    if parse_bool(device.get('autosize', False), default=False):
                        return True
                except (TypeError, ValueError):
                    return True
        return False

    @staticmethod
    def _schema_indices(schema, building_names: Optional[List[str]]):
        """Schema positions of `building_names` in their order, or the names if one is not in the schema."""
        buildings = schema.get('buildings') if isinstance(schema, dict) else None
        if building_names is None or not isinstance(buildings, dict):
            return building_names
        positions = {name: i for i, name in enumerate(buildings)}
        if any(name not in positions for name in building_names):
            return building_names  # The configuration check then reports what the reference lacks.
        return [positions[name] for name in building_names]
