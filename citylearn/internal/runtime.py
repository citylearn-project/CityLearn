# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

from __future__ import annotations

from copy import deepcopy
import time
import warnings
from typing import TYPE_CHECKING, Any, List, Mapping, Optional, Sequence, Union

import math

import numpy as np

from citylearn.internal.actions import (
    DEFERRABLE_APPLIANCE_ACTION_PREFIX,
    ELECTRIC_VEHICLE_ACTION_PREFIX,
    ESCALATOR_ACTION_PREFIX,
    MARKET_BID_ACTION_PREFIX,
    building_action_kwargs,
)
from citylearn.internal.histories import default_history
from citylearn.internal.mobility import is_external
from citylearn.internal.scalars import clip_action, clip_scalar, numpy1_scalar

from citylearn import random_streams
from citylearn.base import Environment
from citylearn.data import ChargerSimulation

if TYPE_CHECKING:
    from citylearn.citylearn import CityLearnEnv


class CityLearnRuntimeService:
    """Internal runtime orchestration for `CityLearnEnv`."""

    def __init__(self, env: "CityLearnEnv"):
        self.env = env
        self._trace_visits = set()
        self.terminal_trips = {}
        self.terminal_trip_references = {}
        self._depleted_trip_events = {}

    def reset_mobility_trace(self):
        self._trace_visits.clear()
        self.terminal_trips.clear()
        self.terminal_trip_references.clear()
        self._depleted_trip_events.clear()
        carryover = getattr(self.env, '_ev_soc_carryover_context', None) or {}
        if carryover.get('carried_in', False):
            self._trace_visits.update(carryover.get('trace_visits') or ())
            unserved = float(carryover.get('boundary_unserved_trip_kwh', 0.0) or 0.0)
            depleted = int(carryover.get('boundary_depleted_trips', 0) or 0)
            if depleted > 0 or unserved > 0.0:
                self._depleted_trip_events[('boundary', '', 0)] = (unserved, depleted)

    def depleted_trip_totals(self, *, max_step: int) -> tuple[float, int]:
        if max_step < 0 or not self._depleted_trip_events:
            return 0.0, 0
        unserved_total = 0.0
        count_total = 0
        for (_, _, step), (unserved_kwh, count) in self._depleted_trip_events.items():
            if 0 <= int(step) <= int(max_step):
                unserved_total += float(unserved_kwh)
                count_total += int(count)
        return float(unserved_total), int(count_total)

    @staticmethod
    def evaluate_trip_arrival(battery, soc, trip_kwh, *, degraded_capacity=None):
        capacity = float(battery.capacity)
        if capacity <= 0.0:
            return float(soc), 0.0, 0
        soc_val = float(soc)
        trip_val = float(trip_kwh)
        available_kwh = max(soc_val, 0.0) * capacity
        raw_deficit_kwh = trip_val - available_kwh
        tol_kwh = max(1.0e-9, 1.0e-6 * capacity)
        if raw_deficit_kwh > tol_kwh:
            unserved_kwh = raw_deficit_kwh
            depleted_count = 1
        else:
            unserved_kwh = 0.0
            depleted_count = 0
        degraded = float(battery.degraded_capacity if degraded_capacity is None else degraded_capacity)
        ceiling = min(float(getattr(battery, 'max_soc', 1.0)), degraded / capacity)
        arrival_soc = clip_scalar(soc_val - trip_val / capacity, 0.0, ceiling)
        return arrival_soc, unserved_kwh, depleted_count

    @classmethod
    def trip_arrival_soc(cls, battery, soc, trip_kwh, *, degraded_capacity=None):
        arrival_soc, _, _ = cls.evaluate_trip_arrival(
            battery, soc, trip_kwh, degraded_capacity=degraded_capacity,
        )
        return arrival_soc

    def refresh_trip_energy_vehicles(self):
        env = self.env
        env._trip_energy_vehicle_ids = env._trip_energy_vehicle_ids.union(
            ev_id for building in env.buildings
            for charger in building.electric_vehicle_chargers or []
            for ev_id in getattr(charger.charger_simulation, 'trip_energy_vehicle_ids', ())
        )

    def _capture_terminal_trips(self, step):
        """Capture arrivals at the uncontrolled row for a subsequent disjoint reset."""
        active_evs = {ev.name for ev in self.env.electric_vehicles}
        chargers = [charger for building in self.env.buildings
                    for charger in building.electric_vehicle_chargers or []]

        def priority(charger):
            sim = charger.charger_simulation
            previous = charger.past_connected_evs[step - 1] if step > 0 else None
            raw_ev_id = sim.electric_vehicle_id[step] if step < len(sim.electric_vehicle_id) else ''
            ev_name = raw_ev_id.strip() if isinstance(raw_ev_id, str) else ''
            continues = previous is not None and previous.name == ev_name
            return not continues, getattr(charger, '_topology_added_time_step', -1)

        chargers.sort(key=priority)
        seen = set()
        for charger in chargers:
            sim = charger.charger_simulation
            if step >= len(sim.electric_vehicle_charger_state) or sim.electric_vehicle_charger_state[step] != 1:
                continue
            raw_ev_id = sim.electric_vehicle_id[step] if step < len(sim.electric_vehicle_id) else ''
            ev_id = raw_ev_id.strip() if isinstance(raw_ev_id, str) else ''
            if ev_id in seen or ev_id not in active_evs:
                continue
            seen.add(ev_id)
            trips = getattr(sim, 'electric_vehicle_trip_energy_kwh', None)
            if trips is not None and step < len(trips) and np.isfinite(trips[step]):
                self.terminal_trips[ev_id] = float(trips[step])
                ref = None
                current_soc = getattr(sim, 'electric_vehicle_current_soc', None)
                if current_soc is not None and 0 <= step < len(current_soc):
                    cv = current_soc[step]
                    if isinstance(cv, (float, np.floating)) and not np.isnan(cv) and 0.0 <= cv <= 1.0:
                        ref = float(cv)
                if ref is None:
                    est = ChargerSimulation.resolve_estimated_arrival_soc(sim, step, allow_pre_window=True)
                    if est is not None:
                        ref = float(est)
                if ref is not None:
                    self.terminal_trip_references[ev_id] = float(ref)

    @staticmethod
    def _ev_unconnected_drift_std(seconds_per_time_step: float) -> float:
        """Return per-step drift std scaled by physical step duration."""

        seconds = max(float(seconds_per_time_step), 1.0)
        step_hours = seconds / 3600.0
        return 0.2 * np.sqrt(step_hours)

    def step(self, actions):
        """Apply actions, update env variables/reward, then advance time."""

        return self._step_once(actions=actions)

    def step_many(
        self,
        action,
        repeat_steps: int = 1,
        stop_on_done: bool = True,
        return_substeps: bool = False,
    ):
        """Apply one action over multiple internal simulator steps."""

        env = self.env

        try:
            repeat_steps = int(repeat_steps)
        except (TypeError, ValueError) as exc:
            raise ValueError('repeat_steps must be an integer >= 1.') from exc

        if repeat_steps < 1:
            raise ValueError('repeat_steps must be >= 1.')

        if env.terminated or env.truncated:
            raise RuntimeError('Episode has already terminated/truncated. Call reset() before calling step_many() again.')

        if not stop_on_done:
            # CityLearn cannot advance after a terminal transition; keep the
            # argument for API compatibility but still stop on done.
            stop_on_done = True

        debug_timing = bool(getattr(env, 'debug_timing', False))
        macro_start = time.perf_counter() if debug_timing else 0.0
        parse_time = 0.0
        static_action_layout = getattr(env, 'topology_mode', 'static') != 'dynamic'
        topology_service = getattr(env, '_topology_service', None) if not static_action_layout else None
        initial_topology_version = (
            int(getattr(topology_service, '_topology_version', 0))
            if topology_service is not None
            else 0
        )
        stopped_on_topology_change = False
        parsed_action = None

        if static_action_layout:
            parse_start = time.perf_counter() if debug_timing else 0.0
            parsed_action = self.parse_actions(action)
            if debug_timing:
                parse_time = time.perf_counter() - parse_start

        executed_steps = 0
        reward_total: Optional[np.ndarray] = None
        substep_rewards = [] if return_substeps else None
        substep_infos = [] if return_substeps else None
        substep_actions_applied = [] if return_substeps else None
        final_observations = None
        final_info = {}
        robustness_enabled = bool(getattr(getattr(env, '_robustness_service', None), 'enabled', False))
        topology_log_size_start = len(getattr(env, 'topology_event_log', []) or [])

        for step_idx in range(repeat_steps):
            step_parsed_action = parsed_action
            if step_parsed_action is None:
                parse_start = time.perf_counter() if debug_timing else 0.0
                step_parsed_action = self.parse_actions(action)
                if debug_timing:
                    parse_time += time.perf_counter() - parse_start

            collect_observations = bool(
                return_substeps
                or getattr(env, 'check_observation_limits', False)
                or robustness_enabled
            )
            collect_step_info = bool(
                return_substeps
                or step_idx + 1 == repeat_steps
                or int(env.time_step) >= max(int(env.time_steps) - 2, 0)
                or topology_service is not None
            )
            observations, reward, terminated, truncated, info = self._step_once(
                parsed_actions=step_parsed_action,
                collect_observations=collect_observations,
                collect_info=collect_step_info,
            )

            executed_steps += 1
            reward_total = self._accumulate_reward(reward_total, reward)

            if return_substeps:
                substep_rewards.append(reward)
                substep_infos.append(info)
                substep_actions_applied.append(deepcopy(step_parsed_action))
            if collect_step_info:
                final_info = info

            if observations is not None:
                final_observations = observations

            if (terminated or truncated) and stop_on_done:
                break

            if (
                topology_service is not None
                and step_idx + 1 < repeat_steps
                and int(getattr(topology_service, '_topology_version', 0)) != initial_topology_version
            ):
                stopped_on_topology_change = True
                break

        if final_observations is None:
            final_observations = env.observations

        info = dict(final_info) if final_info else dict(env.get_info())
        if not return_substeps and getattr(env, 'interface', 'flat') == 'entity' and 'topology_events_applied' in info:
            info['topology_events_applied'] = list(
                (getattr(env, 'topology_event_log', []) or [])[topology_log_size_start:]
            )
        seconds_per_time_step = float(env.seconds_per_time_step)
        macro_seconds = executed_steps * seconds_per_time_step
        info.update({
            'executed_steps': executed_steps,
            'seconds_per_time_step': env.seconds_per_time_step,
            'macro_seconds': macro_seconds,
        })
        if stopped_on_topology_change:
            info['stopped_on_topology_change'] = True

        if return_substeps:
            info['substep_rewards'] = substep_rewards
            info['substep_infos'] = substep_infos
            info['substep_actions_applied'] = substep_actions_applied

        if debug_timing:
            info['step_many_parse_actions_time'] = parse_time
            info['step_many_total_time'] = time.perf_counter() - macro_start

        return final_observations, self._reward_total_to_list(reward_total), *env._episode_end_flags(), info

    @staticmethod
    def _reward_to_array(reward) -> np.ndarray:
        reward_array = np.asarray(reward, dtype='float64')
        if reward_array.ndim == 0:
            return reward_array.reshape(1)

        return reward_array.reshape(-1)

    def _accumulate_reward(self, total: Optional[np.ndarray], reward) -> np.ndarray:
        reward_array = self._reward_to_array(reward)
        if total is None:
            return reward_array.copy()

        if total.shape != reward_array.shape:
            raise RuntimeError(
                'Reward vector shape changed during step_many; cannot aggregate macro-step rewards safely.'
            )

        return total + reward_array

    @staticmethod
    def _reward_total_to_list(total: Optional[np.ndarray]) -> List[float]:
        if total is None:
            return []

        return [float(value) for value in total.tolist()]

    def _step_once(
        self,
        actions=None,
        *,
        parsed_actions: Optional[List[Mapping[str, float]]] = None,
        collect_observations: bool = True,
        collect_info: bool = True,
    ):
        """Run one simulator transition with optional final observation/info assembly."""

        env = self.env
        debug_timing = bool(getattr(env, 'debug_timing', False)) and bool(collect_info)
        step_start = time.perf_counter() if debug_timing else 0.0
        timings = {} if debug_timing else None

        if env.terminated or env.truncated:
            raise RuntimeError('Episode has already terminated/truncated. Call reset() before calling step() again.')

        env._observations_cache = None
        env._observations_cache_time_step = -1
        timer_start = time.perf_counter() if debug_timing else 0.0
        actions = self.parse_actions(actions) if parsed_actions is None else parsed_actions
        self._require_finite_actions(actions)
        # The parsed actions of this step, after any action wrapper: what the CLI evaluation records.
        env._last_parsed_actions = actions
        capture_entity_execution = (
            bool(collect_info)
            and getattr(env, 'interface', 'flat') == 'entity'
        )
        requested_action_records = (
            self._entity_action_records(actions)
            if capture_entity_execution
            else None
        )
        topology_log_size_before = len(getattr(env, 'topology_event_log', []) or [])
        if debug_timing:
            timings['parse_actions_time'] = time.perf_counter() - timer_start

        timer_start = time.perf_counter() if debug_timing else 0.0
        actions_before_channel = actions
        if getattr(getattr(env, '_robustness_service', None), 'enabled', False):
            actions = env._robustness_service.apply_actions(actions)
            if actions is not actions_before_channel:
                actions = self._clip_parsed_actions(actions)
        post_channel_action_records = (
            requested_action_records
            if capture_entity_execution and actions is actions_before_channel
            else (
                self._entity_action_records(actions)
                if capture_entity_execution
                else None
            )
        )
        if debug_timing:
            timings['robustness_action_time'] = time.perf_counter() - timer_start

        timer_start = time.perf_counter() if debug_timing else 0.0
        clear_step_electric_loads_time = 0.0
        building_apply_action_times = []
        env._provenance_service.begin_step()
        if bool(getattr(env, 'physics_invariant_checks', False)):
            env._physics_invariant_service.capture_battery_energy_before_actions(int(env.time_step))
        market_service = getattr(env, '_community_market_service', None)
        market_uses_bids = bool(getattr(market_service, 'uses_bids', False))
        bid_actions_by_building = (
            {
                str(building.name): building_actions.get('market_bid_actions')
                for building, building_actions in zip(env.buildings, actions)
            }
            if market_uses_bids
            else None
        )
        for building, building_actions in zip(env.buildings, actions):
            if int(env.time_step) == 0:
                clear_start = time.perf_counter() if debug_timing else 0.0
                building.clear_step_electric_loads_for_action()
                if debug_timing:
                    clear_step_electric_loads_time += time.perf_counter() - clear_start
            building_start = time.perf_counter() if debug_timing else 0.0
            building.apply_actions(**building_actions)
            if debug_timing:
                building_apply_action_times.append(time.perf_counter() - building_start)
        if debug_timing:
            timings['apply_actions_time'] = time.perf_counter() - timer_start
            timings['clear_step_electric_loads_time'] = clear_step_electric_loads_time
            timings['building_apply_actions_time'] = float(sum(building_apply_action_times))
            timings['building_apply_actions_mean_time'] = (
                float(np.mean(building_apply_action_times)) if building_apply_action_times else 0.0
            )
            timings['building_apply_actions_max_time'] = (
                float(np.max(building_apply_action_times)) if building_apply_action_times else 0.0
            )

        timer_start = time.perf_counter() if debug_timing else 0.0
        action_execution = (
            self._entity_action_execution(
                requested_records=requested_action_records or {},
                post_channel_records=post_channel_action_records or {},
                time_step=int(env.time_step),
            )
            if capture_entity_execution
            else None
        )
        if debug_timing:
            timings['entity_action_execution_time'] = time.perf_counter() - timer_start

        timer_start = time.perf_counter() if debug_timing else 0.0
        self.update_variables()
        self._record_district_feeder_exceedance()
        self._record_deferrable_service_interval()
        env._provenance_service.settle()
        if debug_timing:
            timings['update_variables_time'] = time.perf_counter() - timer_start
            timings.update(getattr(env, '_last_update_variables_debug_timing', {}))

        timer_start = time.perf_counter() if debug_timing else 0.0
        if getattr(getattr(env, '_demand_response_service', None), 'enabled', False):
            env._demand_response_service.settle_current_time_step()
        if debug_timing:
            timings['demand_response_settlement_time'] = time.perf_counter() - timer_start

        if bool(getattr(env, 'physics_invariant_checks', False)):
            timer_start = time.perf_counter() if debug_timing else 0.0
            env._physics_invariant_service.assert_step_invariants(int(env.time_step))
            if debug_timing:
                timings['physics_invariants_time'] = time.perf_counter() - timer_start
        elif debug_timing:
            timings['physics_invariants_time'] = 0.0

        timer_start = time.perf_counter() if debug_timing else 0.0
        reward_observation_names = self._reward_observation_names()
        if reward_observation_names is None:
            reward_observations = [
                b.observations(include_all=True, normalize=False, periodic_normalization=False) for b in env.buildings
            ]
        else:
            reward_observations = [
                b.observations(
                    include_all=True,
                    normalize=False,
                    periodic_normalization=False,
                    observation_names=reward_observation_names,
                )
                for b in env.buildings
            ]
        if reward_observation_names is None or 'charging_constraint_violation_kwh' in reward_observation_names:
            for b, obs in zip(env.buildings, reward_observations):
                if (
                    getattr(b, '_charging_constraints_enabled', False)
                    and 'charging_constraint_violation_kwh' not in obs
                ):
                    obs['charging_constraint_violation_kwh'] = b._charging_constraint_last_penalty_kwh
        if reward_observation_names is None or 'net_electricity_consumption_cost' in reward_observation_names:
            settled_step = int(env.time_step)
            for b, obs in zip(env.buildings, reward_observations):
                if 'net_electricity_consumption_cost' not in obs:
                    obs['net_electricity_consumption_cost'] = float(b.net_electricity_consumption_cost[settled_step])
        if debug_timing:
            reward_observations_time = time.perf_counter() - timer_start
            timings['reward_observations_time'] = reward_observations_time
            timings['building_observations_retrieval_time'] = reward_observations_time

        timer_start = time.perf_counter() if debug_timing else 0.0
        reward = env.reward_function.calculate(observations=reward_observations)
        env._rewards_history.append(reward)
        if debug_timing:
            timings['reward_calculation_time'] = time.perf_counter() - timer_start

        timer_start = time.perf_counter() if debug_timing else 0.0
        partial_render_time = self.next_time_step()
        if debug_timing:
            timings['next_time_step_time'] = time.perf_counter() - timer_start
            timings.update(getattr(env, '_last_next_time_step_debug_timing', {}))

        if market_uses_bids and market_service is not None:
            if bool(getattr(env, 'terminated', False)):
                market_service.clear_terminal_state()
                if debug_timing:
                    timings['community_market_clearing_time'] = 0.0
            else:
                timer_start = time.perf_counter() if debug_timing else 0.0
                market_service.clear_next_time_step(bid_actions_by_building or {})
                if debug_timing:
                    timings['community_market_clearing_time'] = time.perf_counter() - timer_start

        env._provenance_service.synchronize()
        topology_events_applied = list(
            (getattr(env, 'topology_event_log', []) or [])[topology_log_size_before:]
        )
        end_export_time = 0.0
        final_kpi_export_time = 0.0
        timer_start = time.perf_counter() if debug_timing else 0.0
        env._maybe_log_periodic_metrics()
        if debug_timing:
            timings['periodic_metrics_time'] = time.perf_counter() - timer_start

        if env.terminated:
            timer_start = time.perf_counter() if debug_timing else 0.0
            rewards_history = default_history(env, 'rewards')
            reward_history = env.rewards[1:] if rewards_history is None else rewards_history.rows(1)
            reward_vectors: List[np.ndarray] = []
            max_len = 1

            for reward_item in reward_history:
                arr = np.asarray(reward_item, dtype='float32')
                vec = arr.reshape(1) if arr.ndim == 0 else arr.reshape(-1)
                reward_vectors.append(vec)
                max_len = max(max_len, int(vec.size))

            rewards = np.full((len(reward_vectors), max_len), np.nan, dtype='float32')
            for i, vec in enumerate(reward_vectors):
                rewards[i, :vec.size] = vec

            valid = ~np.isnan(rewards)
            valid_count = valid.sum(axis=0).astype(np.float32)
            safe_min = np.where(np.any(valid, axis=0), np.nanmin(rewards, axis=0), np.nan)
            safe_max = np.where(np.any(valid, axis=0), np.nanmax(rewards, axis=0), np.nan)
            safe_sum = np.nansum(rewards, axis=0)
            safe_mean = np.divide(
                safe_sum,
                valid_count,
                out=np.full_like(safe_sum, np.nan, dtype='float32'),
                where=valid_count > 0,
            )

            def _to_python(value: np.ndarray):
                scalar = value.reshape(-1)
                if scalar.size == 1:
                    return float(scalar[0])
                return scalar.tolist()

            env.episode_rewards.append({
                'min': _to_python(safe_min),
                'max': _to_python(safe_max),
                'sum': _to_python(safe_sum),
                'mean': _to_python(safe_mean),
            })
            if debug_timing:
                timings['terminal_reward_summary_time'] = time.perf_counter() - timer_start

            if env.render_mode == 'end' and env.render_enabled:
                final_index = min(env.time_steps - 1, env.time_step - 1) if env.time_step > 0 else 0
                if debug_timing:
                    export_start = time.perf_counter()
                env._export_episode_render_data(final_index)
                if debug_timing:
                    end_export_time = time.perf_counter() - export_start
            elif env.render_mode == 'during' and env.render_enabled:
                if debug_timing:
                    export_start = time.perf_counter()
                env._flush_render_buffer()
                if debug_timing:
                    end_export_time = time.perf_counter() - export_start

            if (
                env.export_kpis_on_episode_end
                and env._should_export_current_episode()
                and not env._final_kpis_exported
            ):
                if debug_timing:
                    final_kpi_export_start = time.perf_counter()
                env.export_final_kpis()
                if debug_timing:
                    final_kpi_export_time = time.perf_counter() - final_kpi_export_start
        elif debug_timing:
            timings['terminal_reward_summary_time'] = 0.0

        timer_start = time.perf_counter() if debug_timing else 0.0
        next_observations = env.observations if collect_observations else None
        if debug_timing:
            timings['next_observations_time'] = time.perf_counter() - timer_start
            if collect_observations and getattr(env, 'interface', 'flat') == 'entity':
                timings.update(getattr(env, '_last_entity_observation_debug_timing', {}))

        timer_start = time.perf_counter() if debug_timing else 0.0
        info = dict(env.get_info()) if collect_info else {}
        from citylearn.internal.observation_contract import configuration
        hidden_faults = configuration(env)['mode'] == 'hidden_faults'
        if collect_info and action_execution is not None and not hidden_faults:
            info['entity_action_execution'] = action_execution
            info['topology_events_applied'] = topology_events_applied
        if debug_timing:
            timings['get_info_time'] = time.perf_counter() - timer_start
            info['partial_render_time'] = partial_render_time
            info['end_export_time'] = end_export_time
            info['final_kpi_export_time'] = final_kpi_export_time
            info['terminal_export_time'] = end_export_time + final_kpi_export_time
            info.update(timings)
            info['step_total_time'] = time.perf_counter() - step_start

        terminated, truncated = env._episode_end_flags()
        return next_observations, reward, terminated, truncated, info

    def _entity_action_execution(
        self,
        *,
        requested_records: Mapping[str, Mapping[str, Any]],
        post_channel_records: Mapping[str, Mapping[str, Any]],
        time_step: int,
    ) -> Optional[Mapping[str, Any]]:
        """Build an entity-bound action audit for the completed transition."""

        env = self.env
        if getattr(env, 'interface', 'flat') != 'entity':
            return None
        building_by_id = {
            str(building.name): building for building in env.buildings
        }
        entries = []
        for target_key in sorted(set(requested_records) | set(post_channel_records)):
            requested = requested_records.get(target_key)
            post = post_channel_records.get(target_key)
            descriptor = post or requested
            if descriptor is None:
                continue
            building_id = str(descriptor.get('building') or '')
            building = building_by_id.get(building_id)
            requested_value = requested.get('value') if requested is not None else None
            post_channel_value = post.get('value') if post is not None else None
            feedback = self._action_feedback(
                descriptor=descriptor,
                building=building,
                time_step=time_step,
                post_channel_value=post_channel_value,
            )
            reasons = list(feedback.get('limitation_reasons', []))
            if (
                requested_value is not None
                and post_channel_value is not None
                and abs(float(requested_value) - float(post_channel_value)) > 1.0e-12
            ):
                reasons.insert(0, 'actuator_channel_modified')
            entries.append(
                {
                    'agent_id': building_id,
                    'owner_module_id': self._owner_module_id(descriptor),
                    'target_entity_id': self._action_target_entity_id(descriptor, building),
                    'action_name': str(descriptor.get('target_feature') or ''),
                    'requested_value': self._optional_float(requested_value),
                    'post_channel_value': self._optional_float(post_channel_value),
                    'limited_value': feedback.get('limited_value'),
                    'applied_value': feedback.get('applied_value'),
                    'applied_power_kw': feedback.get('applied_power_kw'),
                    'limitation_reasons': list(dict.fromkeys(reasons)),
                }
            )
        return {
            'version': 'entity_action_execution_v1',
            'time_step': int(time_step),
            'entries': entries,
        }

    def _entity_action_records(
        self,
        actions: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, Mapping[str, Any]]:
        """Capture immutable scalar intent without copying action containers."""

        records = {}
        for building, action_dict in zip(self.env.buildings, actions):
            if not isinstance(action_dict, Mapping):
                continue
            building_id = str(building.name)
            for key, value in action_dict.items():
                if not str(key).endswith('_action'):
                    continue
                feature = str(key)[:-len('_action')]
                target_type = 'storage' if feature == 'electrical_storage' else 'building'
                target_id = building_id
                global_id = (
                    f'{building_id}/{feature}'
                    if target_type == 'storage'
                    else building_id
                )
                target_key = f'{target_type}:{target_id}:{feature}'
                records[target_key] = {
                    'target_key': target_key,
                    'target_type': target_type,
                    'target_id': target_id,
                    'target_feature': feature,
                    'building': building_id,
                    'raw_id': feature,
                    'global_id': global_id,
                    'value': self._optional_float(value),
                }

            ev_actions = action_dict.get('electric_vehicle_storage_actions', {})
            if isinstance(ev_actions, Mapping):
                for charger_id, value in ev_actions.items():
                    charger_id = str(charger_id)
                    target_key = (
                        f'charger:{building_id}:{charger_id}:'
                        'electric_vehicle_storage'
                    )
                    records[target_key] = {
                        'target_key': target_key,
                        'target_type': 'charger',
                        'target_id': charger_id,
                        'target_feature': 'electric_vehicle_storage',
                        'building': building_id,
                        'raw_id': charger_id,
                        'global_id': f'{building_id}/{charger_id}',
                        'value': self._optional_float(value),
                    }

            deferrable_actions = action_dict.get('deferrable_appliance_actions', {})
            if isinstance(deferrable_actions, Mapping):
                for action_name, value in deferrable_actions.items():
                    feature = str(action_name)
                    prefix = 'deferrable_appliance_'
                    appliance_id = (
                        feature[len(prefix):]
                        if feature.startswith(prefix)
                        else feature
                    )
                    target_key = (
                        f'deferrable_appliance:{building_id}:{appliance_id}:start'
                    )
                    records[target_key] = {
                        'target_key': target_key,
                        'target_type': 'deferrable_appliance',
                        'target_id': appliance_id,
                        'target_feature': 'start',
                        'building': building_id,
                        'raw_id': appliance_id,
                        'global_id': f'{building_id}/{appliance_id}',
                        'value': self._optional_float(value),
                    }

            escalator_actions = action_dict.get('escalator_actions', {})
            if isinstance(escalator_actions, Mapping):
                for action_name, value in escalator_actions.items():
                    feature = str(action_name)
                    escalator_id = (
                        feature[len('escalator_'):]
                        if feature.startswith('escalator_')
                        else feature
                    )
                    target_key = f'building:{building_id}:{feature}'
                    records[target_key] = {
                        'target_key': target_key,
                        'target_type': 'building',
                        'target_id': building_id,
                        'target_feature': feature,
                        'building': building_id,
                        'raw_id': escalator_id,
                        'global_id': f'{building_id}/{escalator_id}',
                        'value': self._optional_float(value),
                    }

            market_bid_actions = action_dict.get('market_bid_actions', {})
            if isinstance(market_bid_actions, Mapping):
                for action_name, value in market_bid_actions.items():
                    feature = str(action_name)
                    target_key = f'building:{building_id}:{feature}'
                    records[target_key] = {
                        'target_key': target_key,
                        'target_type': 'building',
                        'target_id': building_id,
                        'target_feature': feature,
                        'building': building_id,
                        'raw_id': feature,
                        'global_id': building_id,
                        'value': self._optional_float(value),
                    }
        return records

    @staticmethod
    def _optional_float(value: Any) -> Optional[float]:
        if value is None:
            return None
        try:
            result = float(value)
        except (TypeError, ValueError):
            return None
        return result if np.isfinite(result) else None

    @staticmethod
    def _owner_module_id(descriptor: Mapping[str, Any]) -> str:
        return str(descriptor.get('global_id') or descriptor.get('target_id') or '')

    @staticmethod
    def _action_target_entity_id(descriptor: Mapping[str, Any], building: Any) -> str:
        target_type = str(descriptor.get('target_type') or '')
        if target_type == 'charger' and building is not None:
            charger = getattr(building, '_charger_lookup', {}).get(str(descriptor.get('raw_id') or ''))
            ev = getattr(charger, 'connected_electric_vehicle', None) if charger is not None else None
            if ev is not None:
                return str(getattr(ev, 'name', descriptor.get('global_id') or ''))
        return str(descriptor.get('global_id') or descriptor.get('target_id') or '')

    def _action_feedback(
        self,
        *,
        descriptor: Mapping[str, Any],
        building: Any,
        time_step: int,
        post_channel_value: Optional[float],
    ) -> Mapping[str, Any]:
        if building is None:
            return {
                'limited_value': None,
                'applied_value': None,
                'applied_power_kw': None,
                'limitation_reasons': [],
            }

        target_type = str(descriptor.get('target_type') or '')
        reasons = []
        limited_value = None
        applied_value = None
        applied_power_kw = None
        owner = None
        reason_prefix = 'action_feedback_'

        if target_type == 'storage':
            owner = building
            prefix = 'action_feedback_electrical_storage_'
            limited_value = self._series_value(
                getattr(building, f'{prefix}limited_action_normalized', None),
                time_step,
            )
            applied_energy = self._series_value(
                getattr(getattr(building, 'electrical_storage', None), 'electricity_consumption', None),
                time_step,
            )
            applied_power_kw = self._energy_to_power(applied_energy)
            reason_prefix = prefix
        elif target_type == 'charger':
            owner = getattr(building, '_charger_lookup', {}).get(str(descriptor.get('raw_id') or ''))
            if owner is not None:
                limited_value = self._series_value(
                    getattr(owner, 'action_feedback_limited_action_normalized', None),
                    time_step,
                )
                applied_energy = self._series_value(
                    getattr(owner, 'electricity_consumption', None),
                    time_step,
                )
                applied_power_kw = self._energy_to_power(applied_energy)
        elif target_type == 'deferrable_appliance':
            owner = next(
                (
                    appliance
                    for appliance in (getattr(building, 'deferrable_appliances', None) or [])
                    if str(getattr(appliance, 'name', '')) == str(descriptor.get('raw_id') or '')
                ),
                None,
            )
            if owner is not None:
                applied_value = self._series_value(
                    getattr(owner, 'action_feedback_last_start_applied', None),
                    time_step,
                )
                limited_value = applied_value
        elif target_type == 'building' and str(descriptor.get('target_feature') or '').startswith('escalator_'):
            escalator = next(
                (
                    esc
                    for esc in (getattr(building, 'escalators', None) or [])
                    if str(getattr(esc, 'name', '')) == str(descriptor.get('raw_id') or '')
                ),
                None,
            )
            if escalator is not None:
                applied_energy = self._series_value(
                    getattr(escalator, 'electricity_consumption', None),
                    time_step,
                )
                applied_power_kw = self._energy_to_power(applied_energy)
                applied_state = self._series_value(
                    getattr(escalator, 'state_history', None),
                    time_step,
                )
                requested_state = self._series_value(
                    getattr(escalator, 'requested_state_history', None),
                    time_step,
                )
                limited_value = post_channel_value
                applied_value = None if applied_state is None else float(applied_state) / 2.0
                unavailable = hasattr(escalator, '_available') and not escalator._available()
                state_differs = (
                    applied_state is not None
                    and requested_state is not None
                    and int(round(applied_state)) != int(round(requested_state))
                )
                if unavailable and state_differs:
                    reasons.append('availability')
                if bool(getattr(building, 'power_outage', False)) and applied_state is not None:
                    applied_int = int(round(applied_state))
                    requested_int = None if requested_state is None else int(round(requested_state))
                    held_by_dwell = False
                    min_steps = int(getattr(escalator, 'minimum_state_steps', 1) or 1)
                    if time_step > 0 and min_steps > 1 and state_differs:
                        prev_state = self._series_value(getattr(escalator, 'state_history', None), time_step - 1)
                        state_changes = getattr(escalator, 'state_changes', None)
                        if prev_state is not None and int(round(prev_state)) == applied_int and state_changes is not None:
                            last_change = -min_steps
                            for idx in range(time_step - 1, -1, -1):
                                if bool(state_changes[idx]):
                                    last_change = idx
                                    break
                            if (time_step - last_change) < min_steps:
                                held_by_dwell = True
                    state_power = escalator._power_for_state(applied_int) if hasattr(escalator, '_power_for_state') else None
                    power_curtailed = (
                        not unavailable
                        and state_power is not None
                        and applied_power_kw is not None
                        and applied_power_kw < float(state_power) - 1.0e-6
                    )
                    if (
                        not unavailable
                        and requested_int is not None
                        and applied_int < requested_int
                        and not held_by_dwell
                    ) or power_curtailed:
                        reasons.append('outage')

        if owner is not None:
            for reason in (
                'availability',
                'power_limit',
                'soc_limit',
                'building_headroom',
                'phase_headroom',
                'export_headroom',
                'outage',
                'deferrable_window',
            ):
                value = self._series_value(
                    getattr(owner, f'{reason_prefix}clip_reason_{reason}', None),
                    time_step,
                )
                if value is not None and value > 0.5:
                    reasons.append(reason)

        return {
            'limited_value': self._optional_float(limited_value),
            'applied_value': self._optional_float(applied_value),
            'applied_power_kw': self._optional_float(applied_power_kw),
            'limitation_reasons': reasons,
        }

    @staticmethod
    def _series_value(values: Any, index: int) -> Optional[float]:
        if values is None:
            return None
        try:
            return float(values[int(index)])
        except (IndexError, TypeError, ValueError):
            return None

    def _energy_to_power(self, value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        step_hours = max(float(getattr(self.env, 'seconds_per_time_step', 3600.0)) / 3600.0, 1.0e-12)
        return float(value) / step_hours

    def _reward_observation_names(self):
        for attribute_name in ('required_observation_names', 'required_observations'):
            names = getattr(self.env.reward_function, attribute_name, None)
            if callable(names):
                names = names()
            names = self._normalize_reward_observation_names(names)
            if names is not None:
                return names

        provider = getattr(self.env.reward_function, 'get_required_observation_names', None)
        if not callable(provider):
            return None

        return self._normalize_reward_observation_names(provider())

    @staticmethod
    def _normalize_reward_observation_names(names):
        if names is None:
            return None

        if isinstance(names, str):
            return (names,)

        if isinstance(names, Mapping):
            merged = []
            for value in names.values():
                if value is None:
                    return None
                if isinstance(value, str):
                    merged.append(value)
                else:
                    merged.extend(value)
            names = merged

        return tuple(dict.fromkeys(names))

    def step_without_feedback(self, actions):
        """Apply actions and advance state without reward, observation or info output.

        This is used by internal sidecar rollouts whose policy reads state directly
        from the environment and whose outputs are only evaluated after rollout.
        """

        env = self.env

        if env.terminated or env.truncated:
            raise RuntimeError('Episode has already terminated/truncated. Call reset() before calling step() again.')

        env._observations_cache = None
        env._observations_cache_time_step = -1
        actions = self.parse_actions(actions)
        actions_before_channel = actions
        if getattr(getattr(env, '_robustness_service', None), 'enabled', False):
            actions = env._robustness_service.apply_actions(actions)
            if actions is not actions_before_channel:
                actions = self._clip_parsed_actions(actions)

        env._provenance_service.begin_step()
        if bool(getattr(env, 'physics_invariant_checks', False)):
            env._physics_invariant_service.capture_battery_energy_before_actions(int(env.time_step))
        market_service = getattr(env, '_community_market_service', None)
        market_uses_bids = bool(getattr(market_service, 'uses_bids', False))
        bid_actions_by_building = (
            {
                str(building.name): building_actions.get('market_bid_actions')
                for building, building_actions in zip(env.buildings, actions)
            }
            if market_uses_bids
            else None
        )
        for building, building_actions in zip(env.buildings, actions):
            if int(env.time_step) == 0:
                building.clear_step_electric_loads_for_action()
            building.apply_actions(**building_actions)

        self.update_variables()
        self._record_district_feeder_exceedance()
        self._record_deferrable_service_interval()
        env._provenance_service.settle()
        if getattr(getattr(env, '_demand_response_service', None), 'enabled', False):
            env._demand_response_service.settle_current_time_step()
        if bool(getattr(env, 'physics_invariant_checks', False)):
            env._physics_invariant_service.assert_step_invariants(int(env.time_step))

        self.next_time_step()
        if market_uses_bids and market_service is not None:
            if bool(getattr(env, 'terminated', False)):
                market_service.clear_terminal_state()
            else:
                market_service.clear_next_time_step(bid_actions_by_building or {})

        env._provenance_service.synchronize()
        return env._episode_end_flags()

    def _clip_parsed_actions(self, actions: Sequence[Mapping[str, Any]]) -> Sequence[Mapping[str, Any]]:
        """Re-clip robustness-perturbed actions to each building's action space."""

        for building, action_dict in zip(self.env.buildings, actions):
            if not isinstance(action_dict, dict):
                continue
            space = building.action_space
            lows, highs = space.low.tolist(), space.high.tolist()
            ev_actions = action_dict.get('electric_vehicle_storage_actions')
            deferrable_actions = action_dict.get('deferrable_appliance_actions')
            escalator_actions = action_dict.get('escalator_actions')
            market_bid_actions = action_dict.get('market_bid_actions')

            for name, low, high in zip(building.active_actions, lows, highs):
                if name.startswith(ELECTRIC_VEHICLE_ACTION_PREFIX):
                    charger_id = name[len(ELECTRIC_VEHICLE_ACTION_PREFIX):]
                    if isinstance(ev_actions, dict) and charger_id in ev_actions:
                        ev_actions[charger_id] = clip_action(ev_actions[charger_id], low, high)
                elif name.startswith(DEFERRABLE_APPLIANCE_ACTION_PREFIX):
                    if isinstance(deferrable_actions, dict) and name in deferrable_actions:
                        deferrable_actions[name] = clip_action(deferrable_actions[name], low, high)
                elif name.startswith(ESCALATOR_ACTION_PREFIX):
                    if isinstance(escalator_actions, dict) and name in escalator_actions:
                        escalator_actions[name] = clip_action(escalator_actions[name], low, high)
                elif name.startswith(MARKET_BID_ACTION_PREFIX):
                    if isinstance(market_bid_actions, dict) and name in market_bid_actions:
                        market_bid_actions[name] = clip_action(market_bid_actions[name], low, high)
                else:
                    key = f'{name}_action'
                    if key in action_dict:
                        action_dict[key] = clip_action(action_dict[key], low, high)

        return actions

    def _require_finite_actions(self, parsed_actions) -> None:
        """Reject NaN and infinite actions before they reach the device models.

        A non-finite value would otherwise pass ``min``/``max`` limits unchanged (``min(x, nan)``
        returns ``x``), so a NaN storage action became the largest possible discharge.
        """

        def check(mapping, index, prefix=''):
            for key, value in mapping.items():
                if isinstance(value, Mapping):
                    check(value, index, f'{prefix}{key}.')
                    continue
                if isinstance(value, (bool, np.bool_)):
                    finite = False
                else:
                    try:
                        finite = math.isfinite(float(value))
                    except (TypeError, ValueError):
                        finite = False
                if not finite:
                    buildings = self.env.buildings
                    building = buildings[index].name if index < len(buildings) else index
                    raise ValueError(
                        f"Action '{prefix}{key}' of building '{building}' is {value!r}; actions must be finite numbers."
                    )

        for index, mapping in enumerate(parsed_actions or []):
            if isinstance(mapping, Mapping):
                check(mapping, index)

    def parse_actions(self, actions) -> List[Mapping[str, float]]:
        """Return mapping of action name to action value for each building."""

        env = self.env

        if getattr(env, 'interface', 'flat') == 'entity':
            return env._entity_service.parse_actions(actions)

        building_actions = []
        cache = getattr(env, '_active_actions_cache', None)
        cached_expected = getattr(env, '_expected_central_action_count', None)
        current_actions = [list(b.active_actions) for b in env.buildings]
        current_expected = sum(len(v) for v in current_actions)

        if cache is None or cached_expected != current_expected or cache != current_actions:
            env._refresh_action_cache()

        def _is_scalar(value: Any) -> bool:
            return bool(np.isscalar(value))

        def _to_vector(value: Any, *, context: str) -> List[float]:
            if isinstance(value, np.ndarray):
                array = np.asarray(value)
                if array.ndim == 1:
                    return array.tolist()
                if array.ndim == 2 and array.shape[0] == 1:
                    return array[0].tolist()
                raise AssertionError(f'{context} must be a 1D action vector.')

            if isinstance(value, (list, tuple)):
                if len(value) == 0:
                    return []
                if all(_is_scalar(v) for v in value):
                    return list(value)
                if len(value) == 1:
                    inner = value[0]
                    if isinstance(inner, (list, tuple, np.ndarray)):
                        return _to_vector(inner, context=context)
                raise AssertionError(f'{context} must be a 1D action vector.')

            raise AssertionError(f'{context} must be a 1D action vector.')

        if env.central_agent:
            actions = _to_vector(actions, context='central_agent actions')
            number_of_actions = len(actions)
            expected_number_of_actions = env._expected_central_action_count
            assert number_of_actions == expected_number_of_actions, \
                f'Expected {expected_number_of_actions} actions but {number_of_actions} were parsed to env.step.'

            for building in env.buildings:
                size = building.action_space.shape[0]
                building_actions.append(actions[0:size])
                actions = actions[size:]

        else:
            if isinstance(actions, np.ndarray):
                array = np.asarray(actions)
                if array.ndim == 2:
                    building_actions = [row.tolist() for row in array]
                else:
                    raise AssertionError(
                        'Expected one action vector per building when central_agent=False.'
                    )
            elif isinstance(actions, (list, tuple)):
                building_actions = []
                for idx, action_vector in enumerate(actions):
                    if isinstance(action_vector, (list, tuple, np.ndarray)):
                        building_actions.append(_to_vector(action_vector, context=f'building action vector at index {idx}'))
                    else:
                        raise AssertionError(
                            'Expected one action vector per building when central_agent=False.'
                        )
            else:
                raise AssertionError('Expected one action vector per building when central_agent=False.')

            number_of_building_actions = len(building_actions)
            expected_building_actions = len(env.buildings)
            assert number_of_building_actions == expected_building_actions, \
                f'Expected {expected_building_actions} building action vectors but {number_of_building_actions} were provided.'

        for building, building_action in zip(env.buildings, building_actions):
            number_of_actions = len(building_action)
            expected_number_of_actions = building.action_space.shape[0]
            assert number_of_actions == expected_number_of_actions, \
                f'Expected {expected_number_of_actions} for {building.name} but {number_of_actions} actions were provided.'

        active_actions = env._active_actions_cache
        parsed_actions = []
        # Out-of-range actions are clipped to the action space, as entity tables are.
        for i, building in enumerate(env.buildings):
            space = building.action_space
            lows, highs = space.low.tolist(), space.high.tolist()
            values = []
            for act_name, action, low, high in zip(active_actions[i], building_actions[i], lows, highs):
                if isinstance(action, (bool, np.bool_)):
                    raise ValueError(
                        f"Action '{act_name}' of building '{building.name}' is {action!r}; actions must be finite numbers."
                    )
                try:
                    scalar_action = float(action)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Action '{act_name}' of building '{building.name}' is {action!r}; actions must be finite numbers."
                    ) from exc
                if not math.isfinite(scalar_action):
                    raise ValueError(
                        f"Action '{act_name}' of building '{building.name}' is {action!r}; actions must be finite numbers."
                    )
                values.append(clip_action(action, low, high))
            parsed_actions.append(building_action_kwargs(active_actions[i], values))

        return parsed_actions

    def next_time_step(self):
        r"""Advance all buildings to next `time_step`."""

        env = self.env
        debug_timing = bool(getattr(env, 'debug_timing', False))
        timings = {} if debug_timing else None
        current_step = int(env.time_step)
        last_action_step = max(env.time_steps - 2, 0)
        reached_terminal_transition = current_step >= last_action_step
        topology = env._topology_service if env.topology_mode == 'dynamic' else None
        suspended_evs = topology.suspended_evs if topology is not None else ()

        partial_render_time = 0.0
        if getattr(env, 'render_enabled', False):
            if env.render_mode == 'during':
                if debug_timing:
                    render_start = time.perf_counter()
                    env.render()
                    partial_render_time = time.perf_counter() - render_start
                else:
                    env.render()
        if debug_timing:
            timings['next_time_step_render_time'] = partial_render_time

        if not reached_terminal_transition:
            timer_start = time.perf_counter() if debug_timing else 0.0
            for building in env.buildings:
                building.next_time_step()
            if debug_timing:
                timings['next_time_step_buildings_time'] = time.perf_counter() - timer_start

            timer_start = time.perf_counter() if debug_timing else 0.0
            for electric_vehicle in env.electric_vehicles:
                electric_vehicle.next_time_step()
            for electric_vehicle in suspended_evs:
                electric_vehicle.next_time_step()
            if debug_timing:
                timings['next_time_step_electric_vehicles_time'] = time.perf_counter() - timer_start
        elif debug_timing:
            timings['next_time_step_buildings_time'] = 0.0
            timings['next_time_step_electric_vehicles_time'] = 0.0

        timer_start = time.perf_counter() if debug_timing else 0.0
        Environment.next_time_step(env)
        if debug_timing:
            timings['next_time_step_environment_time'] = time.perf_counter() - timer_start

        if reached_terminal_transition:
            # Buildings stay on the last executed interval so their series hold only
            # committed intervals. The terminal observation is still for the new
            # environment time step: exogenous data at it, endogenous at the last interval.
            for building in env.buildings:
                building._terminal_observation_time_step = int(env.time_step)

        # Apply the topology for the new interval before reading charger schedules.
        # An EV suspended over the elapsed interval still receives its mobility update on reentry.
        timer_start = time.perf_counter() if debug_timing else 0.0
        previous_active_evs = env.electric_vehicles
        topology_changed = topology is not None and topology.apply_events_for_time_step(int(env.time_step))
        if topology_changed:
            self.refresh_trip_energy_vehicles()
        if (
            reached_terminal_transition and getattr(env, '_trip_energy_vehicle_ids', ())
            and env.ev_soc_carryover and env.episode_split_boundary == 'disjoint'
        ):
            self._capture_terminal_trips(int(env.time_step))
        if debug_timing:
            timings['topology_time'] = time.perf_counter() - timer_start

        # Carry external charger rows into the new interval and let the mobility provider update
        # them now: the energy of the finished interval is final and nothing is associated yet.
        mobility = getattr(env, '_mobility_service', None)
        if mobility is not None and mobility.active:
            mobility.advance(int(env.time_step), terminal=reached_terminal_transition)

        if not reached_terminal_transition:
            timer_start = time.perf_counter() if debug_timing else 0.0
            continuing_evs = None
            if topology_changed:
                continuing_evs = set(previous_active_evs).intersection(env.electric_vehicles)
            self.simulate_unconnected_ev_soc(continuing_evs=continuing_evs, suspended_evs=suspended_evs)
            if debug_timing:
                timings['next_time_step_unconnected_ev_soc_time'] = time.perf_counter() - timer_start
        elif debug_timing:
            timings['next_time_step_unconnected_ev_soc_time'] = 0.0

        if not reached_terminal_transition:
            timer_start = time.perf_counter() if debug_timing else 0.0
            self.associate_chargers_to_electric_vehicles(terminal=reached_terminal_transition)
            if debug_timing:
                timings['next_time_step_associate_chargers_time'] = time.perf_counter() - timer_start
        else:
            timer_start = time.perf_counter() if debug_timing else 0.0
            self._associate_terminal_observation_chargers()
            if debug_timing:
                timings['next_time_step_associate_chargers_time'] = time.perf_counter() - timer_start

        if topology_changed:
            env._refresh_action_cache()
            env._entity_service.invalidate()
            env.reward_function.env_metadata = env.get_metadata()

        if debug_timing:
            env._last_next_time_step_debug_timing = timings

        return partial_render_time

    def _associate_terminal_observation_chargers(self):
        """Refresh live charger-to-EV pointers for terminal observation ``t = N - 1`` without mutating committed device histories."""

        env = self.env
        t = int(env.time_step)
        ev_by_name = {ev.name: ev for ev in env.electric_vehicles}
        trace_vehicles = getattr(env, '_trip_energy_vehicle_ids', ())
        carryover = getattr(env, '_ev_soc_carryover_context', None) or {}
        chargers = [
            charger
            for building in env.buildings
            for charger in (building.electric_vehicle_chargers or [])
        ]
        for charger in chargers:
            charger.connected_electric_vehicle = None
            charger.incoming_electric_vehicle = None

        def _continues_session(charger) -> bool:
            if t <= 0 or t - 1 >= len(charger.past_connected_evs):
                return False
            previous = charger.past_connected_evs[t - 1]
            sim = charger.charger_simulation
            if sim is None or t >= len(sim.electric_vehicle_id):
                return False
            if not trace_vehicles:
                return previous is not None and previous.name == sim.electric_vehicle_id[t]
            ev_label = ChargerSimulation._normal_label(sim.electric_vehicle_id[t])
            if previous is None or previous.name != ev_label:
                return False
            trips = getattr(sim, 'electric_vehicle_trip_energy_kwh', None)
            if trips is not None and t < len(trips) and np.isfinite(trips[t]):
                return False
            session_ids = getattr(sim, 'electric_vehicle_session_id', None)
            curr_sess = ChargerSimulation._normal_label(session_ids[t]) if session_ids is not None and t < len(session_ids) else None
            prev_sess = ChargerSimulation._normal_label(session_ids[t - 1]) if session_ids is not None and t - 1 < len(session_ids) else None
            if curr_sess is not None and prev_sess is not None:
                return curr_sess == prev_sess
            if curr_sess is None:
                departure_time = getattr(sim, 'electric_vehicle_departure_time', None)
                if departure_time is not None and t < len(departure_time):
                    prev_cd = departure_time[t - 1]
                    curr_cd = departure_time[t]
                    if np.isfinite(prev_cd) and np.isfinite(curr_cd) and prev_cd <= 1 and curr_cd > prev_cd:
                        return False
            return True

        chargers.sort(key=lambda c: (
            0 if _continues_session(c) else 1,
            getattr(c, '_topology_added_time_step', -1),
        ))

        holder_by_ev = {}
        for charger in chargers:
            sim = charger.charger_simulation
            if sim is None or t >= len(sim.electric_vehicle_charger_state):
                continue
            state = sim.electric_vehicle_charger_state[t]
            if np.isnan(state) or state not in [1, 2]:
                continue
            ev_id = sim.electric_vehicle_id[t] if t < len(sim.electric_vehicle_id) else None
            if trace_vehicles:
                ev_lookup = ChargerSimulation._normal_label(ev_id)
                if ev_lookup is None:
                    continue
            else:
                if not (isinstance(ev_id, str) and ev_id.strip() not in ['', 'nan']):
                    continue
                ev_lookup = ev_id
            ev = ev_by_name.get(ev_lookup)
            if ev is None:
                continue
            if state == 1:
                if ev.name in holder_by_ev:
                    continue
                charger.connected_electric_vehicle = ev
                holder_by_ev[ev.name] = charger
                if not _continues_session(charger):
                    cap_attr = getattr(ev.battery, 'capacity', None)
                    cap = 0.0 if cap_attr is None else float(cap_attr)
                    deg_attr = getattr(ev.battery, 'degraded_capacity', None)
                    deg = cap if deg_attr is None else float(deg_attr)
                    max_soc_attr = getattr(ev.battery, 'max_soc', None)
                    max_soc = 1.0 if max_soc_attr is None else float(max_soc_attr)
                    dod_attr = getattr(ev.battery, 'depth_of_discharge', None)
                    dod = 1.0 if dod_attr is None else float(dod_attr)
                    min_soc = max(0.0, 1.0 - dod)
                    batt_t = int(ev.battery.time_step)
                    elapsed = max(t - batt_t, 0)
                    loss_attr = getattr(ev.battery, 'step_loss_fraction', None)
                    loss = 0.0 if loss_attr is None else float(loss_attr)
                    before_soc = float(np.float32(min(max(float(ev.battery.soc[batt_t]) * ((1.0 - loss) ** elapsed), 0.0), 1.0)))

                    trips = getattr(sim, 'electric_vehicle_trip_energy_kwh', None)
                    trip_kwh = float(trips[t]) if trips is not None and 0 <= t < len(trips) else np.nan
                    traced = np.isfinite(trip_kwh)

                    reference = None
                    current_soc = getattr(sim, 'electric_vehicle_current_soc', None)
                    if current_soc is not None and 0 <= t < len(current_soc):
                        cv = current_soc[t]
                        if isinstance(cv, (float, np.floating)) and not np.isnan(cv) and 0.0 <= cv <= 1.0:
                            reference = float(cv)

                    soc_val = None
                    used_trip = False
                    chain_start = int(
                        carryover.get('chain_start', env.episode_tracker.episode_start_time_step or 0)
                        if carryover.get('carried_in', False)
                        else (env.episode_tracker.episode_start_time_step or 0)
                    )
                    restart = (
                        traced and chain_start > 0
                        and ev.name not in self._trace_visits
                    )
                    if reference is not None and not traced:
                        soc_val = reference
                    elif traced and not restart:
                        soc_val = self.trip_arrival_soc(ev.battery, before_soc, trip_kwh)
                        used_trip = True
                    elif reference is not None:
                        soc_val = reference
                    else:
                        est = ChargerSimulation.resolve_estimated_arrival_soc(sim, t, allow_pre_window=True)
                        if est is not None:
                            soc_val = float(est)
                        elif traced:
                            soc_val = self.trip_arrival_soc(ev.battery, before_soc, trip_kwh)
                            used_trip = True
                        elif ev.name in trace_vehicles:
                            soc_val = before_soc
                            used_trip = True

                    if soc_val is not None:
                        if not used_trip:
                            soc_val = min(max(float(soc_val), min_soc), max_soc)
                            if cap > 0.0 and soc_val * cap > deg:
                                lim = np.float32(deg / cap)
                                if float(lim) * cap > deg:
                                    lim = np.nextafter(lim, np.float32(0.0))
                                soc_val = float(lim)
                        else:
                            soc_val = min(max(float(soc_val), 0.0), max_soc)
                            lim = np.float32(soc_val)
                            if float(lim) > max_soc:
                                lim = np.nextafter(lim, np.float32(0.0))
                            if cap > 0.0 and float(lim) * cap > deg:
                                lim = np.float32(deg / cap)
                                if float(lim) * cap > deg:
                                    lim = np.nextafter(lim, np.float32(0.0))
                            soc_val = float(lim)
                        ev.battery._terminal_observation_soc = (t, float(soc_val))
                        boundary_soc = getattr(charger, '_topology_connection_soc', None)
                        if boundary_soc is None:
                            boundary_soc = charger._topology_connection_soc = {}
                        boundary_soc[t] = float(soc_val)
            elif state == 2:
                charger.incoming_electric_vehicle = ev

    def associate_chargers_to_electric_vehicles(self, *, terminal=False):
        r"""Associate charger to its corresponding EV based on charger simulation state."""

        env = self.env
        ev_by_name = {ev.name: ev for ev in env.electric_vehicles}
        trace_vehicles = getattr(env, '_trip_energy_vehicle_ids', ())

        def _resolve_arrival_soc(
            simulation: ChargerSimulation,
            step: int,
            prev_state: float,
            prev_id: Union[str, None],
            ev_identifier: str,
            ev,
            trip_kwh,
        ) -> Union[float, None]:
            current_soc = getattr(simulation, 'electric_vehicle_current_soc', None)
            reference = None
            if current_soc is not None and 0 <= step < len(current_soc):
                current_value = current_soc[step]
                if isinstance(current_value, (float, np.floating)) and not np.isnan(current_value) and 0.0 <= current_value <= 1.0:
                    reference = float(current_value)
            traced = np.isfinite(trip_kwh)
            if reference is not None and not traced:
                return reference

            if prev_state in (2, 3) and step > 0:
                if trace_vehicles:
                    prev_norm = ChargerSimulation._normal_label(prev_id)
                    curr_norm = ChargerSimulation._normal_label(ev_identifier)
                    if prev_norm is not None and prev_norm != curr_norm:
                        raise ValueError(
                            f"Charger dataset EV mismatch: expected '{curr_norm}' but found '{prev_norm}' at time step {step - 1}."
                        )
                elif isinstance(prev_id, str) and prev_id.strip() not in {'', 'nan'} and prev_id != ev_identifier:
                    raise ValueError(
                        f"Charger dataset EV mismatch: expected '{ev_identifier}' but found '{prev_id}' at time step {step - 1}."
                    )

            # Independent windows start from recorded arrival SOC when available. A carried
            # stock or an earlier visit in this episode supplies the base for relative trips.
            carryover = getattr(env, '_ev_soc_carryover_context', None) or {}
            chain_start = int(
                carryover.get('chain_start', env.episode_tracker.episode_start_time_step or 0)
                if carryover.get('carried_in', False)
                else (env.episode_tracker.episode_start_time_step or 0)
            )
            restart = (
                traced and chain_start > 0
                and ev.name not in self._trace_visits
            )
            if traced and not restart:
                arrival_soc, unserved_kwh, depleted_count = self.evaluate_trip_arrival(
                    ev.battery, ev.battery.soc[step], trip_kwh,
                )
                if not terminal and depleted_count > 0:
                    self._depleted_trip_events[('arrival', ev.name, int(step))] = (unserved_kwh, depleted_count)
                return arrival_soc
            if reference is not None:
                return reference

            # The estimate sits on the incoming rows of this session, not always on the last one, or
            # else on the connection row; the KPI and departure-audit references use the same row.
            # On step 0 of a shared carryover episode, arrivals without a step-0 file value keep the
            # carried SOC (`test_ev_soc_carryover`); disjoint splits inspect the skipped boundary row.
            carryover_ctx = getattr(env, '_ev_soc_carryover_context', None) or {}
            allow_pre_window = restart or not (
                step == 0
                and carryover_ctx.get('carried_in', False)
                and getattr(env, 'episode_split_boundary', 'shared') == 'shared'
            )
            estimated = ChargerSimulation.resolve_estimated_arrival_soc(
                simulation, step, allow_pre_window=allow_pre_window,
            )
            if estimated is not None:
                return float(estimated)
            if traced:
                arrival_soc, unserved_kwh, depleted_count = self.evaluate_trip_arrival(
                    ev.battery, ev.battery.soc[step], trip_kwh,
                )
                if not terminal and depleted_count > 0:
                    self._depleted_trip_events[('arrival', ev.name, int(step))] = (unserved_kwh, depleted_count)
                return arrival_soc
            return None

        chargers = [
            charger
            for building in env.buildings
            for charger in (building.electric_vehicle_chargers or [])
        ]
        # One EV can be plugged into only one charger. Overlapping charger schedules, e.g. a
        # charger cloned by a topology event while its source is still active, would otherwise
        # charge the same battery through two chargers at once. The charger that held the EV in
        # the previous step keeps it; otherwise chargers loaded from the schema come before
        # chargers added by topology events (earliest first), then building order.
        holder_by_ev = {}
        for charger in chargers:
            if charger.connected_electric_vehicle is not None:
                holder_by_ev[charger.connected_electric_vehicle.name] = charger

        def _continues_session(charger) -> bool:
            t = env.time_step
            if t <= 0 or t - 1 >= len(charger.past_connected_evs):
                return False
            previous = charger.past_connected_evs[t - 1]
            raw_id = charger.charger_simulation.electric_vehicle_id[t]
            target_id = ChargerSimulation._normal_label(raw_id) if trace_vehicles else raw_id
            return previous is not None and previous.name == target_id

        chargers.sort(key=lambda c: (
            0 if _continues_session(c) else 1,
            getattr(c, '_topology_added_time_step', -1),
        ))

        for charger in chargers:
            sim = charger.charger_simulation
            state = sim.electric_vehicle_charger_state[env.time_step]

            if np.isnan(state) or state not in [1, 2]:
                continue

            ev_id = sim.electric_vehicle_id[env.time_step]
            prev_state = np.nan
            prev_ev_id = None
            if env.time_step > 0:
                idx = env.time_step - 1
                if idx < len(sim.electric_vehicle_charger_state):
                    prev_state = sim.electric_vehicle_charger_state[idx]
                if idx < len(sim.electric_vehicle_id):
                    prev_ev_id = sim.electric_vehicle_id[idx]

            ev_lookup = ChargerSimulation._normal_label(ev_id) if trace_vehicles else (
                ev_id if isinstance(ev_id, str) and ev_id.strip() not in ['', 'nan'] else None
            )
            if ev_lookup is not None:
                if trace_vehicles:
                    ev_id = ev_lookup
                    prev_ev_id = ChargerSimulation._normal_label(prev_ev_id)
                ev = ev_by_name.get(ev_lookup)
                if ev is None:
                    continue

                if state == 1:
                    holder = holder_by_ev.get(ev.name)
                    if holder is not None and holder is not charger:
                        double_booked = getattr(charger, '_double_booked_steps', None)
                        if double_booked is None:
                            double_booked = charger._double_booked_steps = set()
                        double_booked.add(int(env.time_step))
                        self._warn_ev_double_booking(ev, charger, holder)
                        continue

                    # Idempotent behavior: the method may be called again in the same
                    # time step when topology changed and action/observation layouts are refreshed.
                    just_connected = False
                    if charger.connected_electric_vehicle is None:
                        charger.plug_car(ev)
                        holder_by_ev[ev.name] = charger
                        just_connected = True
                    elif charger.connected_electric_vehicle is not ev:
                        raise ValueError(
                            f"Charger '{charger.charger_id}' already connected to "
                            f"'{charger.connected_electric_vehicle.name}' but dataset requires '{ev.name}' "
                            f"at time step {env.time_step}."
                        )
                    # ``Charger.next_time_step`` clears the live object
                    # reference before association, so ``just_connected``
                    # is true on every connected control step.  It must not
                    # be used as the session boundary: doing so would force
                    # a dataset current-SOC reference at every step and
                    # overwrite the controller's charging decision.  The
                    # committed runtime history distinguishes a continuing
                    # session from a true arrival or from a charger/member
                    # that has just appeared mid-session.
                    previous_runtime_ev = (
                        charger.past_connected_evs[env.time_step - 1]
                        if env.time_step > 0
                        and env.time_step - 1 < len(charger.past_connected_evs)
                        else None
                    )
                    session_ids = getattr(
                        sim, 'electric_vehicle_session_id', None
                    )
                    session_id = (
                        session_ids[env.time_step]
                        if session_ids is not None
                        and env.time_step < len(session_ids)
                        else None
                    )
                    previous_session_id = (
                        session_ids[env.time_step - 1]
                        if session_ids is not None
                        and env.time_step > 0
                        and env.time_step - 1 < len(session_ids)
                        else None
                    )
                    if trace_vehicles:
                        norm_session = ChargerSimulation._normal_label(session_id)
                        norm_prev_session = ChargerSimulation._normal_label(previous_session_id)
                        has_session_identity = norm_session is not None
                        session_changed = (
                            has_session_identity
                            and norm_prev_session is not None
                            and norm_session != norm_prev_session
                        )
                    else:
                        has_session_identity = (
                            isinstance(session_id, str)
                            and session_id.strip() not in {'', 'nan'}
                        )
                        session_changed = (
                            has_session_identity
                            and isinstance(previous_session_id, str)
                            and previous_session_id.strip() not in {'', 'nan'}
                            and session_id != previous_session_id
                        )
                    trips = getattr(sim, 'electric_vehicle_trip_energy_kwh', None)
                    trip_kwh = np.nan if trips is None else trips[env.time_step]
                    traced = np.isfinite(trip_kwh)
                    session_changed = session_changed or traced
                    # Legacy charger files do not expose session identity.
                    # A countdown reset after a value of one is the exact
                    # boundary-compatible fallback for a back-to-back
                    # session of the same EV.
                    if not session_changed and not has_session_identity and env.time_step > 0:
                        departure_time = getattr(
                            sim, 'electric_vehicle_departure_time', None
                        )
                        if (
                            departure_time is not None
                            and env.time_step < len(departure_time)
                        ):
                            previous_countdown = departure_time[env.time_step - 1]
                            current_countdown = departure_time[env.time_step]
                            session_changed = (
                                np.isfinite(previous_countdown)
                                and np.isfinite(current_countdown)
                                and previous_countdown <= 1
                                and current_countdown > previous_countdown
                            )
                    is_new_connection = just_connected and (
                        previous_runtime_ev is not ev or session_changed
                    )
                    if is_new_connection:
                        if is_external(charger):
                            # The provider sets telemetry explicitly. Record the battery state for
                            # observations and departure KPIs without reapplying it.
                            boundary_soc = getattr(charger, '_topology_connection_soc', None)
                            if boundary_soc is None:
                                boundary_soc = charger._topology_connection_soc = {}
                            boundary_soc[env.time_step] = float(ev.battery.soc[env.time_step])
                            ev._arrival_soc_time_step = env.time_step
                            continue

                        continuing_schedule = prev_state == 1 and prev_ev_id == ev_id and not session_changed
                        topology_connection = env._topology_service.enabled and (
                            getattr(charger, '_topology_added_time_step', None) == env.time_step
                            or continuing_schedule
                        )
                        # Changing ports mid-session must not reapply telemetry for a vehicle
                        # that has already been served at the preceding interval.
                        handover = topology_connection and continuing_schedule and (
                            env._topology_service.was_ev_connected(ev, env.time_step - 1)
                        )
                        # With `ev_soc_carryover`, a session that continues from the previous
                        # episode keeps the SOC carried at reset instead of the schedule's.
                        carryover = getattr(env, '_ev_soc_carryover_context', None) or {}
                        carried = (
                            env.time_step == 0
                            and carryover.get('carried_in', False)
                            and ev.name in carryover.get('continuing', ())
                            and ev.name in carryover.get('soc', {})
                        )
                        # The terminal row has no control interval. For shared splits the
                        # next reset applies the arrival; disjoint splits carry it explicitly.
                        soc_value = None if handover or carried or (traced and terminal) else _resolve_arrival_soc(
                            sim, env.time_step, prev_state, prev_ev_id, ev_id, ev, trip_kwh,
                        )
                        if not terminal and ev.name in trace_vehicles:
                            self._trace_visits.add(ev.name)
                        if soc_value is not None:
                            ev.battery.force_set_soc(soc_value)
                            ev._arrival_soc_time_step = env.time_step
                            # Record the pre-action arrival SOC at this connection boundary so
                            # observations, rewards, and departure audits never read the prior
                            # disconnected step's SOC (ev.battery.soc[t - 1]).
                            boundary_soc = getattr(charger, '_topology_connection_soc', None)
                            if boundary_soc is None:
                                boundary_soc = charger._topology_connection_soc = {}
                            boundary_soc[env.time_step] = float(ev.battery.soc[env.time_step])
                        elif not handover and not (terminal and traced) and ev.name in trace_vehicles:
                            boundary_soc = getattr(charger, '_topology_connection_soc', None)
                            if boundary_soc is None:
                                boundary_soc = charger._topology_connection_soc = {}
                            boundary_soc[env.time_step] = float(ev.battery.soc[env.time_step])
                            ev._arrival_soc_time_step = env.time_step
                        # An EV that arrives on the first row of a carried episode without an arrival SOC in
                        # the file keeps its simulated SOC, which is the carried one, as in one run.
                        kept_carried = (
                            soc_value is None
                            and not handover
                            and env.time_step == 0
                            and carryover.get('carried_in', False)
                            and ev.name in carryover.get('soc', {})
                        )
                        if carried or kept_carried:
                            # The carried SOC is this session's start SOC in the episode: record it where the
                            # KPIs, the departure audit and the observations read a connection boundary,
                            # instead of the EV's initial SOC.
                            boundary_soc = getattr(charger, '_topology_connection_soc', None)
                            if boundary_soc is None:
                                boundary_soc = charger._topology_connection_soc = {}
                            boundary_soc[env.time_step] = float(ev.battery.soc[env.time_step])
                        if topology_connection and not (terminal and traced):
                            # Capture the real boundary before any action changes the new stock.
                            boundary_soc = getattr(charger, '_topology_connection_soc', None)
                            if boundary_soc is None:
                                boundary_soc = charger._topology_connection_soc = {}
                            boundary_soc[env.time_step] = float(ev.battery.soc[env.time_step])
                            ev._arrival_soc_time_step = env.time_step
                elif state == 2:
                    charger.associate_incoming_car(ev)

    def _warn_ev_double_booking(self, ev, charger, holder):
        """Warn once per charger pair that a schedule asked for an EV plugged in elsewhere."""

        env = self.env
        warned = getattr(env, '_ev_double_booking_warnings', None)
        if warned is None:
            warned = set()
            env._ev_double_booking_warnings = warned

        key = (ev.name, charger.charger_id, holder.charger_id)
        if key in warned:
            return

        warned.add(key)
        warnings.warn(
            f"Charger '{charger.charger_id}' is scheduled to connect '{ev.name}' at time step {env.time_step}, "
            f"but it is already plugged into charger '{holder.charger_id}'; '{charger.charger_id}' stays idle "
            "while that session lasts.",
            RuntimeWarning,
            stacklevel=2,
        )

    def simulate_unconnected_ev_soc(self, *, continuing_evs=None, suspended_evs=()):
        """Simulate SOC changes for EVs that are not under charger control at t+1."""

        env = self.env
        t = env.time_step
        if t + 1 >= env.episode_tracker.episode_time_steps:
            return

        charger_event_by_ev_id = {}
        trip_energy_vehicle_ids = getattr(env, '_trip_energy_vehicle_ids', ())
        for building in env.buildings:
            for charger in building.electric_vehicle_chargers or []:
                sim: ChargerSimulation = charger.charger_simulation

                curr_id = sim.electric_vehicle_id[t] if t < len(sim.electric_vehicle_id) else ''
                next_id = sim.electric_vehicle_id[t + 1] if t + 1 < len(sim.electric_vehicle_id) else ''
                curr_state = sim.electric_vehicle_charger_state[t] if t < len(sim.electric_vehicle_charger_state) else np.nan
                next_state = sim.electric_vehicle_charger_state[t + 1] if t + 1 < len(sim.electric_vehicle_charger_state) else np.nan

                if isinstance(curr_id, str) and curr_id.strip() not in {'', 'nan'} and curr_state == 1:
                    charger_event_by_ev_id[curr_id] = ('connected', None)
                    if curr_id == next_id:
                        continue

                is_connecting = (
                    isinstance(next_id, str)
                    and next_id.strip() not in {'', 'nan'}
                    and next_state == 1
                    and curr_state != 1
                )
                if not is_connecting or next_id in charger_event_by_ev_id:
                    continue

                # Skip away-from-home drift on the step before arrival; arrival SOC is
                # applied at t + 1 in associate_chargers_to_electric_vehicles() without
                # pre-mutating ev.battery.soc[t].
                charger_event_by_ev_id[next_id] = ('connecting', None)

        mobility = getattr(env, '_mobility_service', None)
        reported_soc = mobility.reported_soc if mobility is not None else ()

        for ev in env.electric_vehicles:
            if continuing_evs is not None and ev not in continuing_evs:
                continue
            ev_id = ev.name
            if getattr(ev, 'external', False) or ev_id in reported_soc:
                continue
            event = charger_event_by_ev_id.get(ev_id)
            if event is not None or ev_id in trip_energy_vehicle_ids:
                continue

            if t > 0:
                # The drift starts from the SOC after this step's standby loss, as for suspended EVs (#236).
                last_soc = ev.battery.soc[t]
                drift_std = self._ev_unconnected_drift_std(env.seconds_per_time_step)
                stream = self.ev_drift_generator(ev.name, random_streams.EV_AWAY_SOC_DRIFT)
                variability = np.clip(stream.normal(1.0, drift_std), 0.6, 1.4)
                # Exogenous away-from-home movement: driving can reduce SOC, offsite charging can raise it.
                ev.battery.force_set_soc(float(np.clip(last_soc * variability, 0.0, 1.0)))

        if suspended_evs:
            # Use a separate stream so suspension does not shift mobility draws for participating EVs.
            drift_std = self._ev_unconnected_drift_std(env.seconds_per_time_step)
            for ev in suspended_evs:
                if ev.name in trip_energy_vehicle_ids:
                    continue
                battery = ev.battery
                soc_after_standby = float(battery.soc[t])
                stream = self.ev_drift_generator(ev.name, random_streams.EV_SUSPENDED_SOC_DRIFT)
                variability = np.clip(stream.normal(1.0, drift_std), 0.6, 1.4)
                battery.force_set_soc(float(np.clip(soc_after_standby * variability, 0.0, 1.0)))

    def ev_drift_generator(self, ev_name: str, purpose: str) -> np.random.Generator:
        """Persistent stream of one EV's away-from-charger SOC drift in this episode.

        One stream per EV, so an EV's draws do not depend on which other EVs are away or members.
        """

        env = self.env
        streams = getattr(env, '_ev_drift_generators', None)

        if streams is None:
            streams = env._ev_drift_generators = {}

        key = (purpose, ev_name)

        if key not in streams:
            streams[key] = random_streams.generator(
                env.random_seed, purpose, 'electric_vehicle', ev_name, env.episode_tracker.random_stream_episode,
                *random_streams.namespace_parts(getattr(env, 'random_stream_namespace', None)),
            )

        return streams[key]

    def _record_deferrable_service_interval(self):
        for building in self.env.buildings:
            for appliance in building.deferrable_appliances or []:
                appliance.record_service_interval()

    def update_variables(self):
        """Update district aggregate series from current building states."""

        env = self.env
        debug_timing = bool(getattr(env, 'debug_timing', False))
        timings = {} if debug_timing else None

        timer_start = time.perf_counter() if debug_timing else 0.0
        building_update_times = []
        for building in env.buildings:
            building_start = time.perf_counter() if debug_timing else 0.0
            building.update_variables()
            if debug_timing:
                building_update_times.append(time.perf_counter() - building_start)
        if debug_timing:
            timings['update_variables_buildings_time'] = time.perf_counter() - timer_start
            timings['building_update_variables_mean_time'] = (
                float(np.mean(building_update_times)) if building_update_times else 0.0
            )
            timings['building_update_variables_max_time'] = (
                float(np.max(building_update_times)) if building_update_times else 0.0
            )

        timer_start = time.perf_counter() if debug_timing else 0.0
        if getattr(env, 'community_market_enabled', False):
            market_service = getattr(env, '_community_market_service', None)
            if market_service is not None and getattr(market_service, 'uses_bids', False):
                market_service.settle_current_time_step()
            else:
                self._apply_community_market_settlement()
        if debug_timing:
            timings['community_market_settlement_time'] = time.perf_counter() - timer_start

        timer_start = time.perf_counter() if debug_timing else 0.0
        # NumPy 1 summed these float32 values from an int start in float64; keep that under NEP 50.
        total = sum((building.net_electricity_consumption[env.time_step] for building in env.buildings), numpy1_scalar(0))
        env._net_electricity_consumption_history.put(env.time_step, total)

        total_cost = sum((building.net_electricity_consumption_cost[env.time_step] for building in env.buildings), numpy1_scalar(0))
        env._net_electricity_consumption_cost_history.put(env.time_step, total_cost)

        total_emission = sum((building.net_electricity_consumption_emission[env.time_step] for building in env.buildings), numpy1_scalar(0))
        env._net_electricity_consumption_emission_history.put(env.time_step, total_emission)
        if debug_timing:
            timings['district_aggregate_update_time'] = time.perf_counter() - timer_start
            env._last_update_variables_debug_timing = timings

    def _record_district_feeder_exceedance(self) -> None:
        """Record settled district feeder import and export exceedances at ``env.time_step`` without altering dispatch."""
        env = self.env
        if not getattr(env, 'district_electrical_service_enabled', False):
            return

        from citylearn.internal.electrical_limits import (
            district_feeder_exceedances_kw,
            resolve_district_feeder_limits_at,
        )

        step = int(env.time_step)
        step_hours = float(env.seconds_per_time_step) / 3600.0
        settled_energy_kwh = (
            float(env.net_electricity_consumption[step])
            if step < len(env.net_electricity_consumption)
            else 0.0
        )
        settled_power_kw = settled_energy_kwh / step_hours if step_hours > 0.0 else 0.0
        import_limit_kw, export_limit_kw = resolve_district_feeder_limits_at(
            env._district_electrical_service_parsed,
            step,
            episode_start_time_step=int(getattr(env.episode_tracker, 'episode_start_time_step', 0) or 0),
        )
        imp_exc, exp_exc = district_feeder_exceedances_kw(
            settled_power_kw,
            import_limit_kw,
            export_limit_kw,
        )

        if env._feeder_import_exceedance_kw is None or step >= env._feeder_import_exceedance_kw.size:
            new_size = max(step + 1, 1)
            imp_buf = np.zeros(new_size, dtype='float64')
            exp_buf = np.zeros(new_size, dtype='float64')
            if env._feeder_import_exceedance_kw is not None:
                imp_buf[:env._feeder_import_exceedance_kw.size] = env._feeder_import_exceedance_kw
            if env._feeder_export_exceedance_kw is not None:
                exp_buf[:env._feeder_export_exceedance_kw.size] = env._feeder_export_exceedance_kw
            env._feeder_import_exceedance_kw = imp_buf
            env._feeder_export_exceedance_kw = exp_buf

        env._feeder_import_exceedance_kw[step] = imp_exc
        env._feeder_export_exceedance_kw[step] = exp_exc
        env._feeder_recorded_length = max(int(getattr(env, '_feeder_recorded_length', 0)), step + 1)

    @staticmethod
    def _to_scalar(value, default: float = 0.0) -> float:
        try:
            scalar = float(value)
        except (TypeError, ValueError):
            return float(default)

        if not np.isfinite(scalar):
            return float(default)

        return scalar

    def _resolve_step_value(self, value, time_step: int, default: float = 0.0) -> float:
        if isinstance(value, (list, tuple, np.ndarray)):
            if len(value) == 0:
                return float(default)
            index = min(max(time_step, 0), len(value) - 1)
            return self._to_scalar(value[index], default)

        return self._to_scalar(value, default)

    @staticmethod
    def _allocate_equal_share_import(imports: np.ndarray, traded_kwh: float) -> np.ndarray:
        """Allocate local traded energy equally among importers with demand caps."""

        allocations = np.zeros_like(imports, dtype='float64')
        remaining = max(float(traded_kwh), 0.0)
        eps = 1e-9

        while remaining > eps:
            needs = imports - allocations
            active = needs > eps
            active_count = int(np.count_nonzero(active))

            if active_count == 0:
                break

            share = remaining / active_count
            granted = np.minimum(share, needs[active])
            granted_total = float(granted.sum())

            if granted_total <= eps:
                break

            allocations[active] += granted
            remaining -= granted_total

        return allocations

    @staticmethod
    def _allocate_weighted_share_import(imports: np.ndarray, traded_kwh: float, weights: np.ndarray) -> np.ndarray:
        """Allocate local traded energy among importers using member weights with demand caps."""

        allocations = np.zeros_like(imports, dtype='float64')
        remaining = max(float(traded_kwh), 0.0)
        eps = 1e-9
        weights = np.array(weights, dtype='float64')
        weights = np.clip(weights, 0.0, None)

        while remaining > eps:
            needs = imports - allocations
            active = needs > eps
            if not np.any(active):
                break

            active_weights = weights[active]
            weight_sum = float(active_weights.sum())
            if weight_sum <= eps:
                granted = np.minimum(remaining / float(np.count_nonzero(active)), needs[active])
            else:
                granted = np.minimum(remaining * (active_weights / weight_sum), needs[active])

            granted_total = float(granted.sum())
            if granted_total <= eps:
                break

            allocations[active] += granted
            remaining -= granted_total

        return allocations

    def _apply_community_market_settlement(self):
        """Apply optional intracommunity settlement and override building costs for current step."""

        env = self.env
        t = env.time_step
        if len(env.buildings) == 0:
            return

        ratio = self._to_scalar(getattr(env, 'community_market_sell_ratio', 0.8), 0.8)
        ratio = min(max(ratio, 0.0), 1.0)

        net_values = np.array([self._to_scalar(building.net_electricity_consumption[t], 0.0) for building in env.buildings], dtype='float64')
        imports = np.clip(net_values, 0.0, None)
        exports = np.clip(-net_values, 0.0, None)

        total_import = float(imports.sum())
        total_export = float(exports.sum())
        traded_kwh = min(total_import, total_export) if getattr(env, 'community_market_local_enabled', True) else 0.0
        weights_cfg = getattr(env, 'community_market_import_member_weights', {}) or {}
        weights = np.array(
            [self._to_scalar(weights_cfg.get(building.name, 1.0), 1.0) for building in env.buildings],
            dtype='float64',
        )

        if total_import > 0.0 and traded_kwh > 0.0:
            local_import = self._allocate_weighted_share_import(imports, traded_kwh, weights)
        else:
            local_import = np.zeros_like(imports, dtype='float64')

        if total_export > 0.0:
            local_export = exports * (traded_kwh / total_export)
        else:
            local_export = np.zeros_like(exports, dtype='float64')

        market_settlement = []

        for idx, building in enumerate(env.buildings):
            grid_import_price = self._to_scalar(building.pricing.electricity_pricing[t], 0.0)
            from citylearn.community_dataset import settlement_prices
            grid_export_price, local_buy_price, local_sell_price = settlement_prices(env, building.name, t, grid_import_price)
            local_price = local_buy_price
            counterfactual_legacy_cost = self._to_scalar(building.net_electricity_consumption_cost[t], 0.0)
            # Without sharing, all surplus is exported at the same external
            # tariff. Export revenue is not a benefit created by local trading.
            # Subtracting it preserves the historical zero-export-price case.
            counterfactual_grid_cost = counterfactual_legacy_cost - exports[idx] * grid_export_price

            grid_import_remaining = max(imports[idx] - local_import[idx], 0.0)
            grid_export_remaining = max(exports[idx] - local_export[idx], 0.0)

            cost = (
                grid_import_remaining * grid_import_price
                + local_import[idx] * local_buy_price
                - local_export[idx] * local_sell_price
                - grid_export_remaining * grid_export_price
            )
            savings = counterfactual_grid_cost - cost

            building.set_net_electricity_consumption_cost(cost, time_step=t)
            market_settlement.append(
                {
                    'building': building.name,
                    'local_import_kwh': float(local_import[idx]),
                    'local_export_kwh': float(local_export[idx]),
                    'grid_import_kwh': float(grid_import_remaining),
                    'grid_export_kwh': float(grid_export_remaining),
                    'local_price': float(local_price),
                    'local_buy_price': float(local_buy_price),
                    'local_sell_price': float(local_sell_price),
                    'operator_balance_eur': float(local_import[idx]*local_buy_price-local_export[idx]*local_sell_price),
                    'grid_import_price': float(grid_import_price),
                    'grid_export_price': float(grid_export_price),
                    'counterfactual_cost_eur': float(counterfactual_grid_cost),
                    'settled_cost_eur': float(cost),
                    'market_savings_eur': float(savings),
                }
            )

        env._last_community_market_settlement = market_settlement

        history = getattr(env, '_community_market_settlement_history', None)
        if history is not None:
            if len(history) == t:
                history.append(market_settlement)
            elif len(history) == t + 1:
                history[t] = market_settlement
            else:
                del history[t + 1:]
                if len(history) < t:
                    history.extend([[] for _ in range(t - len(history))])
                history.append(market_settlement)
