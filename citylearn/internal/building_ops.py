# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

from __future__ import annotations

import logging
from functools import lru_cache
from math import isfinite, nan, sqrt
from typing import TYPE_CHECKING, Dict, Iterable, List, Mapping, Optional, Set, Tuple, Union

import numpy as np
from citylearn.internal.scalars import clip_scalar, numpy1_scalar
from citylearn.internal.service_energy import unserved_energy

from citylearn.electric_vehicle_charger import Charger
from citylearn.energy_model import DeferrableAppliance, ElectricDevice, Escalator, HeatPump
from citylearn.preprocessing import Normalize, PeriodicNormalization
from citylearn.internal.units import power_kw_to_energy_kwh, to_dataset_resolution_energy
from citylearn.internal import grid_availability
from citylearn.internal.electrical_limits import allocate_electrical_service, electrical_service_violation_kw

if TYPE_CHECKING:
    from citylearn.building import Building

LOGGER = logging.getLogger(__name__)

_FEEDBACK_FLOAT_DTYPE = np.dtype(np.float32)
_FEEDBACK_BOOL_DTYPE = np.dtype(np.bool_)
_CLIP_REASONS = (
    'availability',
    'power_limit',
    'soc_limit',
    'building_headroom',
    'phase_headroom',
    'export_headroom',
    'outage',
    'deferrable_window',
)
_CHARGER_VALUE_ATTRS = (
    'action_feedback_requested_action_normalized',
    'action_feedback_limited_action_normalized',
    'action_feedback_requested_power_kw',
    'action_feedback_limited_power_kw',
)
_DEFAULT_REASON_ATTRS = tuple(f'action_feedback_clip_reason_{reason}' for reason in _CLIP_REASONS)
_DEFAULT_REASON_MAP = {reason: f'action_feedback_clip_reason_{reason}' for reason in _CLIP_REASONS}
_STORAGE_PREFIX = 'action_feedback_electrical_storage_'
_STORAGE_VALUE_ATTRS = (
    f'{_STORAGE_PREFIX}requested_action_normalized',
    f'{_STORAGE_PREFIX}limited_action_normalized',
    f'{_STORAGE_PREFIX}requested_power_kw',
    f'{_STORAGE_PREFIX}limited_power_kw',
)
_STORAGE_REASON_ATTRS = tuple(f'{_STORAGE_PREFIX}clip_reason_{reason}' for reason in _CLIP_REASONS)
_STORAGE_REASON_MAP = {reason: f'{_STORAGE_PREFIX}clip_reason_{reason}' for reason in _CLIP_REASONS}
_DEFERRABLE_VALUE_ATTRS = (
    'action_feedback_last_start_requested',
    'action_feedback_last_start_applied',
    'action_feedback_start_blocked',
)
_SINGLE_PHASE = ('L1',)
_THREE_PHASES = ('L1', 'L2', 'L3')
_FLOAT32_EPS = float(np.finfo(np.float32).eps)
_NUMERIC_KINDS = frozenset(('f', 'i', 'u'))
_BUILDING_SERIES_PROPS = (
    'energy_from_cooling_device',
    'energy_from_heating_device',
    'energy_from_dhw_device',
    'energy_to_non_shiftable_load',
    'solar_generation',
    'net_electricity_consumption',
)
_REALIZED_ENERGY_SIMULATION_OBSERVATIONS = frozenset((
    'non_shiftable_load',
    'solar_generation',
    'cooling_demand',
    'heating_demand',
    'dhw_demand',
    'average_unmet_cooling_setpoint_difference',
))
_REALIZED_WEATHER_OBSERVATIONS = frozenset((
    'outdoor_dry_bulb_temperature',
    'outdoor_relative_humidity',
    'diffuse_solar_irradiance',
    'direct_solar_irradiance',
))
_REALIZED_ADDITIONAL_OBSERVATIONS = frozenset((
    'occupant_interaction_indoor_dry_bulb_temperature_set_point_delta',
))


@lru_cache(maxsize=2048)
def _ev_charger_observation_names(charger_id: str) -> Tuple[str, ...]:
    return (
        f'electric_vehicle_charger_{charger_id}_connected_state',
        f'connected_electric_vehicle_at_charger_{charger_id}_departure_time',
        f'connected_electric_vehicle_at_charger_{charger_id}_required_soc_departure',
        f'connected_electric_vehicle_at_charger_{charger_id}_soc',
        f'connected_electric_vehicle_at_charger_{charger_id}_battery_capacity',
        f'electric_vehicle_charger_{charger_id}_incoming_state',
        f'incoming_electric_vehicle_at_charger_{charger_id}_estimated_arrival_time',
        f'incoming_electric_vehicle_at_charger_{charger_id}_estimated_soc_arrival',
    )


@lru_cache(maxsize=256)
def _is_standard_building_series(building_type: type) -> bool:
    from citylearn.building import Building

    if (
        not issubclass(building_type, Building)
        or building_type.__getattribute__ is not object.__getattribute__
        or hasattr(building_type, '__getattr__')
        or building_type.time_step is not Building.time_step
    ):
        return False
    for prop in _BUILDING_SERIES_PROPS:
        if getattr(building_type, prop, None) is not getattr(Building, prop):
            return False
    return True


_BASE_ACTION_PROPS = None


def _base_action_props():
    global _BASE_ACTION_PROPS
    if _BASE_ACTION_PROPS is None:
        from citylearn.building import Building, _BASE_ACTIVE_ACTIONS, _BASE_ACTION_METADATA
        _BASE_ACTION_PROPS = (Building, _BASE_ACTIVE_ACTIONS, _BASE_ACTION_METADATA)
    return _BASE_ACTION_PROPS


def _is_standard_building_actions(building_type: type) -> bool:
    building_cls, base_active, base_meta = _base_action_props()
    return (
        issubclass(building_type, building_cls)
        and building_type.__getattribute__ is object.__getattribute__
        and not hasattr(building_type, '__getattr__')
        and building_type.active_actions is base_active
        and building_type.action_metadata is base_meta
    )


_BASE_DEMAND_UPDATERS = None


def _base_demand_updaters():
    global _BASE_DEMAND_UPDATERS
    if _BASE_DEMAND_UPDATERS is None:
        from citylearn.building import _BASE_UPDATE_COOLING_DEMAND, _BASE_UPDATE_HEATING_DEMAND
        _BASE_DEMAND_UPDATERS = (_BASE_UPDATE_COOLING_DEMAND, _BASE_UPDATE_HEATING_DEMAND)
    return _BASE_DEMAND_UPDATERS


@lru_cache(maxsize=256)
def _is_standard_building_dispatch(building_type: type) -> bool:
    from citylearn.building import Building

    return (
        issubclass(building_type, Building)
        and building_type.__getattribute__ is object.__getattribute__
        and not hasattr(building_type, '__getattr__')
    )


@lru_cache(maxsize=256)
def _has_feedback_class_attrs(owner_type: type) -> bool:
    if (
        owner_type.__getattribute__ is not object.__getattribute__
        or owner_type.__setattr__ is not object.__setattr__
        or hasattr(owner_type, '__getattr__')
    ):
        return True
    for cls in owner_type.__mro__:
        for attr_name in cls.__dict__:
            if attr_name.startswith('action_feedback_'):
                return True
    return False


def _is_headroom_exhausted(value) -> bool:
    if value is None:
        return False
    if type(value) is float:
        return isfinite(value) and value <= 1.0e-6
    try:
        scalar = float(value)
    except (TypeError, ValueError):
        return False
    return isfinite(scalar) and scalar <= 1.0e-6


class BuildingOpsService:
    """Internal observation/action operations for `Building`."""

    def __init__(self, building: "Building"):
        self.building = building

    def observations(
        self,
        include_all: bool = None,
        normalize: bool = None,
        periodic_normalization: bool = None,
        check_limits: bool = None,
        observation_names: Optional[Iterable[str]] = None,
    ) -> Mapping[str, float]:
        """Observations at current time step."""

        building = self.building

        normalize = False if normalize is None else normalize
        periodic_normalization = False if periodic_normalization is None else periodic_normalization
        include_all = False if include_all is None else include_all
        check_limits = False if check_limits is None else check_limits

        if observation_names is not None:
            valid_observations = list(observation_names)
            valid_observation_set = set(valid_observations)
            data = self.get_observations_data(include_all=include_all, observation_names=valid_observation_set)
        elif include_all:
            data = self.get_observations_data(include_all=include_all)
            valid_observations = list(set(data.keys()) | set(building.active_observations))
            valid_observation_set = set(valid_observations)
        else:
            valid_observations = self.flat_observation_order()
            valid_observation_set = set(valid_observations)
            data = self.get_observations_data(include_all=include_all, observation_names=valid_observation_set)

        observations = {k: data[k] for k in valid_observations if k in data}

        observations = self.update_ev_charger_observations(
            observations,
            valid_observation_set,
            building.electric_vehicle_chargers,
            include_all=include_all,
        )

        observations = self.update_deferrable_appliance_observations(
            observations,
            valid_observation_set,
            building.deferrable_appliances,
            include_all=include_all,
        )

        observations = self.update_escalator_observations(
            observations,
            valid_observation_set,
            building.escalators,
            include_all=include_all,
        )

        if not valid_observation_set.issuperset(observations):
            unknown_observations = set(observations.keys()).difference(valid_observation_set)
            assert len(unknown_observations) == 0, f'Unknown observations: {unknown_observations}'

        if observation_names is None and not include_all and list(observations.keys()) != valid_observations:
            # Keep the order that the observation space follows (`flat_observation_order`).
            observations = {k: observations[k] for k in valid_observations if k in observations}

        if check_limits:
            non_periodic_low_limit, non_periodic_high_limit = building.non_periodic_normalized_observation_space_limits
            for key in building.active_observations:
                value = observations[key]
                lower = non_periodic_low_limit[key]
                upper = non_periodic_high_limit[key]
                if not lower <= value <= upper:
                    report = {
                        'Building': building.name,
                        'episode': building.episode_tracker.episode,
                        'time_step': f'{building.time_step + 1}/{building.episode_tracker.episode_time_steps}',
                        'observation': key,
                        'value': value,
                        'lower': lower,
                        'upper': upper,
                    }
                    LOGGER.debug(f'Observation outside space limit: {report}')

        return self.transform_observations(observations, normalize=normalize, periodic_normalization=periodic_normalization)

    @staticmethod
    def ev_charger_observation_names(charger_id: str) -> Tuple[str, ...]:
        """Flat observation names of one charger, in the order they are written."""

        return _ev_charger_observation_names(charger_id)

    def flat_observation_order(self) -> List[str]:
        """Order of the active observations in the flat observation vector.

        Building-level observations come first, in `active_observations` order. The per-device
        observations of EV chargers, deferrable appliances and escalators follow, grouped by device
        in device order. The observation space, `observation_names` and the observation values all
        follow this order.
        """

        building = self.building
        active = building.active_observations
        active_set = set(active)
        device_keys = []

        for charger in building.electric_vehicle_chargers or []:
            device_keys.extend(k for k in self.ev_charger_observation_names(charger.charger_id) if k in active_set)

        prefixes = [f'deferrable_appliance_{a.name}_' for a in building.deferrable_appliances or []]
        prefixes += [f'escalator_{e.name}_' for e in getattr(building, 'escalators', None) or []]

        for prefix in prefixes:
            device_keys.extend(k for k in active if k.startswith(prefix) and k not in device_keys)

        if len(device_keys) == 0:
            return list(active)

        device_set = set(device_keys)

        return [k for k in active if k not in device_set] + device_keys

    def transform_observations(
        self,
        observations: Mapping[str, float],
        normalize: bool = False,
        periodic_normalization: bool = False,
    ) -> Mapping[str, float]:
        """Apply periodic encoding and min-max normalization to raw observations, preserving their order."""

        if not (normalize or periodic_normalization):
            return observations

        building = self.building
        observations = dict(observations)

        if periodic_normalization:
            periodic_observations = building.get_periodic_observation_metadata()
            observations_copy = {k: v for k, v in observations.items()}
            observations = {}
            periodic_normalizer = PeriodicNormalization(x_max=0)

            for key, value in observations_copy.items():
                if key in periodic_observations:
                    periodic_normalizer.x_max = building.periodic_cycle_length(periodic_observations[key])
                    encoded_value = building.periodic_observation_value(key, value)
                    sin_x, cos_x = encoded_value * periodic_normalizer
                    observations[f'{key}_cos'] = cos_x
                    observations[f'{key}_sin'] = sin_x
                else:
                    observations[key] = value

        if normalize:
            # Without periodic encoding the keys are the raw names (e.g. `month`, not `month_cos`).
            low_limit, high_limit = (
                building.periodic_normalized_observation_space_limits if periodic_normalization
                else building.non_periodic_normalized_observation_space_limits
            )
            normalizer = Normalize(0.0, 1.0)

            for key, value in observations.items():
                normalizer.x_min = low_limit[key]
                normalizer.x_max = high_limit[key]
                observations[key] = value * normalizer

        return observations

    def update_ev_charger_observations(self, observations, valid_observations, ev_chargers, include_all: bool = False):
        """Update observations for each electric vehicle charger."""

        for charger in ev_chargers:
            charger_id = charger.charger_id
            sim = charger.charger_simulation
            t, endogenous_t = self._observation_time_steps(include_all)

            charger_keys = self.ev_charger_observation_names(charger_id)
            (
                connected_state_key,
                departure_key,
                req_soc_key,
                soc_key,
                capacity_key,
                incoming_state_key,
                arrival_key,
                soc_arrival_key,
            ) = charger_keys

            if not any(key in valid_observations for key in charger_keys):
                continue

            state = sim.electric_vehicle_charger_state[t] if t < len(sim.electric_vehicle_charger_state) else np.nan

            if charger.connected_electric_vehicle and state == 1:
                if connected_state_key in valid_observations:
                    observations[connected_state_key] = 1
                if departure_key in valid_observations:
                    observations[departure_key] = int(sim.electric_vehicle_departure_time[t])
                if req_soc_key in valid_observations:
                    observations[req_soc_key] = float(sim.electric_vehicle_required_soc_departure[t])
                if soc_key in valid_observations:
                    ev = charger.connected_electric_vehicle
                    observations[soc_key] = self._current_storage_soc(
                        ev.battery, ev.observation_soc_index(endogenous_t)
                    )
                if capacity_key in valid_observations:
                    observations[capacity_key] = float(charger.connected_electric_vehicle.battery.capacity)
            else:
                if connected_state_key in valid_observations:
                    observations[connected_state_key] = 0
                if departure_key in valid_observations:
                    observations[departure_key] = -1
                if req_soc_key in valid_observations:
                    observations[req_soc_key] = -1.0
                if soc_key in valid_observations:
                    observations[soc_key] = -1.0
                if capacity_key in valid_observations:
                    observations[capacity_key] = -1.0

            if charger.incoming_electric_vehicle and state == 2:
                if incoming_state_key in valid_observations:
                    observations[incoming_state_key] = 1
                if arrival_key in valid_observations:
                    observations[arrival_key] = int(sim.electric_vehicle_estimated_arrival_time[t])
                if soc_arrival_key in valid_observations:
                    observations[soc_arrival_key] = float(sim.electric_vehicle_estimated_soc_arrival[t])
            else:
                if incoming_state_key in valid_observations:
                    observations[incoming_state_key] = 0
                if arrival_key in valid_observations:
                    observations[arrival_key] = -1
                if soc_arrival_key in valid_observations:
                    observations[soc_arrival_key] = -1.0

        return observations

    def update_deferrable_appliance_observations(
        self,
        observations,
        valid_observations,
        deferrable_appliances,
        include_all: bool = False,
    ):
        """Update flat observations for each deferrable appliance."""

        for appliance in deferrable_appliances or []:
            prefix = f'deferrable_appliance_{appliance.name}_'
            if not any(key.startswith(prefix) for key in valid_observations):
                continue

            appliance_observations = dict(self.deferrable_appliance_observations(appliance, include_all=include_all))
            extra_keys = (
                f'{prefix}hours_until_earliest_start',
                f'{prefix}start_window_width_hours',
                f'{prefix}start_power_kw',
                f'{prefix}must_start_now',
            )
            if any(k in valid_observations for k in extra_keys):
                step_hours = self._step_hours()
                terminal_t = None if include_all else getattr(self.building, '_terminal_observation_time_step', None)
                local_t = int(terminal_t) if terminal_t is not None else int(getattr(appliance, 'time_step', self.building.time_step))
                global_for_fn = getattr(appliance, '_global_time_step_for', None)
                current_step = int(global_for_fn(local_t)) if callable(global_for_fn) else local_t
                earliest = self._safe_scalar(appliance_observations.get('earliest_start_time_step', -1.0), -1.0)
                latest = self._safe_scalar(appliance_observations.get('latest_start_time_step', -1.0), -1.0)
                pending = self._safe_scalar(appliance_observations.get('pending', 0.0), 0.0) > 0.0
                try:
                    start_energy = self._safe_scalar(appliance.preview_start_energy_kwh(1.0), 0.0)
                except Exception:
                    start_energy = 0.0
                appliance_observations.setdefault(
                    'hours_until_earliest_start',
                    max(earliest - current_step, 0.0) * step_hours if pending and earliest >= 0.0 else -1.0,
                )
                appliance_observations.setdefault(
                    'start_window_width_hours',
                    max(latest - earliest, 0.0) * step_hours if pending and earliest >= 0.0 and latest >= 0.0 else 0.0,
                )
                appliance_observations.setdefault('start_power_kw', start_energy / step_hours)
                appliance_observations.setdefault(
                    'must_start_now',
                    1.0 if pending and latest >= 0.0 and latest <= float(current_step) else 0.0,
                )
            for name, value in appliance_observations.items():
                key = f'deferrable_appliance_{appliance.name}_{name}'
                if key in valid_observations:
                    observations[key] = value

        return observations

    def deferrable_appliance_observations(self, appliance, include_all: bool = False) -> Mapping[str, float]:
        """Return deferrable observations with causal start readiness."""

        terminal_t = None if include_all else getattr(self.building, '_terminal_observation_time_step', None)
        if terminal_t is not None:
            try:
                observations = dict(appliance.observations(time_step=int(terminal_t)))
            except TypeError:
                observations = dict(appliance.observations())
        else:
            observations = dict(appliance.observations())
        if self._safe_scalar(observations.get('can_start', 0.0), 0.0) <= 0.0:
            return observations

        profile = self._deferrable_start_profile_kwh(appliance, 1.0)
        if profile.size <= 0 or not self._deferrable_observation_start_feasible(profile):
            observations['can_start'] = 0.0

        return observations

    def update_washing_machine_observations(
        self,
        observations,
        valid_observations,
        washing_machines,
        include_all: bool = False,
    ):
        """Backward-compatible wrapper for old washing-machine integrations."""

        return self.update_deferrable_appliance_observations(
            observations, valid_observations, washing_machines, include_all=include_all
        )

    def update_escalator_observations(
        self,
        observations,
        valid_observations,
        escalators,
        include_all: bool = False,
    ):
        """Update flat observations for each aggregate escalator."""

        terminal_t = None if include_all else getattr(self.building, '_terminal_observation_time_step', None)
        for escalator in escalators or []:
            prefix = f'escalator_{escalator.name}_'
            if not any(key.startswith(prefix) for key in valid_observations):
                continue
            if terminal_t is not None:
                try:
                    escalator_obs = escalator.observations(time_step=int(terminal_t))
                except TypeError:
                    escalator_obs = escalator.observations()
            else:
                escalator_obs = escalator.observations()
            for name, value in escalator_obs.items():
                key = f'{prefix}{name}'
                if key in valid_observations:
                    observations[key] = value

        return observations

    def get_observations_data(
        self,
        include_all: bool = False,
        observation_names: Optional[Iterable[str]] = None,
    ) -> Mapping[str, Union[float, int]]:
        """Build base observation dictionary without normalization."""

        building = self.building
        if observation_names is None:
            requested: Optional[Set[str]] = None
        elif isinstance(observation_names, (set, frozenset)):
            requested = observation_names
        else:
            requested = set(observation_names)

        electric_vehicle_chargers_dict = {}
        deferrable_appliances_dict = {}
        t, endogenous_t = self._observation_time_steps(include_all)

        if requested is None or 'electric_vehicles_chargers_dict' in requested:
            for charger in building.electric_vehicle_chargers or []:
                charger_id = charger.charger_id
                connected_car = charger.connected_electric_vehicle

                if connected_car is not None:
                    last_charged_kwh = 0.0
                    if 0 <= endogenous_t < len(charger.past_charging_action_values_kwh):
                        last_charged_kwh = float(charger.past_charging_action_values_kwh[endogenous_t])

                    battery_soc = self._current_storage_soc(
                        connected_car.battery, connected_car.observation_soc_index(endogenous_t)
                    )
                    boundary_soc = getattr(charger, '_topology_connection_soc', {})
                    if endogenous_t in boundary_soc:
                        previous_battery_soc = boundary_soc[endogenous_t]
                    else:
                        previous_battery_soc = connected_car.battery.initial_soc if endogenous_t == 0 else connected_car.battery.soc[endogenous_t - 1]

                    required_soc = charger.charger_simulation.electric_vehicle_required_soc_departure[t]
                    departure_steps = charger.charger_simulation.electric_vehicle_departure_time[t]
                    step_hours = building.seconds_per_time_step / 3600.0
                    zero_based = self._is_charger_ev_departure_zero_based(charger)
                    if departure_steps >= 0:
                        if include_all:
                            # Reward observations run post-step (after step t has executed).
                            # 0-based countdowns already equal remaining steps after step t (0 on departure);
                            # 1-based countdowns include step t itself, so subtract 1.0 post-step.
                            usable_steps = float(departure_steps) if zero_based else max(float(departure_steps) - 1.0, 0.0)
                        else:
                            usable_steps = float(departure_steps) + (
                                1.0 if (zero_based or departure_steps == 0) else 0.0
                            )
                        hours_until_departure = usable_steps * step_hours
                    else:
                        hours_until_departure = -1.0

                    battery_capacity = connected_car.battery.capacity
                    min_capacity = (1 - connected_car.battery.depth_of_discharge) * battery_capacity
                    degraded_battery_capacity = float(
                        getattr(connected_car.battery, 'degraded_capacity', battery_capacity)
                    )
                    step_loss_fraction = float(getattr(connected_car.battery, 'step_loss_fraction', 0.0))
                    energy_init_dc_kwh = (
                        float(previous_battery_soc) * float(battery_capacity) * max(0.0, 1.0 - step_loss_fraction)
                    )
                    step_hours_safe = max(step_hours, 1.0e-12)
                    ev_bat = connected_car.battery
                    has_asym_eff = hasattr(ev_bat, 'charging_efficiency') and hasattr(ev_bat, 'discharging_efficiency')
                    if last_charged_kwh > 0.0:
                        norm_p = min(
                            (last_charged_kwh / step_hours_safe) / max(float(charger.max_charging_power), 1.0e-6),
                            1.0,
                        )
                        ch_eff = float(charger.get_efficiency(norm_p, True))
                        bat_in_kwh = last_charged_kwh * ch_eff
                        if has_asym_eff:
                            one_way_eff = float(ev_bat.charging_efficiency)
                        else:
                            one_way_eff = sqrt(max(float(ev_bat.get_current_efficiency(bat_in_kwh / step_hours_safe)), 0.0))
                        last_charged_dc_kwh = bat_in_kwh * one_way_eff
                    elif last_charged_kwh < 0.0:
                        norm_p = min(
                            (abs(last_charged_kwh) / step_hours_safe)
                            / max(float(charger.max_discharging_power), 1.0e-6),
                            1.0,
                        )
                        ch_eff = max(float(charger.get_efficiency(norm_p, False)), 1.0e-6)
                        bat_out_kwh = last_charged_kwh / ch_eff
                        if has_asym_eff:
                            one_way_eff = max(float(ev_bat.discharging_efficiency), 1.0e-6)
                        else:
                            one_way_eff = max(
                                sqrt(max(float(ev_bat.get_current_efficiency(abs(bat_out_kwh) / step_hours_safe)), 0.0)),
                                1.0e-6,
                            )
                        last_charged_dc_kwh = bat_out_kwh / one_way_eff
                    else:
                        last_charged_dc_kwh = 0.0
                    charger_elec_kwh = (
                        float(charger.electricity_consumption[endogenous_t])
                        if 0 <= endogenous_t < len(charger.electricity_consumption)
                        else 0.0
                    )

                    electric_vehicle_chargers_dict[charger_id] = {
                        'connected': True,
                        'last_charged_kwh': last_charged_kwh,
                        'last_charged_dc_kwh': last_charged_dc_kwh,
                        'energy_init_dc_kwh': energy_init_dc_kwh,
                        'charger_electricity_consumption_kwh': charger_elec_kwh,
                        'previous_battery_soc': previous_battery_soc,
                        'battery_soc': battery_soc,
                        'battery_capacity': battery_capacity,
                        'degraded_battery_capacity': degraded_battery_capacity,
                        'min_capacity': min_capacity,
                        'required_soc': required_soc,
                        'hours_until_departure': hours_until_departure,
                        'max_charging_power': charger.max_charging_power,
                        'max_discharging_power': charger.max_discharging_power,
                    }

                else:
                    last_charged_kwh = 0.0
                    if 0 <= endogenous_t < len(charger.past_charging_action_values_kwh):
                        last_charged_kwh = float(charger.past_charging_action_values_kwh[endogenous_t])
                    charger_elec_kwh = (
                        float(charger.electricity_consumption[endogenous_t])
                        if 0 <= endogenous_t < len(charger.electricity_consumption)
                        else 0.0
                    )

                    electric_vehicle_chargers_dict[charger_id] = {
                        'connected': False,
                        'last_charged_kwh': last_charged_kwh,
                        'charger_electricity_consumption_kwh': charger_elec_kwh,
                        'previous_battery_soc': None,
                        'battery_soc': None,
                        'battery_capacity': None,
                        'min_capacity': None,
                        'required_soc': None,
                        'hours_until_departure': None,
                        'max_charging_power': charger.max_charging_power,
                        'max_discharging_power': charger.max_discharging_power,
                    }

        if requested is None or 'deferrable_appliances_dict' in requested or 'washing_machines_dict' in requested:
            for appliance in building.deferrable_appliances or []:
                deferrable_appliances_dict[appliance.name] = dict(
                    self.deferrable_appliance_observations(appliance, include_all=include_all)
                )

        observations = {}
        settled = include_all or endogenous_t < t
        if building.__dict__.get('_observation_source_cache_stale'):
            # A copied building rebuilds the views of its own series (Building.__getstate__).
            building._refresh_observation_source_cache()

        decision_sources = building._decision_observation_sources
        realized_sources = building._realized_observation_sources
        if requested is None:
            for key, series in decision_sources:
                if t < len(series):
                    observations[key] = series[t]
            if settled:
                for key, series in realized_sources:
                    if endogenous_t < len(series):
                        observations[key] = series[endogenous_t]
            else:
                for key, _ in realized_sources:
                    observations[key] = 0.0
        else:
            for key, series in decision_sources:
                if key in requested and t < len(series):
                    observations[key] = series[t]
            if settled:
                for key, series in realized_sources:
                    if key in requested and endogenous_t < len(series):
                        observations[key] = series[endogenous_t]
            else:
                for key, _ in realized_sources:
                    if key in requested:
                        observations[key] = 0.0

        # Realized interval measurements settle after the prior step; at t = 0 emit 0.0.
        if requested is None or 'solar_generation' in requested:
            observations['solar_generation'] = abs(building._Building__solar_generation[endogenous_t]) if settled else 0.0
        if requested is None or 'cooling_storage_soc' in requested:
            observations['cooling_storage_soc'] = self._current_storage_soc(building.cooling_storage, endogenous_t)
        if requested is None or 'heating_storage_soc' in requested:
            observations['heating_storage_soc'] = self._current_storage_soc(building.heating_storage, endogenous_t)
        if requested is None or 'dhw_storage_soc' in requested:
            observations['dhw_storage_soc'] = self._current_storage_soc(building.dhw_storage, endogenous_t)
        if requested is None or 'electrical_storage_soc' in requested:
            observations['electrical_storage_soc'] = self._current_storage_soc(building.electrical_storage, endogenous_t)
        if requested is None or 'cooling_demand' in requested:
            observations['cooling_demand'] = (
                building.energy_from_cooling_device[endogenous_t] + numpy1_scalar(
                    self._storage_discharge_dataset_energy(building.cooling_storage, endogenous_t)
                )
            ) if settled else 0.0
        if requested is None or 'heating_demand' in requested:
            observations['heating_demand'] = (
                building.energy_from_heating_device[endogenous_t] + numpy1_scalar(
                    self._storage_discharge_dataset_energy(building.heating_storage, endogenous_t)
                )
            ) if settled else 0.0
        if requested is None or 'dhw_demand' in requested:
            observations['dhw_demand'] = (
                building.energy_from_dhw_device[endogenous_t] + numpy1_scalar(
                    self._storage_discharge_dataset_energy(building.dhw_storage, endogenous_t)
                )
            ) if settled else 0.0
        if requested is None or 'net_electricity_consumption' in requested:
            observations['net_electricity_consumption'] = building.net_electricity_consumption[endogenous_t] if settled else 0.0
        if requested is None or 'cooling_electricity_consumption' in requested:
            observations['cooling_electricity_consumption'] = building.cooling_device.electricity_consumption_at(endogenous_t) if settled else 0.0
        if requested is None or 'heating_electricity_consumption' in requested:
            observations['heating_electricity_consumption'] = building.heating_device.electricity_consumption_at(endogenous_t) if settled else 0.0
        if requested is None or 'dhw_electricity_consumption' in requested:
            observations['dhw_electricity_consumption'] = building.dhw_device.electricity_consumption_at(endogenous_t) if settled else 0.0
        if requested is None or 'cooling_storage_electricity_consumption' in requested:
            observations['cooling_storage_electricity_consumption'] = building.storage_electricity_consumption_at('cooling', endogenous_t) if settled else 0.0
        if requested is None or 'heating_storage_electricity_consumption' in requested:
            observations['heating_storage_electricity_consumption'] = building.storage_electricity_consumption_at('heating', endogenous_t) if settled else 0.0
        if requested is None or 'dhw_storage_electricity_consumption' in requested:
            observations['dhw_storage_electricity_consumption'] = building.storage_electricity_consumption_at('dhw', endogenous_t) if settled else 0.0
        if requested is None or 'electrical_storage_electricity_consumption' in requested:
            observations['electrical_storage_electricity_consumption'] = building.storage_electricity_consumption_at('electrical', endogenous_t) if settled else 0.0
        if requested is None or 'deferrable_appliance_electricity_consumption' in requested:
            observations['deferrable_appliance_electricity_consumption'] = building.deferrable_appliances_electricity_consumption[endogenous_t] if settled else 0.0
        if requested is None or 'washing_machine_electricity_consumption' in requested:
            observations['washing_machine_electricity_consumption'] = building.deferrable_appliances_electricity_consumption[endogenous_t] if settled else 0.0
        if requested is None or 'cooling_device_efficiency' in requested:
            observations['cooling_device_efficiency'] = (
                building.cooling_device.get_cop(building.weather.outdoor_dry_bulb_temperature[endogenous_t], heating=False)
                if settled else 0.0
            )
        if requested is None or 'heating_device_efficiency' in requested:
            if isinstance(building.heating_device, HeatPump):
                observations['heating_device_efficiency'] = (
                    building.heating_device.get_cop(building.weather.outdoor_dry_bulb_temperature[endogenous_t], heating=True)
                    if settled else 0.0
                )
            else:
                observations['heating_device_efficiency'] = building.heating_device.efficiency
        if requested is None or 'dhw_device_efficiency' in requested:
            if isinstance(building.dhw_device, HeatPump):
                observations['dhw_device_efficiency'] = (
                    building.dhw_device.get_cop(building.weather.outdoor_dry_bulb_temperature[endogenous_t], heating=True)
                    if settled else 0.0
                )
            else:
                observations['dhw_device_efficiency'] = building.dhw_device.efficiency
        if requested is None or 'indoor_dry_bulb_temperature_cooling_set_point' in requested:
            observations['indoor_dry_bulb_temperature_cooling_set_point'] = building.energy_simulation.indoor_dry_bulb_temperature_cooling_set_point[t]
        if requested is None or 'indoor_dry_bulb_temperature_heating_set_point' in requested:
            observations['indoor_dry_bulb_temperature_heating_set_point'] = building.energy_simulation.indoor_dry_bulb_temperature_heating_set_point[t]
        if requested is None or 'indoor_dry_bulb_temperature_cooling_delta' in requested:
            observations['indoor_dry_bulb_temperature_cooling_delta'] = building.energy_simulation.indoor_dry_bulb_temperature[t] - building.energy_simulation.indoor_dry_bulb_temperature_cooling_set_point[t]
        if requested is None or 'indoor_dry_bulb_temperature_heating_delta' in requested:
            observations['indoor_dry_bulb_temperature_heating_delta'] = building.energy_simulation.indoor_dry_bulb_temperature[t] - building.energy_simulation.indoor_dry_bulb_temperature_heating_set_point[t]
        if requested is None or 'comfort_band' in requested:
            observations['comfort_band'] = building.energy_simulation.comfort_band[t]
        if requested is None or 'occupant_count' in requested:
            observations['occupant_count'] = building.energy_simulation.occupant_count[t]
        if requested is None or 'power_outage' in requested:
            observations['power_outage'] = building._Building__power_outage_signal[t]
        if requested is None or 'power_outage_unserved_energy' in requested:
            # Agent observations read the last settled step; nothing has been served yet at the first step.
            observations['power_outage_unserved_energy'] = unserved_energy(building, endogenous_t) if settled else 0.0
        if getattr(building, '_expose_available_grid_power', False) and (requested is None or grid_availability.OBSERVATION_NAME in requested):
            # The terminal observation may follow the last row; it reports the last limit.
            last = len(building._available_grid_power.values) - 1
            observations[grid_availability.OBSERVATION_NAME] = grid_availability.import_limit_kw(
                building, min(max(int(t), 0), max(last, 0)))
        if requested is None or 'electric_vehicles_chargers_dict' in requested:
            observations['electric_vehicles_chargers_dict'] = electric_vehicle_chargers_dict
        if requested is None or 'deferrable_appliances_dict' in requested:
            observations['deferrable_appliances_dict'] = deferrable_appliances_dict
        if requested is None or 'washing_machines_dict' in requested:
            observations['washing_machines_dict'] = deferrable_appliances_dict

        from citylearn.market import MARKET_OBSERVATION_NAMES
        market_service = getattr(building, '_community_market_service', None)
        market_meta = getattr(building, 'observation_metadata', None) or {}
        if (
            (requested is not None and any(k in requested for k in MARKET_OBSERVATION_NAMES))
            or (
                requested is None
                and (
                    bool(getattr(market_service, 'uses_bids', False))
                    or any(k in market_meta for k in MARKET_OBSERVATION_NAMES)
                )
            )
        ):
            market_obs = (
                market_service.observation_values_for_building(building.name)
                if market_service is not None
                else {k: 0.0 for k in MARKET_OBSERVATION_NAMES}
            )
            if requested is None:
                observations.update(market_obs)
            else:
                for key, val in market_obs.items():
                    if key in requested:
                        observations[key] = val

        if (
            getattr(building, '_charging_constraints_enabled', False)
            and getattr(building, '_expose_charging_constraints', False)
            and isinstance(building._charging_constraints_state, dict)
        ):
            state = building._charging_constraints_state
            outage_fn = getattr(building, '_power_outage_at', None)
            outage = bool(outage_fn(t)) if callable(outage_fn) else bool(getattr(building, 'power_outage', False))
            if requested is None or 'charging_building_headroom_kw' in requested:
                available_grid = getattr(building, '_available_grid_power', None)
                if available_grid is not None:
                    last = len(available_grid.values) - 1
                    step_index = min(max(int(t), 0), max(last, 0))
                    import_limit = self._safe_scalar(grid_availability.import_limit_kw(building, step_index), nan)
                    if isfinite(import_limit):
                        if outage:
                            observations['charging_building_headroom_kw'] = 0.0
                        else:
                            settled_total_kw = self._safe_scalar(state.get('total_power_kw'), 0.0) if settled else 0.0
                            observations['charging_building_headroom_kw'] = float(import_limit - settled_total_kw)
                else:
                    headroom = state.get('building_headroom_kw')
                    if headroom is not None:
                        observations['charging_building_headroom_kw'] = (
                            0.0 if (outage and isfinite(self._safe_scalar(headroom, nan))) else headroom
                        )
            export_headroom = state.get('building_export_headroom_kw')
            if export_headroom is not None and (requested is None or 'charging_building_export_headroom_kw' in requested):
                observations['charging_building_export_headroom_kw'] = (
                    0.0 if (outage and isfinite(self._safe_scalar(export_headroom, nan))) else export_headroom
                )
            for phase_name, value in (state.get('phase_headroom_kw') or {}).items():
                key = f'charging_phase_{phase_name}_headroom_kw'
                if value is not None and (requested is None or key in requested):
                    observations[key] = 0.0 if (outage and isfinite(self._safe_scalar(value, nan))) else value
            for phase_name, value in (state.get('phase_export_headroom_kw') or {}).items():
                key = f'charging_phase_{phase_name}_export_headroom_kw'
                if value is not None and (requested is None or key in requested):
                    observations[key] = 0.0 if (outage and isfinite(self._safe_scalar(value, nan))) else value

        if getattr(building, '_charging_constraints_enabled', False):
            if getattr(building, '_expose_charging_violation', False) and (
                requested is None or 'charging_constraint_violation_kwh' in requested
            ):
                observations['charging_constraint_violation_kwh'] = building._charging_constraint_last_penalty_kwh
            if getattr(building, '_phase_encoding_observations', None):
                if requested is None:
                    observations.update(building._phase_encoding_observations)
                else:
                    for key, value in building._phase_encoding_observations.items():
                        if key in requested:
                            observations[key] = value

        return observations

    def _allocate_actions(
        self,
        action_cache: Mapping[str, object],
        electric_vehicle_storage_actions: Optional[dict],
        electrical_storage_action,
        deferrable_appliance_actions: Optional[Mapping[str, float]],
        requested_escalator_actions: Optional[dict],
        requested_electric_vehicle_storage_actions: Optional[dict],
        requested_electrical_storage_action,
    ):
        building = self.building
        if building._charging_constraints_enabled:
            electric_vehicle_storage_actions, electrical_storage_action = self.apply_charging_constraints_to_actions(
                electric_vehicle_storage_actions,
                electrical_storage_action,
                deferrable_appliance_actions,
                requested_escalator_actions,
            )
        else:
            building._charging_constraint_penalty_kwh = 0.0
            building._charging_constraint_last_penalty_kwh = 0.0

        if requested_electric_vehicle_storage_actions is not None:
            charger_by_id = action_cache['charger_by_id']
            limited_ev = electric_vehicle_storage_actions
            for charger_id, requested_action in requested_electric_vehicle_storage_actions.items():
                charger = charger_by_id.get(charger_id)
                if charger is None:
                    continue
                limited_action = limited_ev.get(charger_id, 0.0) if limited_ev else 0.0
                self._record_charger_action_feedback(charger, requested_action, limited_action)

        if requested_electrical_storage_action is not None:
            self._record_storage_action_feedback(requested_electrical_storage_action, electrical_storage_action)

        return electric_vehicle_storage_actions, electrical_storage_action

    def apply_actions(
        self,
        cooling_or_heating_device_action: float = None,
        cooling_device_action: float = None,
        heating_device_action: float = None,
        cooling_storage_action: float = None,
        heating_storage_action: float = None,
        dhw_storage_action: float = None,
        electrical_storage_action: float = None,
        deferrable_appliance_actions: dict = None,
        washing_machine_actions: dict = None,
        escalator_actions: dict = None,
        electric_vehicle_storage_actions: dict = None,
    ):
        """Update demand and charge/discharge storage devices."""

        building = self.building
        action_cache = self._get_apply_action_cache()
        active_action_set = action_cache['active_action_set']

        power_outage = bool(building.power_outage)
        ops_dict = self.__dict__
        standard_ops = (
            type(self) is BuildingOpsService
            and BuildingOpsService._suspend_running_deferrable_load is _BASE_OPS_SUSPEND_DEFERRABLE
            and BuildingOpsService._serve_suspended_deferrable_load is _BASE_OPS_SERVE_DEFERRABLE
            and BuildingOpsService._limit_outage_control_action is _BASE_OPS_LIMIT_OUTAGE
            and BuildingOpsService._outage_supply_order is _BASE_OPS_OUTAGE_ORDER
            and BuildingOpsService._deferrable_start_profile_kwh is _BASE_OPS_DEFERRABLE_PROFILE
            and '_suspend_running_deferrable_load' not in ops_dict
            and '_serve_suspended_deferrable_load' not in ops_dict
            and '_limit_outage_control_action' not in ops_dict
            and '_outage_supply_order' not in ops_dict
            and '_deferrable_start_profile_kwh' not in ops_dict
        )
        if power_outage or not standard_ops:
            self._apply_actions_general(
                action_cache,
                cooling_or_heating_device_action,
                cooling_device_action,
                heating_device_action,
                cooling_storage_action,
                heating_storage_action,
                dhw_storage_action,
                electrical_storage_action,
                deferrable_appliance_actions,
                washing_machine_actions,
                escalator_actions,
                electric_vehicle_storage_actions,
            )
            return

        self._outage_suspended_deferrable_kwh = 0.0
        self._outage_prospective_deferrable_kwh = 0.0

        if electric_vehicle_storage_actions is not None:
            requested_electric_vehicle_storage_actions = dict(electric_vehicle_storage_actions)
            electric_vehicle_storage_actions = (
                dict(requested_electric_vehicle_storage_actions)
                if building._charging_constraints_enabled and requested_electric_vehicle_storage_actions
                else requested_electric_vehicle_storage_actions
            )
        else:
            requested_electric_vehicle_storage_actions = None

        if action_cache['has_coh']:
            assert not (action_cache['has_cd'] or action_cache['has_hd']), \
                'cooling_device and heating_device actions must be set to False when cooling_or_heating_device is True.' \
                ' They will be implicitly set based on the polarity of cooling_or_heating_device.'
            cooling_device_action = abs(min(cooling_or_heating_device_action, 0.0))
            heating_device_action = abs(max(cooling_or_heating_device_action, 0.0))
        else:
            assert not (action_cache['has_cd'] and action_cache['has_hd']), \
                'cooling_device and heating_device actions cannot both be set to True to avoid both actions having' \
                ' values > 0.0 in the same time step. Use cooling_or_heating_device action instead to control' \
                ' both cooling_device and heating_device in a building.'
            if not action_cache['has_cd']:
                cooling_device_action = np.nan
            if not action_cache['has_hd']:
                heating_device_action = np.nan

        if not action_cache['has_cs']:
            cooling_storage_action = 0.0
        if not action_cache['has_hs']:
            heating_storage_action = 0.0
        if not action_cache['has_ds']:
            dhw_storage_action = 0.0
        if not action_cache['has_es']:
            electrical_storage_action = 0.0

        if deferrable_appliance_actions is None:
            deferrable_appliance_actions = washing_machine_actions
        requested_electrical_storage_action = electrical_storage_action
        requested_deferrable_appliance_actions = (
            None if deferrable_appliance_actions is None else dict(deferrable_appliance_actions)
        )
        requested_escalator_actions = None if escalator_actions is None else dict(escalator_actions)
        appliance_by_action = action_cache['deferrable_appliance_by_action']

        # Electrical-service headroom and deferrable start feasibility are evaluated after the thermal and
        # non-shiftable updates of the step, so settled base loads and prospective escalator power count
        # against the limit before EVs and the battery (#230, #505).
        electrical_service_enabled = bool(getattr(building, '_electrical_service_enabled', False))
        defer_allocation = building._charging_constraints_enabled and electrical_service_enabled
        defer_deferrable = electrical_service_enabled

        if not defer_deferrable:
            if deferrable_appliance_actions is not None:
                deferrable_appliance_actions = self._apply_deferrable_profile_constraints(
                    deferrable_appliance_actions,
                    appliance_by_action=appliance_by_action,
                )

        if not defer_allocation:
            electric_vehicle_storage_actions, electrical_storage_action = self._allocate_actions(
                action_cache,
                electric_vehicle_storage_actions,
                electrical_storage_action,
                deferrable_appliance_actions,
                requested_escalator_actions,
                requested_electric_vehicle_storage_actions,
                requested_electrical_storage_action,
            )

        if not defer_deferrable and requested_deferrable_appliance_actions is not None:
            for action_name, requested_action in requested_deferrable_appliance_actions.items():
                appliance = appliance_by_action.get(action_name)
                if appliance is None:
                    continue
                limited_action = deferrable_appliance_actions.get(action_name, 0.0) if deferrable_appliance_actions else 0.0
                self._record_deferrable_action_feedback(appliance, requested_action, limited_action)

        ev_items = None
        if electric_vehicle_storage_actions:
            charger_by_id = action_cache['charger_by_id']
            charger_key_by_id = action_cache['charger_key_by_id']
            ev_items = []
            for charger_id, action in electric_vehicle_storage_actions.items():
                action_key = charger_key_by_id.get(charger_id)
                if action_key is None:
                    action_key = f'electric_vehicle_storage_{charger_id}'
                if action_key not in active_action_set:
                    raise ValueError('This action should not be applied. Verify')
                charger = charger_by_id.get(charger_id)
                if charger is not None:
                    ev_items.append((charger_id, charger, action))

        if deferrable_appliance_actions:
            for action_name in deferrable_appliance_actions:
                action_key = action_name if type(action_name) is str else f'{action_name}'
                if action_key not in active_action_set:
                    raise ValueError('This action should not be applied. Verify')

        esc_items = None
        if requested_escalator_actions:
            escalator_by_action = action_cache['escalator_by_action']
            esc_items = []
            for action_name, action in requested_escalator_actions.items():
                action_key = action_name if type(action_name) is str else f'{action_name}'
                if action_key not in active_action_set:
                    raise ValueError('This action should not be applied. Verify')
                escalator = escalator_by_action.get(action_key)
                if escalator is not None:
                    esc_items.append((escalator, action))

        es_negative = electrical_storage_action < 0.0
        cs_negative = cooling_storage_action < 0.0
        hs_negative = heating_storage_action < 0.0
        ds_negative = dhw_storage_action < 0.0

        if not defer_allocation and es_negative:
            try:
                building.update_electrical_storage(electrical_storage_action)
                self._record_storage_post_apply_feedback()
            except NotImplementedError:
                pass

        b_type = type(building)
        b_dict = getattr(building, '__dict__', None)
        if b_dict is not None and _is_standard_building_dispatch(b_type):
            base_cool_upd, base_heat_upd = _BASE_DEMAND_UPDATERS or _base_demand_updaters()
            skip_cool_demand = (
                b_type.update_cooling_demand is base_cool_upd
                and 'update_cooling_demand' not in b_dict
            )
            skip_heat_demand = (
                b_type.update_heating_demand is base_heat_upd
                and 'update_heating_demand' not in b_dict
            )
        else:
            skip_cool_demand = False
            skip_heat_demand = False

        if not skip_cool_demand:
            try:
                building.update_cooling_demand(cooling_device_action)
            except NotImplementedError:
                pass

        if not skip_heat_demand:
            try:
                building.update_heating_demand(heating_device_action)
            except NotImplementedError:
                pass

        if cs_negative:
            try:
                building.update_cooling_storage(cooling_storage_action)
            except NotImplementedError:
                pass
            try:
                building.update_energy_from_cooling_device()
            except NotImplementedError:
                pass
        else:
            try:
                building.update_energy_from_cooling_device()
            except NotImplementedError:
                pass
            try:
                building.update_cooling_storage(cooling_storage_action)
            except NotImplementedError:
                pass

        if hs_negative:
            try:
                building.update_heating_storage(heating_storage_action)
            except NotImplementedError:
                pass
            try:
                building.update_energy_from_heating_device()
            except NotImplementedError:
                pass
        else:
            try:
                building.update_energy_from_heating_device()
            except NotImplementedError:
                pass
            try:
                building.update_heating_storage(heating_storage_action)
            except NotImplementedError:
                pass

        if ds_negative:
            try:
                building.update_dhw_storage(dhw_storage_action)
            except NotImplementedError:
                pass
            try:
                building.update_energy_from_dhw_device()
            except NotImplementedError:
                pass
        else:
            try:
                building.update_energy_from_dhw_device()
            except NotImplementedError:
                pass
            try:
                building.update_dhw_storage(dhw_storage_action)
            except NotImplementedError:
                pass

        try:
            building.update_non_shiftable_load()
        except NotImplementedError:
            pass

        if defer_deferrable:
            if deferrable_appliance_actions is not None:
                deferrable_appliance_actions = self._apply_deferrable_profile_constraints(
                    deferrable_appliance_actions,
                    appliance_by_action=appliance_by_action,
                    escalator_actions=requested_escalator_actions,
                )
            if requested_deferrable_appliance_actions is not None:
                for action_name, requested_action in requested_deferrable_appliance_actions.items():
                    appliance = appliance_by_action.get(action_name)
                    if appliance is None:
                        continue
                    limited_action = deferrable_appliance_actions.get(action_name, 0.0) if deferrable_appliance_actions else 0.0
                    if requested_escalator_actions:
                        self._record_deferrable_action_feedback(
                            appliance,
                            requested_action,
                            limited_action,
                            escalator_actions=requested_escalator_actions,
                        )
                    else:
                        self._record_deferrable_action_feedback(appliance, requested_action, limited_action)

        if defer_allocation:
            electric_vehicle_storage_actions, electrical_storage_action = self._allocate_actions(
                action_cache,
                electric_vehicle_storage_actions,
                electrical_storage_action,
                deferrable_appliance_actions,
                requested_escalator_actions,
                requested_electric_vehicle_storage_actions,
                requested_electrical_storage_action,
            )

        if defer_allocation or not es_negative:
            try:
                building.update_electrical_storage(electrical_storage_action)
                self._record_storage_post_apply_feedback()
            except NotImplementedError:
                pass

        if ev_items:
            updated_ev = electric_vehicle_storage_actions if defer_allocation else None
            for charger_id, charger, action in ev_items:
                if updated_ev is not None:
                    action = updated_ev.get(charger_id, action)
                func = charger.update_connected_electric_vehicle_soc
                try:
                    func(action)
                    if getattr(func, '__self__', None) is not None:
                        self._record_charger_post_apply_feedback(charger)
                except NotImplementedError:
                    pass

        if deferrable_appliance_actions:
            for action_name, action in deferrable_appliance_actions.items():
                action_key = action_name if type(action_name) is str else f'{action_name}'
                appliance = appliance_by_action.get(action_key)
                if appliance is None:
                    continue
                is_def_prefix = action_key.startswith('deferrable_appliance_')
                func = appliance.start_cycle
                try:
                    func(action)
                    if is_def_prefix and getattr(func, '__self__', None) is not None:
                        if requested_escalator_actions:
                            self._record_deferrable_post_apply_feedback(
                                appliance,
                                escalator_actions=requested_escalator_actions,
                            )
                        else:
                            self._record_deferrable_post_apply_feedback(appliance)
                except NotImplementedError:
                    pass

        if esc_items:
            for escalator, action in esc_items:
                try:
                    escalator.set_state(action)
                except NotImplementedError:
                    pass

        self._outage_suspended_deferrable_kwh = 0.0
        self._outage_prospective_deferrable_kwh = 0.0

    def _apply_actions_general(
        self,
        action_cache: Mapping[str, object],
        cooling_or_heating_device_action: float = None,
        cooling_device_action: float = None,
        heating_device_action: float = None,
        cooling_storage_action: float = None,
        heating_storage_action: float = None,
        dhw_storage_action: float = None,
        electrical_storage_action: float = None,
        deferrable_appliance_actions: dict = None,
        washing_machine_actions: dict = None,
        escalator_actions: dict = None,
        electric_vehicle_storage_actions: dict = None,
    ):
        """Full dispatch path used during power outages or when dispatch hooks are overridden."""

        building = self.building
        active_action_set = action_cache['active_action_set']
        self._outage_prospective_deferrable_kwh = 0.0
        self._outage_suspended_deferrable_kwh = 0.0

        if electric_vehicle_storage_actions is not None:
            electric_vehicle_storage_actions = dict(electric_vehicle_storage_actions)

        if 'cooling_or_heating_device' in active_action_set:
            assert 'cooling_device' not in active_action_set and 'heating_device' not in active_action_set, \
                'cooling_device and heating_device actions must be set to False when cooling_or_heating_device is True.' \
                ' They will be implicitly set based on the polarity of cooling_or_heating_device.'
            cooling_device_action = abs(min(cooling_or_heating_device_action, 0.0))
            heating_device_action = abs(max(cooling_or_heating_device_action, 0.0))

        else:
            assert not ('cooling_device' in active_action_set and 'heating_device' in active_action_set), \
                'cooling_device and heating_device actions cannot both be set to True to avoid both actions having' \
                ' values > 0.0 in the same time step. Use cooling_or_heating_device action instead to control' \
                ' both cooling_device and heating_device in a building.'
            cooling_device_action = np.nan if 'cooling_device' not in active_action_set else cooling_device_action
            heating_device_action = np.nan if 'heating_device' not in active_action_set else heating_device_action

        cooling_storage_action = 0.0 if 'cooling_storage' not in active_action_set else cooling_storage_action
        heating_storage_action = 0.0 if 'heating_storage' not in active_action_set else heating_storage_action
        dhw_storage_action = 0.0 if 'dhw_storage' not in active_action_set else dhw_storage_action
        electrical_storage_action = 0.0 if 'electrical_storage' not in active_action_set else electrical_storage_action

        if deferrable_appliance_actions is None:
            deferrable_appliance_actions = washing_machine_actions
        requested_electric_vehicle_storage_actions = (
            None if electric_vehicle_storage_actions is None else dict(electric_vehicle_storage_actions)
        )
        requested_electrical_storage_action = electrical_storage_action
        requested_deferrable_appliance_actions = (
            None if deferrable_appliance_actions is None else dict(deferrable_appliance_actions)
        )
        requested_escalator_actions = None if escalator_actions is None else dict(escalator_actions)
        appliance_by_action = action_cache['deferrable_appliance_by_action']
        limit_control_actions = bool(building.power_outage)
        electrical_service_enabled = bool(getattr(building, '_electrical_service_enabled', False))
        defer_allocation = building._charging_constraints_enabled and electrical_service_enabled and not limit_control_actions
        defer_deferrable = electrical_service_enabled and not limit_control_actions

        if not limit_control_actions and not defer_deferrable and deferrable_appliance_actions is not None:
            deferrable_appliance_actions = self._apply_deferrable_profile_constraints(
                deferrable_appliance_actions,
                appliance_by_action=appliance_by_action,
            )

        if not defer_allocation:
            electric_vehicle_storage_actions, electrical_storage_action = self._allocate_actions(
                action_cache,
                electric_vehicle_storage_actions,
                electrical_storage_action,
                deferrable_appliance_actions,
                requested_escalator_actions,
                requested_electric_vehicle_storage_actions,
                requested_electrical_storage_action,
            )

        if not defer_deferrable and requested_deferrable_appliance_actions is not None:
            for action_name, requested_action in requested_deferrable_appliance_actions.items():
                appliance = appliance_by_action.get(action_name)
                if appliance is None:
                    continue
                limited_action = (deferrable_appliance_actions or {}).get(action_name, 0.0)
                self._record_deferrable_action_feedback(appliance, requested_action, limited_action)

        actions = {
            'cooling_demand': (building.update_cooling_demand, (cooling_device_action,)),
            'heating_demand': (building.update_heating_demand, (heating_device_action,)),
            'cooling_device': (building.update_energy_from_cooling_device, ()),
            'cooling_storage': (building.update_cooling_storage, (cooling_storage_action,)),
            'heating_device': (building.update_energy_from_heating_device, ()),
            'heating_storage': (building.update_heating_storage, (heating_storage_action,)),
            'dhw_device': (building.update_energy_from_dhw_device, ()),
            'dhw_storage': (building.update_dhw_storage, (dhw_storage_action,)),
            'non_shiftable_load': (building.update_non_shiftable_load, ()),
            'electrical_storage': (building.update_electrical_storage, (electrical_storage_action,)),
        }

        priority_list = list(actions.keys())

        if electric_vehicle_storage_actions is not None:
            electric_vehicle_priority_list = []
            charger_by_id = action_cache['charger_by_id']
            for charger_id, action in electric_vehicle_storage_actions.items():
                action_key = f'electric_vehicle_storage_{charger_id}'
                if action_key not in active_action_set:
                    raise ValueError('This action should not be applied. Verify')
                charger = charger_by_id.get(charger_id)
                if charger is not None:
                    actions[action_key] = (charger.update_connected_electric_vehicle_soc, (action,))
                    electric_vehicle_priority_list.append(action_key)
            priority_list = priority_list + electric_vehicle_priority_list

        if deferrable_appliance_actions is not None:
            deferrable_appliance_priority_list = []
            for action_name, action in deferrable_appliance_actions.items():
                action_key = f'{action_name}'
                if action_key not in active_action_set:
                    raise ValueError('This action should not be applied. Verify')
                appliance = appliance_by_action.get(action_key)
                if appliance is not None:
                    actions[action_key] = (appliance.start_cycle, (action,))
                    deferrable_appliance_priority_list.append(action_key)
            priority_list = priority_list + deferrable_appliance_priority_list

        if requested_escalator_actions is not None:
            escalator_priority_list = []
            escalator_by_action = action_cache['escalator_by_action']
            for action_name, action in requested_escalator_actions.items():
                action_key = f'{action_name}'
                if action_key not in active_action_set:
                    raise ValueError('This action should not be applied. Verify')
                escalator = escalator_by_action.get(action_key)
                if escalator is not None:
                    actions[action_key] = (escalator.set_state, (action,))
                    escalator_priority_list.append(action_key)
            priority_list = priority_list + escalator_priority_list

        if electrical_storage_action < 0.0:
            key = 'electrical_storage'
            priority_list.remove(key)
            priority_list = [key] + priority_list

        for key in ('cooling', 'heating', 'dhw'):
            storage = f'{key}_storage'
            device = f'{key}_device'

            if actions[storage][1][0] < 0.0:
                storage_ix = priority_list.index(storage)
                device_ix = priority_list.index(device)
                priority_list[storage_ix] = device
                priority_list[device_ix] = storage

        if limit_control_actions:
            priority_list = self._outage_supply_order(priority_list, actions)

        custom_outage_limiter = (
            type(self)._limit_outage_control_action is not _BASE_OPS_LIMIT_OUTAGE
            or '_limit_outage_control_action' in self.__dict__
        )

        def run(key):
            func, args = actions[key]
            if args and (
                limit_control_actions
                or (custom_outage_limiter and (key.startswith('deferrable_appliance_') or key.startswith('escalator_')))
            ):
                original_args = args
                args = self._limit_outage_control_action(key, func, args)
                if args != original_args:
                    owner = getattr(func, '__self__', None)
                    if key.startswith('electric_vehicle_storage_') and owner is not None:
                        requested = self._safe_index(getattr(owner, 'action_feedback_requested_action_normalized', []), building.time_step, 0.0)
                        self._record_charger_action_feedback(owner, requested, args[0])
                        self._set_feedback_reason(owner, 'outage')
                    elif key.startswith('deferrable_appliance_') and owner is not None:
                        requested = self._safe_index(getattr(owner, 'action_feedback_last_start_requested', []), building.time_step, 0.0)
                        self._record_deferrable_action_feedback(owner, requested, args[0])
                        self._set_feedback_reason(owner, 'outage')

            try:
                if limit_control_actions and key.startswith('escalator_'):
                    owner = getattr(func, '__self__', None)
                    available = max(self._safe_scalar(building.downward_electrical_flexibility, 0.0), 0.0)
                    if isinstance(owner, Escalator) and type(owner).set_state is Escalator.set_state and 'set_state' not in owner.__dict__:
                        func(*args, available_energy_kwh=available, power_outage=True)
                    else:
                        func(*args)
                else:
                    func(*args)
                if key == 'electrical_storage':
                    self._record_storage_post_apply_feedback()
                elif key.startswith('electric_vehicle_storage_'):
                    owner = getattr(func, '__self__', None)
                    if owner is not None:
                        self._record_charger_post_apply_feedback(owner)
                elif key.startswith('deferrable_appliance_'):
                    owner = getattr(func, '__self__', None)
                    if owner is not None:
                        if not limit_control_actions and requested_escalator_actions:
                            self._record_deferrable_post_apply_feedback(
                                owner,
                                escalator_actions=requested_escalator_actions,
                            )
                        else:
                            self._record_deferrable_post_apply_feedback(owner)
            except NotImplementedError:
                pass

        try:
            suspended_deferrable_load = self._suspend_running_deferrable_load()
            if not defer_allocation and not defer_deferrable:
                backup_keys = set()
                if limit_control_actions:
                    if self._safe_scalar(electrical_storage_action, 0.0) < 0.0:
                        backup_keys.add('electrical_storage')
                    if building.outage_vehicle_to_building and electric_vehicle_storage_actions:
                        for charger_id, action in electric_vehicle_storage_actions.items():
                            if self._safe_scalar(action, 0.0) < 0.0:
                                backup_keys.add(f'electric_vehicle_storage_{charger_id}')

                prospective_computed = False
                served_suspended = False
                for key in priority_list:
                    if limit_control_actions and not prospective_computed and key in backup_keys:
                        prospective_computed = True
                        self._outage_prospective_deferrable_kwh = self._estimate_outage_prospective_deferrable_kwh(
                            deferrable_appliance_actions,
                            appliance_by_action,
                            electrical_storage_action,
                            electric_vehicle_storage_actions,
                            action_cache['charger_by_id'],
                        )
                    run(key)
                    if key == 'non_shiftable_load' and not served_suspended:
                        served_suspended = True
                        self._serve_suspended_deferrable_load(suspended_deferrable_load)
                        self._outage_prospective_deferrable_kwh = 0.0
                if not served_suspended:
                    self._serve_suspended_deferrable_load(suspended_deferrable_load)
                return

            for key in priority_list:
                if key in self._BASE_LOAD_ACTION_KEYS:
                    run(key)

            if defer_deferrable:
                if deferrable_appliance_actions is not None:
                    deferrable_appliance_actions = self._apply_deferrable_profile_constraints(
                        deferrable_appliance_actions,
                        appliance_by_action=appliance_by_action,
                        escalator_actions=requested_escalator_actions,
                    )
                    for action_name, action in deferrable_appliance_actions.items():
                        action_key = f'{action_name}'
                        if action_key in actions:
                            actions[action_key] = (actions[action_key][0], (action,))
                if requested_deferrable_appliance_actions is not None:
                    for action_name, requested_action in requested_deferrable_appliance_actions.items():
                        appliance = appliance_by_action.get(action_name)
                        if appliance is None:
                            continue
                        limited_action = (deferrable_appliance_actions or {}).get(action_name, 0.0)
                        if requested_escalator_actions:
                            self._record_deferrable_action_feedback(
                                appliance,
                                requested_action,
                                limited_action,
                                escalator_actions=requested_escalator_actions,
                            )
                        else:
                            self._record_deferrable_action_feedback(appliance, requested_action, limited_action)

            if defer_allocation:
                electric_vehicle_storage_actions, electrical_storage_action = self._allocate_actions(
                    action_cache,
                    electric_vehicle_storage_actions,
                    electrical_storage_action,
                    deferrable_appliance_actions,
                    requested_escalator_actions,
                    requested_electric_vehicle_storage_actions,
                    requested_electrical_storage_action,
                )
                if 'electrical_storage' in actions:
                    actions['electrical_storage'] = (actions['electrical_storage'][0], (electrical_storage_action,))
                for charger_id, action in (electric_vehicle_storage_actions or {}).items():
                    key = f'electric_vehicle_storage_{charger_id}'
                    if key in actions:
                        actions[key] = (actions[key][0], (action,))

            for key in priority_list:
                if key not in self._BASE_LOAD_ACTION_KEYS:
                    run(key)
            self._serve_suspended_deferrable_load(suspended_deferrable_load)
        finally:
            self._outage_suspended_deferrable_kwh = 0.0
            self._outage_prospective_deferrable_kwh = 0.0

    # Updates applied before allocating electrical-service headroom (#230).
    _BASE_LOAD_ACTION_KEYS = frozenset((
        'cooling_demand', 'heating_demand', 'cooling_device', 'cooling_storage', 'heating_device',
        'heating_storage', 'dhw_device', 'dhw_storage', 'non_shiftable_load',
    ))

    def _get_apply_action_cache(self) -> Mapping[str, object]:
        building = self.building
        cache = getattr(self, '_apply_action_cache', None)
        b_type = type(building)
        b_dict = getattr(building, '__dict__', None)
        if (
            cache is not None
            and b_dict is not None
            and _is_standard_building_actions(b_type)
            and 'active_actions' not in b_dict
            and 'action_metadata' not in b_dict
        ):
            action_metadata = b_dict.get('_Building__action_metadata')
            if type(action_metadata) is dict:
                cached_active = cache['active_action_set']
                same = True
                active_count = 0
                for k, v in action_metadata.items():
                    if v:
                        if k not in cached_active:
                            same = False
                            break
                        active_count += 1
                if same and active_count == len(cached_active):
                    chargers_raw = building.electric_vehicle_chargers
                    appliances_raw = building.deferrable_appliances
                    escalators_raw = building.escalators
                    if (
                        (chargers_raw is None or type(chargers_raw) is list or type(chargers_raw) is tuple)
                        and (appliances_raw is None or type(appliances_raw) is list or type(appliances_raw) is tuple)
                        and (escalators_raw is None or type(escalators_raw) is list or type(escalators_raw) is tuple)
                    ):
                        c_sig = cache['chargers_sig']
                        n_c = len(chargers_raw) if chargers_raw else 0
                        if n_c != len(c_sig):
                            same = False
                        elif n_c:
                            for i in range(n_c):
                                c = chargers_raw[i]
                                cid_id, cid_str = c_sig[i]
                                if id(c) != cid_id or c.charger_id != cid_str:
                                    same = False
                                    break
                        if same:
                            a_sig = cache['appliances_sig']
                            n_a = len(appliances_raw) if appliances_raw else 0
                            if n_a != len(a_sig):
                                same = False
                            elif n_a:
                                for i in range(n_a):
                                    a = appliances_raw[i]
                                    aid_id, aid_str = a_sig[i]
                                    if id(a) != aid_id or a.name != aid_str:
                                        same = False
                                        break
                        if same:
                            e_sig = cache['escalators_sig']
                            n_e = len(escalators_raw) if escalators_raw else 0
                            if n_e != len(e_sig):
                                same = False
                            elif n_e:
                                for i in range(n_e):
                                    e = escalators_raw[i]
                                    eid_id, eid_str = e_sig[i]
                                    if id(e) != eid_id or e.name != eid_str:
                                        same = False
                                        break
                        if same:
                            return cache

        active_actions = tuple(building.active_actions)
        chargers = tuple(building.electric_vehicle_chargers or ())
        appliances = tuple(building.deferrable_appliances or ())
        escalators = tuple(building.escalators or ())
        chargers_sig = tuple([(id(charger), charger.charger_id) for charger in chargers])
        appliances_sig = tuple([(id(appliance), appliance.name) for appliance in appliances])
        escalators_sig = tuple([(id(escalator), escalator.name) for escalator in escalators])
        signature = (active_actions, chargers_sig, appliances_sig, escalators_sig)

        if cache is not None and cache.get('signature') == signature:
            return cache

        appliance_by_action = {}
        for appliance in appliances:
            name = appliance.name
            appliance_by_action[name] = appliance
            appliance_by_action[f'deferrable_appliance_{name}'] = appliance

        escalator_by_action = {}
        for escalator in escalators:
            name = escalator.name
            escalator_by_action[name] = escalator
            escalator_by_action[f'escalator_{name}'] = escalator

        active_action_set = set(active_actions)
        cache = {
            'signature': signature,
            'chargers_sig': chargers_sig,
            'appliances_sig': appliances_sig,
            'escalators_sig': escalators_sig,
            'active_action_set': active_action_set,
            'charger_by_id': {charger.charger_id: charger for charger in chargers},
            'charger_key_by_id': {charger.charger_id: f'electric_vehicle_storage_{charger.charger_id}' for charger in chargers},
            'deferrable_appliance_by_action': appliance_by_action,
            'escalator_by_action': escalator_by_action,
            'has_coh': 'cooling_or_heating_device' in active_action_set,
            'has_cd': 'cooling_device' in active_action_set,
            'has_hd': 'heating_device' in active_action_set,
            'has_cs': 'cooling_storage' in active_action_set,
            'has_hs': 'heating_storage' in active_action_set,
            'has_ds': 'dhw_storage' in active_action_set,
            'has_es': 'electrical_storage' in active_action_set,
        }
        self._apply_action_cache = cache
        return cache

    def _safe_scalar(self, value, default: float = 0.0) -> float:
        if type(value) is float:
            return value if isfinite(value) else (default if type(default) is float else float(default))
        if value is None:
            return default if type(default) is float else float(default)

        try:
            scalar = float(value)
        except (TypeError, ValueError):
            return default if type(default) is float else float(default)

        if not isfinite(scalar):
            return default if type(default) is float else float(default)

        return scalar

    def _observation_time_steps(self, include_all: bool = False) -> Tuple[int, int]:
        """Rows read by an observation: exogenous `t` and endogenous (settled `t - 1`).

        `include_all` (reward/KPI) observations read the current transition at both. After the
        terminal transition the building stays on the last executed interval, but the agent-facing
        terminal observation is for the environment's new time step, like every other observation.
        """

        building = self.building
        t = int(building.time_step)

        if include_all:
            return t, t

        terminal_time_step = getattr(building, '_terminal_observation_time_step', None)
        t = t if terminal_time_step is None else int(terminal_time_step)

        return t, max(t - 1, 0)

    def _current_storage_soc(self, storage, endogenous_t: int):
        """Return post-standby storage SOC matching `storage.energy_init / storage.capacity`."""

        term_soc = getattr(storage, '_terminal_observation_soc', None)
        if term_soc is not None and getattr(self.building, '_terminal_observation_time_step', None) == term_soc[0]:
            return term_soc[1]
        soc_series = getattr(storage, 'soc', None)
        if soc_series is None or len(soc_series) == 0:
            return 0.0
        storage_t = getattr(storage, 'time_step', None)
        if storage_t is not None:
            idx = int(storage_t)
            initialized = getattr(storage, '_StorageDevice__soc_initialized', None)
            if initialized is not None and 0 < idx < len(initialized) and not initialized[idx]:
                idx -= 1
            if 0 <= idx < len(soc_series):
                return soc_series[idx]
        if 0 <= endogenous_t < len(soc_series):
            return soc_series[endogenous_t]
        return 0.0

    @staticmethod
    def _classify_charger_ev_departure_zero_based(sim) -> Optional[bool]:
        from citylearn.internal.mobility import is_external_schedule

        if sim is None:
            return None
        if is_external_schedule(sim):
            return False
        states = getattr(sim, '_electric_vehicle_charger_state', None)
        departures = getattr(sim, '_electric_vehicle_departure_time', None)
        if states is None or departures is None:
            states = getattr(sim, 'electric_vehicle_charger_state', ())
            departures = getattr(sim, 'electric_vehicle_departure_time', ())
        states_arr = np.asarray(states, dtype=float)
        dep_arr = np.asarray(departures, dtype=float)
        n = min(states_arr.size, dep_arr.size)
        if n <= 0:
            return None
        states_arr = states_arr[:n]
        dep_arr = dep_arr[:n]
        valid = (states_arr == 1.0) & np.isfinite(dep_arr) & (dep_arr >= 0.0)
        if not np.any(valid):
            return None
        if bool(np.any(dep_arr[valid] <= 1.0e-9)):
            return True
        if n >= 2:
            transitions = (
                (states_arr[:-1] == 1.0)
                & (states_arr[1:] != 1.0)
                & np.isfinite(dep_arr[:-1])
                & (dep_arr[:-1] >= 0.0)
            )
            if bool(np.any(transitions)):
                return False
        return None

    def _is_charger_ev_departure_zero_based(self, charger) -> bool:
        sim = getattr(charger, 'charger_simulation', None)
        cached = getattr(charger, '_ev_departure_zero_based_cache', None)
        sim_id = id(sim)
        if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == sim_id:
            classified = cached[1]
        else:
            classified = self._classify_charger_ev_departure_zero_based(sim)
            try:
                charger._ev_departure_zero_based_cache = (sim_id, classified)
            except Exception:
                pass
        if classified is not None:
            return bool(classified)
        env_flag = getattr(self.building, '_ev_departure_zero_based', None)
        if env_flag is not None:
            return bool(env_flag)
        return self._is_building_ev_departure_zero_based()

    def _is_building_ev_departure_zero_based(self) -> bool:
        """Detect whether any charger on this building uses 0-based EV departure countdowns."""

        for charger in self.building.electric_vehicle_chargers or []:
            sim = getattr(charger, 'charger_simulation', None)
            if sim is None:
                continue
            states = getattr(sim, '_electric_vehicle_charger_state', None)
            departures = getattr(sim, '_electric_vehicle_departure_time', None)
            if states is None or departures is None:
                states = getattr(sim, 'electric_vehicle_charger_state', ())
                departures = getattr(sim, 'electric_vehicle_departure_time', ())
            states_arr = np.asarray(states, dtype=float)
            dep_arr = np.asarray(departures, dtype=float)
            n = min(states_arr.size, dep_arr.size)
            if n <= 0:
                continue
            states_arr = states_arr[:n]
            dep_arr = dep_arr[:n]
            valid = (states_arr == 1.0) & np.isfinite(dep_arr) & (dep_arr >= 0.0)
            if bool(np.any(valid) and np.any(dep_arr[valid] <= 1.0e-9)):
                return True
        return False

    def _safe_index(self, values, idx: int, default: float = 0.0) -> float:
        try:
            return self._safe_scalar(values[idx], default)
        except Exception:
            return float(default)

    def _feedback_expected_length(self) -> int:
        tracker = getattr(self.building, 'episode_tracker', None)
        if tracker is None:
            return 0
        return int(getattr(tracker, 'episode_time_steps', 0) or 0)

    def _ensure_feedback_array_with(self, owner, name: str, expected: int, dtype: np.dtype):
        values = getattr(owner, name, None)
        if values is None or len(values) != expected or getattr(values, 'dtype', None) != dtype:
            values = np.zeros(expected, dtype=dtype)
            setattr(owner, name, values)

        return values

    def _ensure_feedback_array(self, owner, name: str):
        # Always resolve the live attribute: ``reset()`` replaces these arrays, so a
        # cached reference would keep writing into the previous episode's array.
        expected = self._feedback_expected_length()
        dtype = self._feedback_array_dtype(name)
        if name.startswith('action_feedback_') and not _has_feedback_class_attrs(type(owner)):
            owner_dict = getattr(owner, '__dict__', None)
            if owner_dict is not None:
                values = owner_dict.get(name)
                if type(values) is np.ndarray and len(values) == expected and values.dtype == dtype:
                    return values

        return self._ensure_feedback_array_with(owner, name, expected, dtype)

    @staticmethod
    @lru_cache(maxsize=None)
    def _feedback_array_dtype(name: str) -> np.dtype:
        if (
            'clip_reason_' in name
            or name.endswith('last_start_requested')
            or name.endswith('last_start_applied')
            or name.endswith('start_blocked')
        ):
            return _FEEDBACK_BOOL_DTYPE

        return _FEEDBACK_FLOAT_DTYPE

    def _set_feedback_value(self, owner, name: str, value: float):
        t = int(self.building.time_step)
        values = self._ensure_feedback_array(owner, name)
        if 0 <= t < len(values):
            values[t] = self._safe_scalar(value, 0.0)

    @staticmethod
    @lru_cache(maxsize=None)
    def _clip_reason_names(prefix: str) -> Tuple[str, ...]:
        return tuple(f'{prefix}clip_reason_{reason}' for reason in _CLIP_REASONS)

    def _clear_feedback_reasons(self, owner, prefix: str = 'action_feedback_'):
        t = int(self.building.time_step)
        expected = self._feedback_expected_length()
        in_bounds = 0 <= t < expected
        reason_names = (
            _DEFAULT_REASON_ATTRS if prefix == 'action_feedback_'
            else _STORAGE_REASON_ATTRS if prefix == _STORAGE_PREFIX
            else self._clip_reason_names(prefix)
        )
        owner_dict = (
            getattr(owner, '__dict__', None)
            if prefix.startswith('action_feedback_') and not _has_feedback_class_attrs(type(owner))
            else None
        )
        ndarray = np.ndarray
        bool_dtype = _FEEDBACK_BOOL_DTYPE

        if owner_dict is not None:
            for name in reason_names:
                values = owner_dict.get(name)
                if type(values) is not ndarray or len(values) != expected or values.dtype != bool_dtype:
                    values = self._ensure_feedback_array_with(owner, name, expected, bool_dtype)
                if in_bounds:
                    values[t] = False
            return

        for name in reason_names:
            values = self._ensure_feedback_array_with(owner, name, expected, bool_dtype)
            if in_bounds:
                values[t] = False

    def _set_feedback_reason(self, owner, reason: str, prefix: str = 'action_feedback_'):
        t = int(self.building.time_step)
        expected = self._feedback_expected_length()
        name = f'{prefix}clip_reason_{reason}'
        owner_dict = (
            getattr(owner, '__dict__', None)
            if prefix.startswith('action_feedback_') and not _has_feedback_class_attrs(type(owner))
            else None
        )
        if owner_dict is not None:
            values = owner_dict.get(name)
            if type(values) is not np.ndarray or len(values) != expected or values.dtype != _FEEDBACK_BOOL_DTYPE:
                values = self._ensure_feedback_array_with(owner, name, expected, _FEEDBACK_BOOL_DTYPE)
        else:
            values = self._ensure_feedback_array_with(owner, name, expected, _FEEDBACK_BOOL_DTYPE)
        if 0 <= t < len(values):
            values[t] = True

    def _read_feedback_float(self, owner, owner_dict: Optional[dict], name: str, t: int) -> float:
        if owner_dict is not None:
            arr = owner_dict.get(name)
            if (
                type(arr) is np.ndarray
                and arr.ndim == 1
                and arr.dtype == _FEEDBACK_FLOAT_DTYPE
                and 0 <= t < len(arr)
            ):
                val = float(arr[t])
                return val if isfinite(val) else 0.0
            return self._safe_index(() if arr is None else arr, t, 0.0)
        return self._safe_index(getattr(owner, name, ()), t, 0.0)

    def _electric_device_consumption_at(self, device, t: int) -> float:
        if type(t) is int and t >= 0 and isinstance(device, ElectricDevice):
            dev_type = type(device)
            if (
                dev_type.__getattribute__ is object.__getattribute__
                and not hasattr(dev_type, '__getattr__')
                and dev_type.electricity_consumption is ElectricDevice.electricity_consumption
                and dev_type.electricity_consumption_at is ElectricDevice.electricity_consumption_at
            ):
                dev_dict = getattr(device, '__dict__', None)
                if dev_dict is None or (
                    'electricity_consumption' not in dev_dict and 'electricity_consumption_at' not in dev_dict
                ):
                    try:
                        return self._safe_scalar(device.electricity_consumption_at(t), 0.0)
                    except Exception:
                        return 0.0
        return self._safe_index(device.electricity_consumption, t, 0.0)

    def _write_power_feedback(
        self,
        owner,
        value_attrs: Tuple[str, str, str, str],
        reason_attrs: Tuple[str, ...],
        requested_action: float,
        limited_action: float,
        requested_power: float,
        limited_power: float,
    ) -> Tuple[int, int, Optional[dict]]:
        t = int(self.building.time_step)
        expected = self._feedback_expected_length()
        in_bounds = 0 <= t < expected
        ndarray = np.ndarray
        float_dtype = _FEEDBACK_FLOAT_DTYPE
        bool_dtype = _FEEDBACK_BOOL_DTYPE
        owner_dict = None if _has_feedback_class_attrs(type(owner)) else getattr(owner, '__dict__', None)

        if owner_dict is not None:
            a0, a1, a2, a3 = value_attrs
            v0 = owner_dict.get(a0)
            if type(v0) is not ndarray or len(v0) != expected or v0.dtype != float_dtype:
                v0 = self._ensure_feedback_array_with(owner, a0, expected, float_dtype)
            v1 = owner_dict.get(a1)
            if type(v1) is not ndarray or len(v1) != expected or v1.dtype != float_dtype:
                v1 = self._ensure_feedback_array_with(owner, a1, expected, float_dtype)
            v2 = owner_dict.get(a2)
            if type(v2) is not ndarray or len(v2) != expected or v2.dtype != float_dtype:
                v2 = self._ensure_feedback_array_with(owner, a2, expected, float_dtype)
            v3 = owner_dict.get(a3)
            if type(v3) is not ndarray or len(v3) != expected or v3.dtype != float_dtype:
                v3 = self._ensure_feedback_array_with(owner, a3, expected, float_dtype)
            if in_bounds:
                v0[t] = requested_action
                v1[t] = limited_action
                v2[t] = requested_power
                v3[t] = limited_power
                for name in reason_attrs:
                    arr = owner_dict.get(name)
                    if type(arr) is not ndarray or len(arr) != expected or arr.dtype != bool_dtype:
                        arr = self._ensure_feedback_array_with(owner, name, expected, bool_dtype)
                    arr[t] = False
            else:
                for name in reason_attrs:
                    arr = owner_dict.get(name)
                    if type(arr) is not ndarray or len(arr) != expected or arr.dtype != bool_dtype:
                        self._ensure_feedback_array_with(owner, name, expected, bool_dtype)
            return t, expected, owner_dict

        for name, value in zip(value_attrs, (requested_action, limited_action, requested_power, limited_power)):
            arr = self._ensure_feedback_array_with(owner, name, expected, float_dtype)
            if in_bounds:
                arr[t] = value
        for name in reason_attrs:
            arr = self._ensure_feedback_array_with(owner, name, expected, bool_dtype)
            if in_bounds:
                arr[t] = False
        return t, expected, None

    def _connected_phase_names(self, phase_connection: Optional[str]) -> List[str]:
        """Phases that carry an asset's power: service phases from its connection, else its charging-constraint phase."""

        building = self.building
        if getattr(building, '_electrical_service_enabled', False):
            if getattr(building, '_electrical_service_mode', 'single_phase') != 'three_phase':
                return ['L1']
            if phase_connection in ('L1', 'L2', 'L3'):
                return [phase_connection]
            if phase_connection == 'all_phases':
                return ['L1', 'L2', 'L3']
            split_mode = str(getattr(building, '_electrical_service_default_split', 'balanced')).strip().lower()
            if split_mode == 'l1':
                return ['L1']
            if split_mode == 'l2':
                return ['L2']
            if split_mode == 'l3':
                return ['L3']
            return ['L1', 'L2', 'L3']

        return [] if phase_connection is None else [phase_connection]

    def _constraint_clip_reasons(
        self,
        requested_power_kw: float,
        limited_power_kw: float,
        phase_connection: Optional[str] = None,
    ) -> List[str]:
        """Name the exhausted limits in the clipped direction, on the asset's own phases only."""

        if abs(requested_power_kw - limited_power_kw) <= 1.0e-6:
            return []

        building = self.building
        if getattr(building, 'power_outage', False):
            return []
        state = getattr(building, '_charging_constraints_state', {}) or {}
        reasons: List[str] = []

        if requested_power_kw > limited_power_kw:
            if _is_headroom_exhausted(state.get('building_headroom_kw')):
                reasons.append('building_headroom')
            phase_headroom = state.get('phase_headroom_kw')
            if phase_headroom:
                for phase in self._connected_phase_names(phase_connection):
                    if _is_headroom_exhausted(phase_headroom.get(phase)):
                        reasons.append('phase_headroom')
                        break
        else:
            if _is_headroom_exhausted(state.get('building_export_headroom_kw')):
                reasons.append('export_headroom')
            else:
                phase_export_headroom = state.get('phase_export_headroom_kw')
                if phase_export_headroom:
                    for phase in self._connected_phase_names(phase_connection):
                        if _is_headroom_exhausted(phase_export_headroom.get(phase)):
                            reasons.append('export_headroom')
                            break

        if not reasons:
            reasons.append('power_limit')
        return reasons

    def _charger_raw_requested_power_kw(self, charger, action: float) -> float:
        """Return pre-deadband signed charger power in [kW] for a normalized action."""

        if action is None:
            return 0.0
        action_val = clip_scalar(self._safe_scalar(action, 0.0), -1.0, 1.0)
        if action_val == 0.0:
            return 0.0
        if (
            type(charger) is Charger
            or (
                'get_requested_power_kw' not in getattr(charger, '__dict__', {})
                and (hasattr(charger, 'max_charging_power') or hasattr(charger, 'max_discharging_power'))
            )
        ):
            if action_val > 0.0:
                max_p = max(self._safe_scalar(getattr(charger, 'max_charging_power', 0.0), 0.0), 0.0)
                return float(action_val * max_p)
            max_p = max(self._safe_scalar(getattr(charger, 'max_discharging_power', 0.0), 0.0), 0.0)
            return float(-abs(action_val) * max_p)
        return self._charger_requested_power_kw(charger, action_val)

    def _record_charger_action_feedback(self, charger, requested_action: float, limited_action: float):
        raw_requested = requested_action
        requested_action = clip_scalar(self._safe_scalar(requested_action, 0.0), -1.0, 1.0)
        limited_action = (
            requested_action if limited_action is raw_requested
            else clip_scalar(self._safe_scalar(limited_action, 0.0), -1.0, 1.0)
        )
        if (
            type(charger) is Charger
            and 'get_requested_power_kw' not in charger.__dict__
            and '_signed_power_from_action' not in charger.__dict__
        ):
            effective_requested_power = (
                0.0 if requested_action == 0.0 else self._charger_requested_power_kw(charger, requested_action)
            )
            if limited_action == requested_action:
                limited_power = effective_requested_power
            else:
                limited_power = (
                    0.0 if limited_action == 0.0 else self._charger_requested_power_kw(charger, limited_action)
                )
        else:
            effective_requested_power = self._charger_requested_power_kw(charger, requested_action)
            limited_power = self._charger_requested_power_kw(charger, limited_action)

        deadband_blocked = abs(requested_action) > 1.0e-9 and abs(effective_requested_power) <= 1.0e-9
        if deadband_blocked:
            requested_power = self._charger_raw_requested_power_kw(charger, requested_action)
        else:
            requested_power = effective_requested_power

        recorded_limited_action = 0.0 if (abs(limited_action) > 1.0e-9 and abs(limited_power) <= 1.0e-9) else limited_action

        t, expected, owner_dict = self._write_power_feedback(
            charger,
            _CHARGER_VALUE_ATTRS,
            _DEFAULT_REASON_ATTRS,
            requested_action,
            recorded_limited_action,
            requested_power,
            limited_power,
        )
        in_bounds = 0 <= t < expected

        if deadband_blocked:
            if owner_dict is not None:
                if in_bounds:
                    owner_dict['action_feedback_clip_reason_power_limit'][t] = True
            else:
                self._set_feedback_reason(charger, 'power_limit')
        if abs(effective_requested_power) > 1.0e-9 and charger.connected_electric_vehicle is None:
            if owner_dict is not None:
                if in_bounds:
                    owner_dict['action_feedback_clip_reason_availability'][t] = True
            else:
                self._set_feedback_reason(charger, 'availability')
        if abs(effective_requested_power - limited_power) > 1.0e-6:
            phase_connection = getattr(self.building, '_charger_phase_map', {}).get(charger.charger_id)
            for reason in self._constraint_clip_reasons(effective_requested_power, limited_power, phase_connection):
                attr = _DEFAULT_REASON_MAP.get(reason)
                if owner_dict is not None and attr is not None:
                    if in_bounds:
                        owner_dict[attr][t] = True
                else:
                    self._set_feedback_reason(charger, reason)

    def _record_charger_post_apply_feedback(self, charger):
        t = int(self.building.time_step)
        owner_dict = None if _has_feedback_class_attrs(type(charger)) else getattr(charger, '__dict__', None)
        limited_power = self._read_feedback_float(charger, owner_dict, 'action_feedback_limited_power_kw', t)
        if abs(limited_power) <= 1.0e-6:
            return
        applied_energy = self._safe_index(charger.electricity_consumption, t, 0.0)
        applied_power = self._control_step_energy_to_power_kw(applied_energy)
        if abs(applied_power - limited_power) > 1.0e-6:
            ev = charger.connected_electric_vehicle
            if ev is None:
                self._set_feedback_reason(charger, 'availability')
            else:
                ev_battery = getattr(ev, 'battery', None)
                power_limited = False
                if ev_battery is not None:
                    energy_before = (
                        getattr(ev_battery, '_step_transfer_start_energy', None)
                        if getattr(ev_battery, '_balance_time_step', None) == t
                        else None
                    )
                    dc_energy = self._electric_device_consumption_at(ev_battery, t)
                    dc_power_kw = abs(self._control_step_energy_to_power_kw(dc_energy))
                    step_share_fn = getattr(ev_battery, '_step_share_power', None)
                    if callable(step_share_fn):
                        e_ref = energy_before if energy_before is not None else getattr(ev_battery, 'energy_init', None)
                        dc_max_kw = self._safe_scalar(step_share_fn(limited_power > 0.0, e_ref), nan)
                    else:
                        limit_fn = (
                            getattr(ev_battery, 'get_max_input_power', None)
                            if limited_power > 0.0
                            else getattr(ev_battery, 'get_max_output_power', None)
                        )
                        if callable(limit_fn):
                            try:
                                dc_max_kw = self._safe_scalar(
                                    limit_fn(energy_init=energy_before) if energy_before is not None else limit_fn(),
                                    nan,
                                )
                            except TypeError:
                                dc_max_kw = self._safe_scalar(limit_fn(), nan)
                        else:
                            dc_max_kw = nan
                    if (
                        isfinite(dc_max_kw)
                        and dc_max_kw >= 0.0
                        and dc_power_kw >= dc_max_kw - 1.0e-3 * max(1.0, dc_max_kw)
                    ):
                        power_limited = True
                self._set_feedback_reason(charger, 'power_limit' if power_limited else 'soc_limit')

    def _record_storage_action_feedback(self, requested_action: float, limited_action: float):
        building = self.building
        raw_requested = requested_action
        requested_action = clip_scalar(self._safe_scalar(requested_action, 0.0), -1.0, 1.0)
        limited_action = (
            requested_action if limited_action is raw_requested
            else clip_scalar(self._safe_scalar(limited_action, 0.0), -1.0, 1.0)
        )
        nominal_power = self._safe_scalar(getattr(building.electrical_storage, 'nominal_power', 0.0), 0.0)
        if nominal_power > 0.0:
            requested_power = requested_action * nominal_power
            limited_power = limited_action * nominal_power
        else:
            requested_power = 0.0
            limited_power = 0.0

        t, expected, owner_dict = self._write_power_feedback(
            building,
            _STORAGE_VALUE_ATTRS,
            _STORAGE_REASON_ATTRS,
            requested_action,
            limited_action,
            requested_power,
            limited_power,
        )
        if abs(requested_power - limited_power) > 1.0e-6:
            in_bounds = 0 <= t < expected
            phase_connection = building.electrical_storage_phase_connection if getattr(building, '_electrical_service_enabled', False) else None
            for reason in self._constraint_clip_reasons(requested_power, limited_power, phase_connection):
                attr = _STORAGE_REASON_MAP.get(reason)
                if owner_dict is not None and attr is not None:
                    if in_bounds:
                        owner_dict[attr][t] = True
                else:
                    self._set_feedback_reason(building, reason, prefix=_STORAGE_PREFIX)

    def _record_storage_post_apply_feedback(self):
        building = self.building
        t = int(building.time_step)
        owner_dict = None if _has_feedback_class_attrs(type(building)) else getattr(building, '__dict__', None)
        limited_power = self._read_feedback_float(
            building, owner_dict, 'action_feedback_electrical_storage_limited_power_kw', t
        )
        if abs(limited_power) <= 1.0e-6:
            return
        applied_energy = self._electric_device_consumption_at(building.electrical_storage, t)
        applied_power = self._control_step_energy_to_power_kw(applied_energy)
        if abs(applied_power - limited_power) > 1.0e-6:
            if building.power_outage:
                if limited_power < 0.0:
                    self._set_feedback_reason(building, 'outage', prefix=_STORAGE_PREFIX)
                    return
                downward_flex = self._safe_scalar(getattr(building, 'downward_electrical_flexibility', np.inf), np.inf)
                if downward_flex <= max(1.0e-6, 1.0e-5 * abs(applied_energy)):
                    self._set_feedback_reason(building, 'outage', prefix=_STORAGE_PREFIX)
                    return

            storage = building.electrical_storage
            energy_before = (
                getattr(storage, '_step_transfer_start_energy', None)
                if getattr(storage, '_balance_time_step', None) == t
                else None
            )
            power_limited = False
            step_share_fn = getattr(storage, '_step_share_power', None)
            if callable(step_share_fn):
                e_ref = energy_before if energy_before is not None else getattr(storage, 'energy_init', None)
                max_power_kw = self._safe_scalar(step_share_fn(limited_power > 0.0, e_ref), nan)
            else:
                limit_fn = (
                    getattr(storage, 'get_max_input_power', None)
                    if limited_power > 0.0
                    else getattr(storage, 'get_max_output_power', None)
                )
                if callable(limit_fn):
                    try:
                        max_power_kw = self._safe_scalar(
                            limit_fn(energy_init=energy_before) if energy_before is not None else limit_fn(),
                            nan,
                        )
                    except TypeError:
                        max_power_kw = self._safe_scalar(limit_fn(), nan)
                else:
                    max_power_kw = nan
            if (
                isfinite(max_power_kw)
                and abs(limited_power) > max_power_kw + 1.0e-6
                and abs(applied_power) >= max_power_kw - 1.0e-4 * max(1.0, max_power_kw)
            ):
                power_limited = True

            self._set_feedback_reason(building, 'power_limit' if power_limited else 'soc_limit', prefix=_STORAGE_PREFIX)

    def _record_deferrable_action_feedback(
        self,
        appliance,
        requested_action: float,
        limited_action: float,
        escalator_actions: Optional[Mapping[str, float]] = None,
    ):
        raw_requested = requested_action
        requested_action = self._safe_scalar(requested_action, 0.0)
        limited_action = (
            requested_action if limited_action is raw_requested
            else self._safe_scalar(limited_action, 0.0)
        )
        if type(appliance) is DeferrableAppliance and '_is_start_command' not in appliance.__dict__:
            threshold = appliance.trigger_threshold
            requested_start = requested_action > threshold
            limited_start = requested_start if limited_action == requested_action else (limited_action > threshold)
        else:
            is_start_fn = appliance._is_start_command
            requested_start = bool(is_start_fn(requested_action))
            limited_start = bool(is_start_fn(limited_action))

        blocked = requested_start and not limited_start
        t = int(self.building.time_step)
        expected = self._feedback_expected_length()
        in_bounds = 0 <= t < expected
        ndarray = np.ndarray
        bool_dtype = _FEEDBACK_BOOL_DTYPE
        owner_dict = None if _has_feedback_class_attrs(type(appliance)) else getattr(appliance, '__dict__', None)

        if owner_dict is not None:
            a0, a1, a2 = _DEFERRABLE_VALUE_ATTRS
            v0 = owner_dict.get(a0)
            if type(v0) is not ndarray or len(v0) != expected or v0.dtype != bool_dtype:
                v0 = self._ensure_feedback_array_with(appliance, a0, expected, bool_dtype)
            v1 = owner_dict.get(a1)
            if type(v1) is not ndarray or len(v1) != expected or v1.dtype != bool_dtype:
                v1 = self._ensure_feedback_array_with(appliance, a1, expected, bool_dtype)
            v2 = owner_dict.get(a2)
            if type(v2) is not ndarray or len(v2) != expected or v2.dtype != bool_dtype:
                v2 = self._ensure_feedback_array_with(appliance, a2, expected, bool_dtype)
            if in_bounds:
                v0[t] = requested_start
                v1[t] = False
                v2[t] = blocked
                for name in _DEFAULT_REASON_ATTRS:
                    arr = owner_dict.get(name)
                    if type(arr) is not ndarray or len(arr) != expected or arr.dtype != bool_dtype:
                        arr = self._ensure_feedback_array_with(appliance, name, expected, bool_dtype)
                    arr[t] = False
            else:
                for name in _DEFAULT_REASON_ATTRS:
                    arr = owner_dict.get(name)
                    if type(arr) is not ndarray or len(arr) != expected or arr.dtype != bool_dtype:
                        self._ensure_feedback_array_with(appliance, name, expected, bool_dtype)
        else:
            for name, val in zip(_DEFERRABLE_VALUE_ATTRS, (requested_start, False, blocked)):
                arr = self._ensure_feedback_array_with(appliance, name, expected, bool_dtype)
                if in_bounds:
                    arr[t] = val
            for name in _DEFAULT_REASON_ATTRS:
                arr = self._ensure_feedback_array_with(appliance, name, expected, bool_dtype)
                if in_bounds:
                    arr[t] = False

        if blocked:
            block_reasons = (
                self._deferrable_block_reasons(appliance, requested_action, escalator_actions=escalator_actions)
                if escalator_actions
                else self._deferrable_block_reasons(appliance, requested_action)
            )
            for reason in block_reasons:
                attr = _DEFAULT_REASON_MAP.get(reason)
                if owner_dict is not None and attr is not None:
                    if in_bounds:
                        owner_dict[attr][t] = True
                else:
                    self._set_feedback_reason(appliance, reason)

    def _record_deferrable_post_apply_feedback(
        self,
        appliance,
        escalator_actions: Optional[Mapping[str, float]] = None,
    ):
        t = int(self.building.time_step)
        owner_dict = None if _has_feedback_class_attrs(type(appliance)) else getattr(appliance, '__dict__', None)
        if owner_dict is not None:
            req_arr = owner_dict.get('action_feedback_last_start_requested')
            if (
                type(req_arr) is np.ndarray
                and req_arr.ndim == 1
                and req_arr.dtype == _FEEDBACK_BOOL_DTYPE
                and 0 <= t < len(req_arr)
            ):
                if not req_arr[t]:
                    return
            elif self._safe_index(() if req_arr is None else req_arr, t, 0.0) <= 0.0:
                return
        elif self._safe_index(getattr(appliance, 'action_feedback_last_start_requested', ()), t, 0.0) <= 0.0:
            return

        started_step = getattr(appliance, '_last_started_local_time_step', None)
        if started_step is not None:
            applied = int(started_step) == t
        else:
            current_energy = self._electric_device_consumption_at(appliance, t)
            applied = current_energy > 1.0e-9
        blocked = not applied
        expected = self._feedback_expected_length()
        in_bounds = 0 <= t < expected
        ndarray = np.ndarray
        bool_dtype = _FEEDBACK_BOOL_DTYPE

        if owner_dict is not None:
            v1 = owner_dict.get('action_feedback_last_start_applied')
            if type(v1) is not ndarray or len(v1) != expected or v1.dtype != bool_dtype:
                v1 = self._ensure_feedback_array_with(appliance, 'action_feedback_last_start_applied', expected, bool_dtype)
            v2 = owner_dict.get('action_feedback_start_blocked')
            if type(v2) is not ndarray or len(v2) != expected or v2.dtype != bool_dtype:
                v2 = self._ensure_feedback_array_with(appliance, 'action_feedback_start_blocked', expected, bool_dtype)
            if in_bounds:
                v1[t] = applied
                v2[t] = blocked
        else:
            v1 = self._ensure_feedback_array_with(appliance, 'action_feedback_last_start_applied', expected, bool_dtype)
            v2 = self._ensure_feedback_array_with(appliance, 'action_feedback_start_blocked', expected, bool_dtype)
            if in_bounds:
                v1[t] = applied
                v2[t] = blocked

        if blocked:
            block_reasons = (
                self._deferrable_block_reasons(appliance, 1.0, escalator_actions=escalator_actions)
                if escalator_actions
                else self._deferrable_block_reasons(appliance, 1.0)
            )
            for reason in block_reasons:
                attr = _DEFAULT_REASON_MAP.get(reason)
                if owner_dict is not None and attr is not None:
                    arr = owner_dict.get(attr)
                    if type(arr) is not ndarray or len(arr) != expected or arr.dtype != bool_dtype:
                        arr = self._ensure_feedback_array_with(appliance, attr, expected, bool_dtype)
                    if in_bounds:
                        arr[t] = True
                else:
                    self._set_feedback_reason(appliance, reason)

    def _dataset_energy_to_control_step(self, energy_kwh: float) -> float:
        ratio = getattr(self.building, 'time_step_ratio', None)
        ratio = 1.0 if ratio in (None, 0) else float(ratio)
        return float(energy_kwh) * ratio

    def _step_hours(self) -> float:
        seconds = float(self.building.seconds_per_time_step)
        if seconds < 0.0:
            seconds = 0.0
        hours = seconds / 3600.0
        return 1.0e-12 if hours < 1.0e-12 else hours

    def _control_step_energy_to_power_kw(self, energy_kwh: float) -> float:
        seconds = float(self.building.seconds_per_time_step)
        if seconds < 0.0:
            seconds = 0.0
        hours = seconds / 3600.0
        return float(energy_kwh) / (1.0e-12 if hours < 1.0e-12 else hours)

    def _limit_outage_control_action(self, action_key: str, func, args: Tuple) -> Tuple:
        building = self.building
        if not args:
            return args

        if action_key.startswith('escalator_'):
            owner = getattr(func, '__self__', None)
            if (
                isinstance(owner, Escalator)
                and type(owner).set_state is Escalator.set_state
                and 'set_state' not in owner.__dict__
            ):
                # Native Escalator.set_state enforces islanded supply down-stepping directly.
                return args
            return (0.0,) if building.power_outage else args

        action = self._safe_scalar(args[0], 0.0)

        if action_key.startswith('deferrable_appliance_'):
            appliance = getattr(func, '__self__', None)
            if appliance is None:
                return (0.0,)

            if (
                type(appliance) is DeferrableAppliance
                and 'preview_start_profile_kwh' not in appliance.__dict__
                and '_is_start_command' not in appliance.__dict__
                and '_update_cycle_states' not in appliance.__dict__
                and not (action > appliance.trigger_threshold)
            ):
                appliance._update_cycle_states()
                return args

            profile = self._deferrable_start_profile_kwh(appliance, action)
            if profile.size <= 0:
                return args
            if building.power_outage:
                episode_steps = int(getattr(building.episode_tracker, 'episode_time_steps', 0) or 0)
                if int(building.time_step) + int(profile.size) >= episode_steps:
                    return (0.0,)
                available = self._safe_scalar(building.downward_electrical_flexibility, 0.0)
                return (0.0,) if float(profile[0]) > available + 1.0e-6 else args
            return args if self._deferrable_profile_feasible(profile) else (0.0,)

        if not building.power_outage:
            return args

        if action_key.startswith('electric_vehicle_storage_'):
            charger = getattr(func, '__self__', None)
            if charger is not None and action < 0.0 and building.outage_vehicle_to_building \
                    and charger.connected_electric_vehicle is not None:
                # Vehicle-to-building backup supplies only the islanded load that local supply leaves uncovered.
                requested_power_kw = min(self._charger_requested_power_kw(charger, action), 0.0)
                unserved_kw = self._outage_unserved_load_kw()
                feasible_power_kw = min(self._feasible_charger_power_kw(charger, action, requested_power_kw), 0.0)
                if feasible_power_kw < 0.0 and -feasible_power_kw <= unserved_kw + 1.0e-9:
                    # Near-DoD bottom-off: feasible discharge fits within islanded load even if
                    # unserved_kw < min_discharging_power; preserve command so battery caps actual power.
                    target_power_kw = requested_power_kw
                else:
                    target_power_kw = max(requested_power_kw, -unserved_kw)
                return (self._charger_action_from_power_kw(charger, target_power_kw),)

            if charger is None or action <= 0.0:
                return (0.0,)

            available_energy_kwh = max(self._safe_scalar(building.downward_electrical_flexibility, 0.0), 0.0)
            available_power_kw = self._control_step_energy_to_power_kw(available_energy_kwh)
            requested_power_kw = max(self._charger_requested_power_kw(charger, action), 0.0)
            feasible_power_kw = max(self._feasible_charger_power_kw(charger, action, requested_power_kw), 0.0)
            if feasible_power_kw > 0.0 and feasible_power_kw <= available_power_kw + 1.0e-9:
                # End-of-charge top-off: feasible charge fits within local islanded surplus even if
                # available_power_kw < min_charging_power; preserve command so battery caps actual power.
                target_power_kw = requested_power_kw
            else:
                target_power_kw = min(requested_power_kw, available_power_kw)
            return (self._charger_action_from_power_kw(charger, target_power_kw),)
        return args

    def _outage_supply_order(self, priority_list: List[str], actions: Mapping[str, Tuple]) -> List[str]:
        """Apply outage discharges after the thermal demand they serve is known.

        A discharging battery, and with `outage_vehicle_to_building` a discharging EV, follow the demand
        updates and the thermal storage discharges, so their limit sees the electric load left for the
        devices (#229). They precede the devices, the non-shiftable load and the other electric loads,
        which draw on them through `downward_electrical_flexibility`. The battery discharges before the
        vehicles.

        Charging thermal storages move after the non-shiftable load (and after deferrable appliances),
        so they take only the supply that the heating, cooling and DHW devices, the non-shiftable load
        and deferrable appliances leave, as the charging battery does (#420, #505).
        """

        def discharging(key: str) -> bool:
            return key in actions and self._safe_scalar(actions[key][1][0], 0.0) < 0.0

        def charging(key: str) -> bool:
            return key in actions and self._safe_scalar(actions[key][1][0], 0.0) > 0.0

        thermal_storages = ('cooling_storage', 'heating_storage', 'dhw_storage')
        charging_thermal = [key for key in priority_list if key in thermal_storages and charging(key)]
        deferrable_keys = [key for key in priority_list if key.startswith('deferrable_appliance_')]
        escalator_keys = [key for key in priority_list if key.startswith('escalator_')]
        if (charging_thermal or deferrable_keys or escalator_keys) and 'non_shiftable_load' in priority_list:
            moved = set(charging_thermal) | set(deferrable_keys) | set(escalator_keys)
            rest = [key for key in priority_list if key not in moved]
            index = rest.index('non_shiftable_load') + 1
            priority_list = rest[:index] + deferrable_keys + escalator_keys + charging_thermal + rest[index:]

        battery = ['electrical_storage'] if discharging('electrical_storage') else []
        vehicles = [
            key for key in priority_list
            if key.startswith('electric_vehicle_storage_') and discharging(key)
        ] if self.building.outage_vehicle_to_building else []
        if not battery and not vehicles:
            return priority_list

        lead = {'cooling_demand', 'heating_demand', *(key for key in thermal_storages if discharging(key))}
        supplies = set(battery + vehicles)
        others = [key for key in priority_list if key not in supplies]
        return [key for key in others if key in lead] + battery + vehicles + [key for key in others if key not in lead]

    def _suspend_running_deferrable_load(self) -> List[Tuple[object, float]]:
        """Set aside the energy that running deferrable cycles booked for an outage step.

        A cycle books its whole profile when it starts. A cycle starts on the current step's information only
        (#232), so it can run into an outage. During the outage step the booked energy is removed until the other
        islanded loads have drawn on the local supply, and is then served from what is left by
        :py:meth:`_serve_suspended_deferrable_load`.
        """

        building = self.building
        self._outage_suspended_deferrable_kwh = 0.0
        if not building.power_outage:
            return []

        t = int(building.time_step)
        suspended = []
        for appliance in building.deferrable_appliances or []:
            energy = self._safe_scalar(appliance.electricity_consumption_at(t), 0.0)
            if energy > 0.0:
                suspended.append((appliance, energy))
                appliance.set_electricity_consumption(0.0, time_step=t)

        self._outage_suspended_deferrable_kwh = float(sum(energy for _, energy in suspended))
        return suspended

    def _serve_suspended_deferrable_load(self, suspended: List[Tuple[object, float]]):
        """Serve the set-aside deferrable energy from the local supply the other loads left.

        A cycle the islanded supply cannot cover stops: the energy left uncovered at this step is not consumed,
        its later steps are cancelled, and it is reported as missed with a profile energy shortfall.
        """

        self._outage_suspended_deferrable_kwh = 0.0
        if not suspended:
            return

        building = self.building
        t = int(building.time_step)
        available = max(self._safe_scalar(building.downward_electrical_flexibility, 0.0), 0.0)
        for appliance, energy in suspended:
            served = min(energy, available)
            appliance.set_electricity_consumption(served, time_step=t)
            available = max(available - served, 0.0)
            if served < energy - 1.0e-9:
                # The outage cuts the cycle's supply: it stops and is reported as missed.
                appliance.interrupt_running_cycles()

    def _outage_base_load_kwh(self) -> float:
        """Islanded essential load plus suspended running deferrable load for this step, in [kWh]."""

        building = self.building
        t = building.time_step
        temperature = building.weather.outdoor_dry_bulb_temperature[t]
        load_kwh = self._dataset_energy_to_control_step(max(self._safe_index(building.non_shiftable_load, t, 0.0), 0.0))

        for end_use in ('cooling', 'heating', 'dhw'):
            device = getattr(building, f'{end_use}_device')
            storage = getattr(building, f'{end_use}_storage')
            # Demand is dataset-resolution kWh; storage balances are control-step kWh.
            demand_kwh = self._dataset_energy_to_control_step(self._safe_index(getattr(building, f'{end_use}_demand'), t, 0.0))
            output_kwh = max(demand_kwh - max(-self._safe_index(storage.energy_balance, t, 0.0), 0.0), 0.0)
            if output_kwh <= 0.0:
                continue

            heating = end_use != 'cooling'
            heat_pump = isinstance(device, HeatPump)
            max_output_kw = device.get_max_output_power(temperature, heating=heating) if heat_pump else device.get_max_output_power()
            output_kwh = min(output_kwh, power_kw_to_energy_kwh(self._safe_scalar(max_output_kw, 0.0), building.seconds_per_time_step))
            electricity_kwh = (
                device.get_input_power(output_kwh, temperature, heating=heating) if heat_pump
                else device.get_input_power(output_kwh)
            )
            load_kwh += max(self._safe_scalar(electricity_kwh, 0.0), 0.0)

        # Running deferrable cycles set aside for this outage step; zero otherwise.
        load_kwh += self._safe_scalar(getattr(self, '_outage_suspended_deferrable_kwh', 0.0), 0.0)
        return float(load_kwh)

    def _estimate_outage_prospective_deferrable_kwh(
        self,
        deferrable_appliance_actions: Optional[Mapping[str, float]],
        appliance_by_action: Mapping[str, object],
        electrical_storage_action: Optional[float],
        electric_vehicle_storage_actions: Optional[Mapping[str, float]],
        charger_by_id: Mapping[str, object],
    ) -> float:
        """Current-step energy of requested deferrable starts that PV plus requested backup discharge can cover."""

        if not deferrable_appliance_actions:
            return 0.0

        building = self.building
        step_hours = self._step_hours()
        pv_kwh = max(self._safe_scalar(building.downward_electrical_flexibility, 0.0), 0.0)

        bess_req_kw = 0.0
        if electrical_storage_action is not None and self._safe_scalar(electrical_storage_action, 0.0) < 0.0:
            req_kw = self._storage_requested_power_kw(electrical_storage_action)
            if req_kw < 0.0 and self._feasible_storage_power_kw(req_kw) < 0.0:
                bess_req_kw = req_kw

        v2b_sources: List[Tuple[object, float, float]] = []
        if building.outage_vehicle_to_building and electric_vehicle_storage_actions:
            for charger_id, ev_action in electric_vehicle_storage_actions.items():
                if self._safe_scalar(ev_action, 0.0) >= 0.0:
                    continue
                charger = charger_by_id.get(charger_id)
                if charger is None or charger.connected_electric_vehicle is None:
                    continue
                req_kw = min(self._charger_requested_power_kw(charger, ev_action), 0.0)
                if req_kw >= 0.0:
                    continue
                min_kw = max(self._safe_scalar(getattr(charger, 'min_discharging_power', 0.0), 0.0), 0.0)
                v2b_sources.append((charger, req_kw, min_kw * step_hours))

        if bess_req_kw >= 0.0 and not v2b_sources:
            return 0.0

        base_load_kwh = self._outage_base_load_kwh()
        current_step = int(building.time_step)
        episode_steps = int(getattr(building.episode_tracker, 'episode_time_steps', 0) or 0)
        prospective_kwh = 0.0

        def can_deliver(total_load_kwh: float) -> bool:
            uncovered = max(total_load_kwh - pv_kwh, 0.0)
            if uncovered <= 1.0e-9:
                return True
            if bess_req_kw < 0.0:
                target_kw = max(bess_req_kw, -uncovered / step_hours)
                bess_kwh = max(-self._feasible_storage_power_kw(target_kw), 0.0) * step_hours
                uncovered = max(uncovered - bess_kwh, 0.0)
                if uncovered <= 1.0e-9:
                    return True
            for charger, req_kw, min_kwh in v2b_sources:
                if uncovered + 1.0e-9 >= min_kwh:
                    target_kw = max(req_kw, -uncovered / step_hours)
                    target_action = self._charger_action_from_power_kw(charger, target_kw)
                    v2b_kwh = max(-self._feasible_charger_power_kw(charger, target_action, target_kw), 0.0) * step_hours
                    uncovered = max(uncovered - v2b_kwh, 0.0)
                    if uncovered <= 1.0e-9:
                        return True
            return uncovered <= 1.0e-9

        for action_name, action in deferrable_appliance_actions.items():
            key = action_name if type(action_name) is str else str(action_name)
            appliance = appliance_by_action.get(key)
            if appliance is None:
                continue
            profile = self._deferrable_start_profile_kwh(appliance, action)
            if profile.size <= 0 or current_step + int(profile.size) >= episode_steps:
                continue
            needed = max(float(profile[0]), 0.0)
            if can_deliver(base_load_kwh + prospective_kwh + needed):
                prospective_kwh += needed

        return float(prospective_kwh)

    def _outage_unserved_load_kw(self) -> float:
        """Islanded electric load at the current step that local supply does not cover yet, in [kW].

        The load is the non-shiftable load plus, for each thermal end use, the electricity its device needs to serve
        the demand left after its storage discharge (limited by the device's maximum output), plus any running
        deferrable cycle energy set aside for this outage step (`_outage_suspended_deferrable_kwh`) and any feasible
        requested deferrable start energy (`_outage_prospective_deferrable_kwh`). Local supply is
        `downward_electrical_flexibility`: PV and the battery and EV discharges already applied this step.
        Charging devices and escalators are not counted; they only run on surplus local supply left over.
        """

        building = self.building
        load_kwh = self._outage_base_load_kwh()
        load_kwh += self._safe_scalar(getattr(self, '_outage_prospective_deferrable_kwh', 0.0), 0.0)
        supply_kwh = max(self._safe_scalar(building.downward_electrical_flexibility, 0.0), 0.0)
        return self._control_step_energy_to_power_kw(max(load_kwh - supply_kwh, 0.0))

    def _current_phase_names(self):
        building = self.building
        if getattr(building, '_electrical_service_mode', 'single_phase') == 'three_phase':
            return ['L1', 'L2', 'L3']
        return ['L1']

    def _split_unassigned_power(self, power_kw: float) -> Dict[str, float]:
        building = self.building
        power_f = float(power_kw)
        if getattr(building, '_electrical_service_mode', 'single_phase') != 'three_phase':
            return {'L1': power_f}

        split_mode = getattr(building, '_electrical_service_default_split', 'balanced')
        if split_mode == 'balanced':
            share = power_f / 3.0
            return {'L1': share, 'L2': share, 'L3': share}

        split_mode = str(split_mode).strip().lower()
        if split_mode == 'l1':
            return {'L1': power_f, 'L2': 0.0, 'L3': 0.0}
        if split_mode == 'l2':
            return {'L1': 0.0, 'L2': power_f, 'L3': 0.0}
        if split_mode == 'l3':
            return {'L1': 0.0, 'L2': 0.0, 'L3': power_f}

        share = power_f / 3.0
        return {'L1': share, 'L2': share, 'L3': share}

    def _split_power_by_connection(self, power_kw: float, phase_connection: Optional[str]) -> Dict[str, float]:
        power_f = float(power_kw)
        if getattr(self.building, '_electrical_service_mode', 'single_phase') != 'three_phase':
            return {'L1': power_f}

        if phase_connection == 'L1':
            return {'L1': power_f, 'L2': 0.0, 'L3': 0.0}
        if phase_connection == 'L2':
            return {'L1': 0.0, 'L2': power_f, 'L3': 0.0}
        if phase_connection == 'L3':
            return {'L1': 0.0, 'L2': 0.0, 'L3': power_f}
        if phase_connection == 'all_phases':
            share = power_f / 3.0
            return {'L1': share, 'L2': share, 'L3': share}

        return self._split_unassigned_power(power_f)

    def _find_deferrable_appliance(self, action_name: str):
        return self._get_apply_action_cache()['deferrable_appliance_by_action'].get(str(action_name))

    def _deferrable_start_profile_kwh(self, appliance, action: float) -> np.ndarray:
        preview_profile = getattr(appliance, 'preview_start_profile_kwh', None)
        if callable(preview_profile):
            return np.array(preview_profile(action), dtype='float64')

        energy = self._safe_scalar(appliance.preview_start_energy_kwh(action), 0.0)
        return np.array([energy], dtype='float64') if energy > 0.0 else np.zeros(0, dtype='float64')

    def _apply_deferrable_profile_constraints(
        self,
        actions: Mapping[str, float],
        *,
        appliance_by_action: Optional[Mapping[str, object]] = None,
        escalator_actions: Optional[Mapping[str, float]] = None,
    ) -> Mapping[str, float]:
        if not actions:
            return {}
        adjusted = dict(actions)
        if appliance_by_action is None:
            appliance_by_action = self._get_apply_action_cache()['deferrable_appliance_by_action']
        reserved_energy_by_step: Dict[int, float] = {}

        for action_name, action in actions.items():
            key = action_name if type(action_name) is str else str(action_name)
            appliance = appliance_by_action.get(key)
            if appliance is None:
                continue

            if (
                type(appliance) is DeferrableAppliance
                and 'preview_start_profile_kwh' not in appliance.__dict__
                and '_is_start_command' not in appliance.__dict__
                and '_update_cycle_states' not in appliance.__dict__
            ):
                scalar = self._safe_scalar(action, nan)
                if not (isfinite(scalar) and scalar > appliance.trigger_threshold):
                    appliance._update_cycle_states()
                    continue

            profile = self._deferrable_start_profile_kwh(appliance, action)
            if profile.size <= 0:
                continue

            feasible = (
                self._deferrable_profile_feasible(
                    profile,
                    reserved_energy_by_step=reserved_energy_by_step,
                    escalator_actions=escalator_actions,
                )
                if escalator_actions
                else self._deferrable_profile_feasible(
                    profile,
                    reserved_energy_by_step=reserved_energy_by_step,
                )
            )
            if feasible:
                current_step = int(self.building.time_step)
                for offset, energy_kwh in enumerate(profile):
                    step = current_step + offset
                    reserved_energy_by_step[step] = reserved_energy_by_step.get(step, 0.0) + float(energy_kwh)
            else:
                adjusted[action_name] = 0.0

        return adjusted

    def _power_outage_at_step(self, step: int) -> bool:
        building = self.building
        if not getattr(building, 'simulate_power_outage', False):
            return False
        signal = getattr(building, '_Building__power_outage_signal', None)
        if signal is None:
            signal = getattr(building.energy_simulation, 'power_outage', [])
        return bool(self._safe_index(signal, step, 0.0))

    def _solar_generation_energy_at_step(self, step: int) -> float:
        building = self.building
        solar_generation = getattr(building, '_Building__solar_generation', None)
        if solar_generation is not None:
            return self._safe_index(solar_generation, step, 0.0)

        raw_generation = self._safe_index(getattr(building.energy_simulation, 'solar_generation', []), step, 0.0)
        converted = building._pv_generation_to_control_step([raw_generation])
        return -self._safe_index(converted, 0, 0.0)

    def _building_series_value(self, private_name: str, public_name: str, step: int, default: float = 0.0) -> float:
        values = getattr(self.building, f'_Building__{private_name}', None)
        if values is None:
            values = getattr(self.building, public_name, [])
        return self._safe_index(values, step, default)

    def _storage_discharge_dataset_energy(self, storage, step: int) -> float:
        """Energy that `storage` supplies to the building at `step`, in dataset-resolution kWh.

        Storage balances are control-step kWh while `energy_from_*_device` is dataset-resolution kWh. When
        the two resolutions match, the stored value is returned unchanged.
        """

        discharge = abs(min(storage.energy_balance[step], 0.0))
        ratio = self.building.time_step_ratio
        return discharge if ratio in (None, 0, 1) else to_dataset_resolution_energy(discharge, ratio)

    def _read_building_series_at(self, b_dict: Optional[dict], private_key: str, public_name: str, t: int) -> float:
        if b_dict is not None and public_name not in b_dict:
            arr = b_dict.get(private_key)
            if type(arr) is np.ndarray and arr.ndim == 1 and arr.dtype.kind in _NUMERIC_KINDS:
                if t < len(arr):
                    val = float(arr[t])
                    return val if isfinite(val) else 0.0
                return 0.0
        return self._safe_index(getattr(self.building, public_name), t, 0.0)

    def _storage_charging_energy(self, storage, step: int) -> float:
        """Thermal energy in control-step kWh that the device delivers to charge `storage` at `step`.

        `energy_from_*_device` is already net of the storage discharge, so only charging adds device output;
        adding a negative balance would subtract the discharge a second time.
        """

        eb = storage.energy_balance
        if (
            type(eb) is np.ndarray
            and eb.ndim == 1
            and eb.dtype.kind in _NUMERIC_KINDS
            and type(step) is int
            and 0 <= step < len(eb)
        ):
            val = float(eb[step])
            if not isfinite(val):
                return 0.0
            return 0.0 if val < 0.0 else val
        return max(self._safe_index(eb, step, 0.0), 0.0)

    def _escalator_power_kw(self, step: int, escalator_actions: Optional[Mapping[str, float]] = None) -> float:
        """Escalator power at `step`: recorded consumption, or the preview of a requested action not yet applied."""

        building = self.building
        escalators = building.escalators
        if not escalators:
            return 0.0

        pending = None
        if escalator_actions:
            escalator_by_action = {}
            for escalator in escalators:
                name = escalator.name
                escalator_by_action[name] = escalator
                escalator_by_action[f'escalator_{name}'] = escalator
            pending = {
                escalator_by_action[name].name: action
                for name, action in escalator_actions.items()
                if name in escalator_by_action
            }

        total_kw = 0.0
        step_hours = self._step_hours()

        for escalator in escalators:
            if pending and escalator.name in pending:
                total_kw += self._safe_scalar(escalator.preview_power_kw(pending[escalator.name]), 0.0)
            else:
                total_kw += self._electric_device_consumption_at(escalator, step) / step_hours

        return total_kw

    def _estimate_base_power_at_step(
        self,
        step: int,
        escalator_actions: Optional[Mapping[str, float]] = None,
    ) -> Tuple[float, Dict[str, float]]:
        building = self.building
        temperature = self._safe_index(building.weather.outdoor_dry_bulb_temperature, step, 0.0)
        ratio = getattr(building, 'time_step_ratio', None)
        ratio = 1.0 if ratio in (None, 0) else float(ratio)
        step_hours = self._step_hours()

        cooling_demand = (
            float(self._building_series_value('energy_from_cooling_device', 'energy_from_cooling_device', step, 0.0))
            * ratio
            + self._storage_charging_energy(building.cooling_storage, step)
        )
        cooling_energy = self._safe_scalar(
            building.cooling_device.get_input_power(cooling_demand, temperature, heating=False),
            0.0,
        )
        cooling_kw = float(cooling_energy) / step_hours

        heating_demand = (
            float(self._building_series_value('energy_from_heating_device', 'energy_from_heating_device', step, 0.0))
            * ratio
            + self._storage_charging_energy(building.heating_storage, step)
        )
        heating_device = building.heating_device
        if isinstance(heating_device, HeatPump):
            heating_energy = self._safe_scalar(
                heating_device.get_input_power(heating_demand, temperature, heating=True),
                0.0,
            )
        else:
            heating_energy = self._safe_scalar(heating_device.get_input_power(heating_demand), 0.0)
        heating_kw = float(heating_energy) / step_hours

        dhw_demand = (
            float(self._building_series_value('energy_from_dhw_device', 'energy_from_dhw_device', step, 0.0))
            * ratio
            + self._storage_charging_energy(building.dhw_storage, step)
        )
        dhw_device = building.dhw_device
        if isinstance(dhw_device, HeatPump):
            dhw_energy = self._safe_scalar(dhw_device.get_input_power(dhw_demand, temperature, heating=True), 0.0)
        else:
            dhw_energy = self._safe_scalar(dhw_device.get_input_power(dhw_demand), 0.0)
        dhw_kw = float(dhw_energy) / step_hours

        non_shiftable_energy = (
            float(self._building_series_value('energy_to_non_shiftable_load', 'energy_to_non_shiftable_load', step, 0.0))
            * ratio
        )
        non_shiftable_kw = float(non_shiftable_energy) / step_hours
        solar_kw = float(self._solar_generation_energy_at_step(step)) / step_hours
        appliances = building.deferrable_appliances
        if appliances:
            deferrable_kw = sum(
                float(self._safe_index(appliance.electricity_consumption, step, 0.0)) / step_hours
                for appliance in appliances
            )
        else:
            deferrable_kw = 0.0
        escalator_kw = self._escalator_power_kw(step, escalator_actions)

        base_total_kw = cooling_kw + heating_kw + dhw_kw + non_shiftable_kw + solar_kw + deferrable_kw + escalator_kw
        return float(base_total_kw), self._split_unassigned_power(base_total_kw)

    def _electrical_service_allows(
        self,
        total_kw: float,
        phase_kw: Mapping[str, float],
        step: int = None,
        *,
        check_export: bool = True,
    ) -> bool:
        building = self.building
        if not getattr(building, '_electrical_service_enabled', False):
            return True
        if step is None:
            if getattr(building, 'power_outage', False):
                return True
        elif self._power_outage_at_step(int(step)):
            return True

        total_limits = grid_availability.total_limits_at(
            building, building._electrical_service_limits.get('total', {}), step)
        import_limit = self._safe_scalar(total_limits.get('import_kw'), np.nan)
        export_limit = self._safe_scalar(total_limits.get('export_kw'), np.nan)
        tolerance = 1.0e-6
        if np.isfinite(import_limit) and total_kw > import_limit + tolerance:
            return False
        if check_export and np.isfinite(export_limit) and -total_kw > export_limit + tolerance:
            return False

        per_phase_limits = building._electrical_service_limits.get('per_phase', {})
        for phase_name in self._current_phase_names():
            phase_total = self._safe_scalar(phase_kw.get(phase_name, 0.0), 0.0)
            phase_limits = per_phase_limits.get(phase_name, {})
            phase_import_limit = self._safe_scalar(phase_limits.get('import_kw'), np.nan)
            phase_export_limit = self._safe_scalar(phase_limits.get('export_kw'), np.nan)
            if np.isfinite(phase_import_limit) and phase_total > phase_import_limit + tolerance:
                return False
            if check_export and np.isfinite(phase_export_limit) and -phase_total > phase_export_limit + tolerance:
                return False

        return True

    def _deferrable_observation_start_feasible(self, profile_kwh: np.ndarray) -> bool:
        """Causal observation-time feasibility check for `deferrable_appliance.can_start`.

        Uses only information known at the start of step `t`: episode horizon, active
        outage signal at `t`, declared electrical limits (including `available_grid_power`
        at `t`), and settled `t - 1` headroom (never step `t` load or PV).
        """
        if profile_kwh.size <= 0:
            return False

        building = self.building
        t, _ = self._observation_time_steps(include_all=False)
        episode_steps = int(getattr(building.episode_tracker, 'episode_time_steps', 0) or 0)
        if t + int(profile_kwh.size) >= episode_steps:
            return False

        start_energy_kwh = float(profile_kwh[0])
        start_power_kw = self._control_step_energy_to_power_kw(start_energy_kwh)

        if self._power_outage_at_step(t):
            if start_power_kw <= 1.0e-9:
                return True
            return self._outage_observation_start_feasible(t, start_energy_kwh)

        if not getattr(building, '_electrical_service_enabled', False):
            return True

        extra_phase_kw = self._split_unassigned_power(start_power_kw)
        tolerance = 1.0e-6
        state = getattr(building, '_charging_constraints_state', None)
        if isinstance(state, Mapping):
            if getattr(building, '_available_grid_power', None) is not None:
                import_limit = self._safe_scalar(grid_availability.import_limit_kw(building, t), nan)
                settled_total_kw = self._safe_scalar(state.get('total_power_kw'), 0.0) if t > 0 else 0.0
                if isfinite(import_limit) and settled_total_kw + start_power_kw > import_limit + tolerance:
                    return False
            else:
                building_headroom = self._safe_scalar(state.get('building_headroom_kw'), nan)
                if isfinite(building_headroom) and start_power_kw > building_headroom + tolerance:
                    return False

            phase_headroom = state.get('phase_headroom_kw') or {}
            for phase_name, extra_kw in extra_phase_kw.items():
                phase_avail = self._safe_scalar(phase_headroom.get(phase_name), nan)
                if isfinite(phase_avail) and extra_kw > phase_avail + tolerance:
                    return False
            return True

        return self._electrical_service_allows(start_power_kw, extra_phase_kw, t)

    def _deferrable_profile_feasible(
        self,
        profile_kwh: np.ndarray,
        reserved_energy_by_step: Optional[Mapping[int, float]] = None,
        escalator_actions: Optional[Mapping[str, float]] = None,
    ) -> bool:
        reserved_energy_by_step = reserved_energy_by_step or {}
        current_step = int(self.building.time_step)
        episode_steps = int(getattr(self.building.episode_tracker, 'episode_time_steps', 0) or 0)
        # The start is decided on the current step only, because the controller cannot know the future outage
        # signal, load, PV and limits (#232); an outage or a limit excess later in the cycle is handled when it
        # happens. The whole cycle must still fit in the episode.
        for offset, energy_kwh in enumerate(profile_kwh):
            step = current_step + offset
            if step >= episode_steps - 1:
                return False
            if offset > 0:
                continue

            outage_at_step = self._power_outage_at_step(step)
            service_enabled = bool(getattr(self.building, '_electrical_service_enabled', False))
            if not outage_at_step and not service_enabled:
                continue

            total_extra_energy = float(energy_kwh) + float(reserved_energy_by_step.get(step, 0.0))
            total_extra_kw = self._control_step_energy_to_power_kw(total_extra_energy)
            if abs(total_extra_kw) <= 1.0e-9:
                continue
            base_total_kw, base_phase_kw = (
                self._estimate_base_power_at_step(step, escalator_actions=escalator_actions)
                if escalator_actions
                else self._estimate_base_power_at_step(step)
            )
            extra_phase_kw = self._split_unassigned_power(total_extra_kw)
            total_kw = base_total_kw + total_extra_kw
            phase_kw = {
                phase: base_phase_kw.get(phase, 0.0) + extra_phase_kw.get(phase, 0.0)
                for phase in self._current_phase_names()
            }

            if outage_at_step and total_extra_kw > 1.0e-9 and total_kw > 1.0e-9:
                return False
            if not self._electrical_service_allows(total_kw, phase_kw, step):
                return False

        return True

    def _deferrable_block_reasons(
        self,
        appliance,
        action: float,
        escalator_actions: Optional[Mapping[str, float]] = None,
    ) -> List[str]:
        if type(appliance) is DeferrableAppliance and '_is_start_command' not in appliance.__dict__:
            try:
                scalar = self._safe_scalar(action, nan)
                is_start = isfinite(scalar) and scalar > appliance.trigger_threshold
            except Exception:
                is_start = self._safe_scalar(action, 0.0) > 0.0
        else:
            try:
                is_start = bool(appliance._is_start_command(action))
            except Exception:
                is_start = self._safe_scalar(action, 0.0) > 0.0
        if not is_start:
            return []

        if type(appliance) is DeferrableAppliance and 'observations' not in appliance.__dict__:
            try:
                appliance._update_cycle_states()
                cycle = appliance._current_or_next_cycle()
                can_start = cycle is not None and appliance._can_start_cycle(
                    cycle, appliance._current_global_time_step()
                )
            except Exception:
                can_start = False
            if not can_start:
                return ['deferrable_window']
        else:
            observations = {}
            try:
                observations = dict(appliance.observations())
            except Exception:
                observations = {}

            if self._safe_scalar(observations.get('can_start', 0.0), 0.0) <= 0.0:
                return ['deferrable_window']

        profile = self._deferrable_start_profile_kwh(appliance, action)
        if profile.size <= 0:
            return ['deferrable_window']
        feasible = (
            self._deferrable_profile_feasible(profile, escalator_actions=escalator_actions)
            if escalator_actions
            else self._deferrable_profile_feasible(profile)
        )
        if feasible:
            return []

        current_step = int(self.building.time_step)
        if self._power_outage_at_step(current_step):
            return ['outage']
        if getattr(self.building, '_electrical_service_enabled', False):
            episode_steps = int(getattr(self.building.episode_tracker, 'episode_time_steps', 0) or 0)
            if current_step + int(profile.size) >= episode_steps:
                return ['deferrable_window']
            return self._deferrable_electrical_service_block_reasons(
                profile,
                current_step,
                escalator_actions=escalator_actions,
            )
        return ['deferrable_window']

    def _outage_observation_start_feasible(self, t: int, start_energy_kwh: float) -> bool:
        """Causal prospective supply check for starting a deferrable cycle during an outage."""

        building = self.building
        step_hours = self._step_hours()
        endogenous_t = max(int(t) - 1, 0)
        settled_pv_kwh = 0.0
        settled_base_load_kwh = 0.0
        if int(t) > 0:
            settled_pv_kwh = max(-self._solar_generation_energy_at_step(endogenous_t), 0.0)
            nsl = self._dataset_energy_to_control_step(
                max(self._safe_index(building.non_shiftable_load, endogenous_t, 0.0), 0.0)
            )
            unique_thermal = {
                id(d): d
                for d in (building.cooling_device, building.heating_device, building.dhw_device)
                if d is not None
            }
            thermal_kwh = sum(
                max(self._electric_device_consumption_at(dev, endogenous_t), 0.0)
                for dev in unique_thermal.values()
            )
            running_def_kwh = sum(
                max(self._safe_scalar(appliance.electricity_consumption_at(int(t)), 0.0), 0.0)
                for appliance in building.deferrable_appliances or []
            )
            settled_base_load_kwh = float(nsl + thermal_kwh + running_def_kwh)

        uncovered = max(settled_base_load_kwh + float(start_energy_kwh) - settled_pv_kwh, 0.0)
        if uncovered <= 1.0e-9:
            return True

        active_actions = set(getattr(building, 'active_actions', ()) or ())
        if 'electrical_storage' in active_actions:
            nominal_power = max(self._safe_scalar(getattr(building.electrical_storage, 'nominal_power', 0.0), 0.0), 0.0)
            if nominal_power > 0.0:
                target_kw = max(-nominal_power, -uncovered / step_hours)
                bess_kwh = max(-self._feasible_storage_power_kw(target_kw), 0.0) * step_hours
                uncovered = max(uncovered - bess_kwh, 0.0)
                if uncovered <= 1.0e-9:
                    return True

        if getattr(building, 'outage_vehicle_to_building', False):
            for charger in building.electric_vehicle_chargers or []:
                if f'electric_vehicle_storage_{charger.charger_id}' not in active_actions:
                    continue
                if charger.connected_electric_vehicle is None:
                    continue
                max_dis_kw = max(self._safe_scalar(getattr(charger, 'max_discharging_power', 0.0), 0.0), 0.0)
                if max_dis_kw <= 0.0:
                    continue
                min_dis_kw = max(self._safe_scalar(getattr(charger, 'min_discharging_power', 0.0), 0.0), 0.0)
                if uncovered + 1.0e-9 >= min_dis_kw * step_hours:
                    target_kw = max(-max_dis_kw, -uncovered / step_hours)
                    target_action = self._charger_action_from_power_kw(charger, target_kw)
                    v2b_kwh = max(-self._feasible_charger_power_kw(charger, target_action, target_kw), 0.0) * step_hours
                    uncovered = max(uncovered - v2b_kwh, 0.0)
                    if uncovered <= 1.0e-9:
                        return True

        return uncovered <= 1.0e-9

    def _deferrable_electrical_service_block_reasons(
        self,
        profile_kwh: np.ndarray,
        step: int,
        escalator_actions: Optional[Mapping[str, float]] = None,
    ) -> List[str]:
        """Inspect which electrical-service limits block a deferrable cycle start."""

        building = self.building
        total_extra_kw = self._control_step_energy_to_power_kw(float(profile_kwh[0]))
        base_total_kw, base_phase_kw = (
            self._estimate_base_power_at_step(step, escalator_actions=escalator_actions)
            if escalator_actions
            else self._estimate_base_power_at_step(step)
        )
        extra_phase_kw = self._split_unassigned_power(total_extra_kw)
        total_kw = base_total_kw + total_extra_kw
        phase_kw = {
            phase: base_phase_kw.get(phase, 0.0) + extra_phase_kw.get(phase, 0.0)
            for phase in self._current_phase_names()
        }

        total_limits = grid_availability.total_limits_at(
            building, building._electrical_service_limits.get('total', {}), step
        )
        import_limit = self._safe_scalar(total_limits.get('import_kw'), np.nan)
        tolerance = 1.0e-6

        reasons: List[str] = []
        if isfinite(import_limit) and total_kw > import_limit + tolerance:
            reasons.append('building_headroom')

        per_phase_limits = building._electrical_service_limits.get('per_phase', {})
        phase_import_exceeded = False
        for phase_name in self._current_phase_names():
            phase_total = self._safe_scalar(phase_kw.get(phase_name, 0.0), 0.0)
            phase_limits = per_phase_limits.get(phase_name, {})
            phase_import_limit = self._safe_scalar(phase_limits.get('import_kw'), np.nan)
            if isfinite(phase_import_limit) and phase_total > phase_import_limit + tolerance:
                phase_import_exceeded = True

        if phase_import_exceeded:
            reasons.append('phase_headroom')
        if not reasons:
            reasons.append('building_headroom')
        return reasons

    def _prospective_deferrable_start_power_kw(self, deferrable_appliance_actions: Optional[Mapping[str, float]]) -> float:
        if not deferrable_appliance_actions:
            return 0.0

        appliances = self.building.deferrable_appliances
        if not appliances:
            return 0.0

        appliance_by_action = {}
        for appliance in appliances:
            name = appliance.name
            appliance_by_action[name] = appliance
            appliance_by_action[f'deferrable_appliance_{name}'] = appliance

        prospective_energy_kwh = 0.0

        for action_name, action in deferrable_appliance_actions.items():
            key = action_name if type(action_name) is str else str(action_name)
            appliance = appliance_by_action.get(key)
            if appliance is None:
                continue
            if (
                type(appliance) is DeferrableAppliance
                and 'preview_start_energy_kwh' not in appliance.__dict__
                and 'preview_start_profile_kwh' not in appliance.__dict__
                and '_is_start_command' not in appliance.__dict__
                and '_update_cycle_states' not in appliance.__dict__
            ):
                scalar = self._safe_scalar(action, nan)
                if not (isfinite(scalar) and scalar > appliance.trigger_threshold):
                    appliance._update_cycle_states()
                    continue
            prospective_energy_kwh += self._safe_scalar(appliance.preview_start_energy_kwh(action), 0.0)

        return prospective_energy_kwh / self._step_hours()

    def _estimate_non_controllable_base_power(
        self,
        deferrable_appliance_actions: Optional[Mapping[str, float]] = None,
        escalator_actions: Optional[Mapping[str, float]] = None,
    ) -> Tuple[float, Dict[str, float]]:
        building = self.building

        if building.power_outage:
            if getattr(building, '_electrical_service_mode', 'single_phase') == 'three_phase':
                return 0.0, {'L1': 0.0, 'L2': 0.0, 'L3': 0.0}
            return 0.0, {'L1': 0.0}

        t = building.time_step
        int_t = type(t) is int and t >= 0
        b_dict = getattr(building, '__dict__', None) if (int_t and _is_standard_building_series(type(building))) else None

        ratio = getattr(building, 'time_step_ratio', None)
        ratio = 1.0 if ratio in (None, 0) else float(ratio)
        step_hours = self._step_hours()

        temp_series = building.weather.outdoor_dry_bulb_temperature
        if (
            int_t
            and type(temp_series) is np.ndarray
            and temp_series.ndim == 1
            and temp_series.dtype.kind in _NUMERIC_KINDS
            and t < len(temp_series)
        ):
            temp_val = float(temp_series[t])
            temperature = temp_val if isfinite(temp_val) else 0.0
        else:
            temperature = self._safe_index(temp_series, t, 0.0)

        cooling_demand = (
            self._read_building_series_at(
                b_dict, '_Building__energy_from_cooling_device', 'energy_from_cooling_device', t
            ) * ratio
            + self._storage_charging_energy(building.cooling_storage, t)
        )
        cooling_energy = self._safe_scalar(
            building.cooling_device.get_input_power(cooling_demand, temperature, heating=False),
            0.0,
        )
        cooling_kw = cooling_energy / step_hours

        heating_demand = (
            self._read_building_series_at(
                b_dict, '_Building__energy_from_heating_device', 'energy_from_heating_device', t
            ) * ratio
            + self._storage_charging_energy(building.heating_storage, t)
        )
        heating_device = building.heating_device
        if isinstance(heating_device, HeatPump):
            heating_energy = self._safe_scalar(
                heating_device.get_input_power(heating_demand, temperature, heating=True),
                0.0,
            )
        else:
            heating_energy = self._safe_scalar(heating_device.get_input_power(heating_demand), 0.0)
        heating_kw = heating_energy / step_hours

        dhw_demand = (
            self._read_building_series_at(
                b_dict, '_Building__energy_from_dhw_device', 'energy_from_dhw_device', t
            ) * ratio
            + self._storage_charging_energy(building.dhw_storage, t)
        )
        dhw_device = building.dhw_device
        if isinstance(dhw_device, HeatPump):
            dhw_energy = self._safe_scalar(dhw_device.get_input_power(dhw_demand, temperature, heating=True), 0.0)
        else:
            dhw_energy = self._safe_scalar(dhw_device.get_input_power(dhw_demand), 0.0)
        dhw_kw = dhw_energy / step_hours

        non_shiftable_energy = (
            self._read_building_series_at(
                b_dict, '_Building__energy_to_non_shiftable_load', 'energy_to_non_shiftable_load', t
            ) * ratio
        )
        non_shiftable_kw = non_shiftable_energy / step_hours
        solar_kw = self._read_building_series_at(b_dict, '_Building__solar_generation', 'solar_generation', t) / step_hours

        deferrable_kw = 0
        appliances = building.deferrable_appliances
        if appliances:
            for appliance in appliances:
                deferrable_kw += self._electric_device_consumption_at(appliance, t) / step_hours
        if deferrable_appliance_actions or '_prospective_deferrable_start_power_kw' in self.__dict__:
            deferrable_kw += self._prospective_deferrable_start_power_kw(deferrable_appliance_actions)
        else:
            deferrable_kw += 0.0

        if building.escalators or '_escalator_power_kw' in self.__dict__:
            escalator_kw = self._escalator_power_kw(t, escalator_actions)
        else:
            escalator_kw = 0.0

        base_total_kw = cooling_kw + heating_kw + dhw_kw + non_shiftable_kw + solar_kw + deferrable_kw + escalator_kw
        base_phase_kw = self._split_unassigned_power(base_total_kw)

        return float(base_total_kw), base_phase_kw

    def _charger_requested_power_kw(self, charger, action: float) -> float:
        if action is None:
            return 0.0

        if (
            type(charger) is Charger
            and 'get_requested_power_kw' not in charger.__dict__
            and '_signed_power_from_action' not in charger.__dict__
            and '_deadband_power_kw' not in charger.__dict__
        ):
            try:
                action_val = float(action)
            except (TypeError, ValueError):
                return 0.0
            if action_val > 1.0:
                action_val = 1.0
            elif action_val < -1.0:
                action_val = -1.0
            if not isfinite(action_val):
                return 0.0
            if action_val > 0.0:
                max_p = max(float(charger.max_charging_power), 0.0)
                min_p = max(min(float(charger.min_charging_power), max_p), 0.0)
                if max_p <= 0.0:
                    return 0.0
                req = action_val * max_p
                if req + _FLOAT32_EPS * max_p < min_p:
                    return 0.0
                res = min(max(req, min_p), max_p)
                return res if isfinite(res) else 0.0
            if action_val < 0.0:
                max_p = max(float(charger.max_discharging_power), 0.0)
                min_p = max(min(float(charger.min_discharging_power), max_p), 0.0)
                if max_p <= 0.0:
                    return -0.0
                req = (-action_val) * max_p
                if req + _FLOAT32_EPS * max_p < min_p:
                    return -0.0
                res = -min(max(req, min_p), max_p)
                return res if isfinite(res) else 0.0
            return 0.0

        charger_request = getattr(charger, 'get_requested_power_kw', None)
        if callable(charger_request):
            return self._safe_scalar(charger_request(action), 0.0)

        action = clip_scalar(self._safe_scalar(action, 0.0), -1.0, 1.0)
        if action > 0.0:
            max_power = self._safe_scalar(getattr(charger, 'max_charging_power', 0.0), 0.0)
            min_power = self._safe_scalar(getattr(charger, 'min_charging_power', 0.0), 0.0)
            request = action * max_power if max_power > 0.0 else 0.0
            return request if request >= min(min_power, max_power) else 0.0
        if action < 0.0:
            max_power = self._safe_scalar(getattr(charger, 'max_discharging_power', 0.0), 0.0)
            min_power = self._safe_scalar(getattr(charger, 'min_discharging_power', 0.0), 0.0)
            request = abs(action) * max_power if max_power > 0.0 else 0.0
            return -request if request >= min(min_power, max_power) else 0.0
        return 0.0

    def _feasible_charger_power_kw(self, charger, action: float, requested_power_kw: float) -> float:
        """`requested_power_kw` limited to what the charger can draw at this step: zero without an EV, and the
        connected EV battery's energy to full or available energy otherwise."""

        if (
            type(charger) is Charger
            and 'preview_power_kw' not in charger.__dict__
            and '_signed_power_from_action' not in charger.__dict__
            and '_deadband_power_kw' not in charger.__dict__
        ):
            if requested_power_kw == 0.0:
                return requested_power_kw
            if charger.connected_electric_vehicle is None:
                return 0.0

        preview = getattr(charger, 'preview_power_kw', None)
        if not callable(preview):
            return requested_power_kw

        return self._limit_request(requested_power_kw, self._safe_scalar(preview(action), 0.0))

    def _feasible_storage_power_kw(self, requested_power_kw: float) -> float:
        """`requested_power_kw` limited by the battery's power curves, capacity and depth of discharge."""

        if requested_power_kw == 0.0:
            return requested_power_kw

        building = self.building
        storage = building.electrical_storage
        preview = getattr(storage, 'preview_charge', None)
        if not callable(preview) or abs(requested_power_kw) <= 0.0:
            return requested_power_kw

        seconds = float(building.seconds_per_time_step)
        if seconds < 0.0:
            seconds = 0.0
        raw_hours = seconds / 3600.0
        step_hours = 1.0e-12 if raw_hours < 1.0e-12 else raw_hours
        energy_kwh = float(requested_power_kw) * raw_hours
        ratio = getattr(storage, 'time_step_ratio', None)
        ratio_f = 1.0 if ratio in (None, 0) else float(ratio)
        feasible_kwh = self._safe_scalar(preview(energy_kwh / ratio_f), 0.0) * ratio_f
        return self._limit_request(requested_power_kw, feasible_kwh / step_hours)

    @staticmethod
    def _limit_request(requested_power_kw: float, feasible_power_kw: float) -> float:
        """The request limited to the feasible power in the same direction.

        A feasible power within a relative 1e-9 of the request is the request itself: the round trip through
        the device's energy and efficiency conversions only rounds it.
        """

        if requested_power_kw >= 0.0:
            feasible_power_kw = max(feasible_power_kw, 0.0)
        else:
            feasible_power_kw = min(feasible_power_kw, 0.0)

        if abs(feasible_power_kw) >= abs(requested_power_kw) * (1.0 - 1.0e-9):
            return requested_power_kw

        return feasible_power_kw

    @staticmethod
    def _allocated_target_kw(requested_kw: float, feasible_kw: float, scale: float) -> float:
        """Power to command after allocation when headroom went to `feasible_kw` instead of `requested_kw`.

        A request the device can serve in full is scaled as before. A request the device limits is passed on
        unchanged when the allocation does not curtail it, so the device applies its own limit and reports it,
        and is otherwise commanded at the curtailed feasible power.
        """

        if feasible_kw == requested_kw:
            return requested_kw * scale
        if scale >= 1.0 - 1.0e-9:
            return requested_kw

        return feasible_kw * scale

    def _charger_action_from_power_kw(self, charger, target_power_kw: float) -> float:
        if type(target_power_kw) is float:
            if not isfinite(target_power_kw) or target_power_kw == 0.0:
                return 0.0
        else:
            target_power_kw = self._safe_scalar(target_power_kw, 0.0)
            if target_power_kw == 0.0:
                return 0.0

        if target_power_kw > 0.0:
            raw_max = getattr(charger, 'max_charging_power', 0.0)
            max_power = (raw_max if isfinite(raw_max) else 0.0) if type(raw_max) is float else self._safe_scalar(raw_max, 0.0)
            if max_power <= 0.0:
                return 0.0
            raw_min = getattr(charger, 'min_charging_power', 0.0)
            min_power = (raw_min if isfinite(raw_min) else 0.0) if type(raw_min) is float else self._safe_scalar(raw_min, 0.0)
            if min_power > 0.0:
                if target_power_kw < min_power - 1.0e-9:
                    return 0.0
                if target_power_kw < min_power:
                    target_power_kw = min_power
            ratio = target_power_kw / max_power
            return 1.0 if ratio > 1.0 else (0.0 if ratio <= 0.0 else ratio)

        raw_max = getattr(charger, 'max_discharging_power', 0.0)
        max_power = (raw_max if isfinite(raw_max) else 0.0) if type(raw_max) is float else self._safe_scalar(raw_max, 0.0)
        if max_power <= 0.0:
            return 0.0
        raw_min = getattr(charger, 'min_discharging_power', 0.0)
        min_power = (raw_min if isfinite(raw_min) else 0.0) if type(raw_min) is float else self._safe_scalar(raw_min, 0.0)
        requested = -target_power_kw
        if min_power > 0.0:
            if requested < min_power - 1.0e-9:
                return 0.0
            if requested < min_power:
                requested = min_power
        ratio = requested / max_power
        return -(1.0 if ratio > 1.0 else (0.0 if ratio <= 0.0 else ratio))

    def _storage_requested_power_kw(self, action: Optional[float]) -> float:
        if action is None:
            return 0.0
        if type(action) is float:
            action_val = action if isfinite(action) else 0.0
        else:
            action_val = self._safe_scalar(action, 0.0)
        if action_val > 1.0:
            action_val = 1.0
        elif action_val < -1.0:
            action_val = -1.0
        raw_nom = getattr(self.building.electrical_storage, 'nominal_power', 0.0)
        nominal_power = (raw_nom if isfinite(raw_nom) else 0.0) if type(raw_nom) is float else self._safe_scalar(raw_nom, 0.0)
        return action_val * nominal_power if nominal_power > 0.0 else 0.0

    def _storage_action_from_power_kw(self, target_power_kw: float) -> float:
        raw_nom = getattr(self.building.electrical_storage, 'nominal_power', 0.0)
        nominal_power = (raw_nom if isfinite(raw_nom) else 0.0) if type(raw_nom) is float else self._safe_scalar(raw_nom, 0.0)
        if nominal_power <= 0.0:
            return 0.0
        ratio = target_power_kw / nominal_power
        if ratio > 1.0:
            return 1.0
        if ratio < -1.0:
            return -1.0
        return float(ratio)

    def _electrical_service_violation_kw(
        self,
        total_kw: float,
        phase_kw: Mapping[str, float],
        total_limits: Mapping[str, float],
        per_phase_limits: Mapping[str, Mapping[str, float]],
        phase_names: List[str],
    ) -> float:
        # Retain the internal audit entry point; the formula lives with allocation.
        return electrical_service_violation_kw(
            total_kw, phase_kw, total_limits, per_phase_limits, phase_names)

    def _apply_legacy_charging_constraints(self, actions: Optional[Mapping[str, float]]) -> Optional[Mapping[str, float]]:
        building = self.building

        if not actions:
            building._set_default_charging_headroom()
            return actions

        positive_requests = {}
        raw_requests = {}
        scales = {}
        for charger_id, action in actions.items():
            if action is None or action <= 0.0:
                continue
            charger = building._charger_lookup.get(charger_id)
            if charger is None:
                continue
            requested_power = max(self._charger_requested_power_kw(charger, action), 0.0)
            raw_requests[charger_id] = requested_power
            # A request the charger cannot draw takes no share of the limit (#231).
            requested_power = self._feasible_charger_power_kw(charger, action, requested_power)
            if requested_power <= 0.0:
                continue
            positive_requests[charger_id] = requested_power
            scales[charger_id] = 1.0

        violation_kw = 0.0

        if positive_requests:
            total_kw = sum(positive_requests.values())
            building_limit = building._building_charger_limit_kw
            building_limit = self._safe_scalar(building_limit, np.nan)
            if np.isfinite(building_limit) and building_limit >= 0.0 and total_kw > building_limit:
                scale = 0.0 if building_limit == 0 else building_limit / total_kw
                for charger_id in scales:
                    scales[charger_id] *= scale
                violation_kw += total_kw - building_limit

            for phase in building._phase_limits:
                limit = phase.get('limit_kw')
                limit = self._safe_scalar(limit, np.nan)
                if not np.isfinite(limit) or limit < 0.0:
                    continue
                chargers = phase.get('chargers', []) or []
                phase_sum = sum(
                    positive_requests.get(charger_id, 0.0) * scales.get(charger_id, 1.0)
                    for charger_id in chargers
                    if charger_id in positive_requests
                )
                if phase_sum > limit:
                    phase_scale = 0.0 if limit == 0 else limit / phase_sum
                    for charger_id in chargers:
                        if charger_id in scales:
                            scales[charger_id] *= phase_scale
                    violation_kw += phase_sum - limit

            scaled_positive_kw = {
                charger_id: positive_requests[charger_id] * scales.get(charger_id, 1.0)
                for charger_id in positive_requests
            }
            used_kw = sum(scaled_positive_kw.values())

            actions = dict(actions)
            for charger_id, action in list(actions.items()):
                if action is None or action <= 0.0:
                    continue
                charger = building._charger_lookup.get(charger_id)
                if charger is None:
                    continue
                max_power = getattr(charger, 'max_charging_power', 0.0) or 0.0
                if max_power <= 0.0:
                    actions[charger_id] = 0.0
                    continue
                target_kw = self._allocated_target_kw(
                    raw_requests.get(charger_id, 0.0), positive_requests.get(charger_id, 0.0),
                    scales.get(charger_id, 1.0),
                )
                actions[charger_id] = max(0.0, min(action, target_kw / max_power))

            if getattr(building, '_expose_charging_constraints', False):
                building_limit = self._safe_scalar(building._building_charger_limit_kw, np.nan)
                building_headroom = None if not np.isfinite(building_limit) else building_limit - used_kw
                phase_headroom = {}
                for phase in building._phase_limits:
                    limit = phase.get('limit_kw')
                    limit = self._safe_scalar(limit, np.nan)
                    if not np.isfinite(limit):
                        phase_headroom[phase['name']] = None
                    else:
                        used = sum(scaled_positive_kw.get(charger_id, 0.0) for charger_id in phase.get('chargers', []))
                        phase_headroom[phase['name']] = limit - used

                building._charging_constraints_state = {
                    'building_headroom_kw': building_headroom,
                    'building_export_headroom_kw': None,
                    'phase_headroom_kw': phase_headroom,
                    'phase_export_headroom_kw': {},
                    'total_power_kw': used_kw,
                    'phase_power_kw': {},
                }

            penalty_kwh = self._safe_scalar(power_kw_to_energy_kwh(violation_kw, building.seconds_per_time_step), 0.0)
            building._charging_constraint_penalty_kwh = penalty_kwh
            building._charging_constraint_last_penalty_kwh = penalty_kwh
            phase_power = {}
            if getattr(building, '_electrical_service_enabled', False):
                phase_power = dict((building._charging_constraints_state or {}).get('phase_power_kw') or {})
            building._record_charging_constraint_state(
                violation_kwh=penalty_kwh,
                total_power_kw=float((building._charging_constraints_state or {}).get('total_power_kw', used_kw)),
                phase_power_kw=phase_power,
            )

        else:
            building._set_default_charging_headroom()
            building._record_charging_constraint_state(
                violation_kwh=0.0,
                total_power_kw=0.0,
                phase_power_kw={},
            )

        return actions

    def _apply_electrical_service_constraints(
        self,
        actions: Optional[Mapping[str, float]],
        electrical_storage_action: Optional[float],
        deferrable_appliance_actions: Optional[Mapping[str, float]] = None,
        escalator_actions: Optional[Mapping[str, float]] = None,
    ) -> Tuple[Optional[Mapping[str, float]], Optional[float]]:
        building = self.building
        three_phase = getattr(building, '_electrical_service_mode', 'single_phase') == 'three_phase'
        if getattr(building, 'power_outage', False):
            # During an islanded outage there is no grid exchange, so grid service limits do not apply;
            # islanded supply limits (_outage_unserved_load_kw, downward_electrical_flexibility) govern dispatch (#504).
            zero_phase_kw = {'L1': 0.0, 'L2': 0.0, 'L3': 0.0} if three_phase else {'L1': 0.0}
            service_limits = building._electrical_service_limits
            total_limits = service_limits.get('total', {})
            if getattr(building, '_available_grid_power', None) is not None:
                total_limits = grid_availability.total_limits_at(building, total_limits, getattr(building, 'time_step', None))
            per_phase_limits = service_limits.get('per_phase', {})
            building._electrical_service_allocation = (int(getattr(building, 'time_step', 0)), 0.0)
            self._set_electrical_service_state(0.0, zero_phase_kw, total_limits, per_phase_limits, 0.0)
            return (None if actions is None else dict(actions)), electrical_storage_action

        phase_names = _THREE_PHASES if three_phase else _SINGLE_PHASE
        base_total_kw, base_phase_kw = self._estimate_non_controllable_base_power(deferrable_appliance_actions, escalator_actions)
        if len(phase_names) == 1:
            if len(base_phase_kw) != 1 or 'L1' not in base_phase_kw:
                base_phase_kw = {'L1': base_phase_kw.get('L1', 0.0)}
        elif len(base_phase_kw) != 3 or 'L1' not in base_phase_kw or 'L2' not in base_phase_kw or 'L3' not in base_phase_kw:
            base_phase_kw = {
                'L1': base_phase_kw.get('L1', 0.0),
                'L2': base_phase_kw.get('L2', 0.0),
                'L3': base_phase_kw.get('L3', 0.0),
            }

        controls = {}
        adjusted_actions = None if actions is None else dict(actions)
        raw_requests = {}
        charger_lookup = building._charger_lookup

        if actions:
            charger_phase_map = None
            for charger_id, action in actions.items():
                charger = charger_lookup.get(charger_id)
                if charger is None:
                    continue

                request_total_kw = self._charger_requested_power_kw(charger, action)
                raw_requests[charger_id] = request_total_kw
                # A request the device cannot draw takes no headroom (#231).
                request_total_kw = self._feasible_charger_power_kw(charger, action, request_total_kw)
                if abs(request_total_kw) <= 1e-9:
                    continue

                if charger_phase_map is None:
                    charger_phase_map = building._charger_phase_map
                phase_connection = charger_phase_map.get(charger_id)
                request_phase_kw = self._split_power_by_connection(request_total_kw, phase_connection)
                raw_min = (
                    getattr(charger, 'min_charging_power', 0.0)
                    if request_total_kw > 0.0
                    else getattr(charger, 'min_discharging_power', 0.0)
                )
                min_power_kw = (
                    (raw_min if isfinite(raw_min) else 0.0)
                    if type(raw_min) is float
                    else self._safe_scalar(raw_min, 0.0)
                )
                if min_power_kw > 0.0:
                    if abs(request_total_kw) < min_power_kw - 1.0e-9:
                        # End-of-charge top-off (or near-DoD bottom-off): the command already passed the
                        # charger deadband and battery headroom caps step-average power below min_power_kw.
                        # The charger can only run uncurtailed at feasible_kw (scale=1.0) or be shed (0.0).
                        controls[charger_id] = {
                            'request_total_kw': request_total_kw,
                            'request_phase_kw': request_phase_kw,
                            'min_power_kw': abs(request_total_kw),
                            'non_scalable': True,
                        }
                    else:
                        controls[charger_id] = {
                            'request_total_kw': request_total_kw,
                            'request_phase_kw': request_phase_kw,
                            'min_power_kw': min_power_kw,
                        }
                else:
                    controls[charger_id] = {
                        'request_total_kw': request_total_kw,
                        'request_phase_kw': request_phase_kw,
                    }

        storage_control_id = '__electrical_storage__'
        request_storage_kw = self._storage_requested_power_kw(electrical_storage_action)
        raw_requests[storage_control_id] = request_storage_kw
        request_storage_kw = self._feasible_storage_power_kw(request_storage_kw)
        if abs(request_storage_kw) > 1e-9:
            request_phase_kw = self._split_power_by_connection(request_storage_kw, building.electrical_storage_phase_connection)
            controls[storage_control_id] = {
                'request_total_kw': request_storage_kw,
                'request_phase_kw': request_phase_kw,
            }

        # A time-varying available grid power series lowers the total import limit at this step.
        service_limits = building._electrical_service_limits
        total_limits = service_limits.get('total', {})
        if getattr(building, '_available_grid_power', None) is not None:
            total_limits = grid_availability.total_limits_at(building, total_limits, getattr(building, 'time_step', None))
        per_phase_limits = service_limits.get('per_phase', {})
        allocation = allocate_electrical_service(
            base_total_kw, base_phase_kw, controls, total_limits, per_phase_limits, phase_names,
        )
        scales = allocation.scales
        total_kw, phase_kw = allocation.total_kw, allocation.phase_kw

        if adjusted_actions is not None:
            for charger_id in adjusted_actions:
                charger = charger_lookup.get(charger_id)
                if charger is None:
                    continue
                control = controls.get(charger_id)
                requested_kw = raw_requests.get(charger_id, 0.0)
                if control is None and abs(requested_kw) <= 1e-9:
                    adjusted_actions[charger_id] = 0.0
                    continue
                feasible_kw = 0.0 if control is None else control['request_total_kw']
                scale = scales.get(charger_id, 1.0)
                if feasible_kw == requested_kw:
                    target = requested_kw * scale
                elif scale >= 1.0 - 1.0e-9:
                    target = requested_kw
                else:
                    target = feasible_kw * scale
                adjusted_actions[charger_id] = 0.0 if target == 0.0 else self._charger_action_from_power_kw(charger, target)

        adjusted_storage_action = electrical_storage_action
        if electrical_storage_action is not None:
            control = controls.get(storage_control_id)
            requested_kw = raw_requests.get(storage_control_id, 0.0)
            if control is None and abs(requested_kw) <= 1e-9:
                storage_target = 0.0
            else:
                feasible_kw = 0.0 if control is None else control['request_total_kw']
                scale = scales.get(storage_control_id, 1.0)
                if feasible_kw == requested_kw:
                    storage_target = requested_kw * scale
                elif scale >= 1.0 - 1.0e-9:
                    storage_target = requested_kw
                else:
                    storage_target = feasible_kw * scale
            adjusted_storage_action = self._storage_action_from_power_kw(storage_target)

        violation_kw = max(allocation.requested_violation_kw, allocation.residual_violation_kw)
        # Kept with its step: the settled state of that step only (#230).
        building._electrical_service_allocation = (int(getattr(building, 'time_step', 0)), float(allocation.requested_violation_kw))
        self._set_electrical_service_state(total_kw, phase_kw, total_limits, per_phase_limits, violation_kw)

        return adjusted_actions, adjusted_storage_action

    def _set_electrical_service_state(
        self,
        total_kw: float,
        phase_kw: Mapping[str, float],
        total_limits: Mapping[str, float],
        per_phase_limits: Mapping[str, Mapping[str, float]],
        violation_kw: float,
    ):
        """Record the step's electrical-service power, headroom and violation penalty."""

        building = self.building
        three_phase = getattr(building, '_electrical_service_mode', 'single_phase') == 'three_phase'
        phase_names = _THREE_PHASES if three_phase else _SINGLE_PHASE

        raw_import = total_limits.get('import_kw') if total_limits else None
        if raw_import is None:
            building_headroom = None
        else:
            import_limit = raw_import if type(raw_import) is float else self._safe_scalar(raw_import, nan)
            building_headroom = (import_limit - total_kw) if isfinite(import_limit) else None

        raw_export = total_limits.get('export_kw') if total_limits else None
        if raw_export is None:
            building_export_headroom = None
        else:
            export_limit = raw_export if type(raw_export) is float else self._safe_scalar(raw_export, nan)
            building_export_headroom = (export_limit + total_kw) if isfinite(export_limit) else None

        if not per_phase_limits:
            if three_phase:
                phase_headroom = {'L1': None, 'L2': None, 'L3': None}
                phase_export_headroom = {'L1': None, 'L2': None, 'L3': None}
            else:
                phase_headroom = {'L1': None}
                phase_export_headroom = {'L1': None}
        else:
            phase_headroom = {}
            phase_export_headroom = {}
            for phase_name in phase_names:
                phase_limit = per_phase_limits.get(phase_name)
                if not phase_limit:
                    phase_headroom[phase_name] = None
                    phase_export_headroom[phase_name] = None
                    continue
                raw_p_imp = phase_limit.get('import_kw')
                raw_p_exp = phase_limit.get('export_kw')
                if raw_p_imp is None and raw_p_exp is None:
                    phase_headroom[phase_name] = None
                    phase_export_headroom[phase_name] = None
                    continue

                raw_pt = phase_kw.get(phase_name, 0.0)
                if type(raw_pt) is float and isfinite(raw_pt):
                    phase_total = raw_pt
                else:
                    phase_total = self._safe_scalar(raw_pt, 0.0)

                if raw_p_imp is None:
                    phase_headroom[phase_name] = None
                else:
                    phase_import_limit = raw_p_imp if type(raw_p_imp) is float else self._safe_scalar(raw_p_imp, nan)
                    phase_headroom[phase_name] = (
                        (phase_import_limit - phase_total) if isfinite(phase_import_limit) else None
                    )

                if raw_p_exp is None:
                    phase_export_headroom[phase_name] = None
                else:
                    phase_export_limit = raw_p_exp if type(raw_p_exp) is float else self._safe_scalar(raw_p_exp, nan)
                    phase_export_headroom[phase_name] = (
                        (phase_export_limit + phase_total) if isfinite(phase_export_limit) else None
                    )

        building._charging_constraints_state = {
            'building_headroom_kw': building_headroom,
            'building_export_headroom_kw': building_export_headroom,
            'phase_headroom_kw': phase_headroom,
            'phase_export_headroom_kw': phase_export_headroom,
            'total_power_kw': total_kw,
            'phase_power_kw': phase_kw,
        }

        seconds = float(building.seconds_per_time_step)
        if seconds < 0.0:
            seconds = 0.0
        raw_penalty = float(violation_kw) * (seconds / 3600.0)
        penalty_kwh = raw_penalty if isfinite(raw_penalty) else 0.0
        building._charging_constraint_penalty_kwh = penalty_kwh
        building._charging_constraint_last_penalty_kwh = penalty_kwh
        building._record_charging_constraint_state(
            violation_kwh=penalty_kwh,
            total_power_kw=float(total_kw),
            phase_power_kw=phase_kw,
        )

    def record_settled_electrical_service_state(self):
        """Record the electrical-service state from the step's settled import (#230).

        The allocation estimates the step's import before the EVs, the battery, deferrable appliances and
        escalators run. Once the step has settled, the total and per-phase power, the headroom and the
        violation are recomputed from the building's actual net consumption, so an excess that the allocation
        did not see, such as thermal storage charging, is recorded. The penalty keeps the violation the
        requested powers would have caused when it is larger.
        """

        building = self.building
        if (
            not getattr(building, '_charging_constraints_enabled', False)
            or not getattr(building, '_electrical_service_enabled', False)
        ):
            return

        t = int(building.time_step)
        allocation = getattr(building, '_electrical_service_allocation', None)
        if allocation is None or allocation[0] != t:
            # No allocation ran at this step, for example at reset: nothing settled to record.
            return

        three_phase = getattr(building, '_electrical_service_mode', 'single_phase') == 'three_phase'
        if building.power_outage:
            zero_phase_kw = {'L1': 0.0, 'L2': 0.0, 'L3': 0.0} if three_phase else {'L1': 0.0}
            service_limits = building._electrical_service_limits
            total_limits = service_limits.get('total', {})
            if getattr(building, '_available_grid_power', None) is not None:
                total_limits = grid_availability.total_limits_at(building, total_limits, t)
            per_phase_limits = service_limits.get('per_phase', {})
            self._set_electrical_service_state(0.0, zero_phase_kw, total_limits, per_phase_limits, 0.0)
            return

        phase_names = _THREE_PHASES if three_phase else _SINGLE_PHASE
        step_hours = self._step_hours()
        b_dict = (
            getattr(building, '__dict__', None)
            if (type(building.time_step) is int and t >= 0 and _is_standard_building_series(type(building)))
            else None
        )
        total_kw = self._read_building_series_at(
            b_dict, '_Building__net_electricity_consumption', 'net_electricity_consumption', t
        ) / step_hours
        storage_kw = self._safe_scalar(building.electrical_storage.electricity_consumption_at(t), 0.0) / step_hours
        assigned_kw = storage_kw
        chargers = building.electric_vehicle_chargers or ()

        if not three_phase:
            l1 = 0.0 + storage_kw
            for charger in chargers:
                arr = charger.electricity_consumption
                if type(arr) is np.ndarray and arr.ndim == 1 and arr.dtype.kind in _NUMERIC_KINDS and 0 <= t < len(arr):
                    val = float(arr[t])
                    charger_energy = val if isfinite(val) else 0.0
                else:
                    charger_energy = self._safe_index(arr, t, 0.0)
                charger_kw = charger_energy / step_hours
                assigned_kw += charger_kw
                l1 += charger_kw
            l1 += total_kw - assigned_kw
            phase_kw = {'L1': l1}
        else:
            split_mode = getattr(building, '_electrical_service_default_split', 'balanced')
            if split_mode != 'balanced':
                split_mode = str(split_mode).strip().lower()
            l1 = 0.0
            l2 = 0.0
            l3 = 0.0

            storage_conn = building.electrical_storage_phase_connection
            if storage_conn == 'L1':
                l1 += storage_kw
            elif storage_conn == 'L2':
                l2 += storage_kw
            elif storage_conn == 'L3':
                l3 += storage_kw
            elif storage_conn == 'all_phases':
                share = storage_kw / 3.0
                l1 += share
                l2 += share
                l3 += share
            elif split_mode == 'l1':
                l1 += storage_kw
            elif split_mode == 'l2':
                l2 += storage_kw
            elif split_mode == 'l3':
                l3 += storage_kw
            else:
                share = storage_kw / 3.0
                l1 += share
                l2 += share
                l3 += share

            if chargers:
                charger_phase_map = building._charger_phase_map
                for charger in chargers:
                    arr = charger.electricity_consumption
                    if type(arr) is np.ndarray and arr.ndim == 1 and arr.dtype.kind in _NUMERIC_KINDS and 0 <= t < len(arr):
                        val = float(arr[t])
                        charger_energy = val if isfinite(val) else 0.0
                    else:
                        charger_energy = self._safe_index(arr, t, 0.0)
                    charger_kw = charger_energy / step_hours
                    assigned_kw += charger_kw
                    connection = charger_phase_map.get(charger.charger_id)
                    if connection == 'L1':
                        l1 += charger_kw
                    elif connection == 'L2':
                        l2 += charger_kw
                    elif connection == 'L3':
                        l3 += charger_kw
                    elif connection == 'all_phases':
                        share = charger_kw / 3.0
                        l1 += share
                        l2 += share
                        l3 += share
                    elif split_mode == 'l1':
                        l1 += charger_kw
                    elif split_mode == 'l2':
                        l2 += charger_kw
                    elif split_mode == 'l3':
                        l3 += charger_kw
                    else:
                        share = charger_kw / 3.0
                        l1 += share
                        l2 += share
                        l3 += share

            unassigned_kw = total_kw - assigned_kw
            if split_mode == 'l1':
                l1 += unassigned_kw
            elif split_mode == 'l2':
                l2 += unassigned_kw
            elif split_mode == 'l3':
                l3 += unassigned_kw
            else:
                share = unassigned_kw / 3.0
                l1 += share
                l2 += share
                l3 += share

            phase_kw = {'L1': l1, 'L2': l2, 'L3': l3}

        service_limits = building._electrical_service_limits
        total_limits = service_limits.get('total', {})
        if getattr(building, '_available_grid_power', None) is not None:
            total_limits = grid_availability.total_limits_at(building, total_limits, t)
        per_phase_limits = service_limits.get('per_phase', {})
        settled_violation_kw = electrical_service_violation_kw(
            total_kw, phase_kw, total_limits, per_phase_limits, phase_names)
        requested_violation_kw = self._safe_scalar(allocation[1], 0.0)
        self._set_electrical_service_state(
            total_kw, phase_kw, total_limits, per_phase_limits, max(requested_violation_kw, settled_violation_kw))

    def apply_charging_constraints_to_actions(
        self,
        actions: Optional[Mapping[str, float]],
        electrical_storage_action: Optional[float] = None,
        deferrable_appliance_actions: Optional[Mapping[str, float]] = None,
        escalator_actions: Optional[Mapping[str, float]] = None,
    ) -> Tuple[Optional[Mapping[str, float]], Optional[float]]:
        """Apply configured electrical constraints and return adjusted EV/storage actions."""

        building = self.building

        building._charging_constraint_penalty_kwh = 0.0
        building._charging_constraint_last_penalty_kwh = 0.0

        if not building._charging_constraints_enabled:
            return actions, electrical_storage_action

        if getattr(building, '_electrical_service_enabled', False):
            return self._apply_electrical_service_constraints(
                actions,
                electrical_storage_action,
                deferrable_appliance_actions,
                escalator_actions,
            )

        adjusted_actions = self._apply_legacy_charging_constraints(actions)
        return adjusted_actions, electrical_storage_action


_BASE_OPS_SUSPEND_DEFERRABLE = BuildingOpsService._suspend_running_deferrable_load
_BASE_OPS_SERVE_DEFERRABLE = BuildingOpsService._serve_suspended_deferrable_load
_BASE_OPS_LIMIT_OUTAGE = BuildingOpsService._limit_outage_control_action
_BASE_OPS_OUTAGE_ORDER = BuildingOpsService._outage_supply_order
_BASE_OPS_DEFERRABLE_PROFILE = BuildingOpsService._deferrable_start_profile_kwh
_BASE_DEFERRABLE_PREVIEW_PROFILE = DeferrableAppliance.preview_start_profile_kwh
_BASE_DEFERRABLE_IS_START = DeferrableAppliance._is_start_command
_BASE_DEFERRABLE_UPDATE_CYCLES = DeferrableAppliance._update_cycle_states

