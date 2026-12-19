# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Electrical-service estimation, allocation and state recording match the pre-#496 PR2 implementation bit for bit (#496).

The reference functions below are the pre-PR2 implementations of ``electrical_limits.py``
(``_finite_scalar``, ``_compute_totals``, ``electrical_service_violation_kw``, ``_scale_scope``,
``allocate_electrical_service``) and the electrical-service methods of ``BuildingOpsService``.
Running the same trajectories and edge cases side by side must produce bit-identical
allocations, headroom states, histories, charger/storage actions and entity payloads.
"""
from __future__ import annotations

import copy
import math
import pickle
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pytest

from citylearn.base import EpisodeTracker
from citylearn.building import Building
from citylearn.citylearn import CityLearnEnv
from citylearn.electric_vehicle_charger import Charger
from citylearn.energy_model import HeatPump
from citylearn.internal import grid_availability
from citylearn.internal.building_ops import BuildingOpsService
from citylearn.internal.electrical_limits import (
    ElectricalServiceAllocation,
    PowerRequest,
    allocate_electrical_service,
    electrical_service_violation_kw,
)
from citylearn.internal.scalars import clip_scalar
from citylearn.internal.units import (
    energy_kwh_to_power_kw,
    power_kw_to_energy_kwh,
    to_dataset_resolution_energy,
)

DATASETS = Path(__file__).resolve().parents[1] / 'data' / 'datasets'


def _float_bits(value: float) -> int:
    return struct.unpack('>Q', struct.pack('>d', float(value)))[0]


def _assert_same_float_bits(actual, expected, label: str = ''):
    if actual is None and expected is None:
        return
    assert actual is not None and expected is not None, f'{label}: {actual!r} != {expected!r}'
    a = float(actual)
    e = float(expected)
    if math.isnan(e):
        assert math.isnan(a), f'{label}: expected NaN, got {a!r}'
        return
    assert _float_bits(a) == _float_bits(e), f'{label}: {a!r} (bits={_float_bits(a):#x}) != {e!r} (bits={_float_bits(e):#x})'


def _assert_same_allocation(actual: ElectricalServiceAllocation, expected: ElectricalServiceAllocation, label: str = ''):
    assert list(actual.scales.keys()) == list(expected.scales.keys()), f'{label}: scale keys differ'
    for k in expected.scales:
        _assert_same_float_bits(actual.scales[k], expected.scales[k], f'{label}.scales[{k!r}]')
    _assert_same_float_bits(actual.total_kw, expected.total_kw, f'{label}.total_kw')
    assert list(actual.phase_kw.keys()) == list(expected.phase_kw.keys()), f'{label}: phase_kw keys differ'
    for p in expected.phase_kw:
        _assert_same_float_bits(actual.phase_kw[p], expected.phase_kw[p], f'{label}.phase_kw[{p!r}]')
    _assert_same_float_bits(actual.requested_violation_kw, expected.requested_violation_kw, f'{label}.requested_violation_kw')
    _assert_same_float_bits(actual.residual_violation_kw, expected.residual_violation_kw, f'{label}.residual_violation_kw')


# ---------------------------------------------------------------------------------------------------------------------
# Pre-PR2 verbatim reference implementation of electrical_limits.py
# ---------------------------------------------------------------------------------------------------------------------

def _ref_finite_scalar(value, default: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _ref_compute_totals(
    base_total_kw: float,
    base_phase_kw: Mapping[str, float],
    controls: Mapping[str, PowerRequest],
    scales: Mapping[str, float],
) -> Tuple[float, Dict[str, float]]:
    total_kw = float(base_total_kw)
    phase_kw = {phase: float(value) for phase, value in base_phase_kw.items()}
    for control_id, control in controls.items():
        scale = scales[control_id]
        total_kw += control['request_total_kw'] * scale
        for phase_name, value in control['request_phase_kw'].items():
            phase_kw[phase_name] = phase_kw.get(phase_name, 0.0) + value * scale
    return total_kw, phase_kw


def _ref_electrical_service_violation_kw(
    total_kw: float,
    phase_kw: Mapping[str, float],
    total_limits: Mapping[str, Optional[float]],
    per_phase_limits: Mapping[str, Mapping[str, Optional[float]]],
    phase_names: Sequence[str],
) -> float:
    total_violation_kw = 0.0
    value = _ref_finite_scalar(total_kw, 0.0)
    import_limit = _ref_finite_scalar((total_limits or {}).get('import_kw'), float('nan'))
    export_limit = _ref_finite_scalar((total_limits or {}).get('export_kw'), float('nan'))
    if math.isfinite(import_limit):
        total_violation_kw += max(value - import_limit, 0.0)
    if math.isfinite(export_limit):
        total_violation_kw += max(-value - export_limit, 0.0)

    phase_violation_kw = 0.0
    for phase_name in phase_names:
        value = _ref_finite_scalar(phase_kw.get(phase_name, 0.0), 0.0)
        limits = (per_phase_limits or {}).get(phase_name, {}) or {}
        import_limit = _ref_finite_scalar(limits.get('import_kw'), float('nan'))
        export_limit = _ref_finite_scalar(limits.get('export_kw'), float('nan'))
        if math.isfinite(import_limit):
            phase_violation_kw += max(value - import_limit, 0.0)
        if math.isfinite(export_limit):
            phase_violation_kw += max(-value - export_limit, 0.0)
    return float(max(total_violation_kw, phase_violation_kw))


def _ref_scale_scope(
    current_value_kw: float,
    limit_kw: Optional[float],
    controls: Mapping[str, PowerRequest],
    scales: Dict[str, float],
    phase_name: Optional[str],
    *,
    export: bool,
) -> bool:
    limit_kw = _ref_finite_scalar(limit_kw, float('nan'))
    current_value_kw = _ref_finite_scalar(current_value_kw, 0.0)
    if not math.isfinite(limit_kw):
        return False
    magnitude_kw = max(-current_value_kw, 0.0) if export else current_value_kw
    if magnitude_kw <= limit_kw + 1.0e-9:
        return False

    relevant = []
    for control_id, control in controls.items():
        component_kw = (
            control['request_total_kw']
            if phase_name is None
            else control['request_phase_kw'].get(phase_name, 0.0)
        )
        if (component_kw < 0.0 if export else component_kw > 0.0) and scales[control_id] > 0.0:
            relevant.append((control_id, abs(component_kw)))
    if not relevant:
        return False

    current_relevant_kw = sum(scales[key] * component for key, component in relevant)
    if current_relevant_kw <= 1.0e-9:
        return False
    if export:
        fixed_kw = current_value_kw + current_relevant_kw
        allowed_kw = limit_kw + fixed_kw
    else:
        fixed_kw = current_value_kw - current_relevant_kw
        allowed_kw = limit_kw - fixed_kw
    factor = 0.0 if allowed_kw <= 0.0 else min(1.0, allowed_kw / current_relevant_kw)
    if factor >= 1.0 - 1.0e-9:
        return False
    for control_id, _ in relevant:
        scales[control_id] *= factor
    return True


def _ref_allocate_electrical_service(
    base_total_kw: float,
    base_phase_kw: Mapping[str, float],
    controls: Mapping[str, PowerRequest],
    total_limits: Mapping[str, Optional[float]],
    per_phase_limits: Mapping[str, Mapping[str, Optional[float]]],
    phase_names: Sequence[str],
) -> ElectricalServiceAllocation:
    scales = {control_id: 1.0 for control_id in controls}
    requested_total_kw, requested_phase_kw = _ref_compute_totals(base_total_kw, base_phase_kw, controls, scales)
    requested_violation_kw = _ref_electrical_service_violation_kw(
        requested_total_kw, requested_phase_kw, total_limits, per_phase_limits, phase_names
    )

    shed = set()
    while True:
        pass_changed = False
        for _ in range(64):
            changed = False
            for phase_name in (None, *phase_names):
                limits = total_limits if phase_name is None else per_phase_limits.get(phase_name, {})
                for export in (False, True):
                    total_kw, phase_kw = _ref_compute_totals(base_total_kw, base_phase_kw, controls, scales)
                    step_changed = _ref_scale_scope(
                        total_kw if phase_name is None else phase_kw.get(phase_name, 0.0),
                        limits.get('export_kw' if export else 'import_kw'),
                        controls,
                        scales,
                        phase_name,
                        export=export,
                    )
                    changed |= step_changed
                    pass_changed |= step_changed
            if not changed:
                break

        if not pass_changed:
            break

        candidates = []
        for idx, (control_id, control) in enumerate(controls.items()):
            min_kw = _ref_finite_scalar(control.get('min_power_kw'), 0.0)
            scale = scales[control_id]
            if min_kw <= 0.0 or scale <= 0.0 or scale >= 1.0:
                continue
            abs_req = abs(_ref_finite_scalar(control['request_total_kw'], 0.0))
            allocated_kw = abs_req * scale
            if allocated_kw < min_kw:
                candidates.append(((allocated_kw, abs_req, -idx), control_id))
        if not candidates:
            break

        candidates.sort(key=lambda item: item[0])
        shed.add(candidates[0][1])
        scales = {control_id: (0.0 if control_id in shed else 1.0) for control_id in controls}

    total_kw, phase_kw = _ref_compute_totals(base_total_kw, base_phase_kw, controls, scales)
    total_kw = _ref_finite_scalar(total_kw, 0.0)
    phase_kw = {phase: _ref_finite_scalar(value, 0.0) for phase, value in phase_kw.items()}
    residual_violation_kw = _ref_electrical_service_violation_kw(
        total_kw, phase_kw, total_limits, per_phase_limits, phase_names
    )
    return ElectricalServiceAllocation(scales, total_kw, phase_kw, requested_violation_kw, residual_violation_kw)


# ---------------------------------------------------------------------------------------------------------------------
# Pre-PR2 verbatim reference implementations for BuildingOpsService electrical-service methods
# ---------------------------------------------------------------------------------------------------------------------

def _ref_dataset_energy_to_control_step(self, energy_kwh: float) -> float:
    ratio = getattr(self.building, 'time_step_ratio', None)
    ratio = 1.0 if ratio in (None, 0) else float(ratio)
    return float(energy_kwh) * ratio


def _ref_control_step_energy_to_power_kw(self, energy_kwh: float) -> float:
    return energy_kwh_to_power_kw(energy_kwh, self.building.seconds_per_time_step)


def _ref_split_unassigned_power(self, power_kw: float) -> Dict[str, float]:
    building = self.building
    phase_names = self._current_phase_names()
    if len(phase_names) == 1:
        return {'L1': float(power_kw)}
    split_mode = str(getattr(building, '_electrical_service_default_split', 'balanced')).strip().lower()
    if split_mode in {'l1', 'l2', 'l3'}:
        return {phase: float(power_kw if phase.lower() == split_mode else 0.0) for phase in phase_names}
    share = float(power_kw) / len(phase_names)
    return {phase: share for phase in phase_names}


def _ref_split_power_by_connection(self, power_kw: float, phase_connection: Optional[str]) -> Dict[str, float]:
    phase_names = self._current_phase_names()
    if len(phase_names) == 1:
        return {'L1': float(power_kw)}
    if phase_connection in {'L1', 'L2', 'L3'}:
        return {phase: float(power_kw if phase == phase_connection else 0.0) for phase in phase_names}
    if phase_connection == 'all_phases':
        share = float(power_kw) / len(phase_names)
        return {phase: share for phase in phase_names}
    return _ref_split_unassigned_power(self, power_kw)


def _ref_storage_charging_energy(self, storage, step: int) -> float:
    return max(self._safe_index(storage.energy_balance, step, 0.0), 0.0)


def _ref_escalator_power_kw(self, step: int, escalator_actions: Optional[Mapping[str, float]] = None) -> float:
    building = self.building
    escalator_by_action = self._get_apply_action_cache()['escalator_by_action']
    pending = {
        escalator_by_action[name].name: action
        for name, action in (escalator_actions or {}).items()
        if name in escalator_by_action
    }
    total_kw = 0.0
    for escalator in building.escalators or []:
        if escalator.name in pending:
            total_kw += self._safe_scalar(escalator.preview_power_kw(pending[escalator.name]), 0.0)
        else:
            total_kw += _ref_control_step_energy_to_power_kw(
                self, self._safe_index(escalator.electricity_consumption, step, 0.0)
            )
    return total_kw


def _ref_prospective_deferrable_start_power_kw(self, deferrable_appliance_actions: Optional[Mapping[str, float]]) -> float:
    if not deferrable_appliance_actions:
        return 0.0
    prospective_energy_kwh = 0.0
    for action_name, action in deferrable_appliance_actions.items():
        appliance = self._find_deferrable_appliance(action_name)
        if appliance is not None:
            prospective_energy_kwh += self._safe_scalar(appliance.preview_start_energy_kwh(action), 0.0)
    return _ref_control_step_energy_to_power_kw(self, prospective_energy_kwh)


def _ref_estimate_non_controllable_base_power(
    self,
    deferrable_appliance_actions: Optional[Mapping[str, float]] = None,
    escalator_actions: Optional[Mapping[str, float]] = None,
) -> Tuple[float, Dict[str, float]]:
    building = self.building
    t = building.time_step
    phase_names = self._current_phase_names()
    if building.power_outage:
        return 0.0, {phase: 0.0 for phase in phase_names}

    temperature = self._safe_index(building.weather.outdoor_dry_bulb_temperature, t, 0.0)
    cooling_demand = _ref_dataset_energy_to_control_step(
        self, self._safe_index(building.energy_from_cooling_device, t, 0.0)
    ) + _ref_storage_charging_energy(self, building.cooling_storage, t)
    cooling_energy = self._safe_scalar(
        building.cooling_device.get_input_power(cooling_demand, temperature, heating=False), 0.0
    )
    cooling_kw = _ref_control_step_energy_to_power_kw(self, cooling_energy)

    heating_demand = _ref_dataset_energy_to_control_step(
        self, self._safe_index(building.energy_from_heating_device, t, 0.0)
    ) + _ref_storage_charging_energy(self, building.heating_storage, t)
    if isinstance(building.heating_device, HeatPump):
        heating_energy = self._safe_scalar(
            building.heating_device.get_input_power(heating_demand, temperature, heating=True), 0.0
        )
    else:
        heating_energy = self._safe_scalar(building.heating_device.get_input_power(heating_demand), 0.0)
    heating_kw = _ref_control_step_energy_to_power_kw(self, heating_energy)

    dhw_demand = _ref_dataset_energy_to_control_step(
        self, self._safe_index(building.energy_from_dhw_device, t, 0.0)
    ) + _ref_storage_charging_energy(self, building.dhw_storage, t)
    if isinstance(building.dhw_device, HeatPump):
        dhw_energy = self._safe_scalar(
            building.dhw_device.get_input_power(dhw_demand, temperature, heating=True), 0.0
        )
    else:
        dhw_energy = self._safe_scalar(building.dhw_device.get_input_power(dhw_demand), 0.0)
    dhw_kw = _ref_control_step_energy_to_power_kw(self, dhw_energy)

    non_shiftable_energy = _ref_dataset_energy_to_control_step(
        self, self._safe_index(building.energy_to_non_shiftable_load, t, 0.0)
    )
    non_shiftable_kw = _ref_control_step_energy_to_power_kw(self, non_shiftable_energy)
    solar_kw = _ref_control_step_energy_to_power_kw(self, self._safe_index(building.solar_generation, t, 0.0))
    deferrable_kw = sum(
        _ref_control_step_energy_to_power_kw(self, self._safe_index(appliance.electricity_consumption, t, 0.0))
        for appliance in building.deferrable_appliances or []
    )
    deferrable_kw += _ref_prospective_deferrable_start_power_kw(self, deferrable_appliance_actions)
    escalator_kw = _ref_escalator_power_kw(self, t, escalator_actions)

    base_total_kw = cooling_kw + heating_kw + dhw_kw + non_shiftable_kw + solar_kw + deferrable_kw + escalator_kw
    base_phase_kw = _ref_split_unassigned_power(self, base_total_kw)
    return float(base_total_kw), base_phase_kw


def _ref_charger_requested_power_kw(self, charger, action: float) -> float:
    if action is None:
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


def _ref_feasible_charger_power_kw(self, charger, action: float, requested_power_kw: float) -> float:
    preview = getattr(charger, 'preview_power_kw', None)
    if not callable(preview):
        return requested_power_kw
    return self._limit_request(requested_power_kw, self._safe_scalar(preview(action), 0.0))


def _ref_feasible_storage_power_kw(self, requested_power_kw: float) -> float:
    building = self.building
    storage = building.electrical_storage
    preview = getattr(storage, 'preview_charge', None)
    if not callable(preview) or abs(requested_power_kw) <= 0.0:
        return requested_power_kw
    energy_kwh = power_kw_to_energy_kwh(requested_power_kw, building.seconds_per_time_step)
    ratio = getattr(storage, 'time_step_ratio', None)
    feasible_kwh = self._safe_scalar(preview(to_dataset_resolution_energy(energy_kwh, ratio)), 0.0)
    feasible_kwh *= 1.0 if ratio in (None, 0) else float(ratio)
    return self._limit_request(requested_power_kw, _ref_control_step_energy_to_power_kw(self, feasible_kwh))


def _ref_charger_action_from_power_kw(self, charger, target_power_kw: float) -> float:
    target_power_kw = self._safe_scalar(target_power_kw, 0.0)
    if target_power_kw > 0.0:
        max_power = self._safe_scalar(getattr(charger, 'max_charging_power', 0.0), 0.0)
        min_power = self._safe_scalar(getattr(charger, 'min_charging_power', 0.0), 0.0)
        if max_power <= 0.0:
            return 0.0
        if min_power > 0.0 and target_power_kw < min_power:
            return 0.0
        return clip_scalar(target_power_kw / max_power, 0.0, 1.0)
    if target_power_kw < 0.0:
        max_power = self._safe_scalar(getattr(charger, 'max_discharging_power', 0.0), 0.0)
        min_power = self._safe_scalar(getattr(charger, 'min_discharging_power', 0.0), 0.0)
        requested = abs(target_power_kw)
        if max_power <= 0.0:
            return 0.0
        if min_power > 0.0 and requested < min_power:
            return 0.0
        return -clip_scalar(requested / max_power, 0.0, 1.0)
    return 0.0


def _ref_storage_requested_power_kw(self, action: Optional[float]) -> float:
    building = self.building
    if action is None:
        return 0.0
    action = clip_scalar(self._safe_scalar(action, 0.0), -1.0, 1.0)
    nominal_power = self._safe_scalar(getattr(building.electrical_storage, 'nominal_power', 0.0), 0.0)
    return action * nominal_power if nominal_power > 0.0 else 0.0


def _ref_storage_action_from_power_kw(self, target_power_kw: float) -> float:
    building = self.building
    nominal_power = self._safe_scalar(getattr(building.electrical_storage, 'nominal_power', 0.0), 0.0)
    if nominal_power <= 0.0:
        return 0.0
    return clip_scalar(target_power_kw / nominal_power, -1.0, 1.0)


def _ref_set_electrical_service_state(
    self,
    total_kw: float,
    phase_kw: Mapping[str, float],
    total_limits: Mapping[str, float],
    per_phase_limits: Mapping[str, Mapping[str, float]],
    violation_kw: float,
):
    building = self.building
    phase_names = self._current_phase_names()
    import_limit = self._safe_scalar(total_limits.get('import_kw'), np.nan)
    export_limit = self._safe_scalar(total_limits.get('export_kw'), np.nan)
    phase_headroom = {}
    phase_export_headroom = {}
    for phase_name in phase_names:
        phase_total = self._safe_scalar(phase_kw.get(phase_name, 0.0), 0.0)
        phase_limit = per_phase_limits.get(phase_name, {})
        phase_import_limit = self._safe_scalar(phase_limit.get('import_kw'), np.nan)
        phase_export_limit = self._safe_scalar(phase_limit.get('export_kw'), np.nan)
        phase_headroom[phase_name] = None if not np.isfinite(phase_import_limit) else (phase_import_limit - phase_total)
        phase_export_headroom[phase_name] = None if not np.isfinite(phase_export_limit) else (phase_export_limit + phase_total)

    building_headroom = None if not np.isfinite(import_limit) else (import_limit - total_kw)
    building_export_headroom = None if not np.isfinite(export_limit) else (export_limit + total_kw)
    building._charging_constraints_state = {
        'building_headroom_kw': building_headroom,
        'building_export_headroom_kw': building_export_headroom,
        'phase_headroom_kw': phase_headroom,
        'phase_export_headroom_kw': phase_export_headroom,
        'total_power_kw': total_kw,
        'phase_power_kw': phase_kw,
    }
    penalty_kwh = self._safe_scalar(power_kw_to_energy_kwh(violation_kw, building.seconds_per_time_step), 0.0)
    building._charging_constraint_penalty_kwh = penalty_kwh
    building._charging_constraint_last_penalty_kwh = penalty_kwh
    building._record_charging_constraint_state(
        violation_kwh=penalty_kwh,
        total_power_kw=float(total_kw),
        phase_power_kw=phase_kw,
    )


def _ref_apply_electrical_service_constraints(
    self,
    actions: Optional[Mapping[str, float]],
    electrical_storage_action: Optional[float],
    deferrable_appliance_actions: Optional[Mapping[str, float]] = None,
    escalator_actions: Optional[Mapping[str, float]] = None,
):
    building = self.building
    phase_names = self._current_phase_names()
    if getattr(building, 'power_outage', False):
        zero_phase_kw = {phase: 0.0 for phase in phase_names}
        total_limits = grid_availability.total_limits_at(
            building, building._electrical_service_limits.get('total', {}), getattr(building, 'time_step', None)
        )
        per_phase_limits = building._electrical_service_limits.get('per_phase', {})
        building._electrical_service_allocation = (int(getattr(building, 'time_step', 0)), 0.0)
        _ref_set_electrical_service_state(self, 0.0, zero_phase_kw, total_limits, per_phase_limits, 0.0)
        return (None if actions is None else dict(actions)), electrical_storage_action

    base_total_kw, base_phase_kw = _ref_estimate_non_controllable_base_power(
        self, deferrable_appliance_actions, escalator_actions
    )
    base_phase_kw = {phase: base_phase_kw.get(phase, 0.0) for phase in phase_names}
    controls = {}
    adjusted_actions = None if actions is None else dict(actions)
    raw_requests = {}
    for charger_id, action in (actions or {}).items():
        charger = building._charger_lookup.get(charger_id)
        if charger is None:
            continue
        request_total_kw = _ref_charger_requested_power_kw(self, charger, action)
        raw_requests[charger_id] = request_total_kw
        request_total_kw = _ref_feasible_charger_power_kw(self, charger, action, request_total_kw)
        if abs(request_total_kw) <= 1e-9:
            continue
        phase_connection = building._charger_phase_map.get(charger_id)
        request_phase_kw = _ref_split_power_by_connection(self, request_total_kw, phase_connection)
        min_power_kw = self._safe_scalar(
            getattr(charger, 'min_charging_power', 0.0)
            if request_total_kw > 0.0
            else getattr(charger, 'min_discharging_power', 0.0),
            0.0,
        )
        control = {'request_total_kw': request_total_kw, 'request_phase_kw': request_phase_kw}
        if min_power_kw > 0.0:
            control['min_power_kw'] = min_power_kw
        controls[charger_id] = control

    storage_control_id = '__electrical_storage__'
    request_storage_kw = _ref_storage_requested_power_kw(self, electrical_storage_action)
    raw_requests[storage_control_id] = request_storage_kw
    request_storage_kw = _ref_feasible_storage_power_kw(self, request_storage_kw)
    if abs(request_storage_kw) > 1e-9:
        request_phase_kw = _ref_split_power_by_connection(
            self, request_storage_kw, building.electrical_storage_phase_connection
        )
        controls[storage_control_id] = {'request_total_kw': request_storage_kw, 'request_phase_kw': request_phase_kw}

    total_limits = grid_availability.total_limits_at(
        building, building._electrical_service_limits.get('total', {}), getattr(building, 'time_step', None)
    )
    per_phase_limits = building._electrical_service_limits.get('per_phase', {})
    allocation = _ref_allocate_electrical_service(
        base_total_kw, base_phase_kw, controls, total_limits, per_phase_limits, phase_names
    )
    scales = allocation.scales
    total_kw, phase_kw = allocation.total_kw, allocation.phase_kw

    def target_kw(control_id: str) -> float:
        control = controls.get(control_id)
        feasible_kw = 0.0 if control is None else control['request_total_kw']
        requested_kw = raw_requests.get(control_id, 0.0)
        if control is None and abs(requested_kw) <= 1e-9:
            return 0.0
        return self._allocated_target_kw(requested_kw, feasible_kw, scales.get(control_id, 1.0))

    if adjusted_actions is not None:
        for charger_id in adjusted_actions:
            charger = building._charger_lookup.get(charger_id)
            if charger is None:
                continue
            adjusted_actions[charger_id] = _ref_charger_action_from_power_kw(self, charger, target_kw(charger_id))

    adjusted_storage_action = electrical_storage_action
    if electrical_storage_action is not None:
        adjusted_storage_action = _ref_storage_action_from_power_kw(self, target_kw(storage_control_id))

    violation_kw = max(allocation.requested_violation_kw, allocation.residual_violation_kw)
    building._electrical_service_allocation = (
        int(getattr(building, 'time_step', 0)),
        float(allocation.requested_violation_kw),
    )
    _ref_set_electrical_service_state(self, total_kw, phase_kw, total_limits, per_phase_limits, violation_kw)
    return adjusted_actions, adjusted_storage_action


def _ref_record_settled_electrical_service_state(self):
    building = self.building
    if (
        not getattr(building, '_charging_constraints_enabled', False)
        or not getattr(building, '_electrical_service_enabled', False)
    ):
        return
    t = int(building.time_step)
    allocation = getattr(building, '_electrical_service_allocation', None)
    if allocation is None or allocation[0] != t:
        return
    phase_names = self._current_phase_names()
    if building.power_outage:
        zero_phase_kw = {phase: 0.0 for phase in phase_names}
        total_limits = grid_availability.total_limits_at(
            building, building._electrical_service_limits.get('total', {}), t
        )
        per_phase_limits = building._electrical_service_limits.get('per_phase', {})
        _ref_set_electrical_service_state(self, 0.0, zero_phase_kw, total_limits, per_phase_limits, 0.0)
        return
    total_kw = _ref_control_step_energy_to_power_kw(
        self, self._safe_index(building.net_electricity_consumption, t, 0.0)
    )
    storage_kw = _ref_control_step_energy_to_power_kw(
        self, self._safe_scalar(building.electrical_storage.electricity_consumption_at(t), 0.0)
    )
    phase_kw = {phase: 0.0 for phase in phase_names}
    assigned_kw = storage_kw
    for phase, value in _ref_split_power_by_connection(
        self, storage_kw, building.electrical_storage_phase_connection
    ).items():
        phase_kw[phase] = phase_kw.get(phase, 0.0) + value
    for charger in building.electric_vehicle_chargers or []:
        charger_kw = _ref_control_step_energy_to_power_kw(
            self, self._safe_index(charger.electricity_consumption, t, 0.0)
        )
        assigned_kw += charger_kw
        connection = building._charger_phase_map.get(charger.charger_id)
        for phase, value in _ref_split_power_by_connection(self, charger_kw, connection).items():
            phase_kw[phase] = phase_kw.get(phase, 0.0) + value
    for phase, value in _ref_split_unassigned_power(self, total_kw - assigned_kw).items():
        phase_kw[phase] = phase_kw.get(phase, 0.0) + value
    phase_kw = {phase: phase_kw.get(phase, 0.0) for phase in phase_names}
    total_limits = grid_availability.total_limits_at(
        building, building._electrical_service_limits.get('total', {}), t
    )
    per_phase_limits = building._electrical_service_limits.get('per_phase', {})
    settled_violation_kw = _ref_electrical_service_violation_kw(
        total_kw, phase_kw, total_limits, per_phase_limits, phase_names
    )
    requested_violation_kw = self._safe_scalar(allocation[1], 0.0)
    _ref_set_electrical_service_state(
        self, total_kw, phase_kw, total_limits, per_phase_limits, max(requested_violation_kw, settled_violation_kw)
    )


def _patch_ops_to_ref(env: CityLearnEnv):
    for building in env.buildings:
        ops = building._ops_service
        ops._apply_electrical_service_constraints = _ref_apply_electrical_service_constraints.__get__(ops, BuildingOpsService)
        ops.record_settled_electrical_service_state = _ref_record_settled_electrical_service_state.__get__(ops, BuildingOpsService)
        ops._estimate_non_controllable_base_power = _ref_estimate_non_controllable_base_power.__get__(ops, BuildingOpsService)
        ops._set_electrical_service_state = _ref_set_electrical_service_state.__get__(ops, BuildingOpsService)
        ops._charger_requested_power_kw = _ref_charger_requested_power_kw.__get__(ops, BuildingOpsService)
        ops._feasible_charger_power_kw = _ref_feasible_charger_power_kw.__get__(ops, BuildingOpsService)
        ops._feasible_storage_power_kw = _ref_feasible_storage_power_kw.__get__(ops, BuildingOpsService)
        ops._charger_action_from_power_kw = _ref_charger_action_from_power_kw.__get__(ops, BuildingOpsService)
        ops._storage_requested_power_kw = _ref_storage_requested_power_kw.__get__(ops, BuildingOpsService)
        ops._storage_action_from_power_kw = _ref_storage_action_from_power_kw.__get__(ops, BuildingOpsService)


def _assert_building_states_identical(env_a: CityLearnEnv, env_b: CityLearnEnv, step: int):
    assert len(env_a.buildings) == len(env_b.buildings)
    for b_a, b_b in zip(env_a.buildings, env_b.buildings):
        assert b_a.name == b_b.name
        state_a = getattr(b_a, '_charging_constraints_state', None)
        state_b = getattr(b_b, '_charging_constraints_state', None)
        if state_a is None or state_b is None:
            assert state_a is state_b
        else:
            assert list(state_a.keys()) == list(state_b.keys())
            for k in ('building_headroom_kw', 'building_export_headroom_kw', 'total_power_kw'):
                _assert_same_float_bits(state_a[k], state_b[k], f'step {step} {b_a.name}.{k}')
            for k in ('phase_headroom_kw', 'phase_export_headroom_kw', 'phase_power_kw'):
                assert list(state_a[k].keys()) == list(state_b[k].keys())
                for p in state_a[k]:
                    _assert_same_float_bits(state_a[k][p], state_b[k][p], f'step {step} {b_a.name}.{k}[{p}]')
        _assert_same_float_bits(
            getattr(b_a, '_charging_constraint_penalty_kwh', 0.0),
            getattr(b_b, '_charging_constraint_penalty_kwh', 0.0),
            f'step {step} {b_a.name}.penalty',
        )
        np.testing.assert_array_equal(b_a.net_electricity_consumption, b_b.net_electricity_consumption)
        if hasattr(b_a, '_charging_constraint_violation_history'):
            np.testing.assert_array_equal(
                b_a._charging_constraint_violation_history, b_b._charging_constraint_violation_history
            )
            np.testing.assert_array_equal(b_a._charging_total_power_history_kw, b_b._charging_total_power_history_kw)
            for p in b_a._charging_phase_power_history_kw:
                np.testing.assert_array_equal(
                    b_a._charging_phase_power_history_kw[p], b_b._charging_phase_power_history_kw[p]
                )


# ---------------------------------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------------------------------

def test_allocate_electrical_service_bit_exact_across_edge_cases():
    rng = np.random.default_rng(42)

    # Edge cases: empty controls, signed zeros, NaN/Inf/None/string/negative limits, missing phases, multi-pass coupling.
    edge_cases = [
        (-0.0, {'L1': -0.0}, {}, {'import_kw': 0.0, 'export_kw': 0.0}, {'L1': {'import_kw': 0.0, 'export_kw': 0.0}}, ['L1']),
        (float('nan'), {'L1': float('inf')}, {}, {'import_kw': 10.0}, {'L1': {'import_kw': None}}, ['L1']),
        (1.0, {'L1': 1.0}, {'a': {'request_total_kw': -5.0, 'request_phase_kw': {'L1': -5.0}}},
         {'import_kw': None, 'export_kw': -0.5}, {}, ['L1']),
        (0.0, {'L1': 0.0, 'L2': 0.0, 'L3': 0.0},
         {'ev': {'request_total_kw': 16.0, 'request_phase_kw': {'L1': 16.0, 'L2': 0.0, 'L3': 0.0}},
          'bess': {'request_total_kw': -8.0, 'request_phase_kw': {'L1': 0.0, 'L2': -8.0, 'L3': 0.0}}},
         {'import_kw': 6.0, 'export_kw': 6.0},
         {'L1': {'import_kw': '10.0', 'export_kw': 'bad'}, 'L2': {'import_kw': 4.0, 'export_kw': 4.0}},
         ['L1', 'L2', 'L3']),
        (5.0, {}, {'c': {'request_total_kw': 3.0, 'request_phase_kw': {'L2': 3.0}}},
         {'import_kw': float('inf'), 'export_kw': float('nan')},
         {'L1': {}, 'L2': {'import_kw': 2.0}},
         ['L1', 'L2', 'L3']),
    ]

    for idx, args in enumerate(edge_cases):
        before = copy.deepcopy(args)
        actual = allocate_electrical_service(*args)
        expected = _ref_allocate_electrical_service(*args)
        assert args == before, f'edge case {idx} mutated inputs'
        _assert_same_allocation(actual, expected, f'edge[{idx}]')
        _assert_same_float_bits(
            electrical_service_violation_kw(actual.total_kw, actual.phase_kw, args[3], args[4], args[5]),
            _ref_electrical_service_violation_kw(expected.total_kw, expected.phase_kw, args[3], args[4], args[5]),
            f'edge[{idx}].violation',
        )

    # Randomized single-phase and three-phase stress (200 cases).
    for i in range(200):
        three_phase = bool(i % 2)
        phases = ['L1', 'L2', 'L3'] if three_phase else ['L1']
        base_phase = {p: float(rng.uniform(-10.0, 15.0)) for p in phases}
        base_total = sum(base_phase.values())
        n_ctrl = int(rng.integers(0, 5))
        controls = {}
        for j in range(n_ctrl):
            pw = float(rng.uniform(-12.0, 12.0))
            if three_phase:
                choice = int(rng.integers(0, 4))
                if choice == 3:
                    p_map = {p: pw / 3.0 for p in phases}
                else:
                    p_map = {p: (pw if p == phases[choice] else 0.0) for p in phases}
            else:
                p_map = {'L1': pw}
            ctrl = {'request_total_kw': pw, 'request_phase_kw': p_map}
            if rng.random() < 0.45:
                ctrl['min_power_kw'] = float(rng.uniform(0.0, min(abs(pw), 5.0)))
            controls[f'c{j}'] = ctrl

        def maybe_limit():
            r = rng.random()
            if r < 0.25:
                return None
            if r < 0.30:
                return float('inf')
            if r < 0.35:
                return 0.0
            return float(rng.uniform(0.5, 25.0))

        total_limits = {'import_kw': maybe_limit(), 'export_kw': maybe_limit()}
        per_phase_limits = (
            {}
            if rng.random() < 0.2
            else {p: {'import_kw': maybe_limit(), 'export_kw': maybe_limit()} for p in phases}
        )
        actual = allocate_electrical_service(base_total, base_phase, controls, total_limits, per_phase_limits, phases)
        expected = _ref_allocate_electrical_service(base_total, base_phase, controls, total_limits, per_phase_limits, phases)
        _assert_same_allocation(actual, expected, f'rand[{i}]')

    # Drift-detection guard: confirm a 1e-6 drift fails our bit-exact comparator.
    drifted = ElectricalServiceAllocation(
        actual.scales, actual.total_kw + 1e-6, actual.phase_kw, actual.requested_violation_kw, actual.residual_violation_kw
    )
    with pytest.raises(AssertionError):
        _assert_same_allocation(drifted, expected, 'drift_guard')


def _sample_entity_action(space, rng: np.random.Generator):
    if hasattr(space, 'spaces'):
        return {k: _sample_entity_action(v, rng) for k, v in space.spaces.items()}
    return rng.uniform(space.low, space.high).astype(space.dtype)


def test_charger_and_storage_power_helpers_bit_exact():
    dummy_building = SimpleNamespace(
        seconds_per_time_step=900,
        electrical_storage=SimpleNamespace(nominal_power=10.0),
    )
    ops = BuildingOpsService(dummy_building)
    tracker = EpisodeTracker(0, 9)
    sim = SimpleNamespace(
        electric_vehicle_charger_state=np.zeros(10, dtype='float32'),
        electric_vehicle_id=[''] * 10,
        electric_vehicle_departure_time=np.full(10, -1, dtype='int32'),
        electric_vehicle_required_soc_departure=np.zeros(10, dtype='float32'),
        electric_vehicle_estimated_arrival_time=np.full(10, -1, dtype='int32'),
        electric_vehicle_estimated_soc_arrival=np.zeros(10, dtype='float32'),
    )

    chargers = [
        Charger(
            episode_tracker=tracker,
            charger_simulation=sim,
            charger_id='c_std',
            max_charging_power=11.04,
            min_charging_power=4.14,
            max_discharging_power=7.4,
            min_discharging_power=2.0,
        ),
        Charger(
            episode_tracker=tracker,
            charger_simulation=sim,
            charger_id='c_nov2g',
            max_charging_power=7.4,
            min_charging_power=0.0,
            max_discharging_power=0.0,
            min_discharging_power=0.0,
        ),
        SimpleNamespace(max_charging_power=11.0, min_charging_power=4.0, max_discharging_power=5.0, min_discharging_power=1.0),
    ]

    class SubCharger(Charger):
        def get_requested_power_kw(self, action_value: float) -> float:
            return 42.0 if action_value else 0.0

        def preview_power_kw(self, action_value: float) -> float:
            return 21.0 if action_value else 0.0

    chargers.append(SubCharger(episode_tracker=tracker, charger_simulation=sim, charger_id='c_sub', max_charging_power=11.0))

    actions = [
        None, -float('inf'), -1.5, -1.0, -0.5, -0.2, -1e-9, -0.0, 0.0,
        1e-9, 0.2, 4.14 / 11.04, np.float32(4.14 / 11.04), 0.5, 1.0, 1.5,
        float('inf'), float('nan'), '0.5', 'bad',
    ]

    for ch in chargers:
        for act in actions:
            got_req = ops._charger_requested_power_kw(ch, act)
            ref_req = _ref_charger_requested_power_kw(ops, ch, act)
            _assert_same_float_bits(got_req, ref_req, f'req({getattr(ch, "charger_id", "ns")}, {act!r})')

            got_feas = ops._feasible_charger_power_kw(ch, act, got_req)
            ref_feas = _ref_feasible_charger_power_kw(ops, ch, act, ref_req)
            _assert_same_float_bits(got_feas, ref_feas, f'feas({getattr(ch, "charger_id", "ns")}, {act!r})')

            for target in (got_req, got_feas, -0.0, 0.0, 15.0, -15.0, float('nan')):
                got_act = ops._charger_action_from_power_kw(ch, target)
                ref_act = _ref_charger_action_from_power_kw(ops, ch, target)
                _assert_same_float_bits(got_act, ref_act, f'act({getattr(ch, "charger_id", "ns")}, {target!r})')

    # Instance-dict override on real Charger must fall back instead of bypassing.
    overridden = Charger(episode_tracker=tracker, charger_simulation=sim, charger_id='c_ovr', max_charging_power=11.0)
    overridden.get_requested_power_kw = lambda a: 9.99
    overridden.preview_power_kw = lambda a: 5.55
    _assert_same_float_bits(ops._charger_requested_power_kw(overridden, 0.5), 9.99, 'ovr.req')
    _assert_same_float_bits(ops._feasible_charger_power_kw(overridden, 0.5, 9.99), 5.55, 'ovr.feas')

    # Storage helpers including signed zeros and NaN.
    for act in actions:
        _assert_same_float_bits(ops._storage_requested_power_kw(act), _ref_storage_requested_power_kw(ops, act), f'sreq({act!r})')
    for target in (-20.0, -5.0, -0.0, 0.0, 5.0, 20.0, float('nan')):
        _assert_same_float_bits(
            ops._storage_action_from_power_kw(target),
            _ref_storage_action_from_power_kw(ops, target),
            f'sact({target!r})',
        )


@pytest.mark.parametrize(
    'dataset,steps,start_step,mode',
    [
        ('pt_rec_4', 48, 0, 'random'),
        ('citylearn_three_phase_electrical_service_demo', 48, 0, 'random'),
        ('citylearn_three_phase_dynamic_topology_demo', 30, 990, 'random'),
    ],
)
def test_trajectories_match_pre_pr2_reference_bit_for_bit(dataset, steps, start_step, mode):
    schema = str(DATASETS / dataset / 'schema.json')
    kw = dict(
        interface='entity',
        central_agent=True,
        simulation_start_time_step=start_step,
        simulation_end_time_step=start_step + steps - 1,
        episode_time_steps=steps,
        random_episode_split=False,
        rolling_episode_split=False,
        render_mode='none',
        export_kpis_on_episode_end=False,
    )
    env_new = CityLearnEnv(schema, **kw)
    env_ref = CityLearnEnv(schema, **kw)
    try:
        _patch_ops_to_ref(env_ref)
        env_new.reset(seed=0)
        env_ref.reset(seed=0)
        rng = np.random.default_rng(0)
        for step in range(steps - 1):
            action = _sample_entity_action(env_new.action_space, rng)
            obs_new, r_new, te_new, tr_new, _ = env_new.step(action)
            obs_ref, r_ref, te_ref, tr_ref, _ = env_ref.step(action)
            # Re-patch any newly added member after dynamic topology events.
            if len(env_ref.buildings) == len(env_new.buildings):
                _patch_ops_to_ref(env_ref)
            assert te_new == te_ref and tr_new == tr_ref
            np.testing.assert_array_equal(np.asarray(r_new), np.asarray(r_ref))
            for group in ('tables', 'edges'):
                assert list(obs_new[group].keys()) == list(obs_ref[group].keys())
                for k in obs_new[group]:
                    np.testing.assert_array_equal(obs_new[group][k], obs_ref[group][k])
            _assert_building_states_identical(env_new, env_ref, step)
            if te_new or tr_new:
                break
    finally:
        env_new.close()
        env_ref.close()


def test_outage_and_multi_episode_reset_match_reference():
    schema_path = DATASETS / 'pt_rec_4' / 'schema.json'
    kw = dict(
        interface='entity',
        central_agent=True,
        simulation_start_time_step=0,
        simulation_end_time_step=47,
        episode_time_steps=24,
        random_episode_split=False,
        rolling_episode_split=False,
        render_mode='none',
        export_kpis_on_episode_end=False,
    )
    env_new = CityLearnEnv(str(schema_path), **kw)
    env_ref = CityLearnEnv(str(schema_path), **kw)
    try:
        _patch_ops_to_ref(env_ref)
        rng = np.random.default_rng(7)
        for ep in range(2):
            env_new.reset(seed=ep)
            env_ref.reset(seed=ep)
            # Inject an outage window in episode 1.
            if ep == 1:
                for env in (env_new, env_ref):
                    for b in env.buildings:
                        b.simulate_power_outage = True
                        b.outage_vehicle_to_building = True
                        sig = b._Building__power_outage_signal
                        sig[6:10] = 1
            for step in range(23):
                act = _sample_entity_action(env_new.action_space, rng)
                _, r_n, te_n, tr_n, _ = env_new.step(act)
                _, r_r, te_r, tr_r, _ = env_ref.step(act)
                assert te_n == te_r and tr_n == tr_r
                np.testing.assert_array_equal(np.asarray(r_n), np.asarray(r_r))
                _assert_building_states_identical(env_new, env_ref, step)
                if te_n or tr_n:
                    break
    finally:
        env_new.close()
        env_ref.close()


def test_subclasses_proxies_slotted_and_copy_pickle():
    env = CityLearnEnv(
        str(DATASETS / 'pt_rec_4' / 'schema.json'),
        interface='entity',
        central_agent=True,
        simulation_start_time_step=0,
        simulation_end_time_step=15,
        episode_time_steps=16,
        random_episode_split=False,
        rolling_episode_split=False,
        render_mode='none',
        export_kpis_on_episode_end=False,
    )
    try:
        env.reset(seed=0)
        b = env.buildings[0]
        ops = b._ops_service

        # 1. Subclass overriding a Building series property must NOT bypass the override.
        class OverrideBuilding(Building):
            @property
            def solar_generation(self):
                return np.full(self.time_step + 1, -12.34, dtype='float32')

        override_b = copy.copy(b)
        override_b.__class__ = OverrideBuilding
        override_ops = BuildingOpsService(override_b)
        tot_got, ph_got = override_ops._estimate_non_controllable_base_power()
        tot_ref, ph_ref = _ref_estimate_non_controllable_base_power(override_ops)
        _assert_same_float_bits(tot_got, tot_ref, 'override_building.total')
        for p in ph_ref:
            _assert_same_float_bits(ph_got[p], ph_ref[p], f'override_building.{p}')

        # 2. Proxy with __getattr__ wrapping a real Building.
        class BuildingProxy:
            def __init__(self, target):
                object.__setattr__(self, '_target', target)

            def __getattr__(self, name):
                if name == 'solar_generation':
                    return np.full(self._target.time_step + 1, -7.5, dtype='float32')
                return getattr(self._target, name)

        proxy_ops = BuildingOpsService(BuildingProxy(b))
        tot_got, ph_got = proxy_ops._estimate_non_controllable_base_power()
        tot_ref, ph_ref = _ref_estimate_non_controllable_base_power(proxy_ops)
        _assert_same_float_bits(tot_got, tot_ref, 'proxy_building.total')
        for p in ph_ref:
            _assert_same_float_bits(ph_got[p], ph_ref[p], f'proxy_building.{p}')

        # 3. Slotted object (no __dict__) works without raising AttributeError.
        class SlottedStorage:
            __slots__ = ('energy_balance',)

            def __init__(self, eb):
                self.energy_balance = eb

        slotted = SlottedStorage(np.array([1.25, -0.5, float('nan')], dtype='float32'))
        _assert_same_float_bits(ops._storage_charging_energy(slotted, 0), 1.25, 'slotted[0]')
        _assert_same_float_bits(ops._storage_charging_energy(slotted, 1), 0.0, 'slotted[1]')
        _assert_same_float_bits(ops._storage_charging_energy(slotted, 2), 0.0, 'slotted[2]')
        _assert_same_float_bits(ops._storage_charging_energy(slotted, -1), 0.0, 'slotted[-1]')
        _assert_same_float_bits(ops._storage_charging_energy(slotted, 99), 0.0, 'slotted[99]')

        # 4. Pre-reset None arrays preserve exact TypeError semantics, and all split modes match reference.
        b_none = copy.copy(b)
        b_none._Building__solar_generation = None
        ops_none = BuildingOpsService(b_none)
        with pytest.raises(TypeError):
            ops_none._estimate_non_controllable_base_power()
        with pytest.raises(TypeError):
            _ref_estimate_non_controllable_base_power(ops_none)

        for mode in ('single_phase', 'three_phase'):
            for split in ('balanced', 'L1', 'l2', ' l3 ', 'unknown'):
                sb = SimpleNamespace(_electrical_service_mode=mode, _electrical_service_default_split=split)
                sops = BuildingOpsService(sb)
                for pkw in (-5.5, -0.0, 0.0, 7.25):
                    got_u = sops._split_unassigned_power(pkw)
                    ref_u = _ref_split_unassigned_power(sops, pkw)
                    assert list(got_u.keys()) == list(ref_u.keys())
                    for k in got_u:
                        _assert_same_float_bits(got_u[k], ref_u[k], f'unassigned {mode}/{split}/{pkw}/{k}')
                    for conn in (None, 'L1', 'L2', 'L3', 'all_phases', 'other'):
                        got_c = sops._split_power_by_connection(pkw, conn)
                        ref_c = _ref_split_power_by_connection(sops, pkw, conn)
                        assert list(got_c.keys()) == list(ref_c.keys())
                        for k in got_c:
                            _assert_same_float_bits(got_c[k], ref_c[k], f'conn {mode}/{split}/{pkw}/{conn}/{k}')

        # 5. Deepcopy and pickle produce identical trajectories.
        env_dc = copy.deepcopy(env)
        env_pk = pickle.loads(pickle.dumps(env))
        rng = np.random.default_rng(11)
        for step in range(5):
            act = _sample_entity_action(env.action_space, rng)
            _, r0, _, _, _ = env.step(act)
            _, r1, _, _, _ = env_dc.step(act)
            _, r2, _, _, _ = env_pk.step(act)
            np.testing.assert_array_equal(np.asarray(r0), np.asarray(r1))
            np.testing.assert_array_equal(np.asarray(r0), np.asarray(r2))
            _assert_building_states_identical(env, env_dc, step)
            _assert_building_states_identical(env, env_pk, step)
        env_dc.close()
        env_pk.close()
    finally:
        env.close()


def test_electric_device_consumption_and_deferrable_cycle_state_edge_cases():
    from citylearn.energy_model import ElectricDevice

    class CustomGetAttrDevice(ElectricDevice):
        def __getattribute__(self, name):
            if name == 'electricity_consumption':
                return np.full(5, 3.5, dtype=np.float32)
            return super().__getattribute__(name)

    tracker = SimpleNamespace(episode_time_steps=5)
    b = SimpleNamespace(
        time_step=1,
        episode_tracker=tracker,
        seconds_per_time_step=3600.0,
        time_step_ratio=1.0,
    )
    ops = BuildingOpsService(b)
    dev = CustomGetAttrDevice(nominal_power=5.0, seconds_per_time_step=3600.0)
    dev.episode_tracker = tracker
    dev.reset()
    assert ops._electric_device_consumption_at(dev, 1) == 3.5
    assert ops._electric_device_consumption_at(dev, None) == 0.0

