# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Apply-actions dispatch, building update_* and hot scalar fast paths match pre-PR3 bit for bit (#496).

The reference implementations below keep the pre-PR3 ``BuildingOpsService.apply_actions`` dispatch,
``Building._energy_from_storage`` slice/clip path, ``scalars.as_float``, ``HeatPump.get_cop``,
``HeatPump.get_max_output_power``, ``ElectricHeater.get_max_output_power``, ``ElectricHeater.get_input_power``,
``_interpolate_clamped`` and ``Battery._limit_charge_energy``. Running them side by side against the
PR3 code must produce bit-identical IEEE-754 floats, histories, observations and ``evaluate_v2()`` tables.
"""
from __future__ import annotations

import copy
import math
import pickle
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple

import numpy as np
import pytest

from citylearn.base import EpisodeTracker
from citylearn.building import Building
from citylearn.citylearn import CityLearnEnv
from citylearn.data import ZERO_DIVISION_PLACEHOLDER
from citylearn.energy_model import (
    Battery,
    ElectricDevice,
    ElectricHeater,
    HeatPump,
    StorageDevice,
    StorageTank,
    _interpolate_clamped,
    _remaining_step_budget,
)
from citylearn.internal.building_ops import BuildingOpsService
from citylearn.internal.scalars import as_float
from citylearn.internal.units import power_kw_to_energy_kwh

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
    assert _float_bits(a) == _float_bits(e), (
        f'{label}: {a!r} (bits={_float_bits(a):#x}) != {e!r} (bits={_float_bits(e):#x})'
    )


def _assert_same_array_bits(actual: np.ndarray, expected: np.ndarray, label: str = ''):
    a = np.asarray(actual)
    e = np.asarray(expected)
    assert a.shape == e.shape, f'{label}: shape {a.shape} != {e.shape}'
    assert a.dtype == e.dtype, f'{label}: dtype {a.dtype} != {e.dtype}'
    if a.dtype.kind == 'f':
        a_nan = np.isnan(a)
        e_nan = np.isnan(e)
        assert np.array_equal(a_nan, e_nan), f'{label}: NaN positions differ'
        a_view = np.where(a_nan, 0, a.view(np.uint32 if a.dtype == np.float32 else np.uint64))
        e_view = np.where(e_nan, 0, e.view(np.uint32 if e.dtype == np.float32 else np.uint64))
        assert np.array_equal(a_view, e_view), f'{label}: float bit patterns differ'
    else:
        assert np.array_equal(a, e), f'{label}: values differ'


# ---------------------------------------------------------------------------------------------------------------------
# Pre-PR3 verbatim reference helpers
# ---------------------------------------------------------------------------------------------------------------------

def _ref_as_float(value):
    if isinstance(value, np.floating) or (isinstance(value, np.ndarray) and value.ndim == 0 and value.dtype.kind == 'f'):
        return float(value)
    return value


def _ref_interpolate_clamped(curve: np.ndarray, x: float) -> float:
    curve_x = curve[0]
    curve_y = curve[1]
    x = min(max(x, float(curve_x[0])), float(curve_x[-1]))
    idx = min(len(curve_x) - 2, max(0, int(np.searchsorted(curve_x, x, side='left')) - 1))
    return curve_y[idx] + (curve_y[idx + 1] - curve_y[idx]) * (x - curve_x[idx]) / (curve_x[idx + 1] - curve_x[idx])


def _ref_heat_pump_get_cop(hp: HeatPump, outdoor_dry_bulb_temperature, heating: bool):
    if np.isscalar(outdoor_dry_bulb_temperature):
        outdoor_temperature = float(outdoor_dry_bulb_temperature)
        if heating:
            denominator = hp.target_heating_temperature - outdoor_temperature
            cop = np.nan if np.isnan(denominator) else (
                np.inf if denominator == 0.0
                else hp.efficiency * (hp.target_heating_temperature + 273.15) / denominator
            )
        else:
            denominator = outdoor_temperature - hp.target_cooling_temperature
            cop = np.nan if np.isnan(denominator) else (
                np.inf if denominator == 0.0
                else hp.efficiency * (hp.target_cooling_temperature + 273.15) / denominator
            )
        if cop < 0 or cop > 20:
            cop = 20
        return cop

    outdoor_dry_bulb_temperature = np.array(outdoor_dry_bulb_temperature)
    with np.errstate(divide='ignore', invalid='ignore'):
        if heating:
            cop = hp.efficiency * (hp.target_heating_temperature + 273.15) / (
                hp.target_heating_temperature - outdoor_dry_bulb_temperature
            )
        else:
            cop = hp.efficiency * (hp.target_cooling_temperature + 273.15) / (
                outdoor_dry_bulb_temperature - hp.target_cooling_temperature
            )
    cop = np.array(cop)
    cop[cop < 0] = 20
    cop[cop > 20] = 20
    return cop


def _ref_electric_heater_max_output(eh: ElectricHeater, max_electric_power=None, step_hours=None):
    avail = eh.available_nominal_power
    if step_hours is not None and avail is not None:
        avail = avail * float(step_hours)
    if max_electric_power is None:
        return avail * eh.efficiency
    return np.min([max_electric_power, avail], axis=0) * eh.efficiency


def _ref_electric_heater_input(eh: ElectricHeater, output_power):
    return _ref_as_float(output_power) / eh.efficiency if np.ndim(output_power) == 0 else np.array(output_power) / eh.efficiency


def _ref_battery_limit_charge_energy(battery: Battery, energy: float, energy_init: float, degraded_capacity: float) -> Tuple[float, float]:
    ratio = battery.time_step_ratio if battery.time_step_ratio not in (None, 0) else 1.0
    requested_energy = float(energy) * ratio
    step_hours = max(float(battery.seconds_per_time_step) / 3600.0, 1.0e-12)
    efficiency = battery.efficiency
    same_step_transfer = getattr(battery, '_balance_time_step', -1) == battery.time_step
    budget_energy = getattr(battery, '_step_transfer_start_energy', energy_init) if same_step_transfer else energy_init

    if requested_energy >= 0:
        max_input_power = max(float(battery.get_max_input_power(energy_init=budget_energy)), 0.0)
        max_input_energy = power_kw_to_energy_kwh(max_input_power, battery.seconds_per_time_step)
        if same_step_transfer:
            output_used = getattr(battery, '_step_transfer_output_energy', 0.0)
            max_output_energy = power_kw_to_energy_kwh(
                max(float(battery._step_share_power(False, budget_energy)), 0.0), battery.seconds_per_time_step
            ) if output_used > 0.0 else None
            max_input_energy = _remaining_step_budget(
                max_input_energy, getattr(battery, '_step_transfer_input_energy', 0.0), max_output_energy, output_used,
            )
        limited_energy = min(requested_energy, max_input_energy)
        cap_denom = max(battery.capacity, ZERO_DIVISION_PLACEHOLDER)
        if float(np.float32(degraded_capacity / cap_denom)) <= float(np.float32(energy_init / cap_denom)):
            energy_wrt_degrade = 0.0
        else:
            energy_wrt_degrade = max(degraded_capacity - energy_init, 0.0)
        degrade_rate = (
            battery.capacity_loss_coefficient * battery.capacity / (2.0 * max(degraded_capacity, ZERO_DIVISION_PLACEHOLDER))
            if battery.capacity_loss_coefficient > 0.0 else 0.0
        )
        for _ in range(2):
            efficiency = battery._validated_efficiency(battery.get_current_efficiency(abs(limited_energy) / step_hours))
            capacity_limited_energy = energy_wrt_degrade / max(efficiency**0.5 + degrade_rate, ZERO_DIVISION_PLACEHOLDER)
            limited_energy = min(requested_energy, max_input_energy, capacity_limited_energy)
        return limited_energy / ratio, efficiency

    max_output_power = max(float(battery.get_max_output_power(energy_init=budget_energy)), 0.0)
    max_output_energy = power_kw_to_energy_kwh(max_output_power, battery.seconds_per_time_step)
    if same_step_transfer:
        input_used = getattr(battery, '_step_transfer_input_energy', 0.0)
        max_input_energy = power_kw_to_energy_kwh(
            max(float(battery._step_share_power(True, budget_energy)), 0.0), battery.seconds_per_time_step
        ) if input_used > 0.0 else None
        max_output_energy = _remaining_step_budget(
            max_output_energy, getattr(battery, '_step_transfer_output_energy', 0.0), max_input_energy, input_used,
        )
    requested_output = abs(requested_energy)
    limited_output = min(requested_output, max_output_energy)
    for _ in range(2):
        efficiency = battery._validated_efficiency(battery.get_current_efficiency(limited_output / step_hours))
        soc_limit_wrt_dod = 1.0 - battery.depth_of_discharge
        minimum_energy = soc_limit_wrt_dod * battery.capacity
        dod_limited_output = max(energy_init - minimum_energy, 0.0) * efficiency**0.5
        limited_output = min(requested_output, max_output_energy, dod_limited_output)
    return -limited_output / ratio, efficiency


def _ref_apply_actions(
    ops: BuildingOpsService,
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
    """Verbatim pre-PR3 BuildingOpsService.apply_actions implementation."""
    building = ops.building
    active_action_set = set(building.active_actions)
    charger_by_id = {c.charger_id: c for c in (building.electric_vehicle_chargers or ())}
    appliance_by_action = {}
    for a in (building.deferrable_appliances or ()):
        appliance_by_action[a.name] = a
        appliance_by_action[f'deferrable_appliance_{a.name}'] = a
    escalator_by_action = {}
    for e in (building.escalators or ()):
        escalator_by_action[e.name] = e
        escalator_by_action[f'escalator_{e.name}'] = e

    suspended_deferrable_load = ops._suspend_running_deferrable_load()

    if electric_vehicle_storage_actions is not None:
        electric_vehicle_storage_actions = dict(electric_vehicle_storage_actions)

    if 'cooling_or_heating_device' in active_action_set:
        assert 'cooling_device' not in active_action_set and 'heating_device' not in active_action_set
        cooling_device_action = abs(min(cooling_or_heating_device_action, 0.0))
        heating_device_action = abs(max(cooling_or_heating_device_action, 0.0))
    else:
        assert not ('cooling_device' in active_action_set and 'heating_device' in active_action_set)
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
    if deferrable_appliance_actions is not None:
        adjusted = dict(deferrable_appliance_actions)
        reserved_energy_by_step = {}
        for action_name, action in deferrable_appliance_actions.items():
            appliance = appliance_by_action.get(str(action_name))
            if appliance is None:
                continue
            profile = ops._deferrable_start_profile_kwh(appliance, action)
            if profile.size <= 0:
                continue
            if ops._deferrable_profile_feasible(profile, reserved_energy_by_step=reserved_energy_by_step):
                current_step = int(building.time_step)
                for offset, energy_kwh in enumerate(profile):
                    step = current_step + offset
                    reserved_energy_by_step[step] = reserved_energy_by_step.get(step, 0.0) + float(energy_kwh)
            else:
                adjusted[action_name] = 0.0
        deferrable_appliance_actions = adjusted

    defer_allocation = (
        building._charging_constraints_enabled
        and getattr(building, '_electrical_service_enabled', False)
        and not building.power_outage
    )

    def allocate():
        nonlocal electric_vehicle_storage_actions, electrical_storage_action
        if building._charging_constraints_enabled:
            electric_vehicle_storage_actions, electrical_storage_action = ops.apply_charging_constraints_to_actions(
                electric_vehicle_storage_actions,
                electrical_storage_action,
                deferrable_appliance_actions,
                requested_escalator_actions,
            )
        else:
            building._charging_constraint_penalty_kwh = 0.0
            building._charging_constraint_last_penalty_kwh = 0.0

        if requested_electric_vehicle_storage_actions is not None:
            for charger_id, requested_action in requested_electric_vehicle_storage_actions.items():
                charger = charger_by_id.get(charger_id)
                if charger is None:
                    continue
                limited_action = (electric_vehicle_storage_actions or {}).get(charger_id, 0.0)
                ops._record_charger_action_feedback(charger, requested_action, limited_action)

        if requested_electrical_storage_action is not None:
            ops._record_storage_action_feedback(requested_electrical_storage_action, electrical_storage_action)

    if not defer_allocation:
        allocate()

    if requested_deferrable_appliance_actions is not None:
        for action_name, requested_action in requested_deferrable_appliance_actions.items():
            appliance = appliance_by_action.get(action_name)
            if appliance is None:
                continue
            limited_action = (deferrable_appliance_actions or {}).get(action_name, 0.0)
            ops._record_deferrable_action_feedback(appliance, requested_action, limited_action)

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
        ev_prio = []
        for charger_id, action in electric_vehicle_storage_actions.items():
            action_key = f'electric_vehicle_storage_{charger_id}'
            if action_key not in active_action_set:
                raise ValueError('This action should not be applied. Verify')
            charger = charger_by_id.get(charger_id)
            if charger is not None:
                actions[action_key] = (charger.update_connected_electric_vehicle_soc, (action,))
                ev_prio.append(action_key)
        priority_list = priority_list + ev_prio

    if deferrable_appliance_actions is not None:
        def_prio = []
        for action_name, action in deferrable_appliance_actions.items():
            action_key = f'{action_name}'
            if action_key not in active_action_set:
                raise ValueError('This action should not be applied. Verify')
            appliance = appliance_by_action.get(action_key)
            if appliance is not None:
                actions[action_key] = (appliance.start_cycle, (action,))
                def_prio.append(action_key)
        priority_list = priority_list + def_prio

    if requested_escalator_actions is not None:
        esc_prio = []
        for action_name, action in requested_escalator_actions.items():
            action_key = f'{action_name}'
            if action_key not in active_action_set:
                raise ValueError('This action should not be applied. Verify')
            escalator = escalator_by_action.get(action_key)
            if escalator is not None:
                actions[action_key] = (escalator.set_state, (action,))
                esc_prio.append(action_key)
        priority_list = priority_list + esc_prio

    if electrical_storage_action < 0.0:
        priority_list.remove('electrical_storage')
        priority_list = ['electrical_storage'] + priority_list

    for key in ['cooling', 'heating', 'dhw']:
        storage = f'{key}_storage'
        device = f'{key}_device'
        if actions[storage][1][0] < 0.0:
            si = priority_list.index(storage)
            di = priority_list.index(device)
            priority_list[si] = device
            priority_list[di] = storage

    limit_control_actions = bool(building.power_outage)
    if limit_control_actions:
        priority_list = ops._outage_supply_order(priority_list, actions)

    def run(key):
        func, args = actions[key]
        if args and (limit_control_actions or key.startswith('deferrable_appliance_') or key.startswith('escalator_')):
            original_args = args
            args = ops._limit_outage_control_action(key, func, args)
            if args != original_args:
                owner = getattr(func, '__self__', None)
                if key.startswith('electric_vehicle_storage_') and owner is not None:
                    requested = ops._safe_index(getattr(owner, 'action_feedback_requested_action_normalized', []), building.time_step, 0.0)
                    ops._record_charger_action_feedback(owner, requested, args[0])
                    ops._set_feedback_reason(owner, 'outage')
                elif key.startswith('deferrable_appliance_') and owner is not None:
                    requested = ops._safe_index(getattr(owner, 'action_feedback_last_start_requested', []), building.time_step, 0.0)
                    ops._record_deferrable_action_feedback(owner, requested, args[0])
                    ops._set_feedback_reason(owner, 'outage')
        try:
            func(*args)
            owner = getattr(func, '__self__', None)
            if key.startswith('electric_vehicle_storage_') and owner is not None:
                ops._record_charger_post_apply_feedback(owner)
            elif key == 'electrical_storage':
                ops._record_storage_post_apply_feedback()
            elif key.startswith('deferrable_appliance_') and owner is not None:
                ops._record_deferrable_post_apply_feedback(owner)
        except NotImplementedError:
            pass

    if not defer_allocation:
        for key in priority_list:
            run(key)
        ops._serve_suspended_deferrable_load(suspended_deferrable_load)
        return

    for key in priority_list:
        if key in ops._BASE_LOAD_ACTION_KEYS:
            run(key)

    allocate()
    if 'electrical_storage' in actions:
        actions['electrical_storage'] = (actions['electrical_storage'][0], (electrical_storage_action,))
    for charger_id, action in (electric_vehicle_storage_actions or {}).items():
        key = f'electric_vehicle_storage_{charger_id}'
        if key in actions:
            actions[key] = (actions[key][0], (action,))

    for key in priority_list:
        if key not in ops._BASE_LOAD_ACTION_KEYS:
            run(key)
    ops._serve_suspended_deferrable_load(suspended_deferrable_load)


def _sample_entity_action(env: CityLearnEnv, rng: np.random.Generator):
    out = {}
    for entity_type, group in env.action_space.items():
        if hasattr(group, 'low'):
            low = np.where(np.isfinite(group.low), group.low, -1.0)
            high = np.where(np.isfinite(group.high), group.high, 1.0)
            out[entity_type] = rng.uniform(low, high).astype(group.dtype)
        else:
            out[entity_type] = {}
            for name, space in group.items():
                low = np.where(np.isfinite(space.low), space.low, -1.0)
                high = np.where(np.isfinite(space.high), space.high, 1.0)
                out[entity_type][name] = rng.uniform(low, high).astype(space.dtype)
    return out


def _compare_envs_bit_identical(env_a: CityLearnEnv, env_b: CityLearnEnv, label: str):
    assert len(env_a.buildings) == len(env_b.buildings)
    for ba, bb in zip(env_a.buildings, env_b.buildings):
        assert ba.name == bb.name
        for attr in (
            'net_electricity_consumption',
            'cooling_electricity_consumption',
            'heating_electricity_consumption',
            'dhw_electricity_consumption',
            'non_shiftable_load_electricity_consumption',
            'electrical_storage_electricity_consumption',
            'energy_from_cooling_device',
            'energy_from_heating_device',
            'energy_from_dhw_device',
            'energy_to_non_shiftable_load',
            'cooling_demand',
            'heating_demand',
            'indoor_dry_bulb_temperature',
        ):
            _assert_same_array_bits(getattr(ba, attr), getattr(bb, attr), f'{label}.{ba.name}.{attr}')
        for sname in ('cooling_storage', 'heating_storage', 'dhw_storage', 'electrical_storage'):
            sa, sb = getattr(ba, sname), getattr(bb, sname)
            _assert_same_array_bits(sa.soc, sb.soc, f'{label}.{ba.name}.{sname}.soc')
            _assert_same_array_bits(sa.energy_balance, sb.energy_balance, f'{label}.{ba.name}.{sname}.energy_balance')
            _assert_same_float_bits(sa.energy_init, sb.energy_init, f'{label}.{ba.name}.{sname}.energy_init')
        for ca, cb in zip(ba.electric_vehicle_chargers or (), bb.electric_vehicle_chargers or ()):
            _assert_same_array_bits(ca.electricity_consumption, cb.electricity_consumption, f'{label}.{ba.name}.{ca.charger_id}.ec')
        for da, db in zip(ba.deferrable_appliances or (), bb.deferrable_appliances or ()):
            _assert_same_array_bits(da.electricity_consumption, db.electricity_consumption, f'{label}.{ba.name}.{da.name}.ec')
        for ev_a, ev_b in zip(env_a.electric_vehicles or (), env_b.electric_vehicles or ()):
            _assert_same_array_bits(ev_a.battery.soc, ev_b.battery.soc, f'{label}.ev.{ev_a.name}.soc')
            _assert_same_array_bits(ev_a.battery.energy_balance, ev_b.battery.energy_balance, f'{label}.ev.{ev_a.name}.eb')


def _bind_ref_apply_actions(env: CityLearnEnv):
    for b in env.buildings:
        ops = b._ops_service
        ops.apply_actions = lambda *a, _ops=ops, **kw: _ref_apply_actions(_ops, *a, **kw)


# ---------------------------------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------------------------------

def test_scalar_helpers_and_device_formulas_bit_identical():
    class _FloatSub(float):
        pass

    for val in (
        0.0, -0.0, 1.5, -3.25, float('nan'), float('inf'), float('-inf'),
        0, 1, -7, True, False, None, 'abc',
        np.float32(1.25), np.float32(-0.0), np.float32('nan'), np.float32('inf'),
        np.float64(2.5), np.float64(-0.0), np.float16(0.5),
        np.array(1.5, dtype=np.float32), np.array(-0.0, dtype=np.float64),
        np.array(3, dtype=np.int64), np.array([1.0, 2.0], dtype=np.float32),
        _FloatSub(4.2),
    ):
        actual = as_float(val)
        expected = _ref_as_float(val)
        assert type(actual) is type(expected), f'as_float({val!r}): {type(actual)} != {type(expected)}'
        if isinstance(expected, float):
            _assert_same_float_bits(actual, expected, f'as_float({val!r})')
        elif isinstance(expected, np.ndarray):
            _assert_same_array_bits(actual, expected, f'as_float({val!r})')
        else:
            assert actual is expected

    # _interpolate_clamped across 2, 3, 5, and 20 points
    curves = [
        np.array([[0.0, 1.0], [0.85, 0.95]], dtype=np.float64),
        np.array([[0.0, 0.75, 1.0], [0.98, 0.91, 0.25]], dtype=np.float64),
        np.array([[0.0, 0.3, 0.7, 0.8, 1.0], [0.87, 0.92, 0.99, 1.0, 0.96]], dtype=np.float64),
        np.vstack([np.linspace(0.0, 1.0, 20), np.linspace(0.8, 0.99, 20)]),
        np.array([[0.0, 1.0], [0.85, 0.95]], dtype=np.float32),
    ]
    xs = [-1.0, -0.0, 0.0, 0.15, 0.3, 0.5, 0.7, 0.75, 0.8, 0.95, 1.0, 2.5, float('nan'), float('inf'), float('-inf')]
    for idx, curve in enumerate(curves):
        for x in xs:
            _assert_same_float_bits(_interpolate_clamped(curve, x), _ref_interpolate_clamped(curve, x), f'interp[{idx}]({x})')

    # HeatPump & ElectricHeater scalar + array edge cases
    tracker = EpisodeTracker(0, 9)
    tracker.next_episode(10, False, False, 0)
    hp = HeatPump(
        nominal_power=6.0, efficiency=0.25, target_heating_temperature=45.0, target_cooling_temperature=8.0,
        episode_tracker=tracker, seconds_per_time_step=900, time_step_ratio=0.25,
    )
    hp.reset()
    hp.update_electricity_consumption(0.3)
    temps = [
        -10.0, 0.0, -0.0, 8.0, 20.0, 45.0, 60.0, 8.0 + 1e-12, 45.0 - 1e-12,
        np.float32(15.5), np.float64(22.3), 12, float('nan'), float('inf'), float('-inf'),
    ]
    for heating in (False, True):
        for temp in temps:
            act_cop = hp.get_cop(temp, heating)
            ref_cop = _ref_heat_pump_get_cop(hp, temp, heating)
            assert type(act_cop) is type(ref_cop), f'get_cop({temp!r}, {heating}): {type(act_cop)} != {type(ref_cop)}'
            _assert_same_float_bits(act_cop, ref_cop, f'get_cop({temp!r}, {heating})')
        arr_t = np.array([-5.0, 8.0, 20.0, 45.0, np.nan], dtype=np.float32)
        _assert_same_array_bits(hp.get_cop(arr_t, heating), _ref_heat_pump_get_cop(hp, arr_t, heating), f'get_cop_arr({heating})')

    eh = ElectricHeater(nominal_power=4.0, efficiency=0.95, episode_tracker=tracker, seconds_per_time_step=900, time_step_ratio=0.25)
    eh.reset()
    eh.update_electricity_consumption(0.25)
    for mp in (None, float('inf'), 0.0, -0.0, 1.5, 10.0, float('nan'), np.float32(2.0), np.float64(2.0), 2):
        act = eh.get_max_output_power(max_electric_power=mp)
        ref = _ref_electric_heater_max_output(eh, max_electric_power=mp)
        if isinstance(ref, np.ndarray):
            _assert_same_array_bits(act, ref, f'eh.max_out({mp!r})')
        else:
            _assert_same_float_bits(act, ref, f'eh.max_out({mp!r})')
    for op in (0.0, -0.0, 1.25, np.float32(0.75), np.float64(2.5), 3, float('nan'), np.array([1.0, 2.0], dtype=np.float32)):
        act = eh.get_input_power(op)
        ref = _ref_electric_heater_input(eh, op)
        if isinstance(ref, np.ndarray):
            _assert_same_array_bits(act, ref, f'eh.in({op!r})')
        else:
            _assert_same_float_bits(act, ref, f'eh.in({op!r})')

    # Building._energy_from_storage_at vs _energy_from_storage
    for dtype in (np.float32, np.float64):
        eb = np.array([-2.5, -0.0, 0.0, 2.5, np.nan, np.inf, -np.inf], dtype=dtype)
        fake_storage = SimpleNamespace(energy_balance=eb)
        for i in range(len(eb)):
            ref = float(Building._energy_from_storage(fake_storage, slice(i, i + 1))[0])
            act = Building._energy_from_storage_at(fake_storage, i)
            _assert_same_float_bits(act, ref, f'_energy_from_storage_at[{dtype}][{i}]')
    with pytest.raises(IndexError):
        Building._energy_from_storage_at(SimpleNamespace(energy_balance=np.array([1.0], dtype=np.float32)), 5)

    # Battery._limit_charge_energy bit-identity across charging, discharging, clipping, zero, same-step transfers
    bat = Battery(
        capacity=10.0, nominal_power=5.0, efficiency=0.9, depth_of_discharge=0.8,
        capacity_loss_coefficient=1e-4, episode_tracker=tracker, seconds_per_time_step=900,
        time_step_ratio=0.25, random_seed=0,
    )
    bat.reset()
    for e_init in (0.0, 2.0, 5.0, 9.8, 10.0):
        for req in (-8.0, -2.0, -0.1, -0.0, 0.0, 0.1, 2.0, 8.0):
            act_e, act_eff = bat._limit_charge_energy(req, e_init, 9.9)
            ref_e, ref_eff = _ref_battery_limit_charge_energy(bat, req, e_init, 9.9)
            _assert_same_float_bits(act_e, ref_e, f'bat_limit_e({e_init},{req})')
            _assert_same_float_bits(act_eff, ref_eff, f'bat_limit_eff({e_init},{req})')

    # StorageTank with and without power limits, plus non-finite rejection
    tank_unlim = StorageTank(capacity=10.0, efficiency=0.9, episode_tracker=tracker, seconds_per_time_step=900, time_step_ratio=0.25)
    tank_unlim.reset()
    tank_unlim.charge(2.0)
    tank_unlim.charge(-1.0)
    assert math.isfinite(tank_unlim.energy_init)
    with pytest.raises(ValueError, match='non-finite'):
        tank_unlim.charge(float('nan'))
    with pytest.raises(ValueError, match='non-finite'):
        tank_unlim.charge(float('inf'))

    tank_lim = StorageTank(
        capacity=10.0, efficiency=0.9, max_input_power=4.0, max_output_power=2.0,
        episode_tracker=tracker, seconds_per_time_step=900, time_step_ratio=0.25,
    )
    tank_lim.reset()
    tank_lim.charge(5.0)
    tank_lim.charge(-5.0)
    assert math.isfinite(tank_lim.energy_init)

    # Drift detection sanity check (1 ULP change must fail)
    with pytest.raises(AssertionError):
        _assert_same_float_bits(math.nextafter(1.0, 2.0), 1.0, 'drift_check')


def test_apply_actions_dispatch_parity_pt_rec_4():
    schema = str(DATASETS / 'pt_rec_4' / 'schema.json')
    kw = dict(
        interface='entity', central_agent=True,
        simulation_start_time_step=0, simulation_end_time_step=47, episode_time_steps=48,
        random_episode_split=False, rolling_episode_split=False, render_mode='none',
    )
    env_new = CityLearnEnv(schema, **kw)
    env_ref = CityLearnEnv(schema, **kw)
    _bind_ref_apply_actions(env_ref)
    env_new.reset(seed=0)
    env_ref.reset(seed=0)

    rng = np.random.default_rng(0)
    done = False
    while not done:
        action = _sample_entity_action(env_new, rng)
        o_new, r_new, te_new, tr_new, _ = env_new.step(action)
        o_ref, r_ref, te_ref, tr_ref, _ = env_ref.step(action)
        _assert_same_array_bits(np.asarray(r_new), np.asarray(r_ref), 'pt_rec_4.reward')
        assert (te_new, tr_new) == (te_ref, tr_ref)
        for tbl in o_new:
            if isinstance(o_new[tbl], dict):
                for k, v in o_new[tbl].items():
                    if isinstance(v, np.ndarray):
                        _assert_same_array_bits(v, o_ref[tbl][k], f'pt_rec_4.obs.{tbl}.{k}')
        done = te_new or tr_new

    _compare_envs_bit_identical(env_new, env_ref, 'pt_rec_4')


def test_apply_actions_dispatch_parity_three_phase_and_dynamic_topology():
    for ds_name, steps in (
        ('citylearn_three_phase_electrical_service_demo', 48),
        ('citylearn_three_phase_dynamic_topology_demo', 96),
    ):
        schema = str(DATASETS / ds_name / 'schema.json')
        kw = dict(
            interface='entity', central_agent=True,
            simulation_start_time_step=0, simulation_end_time_step=steps - 1, episode_time_steps=steps,
            random_episode_split=False, rolling_episode_split=False, render_mode='none',
        )
        env_new = CityLearnEnv(schema, **kw)
        env_ref = CityLearnEnv(schema, **kw)
        env_new.reset(seed=0)
        env_ref.reset(seed=0)
        _bind_ref_apply_actions(env_ref)

        rng = np.random.default_rng(1)
        done = False
        while not done:
            # Re-bind after dynamic topology additions so new buildings also use reference dispatch.
            _bind_ref_apply_actions(env_ref)
            action = _sample_entity_action(env_new, rng)
            _, r_new, te_new, tr_new, _ = env_new.step(action)
            _, r_ref, te_ref, tr_ref, _ = env_ref.step(action)
            _assert_same_array_bits(np.asarray(r_new), np.asarray(r_ref), f'{ds_name}.reward')
            assert (te_new, tr_new) == (te_ref, tr_ref)
            done = te_new or tr_new

        _compare_envs_bit_identical(env_new, env_ref, ds_name)


@pytest.mark.parametrize('v2b', [True, False])
def test_apply_actions_dispatch_parity_outages_and_v2b(v2b: bool):
    schema = str(DATASETS / 'pt_rec_4' / 'schema.json')
    kw = dict(
        interface='entity', central_agent=True,
        simulation_start_time_step=0, simulation_end_time_step=47, episode_time_steps=48,
        random_episode_split=False, rolling_episode_split=False, render_mode='none',
    )
    env_new = CityLearnEnv(schema, **kw)
    env_ref = CityLearnEnv(schema, **kw)
    for env in (env_new, env_ref):
        for b in env.buildings:
            b.simulate_power_outage = True
            b.outage_vehicle_to_building = v2b
            b.energy_simulation.power_outage[:] = 0
            b.energy_simulation.power_outage[10:20] = 1
            b.energy_simulation.power_outage[32:36] = 1

    _bind_ref_apply_actions(env_ref)
    rng = np.random.default_rng(2)
    for ep in range(2):
        env_new.reset(seed=ep)
        env_ref.reset(seed=ep)
        done = False
        while not done:
            action = _sample_entity_action(env_new, rng)
            _, r_new, te_new, tr_new, _ = env_new.step(action)
            _, r_ref, te_ref, tr_ref, _ = env_ref.step(action)
            _assert_same_array_bits(np.asarray(r_new), np.asarray(r_ref), f'outage_v2b={v2b}_ep={ep}.reward')
            done = te_new or tr_new
        _compare_envs_bit_identical(env_new, env_ref, f'outage_v2b={v2b}_ep={ep}')


def test_apply_actions_dispatch_parity_dynamics_building():
    schema = str(DATASETS / 'citylearn_challenge_2023_phase_2_online_evaluation_1' / 'schema.json')
    kw = dict(
        interface='entity', central_agent=True,
        simulation_start_time_step=0, simulation_end_time_step=47, episode_time_steps=48,
        random_episode_split=False, rolling_episode_split=False, render_mode='none',
    )
    env_new = CityLearnEnv(schema, **kw)
    env_ref = CityLearnEnv(schema, **kw)
    _bind_ref_apply_actions(env_ref)
    env_new.reset(seed=0)
    env_ref.reset(seed=0)

    rng = np.random.default_rng(3)
    done = False
    while not done:
        action = _sample_entity_action(env_new, rng)
        _, r_new, te_new, tr_new, _ = env_new.step(action)
        _, r_ref, te_ref, tr_ref, _ = env_ref.step(action)
        _assert_same_array_bits(np.asarray(r_new), np.asarray(r_ref), 'dynamics2023.reward')
        done = te_new or tr_new

    _compare_envs_bit_identical(env_new, env_ref, 'dynamics2023')


def test_subclasses_overrides_proxies_slotted_and_fakes(monkeypatch):
    schema = str(DATASETS / 'pt_rec_4' / 'schema.json')
    env = CityLearnEnv(
        schema, interface='entity', central_agent=True,
        simulation_start_time_step=0, simulation_end_time_step=23, episode_time_steps=24,
        random_episode_split=False, rolling_episode_split=False, render_mode='none',
    )
    env.reset(seed=0)
    b = env.buildings[0]

    # 1. Instance overrides on Building update_cooling_demand and _energy_from_storage must be honoured.
    calls = []
    b.update_cooling_demand = lambda action: calls.append(('cool_demand', action))
    orig_efs = Building._energy_from_storage
    b._energy_from_storage = lambda storage, sl: (calls.append(('efs', sl)), orig_efs(storage, sl))[1]
    b.apply_actions(electrical_storage_action=0.1)
    assert any(c[0] == 'cool_demand' for c in calls)
    assert any(c[0] == 'efs' for c in calls)
    del b.__dict__['update_cooling_demand']
    del b.__dict__['_energy_from_storage']

    # 2. Class-level monkeypatch on Building.update_cooling_demand and Battery.get_current_efficiency must be honoured.
    cls_calls = []
    monkeypatch.setattr(Building, 'update_cooling_demand', lambda self, action: cls_calls.append(('cls_cool', action)))
    orig_gce = Battery.get_current_efficiency

    def _counting_gce(self, power):
        cls_calls.append(('gce', power))
        return orig_gce(self, power)

    monkeypatch.setattr(Battery, 'get_current_efficiency', _counting_gce)
    b.apply_actions(electrical_storage_action=0.0)
    assert any(c[0] == 'cls_cool' for c in cls_calls)
    # With monkeypatched get_current_efficiency, both iterations of _limit_charge_energy must execute.
    assert sum(1 for c in cls_calls if c[0] == 'gce') >= 2
    monkeypatch.undo()

    # 3. Slotted proxy and __getattr__ proxy around Building/StorageDevice.
    class _SlottedProxy:
        __slots__ = ('_target',)

        def __init__(self, target):
            object.__setattr__(self, '_target', target)

        def __getattr__(self, name):
            return getattr(object.__getattribute__(self, '_target'), name)

        def __setattr__(self, name, value):
            setattr(object.__getattribute__(self, '_target'), name, value)

    proxy_building = _SlottedProxy(b)
    proxy_ops = BuildingOpsService(proxy_building)
    proxy_ops.apply_actions(electrical_storage_action=0.0)

    # 4. Duck-typed SimpleNamespace building fake.
    called = []
    fake = SimpleNamespace(
        active_actions=['electrical_storage'],
        electric_vehicle_chargers=[],
        deferrable_appliances=[],
        escalators=[],
        power_outage=False,
        _charging_constraints_enabled=False,
        _electrical_service_enabled=False,
        _charging_constraint_penalty_kwh=0.0,
        _charging_constraint_last_penalty_kwh=0.0,
        time_step=0,
        episode_tracker=SimpleNamespace(episode_time_steps=10),
        electrical_storage=SimpleNamespace(
            nominal_power=5.0, electricity_consumption=np.zeros(10, dtype=np.float32),
            electricity_consumption_at=lambda t: 0.0,
        ),
        seconds_per_time_step=3600,
        update_cooling_demand=lambda a: (_ for _ in ()).throw(NotImplementedError()),
        update_heating_demand=lambda a: (_ for _ in ()).throw(NotImplementedError()),
        update_energy_from_cooling_device=lambda: called.append('cd'),
        update_cooling_storage=lambda a: called.append(('cs', a)),
        update_energy_from_heating_device=lambda: called.append('hd'),
        update_heating_storage=lambda a: called.append(('hs', a)),
        update_energy_from_dhw_device=lambda: called.append('dd'),
        update_dhw_storage=lambda a: called.append(('ds', a)),
        update_non_shiftable_load=lambda: called.append('nsl'),
        update_electrical_storage=lambda a: called.append(('es', a)),
    )
    BuildingOpsService(fake).apply_actions(electrical_storage_action=-0.5)
    assert called[0] == ('es', -0.5)
    assert called[1:] == ['cd', ('cs', 0.0), 'hd', ('hs', 0.0), 'dd', ('ds', 0.0), 'nsl']

    # 5. Subclass overriding StorageDevice.energy_init and ElectricDevice._scale_electricity_consumption.
    class _CustomStorage(StorageDevice):
        @property
        def energy_init(self) -> float:
            return super().energy_init + 0.0

    tracker = EpisodeTracker(0, 5)
    tracker.next_episode(6, False, False, 0)
    cs = _CustomStorage(capacity=10.0, efficiency=0.9, episode_tracker=tracker, seconds_per_time_step=3600)
    cs.reset()
    cs.charge(1.0)
    assert cs.soc[0] > 0.0

    class _CustomElectric(ElectricDevice):
        def _scale_electricity_consumption(self, values: np.ndarray) -> np.ndarray:
            return values * 2.0

    ce = _CustomElectric(nominal_power=5.0, episode_tracker=tracker, seconds_per_time_step=3600, time_step_ratio=1.0)
    ce.reset()
    ce.update_electricity_consumption(1.5)
    _assert_same_float_bits(ce.electricity_consumption_at(0), 3.0, 'custom_scale_at')

    # 6. Invalid EV action raises ValueError.
    with pytest.raises(ValueError, match='This action should not be applied'):
        b.apply_actions(electric_vehicle_storage_actions={'nonexistent_charger': 0.5})


def test_deepcopy_pickle_and_cache_invalidation():
    schema = str(DATASETS / 'pt_rec_4' / 'schema.json')
    env = CityLearnEnv(
        schema, interface='entity', central_agent=True,
        simulation_start_time_step=0, simulation_end_time_step=35, episode_time_steps=36,
        random_episode_split=False, rolling_episode_split=False, render_mode='none',
    )
    env.reset(seed=0)
    rng = np.random.default_rng(7)
    for _ in range(10):
        env.step(_sample_entity_action(env, rng))

    env_deep = copy.deepcopy(env)
    env_pkl = pickle.loads(pickle.dumps(env))

    for _ in range(15):
        action = _sample_entity_action(env, rng)
        _, r0, _, _, _ = env.step(action)
        _, r1, _, _, _ = env_deep.step(action)
        _, r2, _, _, _ = env_pkl.step(action)
        _assert_same_array_bits(np.asarray(r0), np.asarray(r1), 'deepcopy.reward')
        _assert_same_array_bits(np.asarray(r0), np.asarray(r2), 'pickle.reward')

    _compare_envs_bit_identical(env, env_deep, 'deepcopy')
    _compare_envs_bit_identical(env, env_pkl, 'pickle')

    # Cache invalidation when action_metadata is mutated in place.
    b = env.buildings[0]
    cache_before = b._ops_service._get_apply_action_cache()
    orig_flag = b.action_metadata.get('electrical_storage', False)
    b.action_metadata['electrical_storage'] = not orig_flag
    cache_after = b._ops_service._get_apply_action_cache()
    assert cache_after is not cache_before
    assert cache_after['has_es'] is (not orig_flag)
    b.action_metadata['electrical_storage'] = orig_flag
    cache_restored = b._ops_service._get_apply_action_cache()
    assert cache_restored['has_es'] is orig_flag


def test_review_edge_cases_signed_zero_nep50_and_class_patches(monkeypatch):
    import warnings
    from citylearn.building import Building
    from citylearn.energy_model import ElectricDevice, ElectricHeater, _interpolate_clamped

    # 1. ElectricHeater.get_max_output_power signed zero (-0.0 vs +0.0) and float32 NEP-50 promotion.
    heater = ElectricHeater(nominal_power=0.0, efficiency=np.float32(0.9), seconds_per_time_step=3600.0)
    heater.episode_tracker = SimpleNamespace(episode_time_steps=4)
    heater.reset()
    out_neg_zero = heater.get_max_output_power(max_electric_power=-0.0)
    ref_neg_zero = np.min([-0.0, 0.0], axis=0) * heater.efficiency
    assert type(out_neg_zero) is type(ref_neg_zero)
    _assert_same_float_bits(float(out_neg_zero), float(ref_neg_zero), 'heater.-0.0')

    heater2 = ElectricHeater(nominal_power=10.0, efficiency=np.float32(0.87), seconds_per_time_step=3600.0)
    heater2.episode_tracker = SimpleNamespace(episode_time_steps=4)
    heater2.reset()
    out_f32 = heater2.get_max_output_power(max_electric_power=3.3)
    ref_f32 = np.min([3.3, 10.0], axis=0) * heater2.efficiency
    assert type(out_f32) is type(ref_f32)
    _assert_same_float_bits(float(out_f32), float(ref_f32), 'heater.f32')

    # 2. _interpolate_clamped returns np.float64 and avoids ZeroDivisionError on duplicate x knots.
    curve = np.array([[0.0, 0.5, 1.0], [0.8, 0.9, 0.95]], dtype=np.float64)
    val = _interpolate_clamped(curve, 0.25)
    assert type(val) is np.float64
    dup_curve = np.array([[0.0, 0.0], [0.8, 0.9]], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        dup_val = _interpolate_clamped(dup_curve, 0.0)
    assert math.isnan(float(dup_val))

    # 3. _energy_from_storage_at on integer energy_balance matches +0.0 (not -0.0).
    st_int = SimpleNamespace(energy_balance=np.array([0, 5, -3], dtype=np.int64))
    _assert_same_float_bits(Building._energy_from_storage_at(st_int, 0), 0.0, 'int_eb.0')
    _assert_same_float_bits(Building._energy_from_storage_at(st_int, 1), 0.0, 'int_eb.1')
    _assert_same_float_bits(Building._energy_from_storage_at(st_int, 2), 3.0, 'int_eb.2')

    # 4. Class-level monkeypatch of Building.active_actions and ElectricDevice._scale_electricity_consumption.
    schema = str(DATASETS / 'pt_rec_4' / 'schema.json')
    env = CityLearnEnv(
        schema, interface='entity', central_agent=True,
        simulation_start_time_step=0, simulation_end_time_step=5, episode_time_steps=6,
        random_episode_split=False, rolling_episode_split=False, render_mode='none',
    )
    try:
        env.reset(seed=0)
        b = env.buildings[0]
        b._ops_service._get_apply_action_cache()
        monkeypatch.setattr(Building, 'active_actions', property(lambda self: []))
        cache = b._ops_service._get_apply_action_cache()
        assert cache['active_action_set'] == frozenset()
    finally:
        env.close()

    dev = ElectricDevice(nominal_power=5.0, seconds_per_time_step=3600.0)
    dev.episode_tracker = SimpleNamespace(episode_time_steps=4)
    dev.reset()
    dev.update_electricity_consumption(2.0)
    monkeypatch.setattr(ElectricDevice, '_scale_electricity_consumption', lambda self, v: v * 2.0)
    assert float(dev.electricity_consumption_at(0)) == 4.0

