# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Action-feedback recording matches the pre-#496 implementation bit for bit (#496).

The reference functions below are the pre-#496 implementations of the action-feedback
methods in ``BuildingOpsService`` (``_ensure_feedback_array``, ``_set_feedback_value``,
``_clear_feedback_reasons``, ``_set_feedback_reason``, ``_connected_phase_names``,
``_constraint_clip_reasons``, ``_record_*_action_feedback``, ``_record_*_post_apply_feedback``
and ``_deferrable_block_reasons``). Running the same trajectories side by side must produce
bit-identical ``action_feedback_*`` arrays (dtype, shape and raw bytes) and entity payloads.
"""
from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional

import numpy as np
import pytest

from citylearn.citylearn import CityLearnEnv
from citylearn.internal.building_ops import BuildingOpsService
from citylearn.internal.scalars import clip_scalar

DATASETS = Path(__file__).resolve().parents[1] / 'data' / 'datasets'
ALL_BUNDLES = (
    'entity_core_electrical',
    'entity_community_operational',
    'entity_forecasts_existing',
    'entity_forecasts_derived',
    'entity_temporal_derived',
    'entity_action_feedback',
    'entity_demand_response',
    'entity_robustness',
)


# ---------------------------------------------------------------------------------------------------------------------
# Pre-#496 reference implementation (kept verbatim apart from helper names).
# ---------------------------------------------------------------------------------------------------------------------

def _ref_ensure_feedback_array(self, owner, name: str):
    expected = int(getattr(self.building.episode_tracker, 'episode_time_steps', 0) or 0)
    dtype = self._feedback_array_dtype(name)
    values = getattr(owner, name, None)
    if values is None or len(values) != expected or getattr(values, 'dtype', None) != dtype:
        values = np.zeros(expected, dtype=dtype)
        setattr(owner, name, values)
    return values


def _ref_set_feedback_value(self, owner, name: str, value: float):
    t = int(self.building.time_step)
    values = _ref_ensure_feedback_array(self, owner, name)
    if 0 <= t < len(values):
        values[t] = self._safe_scalar(value, 0.0)


def _ref_clear_feedback_reasons(self, owner, prefix: str = 'action_feedback_'):
    t = int(self.building.time_step)
    for name in self._clip_reason_names(prefix):
        values = _ref_ensure_feedback_array(self, owner, name)
        if 0 <= t < len(values):
            values[t] = False


def _ref_set_feedback_reason(self, owner, reason: str, prefix: str = 'action_feedback_'):
    _ref_set_feedback_value(self, owner, f'{prefix}clip_reason_{reason}', 1.0)


def _ref_connected_phase_names(self, phase_connection: Optional[str]) -> List[str]:
    if getattr(self.building, '_electrical_service_enabled', False):
        return [phase for phase, share in self._split_power_by_connection(1.0, phase_connection).items() if share != 0.0]
    return [] if phase_connection is None else [phase_connection]


def _ref_constraint_clip_reasons(
    self,
    requested_power_kw: float,
    limited_power_kw: float,
    phase_connection: Optional[str] = None,
) -> List[str]:
    if abs(requested_power_kw - limited_power_kw) <= 1.0e-6:
        return []
    building = self.building
    if getattr(building, 'power_outage', False):
        return []
    state = getattr(building, '_charging_constraints_state', {}) or {}
    phases = _ref_connected_phase_names(self, phase_connection)
    exhausted = lambda value: np.isfinite(value) and value <= 1.0e-6  # noqa: E731
    reasons: List[str] = []
    if requested_power_kw > limited_power_kw:
        phase_headroom = state.get('phase_headroom_kw') or {}
        if exhausted(self._safe_scalar(state.get('building_headroom_kw'), np.nan)):
            reasons.append('building_headroom')
        if any(exhausted(self._safe_scalar(phase_headroom.get(phase), np.nan)) for phase in phases):
            reasons.append('phase_headroom')
    else:
        phase_export_headroom = state.get('phase_export_headroom_kw') or {}
        if exhausted(self._safe_scalar(state.get('building_export_headroom_kw'), np.nan)) or any(
            exhausted(self._safe_scalar(phase_export_headroom.get(phase), np.nan)) for phase in phases
        ):
            reasons.append('export_headroom')
    if not reasons:
        reasons.append('power_limit')
    return reasons


def _ref_deferrable_block_reasons(self, appliance, action: float) -> List[str]:
    try:
        is_start = bool(appliance._is_start_command(action))
    except Exception:
        is_start = self._safe_scalar(action, 0.0) > 0.0
    if not is_start:
        return []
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
    if self._deferrable_profile_feasible(profile):
        return []
    current_step = int(self.building.time_step)
    if self._power_outage_at_step(current_step):
        return ['outage']
    if getattr(self.building, '_electrical_service_enabled', False):
        episode_steps = int(getattr(self.building.episode_tracker, 'episode_time_steps', 0) or 0)
        if current_step + int(profile.size) >= episode_steps:
            return ['deferrable_window']
        return self._deferrable_electrical_service_block_reasons(profile, current_step)
    return ['deferrable_window']


def _ref_record_charger_action_feedback(self, charger, requested_action: float, limited_action: float):
    requested_action = clip_scalar(self._safe_scalar(requested_action, 0.0), -1.0, 1.0)
    limited_action = clip_scalar(self._safe_scalar(limited_action, 0.0), -1.0, 1.0)
    effective_requested_power = self._charger_requested_power_kw(charger, requested_action)
    limited_power = self._charger_requested_power_kw(charger, limited_action)
    deadband_blocked = abs(requested_action) > 1.0e-9 and abs(effective_requested_power) <= 1.0e-9
    requested_power = (
        self._charger_raw_requested_power_kw(charger, requested_action)
        if deadband_blocked
        else effective_requested_power
    )
    recorded_limited_action = 0.0 if (abs(limited_action) > 1.0e-9 and abs(limited_power) <= 1.0e-9) else limited_action
    _ref_set_feedback_value(self, charger, 'action_feedback_requested_action_normalized', requested_action)
    _ref_set_feedback_value(self, charger, 'action_feedback_limited_action_normalized', recorded_limited_action)
    _ref_set_feedback_value(self, charger, 'action_feedback_requested_power_kw', requested_power)
    _ref_set_feedback_value(self, charger, 'action_feedback_limited_power_kw', limited_power)
    _ref_clear_feedback_reasons(self, charger)
    if deadband_blocked:
        _ref_set_feedback_reason(self, charger, 'power_limit')
    if abs(effective_requested_power) > 1.0e-9 and charger.connected_electric_vehicle is None:
        _ref_set_feedback_reason(self, charger, 'availability')
    phase_connection = getattr(self.building, '_charger_phase_map', {}).get(charger.charger_id)
    for reason in _ref_constraint_clip_reasons(self, effective_requested_power, limited_power, phase_connection):
        _ref_set_feedback_reason(self, charger, reason)


def _ref_record_charger_post_apply_feedback(self, charger):
    t = int(self.building.time_step)
    limited_power = self._safe_index(getattr(charger, 'action_feedback_limited_power_kw', []), t, 0.0)
    applied_energy = self._safe_index(charger.electricity_consumption, t, 0.0)
    applied_power = self._control_step_energy_to_power_kw(applied_energy)
    if abs(limited_power) > 1.0e-6 and abs(applied_power - limited_power) > 1.0e-6:
        ev = charger.connected_electric_vehicle
        if ev is None:
            _ref_set_feedback_reason(self, charger, 'availability')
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
                    dc_max_kw = self._safe_scalar(step_share_fn(limited_power > 0.0, e_ref), np.nan)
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
                                np.nan,
                            )
                        except TypeError:
                            dc_max_kw = self._safe_scalar(limit_fn(), np.nan)
                    else:
                        dc_max_kw = np.nan
                if (
                    np.isfinite(dc_max_kw)
                    and dc_max_kw >= 0.0
                    and dc_power_kw >= dc_max_kw - 1.0e-3 * max(1.0, dc_max_kw)
                ):
                    power_limited = True
            _ref_set_feedback_reason(self, charger, 'power_limit' if power_limited else 'soc_limit')


def _ref_record_storage_action_feedback(self, requested_action: float, limited_action: float):
    building = self.building
    prefix = 'action_feedback_electrical_storage_'
    requested_action = clip_scalar(self._safe_scalar(requested_action, 0.0), -1.0, 1.0)
    limited_action = clip_scalar(self._safe_scalar(limited_action, 0.0), -1.0, 1.0)
    requested_power = self._storage_requested_power_kw(requested_action)
    limited_power = self._storage_requested_power_kw(limited_action)
    _ref_set_feedback_value(self, building, f'{prefix}requested_action_normalized', requested_action)
    _ref_set_feedback_value(self, building, f'{prefix}limited_action_normalized', limited_action)
    _ref_set_feedback_value(self, building, f'{prefix}requested_power_kw', requested_power)
    _ref_set_feedback_value(self, building, f'{prefix}limited_power_kw', limited_power)
    _ref_clear_feedback_reasons(self, building, prefix=prefix)
    phase_connection = building.electrical_storage_phase_connection if getattr(building, '_electrical_service_enabled', False) else None
    for reason in _ref_constraint_clip_reasons(self, requested_power, limited_power, phase_connection):
        _ref_set_feedback_reason(self, building, reason, prefix=prefix)


def _ref_record_storage_post_apply_feedback(self):
    building = self.building
    prefix = 'action_feedback_electrical_storage_'
    t = int(building.time_step)
    limited_power = self._safe_index(getattr(building, f'{prefix}limited_power_kw', []), t, 0.0)
    applied_energy = self._safe_index(building.electrical_storage.electricity_consumption, t, 0.0)
    applied_power = self._control_step_energy_to_power_kw(applied_energy)
    if abs(limited_power) > 1.0e-6 and abs(applied_power - limited_power) > 1.0e-6:
        if building.power_outage:
            if limited_power < 0.0:
                _ref_set_feedback_reason(self, building, 'outage', prefix=prefix)
                return
            downward_flex = self._safe_scalar(getattr(building, 'downward_electrical_flexibility', np.inf), np.inf)
            if downward_flex <= max(1.0e-6, 1.0e-5 * abs(applied_energy)):
                _ref_set_feedback_reason(self, building, 'outage', prefix=prefix)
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
            max_power_kw = self._safe_scalar(step_share_fn(limited_power > 0.0, e_ref), np.nan)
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
                        np.nan,
                    )
                except TypeError:
                    max_power_kw = self._safe_scalar(limit_fn(), np.nan)
            else:
                max_power_kw = np.nan
        if (
            np.isfinite(max_power_kw)
            and abs(limited_power) > max_power_kw + 1.0e-6
            and abs(applied_power) >= max_power_kw - 1.0e-4 * max(1.0, max_power_kw)
        ):
            power_limited = True
        _ref_set_feedback_reason(self, building, 'power_limit' if power_limited else 'soc_limit', prefix=prefix)


def _ref_record_deferrable_action_feedback(self, appliance, requested_action: float, limited_action: float):
    requested_action = self._safe_scalar(requested_action, 0.0)
    limited_action = self._safe_scalar(limited_action, 0.0)
    requested_start = 1.0 if getattr(appliance, '_is_start_command')(requested_action) else 0.0
    limited_start = 1.0 if getattr(appliance, '_is_start_command')(limited_action) else 0.0
    _ref_set_feedback_value(self, appliance, 'action_feedback_last_start_requested', requested_start)
    _ref_set_feedback_value(self, appliance, 'action_feedback_last_start_applied', 0.0)
    _ref_set_feedback_value(self, appliance, 'action_feedback_start_blocked', 1.0 if requested_start and not limited_start else 0.0)
    _ref_clear_feedback_reasons(self, appliance)
    if requested_start and not limited_start:
        for reason in _ref_deferrable_block_reasons(self, appliance, requested_action):
            _ref_set_feedback_reason(self, appliance, reason)


def _ref_record_deferrable_post_apply_feedback(self, appliance):
    t = int(self.building.time_step)
    requested = self._safe_index(getattr(appliance, 'action_feedback_last_start_requested', []), t, 0.0)
    if requested <= 0.0:
        return
    started_step = getattr(appliance, '_last_started_local_time_step', None)
    if started_step is not None:
        applied = 1.0 if int(started_step) == t else 0.0
    else:
        current_energy = self._safe_index(appliance.electricity_consumption, t, 0.0)
        applied = 1.0 if current_energy > 1.0e-9 else 0.0
    _ref_set_feedback_value(self, appliance, 'action_feedback_last_start_applied', applied)
    _ref_set_feedback_value(self, appliance, 'action_feedback_start_blocked', 1.0 if applied <= 0.0 else 0.0)
    if applied <= 0.0:
        for reason in _ref_deferrable_block_reasons(self, appliance, 1.0):
            _ref_set_feedback_reason(self, appliance, reason)


_REF_BINDINGS = {
    '_ensure_feedback_array': _ref_ensure_feedback_array,
    '_set_feedback_value': _ref_set_feedback_value,
    '_clear_feedback_reasons': _ref_clear_feedback_reasons,
    '_set_feedback_reason': _ref_set_feedback_reason,
    '_connected_phase_names': _ref_connected_phase_names,
    '_constraint_clip_reasons': _ref_constraint_clip_reasons,
    '_deferrable_block_reasons': _ref_deferrable_block_reasons,
    '_record_charger_action_feedback': _ref_record_charger_action_feedback,
    '_record_charger_post_apply_feedback': _ref_record_charger_post_apply_feedback,
    '_record_storage_action_feedback': _ref_record_storage_action_feedback,
    '_record_storage_post_apply_feedback': _ref_record_storage_post_apply_feedback,
    '_record_deferrable_action_feedback': _ref_record_deferrable_action_feedback,
    '_record_deferrable_post_apply_feedback': _ref_record_deferrable_post_apply_feedback,
}


def _patch_env_with_reference(env: CityLearnEnv):
    """Bind the pre-#496 reference feedback methods onto every building ops service in ``env``."""
    import types
    for b in env.buildings:
        svc = b._ops_service
        for name, fn in _REF_BINDINGS.items():
            setattr(svc, name, types.MethodType(fn, svc))


def _sample_entity_action(space, rng: np.random.Generator):
    if hasattr(space, 'spaces') and isinstance(space.spaces, dict):
        return {k: _sample_entity_action(v, rng) for k, v in space.spaces.items()}
    low = np.where(np.isfinite(space.low), space.low, -1.0)
    high = np.where(np.isfinite(space.high), space.high, 1.0)
    return rng.uniform(low, high).astype(space.dtype)


def _snapshot_feedback(env: CityLearnEnv) -> dict:
    snap = {}
    for b in env.buildings:
        owners = [(f'b:{b.name}', b)]
        for i, c in enumerate(b.electric_vehicle_chargers or []):
            owners.append((f'b:{b.name}:charger{i}', c))
        for i, a in enumerate(b.deferrable_appliances or []):
            owners.append((f'b:{b.name}:defer{i}', a))
        for tag, owner in owners:
            entry = {}
            for k, v in sorted(vars(owner).items()):
                if k.startswith('action_feedback_') and isinstance(v, np.ndarray):
                    entry[k] = (v.dtype.str, v.shape, np.ascontiguousarray(v).tobytes())
            snap[tag] = entry
    return snap


def _assert_feedback_snapshots_equal(actual: dict, expected: dict, label: str):
    assert sorted(actual) == sorted(expected), f'{label}: owner keys differ'
    for owner_key in actual:
        a_map, e_map = actual[owner_key], expected[owner_key]
        assert sorted(a_map) == sorted(e_map), f'{label} {owner_key}: feedback attr keys differ'
        for attr in a_map:
            assert a_map[attr] == e_map[attr], f'{label} {owner_key}.{attr} bytes differ'


def _schema_all_bundles(dataset: str, *, outage: bool = False, v2b: bool = False) -> dict:
    root = DATASETS / dataset
    schema = json.loads((root / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(root)
    schema['observation_bundles'] = {b: True for b in ALL_BUNDLES}
    schema['interface'] = 'entity'
    if outage:
        for bcfg in schema['buildings'].values():
            bcfg['power_outage'] = {
                'simulate_power_outage': True,
                'stochastic_power_outage': False,
                'vehicle_to_building': v2b,
            }
    return schema


def _force_outage_windows(env: CityLearnEnv):
    for b in env.buildings:
        sig = np.zeros(b.episode_tracker.episode_time_steps, dtype='float32')
        sig[8:16] = 1.0
        sig[28:36] = 1.0
        b._Building__power_outage_signal = sig


@pytest.mark.parametrize(
    ('dataset', 'start', 'steps', 'episodes', 'outage', 'v2b'),
    [
        ('pt_rec_4', 0, 48, 2, False, False),
        ('pt_rec_4', 0, 48, 1, True, True),
        ('pt_rec_4', 0, 48, 1, True, False),
        ('citylearn_three_phase_electrical_service_demo', 0, 48, 1, False, False),
        ('citylearn_three_phase_dynamic_topology_demo', 990, 50, 1, False, False),
    ],
)
def test_action_feedback_matches_pre_496_reference_bit_for_bit(dataset, start, steps, episodes, outage, v2b):
    total_end = start + steps * episodes - 1

    def make_env():
        return CityLearnEnv(
            _schema_all_bundles(dataset, outage=outage, v2b=v2b),
            simulation_start_time_step=start,
            simulation_end_time_step=total_end,
            episode_time_steps=steps,
            random_episode_split=False,
            rolling_episode_split=False,
            render_mode='none',
            random_seed=0,
        )

    env_new = make_env()
    env_ref = make_env()
    _patch_env_with_reference(env_ref)
    rng = np.random.default_rng(0)

    try:
        for ep in range(episodes):
            obs_new, _ = env_new.reset(seed=0)
            obs_ref, _ = env_ref.reset(seed=0)
            if outage:
                _force_outage_windows(env_new)
                _force_outage_windows(env_ref)
            done = False
            step_i = 0
            while not done:
                # Re-patch newly added dynamic-topology buildings on the reference env.
                _patch_env_with_reference(env_ref)
                act = _sample_entity_action(env_new.action_space, rng)
                obs_new, r_new, te_new, tr_new, _ = env_new.step(act)
                obs_ref, r_ref, te_ref, tr_ref, _ = env_ref.step(act)
                assert te_new == te_ref and tr_new == tr_ref
                np.testing.assert_array_equal(np.asarray(r_new), np.asarray(r_ref))
                for group in ('tables', 'edges'):
                    assert list(obs_new[group]) == list(obs_ref[group])
                    for table in obs_new[group]:
                        np.testing.assert_array_equal(obs_new[group][table], obs_ref[group][table])
                _assert_feedback_snapshots_equal(
                    _snapshot_feedback(env_new),
                    _snapshot_feedback(env_ref),
                    f'{dataset} ep={ep} step={step_i}',
                )
                done = te_new or tr_new
                step_i += 1

        # Mutation check: a 1e-6 drift in one float32 feedback value or flipping one bool reason must fail.
        snap_new = _snapshot_feedback(env_new)
        snap_ref = _snapshot_feedback(env_ref)
        b0 = env_new.buildings[0]
        b0.action_feedback_electrical_storage_requested_power_kw[0] += np.float32(1.0e-5)
        with pytest.raises(AssertionError):
            _assert_feedback_snapshots_equal(_snapshot_feedback(env_new), snap_ref, 'mutated float')
        b0.action_feedback_electrical_storage_clip_reason_outage[0] = (
            not b0.action_feedback_electrical_storage_clip_reason_outage[0]
        )
        with pytest.raises(AssertionError):
            _assert_feedback_snapshots_equal(_snapshot_feedback(env_new), snap_new, 'mutated bool')
    finally:
        env_new.close()
        env_ref.close()


def test_feedback_detects_replaced_deleted_resized_and_wrong_dtype_arrays():
    env = CityLearnEnv(
        _schema_all_bundles('pt_rec_4'),
        simulation_start_time_step=0,
        simulation_end_time_step=7,
        episode_time_steps=8,
        random_episode_split=False,
        rolling_episode_split=False,
        render_mode='none',
        random_seed=0,
    )
    try:
        env.reset(seed=0)
        building = env.buildings[0]
        ops = building._ops_service

        # 1. Replacing an attribute with a new valid array must write to the new array, not the old one.
        old_arr = building.action_feedback_electrical_storage_requested_action_normalized
        replacement = np.zeros(8, dtype=np.float32)
        building.action_feedback_electrical_storage_requested_action_normalized = replacement
        building.action_feedback_electrical_storage_clip_reason_outage[0] = True
        ops._record_storage_action_feedback(0.5, 0.5)
        assert old_arr[0] == 0.0
        assert replacement[0] == np.float32(0.5)
        assert bool(building.action_feedback_electrical_storage_clip_reason_outage[0]) is False

        # 2. Deleting an attribute must recreate it with expected shape and dtype.
        delattr(building, 'action_feedback_electrical_storage_limited_power_kw')
        delattr(building, 'action_feedback_electrical_storage_clip_reason_soc_limit')
        ops._record_storage_action_feedback(0.25, 0.25)
        assert building.action_feedback_electrical_storage_limited_power_kw.shape == (8,)
        assert building.action_feedback_electrical_storage_limited_power_kw.dtype == np.dtype(np.float32)
        assert building.action_feedback_electrical_storage_clip_reason_soc_limit.shape == (8,)
        assert building.action_feedback_electrical_storage_clip_reason_soc_limit.dtype == np.dtype(np.bool_)

        # 3. Wrong length, wrong dtype, or non-ndarray list must be replaced.
        building.action_feedback_electrical_storage_requested_power_kw = np.zeros(3, dtype=np.float32)
        building.action_feedback_electrical_storage_limited_action_normalized = np.zeros(8, dtype=np.float64)
        building.action_feedback_electrical_storage_clip_reason_power_limit = [True] * 8
        ops._record_storage_action_feedback(0.5, 0.5)
        assert building.action_feedback_electrical_storage_requested_power_kw.shape == (8,)
        assert building.action_feedback_electrical_storage_limited_action_normalized.dtype == np.dtype(np.float32)
        assert isinstance(building.action_feedback_electrical_storage_clip_reason_power_limit, np.ndarray)
        assert building.action_feedback_electrical_storage_clip_reason_power_limit.dtype == np.dtype(np.bool_)
        assert bool(building.action_feedback_electrical_storage_clip_reason_power_limit[0]) is False
    finally:
        env.close()


def test_feedback_duck_typed_fakes_slots_and_property_owners():
    # Building fake with SimpleNamespace and episode_tracker=None, plus valid episode_tracker.
    fake_building_no_tracker = SimpleNamespace(
        time_step=0,
        episode_tracker=None,
        electrical_storage=SimpleNamespace(nominal_power=5.0, electricity_consumption=[0.0]),
        power_outage=False,
        seconds_per_time_step=900,
    )
    ops_no_tracker = BuildingOpsService(fake_building_no_tracker)
    ops_no_tracker._record_storage_action_feedback(0.5, 0.5)
    assert fake_building_no_tracker.action_feedback_electrical_storage_requested_power_kw.shape == (0,)

    # Building fake with valid episode_tracker, comparing direct vs reference on SimpleNamespace & __slots__ & property.
    def make_fake_pair():
        b_new = SimpleNamespace(
            time_step=1,
            episode_tracker=SimpleNamespace(episode_time_steps=4),
            electrical_storage=SimpleNamespace(nominal_power=4.0, electricity_consumption=[0.0, 0.5, 0.0, 0.0]),
            electrical_storage_phase_connection='L2',
            _electrical_service_enabled=True,
            _electrical_service_mode='three_phase',
            _electrical_service_default_split='balanced',
            _charging_constraints_state={
                'building_headroom_kw': 0.0,
                'building_export_headroom_kw': None,
                'phase_headroom_kw': {'L1': 5.0, 'L2': 0.0, 'L3': 5.0},
                'phase_export_headroom_kw': {'L1': 5.0, 'L2': 0.0, 'L3': 5.0},
            },
            _charger_phase_map={'chg_1': 'L2'},
            power_outage=False,
            seconds_per_time_step=3600,
        )
        b_ref = copy.deepcopy(b_new)
        return BuildingOpsService(b_new), BuildingOpsService(b_ref)

    ops_new, ops_ref = make_fake_pair()
    for req, lim in (
        (1.0, 0.5),
        (-1.0, -0.25),
        (-0.0, 0.0),
        (0.0, -0.0),
        (None, float('nan')),
        (float('inf'), -float('inf')),
        (2.0, -2.0),
    ):
        ops_new._record_storage_action_feedback(req, lim)
        _ref_record_storage_action_feedback(ops_ref, req, lim)
        for k, v in vars(ops_ref.building).items():
            if k.startswith('action_feedback_'):
                actual = getattr(ops_new.building, k)
                assert actual.dtype == v.dtype
                assert actual.tobytes() == v.tobytes(), f'mismatch on {k} for ({req!r}, {lim!r})'

    # Duck-typed charger with custom get_requested_power_kw.
    c_new = SimpleNamespace(
        charger_id='chg_1',
        connected_electric_vehicle=None,
        get_requested_power_kw=lambda a: float(a) * 7.2,
        electricity_consumption=[0.0, 0.0, 0.0, 0.0],
    )
    c_ref = SimpleNamespace(
        charger_id='chg_1',
        connected_electric_vehicle=None,
        get_requested_power_kw=lambda a: float(a) * 7.2,
        electricity_consumption=[0.0, 0.0, 0.0, 0.0],
    )
    ops_new._record_charger_action_feedback(c_new, 0.8, 0.4)
    _ref_record_charger_action_feedback(ops_ref, c_ref, 0.8, 0.4)
    ops_new._record_charger_post_apply_feedback(c_new)
    _ref_record_charger_post_apply_feedback(ops_ref, c_ref)
    for k, v in vars(c_ref).items():
        if k.startswith('action_feedback_'):
            assert getattr(c_new, k).tobytes() == v.tobytes(), k

    # Duck-typed deferrable appliance with custom _is_start_command and observations().
    d_new = SimpleNamespace(
        _is_start_command=lambda a: float(a) > 0.5,
        observations=lambda: {'can_start': 0.0},
        electricity_consumption=[0.0, 0.0, 0.0, 0.0],
    )
    d_ref = SimpleNamespace(
        _is_start_command=lambda a: float(a) > 0.5,
        observations=lambda: {'can_start': 0.0},
        electricity_consumption=[0.0, 0.0, 0.0, 0.0],
    )
    ops_new._record_deferrable_action_feedback(d_new, 1.0, 0.0)
    _ref_record_deferrable_action_feedback(ops_ref, d_ref, 1.0, 0.0)
    ops_new._record_deferrable_post_apply_feedback(d_new)
    _ref_record_deferrable_post_apply_feedback(ops_ref, d_ref)
    for k, v in vars(d_ref).items():
        if k.startswith('action_feedback_'):
            assert getattr(d_new, k).tobytes() == v.tobytes(), k

    # Owner with __slots__ (no __dict__) and owner with a property descriptor on an action_feedback_* attribute.
    class SlottedOwner:
        __slots__ = (
            'action_feedback_clip_reason_outage',
            'action_feedback_clip_reason_availability',
            'action_feedback_clip_reason_power_limit',
            'action_feedback_clip_reason_soc_limit',
            'action_feedback_clip_reason_building_headroom',
            'action_feedback_clip_reason_phase_headroom',
            'action_feedback_clip_reason_export_headroom',
            'action_feedback_clip_reason_deferrable_window',
        )

    slotted = SlottedOwner()
    ops_new._clear_feedback_reasons(slotted)
    ops_new._set_feedback_reason(slotted, 'outage')
    assert bool(slotted.action_feedback_clip_reason_outage[1]) is True

    class PropertyOwner:
        def __init__(self):
            self._store = {}

        @property
        def action_feedback_clip_reason_outage(self):
            return self._store.get('outage')

        @action_feedback_clip_reason_outage.setter
        def action_feedback_clip_reason_outage(self, value):
            self._store['outage'] = value

    prop_owner = PropertyOwner()
    ops_new._set_feedback_reason(prop_owner, 'outage')
    assert bool(prop_owner.action_feedback_clip_reason_outage[1]) is True


def test_connected_phase_names_and_constraint_clip_reasons_matrix():
    for enabled in (False, True):
        for mode in ('single_phase', 'three_phase'):
            for split in ('balanced', 'l1', 'l2', 'l3', 'L1', 'unknown'):
                building = SimpleNamespace(
                    _electrical_service_enabled=enabled,
                    _electrical_service_mode=mode,
                    _electrical_service_default_split=split,
                    _charging_constraints_state={
                        'building_headroom_kw': 0.0,
                        'building_export_headroom_kw': float('nan'),
                        'phase_headroom_kw': {'L1': 10.0, 'L2': 0.0, 'L3': None},
                        'phase_export_headroom_kw': {'L1': 10.0, 'L2': 10.0, 'L3': 0.0},
                    },
                )
                ops = BuildingOpsService(building)
                for conn in (None, 'L1', 'L2', 'L3', 'all_phases', 'other'):
                    assert ops._connected_phase_names(conn) == _ref_connected_phase_names(ops, conn)
                    for req, lim in ((5.0, 5.0), (5.0, 5.0 - 5e-7), (5.0, 2.0), (-5.0, -2.0)):
                        assert ops._constraint_clip_reasons(req, lim, conn) == _ref_constraint_clip_reasons(ops, req, lim, conn)


@pytest.mark.parametrize('mode', ['deepcopy', 'pickle'])
def test_action_feedback_survives_copy_and_pickle(mode):
    def make():
        env = CityLearnEnv(
            _schema_all_bundles('pt_rec_4'),
            simulation_start_time_step=0,
            simulation_end_time_step=19,
            episode_time_steps=20,
            random_episode_split=False,
            rolling_episode_split=False,
            render_mode='none',
            random_seed=0,
        )
        env.reset(seed=0)
        return env

    ref = make()
    orig = make()
    rng = np.random.default_rng(7)
    actions = [_sample_entity_action(ref.action_space, rng) for _ in range(19)]
    try:
        for t, act in enumerate(actions):
            ref.step(act)
            if t < 8:
                orig.step(act)

        copied = copy.deepcopy(orig) if mode == 'deepcopy' else pickle.loads(pickle.dumps(orig))
        for act in actions[8:]:
            copied.step(act)

        _assert_feedback_snapshots_equal(_snapshot_feedback(copied), _snapshot_feedback(ref), mode)
    finally:
        ref.close()
        orig.close()


def test_action_feedback_proxies_subclasses_and_corrupted_arrays():
    from citylearn.energy_model import Battery, ElectricDevice

    def make_building():
        return SimpleNamespace(
            time_step=1,
            episode_tracker=SimpleNamespace(episode_time_steps=5),
            seconds_per_time_step=3600.0,
            time_step_ratio=1.0,
            power_outage=False,
            _electrical_service_enabled=False,
            _charger_phase_map={},
            _charging_constraints_state={},
            electrical_storage=SimpleNamespace(nominal_power=5.0, electricity_consumption=np.zeros(5, dtype=np.float32)),
        )

    # 1. __getattr__ proxy wrapping an inner charger that already holds feedback arrays.
    class ProxyOwner:
        def __init__(self, inner):
            object.__setattr__(self, '_inner', inner)

        def __getattr__(self, name):
            return getattr(object.__getattribute__(self, '_inner'), name)

        def __setattr__(self, name, value):
            setattr(object.__getattribute__(self, '_inner'), name, value)

    b = make_building()
    ops = BuildingOpsService(b)
    inner = SimpleNamespace(
        charger_id='C1',
        connected_electric_vehicle=None,
        get_requested_power_kw=lambda action: float(action) * 7.0,
        electricity_consumption=np.zeros(5, dtype=np.float32),
    )
    # Pre-populate on inner, then wrap with proxy so proxy.__dict__ has no feedback keys.
    ops._record_charger_action_feedback(inner, 0.5, 0.5)
    proxy = ProxyOwner(inner)
    ops._record_charger_action_feedback(proxy, 1.0, 0.5)
    assert bool(inner.action_feedback_clip_reason_availability[1]) is True
    assert bool(inner.action_feedback_clip_reason_power_limit[1]) is True
    inner.action_feedback_clip_reason_availability[1] = False
    ops._record_charger_post_apply_feedback(proxy)
    assert bool(inner.action_feedback_clip_reason_availability[1]) is True

    # 2. Subclass of ElectricDevice overriding @property electricity_consumption without overriding electricity_consumption_at,
    #    plus a slotted ElectricDevice subclass.
    class CustomBattery(Battery):
        @property
        def electricity_consumption(self):
            return np.full(5, 5.0, dtype=np.float32)

    class SlottedDevice(ElectricDevice):
        __slots__ = ()

    b2 = make_building()
    b2.electrical_storage = CustomBattery(capacity=10.0, nominal_power=5.0, seconds_per_time_step=3600.0)
    b2.electrical_storage.episode_tracker = b2.episode_tracker
    b2.electrical_storage.reset()
    ops2 = BuildingOpsService(b2)
    ops2._record_storage_action_feedback(1.0, 1.0)
    ops2._record_storage_post_apply_feedback()
    # CustomBattery reports 5.0 kWh (= 5.0 kW) matching limited_power=5.0 kW, so soc_limit must stay False.
    assert bool(b2.action_feedback_electrical_storage_clip_reason_soc_limit[1]) is False

    slotted_dev = SlottedDevice(nominal_power=5.0, seconds_per_time_step=3600.0)
    slotted_dev.episode_tracker = b2.episode_tracker
    slotted_dev.reset()
    b2.electrical_storage = slotted_dev
    ops2._record_storage_post_apply_feedback()
    assert bool(b2.action_feedback_electrical_storage_clip_reason_soc_limit[1]) is True

    # 3. Corrupted non-numeric 1D ndarrays in post-apply must not raise TypeError/ValueError.
    b3 = make_building()
    ops3 = BuildingOpsService(b3)
    for bad_arr in (
        np.array([None, 'bad', None, None, None], dtype=object),
        np.array(['a', 'b', 'c', 'd', 'e'], dtype='<U3'),
        np.array([1 + 2j] * 5, dtype=np.complex128),
    ):
        b3.action_feedback_electrical_storage_limited_power_kw = bad_arr
        ops3._record_storage_post_apply_feedback()
        ch = SimpleNamespace(
            action_feedback_limited_power_kw=bad_arr,
            electricity_consumption=np.zeros(5, dtype=np.float32),
            connected_electric_vehicle=None,
        )
        ops3._record_charger_post_apply_feedback(ch)

    # 4. Custom non-action_feedback_ prefix with a class descriptor must use getattr/setattr.
    class CustomPrefixOwner:
        def __init__(self):
            self._store = {}

        @property
        def custom_clip_reason_outage(self):
            return self._store.get('outage')

        @custom_clip_reason_outage.setter
        def custom_clip_reason_outage(self, value):
            self._store['outage'] = value

    cpo = CustomPrefixOwner()
    ops3._set_feedback_reason(cpo, 'outage', prefix='custom_')
    assert bool(cpo.custom_clip_reason_outage[1]) is True
    ops3._clear_feedback_reasons(cpo, prefix='custom_')
    assert bool(cpo.custom_clip_reason_outage[1]) is False

