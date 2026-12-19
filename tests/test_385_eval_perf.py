# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Regression and strict bit-for-bit parity tests for #517 evaluation and wrapper performance."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import struct
from types import SimpleNamespace as NS

import numpy as np
import pytest

from citylearn.building import Building
from citylearn.citylearn import CityLearnEnv, EvaluationCondition
from citylearn.internal import kpi_equipment, observation_contract
from citylearn.internal.kpi import CityLearnKPIService
from citylearn.wrappers import NormalizedObservationWrapper
from private_access import ops_service, robustness_service
from test_agent_observation_contract import schema_with_contract
from test_ev_departure_audit import event as ev_event
from test_performance_equivalence import _reference_settled_cost_series
from test_robustness import _clean_schema, _copy_schema, _event as robustness_event, _write_events, _zero_actions


ROOT = Path(__file__).resolve().parents[1]


def _assert_float_bit_equal(actual, expected):
    if expected is None:
        assert actual is None
        return
    assert actual is not None
    a = float(actual)
    b = float(expected)
    if math.isnan(b):
        assert math.isnan(a)
        return
    assert struct.pack('!d', a) == struct.pack('!d', b), f'{a!r} != {b!r}'


def _reference_imbalance_average(stacked: np.ndarray):
    imbalance_sum = 0.0
    imbalance_count = 0.0
    for row in stacked:
        abs_row = np.abs(row)
        mean_abs = float(abs_row.mean())
        if mean_abs <= 1e-9:
            ratio = 0.0
        else:
            ratio = float((abs_row.max() - abs_row.min()) / mean_abs)
        imbalance_sum += ratio
        imbalance_count += 1.0
    return imbalance_sum / imbalance_count if imbalance_count > 0 else None


# ---------------------------------------------------------------------------
# 1. EV departure replay deduplication & base-power caching
# ---------------------------------------------------------------------------


def test_ev_departure_replay_deduplicated_without_outage_and_repeated_with_outage(monkeypatch):
    # Without outage and with matching boundaries: single replay serves both audit and legacy KPIs.
    service, building, charger, ev = ev_event(actual=0.75, initial=0.2, target=0.8, power=4.0, steps=3)
    original = service._ev_departure_max_charge_soc
    calls = []

    def spy(*args, **kwargs):
        calls.append(kwargs.copy())
        return original(*args, **kwargs)

    monkeypatch.setattr(service, '_ev_departure_max_charge_soc', spy)
    keys_before = set(service.__dict__)
    metrics_no_outage = service._compute_ev_metrics(building)
    assert set(service.__dict__) == keys_before
    assert len(calls) == 1
    assert calls[0]['audit'] is True
    assert metrics_no_outage['departures_total'] == 1
    assert metrics_no_outage['departures_target_feasible'] == 1
    assert metrics_no_outage['_departure_audit']['target_feasible_count'] == 1

    # With an outage during the session: audit skips deduplication and both replays enforce zero outage charging.
    building.power_outage_signal = [1.0, 1.0, 1.0, 0.0]
    calls.clear()
    metrics_with_outage = service._compute_ev_metrics(building)
    assert set(service.__dict__) == keys_before
    assert len(calls) == 2
    assert [bool(c.get('audit', False)) for c in calls] == [True, False]
    assert metrics_with_outage['departures_target_feasible'] == 0
    assert metrics_with_outage['departures_target_infeasible'] == 1
    assert metrics_with_outage['_departure_audit']['target_unknown_outage_supply_not_replayed_count'] == 1

    # With differing boundaries (e.g. another EV occupied step 0): still 2 replays.
    building.power_outage_signal = [0.0, 0.0, 0.0, 0.0]
    other = NS(battery=deepcopy(ev.battery))
    charger.past_connected_evs[0] = other
    charger.charger_simulation.electric_vehicle_current_soc[1] = 0.3
    calls.clear()
    service._compute_ev_metrics(building)
    assert len(calls) == 2
    assert [bool(c.get('audit', False)) for c in calls] == [True, False]


def test_feasibility_base_power_cached_per_building_step_across_chargers_and_not_leaked():
    service, building, charger1, _ = ev_event(actual=0.7, initial=0.2, target=0.8, power=4.0, steps=4)
    _, _, charger2, _ = ev_event(actual=0.7, initial=0.2, target=0.8, power=4.0, steps=4)
    charger1.charger_id = 'c1'
    charger2.charger_id = 'c2'
    building.electric_vehicle_chargers = [charger1, charger2]
    building._charging_constraints_enabled = True
    building._electrical_service_enabled = True
    building._electrical_service_mode = 'three_phase'
    building._electrical_service_limits = {
        'total': {'import_kw': 12.0},
        'per_phase': {
            'L1': {'import_kw': 5.0},
            'L2': {'import_kw': 5.0},
            'L3': {'import_kw': 5.0},
        },
    }
    building._charger_phase_map = {'c1': 'L1', 'c2': 'L2'}

    step_calls = []
    base_values = {
        0: (3.0, {'L1': 1.0, 'L2': 1.0, 'L3': 1.0}),
        1: (4.5, {'L1': 1.5, 'L2': 1.5, 'L3': 1.5}),
        2: (2.4, {'L1': 0.8, 'L2': 0.8, 'L3': 0.8}),
        3: (6.0, {'L1': 2.0, 'L2': 2.0, 'L3': 2.0}),
    }

    def estimate(step):
        step_calls.append(int(step))
        total_kw, phase_kw = base_values[int(step)]
        return total_kw, dict(phase_kw)

    building._ops_service = NS(_estimate_base_power_at_step=estimate)

    keys_before = set(service.__dict__)
    result = service._compute_ev_metrics(building)
    assert set(service.__dict__) == keys_before
    # Four overlapping steps across 2 chargers must be estimated once per step, not per charger or per replay.
    assert sorted(step_calls) == [0, 1, 2, 3]
    assert result['departures_total'] == 2

    # Mutating a returned phase dict while a cache scope is active must not corrupt cached entries.
    service._feasibility_base_power_cache = {}
    try:
        t0, p0 = service._estimate_feasibility_base_power_at_step(building, 0)
        p0['L1'] = 999.0
        t0_again, p0_again = service._estimate_feasibility_base_power_at_step(building, 0)
        assert t0_again == t0
        assert p0_again['L1'] == 1.0
    finally:
        del service._feasibility_base_power_cache

    # After _compute_ev_metrics returns, mutating base_values must be reflected in the next evaluation (no leak).
    base_values[0] = (12.0, {'L1': 5.0, 'L2': 5.0, 'L3': 2.0})
    base_values[1] = (12.0, {'L1': 5.0, 'L2': 5.0, 'L3': 2.0})
    base_values[2] = (12.0, {'L1': 5.0, 'L2': 5.0, 'L3': 2.0})
    base_values[3] = (12.0, {'L1': 5.0, 'L2': 5.0, 'L3': 2.0})
    step_calls.clear()
    blocked_result = service._compute_ev_metrics(building)
    assert sorted(step_calls) == [0, 1, 2, 3]
    assert blocked_result['departures_target_feasible'] == 0
    assert blocked_result['_departure_audit']['target_infeasible_count'] == 2


def test_estimate_base_power_at_step_matches_real_building_physics():
    env = CityLearnEnv(
        'citylearn_three_phase_electrical_service_demo',
        episode_time_steps=12,
        random_seed=0,
        export_kpis_on_episode_end=False,
    )
    try:
        env.reset(seed=0)
        actions = {'tables': {k: np.zeros(v.shape, dtype='float32') for k, v in env.action_space['tables'].items()}}
        while not env.terminated:
            env.step(actions)
        for building in env.buildings[:3]:
            ops = ops_service(building)
            for step in range(env.time_step):
                total_kw, phase_kw = ops._estimate_base_power_at_step(step)
                assert math.isfinite(total_kw)
                assert set(phase_kw.keys()) == set(ops._current_phase_names())
                assert sum(phase_kw.values()) == pytest.approx(total_kw, rel=1e-12, abs=1e-12)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 2. Vectorized compute_phase_metrics() and _settled_cost_series()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('case', ['random', 'zeros_and_threshold', 'nan_row', 'active_mask', 'all_inactive', 'empty'])
def test_compute_phase_metrics_vectorized_bit_for_bit_parity(case):
    rng = np.random.default_rng(2026)
    n = 400
    l1 = rng.normal(0.0, 4.0, n)
    l2 = rng.normal(0.0, 4.0, n)
    l3 = rng.normal(0.0, 4.0, n)
    t_start, t_final = 0, n - 1
    mask = None

    if case == 'zeros_and_threshold':
        l1[:50] = l2[:50] = l3[:50] = 0.0
        l1[50], l2[50], l3[50] = 1e-9, -1e-9, 1e-9
        l1[51], l2[51], l3[51] = 1e-9 + 1e-12, 1e-9 + 1e-12, 1e-9 + 1e-12
        l1[52], l2[52], l3[52] = -3.0, 0.0, 3.0
    elif case == 'nan_row':
        l2[17] = np.nan
    elif case == 'active_mask':
        mask = np.zeros(n, dtype=bool)
        mask[10:120] = True
        mask[200:350] = True
    elif case == 'all_inactive':
        mask = np.zeros(n, dtype=bool)
    elif case == 'empty':
        t_start, t_final = 10, 5

    building = NS(
        name='B1',
        time_step=n,
        seconds_per_time_step=900.0,
        _electrical_service_enabled=True,
        _electrical_service_mode='three_phase',
        _electrical_service_limits={'total': {}, 'per_phase': {}},
        _charging_constraint_violation_history=np.zeros(n, dtype='float64'),
        _charging_total_power_history_kw=l1 + l2 + l3,
        _charging_phase_power_history_kw={'L1': l1, 'L2': l2, 'L3': l3},
    )
    if mask is not None:
        env = NS(
            topology_mode='dynamic',
            _topology_service=NS(active_member_ids_at=lambda t: {'B1'} if mask[t] else set()),
        )
    else:
        env = NS(topology_mode='static')
    service = CityLearnKPIService(env)

    actual = kpi_equipment.compute_phase_metrics(service, building, t_start=t_start, t_final=t_final)

    if t_final < t_start:
        expected_avg = None
        expected_count = 0.0
    else:
        stacked = np.stack([l1[t_start:t_final + 1], l2[t_start:t_final + 1], l3[t_start:t_final + 1]], axis=1)
        if mask is not None:
            stacked = stacked[mask[:len(stacked)]]
        expected_avg = _reference_imbalance_average(stacked)
        expected_count = float(len(stacked))

    _assert_float_bit_equal(actual['phase_imbalance_ratio_average'], expected_avg)
    assert actual['_imbalance_count'] == expected_count
    if expected_avg is None:
        assert actual['_imbalance_sum'] == 0.0
    elif math.isnan(expected_avg):
        assert math.isnan(actual['_imbalance_sum'])
    else:
        # Compare sum directly against sequential loop
        ref_sum = 0.0
        for row in stacked:
            abs_row = np.abs(row)
            mean_abs = float(abs_row.mean())
            ref_sum += 0.0 if mean_abs <= 1e-9 else float((abs_row.max() - abs_row.min()) / mean_abs)
        _assert_float_bit_equal(actual['_imbalance_sum'], ref_sum)


@pytest.mark.parametrize('n_buildings', [1, 2, 3, 4, 8, 17])
@pytest.mark.parametrize('weight_mode', ['default_ones', 'heterogeneous', 'all_zero', 'mixed_zero_and_neg'])
@pytest.mark.parametrize('local_enabled', [True, False])
def test_settled_cost_series_bit_for_bit_parity_edge_cases(n_buildings, weight_mode, local_enabled):
    rng = np.random.default_rng(100 + n_buildings)
    steps = 120
    buildings = []
    cond = {}

    for j in range(n_buildings):
        net = rng.normal(0.3, 2.5, steps)
        # Include nighttime (no export), daytime (export > import), exact zeros, eps edges, NaN/inf.
        net[:25] = np.abs(net[:25])
        net[25:40] = -np.abs(net[25:40])
        net[40] = 0.0
        net[41] = 1e-10 if j % 2 == 0 else -1e-10
        net[42] = 1.5e-9 if j == 0 else (-2.0 if j == 1 else 0.0)
        net[43] = np.nan if j == 0 else 1.0
        net[44] = np.inf if j == 0 else -1.0
        price = rng.uniform(0.05, 0.35, steps)
        price[43] = np.nan
        name = f'B{j}'
        buildings.append(
            NS(
                name=name,
                time_step=steps,
                net_electricity_consumption=net,
                pricing=NS(electricity_pricing=price),
            )
        )
        cond[name] = EvaluationCondition.WITH_STORAGE_AND_PV

    if weight_mode == 'default_ones':
        weights = {}
    elif weight_mode == 'heterogeneous':
        weights = {b.name: float(0.25 + (i % 5) * 0.41) for i, b in enumerate(buildings)}
    elif weight_mode == 'all_zero':
        weights = {b.name: 0.0 for b in buildings}
    else:
        weights = {b.name: float(-1.0 if i % 4 == 0 else (0.0 if i % 4 == 1 else 0.7 * i)) for i, b in enumerate(buildings)}

    env = NS(
        buildings=buildings,
        time_step=steps,
        topology_mode='static',
        community_market_local_enabled=local_enabled,
        community_market_sell_ratio=0.73,
        community_market_grid_export_price=0.04,
        community_market_import_member_weights=weights,
        community_tariffs={},
        episode_tracker=NS(episode_start_time_step=0),
    )
    service = CityLearnKPIService(env)

    expected = _reference_settled_cost_series(service, condition_by_building=cond)
    actual = service._settled_cost_series(condition_by_building=cond)

    assert list(actual) == list(expected)
    for name in expected:
        assert actual[name].dtype == expected[name].dtype
        assert actual[name].tobytes() == expected[name].tobytes(), f'{name} ({n_buildings}, {weight_mode})'


# ---------------------------------------------------------------------------
# 3. NormalizedObservationWrapper.observation() uses flat_observation_order
# ---------------------------------------------------------------------------


def _reference_normalized_observation(wrapper: NormalizedObservationWrapper, observations):
    env = wrapper.env.unwrapped
    buildings = env.buildings
    raw_names = [list(b.observations(normalize=False, periodic_normalization=False).keys()) for b in buildings]
    if env.central_agent:
        values = list(observations[0])
        env_shared = set(env.shared_observations)
        shared_values = {}
        building_observations = []
        cursor = 0
        for i, names in enumerate(raw_names):
            building_values = {}
            for k in names:
                if i == 0 or k not in env_shared or k not in shared_values:
                    building_values[k] = values[cursor]
                    cursor += 1
                    if k in env_shared:
                        shared_values.setdefault(k, building_values[k])
                else:
                    building_values[k] = shared_values[k]
            building_observations.append(building_values)
    else:
        building_observations = [dict(zip(names, values)) for names, values in zip(raw_names, observations)]

    normalized = [
        b.transform_observations(o, normalize=True, periodic_normalization=True)
        for b, o in zip(buildings, building_observations)
    ]
    if env.central_agent:
        norm_observations = []
        shared_observations = []
        for i, building_values in enumerate(normalized):
            for k, v in building_values.items():
                if i == 0 or k not in wrapper.shared_observations or k not in shared_observations:
                    norm_observations.append(v)
                if k in wrapper.shared_observations and k not in shared_observations:
                    shared_observations.append(k)
        return [norm_observations]
    return [list(building_values.values()) for building_values in normalized]


@pytest.mark.parametrize('central_agent', [False, True])
def test_normalized_observation_wrapper_avoids_per_step_observations_call_and_matches_parity(central_agent, monkeypatch):
    base_env = CityLearnEnv(
        'pt_rec_4',
        interface='flat',
        central_agent=central_agent,
        episode_time_steps=8,
        random_seed=0,
        export_kpis_on_episode_end=False,
    )
    wrapper = NormalizedObservationWrapper(base_env)
    try:
        base_env.reset(seed=0)
        actions = [np.zeros(s.shape, dtype='float32') for s in base_env.action_space]

        for _ in range(4):
            raw_obs = base_env.observations
            expected = _reference_normalized_observation(wrapper, raw_obs)

            data_calls = []
            for b in base_env.buildings:
                orig_get = b._ops_service.get_observations_data
                monkeypatch.setattr(
                    b._ops_service,
                    'get_observations_data',
                    lambda *a, _orig=orig_get, _name=b.name, **kw: (data_calls.append(_name), _orig(*a, **kw))[1],
                )

            actual = wrapper.observation(raw_obs)
            monkeypatch.undo()

            assert data_calls == [], f'wrapper.observation() recomputed raw observations for {data_calls}'
            assert len(actual) == len(expected)
            for a_vec, e_vec in zip(actual, expected):
                assert len(a_vec) == len(e_vec)
                for a_val, e_val in zip(a_vec, e_vec):
                    _assert_float_bit_equal(a_val, e_val)

            base_env.step(actions)
    finally:
        wrapper.close()


def test_normalized_observation_wrapper_fallback_for_duck_typed_and_overridden_buildings():
    class DuckBuilding:
        def observations(self, normalize=False, periodic_normalization=False):
            return {'a': 1.0, 'b': 2.0}

        def transform_observations(self, obs, normalize=False, periodic_normalization=False):
            return {k: v / 10.0 for k, v in obs.items()}

    class CustomBuilding(Building):
        def __init__(self):
            pass

        def observations(self, normalize=False, periodic_normalization=False):
            return {'custom_x': 5.0}

        def transform_observations(self, obs, normalize=False, periodic_normalization=False):
            return {k: v * 2.0 for k, v in obs.items()}

    class DummyEnv:
        interface = 'flat'
        central_agent = False
        shared_observations = []

        def __init__(self, buildings):
            self.buildings = buildings
            self.unwrapped = self
            self.observation_space = []
            self.action_space = []

    dummy = DummyEnv([DuckBuilding(), CustomBuilding()])
    wrapper = NormalizedObservationWrapper.__new__(NormalizedObservationWrapper)
    wrapper.env = dummy

    out = wrapper.observation([[2.0, 4.0], [3.0]])
    assert out == [[0.2, 0.4], [6.0]]


@pytest.mark.parametrize('central_agent', [False, True])
def test_normalized_observation_wrapper_parity_under_robustness_faults(tmp_path, central_agent, monkeypatch):
    schema = _copy_schema(tmp_path, interface='flat', enabled=True)
    _write_events(
        schema,
        [robustness_event(event_id='bias-1', target_feature='non_shiftable_load', value=0.5, mode='bias', start=0, end=5)],
    )
    schema = _clean_schema(schema)
    base_env = CityLearnEnv(
        schema,
        central_agent=central_agent,
        episode_time_steps=6,
        random_seed=0,
        export_kpis_on_episode_end=False,
    )
    wrapper = NormalizedObservationWrapper(base_env)
    try:
        obs, _ = wrapper.reset(seed=0)
        actions = [np.zeros(s.shape, dtype='float32') for s in base_env.action_space]
        for _ in range(4):
            raw_obs = base_env.observations
            expected = _reference_normalized_observation(wrapper, raw_obs)
            data_calls = []
            for b in base_env.buildings:
                orig_get = b._ops_service.get_observations_data
                monkeypatch.setattr(
                    b._ops_service,
                    'get_observations_data',
                    lambda *a, _orig=orig_get, _name=b.name, **kw: (data_calls.append(_name), _orig(*a, **kw))[1],
                )
            actual = wrapper.observation(raw_obs)
            monkeypatch.undo()
            assert data_calls == []
            for a_vec, e_vec in zip(actual, expected):
                for a_val, e_val in zip(a_vec, e_vec):
                    _assert_float_bit_equal(a_val, e_val)
            wrapper.step(actions)
    finally:
        wrapper.close()


# ---------------------------------------------------------------------------
# 4. observation_contract.apply() validation & column-mask caching
# ---------------------------------------------------------------------------


def test_observation_contract_caches_validation_and_invalidates_on_changes(tmp_path, monkeypatch):
    schema = schema_with_contract(tmp_path, selected={'building': ['non_shiftable_load']})
    env = CityLearnEnv(schema, episode_time_steps=8, random_seed=0, export_kpis_on_episode_end=False)
    try:
        rob = robustness_service(env)
        validate_calls = []
        original_validate = observation_contract.validate

        def spy_validate(service):
            validate_calls.append(True)
            return original_validate(service)

        monkeypatch.setattr(observation_contract, 'validate', spy_validate)

        obs0, _ = env.reset(seed=0)
        assert len(validate_calls) == 1

        actions = _zero_actions(env)
        for _ in range(5):
            obs, _, _, _, _ = env.step(actions)
            assert 'robustness' not in obs['meta']
            assert obs['meta']['agent_observation_contract']['mode'] == 'hidden_faults'
            b_idx = env.entity_specs['tables']['building']['features'].index('non_shiftable_load')
            b_table = obs['tables']['building']
            for col in range(b_table.shape[1]):
                if col != b_idx:
                    assert np.all(b_table[:, col] == -9999.0)

        # Steady-state steps must hit cache and never re-run full validate().
        assert len(validate_calls) == 1

        # Mutating contract features must invalidate cache, re-run validate(), and update masked columns.
        env.schema['robustness']['agent_observation_contract']['features'] = {'building': ['solar_generation']}
        obs_changed, _, _, _, _ = env.step(actions)
        assert len(validate_calls) == 2
        solar_idx = env.entity_specs['tables']['building']['features'].index('solar_generation')
        load_idx = env.entity_specs['tables']['building']['features'].index('non_shiftable_load')
        assert np.all(obs_changed['tables']['building'][:, load_idx] == -9999.0)
        assert np.all(obs_changed['tables']['building'][:, solar_idx] != -9999.0)

        # Mutating robustness events to introduce an uncorrupted-alternate violation must invalidate and raise!
        env.schema['robustness']['agent_observation_contract']['features'] = {'building': ['non_shiftable_load']}
        rob._events.append(
            replace(
                rob._events[0],
                event_id='alias-conflict',
                target_feature='load_power_kw',
                start_time_step=0,
                end_time_step=7,
            )
        )
        with pytest.raises(ValueError, match='uncorrupted alternate'):
            observation_contract.apply(rob, obs_changed)
        assert len(validate_calls) == 3

        # Disabling observation module invalidates cache and allows the previously conflicting event.
        rob.modules_enabled['observations'] = False
        observation_contract.apply(rob, obs_changed)
        assert len(validate_calls) == 4
    finally:
        env.close()


def test_observation_contract_cache_invalidates_on_dynamic_topology_version(tmp_path, monkeypatch):
    root = ROOT / 'data' / 'datasets' / 'citylearn_three_phase_dynamic_topology_demo'
    schema = json.loads((root / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(root)
    schema['interface'] = 'entity'
    schema['topology_events'] = [
        e for e in schema['topology_events'] if e['operation'] in ('add_member', 'remove_member')
    ][:1]
    schema['topology_events'][0]['time_step'] = 2
    schema['robustness'] = {
        'enabled': False,
        'agent_observation_contract': {
            'mode': 'hidden_faults',
            'features': {'building': ['non_shiftable_load']},
        },
    }
    env = CityLearnEnv(schema, episode_time_steps=5, random_seed=0, export_kpis_on_episode_end=False)
    try:
        validate_calls = []
        original_validate = observation_contract.validate

        def spy_validate(service):
            validate_calls.append(int(getattr(service.env, 'topology_version', 0)))
            return original_validate(service)

        monkeypatch.setattr(observation_contract, 'validate', spy_validate)

        env.reset(seed=0)
        assert len(validate_calls) == 1
        version_before = env.topology_version

        for _ in range(4):
            actions = _zero_actions(env)
            obs, _, _, _, _ = env.step(actions)
            assert 'robustness' not in obs['meta']

        assert env.topology_version > version_before
        # Exactly one validation at reset and one when topology_version changed.
        assert len(validate_calls) == 2
        assert validate_calls[0] != validate_calls[1]

        # Reset clears _observation_contract_cache so re-validation runs cleanly on the next episode.
        env.reset(seed=0)
        assert len(validate_calls) == 3
    finally:
        env.close()


def test_settled_cost_small_positive_weights_and_dynamic_subset_gt8_bit_exact():
    from types import SimpleNamespace as NS

    rng = np.random.default_rng(77)
    steps = 50

    # Case 1: individual weights <= 1e-9 whose sum > 1e-9 must NOT take the all-zero equal-share branch.
    buildings_small = []
    cond_small = {}
    for j in range(4):
        net = rng.uniform(1.0, 5.0, size=steps) if j < 3 else -rng.uniform(2.0, 4.0, size=steps)
        price = rng.uniform(0.08, 0.22, size=steps)
        name = f'B{j}'
        buildings_small.append(NS(name=name, time_step=steps, net_electricity_consumption=net, pricing=NS(electricity_pricing=price)))
        cond_small[name] = EvaluationCondition.WITH_STORAGE_AND_PV
    env_small = NS(
        buildings=buildings_small,
        time_step=steps,
        topology_mode='static',
        community_market_local_enabled=True,
        community_market_sell_ratio=0.73,
        community_market_grid_export_price=0.04,
        community_market_import_member_weights={'B0': 8e-10, 'B1': 4e-10, 'B2': 4e-10, 'B3': 4e-10},
        community_tariffs={},
        episode_tracker=NS(episode_start_time_step=0),
    )
    svc_small = CityLearnKPIService(env_small)
    exp_small = _reference_settled_cost_series(svc_small, condition_by_building=cond_small)
    act_small = svc_small._settled_cost_series(condition_by_building=cond_small)
    for name in exp_small:
        assert act_small[name].tobytes() == exp_small[name].tobytes(), name

    # Case 2: dynamic-topology subset of 17 active out of 18 buildings (> 8 active cols, C-contiguous reduction).
    buildings_dyn = []
    cond_dyn = {}
    for j in range(18):
        net = rng.uniform(1.0, 5.0, size=steps) if j < 2 else -rng.uniform(0.5, 3.0, size=steps)
        price = rng.uniform(0.08, 0.22, size=steps)
        name = f'B{j}'
        buildings_dyn.append(NS(name=name, time_step=steps, net_electricity_consumption=net, pricing=NS(electricity_pricing=price)))
        cond_dyn[name] = EvaluationCondition.WITH_STORAGE_AND_PV
    active_map = {f'B{j}': np.ones(steps, dtype=bool) for j in range(18)}
    active_map['B17'][:] = False
    active_set = {f'B{j}' for j in range(17)}
    topo = NS(
        member_active_mask=lambda name, length: active_map[name][:length],
        active_member_ids_at=lambda t: active_set,
        _active_member_history={0: tuple(f'B{j}' for j in range(17))},
    )
    env_dyn = NS(
        buildings=buildings_dyn,
        _all_buildings=buildings_dyn,
        _topology_service=topo,
        time_step=steps,
        topology_mode='dynamic',
        community_market_local_enabled=True,
        community_market_sell_ratio=0.73,
        community_market_grid_export_price=0.04,
        community_market_import_member_weights={},
        community_tariffs={},
        episode_tracker=NS(episode_start_time_step=0),
    )
    svc_dyn = CityLearnKPIService(env_dyn)
    exp_dyn = _reference_settled_cost_series(svc_dyn, condition_by_building=cond_dyn)
    act_dyn = svc_dyn._settled_cost_series(condition_by_building=cond_dyn)
    for name in exp_dyn:
        assert act_dyn[name].tobytes() == exp_dyn[name].tobytes(), name


def test_allocate_weighted_share_import_batch_preserves_nan_parity():
    imports = np.array([[1.0, 2.0, np.nan]], dtype='float64')
    traded = np.array([1.5], dtype='float64')
    weights = np.array([1.0, 1.0, 1.0], dtype='float64')
    ref = CityLearnKPIService._allocate_weighted_share_import(imports[0], float(traded[0]), weights)
    got = CityLearnKPIService._allocate_weighted_share_import_batch(imports, traded, weights)[0]
    assert np.array_equal(got, ref, equal_nan=True)
