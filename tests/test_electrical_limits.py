# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Shared kW budgets must remain pure and subordinate to runtime physics."""

from copy import deepcopy

import numpy as np
import pytest

from citylearn.agents.baseline import BusinessAsUsualAgent
from citylearn.citylearn import CityLearnEnv
from citylearn.internal.balance_audit import IndependentBalanceAudit
from citylearn.internal.electrical_limits import (
    allocate_electrical_service,
    electrical_service_violation_kw,
    limit_tolerance_kw,
)
from test_electrical_service_allocation_regressions import two_charger_schema
from private_access import charging_constraint_last_penalty_kwh, charging_constraints_state


def request(kw):
    return {'request_total_kw': kw, 'request_phase_kw': {'L1': kw}}


def test_allocation_does_not_change_inputs_or_share_results_between_calls():
    inputs = (2., {'L1': 2.}, {'a': request(8.), 'b': request(4.)},
              {'import_kw': 8.}, {'L1': {'import_kw': 8.}}, ['L1'])
    before = deepcopy(inputs)
    allocation = allocate_electrical_service(*inputs)
    assert inputs == before
    assert allocation.scales == pytest.approx({'a': .5, 'b': .5})
    assert allocation.total_kw == pytest.approx(8.)
    assert allocation.phase_kw == pytest.approx({'L1': 8.})
    # Exceedance uses max(total_excess, sum(phase_excess)) so overlapping limits are not double-counted (#520).
    assert allocation.requested_violation_kw == pytest.approx(6.)
    assert allocation.residual_violation_kw == 0.
    allocation.scales['a'] = 0.
    allocation.phase_kw['L1'] = 999.
    again = allocate_electrical_service(*inputs)
    assert again.scales['a'] == pytest.approx(.5)
    assert again.phase_kw['L1'] == pytest.approx(8.)


@pytest.mark.parametrize('direction', [1., -1.], ids=['import', 'export'])
def test_uncontrollable_overload_stays_visible_and_helpful_power_is_kept(direction):
    # Fixed 8 kW, 2 kW helpful opposite flow, 10 kW harmful request: even after
    # removing the latter, 1 kW exceeds the 5 kW limit. Do not claim feasibility.
    allocation = allocate_electrical_service(
        direction * 8., {'L1': direction * 8.},
        {'harmful': request(direction * 10.), 'helpful': request(-direction * 2.)},
        {'import_kw': 5., 'export_kw': 5.}, {}, ['L1'])
    assert allocation.scales == {'harmful': 0., 'helpful': 1.}
    assert allocation.total_kw == pytest.approx(direction * 6.)
    assert allocation.requested_violation_kw == pytest.approx(11.)
    assert allocation.residual_violation_kw == pytest.approx(1.)


@pytest.mark.parametrize('limit', [None, float('inf'), float('nan')], ids=['absent', 'infinite', 'nan'])
def test_unbounded_limits_preserve_requests(limit):
    allocation = allocate_electrical_service(
        2., {'L1': 2.}, {'a': request(10.)},
        {'import_kw': limit}, {'L1': {'import_kw': limit}}, ['L1'])
    assert allocation.scales == {'a': 1.}
    assert allocation.total_kw == 12.
    assert allocation.requested_violation_kw == allocation.residual_violation_kw == 0.


@pytest.mark.parametrize('direction', [1., -1.], ids=['import', 'export'])
def test_zero_limit_is_a_real_budget_and_does_not_increase_helpful_requests(direction):
    allocation = allocate_electrical_service(
        direction * 5., {'L1': direction * 5.},
        {'helpful': request(-direction * 2.), 'harmful': request(direction * 4.)},
        {'import_kw': 0., 'export_kw': 0.}, {}, ['L1'])
    assert allocation.scales == {'helpful': 1., 'harmful': 0.}
    assert allocation.total_kw == pytest.approx(direction * 3.)
    assert allocation.residual_violation_kw == pytest.approx(3.)


def test_no_controls_preserves_fixed_load_and_phase_pressure():
    allocation = allocate_electrical_service(
        12., {'L1': 7., 'L2': -3., 'L3': 8.}, {},
        {'import_kw': 10.}, {'L1': {'import_kw': 4.}, 'L2': {'export_kw': 1.}},
        ['L1', 'L2', 'L3'])
    assert allocation.scales == {}
    assert allocation.total_kw == 12.
    assert allocation.phase_kw == {'L1': 7., 'L2': -3., 'L3': 8.}
    # Total excess is 2 kW (12 - 10); phase excesses sum to 5 kW ((7 - 4) + (3 - 1)) -> max(2, 5) = 5 kW (#520).
    assert allocation.requested_violation_kw == allocation.residual_violation_kw == 5.
    assert electrical_service_violation_kw(
        12., allocation.phase_kw, {'import_kw': 10.},
        {'L1': {'import_kw': 4.}, 'L2': {'export_kw': 1.}}, ['L1', 'L2', 'L3']) == 5.


def test_prediction_leaves_device_and_runtime_accounting_state_untouched(tmp_path):
    env = CityLearnEnv(two_charger_schema(tmp_path, .2), central_agent=True,
                       episode_time_steps=5, random_seed=0, physics_invariant_checks=True,
                       render_mode='none', export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        policy = BusinessAsUsualAgent(env)
        building = env.buildings[0]
        state = deepcopy(charging_constraints_state(building))
        penalties = (building._charging_constraint_penalty_kwh, charging_constraint_last_penalty_kwh(building))
        chargers = list(building.electric_vehicle_chargers)
        stocks = [c.connected_electric_vehicle.battery.soc.copy() for c in chargers]
        meters = [c.electricity_consumption.copy() for c in chargers]
        policy.predict([])
        assert charging_constraints_state(building) == state
        assert (building._charging_constraint_penalty_kwh, charging_constraint_last_penalty_kwh(building)) == penalties
        for charger, stock, meter in zip(chargers, stocks, meters):
            np.testing.assert_array_equal(charger.connected_electric_vehicle.battery.soc, stock)
            np.testing.assert_array_equal(charger.electricity_consumption, meter)
    finally:
        env.close()


def test_runtime_caps_simultaneous_maximum_requests_and_balances(tmp_path):
    env = CityLearnEnv(two_charger_schema(tmp_path, .2), central_agent=True,
                       episode_time_steps=5, random_seed=0, physics_invariant_checks=True,
                       render_mode='none', export_kpis_on_episode_end=False)
    try:
        env.reset(seed=0)
        policy = BusinessAsUsualAgent(env)
        building = env.buildings[0]
        # Baselines submit simultaneous requests; the runtime shares the service limit.
        actions = [[1., 1.]]
        with IndependentBalanceAudit(env) as audit:
            env.step(actions)
            actual = [float(c.electricity_consumption[0]) for c in building.electric_vehicle_chargers]
            assert actual == pytest.approx([9.189344 / 4] * 2, abs=1e-6)
            assert building.net_electricity_consumption[0] * 4 == pytest.approx(20.7, abs=1e-5)
            while not env.terminated:
                env.step(policy.predict([]))
            assert audit.finish()['status'] == 'pass'
    finally:
        env.close()


def test_violation_uses_max_of_total_and_phase_sum_no_double_counting():
    """Regression test for #520: exceedance is max(total_excess, sum(phase_excess)), never 2x."""
    # Single-phase home encoded under three-phase limits (pt_rec_30 / pt_rec_100 pattern).
    single_in_three_total = {'import_kw': 6.9, 'export_kw': 0.0}
    single_in_three_phases = {
        'L1': {'import_kw': 6.9, 'export_kw': 0.0},
        'L2': {'import_kw': 0.0, 'export_kw': 0.0},
        'L3': {'import_kw': 0.0, 'export_kw': 0.0},
    }
    assert electrical_service_violation_kw(
        10.0, {'L1': 10.0, 'L2': 0.0, 'L3': 0.0},
        single_in_three_total, single_in_three_phases, ['L1', 'L2', 'L3'],
    ) == pytest.approx(3.1)
    assert electrical_service_violation_kw(
        -2.5, {'L1': -2.5, 'L2': 0.0, 'L3': 0.0},
        single_in_three_total, single_in_three_phases, ['L1', 'L2', 'L3'],
    ) == pytest.approx(2.5)

    # Balanced three-phase overload: total excess = 3.3 kW, sum of phase excesses = 3 * 1.1 = 3.3 kW -> 3.3 kW.
    three_phase_limits = {p: {'import_kw': 6.9, 'export_kw': 6.9} for p in ('L1', 'L2', 'L3')}
    assert electrical_service_violation_kw(
        24.0, {'L1': 8.0, 'L2': 8.0, 'L3': 8.0},
        {'import_kw': 20.7, 'export_kw': 20.7}, three_phase_limits, ['L1', 'L2', 'L3'],
    ) == pytest.approx(3.3)

    # Single phase overloaded while total stays within limit: max(0.0, 2.1) = 2.1 kW.
    assert electrical_service_violation_kw(
        10.0, {'L1': 9.0, 'L2': 0.5, 'L3': 0.5},
        {'import_kw': 20.7, 'export_kw': 20.7}, three_phase_limits, ['L1', 'L2', 'L3'],
    ) == pytest.approx(2.1)

    # Total exceeds a tighter site limit while all phases stay within per-phase limits: max(3.0, 0.0) = 3.0 kW.
    assert electrical_service_violation_kw(
        18.0, {'L1': 6.0, 'L2': 6.0, 'L3': 6.0},
        {'import_kw': 15.0, 'export_kw': 15.0}, three_phase_limits, ['L1', 'L2', 'L3'],
    ) == pytest.approx(3.0)

    # allocate_electrical_service requested and residual violations must match electrical_service_violation_kw.
    alloc = allocate_electrical_service(
        10.0, {'L1': 10.0, 'L2': 0.0, 'L3': 0.0}, {},
        single_in_three_total, single_in_three_phases, ['L1', 'L2', 'L3'],
    )
    assert alloc.requested_violation_kw == pytest.approx(3.1)
    assert alloc.residual_violation_kw == pytest.approx(3.1)


def _three_phase_request(kw: float, *, min_power_kw: float = 0.0):
    req = {
        'request_total_kw': kw,
        'request_phase_kw': {'L1': kw / 3.0, 'L2': kw / 3.0, 'L3': kw / 3.0},
    }
    if min_power_kw > 0.0:
        req['min_power_kw'] = min_power_kw
    return req


def test_deadband_redistribution_gives_freed_headroom_to_surviving_charger():
    """Regression test for #521: two chargers scaled below min_charging_power shed one and keep the other."""
    # Example from #521: two 11 kW chargers (min 4.14 kW) each request 5.0 kW into 6.0 kW headroom.
    alloc = allocate_electrical_service(
        0.0, {'L1': 0.0, 'L2': 0.0, 'L3': 0.0},
        {'c1': _three_phase_request(5.0, min_power_kw=4.14),
         'c2': _three_phase_request(5.0, min_power_kw=4.14)},
        {'import_kw': 6.0}, {p: {'import_kw': 2.0} for p in ('L1', 'L2', 'L3')}, ['L1', 'L2', 'L3'],
    )
    assert alloc.scales == pytest.approx({'c1': 1.0, 'c2': 0.0})
    assert alloc.total_kw == pytest.approx(5.0)
    assert alloc.requested_violation_kw == pytest.approx(4.0)
    assert alloc.residual_violation_kw == pytest.approx(0.0)

    # When both request 8.0 kW into 6.0 kW headroom, one is shed and the survivor fills all 6.0 kW.
    alloc_full = allocate_electrical_service(
        0.0, {'L1': 0.0, 'L2': 0.0, 'L3': 0.0},
        {'c1': _three_phase_request(8.0, min_power_kw=4.14),
         'c2': _three_phase_request(8.0, min_power_kw=4.14)},
        {'import_kw': 6.0}, {p: {'import_kw': 2.0} for p in ('L1', 'L2', 'L3')}, ['L1', 'L2', 'L3'],
    )
    assert alloc_full.scales == pytest.approx({'c1': 0.75, 'c2': 0.0})
    assert alloc_full.total_kw == pytest.approx(6.0)
    assert alloc_full.residual_violation_kw == pytest.approx(0.0)


def test_deadband_redistribution_drops_lower_request_first_and_returns_headroom_to_battery():
    """Regression test for #521: lower-request charger sheds first; battery receives freed headroom."""
    alloc_diff = allocate_electrical_service(
        0.0, {'L1': 0.0, 'L2': 0.0, 'L3': 0.0},
        {'c_small': _three_phase_request(4.5, min_power_kw=4.14),
         'c_large': _three_phase_request(5.5, min_power_kw=4.14)},
        {'import_kw': 6.0}, {}, ['L1', 'L2', 'L3'],
    )
    assert alloc_diff.scales == pytest.approx({'c_small': 0.0, 'c_large': 1.0})
    assert alloc_diff.total_kw == pytest.approx(5.5)

    # Charger scaled into deadband returns its freed headroom to a co-located battery (min_power_kw = 0).
    alloc_bess = allocate_electrical_service(
        0.0, {'L1': 0.0, 'L2': 0.0, 'L3': 0.0},
        {'ev': _three_phase_request(5.0, min_power_kw=4.14),
         'bess': _three_phase_request(5.0)},
        {'import_kw': 6.0}, {}, ['L1', 'L2', 'L3'],
    )
    assert alloc_bess.scales == pytest.approx({'ev': 0.0, 'bess': 1.0})
    assert alloc_bess.total_kw == pytest.approx(5.0)


def test_deadband_redistribution_v2g_infeasible_and_unscaled_near_full():
    """Regression test for #521: V2G discharge deadband, all-infeasible shedding, and unscaled near-full preservation."""
    # V2G discharging: two chargers request -8.0 kW (min_discharging_power = 4.14) into 6.0 kW export headroom.
    alloc_v2g = allocate_electrical_service(
        0.0, {'L1': 0.0, 'L2': 0.0, 'L3': 0.0},
        {'c1': _three_phase_request(-8.0, min_power_kw=4.14),
         'c2': _three_phase_request(-8.0, min_power_kw=4.14)},
        {'export_kw': 6.0}, {p: {'export_kw': 2.0} for p in ('L1', 'L2', 'L3')}, ['L1', 'L2', 'L3'],
    )
    assert alloc_v2g.scales == pytest.approx({'c1': 0.75, 'c2': 0.0})
    assert alloc_v2g.total_kw == pytest.approx(-6.0)
    assert alloc_v2g.residual_violation_kw == pytest.approx(0.0)

    # Headroom below every charger's minimum sheds all of them cleanly and reports base power only.
    alloc_none = allocate_electrical_service(
        2.0, {'L1': 2.0 / 3.0, 'L2': 2.0 / 3.0, 'L3': 2.0 / 3.0},
        {'c1': _three_phase_request(5.0, min_power_kw=4.14),
         'c2': _three_phase_request(5.0, min_power_kw=4.14)},
        {'import_kw': 5.0}, {}, ['L1', 'L2', 'L3'],
    )
    assert alloc_none.scales == pytest.approx({'c1': 0.0, 'c2': 0.0})
    assert alloc_none.total_kw == pytest.approx(2.0)

    # Unconstrained step with a near-full EV (feasible_kw = 2.0 < min_power_kw = 4.14, scale = 1.0) is NOT shed.
    alloc_topoff = allocate_electrical_service(
        0.0, {'L1': 0.0, 'L2': 0.0, 'L3': 0.0},
        {'ev_topoff': _three_phase_request(2.0, min_power_kw=4.14)},
        {'import_kw': 10.0}, {}, ['L1', 'L2', 'L3'],
    )
    assert alloc_topoff.scales == pytest.approx({'ev_topoff': 1.0})
    assert alloc_topoff.total_kw == pytest.approx(2.0)


def test_limit_tolerance_is_chosen_for_each_step_of_a_limit_series():
    limits_kw = np.array([82.8, 100.0, 100.1, 4000.0])
    np.testing.assert_allclose(limit_tolerance_kw(limits_kw, 1.0e-5), [1.0e-5, 1.0e-5, 5.005e-5, 2.0e-3])
