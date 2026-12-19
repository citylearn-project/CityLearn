# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Regression tests for CityLearn 3.9.1 PR1: physics, allocators, deferrables/escalators and KPI edge cases."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from citylearn.base import EpisodeTracker
from citylearn.citylearn import CityLearnEnv
from citylearn.data import ChargerSimulation
from citylearn.electric_vehicle import ElectricVehicle
from citylearn.electric_vehicle_charger import Charger
from citylearn.energy_model import Battery, Escalator
from citylearn.internal.balance_audit import IndependentBalanceAudit
from citylearn.internal.electrical_limits import allocate_electrical_service
from citylearn.internal.kpi import CityLearnKPIService
from citylearn.internal.kpi_equipment import compute_bess_metrics

MINUTE_DATASET = Path(__file__).resolve().parent / 'data' / 'minute_ev_demo'


# ---------------------------------------------------------------------------
# 1. EV `within_tolerance` two-sided feasibility replay (01-evs-chargers H2)
# ---------------------------------------------------------------------------

def _make_ev_departure_building(
    *,
    arrival_soc: float,
    target_soc: float,
    actual_soc: float,
    max_charging_power: float = 10.0,
    max_discharging_power: float = 0.0,
    loss_coefficient: float = 0.0,
    depth_of_discharge: float = 0.8,
    steps: int = 3,
    seconds_per_time_step: int = 3600,
    electrical_service_export_kw: float | None = None,
):
    tracker = EpisodeTracker(0, steps)
    tracker.next_episode(steps + 1, False, False, 0)
    battery = Battery(
        capacity=50.0,
        nominal_power=20.0,
        initial_soc=arrival_soc,
        efficiency=1.0,
        loss_coefficient=loss_coefficient,
        capacity_loss_coefficient=0.0,
        depth_of_discharge=depth_of_discharge,
        seconds_per_time_step=seconds_per_time_step,
        episode_tracker=tracker,
    )
    battery.reset()
    for t in range(steps):
        if t > 0:
            battery.next_time_step()
        battery.force_set_soc(actual_soc if t == steps - 1 else arrival_soc)
    ev = ElectricVehicle(
        battery=battery,
        name='EV_1',
        seconds_per_time_step=seconds_per_time_step,
        episode_tracker=tracker,
    )

    states = [1.0] * steps + [3.0]
    countdown = list(range(steps, 0, -1)) + [-1]
    req = [target_soc] * steps + [-0.1]
    arr = [arrival_soc] + [-0.1] * steps
    sim = ChargerSimulation(
        electric_vehicle_charger_state=np.array(states, dtype='float64'),
        electric_vehicle_id=np.array(['EV_1'] * steps + [''], dtype=object),
        electric_vehicle_departure_time=np.array(countdown, dtype='float64'),
        electric_vehicle_required_soc_departure=np.array(req, dtype='float64'),
        electric_vehicle_estimated_arrival_time=np.array([-1] * (steps + 1), dtype='float64'),
        electric_vehicle_estimated_soc_arrival=np.array(arr, dtype='float64'),
    )
    charger = Charger(
        charger_simulation=sim,
        charger_id='chg_1',
        max_charging_power=max_charging_power,
        max_discharging_power=max_discharging_power,
        efficiency=1.0,
        seconds_per_time_step=seconds_per_time_step,
        episode_tracker=tracker,
    )
    charger.reset()
    charger.past_connected_evs[:] = [ev] * steps + [None]

    building = SimpleNamespace(
        name='Building_1',
        time_step=steps,
        seconds_per_time_step=seconds_per_time_step,
        electric_vehicle_chargers=[charger],
        _charging_constraints_enabled=electrical_service_export_kw is not None,
        _electrical_service_enabled=electrical_service_export_kw is not None,
        _electrical_service_mode='single_phase',
        _electrical_service_limits=(
            {'total': {'export_kw': electrical_service_export_kw}, 'per_phase': {}}
            if electrical_service_export_kw is not None
            else {}
        ),
        _charger_phase_map={},
        simulate_power_outage=False,
    )
    env = SimpleNamespace(
        time_step=steps,
        seconds_per_time_step=seconds_per_time_step,
        topology_mode='static',
        ev_departure_within_tolerance=0.05,
        ev_departure_service_tolerance=0.05,
    )
    return CityLearnKPIService(env), building


def test_ev_within_tolerance_infeasible_when_over_target_on_unidirectional_charger():
    """H2: an EV arriving above target + tol at a unidirectional charger with no standby decay
    is infeasible for two-sided within_tolerance while remaining feasible for one-sided min_acceptable.
    """
    service, building = _make_ev_departure_building(
        arrival_soc=0.90,
        target_soc=0.70,
        actual_soc=0.90,
        max_charging_power=10.0,
        max_discharging_power=0.0,
        loss_coefficient=0.0,
        steps=2,
    )
    metrics = service._compute_ev_metrics(building)
    audit = metrics['_departure_audit']

    # One-sided target and min_acceptable are feasible and met (0.90 >= 0.70).
    assert metrics['departures_target_feasible'] == 1.0
    assert metrics['departures_min_acceptable_feasible'] == 1.0
    assert audit['target_feasible_count'] == 1
    assert audit['min_acceptable_feasible_count'] == 1

    # Two-sided within_tolerance ([0.65, 0.75]) is physically infeasible on a unidirectional charger.
    assert metrics['departures_within_tolerance_feasible'] == 0.0
    assert metrics['departures_within_tolerance_infeasible'] == 1.0
    assert audit['within_tolerance_feasible_count'] == 0
    assert audit['within_tolerance_infeasible_count'] == 1


def test_ev_within_tolerance_feasible_via_bidirectional_discharge_or_standby_decay():
    """H2: over-target EV becomes within_tolerance-feasible when bidirectional discharge or standby decay reaches target + tol."""
    # Bidirectional charger with no export cap can discharge from 0.90 into [0.65, 0.75].
    svc_v2g, bld_v2g = _make_ev_departure_building(
        arrival_soc=0.90,
        target_soc=0.70,
        actual_soc=0.72,
        max_charging_power=10.0,
        max_discharging_power=10.0,
        loss_coefficient=0.0,
        steps=2,
    )
    m_v2g = svc_v2g._compute_ev_metrics(bld_v2g)
    assert m_v2g['departures_within_tolerance_feasible'] == 1.0
    assert m_v2g['_departure_audit']['within_tolerance_feasible_count'] == 1

    # Bidirectional charger blocked by export_kw=0 (with 0 base load) cannot discharge -> infeasible.
    svc_blocked, bld_blocked = _make_ev_departure_building(
        arrival_soc=0.90,
        target_soc=0.70,
        actual_soc=0.90,
        max_charging_power=10.0,
        max_discharging_power=10.0,
        loss_coefficient=0.0,
        steps=2,
        electrical_service_export_kw=0.0,
    )
    m_blocked = svc_blocked._compute_ev_metrics(bld_blocked)
    assert m_blocked['departures_within_tolerance_feasible'] == 0.0
    assert m_blocked['_departure_audit']['within_tolerance_infeasible_count'] == 1

    # Unidirectional charger with standby loss 0.08/h over 4 steps: 0.90 * 0.92^3 = 0.7008 <= 0.75 -> feasible.
    svc_decay, bld_decay = _make_ev_departure_building(
        arrival_soc=0.90,
        target_soc=0.70,
        actual_soc=0.7008,
        max_charging_power=10.0,
        max_discharging_power=0.0,
        loss_coefficient=0.08,
        steps=4,
    )
    m_decay = svc_decay._compute_ev_metrics(bld_decay)
    assert m_decay['departures_within_tolerance_feasible'] == 1.0
    assert m_decay['_departure_audit']['within_tolerance_feasible_count'] == 1


def test_ev_within_tolerance_over_target_outage_distinguishes_unidirectional_vs_bidirectional():
    """H2: during an outage, an over-target EV is provably infeasible on a unidirectional charger
    but conservatively unknown (outage_supply_not_replayed) on a bidirectional V2B-capable charger.
    """
    svc_uni, bld_uni = _make_ev_departure_building(
        arrival_soc=0.90,
        target_soc=0.70,
        actual_soc=0.90,
        max_charging_power=10.0,
        max_discharging_power=0.0,
        loss_coefficient=0.0,
        steps=2,
    )
    bld_uni.power_outage_signal = [1, 1, 0]
    audit_uni = svc_uni._compute_ev_metrics(bld_uni)['_departure_audit']
    assert audit_uni['within_tolerance_infeasible_count'] == 1
    assert audit_uni['within_tolerance_unknown_outage_supply_not_replayed_count'] == 0

    svc_bi, bld_bi = _make_ev_departure_building(
        arrival_soc=0.90,
        target_soc=0.70,
        actual_soc=0.90,
        max_charging_power=10.0,
        max_discharging_power=10.0,
        loss_coefficient=0.0,
        steps=2,
    )
    bld_bi.power_outage_signal = [1, 1, 0]
    bld_bi.outage_vehicle_to_building = True
    audit_bi = svc_bi._compute_ev_metrics(bld_bi)['_departure_audit']
    assert audit_bi['within_tolerance_infeasible_count'] == 0
    assert audit_bi['within_tolerance_unknown_outage_supply_not_replayed_count'] == 1


# ---------------------------------------------------------------------------
# 2. Escalator outage action preservation & settled power_kw (02 H1 & M4)
# ---------------------------------------------------------------------------

def _build_escalator_outage_env(
    tmp_path: Path,
    *,
    steps: int = 5,
    outage_steps: tuple[int, ...] = (),
    solar_generation,
    minimum_state_steps: int = 1,
    standby_power: float = 1.0,
    slow_power: float = 4.0,
    normal_power: float = 10.0,
) -> CityLearnEnv:
    dataset = tmp_path / 'esc_case'
    shutil.copytree(MINUTE_DATASET, dataset)

    frame = pd.read_csv(dataset / 'Building_1.csv')
    n = len(frame)
    outage = np.zeros(n, dtype=int)
    for idx in outage_steps:
        outage[idx] = 1
    frame['power_outage'] = outage
    frame['cooling_demand'] = 0.0
    frame['heating_demand'] = 0.0
    frame['dhw_demand'] = 0.0
    frame['non_shiftable_load'] = 0.0
    frame['solar_generation'] = 0.0
    frame.loc[: len(solar_generation) - 1, 'solar_generation'] = list(solar_generation)
    frame.to_csv(dataset / 'Building_1.csv', index=False)

    pd.DataFrame({
        'time_step': range(n),
        'passengers_from_trains_15min': [20.0] * n,
        'background_pedestrians_15min': [0.0] * n,
        'passengers_expected_15min': [20.0] * n,
        'people_detected': [1.0] * n,
        'arriving_trains': [1.0] * n,
        'departing_trains': [0.0] * n,
        'minutes_to_next_train': [5.0] * n,
        'available': [1.0] * n,
    }).to_csv(dataset / 'escalator.csv', index=False)

    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    schema['physics_invariant_checks'] = True
    schema['actions']['escalator'] = {'active': True}
    schema['observations']['escalator_power_kw'] = {'active': True, 'shared_in_central_agent': False}
    building = schema['buildings']['Building_1']
    building['power_outage'] = {'simulate_power_outage': True, 'vehicle_to_building': False}
    building['electrical_storage']['attributes']['initial_soc'] = 0.0
    building['pv'] = {
        'type': 'citylearn.energy_model.PV',
        'autosize': False,
        'attributes': {'generation_mode': 'absolute', 'nominal_power': 50.0},
    }
    building['escalators'] = {
        'esc_1': {
            'simulation': 'escalator.csv',
            'attributes': {
                'standby_power': standby_power,
                'slow_power': slow_power,
                'normal_power': normal_power,
                'minimum_state_steps': minimum_state_steps,
                'service_threshold_passengers': 0.5,
            },
        }
    }
    env = CityLearnEnv(
        schema,
        central_agent=True,
        episode_time_steps=steps,
        random_seed=0,
        offline=True,
        render_mode='none',
        export_kpis_on_episode_end=False,
    )
    env.reset(seed=0)
    return env


def _step_named(env: CityLearnEnv, **named_actions: float):
    names = env.action_names[0]
    action = np.zeros(len(names), dtype='float32')
    for name, value in named_actions.items():
        action[names.index(name)] = value
    return env.step([action.tolist()])


def test_escalator_outage_preserves_action_for_islanded_pv_and_step_down(tmp_path):
    """H1: escalator runs in NORMAL on abundant islanded PV and steps down NORMAL -> SLOW when PV covers SLOW."""
    # Case A: minimum_state_steps=1, PV=5.0 kWh (> NORMAL 2.5 kWh) during outage at t=1.
    env_a = _build_escalator_outage_env(
        tmp_path / 'a',
        steps=4,
        outage_steps=(1,),
        solar_generation=[0.0, 5.0, 0.0, 0.0],
        minimum_state_steps=1,
    )
    try:
        esc = env_a.buildings[0].escalators[0]
        with IndependentBalanceAudit(env_a):
            _step_named(env_a, escalator_esc_1=0.0)
            _step_named(env_a, escalator_esc_1=1.0)
            assert esc.requested_state_history[1] == Escalator.STATE_NORMAL
            assert esc.state == Escalator.STATE_NORMAL
            assert float(esc.electricity_consumption[1]) == pytest.approx(2.5, abs=1e-6)
            assert bool(esc.service_met[1]) is True
            assert float(esc.unserved_passengers[1]) == pytest.approx(0.0)
            assert float(env_a.buildings[0].pv_curtailment[1]) == pytest.approx(2.5, abs=1e-6)
    finally:
        env_a.close()

    # Case B: minimum_state_steps=3, held in NORMAL from t=0, outage at t=1 with PV=1.5 kWh (> SLOW 1.0, < NORMAL 2.5).
    env_b = _build_escalator_outage_env(
        tmp_path / 'b',
        steps=4,
        outage_steps=(1,),
        solar_generation=[0.0, 1.5, 0.0, 0.0],
        minimum_state_steps=3,
    )
    try:
        esc = env_b.buildings[0].escalators[0]
        with IndependentBalanceAudit(env_b):
            _step_named(env_b, escalator_esc_1=1.0)
            assert esc.state == Escalator.STATE_NORMAL
            _step_named(env_b, escalator_esc_1=0.5)
            assert esc.requested_state_history[1] == Escalator.STATE_SLOW
            assert esc.state == Escalator.STATE_SLOW
            assert float(esc.electricity_consumption[1]) == pytest.approx(1.0, abs=1e-6)
            assert bool(esc.service_met[1]) is True
            assert float(env_b.buildings[0].pv_curtailment[1]) == pytest.approx(0.5, abs=1e-6)
    finally:
        env_b.close()


def test_escalator_observations_power_kw_reports_settled_actual_power(tmp_path):
    """M4: Escalator.observations()['power_kw'] is 0.0 at t=0 and 0.0 when clipped to 0 kWh in a zero-supply outage."""
    env = _build_escalator_outage_env(
        tmp_path,
        steps=4,
        outage_steps=(1,),
        solar_generation=[0.0, 0.0, 0.0, 0.0],
        minimum_state_steps=1,
        standby_power=1.0,
        slow_power=4.0,
        normal_power=10.0,
    )
    try:
        esc = env.buildings[0].escalators[0]
        # Before any step settles, settled power_kw is 0.0 (not nameplate standby_power=1.0).
        assert esc.observations()['power_kw'] == pytest.approx(0.0)

        # Step 0 (normal grid): NORMAL -> 10.0 kW settled.
        _step_named(env, escalator_esc_1=1.0)
        assert esc.observations()['power_kw'] == pytest.approx(10.0)

        # Step 1 (outage, 0 PV): clipped to 0.0 kWh -> power_kw must be 0.0 (never standby_power=1.0).
        _step_named(env, escalator_esc_1=0.0)
        assert float(esc.electricity_consumption[1]) == pytest.approx(0.0)
        assert esc.observations()['power_kw'] == pytest.approx(0.0)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 3. Nearly-full EV deadband cliff-shedding & float epsilon (01 M1 / 03 M4 / L4)
# ---------------------------------------------------------------------------

def test_allocate_electrical_service_min_power_float_epsilon():
    """L4: allocated power at min_kw - 1e-15 (float rounding) must not be shed."""
    # Exact boundary: 3 controls sharing 12.42 kW -> 4.14 kW each; nudge limit down by 1e-13 so allocated < min by ~3e-14.
    limit = 12.42 - 1.0e-13
    req = {'request_total_kw': 5.0, 'request_phase_kw': {'L1': 5.0}, 'min_power_kw': 4.14}
    alloc = allocate_electrical_service(
        0.0,
        {'L1': 0.0},
        {'c1': req, 'c2': req, 'c3': req},
        {'import_kw': limit},
        {},
        ['L1'],
    )
    assert all(scale > 0.0 for scale in alloc.scales.values())
    assert alloc.total_kw == pytest.approx(12.42, abs=1e-9)


def test_nearly_full_ev_not_cliff_shed_under_mild_congestion(tmp_path):
    """M1/M4: a nearly-full EV needing 2.0 kW (< min_charging_power=4.0 kW) finishes top-off under mild congestion."""
    dataset = tmp_path / 'near_full_ev'
    shutil.copytree(MINUTE_DATASET, dataset)

    frame = pd.read_csv(dataset / 'Building_1.csv')
    frame['cooling_demand'] = 0.0
    frame['heating_demand'] = 0.0
    frame['dhw_demand'] = 0.0
    frame['solar_generation'] = 0.0
    frame['non_shiftable_load'] = 1.0  # 1.0 kWh / 0.25 h = 4.0 kW base load.
    frame.to_csv(dataset / 'Building_1.csv', index=False)

    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    schema['physics_invariant_checks'] = True
    schema['actions']['electrical_storage']['active'] = False
    building_cfg = schema['buildings']['Building_1']
    building_cfg['electrical_service'] = {
        'mode': 'single_phase',
        'limits': {'total': {'import_kw': 11.5, 'export_kw': 20.0}},
    }

    c1_cfg = building_cfg['chargers']['charger_1_1']
    c1_cfg['noise_std'] = 0.0
    c1_cfg['attributes'].update(
        max_charging_power=10.0,
        min_charging_power=4.0,
        max_discharging_power=10.0,
        min_discharging_power=4.0,
        efficiency=1.0,
        charge_efficiency_curve=[[0.0, 1.0], [1.0, 1.0]],
        discharge_efficiency_curve=[[0.0, 1.0], [1.0, 1.0]],
    )
    c2_cfg = json.loads(json.dumps(c1_cfg))
    c2_cfg['charger_simulation'] = 'charger_1_2.csv'
    building_cfg['chargers']['charger_1_2'] = c2_cfg

    ev1_cfg = schema['electric_vehicles_def']['Electric_Vehicle_1']
    ev1_cfg['battery']['attributes'] = dict(
        capacity=50.0,
        nominal_power=10.0,
        initial_soc=0.99,  # Needs 0.5 kWh = 2.0 kW over 15 min (< min_charging_power 4.0 kW).
        efficiency=1.0,
        depth_of_discharge=0.8,
        loss_coefficient=0.0,
        capacity_loss_coefficient=0.0,
        power_efficiency_curve=[[0.0, 1.0], [1.0, 1.0]],
        capacity_power_curve=[[0.0, 1.0], [1.0, 1.0]],
    )
    ev2_cfg = json.loads(json.dumps(ev1_cfg))
    ev2_cfg['battery']['attributes']['initial_soc'] = 0.50
    schema['electric_vehicles_def']['Electric_Vehicle_2'] = ev2_cfg

    sched = pd.read_csv(dataset / 'charger_1_1.csv')
    sched['electric_vehicle_charger_state'] = 1
    sched['electric_vehicle_id'] = 'Electric_Vehicle_1'
    sched['electric_vehicle_estimated_soc_arrival'] = -0.1
    sched.loc[0, 'electric_vehicle_estimated_soc_arrival'] = 0.99
    sched.to_csv(dataset / 'charger_1_1.csv', index=False)

    sched2 = sched.copy()
    sched2['electric_vehicle_id'] = 'Electric_Vehicle_2'
    sched2.loc[0, 'electric_vehicle_estimated_soc_arrival'] = 0.50
    sched2.to_csv(dataset / 'charger_1_2.csv', index=False)

    env = CityLearnEnv(
        schema,
        central_agent=True,
        episode_time_steps=4,
        random_seed=0,
        render_mode='none',
        export_kpis_on_episode_end=False,
    )
    try:
        env.reset(seed=0)
        building = env.buildings[0]
        c1, c2 = building.electric_vehicle_chargers[0], building.electric_vehicle_chargers[1]
        with IndependentBalanceAudit(env):
            # Headroom is 11.5 - 4.0 = 7.5 kW. C1 needs 2.0 kW top-off, C2 requests 7.0 kW (total 9.0 > 7.5).
            _step_named(
                env,
                electric_vehicle_storage_charger_1_1=1.0,
                electric_vehicle_storage_charger_1_2=0.70,
            )
            c1_kw = float(c1.electricity_consumption[0]) * 4.0
            c2_kw = float(c2.electricity_consumption[0]) * 4.0
            net_kw = float(building.net_electricity_consumption[0]) * 4.0
            # C1 must NOT be cliff-shed to 0.0 kW; it tops off at 2.0 kW while C2 takes remaining 5.5 kW.
            assert c1_kw == pytest.approx(2.0, abs=1e-4)
            assert c2_kw == pytest.approx(5.5, abs=1e-4)
            assert net_kw == pytest.approx(11.5, abs=1e-4)
            assert float(c1.past_connected_evs[0].battery.soc[0]) == pytest.approx(1.0, abs=1e-5)
    finally:
        env.close()


def test_nearly_full_ev_shed_cleanly_when_headroom_below_topoff_and_v2g_near_min_soc(tmp_path):
    """M1/M4: top-off EV sheds cleanly when headroom < feasible_kw; V2G bottom-off near min_soc is preserved."""
    # Severe congestion: headroom 1.5 kW < top-off 2.0 kW -> top-off sheds so BESS uses all 1.5 kW with 0 violation.
    alloc = allocate_electrical_service(
        4.0,
        {'L1': 4.0},
        {
            'ev_topoff': {
                'request_total_kw': 2.0,
                'request_phase_kw': {'L1': 2.0},
                'min_power_kw': 2.0,
                'non_scalable': True,
            },
            'bess': {'request_total_kw': 5.0, 'request_phase_kw': {'L1': 5.0}},
        },
        {'import_kw': 5.5},
        {},
        ['L1'],
    )
    assert alloc.scales == pytest.approx({'ev_topoff': 0.0, 'bess': 0.3})
    assert alloc.total_kw == pytest.approx(5.5)
    assert alloc.residual_violation_kw == pytest.approx(0.0)

    # Symmetric V2G near-min_soc bottom-off (-2.0 kW, min_discharging_power=4.0) with mild export congestion.
    alloc_v2g = allocate_electrical_service(
        0.0,
        {'L1': 0.0},
        {
            'ev_bottomoff': {
                'request_total_kw': -2.0,
                'request_phase_kw': {'L1': -2.0},
                'min_power_kw': 2.0,
                'non_scalable': True,
            },
            'ev_other': {
                'request_total_kw': -7.0,
                'request_phase_kw': {'L1': -7.0},
                'min_power_kw': 4.0,
            },
        },
        {'export_kw': 7.5},
        {},
        ['L1'],
    )
    assert alloc_v2g.scales == pytest.approx({'ev_bottomoff': 1.0, 'ev_other': 5.5 / 7.0})
    assert alloc_v2g.total_kw == pytest.approx(-7.5)
    assert alloc_v2g.residual_violation_kw == pytest.approx(0.0)


def test_apply_electrical_service_constraints_preserves_boundary_min_power_charger():
    """Review High #1: _charger_action_from_power_kw matches allocate_electrical_service 1e-9 tolerance."""
    from citylearn.internal.building_ops import BuildingOpsService

    # 7.4 * (2.0 / 7.4) rounds to 1.9999999999999998 in float64 (< 2.0 by 2.2e-16).
    c1 = SimpleNamespace(
        max_charging_power=7.4, min_charging_power=2.0,
        max_discharging_power=7.4, min_discharging_power=2.0,
    )
    c2 = SimpleNamespace(
        max_charging_power=7.4, min_charging_power=0.0,
        max_discharging_power=7.4, min_discharging_power=0.0,
    )
    building = SimpleNamespace(
        _electrical_service_enabled=True,
        _electrical_service_mode='single_phase',
        _electrical_service_default_split='balanced',
        _charger_lookup={'c1': c1, 'c2': c2},
        _charger_phase_map={'c1': 'L1', 'c2': 'L1'},
        electrical_storage=SimpleNamespace(nominal_power=0.0),
        electrical_storage_phase_connection='L1',
        seconds_per_time_step=900,
        _electrical_service_limits={'total': {'import_kw': 4.0, 'export_kw': 4.0}, 'per_phase': {}},
        _record_charging_constraint_state=lambda **kwargs: None,
    )
    ops = BuildingOpsService(building)
    ops._estimate_non_controllable_base_power = lambda actions, escalator_actions=None: (0.0, {'L1': 0.0})
    building._ops_service = ops

    actions, _ = ops._apply_electrical_service_constraints({'c1': 1.0, 'c2': 1.0}, None)
    assert actions['c1'] * 7.4 == pytest.approx(2.0, abs=1e-9)
    assert Charger._deadband_power_kw(actions['c1'], 7.4, 2.0) == pytest.approx(2.0)
    assert actions['c2'] * 7.4 == pytest.approx(2.0, abs=1e-9)

    # Symmetric V2G discharge boundary check.
    dis_actions, _ = ops._apply_electrical_service_constraints({'c1': -1.0, 'c2': -1.0}, None)
    assert dis_actions['c1'] * 7.4 == pytest.approx(-2.0, abs=1e-9)
    assert Charger._deadband_power_kw(dis_actions['c1'], 7.4, 2.0) == pytest.approx(2.0)
    assert dis_actions['c2'] * 7.4 == pytest.approx(-2.0, abs=1e-9)


def test_infeasible_non_scalable_control_pre_shed_does_not_shed_feasible_peer_on_other_phase():
    """Review Low #3: individually phase-infeasible non_scalable control is pre-shed so a feasible peer stays active."""
    # c_l1 requests 3.5 kW non-scalable on L1 (limit 3.0 kW -> individually infeasible).
    # c_l2 requests 4.5 kW (min 4.0 kW) on L2 (limit 5.0 kW, total limit 5.0 kW -> completely feasible alone).
    # Without pre-shedding, total scaling pushes c_l2 to 1.5 kW (< 3.0 kW for c_l1), wrongly shedding c_l2 first.
    alloc = allocate_electrical_service(
        0.0,
        {'L1': 0.0, 'L2': 0.0, 'L3': 0.0},
        {
            'c_l1': {
                'request_total_kw': 3.5,
                'request_phase_kw': {'L1': 3.5, 'L2': 0.0, 'L3': 0.0},
                'min_power_kw': 3.5,
                'non_scalable': True,
            },
            'c_l2': {
                'request_total_kw': 4.5,
                'request_phase_kw': {'L1': 0.0, 'L2': 4.5, 'L3': 0.0},
                'min_power_kw': 4.0,
            },
        },
        {'import_kw': 5.0},
        {'L1': {'import_kw': 3.0}, 'L2': {'import_kw': 5.0}, 'L3': {'import_kw': 5.0}},
        ['L1', 'L2', 'L3'],
    )
    assert alloc.scales == pytest.approx({'c_l1': 0.0, 'c_l2': 1.0})
    assert alloc.total_kw == pytest.approx(4.5)
    assert alloc.residual_violation_kw == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 4. Deferrable terminal-step service_summary & deferrable_appliances_dict (02 M1 & M2)
# ---------------------------------------------------------------------------

def test_deferrable_terminal_step_miss_in_service_summary_and_terminal_can_start(tmp_path):
    """M1: a pending cycle whose latest_start_time_step == last_action_step is counted missed in service_summary()."""
    dataset = tmp_path / 'def_term'
    shutil.copytree(MINUTE_DATASET, dataset)

    pd.DataFrame([
        {'profile_id': 'p1', 'duration_steps': 1, 'total_energy_kwh': 0.25, 'load_profile': json.dumps([0.25])},
    ]).to_csv(dataset / 'washer_profiles.csv', index=False)
    # Episode of 4 steps -> action steps 0, 1, 2; terminal observation at t=3.
    # Cycle c1 has latest_start_time_step == 2 (the last action step).
    pd.DataFrame([
        {
            'cycle_id': 'c1',
            'profile_id': 'p1',
            'earliest_start_time_step': 1,
            'latest_start_time_step': 2,
            'deadline_time_step': 2,
            'priority': 1.0,
            'must_run': True,
        },
    ]).to_csv(dataset / 'washer_schedule.csv', index=False)

    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    schema['actions']['deferrable_appliance'] = {'active': True}
    schema['observations']['deferrable_appliance_can_start'] = {'active': True, 'shared_in_central_agent': False}
    schema['buildings']['Building_1']['deferrable_appliances'] = {
        'washer_1': {
            'type': 'citylearn.energy_model.DeferrableAppliance',
            'cycle_profiles_file': 'washer_profiles.csv',
            'flexibility_schedule_file': 'washer_schedule.csv',
        }
    }

    env = CityLearnEnv(
        schema,
        central_agent=True,
        episode_time_steps=4,
        random_seed=0,
        render_mode='none',
        export_kpis_on_episode_end=False,
    )
    try:
        env.reset(seed=0)
        building = env.buildings[0]
        appliance = building.deferrable_appliances[0]
        zero = [[0.0] * env.action_space[0].shape[0]]
        while not env.terminated:
            obs, *_ = env.step(zero)

        # ServiceLedger already marks c1 missed; service_summary() must agree!
        audit_records = [r for r in appliance.service_audit()['records'] if r['included']]
        assert len(audit_records) == 1
        assert audit_records[0]['state'] == 'missed'
        summary = appliance.service_summary()
        assert summary['missed_cycles'] == 1.0
        assert summary['unserved_energy_kwh'] == pytest.approx(0.25)
        assert summary['service_level_ratio'] == pytest.approx(0.0)

        # Terminal observation must report can_start == 0.0 (no further control steps exist).
        can_start_idx = env.observation_names[0].index('deferrable_appliance_washer_1_can_start')
        assert float(obs[0][can_start_idx]) == pytest.approx(0.0)
        assert building._ops_service.deferrable_appliance_observations(appliance)['can_start'] == pytest.approx(0.0)
    finally:
        env.close()


def test_deferrable_appliances_dict_can_start_matches_causal_gating(tmp_path):
    """M2: deferrable_appliances_dict['can_start'] applies building-level outage & headroom gating."""
    dataset = tmp_path / 'def_dict'
    shutil.copytree(MINUTE_DATASET, dataset)

    frame = pd.read_csv(dataset / 'Building_1.csv')
    frame['power_outage'] = 0
    frame.loc[0, 'power_outage'] = 1  # Active outage at t=0.
    frame.to_csv(dataset / 'Building_1.csv', index=False)

    pd.DataFrame([
        {'profile_id': 'p1', 'duration_steps': 1, 'total_energy_kwh': 0.5, 'load_profile': json.dumps([0.5])},
    ]).to_csv(dataset / 'washer_profiles.csv', index=False)
    pd.DataFrame([
        {
            'cycle_id': 'c1',
            'profile_id': 'p1',
            'earliest_start_time_step': 0,
            'latest_start_time_step': 2,
            'deadline_time_step': 2,
            'priority': 1.0,
            'must_run': True,
        },
    ]).to_csv(dataset / 'washer_schedule.csv', index=False)

    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    schema['actions']['deferrable_appliance'] = {'active': True}
    schema['observations']['deferrable_appliance_can_start'] = {'active': True, 'shared_in_central_agent': False}
    schema['buildings']['Building_1']['power_outage'] = {'simulate_power_outage': True}
    schema['buildings']['Building_1']['electrical_storage']['attributes']['initial_soc'] = 0.0
    schema['buildings']['Building_1']['deferrable_appliances'] = {
        'washer_1': {
            'type': 'citylearn.energy_model.DeferrableAppliance',
            'cycle_profiles_file': 'washer_profiles.csv',
            'flexibility_schedule_file': 'washer_schedule.csv',
        }
    }

    env = CityLearnEnv(
        schema,
        central_agent=True,
        episode_time_steps=4,
        random_seed=0,
        render_mode='none',
        export_kpis_on_episode_end=False,
    )
    try:
        obs, _ = env.reset(seed=0)
        building = env.buildings[0]
        can_start_idx = env.observation_names[0].index('deferrable_appliance_washer_1_can_start')
        flat_can_start = float(obs[0][can_start_idx])
        obs_data = building._ops_service.get_observations_data(observation_names={'deferrable_appliances_dict'})
        dict_can_start = float(obs_data['deferrable_appliances_dict']['washer_1']['can_start'])
        assert flat_can_start == pytest.approx(0.0)
        assert dict_can_start == pytest.approx(0.0)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 5. KPI edge cases (04-kpis-units-perf F2, F3, F4, F9)
# ---------------------------------------------------------------------------

def test_evaluate_v2_at_t0_does_not_leak_passive_load_into_shape_or_bess_kpis():
    """F2, F3 & F9: evaluate_v2() immediately after reset() (0 executed steps) emits NaN/None for shape & BESS health KPIs."""
    env = CityLearnEnv(
        'pt_rec_4',
        interface='entity',
        episode_time_steps=8,
        random_seed=0,
        render_mode='none',
        export_kpis_on_episode_end=False,
    )
    try:
        env.reset(seed=0)
        assert env.time_step == 0
        df = env.evaluate_v2(include_business_as_usual=True)

        def val(name: str, metric: str):
            row = df[(df['name'] == name) & (df['cost_function'] == metric)]
            assert not row.empty, f'Missing KPI {metric} for {name}'
            return row['value'].iloc[0]

        for metric in (
            'district_energy_grid_shape_quality_peak_daily_average_control_kw',
            'district_energy_grid_shape_quality_peak_all_time_average_control_kw',
            'district_energy_grid_shape_quality_load_factor_penalty_daily_average_control_ratio',
            'district_energy_grid_shape_quality_load_factor_penalty_monthly_average_control_ratio',
            'district_energy_grid_shape_quality_ramping_average_control_kw',
            'district_battery_health_equivalent_full_cycles_count',
            'district_battery_health_capacity_fade_ratio',
        ):
            assert pd.isna(val('District', metric)), f'{metric} leaked non-NaN at t=0: {val("District", metric)}'

        # F3: compute_bess_metrics with default t_final=None at env.time_step==0 caps at _last_executed_step (-1).
        b0 = env.buildings[0]
        bess_t0 = compute_bess_metrics(env._kpi_service, b0, t_start=0, t_final=None)
        assert bess_t0['bess_equivalent_full_cycles'] is None
        assert bess_t0['bess_capacity_fade_ratio'] is None
        assert pd.isna(val(b0.name, 'building_battery_health_equivalent_full_cycles_count'))
        assert pd.isna(val(b0.name, 'building_battery_health_capacity_fade_ratio'))
    finally:
        env.close()


def test_compute_bess_metrics_masks_inactive_dynamic_topology_intervals():
    """F3: compute_bess_metrics masks out storage charge/discharge on inactive dynamic-topology steps."""
    storage = SimpleNamespace(
        capacity=10.0,
        degraded_capacity=9.9,
        gross_energy_charge=np.array([1.0, 2.0, 3.0, 4.0], dtype='float64'),
        gross_energy_discharge=np.array([0.5, 1.5, 2.5, 3.5], dtype='float64'),
    )
    building = SimpleNamespace(
        name='Building_1',
        time_step=4,
        electrical_storage=storage,
    )
    # Active only at steps 0 and 3 (inactive during steps 1 and 2).
    topology = SimpleNamespace(
        active_member_ids_at=lambda t: {'Building_1'} if t in (0, 3) else set()
    )
    env = SimpleNamespace(
        time_step=4,
        topology_mode='dynamic',
        _topology_service=topology,
    )
    kpi = CityLearnKPIService(env)
    kpi._storages_for_metrics = lambda b: [b.electrical_storage]

    result = compute_bess_metrics(kpi, building, t_start=0, t_final=3)
    assert result['bess_charge_total_kwh'] == pytest.approx(1.0 + 4.0)
    assert result['bess_discharge_total_kwh'] == pytest.approx(0.5 + 3.5)
    assert result['bess_throughput_total_kwh'] == pytest.approx(9.0)


def test_negligible_reference_filter_applies_to_bess_efc_and_capacity_fade_ratios():
    """F4: #403 1% negligible-reference filter undefines equivalent_full_cycles_ratio and capacity_fade_ratio consistently."""
    records = {}

    def add_pair(level, name, subfamily, metric, unit, control, bau, ratio_val):
        c_key = f'{level}_battery_{subfamily}_{metric}_{unit}'
        b_key = f'{level}_battery_{subfamily}_{metric}_business_as_usual_{unit}'
        r_key = f'{level}_battery_ratio_to_business_as_usual_{metric}_ratio'
        for k, v in ((c_key, control), (b_key, bau), (r_key, ratio_val)):
            records[(level, name, k)] = {'level': level, 'name': name, 'cost_function': k, 'value': v}

    # Building_1 & Building_2 have normal BAU cycling; Building_15 has negligible BAU (< 1% of member mean).
    for name, (c_efc, b_efc), (c_fade, b_fade) in [
        ('Building_1', (12.0, 10.0), (0.012, 0.010)),
        ('Building_2', (9.0, 10.0), (0.009, 0.010)),
        ('Building_15', (12.0, 0.005), (0.012, 0.000005)),
        ('District', (11.0, 6.668), (0.011, 0.006668)),
    ]:
        level = 'district' if name == 'District' else 'building'
        add_pair(level, name, 'health', 'equivalent_full_cycles', 'count', c_efc, b_efc, c_efc / b_efc)
        add_pair(level, name, 'health', 'capacity_fade', 'ratio', c_fade, b_fade, c_fade / b_fade)

    CityLearnKPIService._undefine_zero_over_zero_ratios(object.__new__(CityLearnKPIService), records)

    assert records[('building', 'Building_15', 'building_battery_ratio_to_business_as_usual_equivalent_full_cycles_ratio')]['value'] is None
    assert records[('building', 'Building_15', 'building_battery_ratio_to_business_as_usual_capacity_fade_ratio')]['value'] is None
    assert records[('building', 'Building_1', 'building_battery_ratio_to_business_as_usual_equivalent_full_cycles_ratio')]['value'] == pytest.approx(1.2)
    assert records[('building', 'Building_1', 'building_battery_ratio_to_business_as_usual_capacity_fade_ratio')]['value'] == pytest.approx(1.2)
    assert records[('district', 'District', 'district_battery_ratio_to_business_as_usual_equivalent_full_cycles_ratio')]['value'] == pytest.approx(11.0 / 6.668)


# ---------------------------------------------------------------------------
# 6. `ev_soc_carryover` disjoint boundary standby loss (01-evs-chargers M5)
# ---------------------------------------------------------------------------

def test_ev_soc_carryover_disjoint_boundary_applies_standby_loss(tmp_path):
    """M5: ev_soc_carryover applies one boundary standby-loss step on disjoint splits consistently with shared splits."""
    dataset = tmp_path / 'carry_disjoint'
    shutil.copytree(MINUTE_DATASET, dataset)
    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    ev_batt = schema['electric_vehicles_def']['Electric_Vehicle_1']['battery']['attributes']
    ev_batt['initial_soc'] = 0.80
    ev_batt['loss_coefficient'] = 0.05

    charger_df = pd.read_csv(dataset / 'charger_1_1.csv')
    charger_df['electric_vehicle_charger_state'] = 1
    charger_df['electric_vehicle_id'] = 'Electric_Vehicle_1'
    charger_df['electric_vehicle_departure_time'] = np.arange(len(charger_df), 0, -1)
    charger_df['electric_vehicle_required_soc_departure'] = 0.9
    charger_df['electric_vehicle_estimated_soc_arrival'] = -0.1
    charger_df.loc[0, 'electric_vehicle_estimated_soc_arrival'] = 0.80
    charger_df.to_csv(dataset / 'charger_1_1.csv', index=False)

    schema_path = dataset / 'schema.json'
    schema_path.write_text(json.dumps(schema), encoding='utf-8')

    env = CityLearnEnv(
        str(schema_path),
        central_agent=True,
        simulation_start_time_step=0,
        simulation_end_time_step=7,
        episode_time_steps=[(0, 3), (4, 7)],
        episode_split_boundary='disjoint',
        ev_soc_carryover=True,
        random_seed=0,
        render_mode='none',
        export_kpis_on_episode_end=False,
    )
    try:
        env.reset(seed=0)
        zero = [[0.0] * env.action_space[0].shape[0]]
        while not env.terminated:
            env.step(zero)
        ev = env.electric_vehicles[0]
        ep1_last_soc = float(ev.battery.soc[ev.battery.time_step])
        step_loss = float(ev.battery.step_loss_fraction)
        assert step_loss > 0.0

        env.reset(seed=0)
        ep2_start_soc = float(env.electric_vehicles[0].battery.soc[0])
        # Disjoint split skips boundary row 3 between ep1 last control step (2) and ep2 start (4): 2 standby steps.
        assert ep2_start_soc == pytest.approx(ep1_last_soc * ((1.0 - step_loss) ** 2), abs=1e-6)
    finally:
        env.close()
