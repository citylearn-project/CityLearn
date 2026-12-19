# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from citylearn.citylearn import CityLearnEnv
from citylearn.internal import ev_departure_audit
from private_access import kpi_service


FIXTURE = Path(__file__).parent / 'data' / 'minute_ev_demo'
TRIP_COLUMN = 'electric_vehicle_trip_energy_kwh'


def make_schema(directory, trips=None):
    shutil.copytree(FIXTURE, directory)
    schema_path = directory / 'schema.json'
    schema = json.loads(schema_path.read_text(encoding='utf-8'))
    ev = schema['electric_vehicles_def']['Electric_Vehicle_1']
    ev['battery']['attributes']['loss_coefficient'] = 0.0
    schema_path.write_text(json.dumps(schema), encoding='utf-8')

    csv_path = directory / 'charger_1_1.csv'
    schedule = pd.read_csv(csv_path)
    schedule['electric_vehicle_charger_state'] = [1, 1, 3, 3, 3, 1, 1, 3]
    schedule['electric_vehicle_departure_time'] = [2, 1, np.nan, np.nan, np.nan, 2, 1, np.nan]
    schedule['electric_vehicle_current_soc'] = [.4, np.nan, np.nan, np.nan, np.nan, .55, np.nan, np.nan]
    if trips is not None:
        schedule[TRIP_COLUMN] = trips
    schedule.to_csv(csv_path, index=False)
    return schema_path


@pytest.mark.parametrize('second_trip', [3.0, -2.0, 99.0, -99.0, None])
def test_replay_applies_trip_energy_to_policy_dependent_soc(tmp_path, second_trip):
    path = make_schema(tmp_path / 'trace', [2.0, None, None, None, None, second_trip, None, None])
    arrivals = []
    for charge in (0.0, 1.0):
        env = CityLearnEnv(str(path), central_agent=True, random_seed=0)
        try:
            env.reset()
            charger = env.buildings[0].electric_vehicle_chargers[0]
            ev = charger.connected_electric_vehicle
            assert ev.battery.soc[0] == pytest.approx(.3)

            actions = [[charge if name == 'electric_vehicle_storage_charger_1_1' else 0.0
                        for name in env.action_names[0]]]
            while env.time_step < 5:
                env.step(actions)

            departure = float(ev.battery.soc[1])
            np.testing.assert_allclose(ev.battery.soc[2:5], departure, atol=1e-6)
            expected = .55 if second_trip is None else np.clip(
                departure - second_trip / ev.battery.capacity,
                0.0,
                ev.battery.degraded_capacity / ev.battery.capacity,
            )
            arrivals.append(float(ev.battery.soc[5]))
            assert arrivals[-1] == pytest.approx(expected, abs=1e-6)

            service = kpi_service(env)
            simulation = charger.charger_simulation
            states = simulation.electric_vehicle_charger_state
            start, kpi_soc = service._ev_kpi_connection_boundary(charger, simulation, ev, states, 6)
            reason, audit_soc = ev_departure_audit.prerequisites(service, charger, simulation, ev, states, start, .8)
            assert start == 5
            assert reason is None
            assert kpi_soc == pytest.approx(expected, abs=1e-6)
            assert audit_soc == pytest.approx(expected, abs=1e-6)
        finally:
            env.close()

    if second_trip in (3.0, -2.0):
        assert arrivals[1] > arrivals[0]


@pytest.mark.parametrize('current, estimated, expected', [(.55, .7, .55), (None, .7, .7), (None, None, .25)])
def test_replay_initializes_independent_slices_from_recorded_soc(tmp_path, current, estimated, expected):
    path = make_schema(tmp_path / 'trace', [2.0, None, None, None, None, 3.0, None, None])
    csv_path = path.parent / 'charger_1_1.csv'
    schedule = pd.read_csv(csv_path)
    schedule.loc[5, 'electric_vehicle_current_soc'] = current
    schedule.loc[5, 'electric_vehicle_estimated_soc_arrival'] = None if estimated is None else estimated * 100
    schedule.to_csv(csv_path, index=False)
    env = CityLearnEnv(str(path), simulation_start_time_step=5, simulation_end_time_step=7, episode_time_steps=3)
    try:
        env.reset()
        ev = env.buildings[0].electric_vehicle_chargers[0].connected_electric_vehicle
        assert ev.battery.soc[0] == pytest.approx(expected)
    finally:
        env.close()


@pytest.mark.parametrize('row, value', [(3, 0.0), (0, 'bad'), (0, 'inf'), (0, '-inf')])
def test_replay_rejects_invalid_trip_energy(tmp_path, row, value):
    trips = [None] * 8
    trips[row] = value
    path = make_schema(tmp_path / 'trace', trips)
    with pytest.raises(ValueError, match=TRIP_COLUMN):
        CityLearnEnv(str(path), central_agent=True, random_seed=0)


def test_blank_trip_energy_preserves_standard_csv(tmp_path):
    original = make_schema(tmp_path / 'ordinary')
    blank = make_schema(tmp_path / 'blank', [None] * 8)

    def run(path):
        env = CityLearnEnv(str(path), central_agent=True, random_seed=0)
        try:
            observations, _ = env.reset()
            history = [(observations, None)]
            while not env.terminated:
                observations, rewards, *_ = env.step([[.5] * len(env.action_names[0])])
                history.append((observations, rewards))
            return history, env.evaluate_v2()
        finally:
            env.close()

    standard_history, standard_kpis = run(original)
    blank_history, blank_kpis = run(blank)
    for standard, with_blanks in zip(standard_history, blank_history):
        np.testing.assert_array_equal(standard[0], with_blanks[0])
        np.testing.assert_array_equal(standard[1], with_blanks[1])
    pd.testing.assert_frame_equal(standard_kpis, blank_kpis)


def _zero_action(env):
    if env.interface == 'entity':
        return {'tables': {
            key: np.zeros(space.shape, dtype='float32')
            for key, space in env.action_space['tables'].items()
            if key in {'building', 'charger', 'deferrable_appliance'}
        }}
    return [np.zeros(space.shape, dtype='float32') for space in env.action_space]


@pytest.mark.parametrize('boundary,dynamic', [('disjoint', False), ('shared', True)])
def test_carryover_accounts_for_a_trip_on_the_uncontrolled_row(tmp_path, boundary, dynamic):
    path = make_schema(tmp_path / 'trace', [2.0, None, None, None, None, 3.0, None, None])
    if dynamic:
        schema = json.loads(path.read_text(encoding='utf-8'))
        schema['topology_events'] = [{
            'id': 'remove_storage', 'time_step': 5, 'operation': 'remove_asset',
            'target_member_id': 'Building_1', 'target_asset_type': 'electrical_storage',
            'target_asset_id': 'electrical_storage',
        }]
        path.write_text(json.dumps(schema), encoding='utf-8')
    next_start = 5 if boundary == 'shared' else 6
    env = CityLearnEnv(
        str(path), ev_soc_carryover=True, episode_split_boundary=boundary,
        episode_time_steps=[(0, 5), (next_start, 7)],
        interface='entity' if dynamic else 'flat', topology_mode='dynamic' if dynamic else 'static',
    )
    try:
        env.reset(options={'episode_index': 0})
        while not env.terminated:
            env.step(_zero_action(env))
        if dynamic:
            assert env._topology_service.topology_version == 1
        env.reset(options={'episode_index': 1})
        assert env._ev_soc_carryover_context['carried_in']
        ev = env.electric_vehicles[0]
        assert ev.battery.soc[0] == pytest.approx(.15)
    finally:
        env.close()


def test_episode_windowed_bau_preserves_trip_fleet_drift_eligibility(tmp_path):
    path = make_schema(tmp_path / 'trace', [None, None, None, None, None, 3.0, None, None])
    csv_path = path.parent / 'charger_1_1.csv'
    schedule = pd.read_csv(csv_path)
    schedule.loc[:4, 'electric_vehicle_charger_state'] = 3
    schedule.to_csv(csv_path, index=False)

    env = CityLearnEnv(str(path), episode_time_steps=[(0, 4), (4, 7)])
    try:
        env.reset(options={'episode_index': 0})
        while not env.terminated:
            env.step(_zero_action(env))
        reference = env._business_as_usual_baseline_service.run().env
        assert reference.episode_tracker.simulation_end_time_step == 4
        np.testing.assert_array_equal(env.electric_vehicles[0].battery.soc, reference.electric_vehicles[0].battery.soc)
    finally:
        env.close()


@pytest.mark.parametrize('countdown', [0, 1])
def test_recorded_trip_separates_one_step_session_without_session_id(tmp_path, countdown):
    path = make_schema(tmp_path / 'trace', [2.0, 3.0, None, None, None, None, None, None])
    csv_path = path.parent / 'charger_1_1.csv'
    schedule = pd.read_csv(csv_path)
    schedule.loc[:1, 'electric_vehicle_departure_time'] = countdown
    schedule.to_csv(csv_path, index=False)

    env = CityLearnEnv(str(path))
    try:
        env.reset()
        env.step(_zero_action(env))
        charger = env.buildings[0].electric_vehicle_chargers[0]
        assert charger.connected_electric_vehicle.battery.soc[1] == pytest.approx(.15)
        assert charger._topology_connection_soc[1] == pytest.approx(.15)
        while not env.terminated:
            env.step(_zero_action(env))
        kpis = env.evaluate_v2(include_business_as_usual=False)
        district = kpis.set_index(['name', 'cost_function'])['value']
        assert district.loc[('District', 'district_ev_events_departure_count')] == 2
    finally:
        env.close()


def test_trip_soc_honors_inventory_battery_upper_limit(tmp_path):
    path = make_schema(tmp_path / 'trace', [-99.0, None, None, None, None, None, None, None])
    schema = json.loads(path.read_text(encoding='utf-8'))
    battery = schema['electric_vehicles_def']['Electric_Vehicle_1']['battery']
    battery['type'] = 'citylearn.community_dataset.InventoryBattery'
    battery['attributes'].update(max_soc=.65, max_charge_kw=7.2, max_discharge_kw=7.2)
    path.write_text(json.dumps(schema), encoding='utf-8')

    env = CityLearnEnv(str(path))
    try:
        assert env.electric_vehicles[0].battery.soc[0] == pytest.approx(.65)
    finally:
        env.close()


def test_trip_energy_checks_preceding_vehicle_identity(tmp_path):
    path = make_schema(tmp_path / 'trace', [2.0, None, None, None, None, 3.0, None, None])
    csv_path = path.parent / 'charger_1_1.csv'
    schedule = pd.read_csv(csv_path)
    schedule.loc[4, 'electric_vehicle_id'] = 'Different_EV'
    schedule.to_csv(csv_path, index=False)

    env = CityLearnEnv(str(path))
    try:
        while env.time_step < 4:
            env.step(_zero_action(env))
        with pytest.raises(ValueError, match='Charger dataset EV mismatch'):
            env.step(_zero_action(env))
    finally:
        env.close()


def test_evaluate_v2_compares_feasibility_from_each_policy_arrival(tmp_path):
    path = make_schema(tmp_path / 'trace', [2.0, None, None, None, None, 3.0, None, None])
    csv_path = path.parent / 'charger_1_1.csv'
    schedule = pd.read_csv(csv_path)
    schedule['electric_vehicle_required_soc_departure'] = [.28, .28, np.nan, np.nan, np.nan, .43, .43, np.nan]
    schedule.to_csv(csv_path, index=False)

    env = CityLearnEnv(str(path))
    try:
        env.reset()
        while not env.terminated:
            env.step(_zero_action(env))
        frame = env.evaluate_v2()
        kpis = frame.set_index(['name', 'cost_function'])
        reference = env._business_as_usual_baseline_service.run().kpis_v2.set_index(['name', 'cost_function'])
        feasible = ('District', 'district_ev_departure_audit_target_feasible_count')
        assert kpis.loc[feasible, 'value'] == 1
        assert reference.loc[feasible, 'value'] == 2
        departure = kpis.loc[('District', 'district_ev_departure_audit_target_service_feasible_ratio')]
        assert departure['value'] == pytest.approx(1.0)
    finally:
        env.close()


def test_depleted_trip_kpis_quantify_deficit_and_respect_float32_boundary(tmp_path):
    # Initial SOC in minute_ev_demo is 0.4 on a 20 kWh battery (8.0 kWh).
    # First trip = 2.0 kWh -> arrives at 0.3 SOC (6.0 kWh); zero charging -> leaves at 0.3 SOC (6.0 kWh).
    # Second trip at t=5 = 7.5 kWh -> available 6.0 kWh, deficit = 1.5 kWh, arrival SOC clamps at 0.0.
    path = make_schema(tmp_path / 'depleted', [2.0, None, None, None, None, 7.5, None, None])
    env = CityLearnEnv(str(path), central_agent=True, random_seed=0)
    try:
        env.reset()
        kpis_at_reset = env.evaluate_v2(include_business_as_usual=False).set_index(['name', 'cost_function'])['value']
        assert kpis_at_reset.loc[('District', 'district_ev_energy_accounting_unserved_trip_energy_kwh')] == pytest.approx(0.0)
        assert kpis_at_reset.loc[('District', 'district_ev_energy_accounting_depleted_trips_count')] == pytest.approx(0.0)

        # Advance to env.time_step == 5 (arrival at t=5 is prepared for step 5, but step 5 is not executed yet).
        while env.time_step < 5:
            env.step(_zero_action(env))
        ev = env.electric_vehicles[0]
        assert float(ev.battery.soc[5]) == pytest.approx(0.0)
        kpis_before_step5 = env.evaluate_v2(include_business_as_usual=False).set_index(['name', 'cost_function'])['value']
        assert kpis_before_step5.loc[('District', 'district_ev_energy_accounting_unserved_trip_energy_kwh')] == pytest.approx(0.0)
        assert kpis_before_step5.loc[('District', 'district_ev_energy_accounting_depleted_trips_count')] == pytest.approx(0.0)

        while not env.terminated:
            env.step(_zero_action(env))
        kpis_end = env.evaluate_v2().set_index(['name', 'cost_function'])['value']
        assert kpis_end.loc[('District', 'district_ev_energy_accounting_unserved_trip_energy_kwh')] == pytest.approx(1.5, abs=1e-5)
        assert kpis_end.loc[('District', 'district_ev_energy_accounting_depleted_trips_count')] == pytest.approx(1.0)
    finally:
        env.close()

    # Exact float32 boundary: float32(0.90) * 60.0 = 53.99999857 < 54.0 must NOT trigger a false-positive deficit.
    exact_path = make_schema(tmp_path / 'exact_f32', [54.0, None, None, None, None, None, None, None])
    schema = json.loads(exact_path.read_text(encoding='utf-8'))
    ev_def = schema['electric_vehicles_def']['Electric_Vehicle_1']
    ev_def['battery']['attributes']['capacity'] = 60.0
    ev_def['battery']['attributes']['initial_soc'] = 0.90
    exact_path.write_text(json.dumps(schema), encoding='utf-8')

    exact_env = CityLearnEnv(str(exact_path), central_agent=True, random_seed=0)
    try:
        exact_env.reset()
        while not exact_env.terminated:
            exact_env.step(_zero_action(exact_env))
        exact_kpis = exact_env.evaluate_v2(include_business_as_usual=False).set_index(['name', 'cost_function'])['value']
        assert exact_kpis.loc[('District', 'district_ev_energy_accounting_unserved_trip_energy_kwh')] == pytest.approx(0.0)
        assert exact_kpis.loc[('District', 'district_ev_energy_accounting_depleted_trips_count')] == pytest.approx(0.0)
    finally:
        exact_env.close()


def test_depleted_trip_kpis_across_disjoint_carryover_and_mixed_portfolio(tmp_path):
    from citylearn.multi_community import MultiCommunityEnv

    # Episode 0 runs [0, 5] (terminal row 5 has a depleted 7.5 kWh trip on 6.0 kWh stock -> 1.5 kWh deficit).
    # Disjoint Episode 1 runs [6, 7], carrying the skipped-row trip at reset.
    path = make_schema(tmp_path / 'disjoint_depleted', [2.0, None, None, None, None, 7.5, None, None])
    env = CityLearnEnv(
        str(path), central_agent=True, ev_soc_carryover=True,
        episode_split_boundary='disjoint', episode_time_steps=[(0, 5), (6, 7)],
    )
    try:
        env.reset(options={'episode_index': 0})
        while not env.terminated:
            env.step(_zero_action(env))
        ep0_kpis = env.evaluate_v2().set_index(['name', 'cost_function'])['value']
        assert ep0_kpis.loc[('District', 'district_ev_energy_accounting_depleted_trips_count')] == pytest.approx(0.0)

        env.reset(options={'episode_index': 1})
        assert float(env.electric_vehicles[0].battery.soc[0]) == pytest.approx(0.0)
        reset_kpis = env.evaluate_v2(include_business_as_usual=False).set_index(['name', 'cost_function'])['value']
        assert reset_kpis.loc[('District', 'district_ev_energy_accounting_depleted_trips_count')] == pytest.approx(0.0)

        while not env.terminated:
            env.step(_zero_action(env))
        ep1_kpis = env.evaluate_v2().set_index(['name', 'cost_function'])['value']
        assert ep1_kpis.loc[('District', 'district_ev_energy_accounting_unserved_trip_energy_kwh')] == pytest.approx(1.5, abs=1e-5)
        assert ep1_kpis.loc[('District', 'district_ev_energy_accounting_depleted_trips_count')] == pytest.approx(1.0)
    finally:
        env.close()

    standard_path = make_schema(tmp_path / 'standard_comm')
    portfolio = MultiCommunityEnv(communities=[
        {
            'community_id': 'standard',
            'schema': str(standard_path),
            'weight': 1.0,
            'env_kwargs': {'central_agent': True, 'render_mode': 'none'},
        },
        {
            'community_id': 'traced',
            'schema': str(path),
            'weight': 2.0,
            'env_kwargs': {'central_agent': True, 'render_mode': 'none'},
        },
    ])
    try:
        portfolio.reset(seed=0)
        while not portfolio.terminated:
            portfolio.step({cid: _zero_action(cenv) for cid, cenv in portfolio.envs.items()})
        pkpis = portfolio.evaluate_v2()
        standard_rows = set(pkpis.loc[
            (pkpis['community_id'] == 'standard') & (pkpis['level'] == 'district'),
            'cost_function',
        ])
        assert len(standard_rows) > 0
        assert 'district_ev_energy_accounting_unserved_trip_energy_kwh' not in standard_rows
        prows = pkpis.loc[pkpis['level'] == 'portfolio'].set_index('cost_function')['value']
        assert float(prows.loc['portfolio_ev_energy_accounting_unserved_trip_energy_kwh']) == pytest.approx(1.5, abs=1e-5)
        assert float(prows.loc['portfolio_ev_energy_accounting_depleted_trips_count']) == pytest.approx(1.0)
    finally:
        portfolio.close()


def test_terminal_observation_charger_preview_matches_shared_carryover_reset(tmp_path):
    path = make_schema(tmp_path / 'terminal_preview', [2.0, None, None, None, None, 1.5, None, None])
    schema = json.loads(path.read_text(encoding='utf-8'))
    schema['electric_vehicles_def']['Electric_Vehicle_1']['battery']['attributes']['loss_coefficient'] = 0.05
    path.write_text(json.dumps(schema), encoding='utf-8')

    env = CityLearnEnv(
        str(path), central_agent=True, ev_soc_carryover=True,
        episode_split_boundary='shared', episode_time_steps=[(0, 5), (5, 7)],
    )
    try:
        env.reset(options={'episode_index': 0})
        while not env.terminated:
            terminal_obs, *_ = env.step(_zero_action(env))
        ev = env.electric_vehicles[0]
        assert ev.battery._terminal_observation_soc is not None
        preview_step, preview_soc = ev.battery._terminal_observation_soc
        assert preview_step == 5
        soc_idx = env.observation_names[0].index('connected_electric_vehicle_at_charger_charger_1_1_soc')
        assert float(terminal_obs[0][soc_idx]) == pytest.approx(preview_soc, abs=1e-6)

        obs_ep1, _ = env.reset(options={'episode_index': 1})
        assert float(ev.battery.soc[0]) == pytest.approx(preview_soc, abs=1e-6)
        assert float(obs_ep1[0][soc_idx]) == pytest.approx(preview_soc, abs=1e-6)
    finally:
        env.close()


def test_skipped_disjoint_boundary_counts_back_to_back_traced_departure(tmp_path):
    # Row 4 (end of Ep 0 [0, 4]) is connected with countdown=1; row 5 (start of Ep 1 [5, 7]) starts a new
    # back-to-back session of the same EV marked only by electric_vehicle_trip_energy_kwh (countdown=2).
    path = make_schema(tmp_path / 'disjoint_btb', [None, None, None, 1.0, None, 2.0, None, None])
    csv_path = path.parent / 'charger_1_1.csv'
    schedule = pd.read_csv(csv_path)
    schedule['electric_vehicle_charger_state'] = [3, 3, 3, 1, 1, 1, 1, 3]
    schedule['electric_vehicle_departure_time'] = [np.nan, np.nan, np.nan, 2, 1, 2, 1, np.nan]
    schedule['electric_vehicle_current_soc'] = [np.nan] * 8
    schedule.to_csv(csv_path, index=False)

    env = CityLearnEnv(
        str(path), central_agent=True, ev_soc_carryover=True,
        episode_split_boundary='disjoint', episode_time_steps=[(0, 4), (5, 7)],
    )
    try:
        env.reset(options={'episode_index': 0})
        while not env.terminated:
            env.step(_zero_action(env))
        ep0 = env.evaluate_v2(include_business_as_usual=False).set_index(['name', 'cost_function'])['value']
        assert ep0.loc[('District', 'district_ev_events_departure_count')] == pytest.approx(1.0)
        assert ep0.loc[('District', 'district_ev_departure_audit_departures_count')] == pytest.approx(1.0)
    finally:
        env.close()


def test_independent_mid_year_slice_uses_pre_episode_incoming_estimate_and_matches_bau(tmp_path):
    path = make_schema(tmp_path / 'mid_year_incoming', [2.0, None, None, None, None, 3.0, None, None])
    csv_path = path.parent / 'charger_1_1.csv'
    schedule = pd.read_csv(csv_path)
    schedule['electric_vehicle_charger_state'] = [1, 1, 3, 2, 2, 1, 1, 3]
    schedule['electric_vehicle_estimated_arrival_time'] = [np.nan, np.nan, np.nan, 2.0, 1.0, np.nan, np.nan, np.nan]
    schedule['electric_vehicle_estimated_soc_arrival'] = [np.nan, np.nan, np.nan, 65.0, 65.0, np.nan, np.nan, np.nan]
    schedule['electric_vehicle_current_soc'] = [.4, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
    schedule.to_csv(csv_path, index=False)

    sliced_env = CityLearnEnv(str(path), central_agent=True, episode_time_steps=[(0, 3), (5, 7)])
    try:
        sliced_env.reset(options={'episode_index': 1})
        assert float(sliced_env.electric_vehicles[0].battery.soc[0]) == pytest.approx(0.65)
        while not sliced_env.terminated:
            sliced_env.step(_zero_action(sliced_env))
        kpis = sliced_env.evaluate_v2()
        bau_env = sliced_env._business_as_usual_baseline_service.run().env
        bau_charger = bau_env.buildings[0].electric_vehicle_chargers[0]
        assert float(bau_charger._topology_connection_soc[0]) == pytest.approx(0.65)
        assert not kpis.empty
    finally:
        sliced_env.close()


def test_dynamic_topology_trip_vehicle_set_resets_cleanly_and_matches_bau(tmp_path):
    path = make_schema(tmp_path / 'dyn_reset')
    base_csv = path.parent / 'charger_1_1.csv'
    base_df = pd.read_csv(base_csv)
    base_df['electric_vehicle_charger_state'] = [3] * 8
    base_df['electric_vehicle_departure_time'] = [np.nan] * 8
    base_df.to_csv(base_csv, index=False)

    extra_csv = path.parent / 'charger_dyn.csv'
    extra = base_df.copy()
    extra['electric_vehicle_charger_state'] = [3, 3, 3, 1, 1, 3, 3, 3]
    extra['electric_vehicle_departure_time'] = [np.nan, np.nan, np.nan, 2, 1, np.nan, np.nan, np.nan]
    extra[TRIP_COLUMN] = [np.nan, np.nan, np.nan, 1.5, np.nan, np.nan, np.nan, np.nan]
    extra.to_csv(extra_csv, index=False)

    schema = json.loads(path.read_text(encoding='utf-8'))
    b2 = json.loads(json.dumps(schema['buildings']['Building_1']))
    b2['include'] = False
    b2['chargers'] = {'charger_2_1': b2['chargers']['charger_1_1']}
    b2['chargers']['charger_2_1']['charger_simulation'] = 'charger_dyn.csv'
    schema['buildings']['Building_2'] = b2
    schema['interface'] = 'entity'
    schema['topology_mode'] = 'dynamic'
    schema['topology_events'] = [{
        'id': 'add_member_2',
        'time_step': 3,
        'operation': 'add_member',
        'target_member_id': 'Building_2',
    }]
    path.write_text(json.dumps(schema), encoding='utf-8')

    env = CityLearnEnv(str(path), random_seed=42)
    try:
        env.reset(seed=42)
        assert 'Electric_Vehicle_1' in env._trip_energy_vehicle_ids
        # Simulate runtime attachment of a custom traced vehicle mid-episode and verify reset clears it.
        env._trip_energy_vehicle_ids = env._trip_energy_vehicle_ids | {'Runtime_EV'}
        while not env.terminated:
            env.step(_zero_action(env))
        kpis = env.evaluate_v2()
        assert 'district_ev_energy_accounting_depleted_trips_count' in set(kpis['cost_function'])

        env.reset(seed=42)
        assert 'Runtime_EV' not in env._trip_energy_vehicle_ids
        assert env._trip_energy_vehicle_ids == frozenset({'Electric_Vehicle_1'})
    finally:
        env.close()


def test_traced_ev_blank_trip_reconnection_records_audit_arrival_soc(tmp_path):
    path = make_schema(tmp_path / 'blank_reconnect', [2.0, None, None, None, None, None, None, None])
    csv_path = path.parent / 'charger_1_1.csv'
    schedule = pd.read_csv(csv_path)
    schedule['electric_vehicle_current_soc'] = [np.nan] * 8
    schedule['electric_vehicle_estimated_soc_arrival'] = [np.nan] * 8
    schedule.to_csv(csv_path, index=False)

    env = CityLearnEnv(str(path), central_agent=True, random_seed=0)
    try:
        env.reset()
        while not env.terminated:
            env.step(_zero_action(env))
        kpis = env.evaluate_v2(include_business_as_usual=False).set_index(['name', 'cost_function'])['value']
        assert kpis.loc[('District', 'district_ev_departure_audit_departures_count')] == pytest.approx(2.0)
        assert kpis.loc[('District', 'district_ev_departure_audit_target_unknown_missing_arrival_soc_count')] == pytest.approx(0.0)
    finally:
        env.close()


@pytest.mark.parametrize('boundary,next_start', [('shared', 5), ('disjoint', 6)])
def test_mid_year_carryover_chain_preserves_first_visit_recorded_soc(tmp_path, boundary, next_start):
    path = make_schema(tmp_path / f'mid_chain_{boundary}', [2.0, None, None, None, None, 9.0, None, None])
    csv_path = path.parent / 'charger_1_1.csv'
    schedule = pd.read_csv(csv_path)
    schedule['electric_vehicle_current_soc'] = [.4, np.nan, np.nan, np.nan, np.nan, .55, np.nan, np.nan]
    schedule.to_csv(csv_path, index=False)

    single = CityLearnEnv(str(path), central_agent=True, episode_time_steps=[(2, 7)])
    try:
        single.reset(options={'episode_index': 0})
        while single.time_step < 3:
            single.step(_zero_action(single))
        assert float(single.electric_vehicles[0].battery.soc[3]) == pytest.approx(0.55)
    finally:
        single.close()

    env = CityLearnEnv(
        str(path), central_agent=True, ev_soc_carryover=True,
        episode_split_boundary=boundary, episode_time_steps=[(2, 5), (next_start, 7)],
    )
    try:
        env.reset(options={'episode_index': 0})
        while not env.terminated:
            terminal_obs, *_ = env.step(_zero_action(env))
        soc_idx = env.observation_names[0].index('connected_electric_vehicle_at_charger_charger_1_1_soc')
        assert float(terminal_obs[0][soc_idx]) == pytest.approx(0.55, abs=1e-6)

        obs_ep1, _ = env.reset(options={'episode_index': 1})
        assert float(env.electric_vehicles[0].battery.soc[0]) == pytest.approx(0.55, abs=1e-6)
        assert float(obs_ep1[0][soc_idx]) == pytest.approx(0.55, abs=1e-6)
        while not env.terminated:
            env.step(_zero_action(env))
        ep1_kpis = env.evaluate_v2().set_index(['name', 'cost_function'])['value']
        assert ep1_kpis.loc[('District', 'district_ev_energy_accounting_depleted_trips_count')] == pytest.approx(0.0)
    finally:
        env.close()


def test_bau_sidecar_matches_disjoint_ep0_without_carryover_and_dynamic_mid_year(tmp_path):
    path = make_schema(tmp_path / 'disjoint_ep0_noc', [None, None, None, 1.0, None, 2.0, None, None])
    csv_path = path.parent / 'charger_1_1.csv'
    schedule = pd.read_csv(csv_path)
    schedule['electric_vehicle_charger_state'] = [3, 3, 3, 1, 1, 1, 1, 3]
    schedule['electric_vehicle_departure_time'] = [np.nan, np.nan, np.nan, 2, 1, 2, 1, np.nan]
    schedule['electric_vehicle_current_soc'] = [np.nan] * 8
    schedule.to_csv(csv_path, index=False)

    env = CityLearnEnv(
        str(path), central_agent=True, ev_soc_carryover=False,
        episode_split_boundary='disjoint', episode_time_steps=[(0, 4), (5, 7)],
    )
    try:
        env.reset(options={'episode_index': 0})
        while not env.terminated:
            env.step(_zero_action(env))
        env.evaluate_v2()
        bau_kpis = env._business_as_usual_baseline_service.run().kpis_v2.set_index(['name', 'cost_function'])['value']
        assert bau_kpis.loc[('District', 'district_ev_departure_audit_departures_count')] == pytest.approx(1.0)
    finally:
        env.close()

    dyn_path = make_schema(tmp_path / 'dyn_mid_year', [2.0, None, None, None, None, 3.0, None, None])
    dyn_csv = dyn_path.parent / 'charger_1_1.csv'
    dyn_sched = pd.read_csv(dyn_csv)
    dyn_sched['electric_vehicle_charger_state'] = [1, 1, 3, 2, 2, 1, 1, 3]
    dyn_sched['electric_vehicle_estimated_arrival_time'] = [np.nan, np.nan, np.nan, 2.0, 1.0, np.nan, np.nan, np.nan]
    dyn_sched['electric_vehicle_estimated_soc_arrival'] = [np.nan, np.nan, np.nan, 65.0, 65.0, np.nan, np.nan, np.nan]
    dyn_sched['electric_vehicle_current_soc'] = [.4, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
    dyn_sched.to_csv(dyn_csv, index=False)
    dyn_schema = json.loads(dyn_path.read_text(encoding='utf-8'))
    dyn_schema.update(interface='entity', topology_mode='dynamic')
    dyn_path.write_text(json.dumps(dyn_schema), encoding='utf-8')

    dyn_env = CityLearnEnv(str(dyn_path), episode_time_steps=[(0, 3), (5, 7)])
    try:
        dyn_env.reset(options={'episode_index': 1})
        assert float(dyn_env.electric_vehicles[0].battery.soc[0]) == pytest.approx(0.65)
        while not dyn_env.terminated:
            dyn_env.step(_zero_action(dyn_env))
        dyn_env.evaluate_v2()
        dyn_bau = dyn_env._business_as_usual_baseline_service.run().env
        assert float(dyn_bau.buildings[0].electric_vehicle_chargers[0]._topology_connection_soc[0]) == pytest.approx(0.65)
    finally:
        dyn_env.close()


def test_runtime_handles_padded_vehicle_and_session_ids_and_float32_ceiling(tmp_path):
    path = make_schema(tmp_path / 'padded_runtime', [2.0, None, None, None, None, -99.0, None, None])
    csv_path = path.parent / 'charger_1_1.csv'
    schedule = pd.read_csv(csv_path)
    schedule['electric_vehicle_id'] = ['  Electric_Vehicle_1  ', 'Electric_Vehicle_1'] + ['Electric_Vehicle_1'] * 6
    schedule['electric_vehicle_session_id'] = [' s1 ', 's1', '', '', '', ' s2 ', 's2', '']
    schedule['electric_vehicle_current_soc'] = [np.nan] * 8
    schedule.to_csv(csv_path, index=False)

    schema = json.loads(path.read_text(encoding='utf-8'))
    battery = schema['electric_vehicles_def']['Electric_Vehicle_1']['battery']
    battery['type'] = 'citylearn.community_dataset.InventoryBattery'
    battery['attributes'].update(max_soc=0.8, max_charge_kw=7.2, max_discharge_kw=7.2)
    path.write_text(json.dumps(schema), encoding='utf-8')

    env = CityLearnEnv(str(path), central_agent=True, episode_time_steps=[(0, 5), (5, 7)], ev_soc_carryover=True)
    try:
        env.reset(options={'episode_index': 0})
        ev = env.electric_vehicles[0]
        assert float(ev.battery.soc[0]) == pytest.approx(0.3)
        # Charge during step 0 and verify step 1 does NOT re-initialize arrival SOC from ' s1 ' vs 's1'.
        charge_action = [[1.0 if n == 'electric_vehicle_storage_charger_1_1' else 0.0 for n in env.action_names[0]]]
        env.step(charge_action)
        assert float(ev.battery.soc[1]) > 0.31
        while not env.terminated:
            env.step(_zero_action(env))
        _, preview_soc = ev.battery._terminal_observation_soc
        assert preview_soc <= 0.8
    finally:
        env.close()
