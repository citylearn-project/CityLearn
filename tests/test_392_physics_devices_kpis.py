"""Regression tests for CityLearn v3.9.2 PR 2 (physics, devices, allocators, KPIs)."""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from citylearn.base import EpisodeTracker
from citylearn.building import Building
from citylearn.citylearn import CityLearnEnv
from citylearn.data import (
    CarbonIntensity,
    ChargerSimulation,
    DataSet,
    EnergySimulation,
    Pricing,
    Weather,
)
from citylearn.electric_vehicle import ElectricVehicle
from citylearn.electric_vehicle_charger import Charger
from citylearn.energy_model import Battery, ElectricHeater, HeatPump, StorageTank
from citylearn.internal.electrical_limits import allocate_electrical_service
from citylearn.internal.kpi import CityLearnKPIService
from citylearn.wrappers import NormalizedObservationWrapper

MINUTE_DATASET = Path(__file__).resolve().parent / 'data' / 'minute_ev_demo'


def _load_schema(name: str) -> dict:
    return DataSet().get_schema(name)


def _zero_flat_actions(env: CityLearnEnv):
    return [np.zeros(space.shape, dtype='float32') for space in env.action_space]


def _zero_entity_actions(env: CityLearnEnv):
    return {
        'tables': {
            name: np.zeros(space.shape, dtype='float32')
            for name, space in env.action_space['tables'].items()
        }
    }


def _step_named_flat(env: CityLearnEnv, **named_actions: float):
    names = env.action_names[0]
    vec = np.zeros(len(names), dtype='float32')
    for key, val in named_actions.items():
        vec[names.index(key)] = float(val)
    return env.step([vec])


# ---------------------------------------------------------------------------
# 1. H3 + M2: Post-standby SOC unified across flat, building, storage, EV
# ---------------------------------------------------------------------------

def test_post_standby_soc_unified_across_flat_building_storage_and_ev(tmp_path):
    """Item 1: flat, tables['building'], tables['storage'], thermal and EV SOC all report post-standby SOC."""
    dataset = tmp_path / 'standby_soc'
    shutil.copytree(MINUTE_DATASET, dataset)

    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    schema['observations']['cooling_storage_soc'] = {'active': True, 'shared_in_central_agent': False}
    b_cfg = schema['buildings']['Building_1']
    b_cfg['electrical_storage']['attributes'].update(
        capacity=20.0, nominal_power=5.0, initial_soc=0.80, loss_coefficient=0.04, efficiency=1.0,
    )
    b_cfg['cooling_storage'] = {
        'type': 'citylearn.energy_model.StorageTank',
        'autosize': False,
        'attributes': {'capacity': 10.0, 'initial_soc': 0.725, 'loss_coefficient': 0.04, 'efficiency': 1.0},
    }
    schema['electric_vehicles_def']['Electric_Vehicle_1']['battery']['attributes'].update(
        capacity=50.0, nominal_power=10.0, initial_soc=1.0, loss_coefficient=0.05, efficiency=1.0,
    )
    df_c = pd.read_csv(dataset / 'charger_1_1.csv')
    df_c['electric_vehicle_charger_state'] = 1
    df_c['electric_vehicle_id'] = 'Electric_Vehicle_1'
    df_c['electric_vehicle_departure_time'] = np.arange(len(df_c), 0, -1)
    df_c['electric_vehicle_estimated_soc_arrival'] = -0.1
    df_c.loc[0, 'electric_vehicle_estimated_soc_arrival'] = 1.0
    df_c.to_csv(dataset / 'charger_1_1.csv', index=False)

    env_flat = CityLearnEnv(schema, interface='flat', central_agent=True, episode_time_steps=5, random_seed=0, render_mode='none')
    env_ent = CityLearnEnv(schema, interface='entity', episode_time_steps=5, random_seed=0, render_mode='none')
    try:
        env_flat.reset(seed=0)
        env_ent.reset(seed=0)
        obs_f, *_ = env_flat.step(_zero_flat_actions(env_flat))
        obs_e, *_ = env_ent.step(_zero_entity_actions(env_ent))

        b_f = env_flat.buildings[0]
        b_e = env_ent.buildings[0]

        # Stationary BESS: post-standby soc[1] == energy_init / capacity.
        expected_bess_soc = float(b_f.electrical_storage.soc[1])
        assert expected_bess_soc < 0.80
        f_names = env_flat.observation_names[0]
        flat_bess_soc = float(obs_f[0][f_names.index('electrical_storage_soc')])
        ent_bldg_cols = env_ent.entity_specs['tables']['building']['features']
        ent_stor_cols = env_ent.entity_specs['tables']['storage']['features']
        ent_bldg_soc = float(obs_e['tables']['building'][0, ent_bldg_cols.index('electrical_storage_soc')])
        ent_stor_soc = float(obs_e['tables']['storage'][0, ent_stor_cols.index('soc')])
        assert flat_bess_soc == pytest.approx(expected_bess_soc, abs=1e-6)
        assert ent_bldg_soc == pytest.approx(expected_bess_soc, abs=1e-6)
        assert ent_stor_soc == pytest.approx(expected_bess_soc, abs=1e-6)

        # Thermal storage: post-standby soc[1].
        expected_cool_soc = float(b_f.cooling_storage.soc[1])
        assert expected_cool_soc < 0.725
        flat_cool_soc = float(obs_f[0][f_names.index('cooling_storage_soc')])
        assert flat_cool_soc == pytest.approx(expected_cool_soc, abs=1e-6)

        # Connected EV: flat obs & electric_vehicles_chargers_dict read post-standby soc[1].
        ev = b_f.electric_vehicle_chargers[0].connected_electric_vehicle
        expected_ev_soc = float(ev.battery.soc[1])
        assert expected_ev_soc < 1.0
        flat_ev_soc = float(obs_f[0][f_names.index('connected_electric_vehicle_at_charger_charger_1_1_soc')])
        dict_ev_soc = float(
            b_f._ops_service.get_observations_data(observation_names={'electric_vehicles_chargers_dict'})[
                'electric_vehicles_chargers_dict'
            ]['charger_1_1']['battery_soc']
        )
        assert flat_ev_soc == pytest.approx(expected_ev_soc, abs=1e-6)
        assert dict_ev_soc == pytest.approx(expected_ev_soc, abs=1e-6)
        assert float(b_e.electrical_storage.soc[1]) == pytest.approx(expected_bess_soc, abs=1e-6)
    finally:
        env_flat.close()
        env_ent.close()


# ---------------------------------------------------------------------------
# 2. H4: BESS outage charging & BESS/EV power-curve derating clip reasons
# ---------------------------------------------------------------------------

def test_bess_outage_charging_and_power_curve_clip_reasons(tmp_path):
    """Item 2: outage-clamped BESS charge -> outage; power-curve derating -> power_limit; full SOC -> soc_limit."""
    dataset = tmp_path / 'clip_reasons'
    shutil.copytree(MINUTE_DATASET, dataset)
    df = pd.read_csv(dataset / 'Building_1.csv')
    df['power_outage'] = [1, 0, 0, 0, 0, 0, 0, 0]
    df['solar_generation'] = 0.0
    df['non_shiftable_load'] = 0.0
    df['cooling_demand'] = 0.0
    df['heating_demand'] = 0.0
    df['dhw_demand'] = 0.0
    df.to_csv(dataset / 'Building_1.csv', index=False)

    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    schema['buildings']['Building_1']['power_outage'] = {'simulate_power_outage': True}
    schema['buildings']['Building_1']['electrical_storage']['attributes'].update(
        capacity=50.0,
        nominal_power=10.0,
        initial_soc=0.50,
        efficiency=1.0,
        loss_coefficient=0.0,
        capacity_power_curve=[[0.0, 1.0], [0.5, 0.5], [1.0, 0.2]],
    )
    # EV battery nominal_power (3 kW) < charger max_charging_power (7.2 kW).
    schema['electric_vehicles_def']['Electric_Vehicle_1']['battery']['attributes'].update(
        capacity=50.0, nominal_power=3.0, initial_soc=0.50, efficiency=1.0, loss_coefficient=0.0,
    )

    env = CityLearnEnv(schema, interface='flat', central_agent=True, episode_time_steps=5, random_seed=0, render_mode='none')
    try:
        env.reset(seed=0)
        b = env.buildings[0]
        charger = b.electric_vehicle_chargers[0]

        # Step 0: outage=1, PV=0, charge BESS +1.0 -> clamped by outage, NOT soc_limit.
        _step_named_flat(env, electrical_storage=1.0)
        assert bool(b.action_feedback_electrical_storage_clip_reason_outage[0]) is True
        assert bool(b.action_feedback_electrical_storage_clip_reason_soc_limit[0]) is False
        assert bool(b.action_feedback_electrical_storage_clip_reason_power_limit[0]) is False

        # Step 1: outage=0, SOC=0.50 -> curve caps BESS to 5 kW (50% of 10 kW) while 25 kWh room exists -> power_limit.
        # Simultaneously charge EV at 7.2 kW while EV battery nominal_power=3.0 kW -> power_limit (NOT soc_limit).
        _step_named_flat(env, electrical_storage=1.0, electric_vehicle_storage_charger_1_1=1.0)
        assert bool(b.action_feedback_electrical_storage_clip_reason_power_limit[1]) is True
        assert bool(b.action_feedback_electrical_storage_clip_reason_soc_limit[1]) is False
        assert bool(charger.action_feedback_clip_reason_power_limit[1]) is True
        assert bool(charger.action_feedback_clip_reason_soc_limit[1]) is False

        # Step 2: nearly full BESS (SOC=0.999 -> 0.05 kWh room < 0.5 kWh curve cap) -> soc_limit.
        b.electrical_storage.force_set_soc(0.999)
        _step_named_flat(env, electrical_storage=1.0)
        assert bool(b.action_feedback_electrical_storage_clip_reason_soc_limit[2]) is True
        assert bool(b.action_feedback_electrical_storage_clip_reason_power_limit[2]) is False
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 3. H5: Disabling charging_building_headroom_kw via schema or inactive_observations
# ---------------------------------------------------------------------------

def test_disabling_charging_building_headroom_kw_via_schema_and_inactive_observations():
    """Item 3: schema['observations']['charging_building_headroom_kw'] = active:False and inactive_observations work."""
    schema = _load_schema('citylearn_three_phase_electrical_service_demo')
    schema['observations']['charging_building_headroom_kw'] = {
        'active': False,
        'shared_in_central_agent': False,
    }
    env1 = CityLearnEnv(schema, interface='flat', episode_time_steps=4, random_seed=0, render_mode='none')
    try:
        obs1, _ = env1.reset(seed=0)
        assert 'charging_building_headroom_kw' not in env1.observation_names[0]
        assert len(obs1[0]) == len(env1.observation_names[0])
    finally:
        env1.close()

    schema2 = _load_schema('citylearn_three_phase_electrical_service_demo')
    env2 = CityLearnEnv(
        schema2,
        interface='flat',
        inactive_observations=['charging_building_headroom_kw'],
        episode_time_steps=4,
        random_seed=0,
        render_mode='none',
    )
    try:
        obs2, _ = env2.reset(seed=0)
        assert 'charging_building_headroom_kw' not in env2.observation_names[0]
        assert len(obs2[0]) == len(env2.observation_names[0])
    finally:
        env2.close()


# ---------------------------------------------------------------------------
# 4. M1: NormalizedObservationWrapper contains(obs) on pt_rec_4
# ---------------------------------------------------------------------------

def test_normalized_observation_wrapper_pt_rec_4_in_bounds():
    """Item 4: _headroom_bounds float64 avoids 1.0000001 OOB in NormalizedObservationWrapper on pt_rec_4."""
    base_env = CityLearnEnv('pt_rec_4', interface='flat', episode_time_steps=8, random_seed=0, render_mode='none')
    env = NormalizedObservationWrapper(base_env)
    try:
        obs, _ = env.reset(seed=0)
        for i, (o, space) in enumerate(zip(obs, env.observation_space)):
            arr = np.asarray(o, dtype=space.dtype)
            assert space.contains(arr), f'OOB at t=0 building {i}: max={arr.max()}, min={arr.min()}'
        for _ in range(4):
            obs, *_ = env.step(_zero_flat_actions(env))
            for i, (o, space) in enumerate(zip(obs, env.observation_space)):
                arr = np.asarray(o, dtype=space.dtype)
                assert space.contains(arr), f'OOB during stepping building {i}: max={arr.max()}, min={arr.min()}'
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 5. M4: Live available_grid_power[t] headroom in flat charging_building_headroom_kw
# ---------------------------------------------------------------------------

def test_flat_charging_building_headroom_tracks_live_available_grid_power(tmp_path):
    """Item 5: flat charging_building_headroom_kw matches entity on available_grid_power step changes."""
    dataset = tmp_path / 'agp_live'
    shutil.copytree(MINUTE_DATASET, dataset)
    df = pd.read_csv(dataset / 'Building_1.csv')
    df['non_shiftable_load'] = 0.25  # 1.0 kW at 900s
    df['solar_generation'] = 0.0
    df['cooling_demand'] = 0.0
    df['heating_demand'] = 0.0
    df['dhw_demand'] = 0.0
    df.to_csv(dataset / 'Building_1.csv', index=False)

    pd.DataFrame({'available_grid_power': [12.0, 12.0, 2.5, 2.5, 12.0, 12.0, 1.5, 1.5]}).to_csv(
        dataset / 'agp.csv', index=False
    )
    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    schema['observation_bundles'] = {'entity_core_electrical': True}
    schema['buildings']['Building_1']['electrical_service'] = {
        'mode': 'single_phase',
        'limits': {'total': {'import_kw': 12.0, 'export_kw': 12.0}},
        'available_grid_power': 'agp.csv',
    }

    env_flat = CityLearnEnv(schema, interface='flat', central_agent=True, episode_time_steps=7, random_seed=0, render_mode='none')
    env_ent = CityLearnEnv(schema, interface='entity', episode_time_steps=7, random_seed=0, render_mode='none')
    try:
        obs_f, _ = env_flat.reset(seed=0)
        obs_e, _ = env_ent.reset(seed=0)
        f_hd_idx = env_flat.observation_names[0].index('charging_building_headroom_kw')
        e_hd_idx = env_ent.entity_specs['tables']['building']['features'].index('building_import_headroom_kw')

        expected = [12.0, 11.0, 1.5, 1.5, 11.0, 11.0, 0.5]
        for step_idx in range(7):
            f_val = float(obs_f[0][f_hd_idx])
            e_val = float(obs_e['tables']['building'][0, e_hd_idx])
            assert f_val == pytest.approx(expected[step_idx], abs=1e-5)
            assert f_val == pytest.approx(e_val, abs=1e-5)
            if step_idx < 6:
                obs_f, *_ = env_flat.step(_zero_flat_actions(env_flat))
                obs_e, *_ = env_ent.step(_zero_entity_actions(env_ent))
    finally:
        env_flat.close()
        env_ent.close()


# ---------------------------------------------------------------------------
# 6. M5: Episode-boundary straddling deferrable cycle
# ---------------------------------------------------------------------------

def test_episode_boundary_straddling_deferrable_cycle_resolves_cleanly(tmp_path):
    """Item 6: solo_straddle (e=6, l=10, dur=3, dl=12 on 10-step ep) has slack=0, must_start_now=1 at t=6 and misses cleanly."""
    dataset = tmp_path / 'straddle'
    shutil.copytree(MINUTE_DATASET, dataset)
    df = pd.read_csv(dataset / 'Building_1.csv')
    # Extend to 12 rows with monotonic 15-min calendar columns.
    df = pd.concat([df, df.iloc[:4]], ignore_index=True)
    df['hour'] = [i // 4 for i in range(len(df))]
    df['minutes'] = [(i % 4) * 15 for i in range(len(df))]
    df.to_csv(dataset / 'Building_1.csv', index=False)
    for fname in ('weather.csv', 'carbon_intensity.csv', 'pricing.csv', 'charger_1_1.csv'):
        sub = pd.read_csv(dataset / fname)
        sub = pd.concat([sub, sub.iloc[:4]], ignore_index=True)
        sub.to_csv(dataset / fname, index=False)

    pd.DataFrame([
        {'profile_id': 'p3', 'duration_steps': 3, 'total_energy_kwh': 1.5, 'load_profile': json.dumps([0.5, 0.5, 0.5])},
    ]).to_csv(dataset / 'profiles.csv', index=False)
    pd.DataFrame([
        {
            'cycle_id': 'solo_straddle',
            'profile_id': 'p3',
            'earliest_start_time_step': 6,
            'latest_start_time_step': 10,
            'deadline_time_step': 12,
            'priority': 1.0,
            'must_run': True,
        },
    ]).to_csv(dataset / 'schedule.csv', index=False)

    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    schema['simulation_start_time_step'] = 0
    schema['simulation_end_time_step'] = 9
    schema['observation_bundles'] = {'entity_core_electrical': True}
    schema['actions']['deferrable_appliance'] = {'active': True}
    schema['buildings']['Building_1']['deferrable_appliances'] = {
        'washer_1': {
            'type': 'citylearn.energy_model.DeferrableAppliance',
            'cycle_profiles_file': 'profiles.csv',
            'flexibility_schedule_file': 'schedule.csv',
        }
    }

    env = CityLearnEnv(schema, interface='entity', episode_time_steps=10, random_seed=0, render_mode='none')
    try:
        obs, _ = env.reset(seed=0)
        d_cols = env.entity_specs['tables']['deferrable_appliance']['features']
        for step in range(9):
            if step == 6:
                row = obs['tables']['deferrable_appliance'][0]
                assert float(row[d_cols.index('can_start')]) == pytest.approx(1.0)
                assert float(row[d_cols.index('slack_steps')]) == pytest.approx(0.0)
                assert float(row[d_cols.index('hours_until_latest_start')]) == pytest.approx(0.0)
                assert float(row[d_cols.index('urgency_ratio')]) == pytest.approx(1.0)
                assert float(row[d_cols.index('must_start_now')]) == pytest.approx(1.0)
            obs, *_ = env.step(_zero_entity_actions(env))
            if step == 6:
                # Now at t=7 after not starting at t=6 -> immediately missed!
                row7 = obs['tables']['deferrable_appliance'][0]
                assert float(row7[d_cols.index('deadline_missed')]) == pytest.approx(1.0)
                assert float(row7[d_cols.index('pending')]) == pytest.approx(0.0)

        appliance = env.buildings[0].deferrable_appliances[0]
        summary = appliance.service_summary()
        audit = appliance.service_audit()['records'][0]
        assert summary['completed_cycles'] == pytest.approx(0.0)
        assert summary['missed_cycles'] == pytest.approx(1.0)
        assert summary['service_level_ratio'] == pytest.approx(0.0)
        assert summary['unserved_energy_kwh'] == pytest.approx(1.5)
        assert audit['included'] is True
        assert audit['state'] == 'missed'
        assert audit['reason'] == 'start_window_elapsed'
        assert audit['final_unserved_energy_kwh'] == pytest.approx(1.5)
        assert audit['outstanding_energy_kwh'] == pytest.approx(0.0)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 7. M6: Outage supply dispatch order serves escalator before BESS/EV charging
# ---------------------------------------------------------------------------

def test_outage_supply_order_serves_escalator_before_bess_charging(tmp_path):
    """Item 7: during outage with limited PV, escalator takes PV before BESS charging can starve it."""
    dataset = tmp_path / 'esc_outage_order'
    shutil.copytree(MINUTE_DATASET, dataset)
    df = pd.read_csv(dataset / 'Building_1.csv')
    n = len(df)
    df['power_outage'] = 1
    df['cooling_demand'] = 0.0
    df['heating_demand'] = 0.0
    df['dhw_demand'] = 0.0
    df['non_shiftable_load'] = 0.0
    df['solar_generation'] = 1.50  # 1.50 kWh control-step PV (6.0 kW)
    df.to_csv(dataset / 'Building_1.csv', index=False)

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
    b_cfg = schema['buildings']['Building_1']
    b_cfg['power_outage'] = {'simulate_power_outage': True, 'vehicle_to_building': False}
    b_cfg['electrical_storage']['attributes'].update(capacity=20.0, nominal_power=5.0, initial_soc=0.0, efficiency=1.0)
    b_cfg['pv'] = {
        'type': 'citylearn.energy_model.PV',
        'autosize': False,
        'attributes': {'generation_mode': 'absolute', 'nominal_power': 50.0},
    }
    b_cfg['escalators'] = {
        'esc_1': {
            'simulation': 'escalator.csv',
            'attributes': {
                'standby_power': 1.0,
                'slow_power': 4.0,  # 1.0 kWh over 15 min
                'normal_power': 10.0,
                'minimum_state_steps': 1,
                'service_threshold_passengers': 0.5,
            },
        }
    }

    env = CityLearnEnv(schema, interface='flat', central_agent=True, episode_time_steps=4, random_seed=0, render_mode='none')
    try:
        env.reset(seed=0)
        _step_named_flat(env, electrical_storage=1.0, escalator_esc_1=0.5)
        b = env.buildings[0]
        esc = b.escalators[0]
        assert esc.state == esc.STATE_SLOW
        assert float(esc.electricity_consumption_at(0)) == pytest.approx(1.0, abs=1e-6)
        assert float(esc.unserved_passengers[0]) == pytest.approx(0.0, abs=1e-6)
        # BESS gets only the remaining 0.50 kWh (not 1.25 kWh starving the escalator).
        assert float(b.electrical_storage.electricity_consumption_at(0)) == pytest.approx(0.50, abs=1e-6)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 8. M7: Env-level 0-based EV countdown in electric_vehicles_chargers_dict
# ---------------------------------------------------------------------------

def test_env_level_zero_based_ev_countdown_in_chargers_dict():
    """Item 8: plus_evs (0-based) adds +1 usable step even on truncated [0..10] slice; pt_rec_4 (1-based) unchanged."""
    env_slice = CityLearnEnv(
        'citylearn_challenge_2022_phase_all_plus_evs',
        interface='flat',
        simulation_start_time_step=0,
        simulation_end_time_step=10,
        episode_time_steps=11,
        random_seed=0,
        render_mode='none',
    )
    try:
        env_slice.reset(seed=0)
        assert env_slice._ev_departure_zero_based is True
        b0 = env_slice.buildings[0]
        c_dict = b0._ops_service.get_observations_data(observation_names={'electric_vehicles_chargers_dict'})[
            'electric_vehicles_chargers_dict'
        ]
        # charger_1_1 has raw_dep=12.0 at t=0 -> usable=13.0 h even though charger_1_1 doesn't hit 0 inside [0..10].
        assert c_dict['charger_1_1']['hours_until_departure'] == pytest.approx(13.0)
    finally:
        env_slice.close()

    env_full = CityLearnEnv(
        'citylearn_challenge_2022_phase_all_plus_evs',
        interface='flat',
        simulation_start_time_step=0,
        simulation_end_time_step=15,
        episode_time_steps=16,
        random_seed=0,
        render_mode='none',
    )
    try:
        env_full.reset(seed=0)
        for _ in range(12):
            env_full.step(_zero_flat_actions(env_full))
        b0 = env_full.buildings[0]
        c_dict = b0._ops_service.get_observations_data(observation_names={'electric_vehicles_chargers_dict'})[
            'electric_vehicles_chargers_dict'
        ]
        # At t=12, raw_dep=0.0 (last usable connected step) -> 1.0 h.
        assert c_dict['charger_1_1']['hours_until_departure'] == pytest.approx(1.0)
    finally:
        env_full.close()

    env_pt = CityLearnEnv(
        'pt_rec_4',
        interface='flat',
        simulation_start_time_step=100,
        simulation_end_time_step=110,
        episode_time_steps=11,
        random_seed=0,
        render_mode='none',
    )
    try:
        env_pt.reset(seed=0)
        assert env_pt._ev_departure_zero_based is False
    finally:
        env_pt.close()


# ---------------------------------------------------------------------------
# 9. M9 + A3-L5: Fixed-point non_scalable pre-shedding & dual-non_scalable epsilon cliff
# ---------------------------------------------------------------------------

def test_fixed_point_non_scalable_preshedding_and_dual_epsilon_cliff():
    """Item 9: cascading pre-shed preserves feasible peer; dual non_scalable at 1e-9 cliff sheds cleanly."""
    # Cascading pre-shed: ns_exp infeasible on L3 -> once shed, ns_imp loses opposing help on L1 and is also pre-shed,
    # preserving sc_peer (2.0 kW on L2) completely!
    controls = {
        'ns_exp': {
            'request_total_kw': -1.2,
            'request_phase_kw': {'L1': -0.8, 'L2': 0.0, 'L3': -0.4},
            'min_power_kw': 1.2,
            'non_scalable': True,
        },
        'ns_imp': {
            'request_total_kw': 1.5,
            'request_phase_kw': {'L1': 1.5, 'L2': 0.0, 'L3': 0.0},
            'min_power_kw': 1.5,
            'non_scalable': True,
        },
        'sc_peer': {
            'request_total_kw': 2.0,
            'request_phase_kw': {'L1': 0.0, 'L2': 2.0, 'L3': 0.0},
            'min_power_kw': 1.4,
        },
    }
    alloc = allocate_electrical_service(
        0.0,
        {'L1': 0.0, 'L2': 0.0, 'L3': 0.0},
        controls,
        {'import_kw': 2.8, 'export_kw': None},
        {
            'L1': {'import_kw': 1.35, 'export_kw': None},
            'L2': {'import_kw': 3.0, 'export_kw': None},
            'L3': {'import_kw': None, 'export_kw': 0.2},
        },
        ['L1', 'L2', 'L3'],
    )
    assert alloc.scales == {'ns_exp': 0.0, 'ns_imp': 0.0, 'sc_peer': 1.0}
    assert alloc.total_kw == pytest.approx(2.0, abs=1e-9)
    assert alloc.residual_violation_kw == pytest.approx(0.0, abs=1e-9)

    # Dual 0.5 kW non_scalable at limit = 1.0 - 1.5e-9: must shed one (scale 0.0) and keep the other at 1.0!
    dual = {
        'c1': {'request_total_kw': 0.5, 'request_phase_kw': {'L1': 0.5}, 'min_power_kw': 0.5, 'non_scalable': True},
        'c2': {'request_total_kw': 0.5, 'request_phase_kw': {'L1': 0.5}, 'min_power_kw': 0.5, 'non_scalable': True},
    }
    alloc_dual = allocate_electrical_service(
        0.0,
        {'L1': 0.0},
        dual,
        {'import_kw': 1.0 - 1.5e-9},
        {},
        ['L1'],
    )
    assert sorted(alloc_dual.scales.values()) == pytest.approx([0.0, 1.0], abs=1e-12)
    assert alloc_dual.total_kw == pytest.approx(0.5, abs=1e-9)


# ---------------------------------------------------------------------------
# 10. M12: Deferrable _deferrable_block_reasons distinguishes building vs phase
# ---------------------------------------------------------------------------

def test_deferrable_block_reasons_distinguish_building_vs_phase_headroom(tmp_path):
    """Item 10: _deferrable_block_reasons reports only the limit(s) actually exceeded."""
    def run_case(name: str, total_imp: float, phase_imp: float):
        dataset = tmp_path / name
        shutil.copytree(MINUTE_DATASET, dataset)
        df = pd.read_csv(dataset / 'Building_1.csv')
        df['non_shiftable_load'] = 0.0
        df['solar_generation'] = 0.0
        df['cooling_demand'] = 0.0
        df['heating_demand'] = 0.0
        df['dhw_demand'] = 0.0
        df.to_csv(dataset / 'Building_1.csv', index=False)

        pd.DataFrame([
            {'profile_id': 'p1', 'duration_steps': 1, 'total_energy_kwh': 1.5, 'load_profile': json.dumps([1.5])},
        ]).to_csv(dataset / 'profiles.csv', index=False)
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
        ]).to_csv(dataset / 'schedule.csv', index=False)

        schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
        schema['root_directory'] = str(dataset)
        schema['actions']['deferrable_appliance'] = {'active': True}
        schema['buildings']['Building_1']['electrical_service'] = {
            'mode': 'three_phase',
            'default_split': 'balanced',
            'limits': {
                'total': {'import_kw': total_imp, 'export_kw': 100.0},
                'per_phase': {
                    'L1': {'import_kw': phase_imp, 'export_kw': 100.0},
                    'L2': {'import_kw': 100.0, 'export_kw': 100.0},
                    'L3': {'import_kw': 100.0, 'export_kw': 100.0},
                },
            },
        }
        schema['buildings']['Building_1']['deferrable_appliances'] = {
            'washer_1': {
                'type': 'citylearn.energy_model.DeferrableAppliance',
                'cycle_profiles_file': 'profiles.csv',
                'flexibility_schedule_file': 'schedule.csv',
            }
        }
        env = CityLearnEnv(schema, interface='flat', central_agent=True, episode_time_steps=4, random_seed=0, render_mode='none')
        try:
            env.reset(seed=0)
            _step_named_flat(env, deferrable_appliance_washer_1=1.0)
            app = env.buildings[0].deferrable_appliances[0]
            return (
                bool(app.action_feedback_clip_reason_building_headroom[0]),
                bool(app.action_feedback_clip_reason_phase_headroom[0]),
            )
        finally:
            env.close()

    # Washer start = 1.5 kWh / 0.25 h = 6.0 kW total (2.0 kW per phase).
    assert run_case('total_only', total_imp=3.0, phase_imp=100.0) == (True, False)
    assert run_case('phase_only', total_imp=100.0, phase_imp=1.0) == (False, True)
    assert run_case('both_limits', total_imp=3.0, phase_imp=1.0) == (True, True)


# ---------------------------------------------------------------------------
# 11. M13: Charger min-power deadband feedback
# ---------------------------------------------------------------------------

def test_charger_deadband_feedback_records_raw_requested_and_zero_limited(tmp_path):
    """Item 11: deadband-blocked charger records pre-deadband requested power, limited_action=0, projection_error>0."""
    dataset = tmp_path / 'deadband_fb'
    shutil.copytree(MINUTE_DATASET, dataset)
    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    schema['observation_bundles'] = {'entity_action_feedback': True}
    schema['buildings']['Building_1']['chargers']['charger_1_1']['attributes'].update(
        max_charging_power=10.0, min_charging_power=2.0,
    )

    env = CityLearnEnv(schema, interface='entity', episode_time_steps=4, random_seed=0, render_mode='none')
    try:
        env.reset(seed=0)
        act = _zero_entity_actions(env)
        act['tables']['charger'][0, 0] = 0.1  # 1.0 kW < 2.0 kW deadband
        obs, *_ = env.step(act)

        c_cols = env.entity_specs['tables']['charger']['features']
        row = obs['tables']['charger'][0]
        assert float(row[c_cols.index('last_requested_action_normalized')]) == pytest.approx(0.1, abs=1e-5)
        assert float(row[c_cols.index('last_limited_action_normalized')]) == pytest.approx(0.0, abs=1e-6)
        assert float(row[c_cols.index('last_requested_power_kw')]) == pytest.approx(1.0, abs=1e-5)
        assert float(row[c_cols.index('last_limited_power_kw')]) == pytest.approx(0.0, abs=1e-6)
        assert float(row[c_cols.index('last_projection_error_kw')]) == pytest.approx(1.0, abs=1e-5)
        assert float(row[c_cols.index('clip_reason_power_limit')]) == pytest.approx(1.0)
        assert float(row[c_cols.index('clip_reason_building_headroom')]) == pytest.approx(0.0)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 12. M15: Terminal observation obs_T for DeferrableAppliance & Escalator
# ---------------------------------------------------------------------------

def test_terminal_observation_updates_deferrable_lifecycle_and_escalator_exogenous(tmp_path):
    """Item 12: terminal obs_T reflects terminal miss/completion and escalator obs_T exogenous without mutating KPIs."""
    dataset = tmp_path / 'term_obs'
    shutil.copytree(MINUTE_DATASET, dataset)
    n = 8
    pd.DataFrame([
        {'profile_id': 'p1', 'duration_steps': 1, 'total_energy_kwh': 0.25, 'load_profile': json.dumps([0.25])},
        {'profile_id': 'p2', 'duration_steps': 2, 'total_energy_kwh': 0.50, 'load_profile': json.dumps([0.25, 0.25])},
    ]).to_csv(dataset / 'profiles.csv', index=False)
    # Episode of 5 steps: control steps 0..3, terminal obs_T at t=4.
    # wm_miss: latest=3 -> missed on last control step 3.
    pd.DataFrame([
        {'cycle_id': 'c_miss', 'profile_id': 'p1', 'earliest_start_time_step': 2, 'latest_start_time_step': 3, 'deadline_time_step': 3, 'priority': 1.0, 'must_run': True},
    ]).to_csv(dataset / 'sched_miss.csv', index=False)
    # wm_done: started at t=2, dur=2 -> completes on last control step 3.
    pd.DataFrame([
        {'cycle_id': 'c_done', 'profile_id': 'p2', 'earliest_start_time_step': 2, 'latest_start_time_step': 2, 'deadline_time_step': 3, 'priority': 1.0, 'must_run': True},
    ]).to_csv(dataset / 'sched_done.csv', index=False)
    pd.DataFrame({
        'time_step': range(n),
        'passengers_from_trains_15min': [float(10 * (i + 1)) for i in range(n)],
        'background_pedestrians_15min': [0.0] * n,
        'passengers_expected_15min': [float(10 * (i + 1)) for i in range(n)],
        'people_detected': [1.0] * n,
        'arriving_trains': [1.0] * n,
        'departing_trains': [0.0] * n,
        'minutes_to_next_train': [float(5 * (i + 1)) for i in range(n)],
        'available': [1.0] * n,
    }).to_csv(dataset / 'escalator.csv', index=False)

    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    schema['actions']['deferrable_appliance'] = {'active': True}
    schema['actions']['escalator'] = {'active': True}
    for key in (
        'deferrable_appliance_pending',
        'deferrable_appliance_running',
        'deferrable_appliance_can_start',
        'deferrable_appliance_deadline_missed',
        'deferrable_appliance_remaining_energy_kwh',
        'deferrable_appliance_remaining_duration_steps',
        'escalator_passengers_expected_15min',
        'escalator_minutes_to_next_train',
        'escalator_power_kw',
    ):
        schema['observations'][key] = {'active': True, 'shared_in_central_agent': False}
    schema['buildings']['Building_1']['deferrable_appliances'] = {
        'wm_miss': {'type': 'citylearn.energy_model.DeferrableAppliance', 'cycle_profiles_file': 'profiles.csv', 'flexibility_schedule_file': 'sched_miss.csv'},
        'wm_done': {'type': 'citylearn.energy_model.DeferrableAppliance', 'cycle_profiles_file': 'profiles.csv', 'flexibility_schedule_file': 'sched_done.csv'},
    }
    schema['buildings']['Building_1']['escalators'] = {
        'esc_1': {'simulation': 'escalator.csv', 'attributes': {'standby_power': 1.0, 'slow_power': 4.0, 'normal_power': 10.0, 'minimum_state_steps': 1}},
    }

    env = CityLearnEnv(schema, interface='flat', central_agent=True, episode_time_steps=5, random_seed=0, render_mode='none')
    try:
        obs, _ = env.reset(seed=0)
        names = env.observation_names[0]
        # Steps 0, 1: idle; Step 2: start wm_done, run escalator SLOW; Step 3 (last control step): idle.
        _step_named_flat(env)
        _step_named_flat(env)
        _step_named_flat(env, deferrable_appliance_wm_done=1.0, escalator_esc_1=0.5)
        obs_t, _, terminated, truncated, _ = _step_named_flat(env, escalator_esc_1=0.5)
        assert (terminated or truncated) and env.terminated

        # wm_miss at terminal obs_T (t=4): missed=1, pending=0, can_start=0, remaining=0.
        assert float(obs_t[0][names.index('deferrable_appliance_wm_miss_pending')]) == pytest.approx(0.0)
        assert float(obs_t[0][names.index('deferrable_appliance_wm_miss_can_start')]) == pytest.approx(0.0)
        assert float(obs_t[0][names.index('deferrable_appliance_wm_miss_deadline_missed')]) == pytest.approx(1.0)
        assert float(obs_t[0][names.index('deferrable_appliance_wm_miss_remaining_energy_kwh')]) == pytest.approx(0.0)
        assert float(obs_t[0][names.index('deferrable_appliance_wm_miss_remaining_duration_steps')]) == pytest.approx(0.0)

        # wm_done at terminal obs_T (t=4): completed -> running=0, pending=0, remaining=0.
        assert float(obs_t[0][names.index('deferrable_appliance_wm_done_running')]) == pytest.approx(0.0)
        assert float(obs_t[0][names.index('deferrable_appliance_wm_done_pending')]) == pytest.approx(0.0)
        assert float(obs_t[0][names.index('deferrable_appliance_wm_done_remaining_energy_kwh')]) == pytest.approx(0.0)
        assert float(obs_t[0][names.index('deferrable_appliance_wm_done_remaining_duration_steps')]) == pytest.approx(0.0)

        # Escalator at terminal obs_T (t=4): exogenous fields read row 4 (50 pax, 25 min), power_kw keeps settled 4 kW.
        assert float(obs_t[0][names.index('escalator_esc_1_passengers_expected_15min')]) == pytest.approx(50.0)
        assert float(obs_t[0][names.index('escalator_esc_1_minutes_to_next_train')]) == pytest.approx(25.0)
        assert float(obs_t[0][names.index('escalator_esc_1_power_kw')]) == pytest.approx(4.0)

        # Executed counters & service summaries remain unmutated.
        b = env.buildings[0]
        assert b.deferrable_appliances[0].time_step == 3
        assert b.deferrable_appliances[0].service_summary()['missed_cycles'] == pytest.approx(1.0)
        assert b.deferrable_appliances[1].service_summary()['completed_cycles'] == pytest.approx(1.0)
        assert b.escalators[0].time_step == 3
        assert int(np.sum(b.escalators[0].action_applied)) == 4
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 13. M16: Outage can_start reflects prospective BESS/V2B backup supply causally
# ---------------------------------------------------------------------------

def test_outage_can_start_reflects_backup_supply_without_peeking(tmp_path):
    """Item 13: outage can_start is 1.0 when BESS backup can cover start and 0.0 when depleted."""
    def run_outage_case(name: str, initial_soc: float, step0_load: float):
        dataset = tmp_path / name
        shutil.copytree(MINUTE_DATASET, dataset)
        df = pd.read_csv(dataset / 'Building_1.csv')
        df['power_outage'] = 1
        df['solar_generation'] = 0.0
        df['non_shiftable_load'] = step0_load
        df['cooling_demand'] = 0.0
        df['heating_demand'] = 0.0
        df['dhw_demand'] = 0.0
        df.to_csv(dataset / 'Building_1.csv', index=False)

        pd.DataFrame([
            {'profile_id': 'p1', 'duration_steps': 2, 'total_energy_kwh': 1.0, 'load_profile': json.dumps([0.5, 0.5])},
        ]).to_csv(dataset / 'profiles.csv', index=False)
        pd.DataFrame([
            {'cycle_id': 'c1', 'profile_id': 'p1', 'earliest_start_time_step': 0, 'latest_start_time_step': 1, 'deadline_time_step': 2, 'priority': 1.0, 'must_run': True},
        ]).to_csv(dataset / 'schedule.csv', index=False)

        schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
        schema['root_directory'] = str(dataset)
        schema['actions']['deferrable_appliance'] = {'active': True}
        schema['observations']['deferrable_appliance_can_start'] = {'active': True, 'shared_in_central_agent': False}
        schema['buildings']['Building_1']['power_outage'] = {'simulate_power_outage': True}
        schema['buildings']['Building_1']['electrical_storage']['attributes'].update(
            capacity=10.0, nominal_power=5.0, initial_soc=initial_soc, efficiency=1.0,
        )
        schema['buildings']['Building_1']['deferrable_appliances'] = {
            'washer_1': {'type': 'citylearn.energy_model.DeferrableAppliance', 'cycle_profiles_file': 'profiles.csv', 'flexibility_schedule_file': 'schedule.csv'},
        }
        env = CityLearnEnv(schema, interface='flat', central_agent=True, episode_time_steps=5, random_seed=0, render_mode='none')
        try:
            obs, _ = env.reset(seed=0)
            cs_idx = env.observation_names[0].index('deferrable_appliance_washer_1_can_start')
            cs_val = float(obs[0][cs_idx])
            if initial_soc > 0.0 and step0_load == 0.5:
                # Verify runtime actually starts cleanly with BESS=-1.0 + washer=1.0!
                _step_named_flat(env, electrical_storage=-1.0, deferrable_appliance_washer_1=1.0)
                assert float(env.buildings[0].deferrable_appliances[0].electricity_consumption_at(0)) == pytest.approx(0.5, abs=1e-5)
            return cs_val
        finally:
            env.close()

    # With 50% BESS (1.25 kWh/step available > 0.5 kWh start): can_start=1.0 regardless of step-0 load (causal!).
    assert run_outage_case('backed_normal', initial_soc=0.5, step0_load=0.5) == pytest.approx(1.0)
    assert run_outage_case('backed_huge_t0_load', initial_soc=0.5, step0_load=99.0) == pytest.approx(1.0)
    # With 0% BESS (no backup, no PV): can_start=0.0.
    assert run_outage_case('unbacked', initial_soc=0.0, step0_load=0.0) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 14. M17: Thermal StorageTank > 1C buffer tank action space
# ---------------------------------------------------------------------------

def test_thermal_storage_buffer_tank_lifts_1c_action_cap():
    """Item 14: thermal tank with max_input/output_power > capacity lifts the 1C action cap; <= 1C stays <= 1.0."""
    n = 6
    tracker = EpisodeTracker(0, n - 1)
    tracker.next_episode(n, False, False, 0)
    energy_sim = EnergySimulation(
        month=np.ones(n), hour=np.arange(1, n + 1), day_type=np.ones(n),
        daylight_savings_status=np.zeros(n), indoor_dry_bulb_temperature=np.full(n, 22.0),
        average_unmet_cooling_setpoint_difference=np.zeros(n), indoor_relative_humidity=np.full(n, 50.0),
        non_shiftable_load=np.full(n, 1.0), dhw_demand=np.full(n, 5.0),
        cooling_demand=np.full(n, 10.0), heating_demand=np.zeros(n), solar_generation=np.zeros(n),
    )
    weather = Weather(
        outdoor_dry_bulb_temperature=np.full(n, 30.0), outdoor_relative_humidity=np.full(n, 50.0),
        diffuse_solar_irradiance=np.zeros(n), direct_solar_irradiance=np.zeros(n),
        outdoor_dry_bulb_temperature_predicted_1=np.full(n, 30.0),
        outdoor_dry_bulb_temperature_predicted_2=np.full(n, 30.0),
        outdoor_dry_bulb_temperature_predicted_3=np.full(n, 30.0),
        outdoor_relative_humidity_predicted_1=np.full(n, 50.0),
        outdoor_relative_humidity_predicted_2=np.full(n, 50.0),
        outdoor_relative_humidity_predicted_3=np.full(n, 50.0),
        diffuse_solar_irradiance_predicted_1=np.zeros(n), diffuse_solar_irradiance_predicted_2=np.zeros(n),
        diffuse_solar_irradiance_predicted_3=np.zeros(n), direct_solar_irradiance_predicted_1=np.zeros(n),
        direct_solar_irradiance_predicted_2=np.zeros(n), direct_solar_irradiance_predicted_3=np.zeros(n),
    )
    pricing = Pricing(
        electricity_pricing=np.ones(n), electricity_pricing_predicted_1=np.ones(n),
        electricity_pricing_predicted_2=np.ones(n), electricity_pricing_predicted_3=np.ones(n),
    )
    carbon = CarbonIntensity(carbon_intensity=np.zeros(n))

    # 15 kW HP (COP ~ 4 -> 60 kW thermal), 10 kWh buffer tank rated 40 kW (4C) at 15-min steps.
    cooling_hp = HeatPump(nominal_power=15.0, efficiency=0.2825, target_cooling_temperature=10.0, episode_tracker=tracker, seconds_per_time_step=900)
    buffer_tank = StorageTank(capacity=10.0, efficiency=1.0, loss_coefficient=0.0, max_input_power=40.0, max_output_power=40.0, episode_tracker=tracker, seconds_per_time_step=900)
    # Standard <= 1C DHW tank (max_input_power=None).
    std_heater = ElectricHeater(nominal_power=30.0, efficiency=1.0, episode_tracker=tracker, seconds_per_time_step=900)
    std_tank = StorageTank(capacity=10.0, efficiency=1.0, loss_coefficient=0.0, episode_tracker=tracker, seconds_per_time_step=900)

    b = Building(
        energy_simulation=energy_sim, weather=weather,
        observation_metadata={'hour': True, 'net_electricity_consumption': True},
        action_metadata={'cooling_storage': True, 'dhw_storage': True},
        episode_tracker=tracker, name='Buf', carbon_intensity=carbon, pricing=pricing,
        cooling_storage=buffer_tank, cooling_device=cooling_hp,
        dhw_storage=std_tank, dhw_device=std_heater, seconds_per_time_step=900,
    )
    b.reset()
    c_idx = b.active_actions.index('cooling_storage')
    d_idx = b.active_actions.index('dhw_storage')
    # 40 kW / 10 kWh = 4.0 C!
    assert float(b.action_space.high[c_idx]) == pytest.approx(4.0, rel=1e-5)
    assert float(b.action_space.low[c_idx]) == pytest.approx(-4.0, rel=1e-5)
    # Standard tank with max_input_power=None stays capped at 1.0.
    assert float(b.action_space.high[d_idx]) == pytest.approx(1.0, rel=1e-5)

    # Commanding 3.0 (30 kW) over 15 min charges 7.5 kWh (> 1C = 2.5 kWh)!
    b.update_cooling_storage(3.0)
    assert float(b.cooling_storage.energy_balance[0]) == pytest.approx(7.5, abs=1e-5)


# ---------------------------------------------------------------------------
# 15. M18 + A1-L4: Legacy EV outage bypass & v2b=False audit infeasibility
# ---------------------------------------------------------------------------

def test_ev_legacy_outage_bypass_and_v2b_false_audit_infeasible():
    """Items 15 & 16[A1-L4]: legacy replay respects outages without charging constraints; v2b=False marks infeasible."""
    steps = 3
    tracker = EpisodeTracker(0, steps)
    tracker.next_episode(steps + 1, False, False, 0)
    battery = Battery(
        capacity=50.0, nominal_power=10.0, initial_soc=0.90, efficiency=1.0,
        loss_coefficient=0.0, capacity_loss_coefficient=0.0, depth_of_discharge=0.8,
        power_efficiency_curve=[[0.0, 1.0], [1.0, 1.0]],
        capacity_power_curve=[[0.0, 1.0], [1.0, 1.0]],
        discharge_power_curve=[[0.0, 1.0], [1.0, 1.0]],
        seconds_per_time_step=3600, episode_tracker=tracker,
    )
    battery.reset()
    for t in range(steps):
        battery.soc[t] = 0.90
    ev = SimpleNamespace(name='EV_1', battery=battery)
    sim = ChargerSimulation(
        electric_vehicle_charger_state=[1, 1, 1, 0],
        electric_vehicle_id=['EV_1', 'EV_1', 'EV_1', ''],
        electric_vehicle_departure_time=[3, 2, 1, -1],
        electric_vehicle_required_soc_departure=[0.70, 0.70, 0.70, -0.1],
        electric_vehicle_estimated_arrival_time=[-1, -1, -1, -1],
        electric_vehicle_estimated_soc_arrival=[0.90, -0.1, -0.1, -0.1],
    )
    charger = Charger(
        charger_simulation=sim, charger_id='c1', nominal_power=10.0,
        max_charging_power=10.0, min_charging_power=0.0,
        max_discharging_power=10.0, min_discharging_power=0.0,
        efficiency=1.0, charge_efficiency_curve=[[0.0, 1.0], [1.0, 1.0]],
        discharge_efficiency_curve=[[0.0, 1.0], [1.0, 1.0]],
        seconds_per_time_step=3600, episode_tracker=tracker,
    )
    charger.reset()
    charger._Charger__past_connected_evs = [ev, ev, ev, None]

    # No charging constraints enabled, 100% outage, v2b=False!
    building = SimpleNamespace(
        name='B1',
        time_step=steps,
        seconds_per_time_step=3600,
        simulate_power_outage=True,
        outage_vehicle_to_building=False,
        power_outage_signal=[1, 1, 1, 0],
        _charging_constraints_enabled=False,
        _electrical_service_enabled=False,
        electric_vehicle_chargers=[charger],
        episode_tracker=tracker,
    )
    env = SimpleNamespace(
        time_step=steps,
        seconds_per_time_step=3600,
        episode_tracker=tracker,
        buildings=[building],
        topology_mode='static',
        _ev_soc_carryover_context=None,
    )
    svc = CityLearnKPIService(env)
    metrics = svc._compute_ev_metrics(building)
    # Legacy replay MUST zero discharge during outage -> infeasible (not false feasible!).
    assert metrics['departures_within_tolerance_feasible'] == 0.0
    assert metrics['departures_within_tolerance_infeasible'] == 1.0
    # Audit with v2b=False MUST classify as infeasible (not unknown_outage_supply_not_replayed!).
    audit = metrics['_departure_audit']
    assert audit['within_tolerance_infeasible_count'] == 1
    assert audit['within_tolerance_unknown_outage_supply_not_replayed_count'] == 0

    # With v2b=True, audit classifies conservatively as unknown_outage_supply_not_replayed.
    building.outage_vehicle_to_building = True
    audit_v2b = svc._compute_ev_metrics(building)['_departure_audit']
    assert audit_v2b['within_tolerance_infeasible_count'] == 0
    assert audit_v2b['within_tolerance_unknown_outage_supply_not_replayed_count'] == 1


# ---------------------------------------------------------------------------
# 16. Actionable Lows: A1-L1, A1-L5/A2-L2, A1-L7, A2-L4, A2-L5, A3-L4, A4-L2
# ---------------------------------------------------------------------------

def test_ev_soc_carryover_disjoint_standby_and_soh_carryover(tmp_path):
    """Item 16[A1-L1]: disjoint carryover applies exact 2 standby steps and carries degraded_capacity (SOH)."""
    dataset = tmp_path / 'carry_soh'
    shutil.copytree(MINUTE_DATASET, dataset)
    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    ev_batt = schema['electric_vehicles_def']['Electric_Vehicle_1']['battery']['attributes']
    ev_batt.update(initial_soc=0.50, loss_coefficient=0.04, capacity_loss_coefficient=0.05, efficiency=1.0)

    charger_df = pd.read_csv(dataset / 'charger_1_1.csv')
    charger_df['electric_vehicle_charger_state'] = 1
    charger_df['electric_vehicle_id'] = 'Electric_Vehicle_1'
    charger_df['electric_vehicle_departure_time'] = np.arange(len(charger_df), 0, -1)
    charger_df['electric_vehicle_estimated_soc_arrival'] = -0.1
    charger_df.loc[0, 'electric_vehicle_estimated_soc_arrival'] = 0.50
    charger_df.to_csv(dataset / 'charger_1_1.csv', index=False)

    env = CityLearnEnv(
        schema,
        interface='flat',
        central_agent=True,
        simulation_start_time_step=0,
        simulation_end_time_step=7,
        episode_time_steps=[(0, 3), (4, 7)],
        episode_split_boundary='disjoint',
        ev_soc_carryover=True,
        random_seed=0,
        render_mode='none',
    )
    try:
        env.reset(seed=0)
        # Charge during ep1 to induce SOH degradation.
        _step_named_flat(env, electric_vehicle_storage_charger_1_1=1.0)
        while not env.terminated:
            env.step(_zero_flat_actions(env))
        ev = env.electric_vehicles[0]
        ep1_last_soc = float(ev.battery.soc[ev.battery.time_step])
        ep1_deg_cap = float(ev.battery.degraded_capacity)
        step_loss = float(ev.battery.step_loss_fraction)
        assert ep1_deg_cap < float(ev.battery.capacity)

        env.reset(seed=0)
        ev2 = env.electric_vehicles[0]
        assert float(ev2.battery.soc[0]) == pytest.approx(ep1_last_soc * ((1.0 - step_loss) ** 2), abs=1e-6)
        assert float(ev2.battery.degraded_capacity) == pytest.approx(ep1_deg_cap, abs=1e-6)
        assert float(ev2.battery.capacity_before_step[0]) == pytest.approx(ep1_deg_cap, abs=1e-6)
    finally:
        env.close()


def test_battery_steep_power_efficiency_curve_picard_convergence():
    """Item 16[A1-L5/A2-L2]: 6-iter Picard loop converges efficiency and applied energy to < 1e-7 on steep curves."""
    tracker = EpisodeTracker(0, 3)
    tracker.next_episode(4, False, False, 0)
    batt = Battery(
        capacity=10.0,
        nominal_power=5.0,
        initial_soc=0.99,
        loss_coefficient=0.0,
        capacity_loss_coefficient=0.0,
        power_efficiency_curve=[[0.0, 0.50], [1.0, 0.95]],
        capacity_power_curve=[[0.0, 1.0], [1.0, 1.0]],
        seconds_per_time_step=3600,
        episode_tracker=tracker,
    )
    batt.reset()
    batt.charge(5.0)
    applied_kw = float(batt.electricity_consumption_at(0))
    recorded_eff = float(batt.efficiency)
    true_eff = float(batt.get_current_efficiency(applied_kw))
    assert abs(recorded_eff - true_eff) < 1.0e-7
    assert float(batt.soc[0]) == pytest.approx(1.0, abs=1e-6)


def test_charger_render_simulation_end_data_and_as_dict_zero_format():
    """Item 16[A1-L7]: render_simulation_end_data works with real ElectricVehicle and as_dict formats 0.0 cleanly."""
    tracker = EpisodeTracker(0, 3)
    tracker.next_episode(4, False, False, 0)
    batt = Battery(capacity=40.0, nominal_power=7.2, initial_soc=0.5, seconds_per_time_step=3600, episode_tracker=tracker)
    ev = ElectricVehicle(episode_tracker=tracker, battery=batt, name='EV_real', seconds_per_time_step=3600)
    ev.reset()
    sim = ChargerSimulation(
        electric_vehicle_charger_state=[1, 1, 0, 0],
        electric_vehicle_id=['EV_real', 'EV_real', '', ''],
        electric_vehicle_departure_time=[2, 1, -1, -1],
        electric_vehicle_required_soc_departure=[0.8, 0.8, -0.1, -0.1],
        electric_vehicle_estimated_arrival_time=[-1, -1, -1, -1],
        electric_vehicle_estimated_soc_arrival=[0.5, -0.1, -0.1, -0.1],
    )
    charger = Charger(
        charger_simulation=sim, charger_id='ch_real', nominal_power=7.2,
        max_charging_power=7.2, max_discharging_power=7.2,
        seconds_per_time_step=3600, episode_tracker=tracker,
    )
    charger.reset()
    charger.plug_car(ev)

    d0 = charger.as_dict()
    assert d0['Charger Consumption-kWh'] == '0.0'
    assert d0['Charger Production-kWh'] == '0.0'

    rendered = charger.render_simulation_end_data()
    assert rendered['name'] == 'ch_real'
    assert len(rendered['charger_data']) == 3
    assert rendered['charger_data'][0]['connected_ev']['name'] == 'EV_real'
    assert rendered['charger_data'][0]['connected_ev']['charger_state'] == 1


def test_bess_capacity_fade_ratio_is_window_sliced(tmp_path):
    """Item 16[A2-L4]: bess_capacity_fade_ratio on an idle sub-window is 0.0 despite earlier step degradation."""
    dataset = tmp_path / 'bess_window_fade'
    shutil.copytree(MINUTE_DATASET, dataset)
    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    schema['buildings']['Building_1']['electrical_storage']['attributes'].update(
        capacity=10.0, nominal_power=5.0, initial_soc=0.5, capacity_loss_coefficient=0.05, efficiency=1.0,
    )
    env = CityLearnEnv(schema, interface='flat', central_agent=True, episode_time_steps=6, random_seed=0, render_mode='none')
    try:
        env.reset(seed=0)
        # Active step 0 degrades capacity; steps 1..4 are idle.
        _step_named_flat(env, electrical_storage=1.0)
        while not env.terminated:
            env.step(_zero_flat_actions(env))
        b = env.buildings[0]
        full_m = env._kpi_service._compute_bess_metrics(b, t_start=0, t_final=4)
        idle_m = env._kpi_service._compute_bess_metrics(b, t_start=1, t_final=4)
        assert full_m['bess_capacity_fade_ratio'] > 0.0
        assert idle_m['bess_equivalent_full_cycles'] == pytest.approx(0.0)
        assert idle_m['bess_capacity_fade_ratio'] == pytest.approx(0.0)
    finally:
        env.close()


def test_storage_tank_docstring_realized_unmet_cooling_and_t0_ramping_ratio(tmp_path):
    """Items 16[A2-L5, A3-L4(iii), A4-L2]: StorageTank docstring, realized unmet cooling obs, t=0 legacy ramping NaN."""
    assert 'sqrt(`efficiency`)' in (StorageTank.charge.__doc__ or '')

    # Realized average_unmet_cooling_setpoint_difference emits 0.0 at t=0 and t-1 thereafter.
    dataset = tmp_path / 'realized_unmet'
    shutil.copytree(MINUTE_DATASET, dataset)
    df = pd.read_csv(dataset / 'Building_1.csv')
    df['average_unmet_cooling_setpoint_difference'] = [2.5, 3.5, 4.5, 5.5, 1.0, 1.0, 1.0, 1.0]
    df.to_csv(dataset / 'Building_1.csv', index=False)
    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    schema['observations']['average_unmet_cooling_setpoint_difference'] = {'active': True, 'shared_in_central_agent': False}

    env = CityLearnEnv(schema, interface='flat', central_agent=True, episode_time_steps=5, random_seed=0, render_mode='none')
    try:
        obs0, _ = env.reset(seed=0)
        idx = env.observation_names[0].index('average_unmet_cooling_setpoint_difference')
        assert float(obs0[0][idx]) == pytest.approx(0.0)
        assert env.observation_space[0].contains(np.asarray(obs0[0], dtype=env.observation_space[0].dtype))

        # At t=0, legacy ramping_average_to_baseline_ratio must be NaN (matching canonical ratio).
        kpis_t0 = env.evaluate_v2(include_business_as_usual=False)
        row = kpis_t0[
            (kpis_t0['name'] == 'District')
            & (kpis_t0['cost_function'] == 'district_energy_grid_shape_quality_ramping_average_to_baseline_ratio')
        ]
        assert len(row) == 1
        assert math.isnan(float(row['value'].iloc[0]))

        obs1, *_ = env.step(_zero_flat_actions(env))
        assert float(obs1[0][idx]) == pytest.approx(2.5)
    finally:
        env.close()


def test_provenance_clamps_non_negative_grid_in_and_grid_export():
    """Item 16[A3-L4(i)]: provenance clamps grid_in and grid_export at >= 0.0 under tiny floating overshoot."""
    from citylearn.internal.provenance import CityLearnProvenanceService

    tracker = EpisodeTracker(0, 2)
    tracker.next_episode(3, False, False, 0)
    b1 = SimpleNamespace(
        name='B1',
        time_step=0,
        net_electricity_consumption=[1.0, 0.0, 0.0],
        solar_generation=[0.0, 0.0, 0.0],
        electrical_storage=None,
        electric_vehicle_chargers=[],
        carbon_intensity=SimpleNamespace(carbon_intensity=[0.5, 0.5, 0.5]),
    )
    b2 = SimpleNamespace(
        name='B2',
        time_step=0,
        net_electricity_consumption=[-1.0, 0.0, 0.0],
        solar_generation=[-1.0, 0.0, 0.0],
        electrical_storage=None,
        electric_vehicle_chargers=[],
        carbon_intensity=SimpleNamespace(carbon_intensity=[0.5, 0.5, 0.5]),
    )
    env = SimpleNamespace(
        buildings=[b1, b2],
        _all_buildings=[b1, b2],
        time_step=0,
        energy_provenance=True,
        community_market_enabled=True,
        _last_community_market_settlement=[
            {'building': 'B1', 'local_import_kwh': 1.0 + 1.0e-12, 'local_export_kwh': 0.0},
            {'building': 'B2', 'local_import_kwh': 0.0, 'local_export_kwh': 1.0 + 1.0e-12},
        ],
    )
    svc = CityLearnProvenanceService(env)
    svc.reset()
    svc.settle()
    assert svc.external_import['B1'] == 0.0
    assert svc.external_emissions['B1'] == 0.0
    for e_kwh, _ in svc.sinks[('B2', 'grid_export')].values():
        assert e_kwh >= 0.0


# ---------------------------------------------------------------------------
# 17. Code-review Must Fix regressions (M5 scan, M15 just_missed, M4 t=0 include_all, H4 float32 residual)
# ---------------------------------------------------------------------------

def test_update_cycle_states_does_not_skip_later_pending_cycle_after_out_of_horizon_head():
    """Review Must Fix #1: out-of-horizon or horizon-clamped head pending cycle must not prematurely break miss scan."""
    from citylearn.data import DeferrableApplianceSimulation
    from citylearn.energy_model import DeferrableAppliance

    # Episode of 8 steps (global 0..7, terminal_step=7):
    # c0: earliest=0, latest=0, dur=8, dl=7 -> valid_last = min(0, 0, -1) = -1 < earliest=0 (out of horizon, stays pending).
    # c1: earliest=1, latest=2, dur=1, dl=2 -> valid_last = 2 (in horizon; must transition to missed at t=3!).
    # Note: latest is monotonically ordered (0 <= 2), so index.ordered_latest is True.
    cycles = [
        {
            'cycle_id': 'c0_too_long',
            'earliest_start_time_step': 0,
            'latest_start_time_step': 0,
            'deadline_time_step': 0,
            'duration_steps': 8,
            'total_energy_kwh': 0.8,
            'load_profile': np.full(8, 0.1, dtype='float32'),
            'priority': 1.0,
            'must_run': False,
        },
        {
            'cycle_id': 'c1_in_horizon',
            'earliest_start_time_step': 1,
            'latest_start_time_step': 2,
            'deadline_time_step': 2,
            'duration_steps': 1,
            'total_energy_kwh': 0.2,
            'load_profile': np.array([0.2], dtype='float32'),
            'priority': 1.0,
            'must_run': True,
        },
    ]
    sim = DeferrableApplianceSimulation(cycle_profiles={}, flexibility_schedule=cycles)
    tracker = EpisodeTracker(0, 7)
    tracker.next_episode(8, rolling_episode_split=False, random_episode_split=False, random_seed=0)
    app = DeferrableAppliance(
        deferrable_appliance_simulation=sim,
        name='washer_var',
        episode_tracker=tracker,
        seconds_per_time_step=900,
        nominal_power=5.0,
        random_seed=0,
    )
    app.reset()
    assert app._get_cycle_index().ordered_latest is True
    app.time_step = 3
    app._update_cycle_states()
    assert app.cycle_state['c0_too_long'] == 'pending'
    assert app.cycle_state['c1_in_horizon'] == 'missed'


def test_terminal_obs_preserves_deadline_missed_when_later_cycle_pending():
    """Review Must Fix #2: _readonly_cycle_view_at keeps deadline_missed=1.0 when a later cycle is pending at obs_T."""
    from citylearn.data import DeferrableApplianceSimulation
    from citylearn.energy_model import DeferrableAppliance

    # Episode of 5 steps (0..4, last_action_step=3, terminal obs_T=4):
    # c0 misses on last_action_step=3 (latest=3, dur=1, dl=3); c1 is announced at step 4 and pending.
    cycles = [
        {
            'cycle_id': 'c0_term_miss',
            'earliest_start_time_step': 2,
            'latest_start_time_step': 3,
            'deadline_time_step': 3,
            'duration_steps': 1,
            'total_energy_kwh': 0.2,
            'load_profile': np.array([0.2], dtype='float32'),
            'priority': 1.0,
            'must_run': True,
        },
        {
            'cycle_id': 'c1_future_pending',
            'earliest_start_time_step': 4,
            'latest_start_time_step': 5,
            'deadline_time_step': 6,
            'duration_steps': 2,
            'total_energy_kwh': 0.4,
            'load_profile': np.array([0.2, 0.2], dtype='float32'),
            'priority': 1.0,
            'must_run': False,
        },
    ]
    sim = DeferrableApplianceSimulation(cycle_profiles={}, flexibility_schedule=cycles)
    tracker = EpisodeTracker(0, 4)
    tracker.next_episode(5, rolling_episode_split=False, random_episode_split=False, random_seed=0)
    app = DeferrableAppliance(
        deferrable_appliance_simulation=sim,
        name='washer_multi',
        episode_tracker=tracker,
        seconds_per_time_step=900,
        nominal_power=5.0,
        random_seed=0,
    )
    app.reset()
    app.time_step = 3
    obs_t = app.observations(time_step=4)
    assert obs_t['pending'] == pytest.approx(1.0)
    assert obs_t['deadline_missed'] == pytest.approx(1.0)
    assert obs_t['can_start'] == pytest.approx(0.0)


def test_available_grid_power_include_all_at_t0_reflects_settled_power(tmp_path):
    """Review Must Fix #3: observations(include_all=True) at t=0 subtracts settled step-0 power, while include_all=False does not."""
    dataset = tmp_path / 'agp_t0_inc'
    shutil.copytree(MINUTE_DATASET, dataset)
    df = pd.read_csv(dataset / 'Building_1.csv')
    df['non_shiftable_load'] = 0.5  # 2.0 kW at 900s
    df['solar_generation'] = 0.0
    df['cooling_demand'] = 0.0
    df['heating_demand'] = 0.0
    df['dhw_demand'] = 0.0
    df.to_csv(dataset / 'Building_1.csv', index=False)

    pd.DataFrame({'available_grid_power': [10.0] * len(df)}).to_csv(dataset / 'agp.csv', index=False)
    schema = json.loads((dataset / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(dataset)
    schema['buildings']['Building_1']['electrical_service'] = {
        'mode': 'single_phase',
        'limits': {'total': {'import_kw': 10.0, 'export_kw': 10.0}},
        'available_grid_power': 'agp.csv',
    }
    env = CityLearnEnv(schema, interface='flat', central_agent=True, episode_time_steps=4, random_seed=0, render_mode='none')
    try:
        env.reset(seed=0)
        b = env.buildings[0]
        # Before step 0 executes: agent-facing (include_all=False) sees full 10.0 kW limit.
        pre_obs = b._ops_service.get_observations_data(include_all=False, observation_names={'charging_building_headroom_kw'})
        assert float(pre_obs['charging_building_headroom_kw']) == pytest.approx(10.0, abs=1e-5)

        # Apply actions for step 0 without advancing time_step (same state reward_function reads via include_all=True).
        b.apply_actions(electrical_storage_action=0.0, electric_vehicle_storage_actions={'charger_1_1': 0.0})
        assert b.time_step == 0
        reward_obs = b._ops_service.get_observations_data(include_all=True, observation_names={'charging_building_headroom_kw'})
        assert float(reward_obs['charging_building_headroom_kw']) == pytest.approx(8.0, abs=1e-5)
    finally:
        env.close()


def test_bess_outage_charging_handles_float32_downward_flex_residual():
    """Review Must Fix #4: float32 residual (e.g. 2e-6 on 1.0 kWh) in downward_electrical_flexibility still flags outage."""
    from citylearn.internal.building_ops import BuildingOpsService

    tracker = EpisodeTracker(0, 3)
    tracker.next_episode(4, False, False, 0)
    batt = Battery(
        capacity=50.0, nominal_power=10.0, initial_soc=0.5, efficiency=1.0,
        loss_coefficient=0.0, seconds_per_time_step=3600, episode_tracker=tracker,
    )
    batt.reset()
    batt.charge(1.0)  # Applied 1.0 kWh (1.0 kW) while 10.0 kW requested.

    building = SimpleNamespace(
        time_step=0,
        episode_tracker=tracker,
        seconds_per_time_step=3600.0,
        time_step_ratio=1.0,
        power_outage=True,
        downward_electrical_flexibility=2.0e-6,  # Float32 residual > 1e-6 but <= 1e-5 * 1.0 kWh.
        _electrical_service_enabled=False,
        _charging_constraints_state={},
        electrical_storage=batt,
    )
    ops = BuildingOpsService(building)
    ops._record_storage_action_feedback(1.0, 1.0)
    ops._record_storage_post_apply_feedback()
    assert bool(building.action_feedback_electrical_storage_clip_reason_outage[0]) is True
    assert bool(building.action_feedback_electrical_storage_clip_reason_soc_limit[0]) is False


