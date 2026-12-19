# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""A copied environment continues exactly like the original, KPIs included (CityLearn #307).

Look-ahead controllers, parallel rollouts and checkpoints copy a stepped environment with
``copy.deepcopy`` or ``pickle``. The copy must keep simulating the same trajectory, and its
``evaluate_v2()`` table, energy-provenance rows included, must equal an uncopied run's.
"""

import copy
import pickle
from collections.abc import Mapping

import numpy as np
import pytest

from citylearn.citylearn import CityLearnEnv


def _actions(env, t, non_negative=False):
    """A deterministic schedule that charges and discharges storage."""

    value = np.float32(0.4*np.sin(t/3.0))
    return [
        np.clip(np.full(space.shape, value, dtype='float32'), np.maximum(space.low, 0.0) if non_negative else space.low,
                space.high)
        for space in env.action_space
    ]


def _run(env, t, non_negative):
    while not env.terminated:
        env.step(_actions(env, t, non_negative))
        t += 1

    return env.evaluate_v2(include_business_as_usual=False)


def _copy(env, mode):
    return copy.deepcopy(env) if mode == 'deepcopy' else pickle.loads(pickle.dumps(env))


def _assert_copy_matches(dataset, end, copy_at, mode, non_negative=False):
    def make():
        env = CityLearnEnv(dataset, simulation_start_time_step=0, simulation_end_time_step=end)
        env.reset()
        return env

    expected = _run(make(), 0, non_negative)
    original = make()

    for t in range(copy_at):
        original.step(_actions(original, t, non_negative))

    copied = _copy(original, mode)
    actual = _run(copied, copy_at, non_negative)

    merged = expected.merge(actual, on=['cost_function', 'name'], suffixes=('_expected', '_actual'), how='outer')
    assert len(merged) == len(expected) == len(actual)
    differ = ~np.isclose(
        merged['value_expected'].astype(float), merged['value_actual'].astype(float), rtol=1e-9, atol=1e-9,
        equal_nan=True,
    )
    assert not differ.any(), merged.loc[differ, ['cost_function', 'name', 'value_expected', 'value_actual']].head(10)
    assert merged['cost_function'].str.contains('energy_provenance').any()


@pytest.mark.parametrize('mode', ['deepcopy', 'pickle'])
@pytest.mark.parametrize('copy_at', [0, 10])
def test_copied_env_kpis_match_uncopied_run(mode, copy_at):
    _assert_copy_matches('citylearn_challenge_2022_phase_all_plus_evs', 23, copy_at, mode)


@pytest.mark.parametrize('mode', ['deepcopy', 'pickle'])
def test_copied_lstm_env_kpis_match_uncopied_run(mode):
    pytest.importorskip('torch')
    # The deepcopy failed once the LSTM had run a prediction, after its lookback warm-up.
    _assert_copy_matches('citylearn_challenge_2023_phase_1', 29, 16, mode, non_negative=True)



def _lstm_temperatures(steps=40):
    env = CityLearnEnv('citylearn_challenge_2023_phase_1', buildings=[0], simulation_start_time_step=0,
                       simulation_end_time_step=steps, random_seed=0)
    env.reset()

    for t in range(steps):
        value = 0.6 if (t // 4) % 2 == 0 else 0.1
        env.step([np.full(space.shape, value, dtype='float32') for space in env.action_space])

    temperatures = [float(x) for x in env.buildings[0].indoor_dry_bulb_temperature[:steps + 1]]
    hidden_state = env.buildings[0].dynamics._hidden_state
    env.close()
    return temperatures, hidden_state


def test_uncopied_lstm_temperatures_are_unchanged(monkeypatch):
    torch = pytest.importorskip('torch')
    from citylearn.dynamics import LSTMDynamics

    grad_enabled = []
    forward = LSTMDynamics.forward

    def recording_forward(self, x, h):
        grad_enabled.append(torch.is_grad_enabled())
        return forward(self, x, h)

    monkeypatch.setattr(LSTMDynamics, 'forward', recording_forward)
    temperatures, hidden_state = _lstm_temperatures()

    # The forward pass runs as before #307, with autograd enabled; only the stored hidden state is detached.
    assert grad_enabled and all(grad_enabled)
    assert all(h.grad_fn is None for h in hidden_state)

    # Before #307 the forward's hidden state was stored as returned. With detach() as a no-op the current code
    # does exactly that, in the same process and torch build, so the comparison does not depend on the platform.
    # Running the forward under torch.no_grad() changed some of these temperatures in the last bits.
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, 'detach', lambda self: self)
        before, before_hidden_state = _lstm_temperatures()

    assert any(h.grad_fn is not None for h in before_hidden_state)
    assert temperatures == before



def _seeded_actions(env, steps, seed=5):
    rng = np.random.default_rng(seed)
    return [[rng.uniform(space.low, space.high).astype('float32') for space in env.action_space] for _ in range(steps)]


def _step(env, actions):
    """Step `env` once; return its observation, the buildings' unnormalized observations and the reward."""

    observation, reward, *_ = env.step(actions[env.time_step])
    # The building view of the observations, unnormalized, as rewards and rule-based controllers read it.
    building_observations = [
        value for building in env.buildings
        for value in building.observations(include_all=True, normalize=False, periodic_normalization=False).values()
        if not isinstance(value, Mapping)
    ]
    return (
        np.asarray(observation, dtype='float64'), np.asarray(building_observations, dtype='float64'),
        np.asarray(reward, dtype='float64'),
    )


def _assert_step_matches(actual, expected, label):
    for name, a, e in zip(('observation', 'building observations', 'reward'), actual, expected):
        np.testing.assert_array_equal(a, e, err_msg=f'{label}: {name}')


@pytest.mark.parametrize('dataset', [
    'quebec_neighborhood_without_demand_response_set_points', 'citylearn_challenge_2022_phase_all_plus_evs',
])
def test_copies_observe_and_are_rewarded_on_their_own_state(dataset):
    # Buildings cache the arrays their observations read. A copy used to keep arrays frozen at copy time, so on
    # LSTM datasets it observed, and was rewarded on, an indoor temperature its simulation no longer had.
    kwargs = {}
    if dataset.startswith('quebec'):
        pytest.importorskip('torch')
        kwargs['buildings'] = [0, 1, 2]

    steps, copy_points = 24, (6, 15)

    def make():
        env = CityLearnEnv(dataset, simulation_start_time_step=0, simulation_end_time_step=steps, random_seed=0,
                           central_agent=True, **kwargs)
        env.reset(seed=0)
        return env

    reference = make()
    actions = _seeded_actions(reference, steps + 1)
    expected = []
    while not reference.terminated:
        expected.append(_step(reference, actions))

    # Copy the environment at several points, by deepcopy and by pickle, and keep stepping the original.
    original = make()
    copies = []
    while not original.terminated:
        if original.time_step in copy_points:
            copies.append((f'deepcopy at {original.time_step}', copy.deepcopy(original)))
            copies.append((f'pickle at {original.time_step}', pickle.loads(pickle.dumps(original))))
        t = original.time_step
        _assert_step_matches(_step(original, actions), expected[t], f'original at {t}')

    for label, env in copies:
        while not env.terminated:
            t = env.time_step
            _assert_step_matches(_step(env, actions), expected[t], f'{label}, step {t}')


def test_mid_episode_deepcopy_dynamic_topology_robustness_and_dr_counterfactual(tmp_path):
    """Mid-episode deepcopy parity + paired single-DR-request withholding counterfactual (#527)."""
    import json
    import shutil
    from pathlib import Path
    import pandas as pd

    src = Path(__file__).resolve().parent / 'data' / 'minute_ev_demo'
    ds = tmp_path / 'dyn_rob_dr_copy'
    shutil.copytree(src, ds)

    # Expand dataset to 20 rows so dynamic topology + fault + 2 DR windows (warm-up & post-copy) run cleanly.
    for csv_name in ('Building_1.csv', 'weather.csv', 'carbon_intensity.csv', 'pricing.csv', 'charger_1_1.csv'):
        df = pd.read_csv(ds / csv_name)
        reps = (20 + len(df) - 1) // len(df)
        expanded = pd.concat([df] * reps, ignore_index=True).iloc[:20].copy()
        if csv_name == 'Building_1.csv':
            expanded['hour'] = (np.arange(20) // 4) % 24
            expanded['minutes'] = (np.arange(20) % 4) * 15
            expanded['non_shiftable_load'] = np.linspace(1.0, 2.0, 20)
            expanded['solar_generation'] = np.linspace(0.2, 0.8, 20)
        expanded.to_csv(ds / csv_name, index=False)

    # Second building (added dynamically at step 3)
    shutil.copyfile(ds / 'Building_1.csv', ds / 'Building_2.csv')
    shutil.copyfile(ds / 'charger_1_1.csv', ds / 'charger_2_1.csv')

    # Robustness events: observation bias + action dropout spanning before and after copy point (step 8)
    pd.DataFrame([
        {
            'event_id': 'obs_bias_1',
            'module': 'observation',
            'target_type': 'building',
            'target_id': 'Building_1',
            'target_feature': 'non_shiftable_load',
            'start_time_step': 2,
            'end_time_step': 12,
            'mode': 'bias',
            'event_domain': 'VALUE_QUALITY',
            'value': 0.25,
            'std': '',
            'min_value': '',
            'max_value': '',
            'replacement_value': '',
            'delay_steps': '',
        },
        {
            'event_id': 'act_drop_1',
            'module': 'action',
            'target_type': 'building',
            'target_id': 'Building_1',
            'target_feature': 'electrical_storage',
            'start_time_step': 6,
            'end_time_step': 11,
            'mode': 'dropout',
            'event_domain': 'ACTUATOR_CHANNEL',
            'value': '',
            'std': '',
            'min_value': '',
            'max_value': '',
            'replacement_value': '',
            'delay_steps': '',
        },
    ]).to_csv(ds / 'robustness_events.csv', index=False)

    # Two DR requests: dr_warmup (steps 5..6, before copy at step 8) and dr_post (steps 12..14, after copy)
    pd.DataFrame([
        {
            'request_id': 'dr_warmup',
            'issuer': 'dso',
            'direction': 'down',
            'start_time_step': 5,
            'end_time_step': 6,
            'target_power_kw': 1.0,
            'activation_price_eur_per_kwh': 2.0,
            'shortfall_penalty_eur_per_kwh': 5.0,
            'tolerance_power_kw': 0.0,
        },
        {
            'request_id': 'dr_post',
            'issuer': 'dso',
            'direction': 'down',
            'start_time_step': 12,
            'end_time_step': 14,
            'target_power_kw': 1.5,
            'activation_price_eur_per_kwh': 2.5,
            'shortfall_penalty_eur_per_kwh': 6.0,
            'tolerance_power_kw': 0.0,
        },
    ]).to_csv(ds / 'demand_response_requests.csv', index=False)

    schema = json.loads((ds / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(ds)
    schema['interface'] = 'entity'
    schema['simulation_start_time_step'] = 0
    schema['simulation_end_time_step'] = 19
    schema['dataset_seconds_per_time_step'] = 900
    schema['observation_bundles'] = {
        'entity_core_electrical': {'active': True},
        'entity_community_operational': {'active': True},
        'entity_temporal_derived': {'active': True},
        'entity_action_feedback': {'active': True},
        'entity_demand_response': {'active': True},
        'entity_robustness': {'active': True},
    }
    schema['buildings']['Building_2'] = copy.deepcopy(schema['buildings']['Building_1'])
    schema['buildings']['Building_2']['energy_simulation'] = 'Building_2.csv'
    schema['buildings']['Building_2']['chargers'] = {
        'charger_2_1': copy.deepcopy(schema['buildings']['Building_1']['chargers']['charger_1_1'])
    }
    schema['buildings']['Building_2']['chargers']['charger_2_1']['charger_simulation'] = 'charger_2_1.csv'
    schema['buildings']['Building_2']['include'] = False
    schema['topology_mode'] = 'dynamic'
    schema['topology_events'] = [
        {
            'id': 'evt_add_b2',
            'time_step': 3,
            'operation': 'add_member',
            'target_member_id': 'Building_2',
        },
        {
            'id': 'evt_rm_charger_b2',
            'time_step': 10,
            'operation': 'remove_asset',
            'target_member_id': 'Building_2',
            'target_asset_type': 'charger',
            'target_asset_id': 'charger_2_1',
        },
    ]
    schema['robustness'] = {
        'enabled': True,
        'events_file': 'robustness_events.csv',
        'modules': {'observation': True, 'forecast': False, 'action': True, 'asset': False},
    }
    schema['demand_response'] = {
        'enabled': True,
        'requests_file': 'demand_response_requests.csv',
        'baseline_method': 'rolling_pre_event_average',
        'baseline_window_seconds': 1800,
        'allow_overlapping_requests': False,
    }

    def entity_action(env_obj, step_idx):
        val = np.float32(0.35 * np.sin((step_idx + 1) / 2.5))
        return {
            'tables': {
                name: np.clip(np.full(space.shape, val, dtype='float32'), space.low, space.high)
                for name, space in env_obj.action_space['tables'].items()
            }
        }

    env = CityLearnEnv(schema, central_agent=True, episode_time_steps=20, random_seed=7, export_kpis_on_episode_end=False)
    clone_parity = None
    clone_cf = None
    try:
        obs, _ = env.reset(seed=7)
        copy_step = 8
        for step_idx in range(copy_step):
            obs, _, _, _, _ = env.step(entity_action(env, step_idx))

        # Verify dynamic topology, fault, and DR warm-up have already occurred before copy
        assert len(env.buildings) == 2
        assert env.topology_version >= 1
        assert len(env._demand_response_service.settlement_history) >= 1

        clone_parity = copy.deepcopy(env)
        clone_cf = copy.deepcopy(env)

        # Withhold the single post-copy DR request on clone_cf without mutating env or clone_parity
        clone_cf._demand_response_service._requests = [
            req for req in clone_cf._demand_response_service._requests if req.request_id != 'dr_post'
        ]
        assert [r.request_id for r in env._demand_response_service.requests] == ['dr_warmup', 'dr_post']
        assert [r.request_id for r in clone_cf._demand_response_service.requests] == ['dr_warmup']

        orig_dr_active_post = []
        cf_dr_active_post = []
        while not env.terminated:
            t = int(env.time_step)
            act = entity_action(env, t)
            obs_o, rew_o, term_o, trunc_o, _ = env.step(act)
            obs_p, rew_p, term_p, trunc_p, _ = clone_parity.step(entity_action(clone_parity, t))
            obs_c, _, _, _, _ = clone_cf.step(entity_action(clone_cf, t))

            assert term_o == term_p and trunc_o == trunc_p
            np.testing.assert_array_equal(np.asarray(rew_o, dtype='float64'), np.asarray(rew_p, dtype='float64'))
            for table_name in obs_o['tables']:
                np.testing.assert_array_equal(obs_o['tables'][table_name], obs_p['tables'][table_name])
            assert obs_o['meta']['topology_version'] == obs_p['meta']['topology_version']

            if 12 <= int(env.time_step) <= 14:
                dr_idx = env.entity_specs['tables']['district']['features'].index('dr_active')
                orig_dr_active_post.append(float(obs_o['tables']['district'][0, dr_idx]))
                cf_dr_active_post.append(float(obs_c['tables']['district'][0, dr_idx]))

        # Original & parity clone must match bit-for-bit on evaluate_v2 KPIs
        kpi_o = env.evaluate_v2(include_business_as_usual=False)
        kpi_p = clone_parity.evaluate_v2(include_business_as_usual=False)
        kpi_c = clone_cf.evaluate_v2(include_business_as_usual=False)

        merged = kpi_o.merge(kpi_p, on=['cost_function', 'name'], suffixes=('_orig', '_clone'), how='outer')
        assert len(merged) == len(kpi_o) == len(kpi_p)
        np.testing.assert_allclose(
            merged['value_orig'].astype(float),
            merged['value_clone'].astype(float),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )

        # Counterfactual clone saw dr_active == 0.0 during withheld request while original saw 1.0
        assert orig_dr_active_post and all(v == 1.0 for v in orig_dr_active_post)
        assert cf_dr_active_post and all(v == 0.0 for v in cf_dr_active_post)
        assert len(env._demand_response_service.settlement_history) > len(
            clone_cf._demand_response_service.settlement_history
        )
        # DR KPI rows differ cleanly between original and counterfactual clone
        dr_o = kpi_o[kpi_o['cost_function'].str.contains('demand_response')].set_index(['cost_function', 'name'])['value']
        dr_c = kpi_c[kpi_c['cost_function'].str.contains('demand_response')].set_index(['cost_function', 'name'])['value']
        assert int(env.topology_version) >= 2
        assert int(clone_parity.topology_version) == int(env.topology_version)
        assert not np.allclose(dr_o.astype(float), dr_c.reindex(dr_o.index).astype(float), equal_nan=True)
    finally:
        for instance in (clone_parity, clone_cf, env):
            if instance is not None:
                instance.close()
