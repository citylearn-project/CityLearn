"""The BAU EV charging of the KPI baseline comes from a lean sidecar that is released once read (#489).

evaluate_v2() takes the EV charging of the default KPI baseline from the native BAU with the 'full' target. Without
the BAU reference rows (include_business_as_usual=False) the sidecar runs without physics invariant checks, the
energy provenance ledger and the observation bundles that the BAU agent does not read, keeps only the charger series
and is released. With the reference rows, both come from one sidecar run.
"""

import gc
import json
import weakref

import numpy as np
import pytest
from pandas.testing import assert_frame_equal

from citylearn.agents.baseline import BusinessAsUsualAgent
from citylearn.citylearn import CityLearnEnv
from citylearn.internal.comparison import native_reference
from private_access import baseline_service

STEPS = 48
# Steps by dataset, long enough for the BAU to charge EVs (two days at 15 minutes for pt_rec_4).
DATASETS = {
    'citylearn_challenge_2022_phase_all_plus_evs': STEPS,
    'citylearn_three_phase_electrical_service_demo': STEPS,
    'pt_rec_4': 192,
}


def _completed_env(dataset='citylearn_challenge_2022_phase_all_plus_evs', steps=STEPS, **kwargs):
    env = CityLearnEnv(dataset, random_seed=0, render_mode='none', export_kpis_on_episode_end=False,
                       simulation_start_time_step=0, simulation_end_time_step=steps - 1, episode_time_steps=steps,
                       random_episode_split=False, rolling_episode_split=False, **kwargs)
    env.reset(seed=0)
    rng = np.random.default_rng(0)

    while not (env.terminated or env.truncated):
        space = env.action_space
        if hasattr(space, 'spaces') and 'tables' in space.spaces:
            actions = {'tables': {k: rng.uniform(s.low, s.high).astype('float32')
                                  for k, s in space['tables'].spaces.items()}}
        else:
            actions = [rng.uniform(s.low, s.high).astype('float32') for s in space]
        env.step(actions)

    return env


def _by_member(agent, actions):
    """The BAU actions of one step by member name (the sidecar is central, its vector is concatenated)."""
    flat = np.concatenate([np.asarray(a, dtype='float64').ravel() for a in actions])
    out, i = {}, 0
    for b in agent.env.unwrapped.buildings:
        n = len(b.active_actions)
        out[b.name] = flat[i:i + n]; i += n
    assert i == flat.size
    return out


def _track_sidecars(monkeypatch, env):
    service = baseline_service(env)
    build = service._new_sidecar_env
    built = []

    def tracked(**kwargs):
        sidecar = build(**kwargs)
        built.append((kwargs.get('lean', False), weakref.ref(sidecar)))
        return sidecar

    monkeypatch.setattr(service, '_new_sidecar_env', tracked)
    return built


@pytest.mark.parametrize('dataset', list(DATASETS))
def test_lean_sidecar_takes_the_actions_of_the_reference(monkeypatch, dataset):
    steps = DATASETS[dataset]
    env = _completed_env(dataset, steps)
    recorded = []
    predict = BusinessAsUsualAgent.predict

    def recording(self, *args, **kwargs):
        actions = predict(self, *args, **kwargs)
        recorded[-1].append(_by_member(self, actions))
        return actions

    monkeypatch.setattr(BusinessAsUsualAgent, 'predict', recording)
    service = baseline_service(env)
    hvac = BusinessAsUsualAgent.hvac_mode_for(env)
    runs = []

    for lean in (False, True):
        recorded.append([])
        sidecar = service._roll_out('full', hvac, int(env.time_step), lean=lean)
        runs.append((sidecar.physics_invariant_checks, sidecar.energy_provenance, service._charger_series(sidecar),
                     {b.name: np.array(b.net_electricity_consumption) for b in sidecar.buildings},
                     {ev.name: np.array(ev.battery.soc) for ev in sidecar.electric_vehicles}))
        del sidecar

    (_, _, series, net, soc), (lean_checks, lean_provenance, lean_series, lean_net, lean_soc) = runs
    assert not lean_checks and not lean_provenance
    # Only the members with chargers are loaded, and each of them takes the same actions.
    with_chargers = [b.name for b in env.buildings if b.electric_vehicle_chargers]
    assert list(lean_series) == list(lean_net) == with_chargers
    assert len(recorded[0]) == len(recorded[1]) == steps - 1
    for reference, lean in zip(*recorded):
        assert list(lean) == with_chargers
        for name in with_chargers:
            np.testing.assert_array_equal(lean[name], reference[name])
    assert all(np.all(series[name] == 0) for name in set(series) - set(with_chargers))
    assert any(np.any(lean_series[name] > 0) for name in with_chargers)
    for name in with_chargers:
        np.testing.assert_array_equal(lean_series[name], series[name])
        np.testing.assert_array_equal(lean_net[name], net[name])
    # The EVs that visit those chargers are loaded, and their SOC is the same.
    visiting = {ev_id for b in env.buildings for c in b.electric_vehicle_chargers or []
                for ev_id in c.charger_simulation.electric_vehicle_id if isinstance(ev_id, str)}
    assert list(lean_soc) == [ev.name for ev in env.electric_vehicles if ev.name in visiting]
    for name in lean_soc:
        np.testing.assert_array_equal(lean_soc[name], soc[name])


def test_evaluation_without_reference_releases_the_sidecar(monkeypatch):
    env = _completed_env()
    built = _track_sidecars(monkeypatch, env)
    kpis = env.evaluate_v2(include_business_as_usual=False)
    gc.collect()

    assert [lean for lean, _ in built] == [True]
    assert all(reference() is None for _, reference in built)
    assert env._business_as_usual_baseline_cache == {}
    # The export manifests still record the BAU run that the baseline took its EV charging from.
    lean_reference = native_reference(env)
    assert lean_reference['evaluated'] is True
    # The second evaluation reads the kept series.
    assert_frame_equal(env.evaluate_v2(include_business_as_usual=False), kpis, check_exact=True)
    assert len(built) == 1

    # The same rows as from the full BAU reference, which is then run once for both.
    service = baseline_service(env)
    service.clear()
    with_reference = env.evaluate_v2(include_business_as_usual=True)
    assert [lean for lean, _ in built] == [True, False]
    assert native_reference(env) == lean_reference
    rows = ['level', 'name', 'cost_function']
    expected = kpis.set_index(rows)['value']
    actual = with_reference.set_index(rows)['value'].reindex(expected.index)
    np.testing.assert_array_equal(actual.to_numpy(dtype=float), expected.to_numpy(dtype=float))


def test_reference_rows_and_baseline_share_one_sidecar_run(monkeypatch):
    env = _completed_env()
    built = _track_sidecars(monkeypatch, env)
    env.evaluate_v2(include_business_as_usual=True)
    env.evaluate_v2(include_business_as_usual=False)

    assert [lean for lean, _ in built] == [False]


def test_sidecar_reports_progress():
    env = _completed_env()
    events = []
    env.evaluate_v2(include_business_as_usual=False, progress_callback=events.append)
    sidecar = [e for e in events if e['stage'] == 'business_as_usual_sidecar']

    assert [e['status'] for e in sidecar[:2]] == ['started', 'running'] and sidecar[-1]['status'] == 'completed'
    assert all(e['sidecar_purpose'] == 'ev_charging' and e['ev_charge_target'] == 'full' for e in sidecar)
    running = [e['time_step'] for e in sidecar if e['status'] == 'running']
    assert running == sorted(running) and running[-1] == sidecar[-2]['target_time_step'] == env.time_step
    assert 2 <= len(running) <= 21
    json.dumps(events, allow_nan=False)

    events = []
    baseline_service(env).clear()
    env.evaluate_v2(include_business_as_usual=True, progress_callback=events.append)
    assert {e['sidecar_purpose'] for e in events if e['stage'] == 'business_as_usual_sidecar'} == {'reference'}


def test_rule_engine_parses_deferrable_names_once_per_layout(monkeypatch):
    from citylearn.agents._rule_engine import RulePolicyBase

    env = _completed_env('pt_rec_4', 4)
    agent = BusinessAsUsualAgent(env)
    engine = agent._engine
    index = next(i for i, names in enumerate(engine._obs_index) if RulePolicyBase._deferrable_observation_prefixes(names))
    obs_map = engine._obs_index[index]
    expected = RulePolicyBase._deferrable_observation_prefixes(obs_map)
    calls = []
    parse = RulePolicyBase._parse_deferrable_observation_prefix
    monkeypatch.setattr(RulePolicyBase, '_parse_deferrable_observation_prefix',
                        staticmethod(lambda name: calls.append(name) or parse(name)))

    assert [engine._layout_deferrable_observation_prefixes(obs_map) for _ in range(3)] == [expected]*3
    assert len(calls) == len(obs_map)
    # A new layout (attach) is parsed again.
    engine._obs_index[index] = dict(obs_map)
    assert engine._layout_deferrable_observation_prefixes(engine._obs_index[index]) == expected
    assert len(calls) == 2*len(obs_map)
