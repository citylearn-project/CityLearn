"""The `electric_vehicles` selection and the fast stepping of EVs that no charger visits."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from citylearn.citylearn import CityLearnEnv
from citylearn.internal import idle_evs

DATASET = Path(__file__).resolve().parents[1]/'data'/'datasets'/'citylearn_challenge_2022_phase_all_plus_evs'
IDLE = ['Idle_Electric_Vehicle_1', 'Idle_Electric_Vehicle_2', 'Idle_Electric_Vehicle_3']


def _schema(idle=True):
    schema = json.loads((DATASET/'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(DATASET)
    definitions = schema['electric_vehicles_def']
    template = definitions['Electric_Vehicle_1']

    if idle:
        # No charger schedule names these EVs.
        for i, name in enumerate(IDLE):
            definition = deepcopy(template)
            definition['battery']['attributes']['initial_soc'] = 0.2 + 0.2*i
            definitions[name] = definition

    return schema


def _env(schema=None, **kwargs):
    kwargs = {
        'simulation_start_time_step': 0, 'simulation_end_time_step': 72, 'episode_time_steps': 73,
        'random_seed': 0, 'render_mode': 'none', 'export_kpis_on_episode_end': False, **kwargs,
    }
    return CityLearnEnv(_schema() if schema is None else schema, **kwargs)


def test_electric_vehicles_argument_selects_by_name_index_and_instance():
    names = list(_schema()['electric_vehicles_def'])

    assert [ev.name for ev in _env().electric_vehicles] == names
    # The argument was ignored: every included EV was loaded.
    assert [ev.name for ev in _env(electric_vehicles=['Electric_Vehicle_3', 'Electric_Vehicle_1']).electric_vehicles] \
        == ['Electric_Vehicle_1', 'Electric_Vehicle_3']
    assert [ev.name for ev in _env(electric_vehicles=[0, 9]).electric_vehicles] == [names[0], names[9]]
    assert _env(electric_vehicles=[]).electric_vehicles == []

    source = _env().electric_vehicles[:2]
    env = _env(electric_vehicles=source)
    assert env.electric_vehicles[0] is source[0] and len(env.electric_vehicles) == 2

    # A name selection overrides the schema's `include` flag, as for buildings.
    schema = _schema()
    schema['electric_vehicles_def']['Electric_Vehicle_2']['include'] = False
    assert [ev.name for ev in _env(schema, electric_vehicles=['Electric_Vehicle_2']).electric_vehicles] \
        == ['Electric_Vehicle_2']

    with pytest.raises(ValueError, match='not in the schema'):
        _env(electric_vehicles=['Electric_Vehicle_99'])

    with pytest.raises(ValueError, match='out of range'):
        _env(electric_vehicles=[len(names)])


def _rollout(env, steps=None, replace_list_at=None):
    rng = np.random.default_rng(7)
    observations, _ = env.reset(seed=0)
    trace = [observations]
    done, step = False, 0

    while not done:
        if replace_list_at is not None and step == replace_list_at:
            # The same EVs in a new list: the group no longer matches and is released.
            env.electric_vehicles = list(env.electric_vehicles)

        if isinstance(env.action_space, list):
            actions = [rng.uniform(s.low, s.high).astype(np.float32).tolist() for s in env.action_space]
        else:
            tables = env.action_space['tables']
            tables = tables.spaces if hasattr(tables, 'spaces') else tables
            actions = {'tables': {k: rng.uniform(s.low, s.high).astype(np.float32) for k, s in tables.items()}}
        observations, reward, terminated, truncated, _ = env.step(actions)
        events = [list(ev.battery.energy_provenance_events) for ev in env.electric_vehicles]
        trace.append((observations, reward, events))
        done = bool(np.all(terminated)) or bool(np.all(truncated))
        step += 1

    batteries = {
        ev.name: (
            np.array(ev.battery.soc), np.array(ev.battery._StorageDevice__soc_initialized),
            np.array(ev.battery.capacity_before_step), np.array(ev.battery.capacity_history),
            np.array(ev.battery.energy_balance), ev.time_step, ev.battery.time_step,
        )
        for ev in env.electric_vehicles
    }
    return trace, batteries


def _assert_same(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _assert_same(a, b)
    elif isinstance(left, np.ndarray):
        assert left.dtype == right.dtype and left.shape == right.shape
        assert left.tobytes() == right.tobytes()
    else:
        assert left == right or (left != left and right != right)


@pytest.mark.parametrize('physics_invariant_checks', [False, True])
def test_idle_evs_are_stepped_together_with_identical_results(monkeypatch, physics_invariant_checks):
    env = _env(interface='entity', physics_invariant_checks=physics_invariant_checks)
    fast = _rollout(env)
    group = env._idle_electric_vehicles
    # Before, every EV went through the battery model one by one.
    assert group is not None and sorted(ev.name for ev in group.evs) == IDLE
    assert {ev.name for ev in group.active}.isdisjoint(IDLE)

    monkeypatch.setattr(idle_evs.IdleElectricVehicles, 'build', classmethod(lambda cls, env: None))
    reference_env = _env(interface='entity', physics_invariant_checks=physics_invariant_checks)
    reference = _rollout(reference_env)
    assert reference_env._idle_electric_vehicles is None

    _assert_same(fast, reference)
    # The idle EVs drift away from home: their SOC changes although no charger connects them.
    assert len(np.unique(fast[1][IDLE[0]][0])) > 10


def test_replacing_the_ev_list_releases_the_group_with_identical_results(monkeypatch):
    released = _rollout(_env(), replace_list_at=40)

    monkeypatch.setattr(idle_evs.IdleElectricVehicles, 'build', classmethod(lambda cls, env: None))
    reference = _rollout(_env(), replace_list_at=40)

    _assert_same(released, reference)


def test_block_draws_equal_single_draws():
    single = np.random.default_rng(3)
    block = np.random.default_rng(3)
    std = 0.2*np.sqrt(0.25)

    assert np.array([single.normal(1.0, std) for _ in range(idle_evs.DRAW_BLOCK)]).tobytes() \
        == block.normal(1.0, std, idle_evs.DRAW_BLOCK).tobytes()
