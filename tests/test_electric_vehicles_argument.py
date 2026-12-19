# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""`CityLearnEnv(electric_vehicles=...)` selects the EVs that are loaded and simulated."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from citylearn.citylearn import CityLearnEnv

DATASET = Path(__file__).resolve().parents[1]/'data'/'datasets'/'citylearn_challenge_2022_phase_all_plus_evs'


def _schema():
    schema = json.loads((DATASET/'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(DATASET)
    return schema


def _env(schema=None, **kwargs):
    kwargs = {
        'simulation_start_time_step': 0, 'simulation_end_time_step': 48, 'episode_time_steps': 49,
        'random_seed': 0, 'render_mode': 'none', 'export_kpis_on_episode_end': False, **kwargs,
    }
    return CityLearnEnv(_schema() if schema is None else schema, **kwargs)


def _run(env):
    rng = np.random.default_rng(7)
    env.reset(seed=0)
    done = False

    while not done:
        if isinstance(env.action_space, list):
            actions = [rng.uniform(s.low, s.high).astype(np.float32).tolist() for s in env.action_space]
        else:
            tables = env.action_space['tables']
            tables = tables.spaces if hasattr(tables, 'spaces') else tables
            actions = {'tables': {k: rng.uniform(s.low, s.high).astype(np.float32) for k, s in tables.items()}}
        _, _, terminated, truncated, _ = env.step(actions)
        done = bool(np.all(terminated)) or bool(np.all(truncated))

    return env


def test_electric_vehicles_argument_selects_by_name_index_and_instance():
    names = list(_schema()['electric_vehicles_def'])

    assert [ev.name for ev in _env().electric_vehicles] == names
    # The argument was ignored: every included EV was loaded.
    assert [ev.name for ev in _env(electric_vehicles=['Electric_Vehicle_3', 'Electric_Vehicle_1']).electric_vehicles] \
        == ['Electric_Vehicle_1', 'Electric_Vehicle_3']
    assert [ev.name for ev in _env(electric_vehicles=[0, 5]).electric_vehicles] == [names[0], names[5]]
    assert _env(electric_vehicles=[]).electric_vehicles == []

    source = _env().electric_vehicles[:2]
    env = _env(electric_vehicles=source)
    assert len(env.electric_vehicles) == 2 and env.electric_vehicles[0] is source[0]

    # A name selection overrides the schema's `include` flag, as for buildings.
    schema = _schema()
    schema['electric_vehicles_def']['Electric_Vehicle_2']['include'] = False
    assert 'Electric_Vehicle_2' not in [ev.name for ev in _env(schema).electric_vehicles]
    assert [ev.name for ev in _env(schema, electric_vehicles=['Electric_Vehicle_2']).electric_vehicles] \
        == ['Electric_Vehicle_2']

    with pytest.raises(ValueError, match='not in the schema'):
        _env(electric_vehicles=['Electric_Vehicle_99'])

    with pytest.raises(ValueError, match='out of range'):
        _env(electric_vehicles=[len(names)])


def test_only_the_selected_evs_are_simulated():
    selected = ['Electric_Vehicle_1', 'Electric_Vehicle_4']
    env = _run(_env(interface='entity', electric_vehicles=selected))

    assert [ev.name for ev in env.electric_vehicles] == selected
    # The entity EV table has one row per simulated EV.
    assert env.observations['tables']['ev'].shape[0] == len(selected)
    # Chargers whose schedules name other EVs leave them out: only the selected EVs were ever connected.
    connected = {
        ev.name for building in env.buildings for charger in building.electric_vehicle_chargers or []
        for ev in charger.past_connected_evs if ev is not None
    }
    assert connected and connected <= set(selected)


def test_selecting_every_ev_gives_the_same_kpis():
    names = list(_schema()['electric_vehicles_def'])
    default = _run(_env())
    selected = _run(_env(electric_vehicles=names))

    for left, right in zip(default.electric_vehicles, selected.electric_vehicles):
        assert left.name == right.name
        assert np.array_equal(left.battery.soc, right.battery.soc)

    pd.testing.assert_frame_equal(default.evaluate_v2(), selected.evaluate_v2())
