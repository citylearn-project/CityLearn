"""CityLearnParallelEnv reproduces the decentralised entity mode of CityLearn 3.x, under a static and a dynamic
topology.

tests/data/multi_agent_equivalence/reference_entity.json.gz holds rollouts with fixed actions recorded with
`CityLearnEnv(central_agent=False, interface='entity')` before CityLearn 4.0 removed that mode (see
generate_entity.py next to it), on pt_rec_4 and on windows of the dynamic topology demo where a member joins, assets
come and go, and a member leaves. The same actions, given as each agent's action tables, must give the same entity
tables, members, rewards and KPIs; the built-in agents that support the entity interface must give the same KPIs.

IDs, members, row keys and masks must match exactly. Float values are compared with a tolerance far tighter than any
change in behaviour: the last digits of sums change with the numpy and pandas builds (up to about 1e-13 relative
between the recording machine and CI).
"""

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest

from citylearn.agents.base import NoControlAgent
from citylearn.agents.baseline import BusinessAsUsualAgent, RBCBasicPolicy, RBCCommunityPolicy, RBCSmartPolicy
from citylearn.data import DataSet
from citylearn.parallel_env import CityLearnParallelEnv

REFERENCE = Path(__file__).resolve().parent / 'data' / 'multi_agent_equivalence' / 'reference_entity.json.gz'
AGENTS = {
    'business_as_usual': BusinessAsUsualAgent,
    'no_control': NoControlAgent,
    'rbc_basic': RBCBasicPolicy,
    'rbc_smart': RBCSmartPolicy,
    'rbc_community': RBCCommunityPolicy,
}

with gzip.open(REFERENCE, 'rt', encoding='utf-8') as f:
    _REFERENCE = json.load(f)

CASES = sorted(_REFERENCE['cases'])
RTOL = 1.0e-9
ATOL = 1.0e-9


# Same rules as generate_entity.py.
def _fixed_action(time_step: int, member: int, index: int, low: float, high: float) -> float:
    fraction = 0.5 + 0.4 * math.sin(0.7 * time_step + 1.3 * index + 0.9 * member)
    return float(low + (high - low) * fraction)


def _kpi_rows(frame):
    rows = []

    for record in frame.to_dict(orient='records'):
        value = record['value']
        value = None if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)
        rows.append([record['cost_function'], record['level'], record['name'], value])

    return rows


def _assert_values_close(actual, expected, label):
    """`actual` and `expected` hold the same values up to RTOL and ATOL, with None or NaN in the same places."""

    actual = np.array([np.nan if v is None else v for v in actual], dtype=np.float64)
    expected = np.array([np.nan if v is None else v for v in expected], dtype=np.float64)
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=True, err_msg=label)


def _assert_kpis_close(frame, keys, values, label):
    rows = _kpi_rows(frame)
    assert [row[:3] for row in rows] == keys, label
    _assert_values_close([row[3] for row in rows], values, label)


def _assert_tables_close(actual, expected, label):
    assert set(actual) == set(expected), label

    for name, table in expected.items():
        table = np.asarray(table, dtype=np.float64)
        assert actual[name].shape == table.shape, f'{label} {name}'
        np.testing.assert_allclose(actual[name], table, rtol=RTOL, atol=ATOL, equal_nan=True, err_msg=f'{label} {name}')


def _make_env(case, departed_members='mask'):
    if 'window' in case:
        schema = DataSet().get_schema(case['dataset'])
        schema['simulation_start_time_step'], schema['simulation_end_time_step'] = case['window']
        kwargs = {'topology_mode': 'dynamic'}

    else:
        schema = case['dataset']
        kwargs = {'episode_time_steps': case['episode_time_steps']}

    return CityLearnParallelEnv(
        schema, interface='entity', random_seed=0, render_mode='none', departed_members=departed_members, **kwargs,
    )


def _action_tables(env, agent, values):
    """`agent`'s flat action values, in `env.action_names[agent]` order, as its action tables."""

    values = dict(zip(env.action_names[agent], values))
    features = env.simulation.entity_specs['actions']
    space = env.action_space(agent)
    tables = {}

    for table, box in space.spaces.items():
        array = np.zeros(box.shape, dtype=np.float64)

        if table == 'building':
            for col, name in enumerate(features['building']['features']):
                array[0, col] = values.get(name, 0.0)

        else:
            prefix = {'charger': 'electric_vehicle_storage_', 'deferrable_appliance': 'deferrable_appliance_'}[table]

            for slot, asset in enumerate(env.entity_slots(agent)[table]):
                if asset is not None:
                    array[slot, 0] = values.get(prefix + asset[len(agent) + 1:], 0.0)

        tables[table] = array

    return tables


def _tables(env):
    return {name: np.array(table, dtype=np.float64) for name, table in env.simulation.observations['tables'].items()}


def _rollout(case, as_tables=True, departed_members='mask'):
    env = _make_env(case, departed_members)
    observations, _ = env.reset()
    record = {
        'members': [[b.name for b in env.buildings]],
        'table_ids': [{name: spec['ids'] for name, spec in env.simulation.entity_specs['tables'].items()}],
        'observations': [observations],
        'tables': [_tables(env)],
        'rewards': [],
        'terminations': [],
    }
    time_step = 0

    while env.agents:
        actions = {}

        for i, building in enumerate(env.buildings):
            values = [
                _fixed_action(time_step, i, j, float(lo), float(hi))
                for j, (lo, hi) in enumerate(zip(building.action_space.low, building.action_space.high))
            ]
            actions[building.name] = _action_tables(env, building.name, values) if as_tables else np.array(values)

        # The reference holds the rewards of the members in the community at the start of each step.
        acting = [b.name for b in env.buildings]
        observations, rewards, terminations, _, _ = env.step(actions)
        record['members'].append([b.name for b in env.buildings])
        record['table_ids'].append({name: spec['ids'] for name, spec in env.simulation.entity_specs['tables'].items()})
        record['observations'].append(observations)
        record['tables'].append(_tables(env))
        record['rewards'].append([rewards[a] for a in acting])
        record['terminations'].append(terminations)
        time_step += 1

    return env, record


@pytest.fixture(scope='module', params=[
    (name, mode) for name in CASES for mode in (['mask', 'terminate'] if name.startswith('dynamic') else ['mask'])
], ids=lambda param: '-'.join(param))
def case_rollout(request):
    name, mode = request.param
    case = _REFERENCE['cases'][name]
    env, record = _rollout(case, departed_members=mode)
    yield name, case, env, record
    env.close()


def test_members_and_entity_tables_match_3x(case_rollout):
    _, reference, _, record = case_rollout

    assert record['members'] == reference['members']
    assert record['table_ids'] == reference['table_ids']
    assert len(record['tables']) == len(reference['tables'])

    for step, (tables, expected) in enumerate(zip(record['tables'], reference['tables'])):
        _assert_tables_close(tables, expected, f'step {step}')


def test_rewards_match_3x(case_rollout):
    _, reference, _, record = case_rollout

    assert [len(rewards) for rewards in record['rewards']] == [len(rewards) for rewards in reference['rewards']]

    for step, (rewards, expected) in enumerate(zip(record['rewards'], reference['rewards'])):
        _assert_values_close(rewards, expected, f'step {step}')


def test_kpis_match_3x(case_rollout):
    _, reference, env, _ = case_rollout
    expected = {(c, level, name): value for c, level, name, value in reference['evaluate']}
    actual = {(c, level, name): value for c, level, name, value in _kpi_rows(env.evaluate())}
    assert set(actual) == set(expected)

    for key, value in expected.items():
        assert actual[key] == (None if value is None else pytest.approx(value, rel=RTOL, abs=ATOL)), key

    _assert_kpis_close(env.evaluate_v2(), reference['evaluate_v2_keys'], reference['evaluate_v2'], 'evaluate_v2')


def test_agent_observations_are_their_rows_of_the_entity_tables(case_rollout):
    _, _, env, record = case_rollout

    for observations, tables, ids in zip(record['observations'], record['tables'], record['table_ids']):
        for agent, observation in observations.items():
            if agent not in ids['building']:
                # A member out of the community: its observation has the active flag and masks 0.
                assert observation['active'].tolist() == [0.0] and not observation['building'].any()
                assert all(not observation[k].any() for k in observation if k.endswith('_mask'))
                continue

            assert observation['active'].tolist() == [1.0]

            assert np.array_equal(observation['district'][0], np.float32(tables['district'][0]))
            assert np.array_equal(observation['building'][0], np.float32(tables['building'][ids['building'].index(agent)]))

            for table, slot_ids in env.entity_slots(agent).items():
                for slot, asset in enumerate(slot_ids):
                    assert observation[f'{table}_mask'][slot] == (asset in ids[table])

                    if asset in ids[table]:
                        assert np.array_equal(observation[table][slot], np.float32(tables[table][ids[table].index(asset)]))


def test_departed_and_joined_members(case_rollout):
    name, _, env, record = case_rollout
    masked = env.departed_members == 'mask'

    if name == 'dynamic_join':
        step = next(i for i, members in enumerate(record['members']) if 'Building_18' in members)
        assert step > 0
        assert ('Building_18' in record['observations'][step - 1]) is masked
        assert record['observations'][step]['Building_18']['active'].tolist() == [1.0]
        assert record['terminations'][step - 1]['Building_18'] is False

    elif name == 'dynamic_leave':
        step = next(i for i, members in enumerate(record['members']) if 'Building_18' not in members)
        assert record['terminations'][step - 1]['Building_18'] is not masked
        assert not any(v for k, v in record['terminations'][step - 1].items() if k != 'Building_18')
        assert record['observations'][step]['Building_18']['active'].tolist() == [0.0]
        assert all(('Building_18' in observations) is masked for observations in record['observations'][step + 1:])
        # The member that left keeps its history in the KPIs.
        assert 'Building_18' in set(env.evaluate_v2()['name'])

    else:
        pytest.skip('No member joins or leaves in this case.')


def test_flat_action_vectors_give_the_same_rollout():
    """Action tables and flat vectors with the same values act the same, to the last bit, in the same process."""

    case = _REFERENCE['cases']['pt_rec_4']
    table_env, table_record = _rollout(case, as_tables=True)
    flat_env, flat_record = _rollout(case, as_tables=False)

    try:
        assert flat_record['members'] == table_record['members']
        assert flat_record['rewards'] == table_record['rewards']

        for flat_tables, tables in zip(flat_record['tables'], table_record['tables'], strict=True):
            assert set(flat_tables) == set(tables)
            assert all(np.array_equal(flat_tables[k], tables[k], equal_nan=True) for k in tables)

        assert _kpi_rows(flat_env.evaluate_v2()) == _kpi_rows(table_env.evaluate_v2())

    finally:
        table_env.close()
        flat_env.close()


@pytest.mark.parametrize('case_name', CASES)
@pytest.mark.parametrize('agent_name', sorted(AGENTS))
def test_built_in_agents_match_3x(case_name, agent_name):
    case = _REFERENCE['cases'][case_name]
    expected = case['agents'][agent_name]
    env = _make_env(case)

    try:
        AGENTS[agent_name](env).learn(episodes=1)
        _assert_kpis_close(env.evaluate_v2(), case['evaluate_v2_keys'], expected['evaluate_v2'], 'evaluate_v2')
        rewards = [[float(r) for r in step] for step in env.simulation.rewards[1:]]
        assert [len(step) for step in rewards] == [len(step) for step in expected['rewards']]

        for step, (values, expected_values) in enumerate(zip(rewards, expected['rewards'])):
            _assert_values_close(values, expected_values, f'rewards, step {step}')

    finally:
        env.close()
