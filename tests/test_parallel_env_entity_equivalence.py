"""CityLearnParallelEnv reproduces the decentralised entity mode of CityLearn 3.x, under a static and a dynamic
topology.

tests/data/multi_agent_equivalence/reference_entity.json.gz holds rollouts with fixed actions recorded with
`CityLearnEnv(central_agent=False, interface='entity')` before CityLearn 4.0 removed that mode (see
generate_entity.py next to it), on pt_rec_4 and on windows of the dynamic topology demo where a member joins, assets
come and go, and a member leaves. The same actions, given as each agent's action tables, must give the same entity
tables, members, rewards and KPIs; the built-in agents that support the entity interface must give the same KPIs.
"""

import gzip
import hashlib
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


def _kpi_digest(rows):
    rows = sorted([c, level, name, None if value is None else float(value).hex()] for c, level, name, value in rows)
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def _table_digests(observations):
    digests = {}

    for name, table in observations['tables'].items():
        values = np.ascontiguousarray(table, dtype=np.float64)
        digests[name] = hashlib.sha256(repr(values.shape).encode() + values.tobytes()).hexdigest()

    return digests


def _make_env(case):
    if 'window' in case:
        schema = DataSet().get_schema(case['dataset'])
        schema['simulation_start_time_step'], schema['simulation_end_time_step'] = case['window']
        kwargs = {'topology_mode': 'dynamic'}

    else:
        schema = case['dataset']
        kwargs = {'episode_time_steps': case['episode_time_steps']}

    return CityLearnParallelEnv(schema, interface='entity', random_seed=0, render_mode='none', **kwargs)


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
    return {name: np.array(table) for name, table in env.simulation.observations['tables'].items()}


def _rollout(case, as_tables=True):
    env = _make_env(case)
    observations, _ = env.reset()
    record = {
        'members': [list(env.agents)],
        'table_digests': [_table_digests(env.simulation.observations)],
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

        acting = list(env.agents)
        observations, rewards, terminations, _, _ = env.step(actions)
        assert list(rewards)[:len(acting)] == acting
        record['members'].append([b.name for b in env.buildings])
        record['table_digests'].append(_table_digests(env.simulation.observations))
        record['table_ids'].append({name: spec['ids'] for name, spec in env.simulation.entity_specs['tables'].items()})
        record['observations'].append(observations)
        record['tables'].append(_tables(env))
        record['rewards'].append([rewards[a] for a in acting])
        record['terminations'].append(terminations)
        time_step += 1

    return env, record


@pytest.fixture(scope='module', params=CASES)
def case_rollout(request):
    case = _REFERENCE['cases'][request.param]
    env, record = _rollout(case)
    yield request.param, case, env, record
    env.close()


def test_members_and_entity_tables_match_3x(case_rollout):
    _, reference, _, record = case_rollout

    assert record['members'] == reference['members']
    assert record['table_ids'] == reference['table_ids']
    assert record['table_digests'] == reference['table_digests']


def test_rewards_match_3x(case_rollout):
    _, reference, _, record = case_rollout

    assert record['rewards'] == reference['rewards']


def test_kpis_match_3x(case_rollout):
    _, reference, env, _ = case_rollout
    expected = {(c, level, name): value for c, level, name, value in reference['evaluate']}
    actual = {(c, level, name): value for c, level, name, value in _kpi_rows(env.evaluate())}
    assert set(actual) == set(expected)

    for key, value in expected.items():
        assert actual[key] == (None if value is None else pytest.approx(value, rel=1.0e-9, abs=1.0e-12)), key

    rows = _kpi_rows(env.evaluate_v2())
    assert len(rows) == reference['evaluate_v2']['count']
    assert [r for r in rows if r[1] == 'district'] == reference['evaluate_v2']['district']
    assert _kpi_digest(rows) == reference['evaluate_v2']['digest']


def test_agent_observations_are_their_rows_of_the_entity_tables(case_rollout):
    _, reference, env, record = case_rollout

    if reference['tables'] is not None:
        assert [{k: v.tolist() for k, v in tables.items()} for tables in record['tables']] == reference['tables']

    for observations, tables, ids in zip(record['observations'], record['tables'], record['table_ids']):
        for agent, observation in observations.items():
            if agent not in ids['building']:
                # A member that left in this step: its last observation has masks 0.
                assert all(not observation[k].any() for k in observation if k.endswith('_mask'))
                continue

            assert np.array_equal(observation['district'][0], np.float32(tables['district'][0]))
            assert np.array_equal(observation['building'][0], np.float32(tables['building'][ids['building'].index(agent)]))

            for table, slot_ids in env.entity_slots(agent).items():
                for slot, asset in enumerate(slot_ids):
                    assert observation[f'{table}_mask'][slot] == (asset in ids[table])

                    if asset in ids[table]:
                        assert np.array_equal(observation[table][slot], np.float32(tables[table][ids[table].index(asset)]))


def test_departed_and_joined_members(case_rollout):
    name, _, env, record = case_rollout

    if name == 'dynamic_join':
        step = next(i for i, members in enumerate(record['members']) if 'Building_18' in members)
        assert step > 0
        assert 'Building_18' in record['observations'][step]
        assert record['terminations'][step - 1]['Building_18'] is False

    elif name == 'dynamic_leave':
        step = next(i for i, members in enumerate(record['members']) if 'Building_18' not in members)
        assert record['terminations'][step - 1]['Building_18'] is True
        assert not any(v for k, v in record['terminations'][step - 1].items() if k != 'Building_18')
        observation = record['observations'][step]['Building_18']
        assert all(not observation[k].any() for k in observation if k.endswith('_mask'))
        assert all('Building_18' not in observations for observations in record['observations'][step + 1:])
        # The member that left keeps its history in the KPIs.
        assert 'Building_18' in set(env.evaluate_v2()['name'])

    else:
        pytest.skip('No member joins or leaves in this case.')


def test_flat_action_vectors_give_the_same_rollout():
    case = _REFERENCE['cases']['pt_rec_4']
    env, record = _rollout(case, as_tables=False)

    try:
        assert record['table_digests'] == case['table_digests']
        assert _kpi_digest(_kpi_rows(env.evaluate_v2())) == case['evaluate_v2']['digest']

    finally:
        env.close()


@pytest.mark.parametrize('case_name', CASES)
@pytest.mark.parametrize('agent_name', sorted(AGENTS))
def test_built_in_agents_match_3x(case_name, agent_name):
    case = _REFERENCE['cases'][case_name]
    expected = case['agents'][agent_name]
    env = _make_env(case)

    try:
        AGENTS[agent_name](env).learn(episodes=1)
        rows = _kpi_rows(env.evaluate_v2())
        assert [r for r in rows if r[1] == 'district'] == expected['evaluate_v2']['district']
        assert _kpi_digest(rows) == expected['evaluate_v2']['digest']
        assert [[float(r) for r in rewards] for rewards in env.simulation.rewards[1:]] == expected['rewards']

    finally:
        env.close()
