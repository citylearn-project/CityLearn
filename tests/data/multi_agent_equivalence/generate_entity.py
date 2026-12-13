"""Record the decentralised entity rollouts that tests/test_parallel_env_entity_equivalence.py replays on
CityLearnParallelEnv.

CityLearn 4.0 replaced the list-based decentralised mode of CityLearnEnv (``central_agent=False``) with
CityLearnParallelEnv. These references were written with that mode under the entity interface, by master at
126df8c5 (version 3.9.3), e.g. from the repository root:

    mkdir /tmp/citylearn-3.x && git archive 126df8c5 | tar -x -C /tmp/citylearn-3.x
    cd /tmp/citylearn-3.x && PYTHONPATH=$PWD python tests/data/multi_agent_equivalence/generate_entity.py

Each case steps every member with fixed flat-like actions, one vector per active member, and writes the entity
tables, the active members, the rewards and the KPIs (``evaluate`` and ``evaluate_v2``) to
``reference_entity.json.gz``. To keep the file small, the entity tables are written whole only for pt_rec_4 and as
a SHA-256 digest of their float64 bytes at every step, and ``evaluate_v2`` as its district rows and a digest of all
its rows. The dynamic cases are short windows of the dynamic topology demo around a member that
joins, assets that come and go, and a member that leaves. Each case also records the ``evaluate_v2`` KPIs of the
built-in agents that support the entity interface, after one episode of ``learn``.
"""

import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import citylearn
from citylearn.agents.base import NoControlAgent
from citylearn.agents.baseline import BusinessAsUsualAgent, RBCBasicPolicy, RBCCommunityPolicy, RBCSmartPolicy
from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet

assert citylearn.__version__.startswith('3.'), f'Run with CityLearn 3.x, not {citylearn.__version__} ({citylearn.__file__}).'
OUTPUT = Path(__file__).resolve().parent
DYNAMIC = 'citylearn_three_phase_dynamic_topology_demo'
CASES = {
    'pt_rec_4': {'dataset': 'pt_rec_4', 'episode_time_steps': 24},
    # Building_18 joins at 1000.
    'dynamic_join': {'dataset': DYNAMIC, 'window': [996, 1007]},
    # Building_2 gets a charger at 1300 and Building_5 loses its own at 1500; the earlier events replay at reset.
    'dynamic_assets': {'dataset': DYNAMIC, 'window': [1497, 1504]},
    # Building_18 leaves at 3200.
    'dynamic_leave': {'dataset': DYNAMIC, 'window': [3196, 3207]},
}
AGENTS = {
    'business_as_usual': BusinessAsUsualAgent,
    'no_control': NoControlAgent,
    'rbc_basic': RBCBasicPolicy,
    'rbc_smart': RBCSmartPolicy,
    'rbc_community': RBCCommunityPolicy,
}


def fixed_action(time_step: int, member: int, index: int, low: float, high: float) -> float:
    """A deterministic action inside [low, high] that changes with the step, the member and the action index."""

    fraction = 0.5 + 0.4 * math.sin(0.7 * time_step + 1.3 * index + 0.9 * member)
    return float(low + (high - low) * fraction)


def kpi_rows(frame):
    """The (cost_function, level, name, value) of every KPI row; NaN is written as null."""

    rows = []

    for record in frame.to_dict(orient='records'):
        value = record['value']
        value = None if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)
        rows.append([record['cost_function'], record['level'], record['name'], value])

    return rows


def kpi_digest(rows):
    """SHA-256 of every KPI row, with exact values."""

    rows = sorted([c, level, name, None if value is None else float(value).hex()] for c, level, name, value in rows)
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def evaluate_v2_rows(frame):
    rows = kpi_rows(frame)
    return {'district': [r for r in rows if r[1] == 'district'], 'count': len(rows), 'digest': kpi_digest(rows)}


def table_digests(observations):
    """SHA-256 of each entity table's shape and float64 bytes."""

    digests = {}

    for name, table in observations['tables'].items():
        values = np.ascontiguousarray(table, dtype=np.float64)
        digests[name] = hashlib.sha256(repr(values.shape).encode() + values.tobytes()).hexdigest()

    return digests


def full_tables(observations):
    return {name: np.asarray(table, dtype=np.float64).tolist() for name, table in observations['tables'].items()}


def make_env(case):
    if 'window' in case:
        schema = DataSet().get_schema(case['dataset'])
        schema['simulation_start_time_step'], schema['simulation_end_time_step'] = case['window']
        kwargs = {'topology_mode': 'dynamic'}

    else:
        schema = case['dataset']
        kwargs = {'episode_time_steps': case['episode_time_steps']}

    return CityLearnEnv(schema, central_agent=False, interface='entity', random_seed=0, render_mode='none', **kwargs)


def rollout(case):
    env = make_env(case)
    observations, _ = env.reset()
    record = {
        'members': [[b.name for b in env.buildings]],
        'action_names': [],
        'table_digests': [table_digests(observations)],
        'tables': [full_tables(observations)] if 'window' not in case else None,
        'table_ids': [{name: spec['ids'] for name, spec in env.entity_specs['tables'].items()}],
        'rewards': [],
    }
    time_step = 0
    terminated = truncated = False

    while not (terminated or truncated):
        record['action_names'].append([list(b.active_actions) for b in env.buildings])
        actions = [
            [
                fixed_action(time_step, i, j, float(lo), float(hi))
                for j, (lo, hi) in enumerate(zip(b.action_space.low, b.action_space.high))
            ]
            for i, b in enumerate(env.buildings)
        ]
        observations, rewards, terminated, truncated, _ = env.step(actions)
        record['members'].append([b.name for b in env.buildings])
        record['table_digests'].append(table_digests(observations))

        if record['tables'] is not None:
            record['tables'].append(full_tables(observations))
        record['table_ids'].append({name: spec['ids'] for name, spec in env.entity_specs['tables'].items()})
        record['rewards'].append([float(r) for r in rewards])
        time_step += 1

    record['evaluate'] = kpi_rows(env.evaluate())
    record['evaluate_v2'] = evaluate_v2_rows(env.evaluate_v2())
    env.close()

    return record


def agent_kpis(case):
    kpis = {}

    for name, agent_class in AGENTS.items():
        env = make_env(case)
        agent_class(env).learn(episodes=1)
        kpis[name] = {
            'evaluate_v2': evaluate_v2_rows(env.evaluate_v2()),
            'rewards': [[float(r) for r in rewards] for rewards in env.rewards[1:]],
        }
        env.close()

    return kpis


def main():
    reference = {'citylearn_version': citylearn.__version__, 'cases': {}}

    for name, case in CASES.items():
        reference['cases'][name] = {**case, **rollout(case), 'agents': agent_kpis(case)}
        print(name, 'done', flush=True)

    with gzip.open(OUTPUT / 'reference_entity.json.gz', 'wt', encoding='utf-8') as f:
        json.dump(reference, f, sort_keys=True)


if __name__ == '__main__':
    main()
