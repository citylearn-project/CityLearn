"""Record the decentralised rollout that tests/test_parallel_env_equivalence.py replays on CityLearnParallelEnv.

CityLearn 4.0 replaced the list-based decentralised mode of CityLearnEnv (``central_agent=False``) with
CityLearnParallelEnv. The reference was written with the list-based mode, by master at 126df8c5 (version 3.9.3),
e.g. from the repository root:

    mkdir /tmp/citylearn-3.x && git archive 126df8c5 | tar -x -C /tmp/citylearn-3.x
    cd /tmp/citylearn-3.x && PYTHONPATH=$PWD python tests/data/multi_agent_equivalence/generate.py

It steps four buildings with different observation and action spaces with fixed actions and writes their
observations, rewards and KPIs (``evaluate`` and ``evaluate_v2``) to ``reference.json.gz``.
"""

import gzip
import json
import math
from pathlib import Path

import citylearn
from citylearn.citylearn import CityLearnEnv

assert citylearn.__version__.startswith('3.'), f'Run with CityLearn 3.x, not {citylearn.__version__} ({citylearn.__file__}).'
OUTPUT = Path(__file__).resolve().parent
DATASET = 'citylearn_challenge_2022_phase_all_plus_evs'
BUILDINGS = [0, 1, 3, 14]
EPISODE_TIME_STEPS = 24


def fixed_action(time_step: int, index: int, low: float, high: float) -> float:
    """A deterministic action inside [low, high] that changes with the step and the action index."""

    fraction = 0.5 + 0.4 * math.sin(0.7 * time_step + 1.3 * index)
    return float(low + (high - low) * fraction)


def kpi_rows(frame):
    """The (cost_function, level, name, value) of every KPI row; NaN is written as null."""

    rows = []

    for record in frame.to_dict(orient='records'):
        value = record['value']
        value = None if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)
        rows.append([record['cost_function'], record['level'], record['name'], value])

    return rows


def main():
    env = CityLearnEnv(
        DATASET, central_agent=False, buildings=BUILDINGS, episode_time_steps=EPISODE_TIME_STEPS,
        random_seed=0, render_mode='none',
    )
    observations, _ = env.reset()
    record = {
        'citylearn_version': citylearn.__version__,
        'dataset': DATASET,
        'buildings': [b.name for b in env.buildings],
        'episode_time_steps': EPISODE_TIME_STEPS,
        'observation_names': env.observation_names,
        'action_names': env.action_names,
        'observations': [[list(map(float, o)) for o in observations]],
        'rewards': [],
    }
    time_step = 0
    terminated = truncated = False

    while not (terminated or truncated):
        actions = [
            [fixed_action(time_step, j, float(lo), float(hi)) for j, (lo, hi) in enumerate(zip(s.low, s.high))]
            for s in env.action_space
        ]
        observations, rewards, terminated, truncated, _ = env.step(actions)
        record['observations'].append([list(map(float, o)) for o in observations])
        record['rewards'].append([float(r) for r in rewards])
        time_step += 1

    record['evaluate'] = kpi_rows(env.evaluate())
    record['evaluate_v2'] = kpi_rows(env.evaluate_v2())
    with gzip.open(OUTPUT / 'reference.json.gz', 'wt', encoding='utf-8') as f:
        json.dump(record, f, sort_keys=True)


if __name__ == '__main__':
    main()
