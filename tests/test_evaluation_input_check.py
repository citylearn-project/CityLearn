# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""One evaluation checks once that the input files are unchanged, and still rejects changed ones."""

from copy import deepcopy
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from citylearn.citylearn import CityLearnEnv
from citylearn.internal import temporal
from private_access import baseline_service

DATASETS = Path(__file__).resolve().parents[1] / 'data' / 'datasets'


@pytest.fixture
def env(tmp_path):
    root = tmp_path / 'dataset'
    shutil.copytree(DATASETS / 'citylearn_challenge_2022_phase_all_plus_evs', root)
    schema = json.loads((root / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(root)
    env = CityLearnEnv(schema, episode_time_steps=6, random_seed=0)
    env.reset()

    while not (env.terminated or env.truncated):
        env.step([[0.0]*space.shape[0] for space in env.action_space])

    yield env
    env.close()


@pytest.mark.parametrize('method, kwargs', [
    ('evaluate', {}), ('evaluate_v2', {}), ('evaluate_v2', {'include_business_as_usual': False}),
])
def test_an_evaluation_checks_the_input_files_once(env, monkeypatch, method, kwargs):
    first = getattr(env, method)(**kwargs)
    checks = []
    input_changes = temporal.input_changes
    monkeypatch.setattr(temporal, 'input_changes', lambda snapshot: checks.append(1) or input_changes(snapshot))
    second = getattr(env, method)(**kwargs)

    # evaluate_v2() with the business-as-usual rows also checks when it reads that reference.
    count = len(checks)
    assert 1 <= count <= 2
    pd.testing.assert_frame_equal(first, second, check_exact=True)

    getattr(env, method)(**kwargs)
    assert len(checks) == 2*count


def _change_an_input_file(env):
    path = next(Path(row['path']) for name, row in env._input_snapshot.items() if name.startswith('Building_1.'))
    path.write_text(path.read_text(encoding='utf-8') + '\n', encoding='utf-8')


def test_a_copy_made_during_an_evaluation_checks_the_input_files_itself(env):
    with baseline_service(env).single_input_check():
        env.evaluate()
        copy = deepcopy(env)

    _change_an_input_file(env)

    with pytest.raises(ValueError, match='Native BAU inputs changed since loading'):
        copy.evaluate()


@pytest.mark.parametrize('method', ['evaluate', 'evaluate_v2'])
def test_an_input_file_that_changed_since_loading_is_rejected(env, method):
    getattr(env, method)()
    _change_an_input_file(env)

    with pytest.raises(ValueError, match='Native BAU inputs changed since loading'):
        getattr(env, method)()
