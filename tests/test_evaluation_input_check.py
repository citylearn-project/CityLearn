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
from private_access import baseline_service, restore_released_baseline_state

DATASETS = Path(__file__).resolve().parents[1] / 'data' / 'datasets'


@pytest.fixture
def env(tmp_path, request):
    root = tmp_path / 'dataset'
    shutil.copytree(DATASETS / 'citylearn_challenge_2022_phase_all_plus_evs', root)
    schema = json.loads((root / 'schema.json').read_text(encoding='utf-8'))
    schema['root_directory'] = str(root)
    env = CityLearnEnv(schema, episode_time_steps=6, random_seed=0, **getattr(request, 'param', {}))
    env.reset()

    while not (env.terminated or env.truncated):
        env.step([[0.0]*space.shape[0] for space in env.action_space])

    yield env
    env.close()


@pytest.mark.parametrize('method, kwargs', [
    ('evaluate', {}), ('evaluate_v2', {}), ('evaluate_v2', {'include_business_as_usual': False}),
])
def test_an_evaluation_checks_the_input_files_once(env, monkeypatch, method, kwargs):
    # This one also builds the business-as-usual environment, which checks the files that it loads itself.
    first = getattr(env, method)(**kwargs)
    checks = []
    input_changes = temporal.input_changes
    monkeypatch.setattr(temporal, 'input_changes', lambda snapshot: checks.append(1) or input_changes(snapshot))

    second = getattr(env, method)(**kwargs)
    assert len(checks) == 1
    pd.testing.assert_frame_equal(first, second, check_exact=True)

    getattr(env, method)(**kwargs)
    assert len(checks) == 2


def test_the_kpi_family_audit_checks_the_input_files_once(env, monkeypatch):
    first = env.get_kpi_family_audit()
    checks = []
    input_changes = temporal.input_changes
    monkeypatch.setattr(temporal, 'input_changes', lambda snapshot: checks.append(1) or input_changes(snapshot))
    assert env.get_kpi_family_audit() == first and first['equity']
    assert len(checks) == 1


@pytest.mark.parametrize('env', [{'business_as_usual_ev_charge_target': 'requested'}], indirect=True)
def test_a_direct_run_of_the_reference_checks_the_input_files_once(env, monkeypatch):
    """This reference takes the baseline EV charging of every building from another run."""
    env.run_business_as_usual_baseline()
    checks = []
    input_changes = temporal.input_changes
    monkeypatch.setattr(temporal, 'input_changes', lambda snapshot: checks.append(1) or input_changes(snapshot))
    env.run_business_as_usual_baseline(force=True)
    # The second check is the one of the new business-as-usual environment.
    assert len(checks) == 2


def test_an_environment_that_an_earlier_release_saved_can_be_evaluated(env):
    restore_released_baseline_state(env)
    assert not env.evaluate().empty
    assert not env.evaluate_v2().empty


def _change_an_input_file(env):
    path = Path(env.root_directory) / 'Building_1.csv'
    path.write_text(path.read_text(encoding='utf-8') + '\n', encoding='utf-8')


def test_a_copy_made_during_an_evaluation_checks_the_input_files_itself(env):
    with baseline_service(env).single_input_check():
        env.evaluate()
        copy = deepcopy(env)

    try:
        _change_an_input_file(env)

        with pytest.raises(ValueError, match='Native BAU inputs changed since loading'):
            copy.evaluate()
    finally:
        copy.close()


@pytest.mark.parametrize('env', [{'business_as_usual_ev_charge_target': 'requested'}], indirect=True)
def test_an_input_file_that_changes_before_the_reference_loads_it_is_rejected(env):
    changed = []

    def progress(event):
        # The first run gives the baseline EV charging. The reference is built after it.
        if (event['stage'], event['status']) == ('business_as_usual_sidecar', 'completed') and not changed:
            assert event['sidecar_purpose'] == 'ev_charging'
            _change_an_input_file(env)
            changed.append(event)

    with pytest.raises(ValueError, match='Native BAU inputs changed since loading'):
        env.evaluate_v2(progress_callback=progress)

    assert len(changed) == 1


def test_an_interrupted_evaluation_does_not_end_the_checks(env):
    def interrupt(event):
        # The rows of the buildings come first and need the check.
        if event['stage'] == 'district_energy':
            raise KeyboardInterrupt

    # Later calls read the results of this one, so they load no files that they would compare as well.
    env.evaluate_v2()

    with pytest.raises(KeyboardInterrupt):
        env.evaluate_v2(progress_callback=interrupt)

    _change_an_input_file(env)

    with pytest.raises(ValueError, match='Native BAU inputs changed since loading'):
        env.evaluate_v2()


def test_reads_outside_of_an_evaluation_do_not_end_the_checks(env):
    env.run_business_as_usual_baseline()
    env.buildings[0].net_electricity_consumption_without_storage
    _change_an_input_file(env)

    with pytest.raises(ValueError, match='Native BAU inputs changed since loading'):
        env.evaluate()


@pytest.mark.parametrize('method', ['evaluate', 'evaluate_v2', 'run_business_as_usual_baseline'])
def test_an_input_file_that_changed_since_loading_is_rejected(env, method):
    getattr(env, method)()
    _change_an_input_file(env)

    with pytest.raises(ValueError, match='Native BAU inputs changed since loading'):
        getattr(env, method)()
