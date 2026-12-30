# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import numpy as np
import pytest
from citylearn.internal.comparison import compare_manifests, compare_exports
from citylearn.internal.experiment import experiment_manifest
from citylearn.citylearn import CityLearnEnv
from citylearn.energy_model import Battery
from test_deferrable_appliance_integration import _schema_with_deferrable_appliance, _zero_flat_actions
from private_access import ev_drift_seed, remove_records_of_later_releases


def export_run(path, output, *, seed=0, ratio=.8, identity='controller-a'):
    env=CityLearnEnv(str(path), episode_time_steps=4, random_seed=seed,
                     render_directory=output, export_kpis_on_episode_end=False,
                     ev_departure_service_tolerance=.07)
    env.schema['community_market']={
        'enabled': True,
        'type': 'settlement',
        'attributes': {'local_price_ratio_to_grid_import': ratio, 'grid_export_price': 0.},
    }
    env._configure_community_market()
    env.reset()
    env.set_experiment_identity(identity,'test-v1',{'action':0.})
    while not env.terminated:
        env.step(_zero_flat_actions(env))
    env.export_final_kpis(filepath='kpis.csv')
    p=Path(env.new_folder_path)/'kpis.csv'
    env.close()
    return p


def test_relocated_exports_pair_with_distinct_controller_identity(tmp_path):
    source=tmp_path/'source';source.mkdir()
    path=_schema_with_deferrable_appliance(source)
    a=export_run(path,tmp_path/'a')
    import shutil
    moved=tmp_path/'relocated'
    shutil.copytree(path.parent,moved)
    moved_schema=moved/'schema.json'
    data=json.loads(moved_schema.read_text());data['root_directory']=str(moved)
    moved_schema.write_text(json.dumps(data))
    b=export_run(moved_schema,tmp_path/'b',identity='controller-b')
    report=compare_exports(a,b)
    assert report['status']=='paired',report
    left,right=(json.loads(x.with_suffix('.manifest.json').read_text()) for x in (a,b))
    assert left['schema_sha256']==right['schema_sha256']
    assert report['permitted_claim']=='controller_difference'
    assert report['baseline_reference']['evaluated']
    assert report['baseline_reference']['definition_version']=='immediate-full-charge-v4'
    assert report['baseline_reference']['resolved_parameters']['ev_normal_target_soc']==1
    assert report['final_inventory']['left'] is not None
    assert all(r['delta_right_minus_left'] in (None,0.) for r in report['kpis'])
    manifest=json.loads(a.with_suffix('.manifest.json').read_text())
    other=deepcopy(manifest);other['comparison_context']['random_seed']=1
    assert 'random_seed' in compare_manifests(manifest,other)['mismatches']
    other=deepcopy(manifest);other['comparison_context']['initial_inventory'][0]['energy_kwh']+=1
    assert 'initial_inventory' in compare_manifests(manifest,other)['mismatches']
    other=deepcopy(manifest);other['business_as_usual_reference']['definition_version']='immediate-full-charge-v3'
    assert 'business_as_usual_reference' in compare_manifests(manifest,other)['mismatches']
    other=deepcopy(manifest);other['comparison_context']['data_files_sha256']['Building_1.csv']='different'
    assert 'data_files_sha256' in compare_manifests(manifest,other)['mismatches']
    other=deepcopy(manifest);other['comparison_context']['observation']['interface']='entity'
    assert 'observation' in compare_manifests(manifest,other)['mismatches']


def _dataset_schema(dataset):
    return Path(__file__).resolve().parents[1]/'data'/'datasets'/dataset/'schema.json'


def _constructed_run_manifest(schema_path, after_reset=None, **kwargs):
    env=CityLearnEnv(schema_path, episode_time_steps=kwargs.pop('episode_time_steps',4), random_seed=0, **kwargs)
    env.reset()
    if after_reset is not None:
        after_reset(env)
    env.set_experiment_identity('controller-a','test-v1',{})
    while not (env.terminated or env.truncated):
        env.step([[0.]*space.shape[0] for space in env.flat_action_space])
    manifest=json.loads(json.dumps(experiment_manifest(env)))
    env.close()
    return manifest


@pytest.mark.parametrize('dataset, common, changed, mismatch', [
    ('citylearn_challenge_2022_phase_1',{},{},None),
    ('citylearn_challenge_2022_phase_1',{'seconds_per_time_step':3600},{'seconds_per_time_step':3600.},None),
    ('citylearn_challenge_2022_phase_1',{},{'simulate_power_outage':True},'members'),
    ('citylearn_challenge_2022_phase_1',{},{'solar_generation':False},'equipment_sha256'),
    ('citylearn_challenge_2022_phase_1',{},{'inactive_observations':['carbon_intensity']},'observation'),
    ('baeda_3dem',{},{'buildings':[0,1]},'members'),
    ('baeda_3dem',{},{'buildings':[3,2,1,0]},None),
    ('citylearn_challenge_2020_climate_zone_1',{'episode_time_steps':[[0,3]]},{'simulation_end_time_step':1000},
     'equipment_sha256'),
    # The first rows contain no EV on its way to a charger, so the charger table has fewer features.
    ('pt_rec_4',{'episode_time_steps':[[0,3]],'interface':'entity'},{'simulation_end_time_step':3},'observation'),
    ('citylearn_challenge_2022_phase_1',{},{'episode_time_steps':[[0,3]]},None),
    ('citylearn_challenge_2022_phase_1',{'episode_time_steps':[[0,3]]},{'episode_split_boundary':'disjoint'},
     'episode_split'),
    ('citylearn_challenge_2022_phase_1',{'episode_split_boundary':'disjoint'},{'episode_time_steps':[[0,3]]},
     'episode_split'),
    ('citylearn_challenge_2022_phase_1',{'episode_split_boundary':'disjoint','episode_time_steps':[[0,3]]},
     {'episode_time_steps':[[0,3],[4,7]]},'episode_split'),
    # The same episodes, but only a number of steps counts the departures in the row between two episodes.
    ('citylearn_challenge_2022_phase_1',{'episode_split_boundary':'disjoint'},
     {'episode_time_steps':[[0,3],[4,7]]},'episode_split'),
    ('citylearn_challenge_2022_phase_1',{'episode_split_boundary':'disjoint'},
     {'simulation_end_time_step':7},None),
    ('citylearn_challenge_2022_phase_1',{'episode_split_boundary':'disjoint','episode_time_steps':[[0,3],[4,7]]},
     {'random_episode_split':True},'episode_split'),
    ('citylearn_challenge_2022_phase_1',{'episode_split_boundary':'disjoint','episode_time_steps':[[0,3],[4,7]]},
     {'rolling_episode_split':True},'episode_split'),
    ('citylearn_challenge_2022_phase_1',{'ev_soc_carryover':True},{'episode_time_steps':[[0,3]]},'episode_split'),
],ids=['same','equal-numbers','outage','no-solar','observations','fewer-buildings','other-order','autosized',
       'entity-features','shared-list','disjoint','disjoint-list','disjoint-longer-list','disjoint-same-list',
       'disjoint-fewer-rows','disjoint-random','disjoint-rolling','carryover-list'])
def test_constructor_arguments_that_change_the_simulation_do_not_pair(dataset, common, changed, mismatch):
    path=_dataset_schema(dataset)
    report=compare_manifests(_constructed_run_manifest(path,**common),
                             _constructed_run_manifest(path,**{**common,**changed}))
    assert report['status']==('paired' if mismatch is None else 'incompatible'),report
    assert mismatch is None or mismatch in report['mismatches']


def test_an_episode_that_continues_the_ev_soc_of_the_previous_one_pairs_only_with_such_an_episode():
    def run_next_episode(env):
        while not env.terminated:
            env.step([[0.]*space.shape[0] for space in env.action_space])
        env.reset()

    path = _dataset_schema('citylearn_challenge_2022_phase_1')
    # The second episode starts at row 3. It continues an episode that ends there.
    continued, also_continued, separate = (
        _constructed_run_manifest(
            path, after_reset=run_next_episode, ev_soc_carryover=True, episode_time_steps=[first, [3, 6]],
        )
        for first in ([0, 3], [1, 3], [0, 2])
    )
    assert compare_manifests(continued, also_continued)['status'] == 'paired'
    assert compare_manifests(continued, separate)['mismatches'] == ['episode_split']


def test_a_changed_device_of_a_member_that_joins_later_does_not_pair():
    # Building_18, the last of 18 buildings, joins at time step 1000.
    path = _dataset_schema('citylearn_three_phase_dynamic_topology_demo')
    manifests = [
        _constructed_run_manifest(path, simulation_start_time_step=998, solar_generation=[True]*17 + [has_pv])
        for has_pv in (True, False)
    ]
    assert compare_manifests(*manifests)['mismatches'] == ['equipment_sha256']


def test_a_relocated_run_with_a_pv_that_is_sized_from_a_weather_file_pairs(tmp_path, monkeypatch):
    pytest.importorskip('PySAM')
    pytest.importorskip('torch')
    source = _dataset_schema('ca_alameda_county_neighborhood')
    schema = json.loads(source.read_text(encoding='utf-8'))
    name, building = next(iter(schema['buildings'].items()))
    schema['buildings'] = {name: building}
    sizing = building['pv']['autosize_attributes']
    # Without a roof area, the size of the PV has no limit, which its metadata record as infinity.
    del sizing['roof_area']
    files = [building['energy_simulation'], building['weather'], sizing['epw_filepath'],
             building['dynamics']['attributes']['filename']]
    source_folder = source.parent
    monkeypatch.chdir(tmp_path)

    for folder in ('first', 'second'):
        Path(folder).mkdir()
        (Path(folder)/'schema.json').write_text(json.dumps(schema), encoding='utf-8')
        for file in files:
            shutil.copy(source_folder/file, folder)

    manifest = _constructed_run_manifest(tmp_path/'first'/'schema.json')
    absolute_weather = {**building, 'weather': str(tmp_path/'second'/building['weather'])}
    epw = str(tmp_path/'second'/sizing['epw_filepath'])
    # Windows ignores the case of a path and accepts both separators.
    epw_spellings = [epw, epw.replace(os.sep, '/').upper()] if os.name == 'nt' else [epw]
    absolute_epw = [
        {**building, 'pv': {**building['pv'], 'autosize_attributes': {**sizing, 'epw_filepath': spelling}}}
        for spelling in epw_spellings
    ]

    for source, arguments in (
        (Path('second')/'schema.json', {}),
        ({**schema, 'root_directory': 'second'}, {}),
        ({**schema, 'buildings': {name: absolute_weather}}, {'root_directory': tmp_path/'second'}),
        *(({**schema, 'buildings': {name: changed}, 'root_directory': 'second'}, {}) for changed in absolute_epw),
        (tmp_path/'first'/'schema.json', {'root_directory': 'second'}),
    ):
        # The working directory changes after loading.
        report = compare_manifests(manifest, _constructed_run_manifest(
            source, after_reset=lambda env: monkeypatch.chdir(source_folder), **arguments))
        monkeypatch.chdir(tmp_path)
        assert report['status'] == 'paired', report


def test_the_data_of_building_objects_are_missing_evidence():
    path = _dataset_schema('citylearn_challenge_2022_phase_1')
    buildings = CityLearnEnv(path, episode_time_steps=4, random_seed=0).buildings
    buildings[0].energy_simulation.non_shiftable_load = 2*np.array(buildings[0].energy_simulation.non_shiftable_load)
    report = compare_manifests(_constructed_run_manifest(path), _constructed_run_manifest(path, buildings=buildings))
    assert (report['status'], report['missing_evidence']) == ('unknown', ['members'])


def test_a_device_that_records_an_object_is_missing_evidence(monkeypatch):
    path = _dataset_schema('citylearn_challenge_2022_phase_1')
    get_metadata = Battery.get_metadata

    class Curve:
        def __eq__(self, other):
            return isinstance(other, Curve)

    def evaluate(env):
        # The reference is built from the same class, so its devices are equal.
        env.step([[0.]*space.shape[0] for space in env.action_space])
        assert not env.evaluate_v2().empty

    monkeypatch.setattr(Battery, 'get_metadata', lambda self: {**get_metadata(self), 'curve': Curve()})
    report = compare_manifests(*(_constructed_run_manifest(path, after_reset=evaluate) for _ in range(2)))
    assert (report['status'], report['missing_evidence']) == ('unknown', ['equipment_sha256'])


@pytest.mark.parametrize('numbers, status', [
    (([0, 1], [-0.0, 1.0]), 'paired'),
    ((0.25, 0.5), 'incompatible'),
    # A float cannot represent the second number of these pairs.
    ((2**53, 2**53 + 1), 'incompatible'),
    ((2**1024, 2**1024 + 1), 'incompatible'),
], ids=['equal', 'fractions', 'large', 'larger-than-a-float'])
def test_numbers_that_a_device_records_are_compared_exactly(monkeypatch, numbers, status):
    path = _dataset_schema('citylearn_challenge_2022_phase_1')
    get_metadata = Battery.get_metadata
    manifests = []

    for number in numbers:
        metadata = {'user_parameter': number}
        monkeypatch.setattr(Battery, 'get_metadata', lambda self: {**get_metadata(self), **metadata})
        manifests.append(_constructed_run_manifest(path))

    assert compare_manifests(*manifests)['status'] == status


@pytest.mark.parametrize('dataset', [
    'citylearn_challenge_2022_phase_1', 'citylearn_three_phase_dynamic_topology_demo',
])
def test_a_run_of_an_environment_that_an_earlier_release_saved_is_missing_evidence(dataset):
    def evaluate(env):
        remove_records_of_later_releases(env)
        env.step([[0.]*space.shape[0] for space in env.flat_action_space])
        assert not env.evaluate_v2().empty

    path = _dataset_schema(dataset)
    saved, new = (_constructed_run_manifest(path, after_reset=after_reset) for after_reset in (evaluate, None))
    for other in (saved, new):
        report = compare_manifests(saved, other)
        assert report['status'] == 'unknown', report
        assert report['missing_evidence'] == ['active_observations', 'equipment_sha256', 'members']


@pytest.mark.parametrize('sides', [(0,), (1,), (0, 1)])
def test_manifests_that_lack_the_new_records_are_unknown(sides):
    manifest = _constructed_run_manifest(_dataset_schema('citylearn_challenge_2022_phase_1'))
    manifests = [manifest, deepcopy(manifest)]

    for side in sides:
        context = manifests[side]['comparison_context']
        del context['members'], context['equipment_sha256'], context['episode_split']
        del context['observation']['active_observations']

    report = compare_manifests(*manifests)
    assert report['status'] == 'unknown'
    assert report['missing_evidence'] == ['active_observations', 'episode_split', 'equipment_sha256', 'members']
    manifests[0]['comparison_context']['observation']['interface'] = 'entity'
    assert compare_manifests(*manifests)['mismatches'] == ['observation']


def test_a_controller_that_reads_fewer_observations_after_reset_still_pairs():
    def read_no_carbon_intensity(env):
        for building in env.buildings:
            building.observation_metadata={**building.observation_metadata,'carbon_intensity':False}

    path=_dataset_schema('citylearn_challenge_2022_phase_1')
    report=compare_manifests(_constructed_run_manifest(path),
                             _constructed_run_manifest(path,after_reset=read_no_carbon_intensity))
    assert report['status']=='paired',report


def test_schema_hash_depends_on_content_not_on_dataset_folder(tmp_path):
    import hashlib, shutil
    path=_schema_with_deferrable_appliance(tmp_path/'source')
    # A dataset folder as shipped: the schema finds its data next to itself.
    data=json.loads(path.read_text());data['root_directory']=None;path.write_text(json.dumps(data))
    copies=[]
    for name in ('first','second/nested'):
        target=tmp_path/name/'dataset'
        shutil.copytree(path.parent,target)
        copies.append(json.loads(export_run(target/'schema.json',tmp_path/'out'/name).with_suffix('.manifest.json').read_text()))
    a,b=copies
    assert a['effective_schema']['root_directory']!=b['effective_schema']['root_directory']
    assert a['schema_sha256']==b['schema_sha256']
    assert a['schema_file']==b['schema_file']=='schema.json'
    assert a['schema_file_sha256']==b['schema_file_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    assert a['data_files_sha256']==b['data_files_sha256']
    from citylearn.internal.experiment import schema_sha256
    schema=a['effective_schema']
    moved=deepcopy(schema);moved['root_directory']='/elsewhere'
    assert schema_sha256(moved,'/elsewhere')==a['schema_sha256']
    changed=deepcopy(schema);changed['seconds_per_time_step']=float(changed['seconds_per_time_step'])*2
    assert schema_sha256(changed,schema['root_directory'])!=a['schema_sha256']
    changed=deepcopy(schema);name=next(iter(changed['buildings']));changed['buildings'][name]['include']=False
    assert schema_sha256(changed,schema['root_directory'])!=a['schema_sha256']
    # Absolute paths inside the dataset folder count as their relative path.
    absolute=deepcopy(schema);building=absolute['buildings'][name]
    building['energy_simulation']=str(Path(schema['root_directory'])/building['energy_simulation'])
    assert schema_sha256(absolute,schema['root_directory'])==a['schema_sha256']


def test_market_difference_requires_explicit_sharing_comparison(tmp_path):
    path=_schema_with_deferrable_appliance(tmp_path)
    p=export_run(path,tmp_path/'a')
    a=json.loads(p.with_suffix('.manifest.json').read_text());b=deepcopy(a)
    b['comparison_context']['market']['local_trading_enabled']=False
    assert compare_manifests(a,b)['status']=='incompatible'
    assert compare_manifests(a,b,mode='sharing')['status']=='paired'
    b['comparison_context']['market']['grid_export_price']=.1
    assert compare_manifests(a,b,mode='sharing')['status']=='incompatible'
    b=deepcopy(a);b['controller_identity']['implementation']='other'
    b['comparison_context']['market']['local_trading_enabled']=False
    assert 'controller_identity' in compare_manifests(a,b,mode='sharing')['mismatches']


def test_missing_evidence_is_unknown_not_identical(tmp_path):
    assert compare_manifests({}, {})['status']=='unknown'
    path=_schema_with_deferrable_appliance(tmp_path)
    p=export_run(path,tmp_path/'a');m=json.loads(p.with_suffix('.manifest.json').read_text())
    other=deepcopy(m);other['controller_identity']=None
    assert compare_manifests(m,other)['status']=='unknown'
    other=deepcopy(m);other['unresolved_file_references']=['missing.csv']
    assert compare_manifests(m,other)['status']=='unknown'


def test_native_reference_preserves_resolved_service_tolerance(tmp_path):
    path=_schema_with_deferrable_appliance(tmp_path)
    env=CityLearnEnv(str(path),episode_time_steps=4,random_seed=0,
                     ev_departure_within_tolerance=.03,ev_departure_service_tolerance=.12,
                     export_kpis_on_episode_end=False)
    try:
        env.reset()
        for _ in range(2):env.step(_zero_flat_actions(env))
        ref=env.run_business_as_usual_baseline().env
        assert ref.ev_departure_within_tolerance==.03
        assert ref.ev_departure_service_tolerance==.12
        manifest=experiment_manifest(env)
        assert manifest['business_as_usual_reference']['evaluated']
        assert manifest['comparison_context']['initial_inventory']!=manifest['final_inventory']
    finally:env.close()


def test_repeated_episodes_pair_away_vehicle_stochastic_trajectory(tmp_path):
    path=_schema_with_deferrable_appliance(tmp_path)
    # Isolate the away-vehicle stream: no controller can charge this fleet member.
    import pandas as pd
    schema=json.loads(path.read_text())
    chargers=schema['buildings']['Building_1']['chargers']
    file=next(iter(chargers.values()))['charger_simulation']
    frame=pd.read_csv(path.parent/file)
    frame['electric_vehicle_charger_state']=0
    frame['electric_vehicle_id']=''
    frame.to_csv(path.parent/file,index=False)
    env=CityLearnEnv(str(path),episode_time_steps=4,random_seed=5,export_kpis_on_episode_end=False)
    try:
        for _ in range(3):env.reset()
        initial=deepcopy(env._comparison_initial_inventory)
        while not env.terminated:env.step(_zero_flat_actions(env))
        ref=env.run_business_as_usual_baseline().env
        assert ev_drift_seed(ref)==ev_drift_seed(env)
        for a,b in zip(env.electric_vehicles,ref.electric_vehicles):
            np.testing.assert_allclose(a.battery.soc,b.battery.soc,atol=1e-7)
        final=experiment_manifest(env)['final_inventory']
        fleet=[r for r in final if r['kind']=='fleet_ev_including_away']
        assert fleet[0]['energy_kwh']>0
        assert fleet[0]['energy_kwh']==pytest.approx(float(env.electric_vehicles[0].battery.energy_init))
        assert env._comparison_initial_inventory==initial
    finally:env.close()


def test_native_controller_export_records_actual_identity(tmp_path):
    from citylearn.agents.baseline import BusinessAsUsualAgent
    path=_schema_with_deferrable_appliance(tmp_path)
    env=CityLearnEnv(str(path),episode_time_steps=4,render_directory=tmp_path/'exports',export_kpis_on_episode_end=False)
    try:
        env.reset();agent=BusinessAsUsualAgent(env,storage_min_soc=.25)
        while not env.terminated:env.step(agent.predict([]))
        env.export_final_kpis(model=agent,filepath='native.csv')
        manifest=json.loads((Path(env.new_folder_path)/'native.manifest.json').read_text())
        identity=manifest['controller_identity']
        assert identity['implementation']=='citylearn.agents.baseline.BusinessAsUsualAgent'
        assert identity['parameters']['storage_min_soc']==.25
        assert identity['observation_access']=='entity_observations'
        assert identity['parameters']['definition_version']=='immediate-full-charge-v4'
    finally:env.close()


def test_cli_rejects_legacy_exports_without_pairing_evidence(tmp_path):
    import subprocess,sys
    import citylearn.internal.comparison as module
    for name in ('left','right'):
        (tmp_path/(name+'.csv')).write_text('KPI,District\ndistrict_cost_total_control_eur,1\n')
    script=Path(module.__file__).resolve().parents[2]/'scripts/audit/compare_experiments.py'
    result=subprocess.run([sys.executable,'-I',str(script),'--left',str(tmp_path/'left.csv'),
        '--right',str(tmp_path/'right.csv'),'--output',str(tmp_path/'comparison.json')],capture_output=True,text=True)
    assert result.returncode==2,result.stderr
    report=json.loads((tmp_path/'comparison.json').read_text())
    assert report['status']=='unknown' and report['permitted_claim'] is None
    assert report['kpis'][0]['delta_right_minus_left']==0


def test_equity_cli_accepts_v2_wide_and_does_not_claim_legacy_pairing(tmp_path):
    import subprocess,sys
    import citylearn.internal.comparison as module
    for name in ('left','right'):
        (tmp_path/(name+'.csv')).write_text('KPI,District\ndistrict_equity_distribution_gini_benefit_ratio,0.2\n')
    script=Path(module.__file__).resolve().parents[2]/'scripts/manual/compare_equity_runs.py'
    out=tmp_path/'equity.csv'
    result=subprocess.run([sys.executable,'-I',str(script),'--run-a',str(tmp_path/'left.csv'),
        '--run-b',str(tmp_path/'right.csv'),'--output',str(out)],capture_output=True,text=True)
    assert result.returncode==2,result.stderr
    assert 'improved' not in out.read_text()
    assert 'unknown' in out.read_text()
    assert json.loads(out.with_suffix('.comparison.json').read_text())['permitted_claim'] is None
