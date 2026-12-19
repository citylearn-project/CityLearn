# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Portable evidence accompanying KPI exports; no credentials or remote calls."""
import hashlib
import json
import subprocess
from pathlib import Path, PurePath


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def portable_schema(schema, root):
    """Return the effective schema without its location on this machine.

    `root_directory` is dropped and absolute paths inside the dataset folder become relative to it, so the same
    scenario and data in two folders or on two machines give the same `schema_sha256`. The data files themselves
    are covered by `data_files_sha256`.
    """
    root = Path(root).resolve()

    def canonical(value):
        if isinstance(value, PurePath):
            value = str(value)
        if isinstance(value, dict):
            return {key: canonical(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [canonical(item) for item in value]
        if isinstance(value, str) and value and Path(value).is_absolute():
            try:
                return Path(value).resolve().relative_to(root).as_posix()
            except ValueError:
                return value
        return value

    return {key: canonical(value) for key, value in schema.items() if key != 'root_directory'}


def schema_sha256(schema, root):
    payload = json.dumps(portable_schema(schema, root), sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()


def _schema_file(env, root):
    """Return the scenario file the env was built from, relative to the dataset folder, and its SHA-256."""
    source = getattr(env, '_schema_source', None)
    if not source:
        return None, None
    path = Path(source['path'])
    try:
        name = path.relative_to(root).as_posix()
    except ValueError:
        # A scenario outside its data folder: record its location relative to the data folder, or only its
        # name when no relative path exists (another drive on Windows).
        import os
        try:
            name = Path(os.path.relpath(path, root)).as_posix()
        except ValueError:
            name = path.name
    return name, source['sha256']


def experiment_manifest(env):
    from citylearn import __version__
    from citylearn.internal.comparison import context, inventory, native_reference
    from citylearn.agents.baseline import BusinessAsUsualAgent
    schema = env.schema
    root = Path(schema.get('root_directory') or '.').resolve()
    files = {}
    missing = []
    def collect(value):
        if isinstance(value, dict):
            for item in value.values():
                collect(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item)
        elif isinstance(value, str) and Path(value).suffix.lower() in {'.csv', '.parquet', '.json'}:
            path = Path(value)
            path = path if path.is_absolute() else root/path
            if path.is_file():
                files[value] = file_sha256(path)
            else:
                missing.append(value)
    collect(schema)
    repo = Path(__file__).resolve().parents[2]
    revision, dirty = None, None
    try:
        if not (repo/'.git').exists():
            raise OSError('Installed package has no source checkout')
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, stderr=subprocess.DEVNULL,
                                            text=True, timeout=5).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'],
                                            cwd=repo, stderr=subprocess.DEVNULL, text=True, timeout=5).strip())
    except (OSError, subprocess.SubprocessError):
        pass
    schema_file, schema_file_sha256 = _schema_file(env, root)
    snapshot = getattr(env, '_input_snapshot', None)
    from citylearn.internal.temporal import input_changes, runtime_versions
    changed = input_changes(snapshot) if snapshot is not None else {}
    if snapshot is not None:
        files = {name:r['sha256'] for name,r in snapshot.items()}
    metadata = env.get_metadata()
    tracker = env.episode_tracker
    provenance = env._provenance_service
    # With `energy_provenance=False` no ledger exists; record that instead of failing the export.
    provenance_summary = (dict(zip(('buildings', 'district'), provenance.summary()))
                          if provenance.enabled else None)
    source_destinations = provenance.source_destinations() if provenance.enabled else None
    return dict(simulator_version=__version__, git_commit=revision, tracked_worktree_dirty=dirty,
                business_as_usual_definition=BusinessAsUsualAgent.definition(
                    getattr(env, 'business_as_usual_ev_charge_target', 'full'),
                    BusinessAsUsualAgent.hvac_mode_for(env))[1],
                business_as_usual_reference=native_reference(env),
                controller_identity=getattr(env, '_controller_identity', None),
                comparison_context=context(env, files), final_inventory=inventory(env),
                schema_sha256=schema_sha256(schema, root), schema_file=schema_file,
                schema_file_sha256=schema_file_sha256, effective_schema=schema,
                data_files_sha256=files, unresolved_file_references=sorted(set(missing)),
                runtime_versions=runtime_versions(),
                input_file_changes=changed, temporal_reproducibility=metadata['temporal_reproducibility'],
                random_seed=env.random_seed, random_stream_version=env.random_stream_version,
                physics_version=env.physics_version,
                baseline_version=env.baseline_version,
                episode_split_boundary=env.episode_split_boundary,
                ev_soc_carryover=bool(getattr(env, 'ev_soc_carryover', False)),
                time_step_ratio_mode=env.time_step_ratio_mode,
                seconds_per_time_step=env.seconds_per_time_step,
                episode_start_time_step=tracker.episode_start_time_step,
                episode_end_time_step=tracker.episode_end_time_step,
                completed_intervals=env._provenance_service.steps,
                community_market=metadata['community_market'], energy_accounting=metadata['energy_accounting'],
                deferrable_service_audit=metadata['deferrable_service_audit'],
                kpi_family_audit=metadata['kpi_family_audit'],
                demand_response=metadata['demand_response'],
                district_electrical_service=metadata['district_electrical_service'],
                evaluation_window=metadata['evaluation_window'],
                reward=metadata['reward_evidence'],
                energy_provenance=provenance.enabled,
                provenance_summary=provenance_summary,
                source_destinations=source_destinations)
