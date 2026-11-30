"""Explicit agent input contracts; audit metadata stays available to the researcher."""

import numpy as np

DEFINITION_VERSION = 'agent-observation-contract-v1'
_SAFE_META_KEYS = (
    'time_step', 'endogenous_time_step', 'seconds_per_time_step',
    'spec_version', 'temporal_semantics', 'topology_version',
)
# Direct alternate representations of the same measurement. This is not a model
# of inference through independent sensors or the system's physical equations.
ALIASES = (
    {('building', f) for f in ('non_shiftable_load', 'load_power_kw', 'load_energy_kwh_step')},
    {('building', f) for f in ('solar_generation', 'pv_power_kw', 'pv_energy_kwh_step')}
    | {('pv', f) for f in ('generation_power_kw', 'generation_energy_kwh_step', 'generation_capacity_factor_ratio')},
    {('storage', f) for f in ('soc', 'soc_ratio', 'electrical_storage_soc_ratio', 'energy_to_full_kwh', 'energy_available_kwh', 'usable_soc_ratio', 'charge_headroom_ratio', 'discharge_available_ratio')}
    | {('building', f) for f in ('electrical_storage_soc', 'electrical_storage_soc_ratio')},
    {('ev', f) for f in ('soc', 'soc_ratio', 'energy_to_full_kwh', 'energy_available_kwh')}
    | {('charger', f) for f in ('connected_ev_soc', 'connected_ev_energy_to_full_kwh', 'connected_ev_energy_available_kwh', 'energy_to_required_soc_kwh', 'required_average_power_kw', 'avg_power_to_departure_kw', 'departure_energy_margin_kwh')},
) + tuple({(table, direction+'_power_kw'), (table, direction+'_energy_kwh_step')}
          for table in ('building', 'district') for direction in ('net', 'import', 'export'))


def _features_signature(features):
    if not isinstance(features, dict) or not features:
        return None
    items = []
    for table, names in features.items():
        if not isinstance(table, str) or not isinstance(names, list) or any(not isinstance(n, str) for n in names):
            return None
        items.append((table, tuple(names)))
    return tuple(items)


def _cache_signature(service, config):
    mode = config.get('mode', 'known_faults')
    if mode != 'hidden_faults':
        return None
    env = service.env
    if getattr(env, 'interface', None) != 'entity':
        return None
    features_sig = _features_signature(config.get('features', {}))
    if features_sig is None:
        return None
    specs = env.entity_specs['tables']
    tables_sig = tuple((table, tuple(spec['features'])) for table, spec in specs.items())
    tracker = getattr(env, 'episode_tracker', None)
    episode_window = (
        None if tracker is None
        else (tracker.episode_start_time_step, tracker.episode_end_time_step)
    )
    modules_enabled = getattr(service, 'modules_enabled', None) or {}
    modules_sig = tuple(sorted((k, bool(v)) for k, v in modules_enabled.items()))
    events = getattr(service, '_events', None) or ()
    events_sig = tuple(
        (event.module, event.target_type, event.target_feature, event.start_time_step, event.end_time_step)
        for event in events
    )
    return (
        DEFINITION_VERSION,
        mode,
        features_sig,
        getattr(env, 'interface', None),
        getattr(env, 'topology_mode', None),
        int(getattr(env, 'topology_version', 0) or 0),
        tables_sig,
        episode_window,
        bool(getattr(service, 'enabled', False)),
        modules_sig,
        events_sig,
    )


def _build_masked_columns(specs, features):
    masked_columns = {}
    for table, spec in specs.items():
        allowed = set(features.get(table, ()))
        columns = [i for i, name in enumerate(spec['features']) if name not in allowed]
        masked_columns[table] = np.array(columns, dtype=np.intp) if columns else None
    return masked_columns


def configuration(env):
    config = (env.schema.get('robustness') or {}).get('agent_observation_contract') or {}
    mode = config.get('mode', 'known_faults')
    if mode not in ('known_faults', 'hidden_faults'):
        raise ValueError('agent_observation_contract.mode must be known_faults or hidden_faults')
    features = config.get('features', {})
    if mode == 'hidden_faults':
        if env.interface != 'entity':
            raise ValueError('hidden_faults currently requires the entity interface')
        if not isinstance(features, dict) or not features:
            raise ValueError('hidden_faults requires an explicit nonempty features allowlist')
        for names in features.values():
            if not isinstance(names, list) or any(not isinstance(n, str) for n in names):
                raise ValueError('agent observation features must be lists of feature names')
            if any(n.startswith(('robustness_', 'fault_')) for n in names):
                raise ValueError('hidden_faults cannot expose diagnostic fault features')
        for group in ALIASES:
            selected = [(table, n) for table, names in features.items() for n in names if (table, n) in group]
            if len(selected) > 1:
                raise ValueError('hidden_faults contains equivalent measurement channels: '+str(selected))
    return dict(definition_version=DEFINITION_VERSION, mode=mode, features=features,
                masked_value=-9999.0, unlisted_features='masked' if mode == 'hidden_faults' else 'available',
                fault_labels_visible=mode == 'known_faults')


def validate(service):
    config = (service.env.schema.get('robustness') or {}).get('agent_observation_contract') or {}
    if config.get('mode', 'known_faults') == 'known_faults':
        service._observation_contract_cache = None
        return
    sig = _cache_signature(service, config)
    cache = getattr(service, '_observation_contract_cache', None)
    if sig is not None and cache is not None and cache[0] == sig:
        return
    service._observation_contract_cache = None
    contract = configuration(service.env)
    if contract['mode'] != 'hidden_faults':
        return
    tables = service.env.entity_specs['tables']
    for table, names in contract['features'].items():
        declared = tables
        if (table not in tables or set(names)-set(tables[table]['features'])) and service.env.topology_mode == 'dynamic':
            declared = service._target_validator().env.entity_specs['tables']
        if table not in declared or set(names)-set(declared[table]['features']):
            raise ValueError(f'Unknown agent observation feature in table {table}')
    # An uncorrupted alternate channel cannot replace a targeted measurement.
    selected = [(t, f) for t, names in contract['features'].items() for f in names]
    tracker = service.env.episode_tracker
    for event in service._events:
        if event.end_time_step < tracker.episode_start_time_step or event.start_time_step > tracker.episode_end_time_step:
            continue
        telemetry = event.module == 'asset' and event.target_feature in service.TELEMETRY_FEATURES
        if (event.module not in ('observation', 'forecast') and not telemetry) or not service._module_enabled(event.module):
            continue
        for group in ALIASES:
            targets = {pair for pair in group if pair[0] == event.target_type
                       and (telemetry or service._observation_feature_allowed(event, pair[1]))}
            if targets:
                for pair in selected:
                    if pair in group and pair not in targets:
                        raise ValueError('hidden_faults selects an uncorrupted alternate to '+event.target_feature)
    if sig is not None:
        service._observation_contract_cache = (
            sig,
            _build_masked_columns(tables, contract['features']),
            contract['masked_value'],
        )


def apply(service, payload):
    config = (service.env.schema.get('robustness') or {}).get('agent_observation_contract') or {}
    if config.get('mode', 'known_faults') == 'known_faults':
        return payload
    sig = _cache_signature(service, config)
    cache = getattr(service, '_observation_contract_cache', None)
    if sig is None or cache is None or cache[0] != sig:
        validate(service)
        cache = getattr(service, '_observation_contract_cache', None)
    if sig is not None and cache is not None and cache[0] == sig:
        _, masked_columns, masked_value = cache
    else:
        contract = configuration(service.env)
        if contract['mode'] != 'hidden_faults':
            return payload
        masked_columns = _build_masked_columns(service.env.entity_specs['tables'], contract['features'])
        masked_value = contract['masked_value']
    for table, values in payload['tables'].items():
        if table in masked_columns:
            columns = masked_columns[table]
        else:
            allowed = set((config.get('features') or {}).get(table, ()))
            features = service.env.entity_specs['tables'][table]['features']
            cols = [i for i, name in enumerate(features) if name not in allowed]
            columns = np.array(cols, dtype=np.intp) if cols else None
        if columns is not None:
            values[:, columns] = masked_value
    # Build a safe metadata allowlist, rather than chasing future diagnostic keys.
    meta = payload.get('meta', {})
    payload['meta'] = {k: meta[k] for k in _SAFE_META_KEYS if k in meta}
    payload['meta']['agent_observation_contract'] = {'definition_version': DEFINITION_VERSION, 'mode': 'hidden_faults'}
    return payload
