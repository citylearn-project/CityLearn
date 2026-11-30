"""Explicit agent input contracts; audit metadata stays available to the researcher."""

import numpy as np

DEFINITION_VERSION = 'agent-observation-contract-v1'
_SAFE_META_KEYS = (
    'time_step', 'endogenous_time_step', 'seconds_per_time_step',
    'spec_version', 'temporal_semantics', 'topology_version',
)
# Direct alternate representations of the same measurement. This is not a model
# of inference through independent sensors or the system's physical equations.
_BUILDING_LOAD_ALIASES = {('building', f) for f in ('non_shiftable_load', 'load_power_kw', 'load_energy_kwh_step')}
_PV_GENERATION_ALIASES = (
    {('building', f) for f in ('solar_generation', 'pv_power_kw', 'pv_energy_kwh_step')}
    | {('pv', f) for f in ('generation_power_kw', 'generation_energy_kwh_step', 'generation_capacity_factor_ratio')}
)
_STORAGE_SOC_ALIASES = (
    {('storage', f) for f in (
        'soc', 'electrical_storage_soc_ratio', 'energy_to_full_kwh', 'energy_available_kwh',
        'usable_soc_ratio', 'charge_headroom_ratio', 'discharge_available_ratio',
    )}
    | {('building', f) for f in ('electrical_storage_soc', 'electrical_storage_soc_ratio')}
)
_BESS_POWER_ALIASES = (
    {('storage', f) for f in ('electricity_consumption_kwh', 'last_applied_power_kw')}
    | {('building', f) for f in ('electrical_storage_electricity_consumption', 'bess_power_kw', 'bess_energy_kwh_step')}
)
_EV_SOC_ALIASES = (
    {('ev', f) for f in ('soc', 'soc_ratio', 'energy_to_full_kwh', 'energy_available_kwh')}
    | {('charger', f) for f in (
        'connected_ev_soc', 'connected_ev_energy_to_full_kwh', 'connected_ev_energy_available_kwh',
        'energy_to_required_soc_kwh', 'required_average_power_kw', 'avg_power_to_departure_kw',
        'departure_energy_margin_kwh',
    )}
)
_CHARGER_APPLIED_POWER_ALIASES = {('charger', f) for f in ('applied_power_kw', 'applied_energy_kwh_step', 'last_applied_power_kw')}
_CHARGER_COMMANDED_POWER_ALIASES = {('charger', f) for f in ('last_charged_kwh', 'commanded_power_kw')}
_BUILDING_EV_POWER_ALIASES = {('building', 'ev_charging_power_kw'), ('building', 'ev_charging_energy_kwh_step')}
_BUILDING_NET_ALIASES = {
    ('building', f) for f in (
        'net_electricity_consumption', 'net_power_kw', 'net_energy_kwh_step',
        'net_energy_prev_1_kwh_step', 'charging_total_service_power_kw',
    )
}
_BUILDING_IMPORT_ALIASES = {('building', f) for f in ('import_power_kw', 'import_energy_kwh_step', 'import_energy_prev_1_kwh_step')}
_BUILDING_EXPORT_ALIASES = {('building', f) for f in ('export_power_kw', 'export_energy_kwh_step', 'export_energy_prev_1_kwh_step')}
_PV_SURPLUS_ALIASES = {('building', 'pv_surplus_power_kw'), ('building', 'pv_surplus_energy_kwh_step')}
_DISTRICT_NET_ALIASES = {
    ('district', f) for f in ('community_net_power_kw', 'community_net_energy_kwh_step', 'community_net_prev_1_kwh_step')
}
_DISTRICT_IMPORT_ALIASES = {('district', 'community_import_power_kw'), ('district', 'community_import_energy_kwh_step')}
_DISTRICT_EXPORT_ALIASES = {('district', 'community_export_power_kw'), ('district', 'community_export_energy_kwh_step')}
_DISTRICT_PV_ALIASES = {('district', 'community_pv_power_kw'), ('district', 'community_pv_energy_kwh_step')}
_DISTRICT_BESS_ALIASES = {('district', 'community_bess_power_kw'), ('district', 'community_bess_energy_kwh_step')}
_DISTRICT_EV_ALIASES = {('district', 'community_ev_power_kw'), ('district', 'community_ev_energy_kwh_step')}
_BUILDING_FLEX_CHARGE_ALIASES = {('building', 'flexible_charge_power_capacity_kw'), ('building', 'flexible_charge_energy_capacity_kwh_step')}
_BUILDING_FLEX_DISCHARGE_ALIASES = {('building', 'flexible_discharge_power_capacity_kw'), ('building', 'flexible_discharge_energy_capacity_kwh_step')}
_DISTRICT_FLEX_CHARGE_ALIASES = {('district', 'community_flexible_charge_power_capacity_kw'), ('district', 'community_flexible_charge_energy_capacity_kwh_step')}
_DISTRICT_FLEX_DISCHARGE_ALIASES = {('district', 'community_flexible_discharge_power_capacity_kw'), ('district', 'community_flexible_discharge_energy_capacity_kwh_step')}
_STORAGE_AVAIL_CHARGE_ALIASES = {
    ('storage', f) for f in ('available_charge_power_kw', 'available_charge_action_normalized', 'available_charge_energy_kwh_step')
}
_STORAGE_AVAIL_DISCHARGE_ALIASES = {
    ('storage', f) for f in ('available_discharge_power_kw', 'available_discharge_action_normalized', 'available_discharge_energy_kwh_step')
}
_CHARGER_AVAIL_CHARGE_ALIASES = {('charger', 'available_charge_power_kw'), ('charger', 'available_charge_action_normalized')}
_CHARGER_AVAIL_DISCHARGE_ALIASES = {('charger', 'available_discharge_power_kw'), ('charger', 'available_discharge_action_normalized')}

ALIASES = (
    _BUILDING_LOAD_ALIASES,
    _PV_GENERATION_ALIASES,
    _PV_SURPLUS_ALIASES,
    _STORAGE_SOC_ALIASES,
    _BESS_POWER_ALIASES,
    _EV_SOC_ALIASES,
    _CHARGER_APPLIED_POWER_ALIASES,
    _CHARGER_COMMANDED_POWER_ALIASES,
    _BUILDING_EV_POWER_ALIASES,
    _BUILDING_NET_ALIASES,
    _BUILDING_IMPORT_ALIASES,
    _BUILDING_EXPORT_ALIASES,
    {('building', 'charging_building_headroom_kw'), ('building', 'building_import_headroom_kw')},
    {('building', 'charging_building_export_headroom_kw'), ('building', 'building_export_headroom_kw')},
    _DISTRICT_NET_ALIASES,
    _DISTRICT_IMPORT_ALIASES,
    _DISTRICT_EXPORT_ALIASES,
    _DISTRICT_PV_ALIASES,
    _DISTRICT_BESS_ALIASES,
    _DISTRICT_EV_ALIASES,
    _BUILDING_FLEX_CHARGE_ALIASES,
    _BUILDING_FLEX_DISCHARGE_ALIASES,
    _DISTRICT_FLEX_CHARGE_ALIASES,
    _DISTRICT_FLEX_DISCHARGE_ALIASES,
    _STORAGE_AVAIL_CHARGE_ALIASES,
    _STORAGE_AVAIL_DISCHARGE_ALIASES,
    _CHARGER_AVAIL_CHARGE_ALIASES,
    _CHARGER_AVAIL_DISCHARGE_ALIASES,
    {('district', 'hour_sin'), ('district', 'seconds_of_day_sin'), ('building', 'hour_sin'), ('building', 'seconds_of_day_sin')},
    {('district', 'hour_cos'), ('district', 'seconds_of_day_cos'), ('building', 'hour_cos'), ('building', 'seconds_of_day_cos')},
    {('district', 'day_type_sin'), ('building', 'day_type_sin')},
    {('district', 'day_type_cos'), ('building', 'day_type_cos')},
    {('district', 'month_sin'), ('building', 'month_sin')},
    {('district', 'month_cos'), ('building', 'month_cos')},
    {('district', 'is_weekend'), ('building', 'is_weekend')},
)

_BUILDING_FLEX_ALL = (
    _BUILDING_FLEX_CHARGE_ALIASES
    | _BUILDING_FLEX_DISCHARGE_ALIASES
    | {('building', 'flexible_energy_to_full_kwh'), ('building', 'flexible_energy_available_kwh')}
)
_DISTRICT_FLEX_ALL = (
    _DISTRICT_FLEX_CHARGE_ALIASES
    | _DISTRICT_FLEX_DISCHARGE_ALIASES
    | {('district', 'community_flexible_energy_to_full_kwh'), ('district', 'community_flexible_energy_available_kwh')}
)
_EXISTING_PRICE_FORECASTS = {
    (table, f'electricity_pricing_predicted_{h}')
    for table in ('district', 'building') for h in (1, 2, 3)
}
_DERIVED_PRICE_FORECASTS = {
    ('district', f'forecast_price_next_{label}')
    for label in ('15m', '1h', '3h', '6h', '24h')
}

# Derived channels that compute directly from a source measurement and therefore
# cannot remain uncorrupted when the source measurement is faulted under hidden_faults.
DERIVED_CHANNELS = (
    (
        _STORAGE_SOC_ALIASES,
        _STORAGE_AVAIL_CHARGE_ALIASES
        | _STORAGE_AVAIL_DISCHARGE_ALIASES
        | {('storage', 'can_charge'), ('storage', 'can_discharge')}
        | _BUILDING_FLEX_ALL
        | _DISTRICT_FLEX_ALL,
    ),
    (
        _EV_SOC_ALIASES,
        _CHARGER_AVAIL_CHARGE_ALIASES
        | _CHARGER_AVAIL_DISCHARGE_ALIASES
        | {('charger', f) for f in (
            'can_charge', 'can_discharge', 'max_deliverable_energy_until_departure_kwh',
            'departure_feasibility_ratio', 'min_required_action_normalized',
            'charging_slack_kw', 'charging_priority_ratio',
        )}
        | _BUILDING_FLEX_ALL
        | _DISTRICT_FLEX_ALL,
    ),
    (_BUILDING_LOAD_ALIASES | _PV_GENERATION_ALIASES, _PV_SURPLUS_ALIASES),
    (
        _BUILDING_NET_ALIASES,
        {('building', 'net_energy_prev_3_mean_kwh_step'), ('district', 'community_net_prev_3_mean_kwh_step')}
        | _BUILDING_IMPORT_ALIASES
        | _BUILDING_EXPORT_ALIASES
        | _DISTRICT_NET_ALIASES
        | _DISTRICT_IMPORT_ALIASES
        | _DISTRICT_EXPORT_ALIASES,
    ),
    (
        _DISTRICT_NET_ALIASES,
        _DISTRICT_IMPORT_ALIASES
        | _DISTRICT_EXPORT_ALIASES
        | {('district', 'community_net_prev_3_mean_kwh_step')},
    ),
    (_PV_GENERATION_ALIASES, _DISTRICT_PV_ALIASES),
    (_BESS_POWER_ALIASES, _DISTRICT_BESS_ALIASES),
    (_CHARGER_APPLIED_POWER_ALIASES, _BUILDING_EV_POWER_ALIASES),
    (_CHARGER_APPLIED_POWER_ALIASES | _BUILDING_EV_POWER_ALIASES, _DISTRICT_EV_ALIASES),
    (
        {('district', 'hour'), ('building', 'hour')},
        {('district', f) for f in ('hour_sin', 'hour_cos', 'seconds_of_day_sin', 'seconds_of_day_cos')}
        | {('building', f) for f in ('hour_sin', 'hour_cos', 'seconds_of_day_sin', 'seconds_of_day_cos')},
    ),
    (
        {('district', 'day_type'), ('building', 'day_type')},
        {('district', f) for f in ('day_type_sin', 'day_type_cos', 'is_weekend')}
        | {('building', f) for f in ('day_type_sin', 'day_type_cos', 'is_weekend')},
    ),
    (
        {('district', 'month'), ('building', 'month')},
        {('district', f) for f in ('month_sin', 'month_cos')}
        | {('building', f) for f in ('month_sin', 'month_cos')},
    ),
    (_EXISTING_PRICE_FORECASTS, _DERIVED_PRICE_FORECASTS),
    (_DERIVED_PRICE_FORECASTS, _EXISTING_PRICE_FORECASTS),
)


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
        for sources, derived in DERIVED_CHANNELS:
            source_targets = {pair for pair in sources if pair[0] == event.target_type
                              and (telemetry or service._observation_feature_allowed(event, pair[1]))}
            if source_targets:
                derived_targets = {pair for pair in derived if pair[0] == event.target_type
                                   and (telemetry or service._observation_feature_allowed(event, pair[1]))}
                for pair in selected:
                    if pair in derived and pair not in derived_targets:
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
    _mask_hidden_edges(service, payload)
    # Build a safe metadata allowlist, rather than chasing future diagnostic keys.
    meta = payload.get('meta', {})
    payload['meta'] = {k: meta[k] for k in _SAFE_META_KEYS if k in meta}
    payload['meta']['agent_observation_contract'] = {'definition_version': DEFINITION_VERSION, 'mode': 'hidden_faults'}
    return payload


def _mask_hidden_edges(service, payload):
    """Mask dynamic charger-to-EV edges when connection telemetry is unavailable or faulted under hidden_faults."""
    edges = payload.get('edges')
    if not isinstance(edges, dict):
        return
    if not getattr(service, 'enabled', False):
        return
    step = service._global_time_step()
    active = service._active_observation_events(step)
    specs = service.env.entity_specs.get('tables', {})
    for event in active:
        if event.module == 'asset' and event.target_feature in service.TELEMETRY_FEATURES:
            ids = list(specs.get(event.target_type, {}).get('ids', []))
            rows = service._matching_entity_rows(event, event.target_type, ids)
            if rows:
                service._mask_entity_edges_for_unavailable_asset(payload, event.target_type, rows)
        elif event.module == 'observation' and event.target_type == 'charger':
            ids = list(specs.get('charger', {}).get('ids', []))
            rows = service._matching_entity_rows(event, 'charger', ids)
            if not rows:
                continue
            if service._observation_feature_allowed(event, 'connected_state'):
                _clear_edge_rows(edges, 'charger_to_ev_connected', 'charger_to_ev_connected_mask', rows)
            if service._observation_feature_allowed(event, 'incoming_state'):
                _clear_edge_rows(edges, 'charger_to_ev_incoming', 'charger_to_ev_incoming_mask', rows)


def _clear_edge_rows(edges, pair_key, mask_key, rows):
    pairs = edges.get(pair_key)
    mask = edges.get(mask_key)
    if isinstance(pairs, np.ndarray) and pairs.ndim == 2:
        for row in rows:
            if 0 <= row < pairs.shape[0]:
                pairs[row, :] = -1
    if isinstance(mask, np.ndarray) and mask.ndim == 1:
        for row in rows:
            if 0 <= row < mask.shape[0]:
                mask[row] = 0.0
