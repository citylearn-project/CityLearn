# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Explicit agent input contracts; audit metadata stays available to the researcher."""

from collections.abc import Mapping
import numpy as np

DEFINITION_VERSION = 'agent-observation-contract-v1'
MASKED_CONTRACT_VALUE = -9999.0
_SAFE_META_KEYS = (
    'time_step', 'endogenous_time_step', 'seconds_per_time_step',
    'spec_version', 'temporal_semantics', 'topology_version',
)
# Direct alternate representations of the same measurement. This is not a model
# of inference through independent sensors or the system's physical equations.
_BUILDING_LOAD_ALIASES = {('building', f) for f in ('non_shiftable_load', 'load_power_kw')}
_PV_GENERATION_ALIASES = (
    {('building', f) for f in ('solar_generation', 'pv_power_kw')}
    | {('pv', f) for f in ('generation_power_kw', 'generation_capacity_factor_ratio')}
)
_STORAGE_SOC_ALIASES = (
    {('storage', f) for f in (
        'soc', 'energy_to_full_kwh', 'energy_available_kwh',
        'usable_soc_ratio', 'charge_headroom_ratio', 'discharge_available_ratio',
    )}
    | {('building', 'electrical_storage_soc')}
)
_BESS_POWER_ALIASES = (
    {('storage', f) for f in ('electricity_consumption_kwh', 'last_applied_power_kw')}
    | {('building', f) for f in ('electrical_storage_electricity_consumption', 'bess_power_kw')}
)
_EV_SOC_ALIASES = (
    {('ev', f) for f in ('soc', 'energy_to_full_kwh', 'energy_available_kwh')}
    | {('charger', f) for f in (
        'connected_ev_soc', 'energy_to_required_soc_kwh',
        'required_average_power_kw', 'departure_energy_margin_kwh',
    )}
)
_CHARGER_APPLIED_POWER_ALIASES = {('charger', 'applied_power_kw')}
_CHARGER_COMMANDED_POWER_ALIASES = {
    ('charger', 'commanded_power_kw'),
    ('charger', 'last_limited_power_kw'),
    ('charger', 'last_limited_action_normalized'),
}
_STORAGE_LIMITED_POWER_ALIASES = {
    ('storage', 'last_limited_power_kw'),
    ('storage', 'last_limited_action_normalized'),
}
_STORAGE_REQUESTED_POWER_ALIASES = {
    ('storage', 'last_requested_power_kw'),
    ('storage', 'last_requested_action_normalized'),
}
_CHARGER_REQUESTED_POWER_ALIASES = {
    ('charger', 'last_requested_power_kw'),
    ('charger', 'last_requested_action_normalized'),
}
_STORAGE_APPLIED_PREV_15M_ALIASES = {
    ('storage', 'applied_power_mean_prev_15m_kw'),
    ('storage', 'applied_energy_prev_15m_kwh'),
}
_CHARGER_APPLIED_PREV_15M_ALIASES = {
    ('charger', 'applied_power_mean_prev_15m_kw'),
    ('charger', 'applied_energy_prev_15m_kwh'),
}
_EV_BATTERY_CAPACITY_ALIASES = {
    ('ev', 'battery_capacity_kwh'),
    ('charger', 'connected_ev_battery_capacity_kwh'),
}
_EV_SOC_MIN_ALIASES = {
    ('ev', 'soc_min_ratio'),
    ('ev', 'depth_of_discharge_ratio'),
    ('charger', 'connected_ev_soc_min_ratio'),
}
_PRICE_PREDICTED_ALIASES = tuple(
    {('building', f'electricity_pricing_predicted_{h}'), ('district', f'electricity_pricing_predicted_{h}')}
    for h in (1, 2, 3)
)
_BUILDING_EV_POWER_ALIASES = {('building', 'ev_charging_power_kw')}
_BUILDING_NET_ALIASES = {
    ('building', f) for f in (
        'net_electricity_consumption', 'net_power_kw', 'charging_total_service_power_kw',
    )
}
_BUILDING_IMPORT_ALIASES = {('building', 'import_power_kw')}
_BUILDING_EXPORT_ALIASES = {('building', 'export_power_kw')}
_PV_SURPLUS_ALIASES = {('building', 'pv_surplus_power_kw')}
_DISTRICT_NET_ALIASES = {('district', 'community_net_power_kw')}
_DISTRICT_IMPORT_ALIASES = {('district', 'community_import_power_kw')}
_DISTRICT_EXPORT_ALIASES = {('district', 'community_export_power_kw')}
_DISTRICT_PV_ALIASES = {('district', 'community_pv_power_kw')}
_DISTRICT_BESS_ALIASES = {('district', 'community_bess_power_kw')}
_DISTRICT_EV_ALIASES = {('district', 'community_ev_power_kw')}
_BUILDING_FLEX_CHARGE_ALIASES = {('building', 'flexible_charge_power_capacity_kw')}
_BUILDING_FLEX_DISCHARGE_ALIASES = {('building', 'flexible_discharge_power_capacity_kw')}
_DISTRICT_FLEX_CHARGE_ALIASES = {('district', 'community_flexible_charge_power_capacity_kw')}
_DISTRICT_FLEX_DISCHARGE_ALIASES = {('district', 'community_flexible_discharge_power_capacity_kw')}
_STORAGE_AVAIL_CHARGE_ALIASES = {
    ('storage', f) for f in ('available_charge_power_kw', 'available_charge_action_normalized')
}
_STORAGE_AVAIL_DISCHARGE_ALIASES = {
    ('storage', f) for f in ('available_discharge_power_kw', 'available_discharge_action_normalized')
}
_CHARGER_AVAIL_CHARGE_ALIASES = {('charger', 'available_charge_power_kw'), ('charger', 'available_charge_action_normalized')}
_CHARGER_AVAIL_DISCHARGE_ALIASES = {('charger', 'available_discharge_power_kw'), ('charger', 'available_discharge_action_normalized')}
_CHARGER_DEPARTURE_TIME_ALIASES = {
    ('charger', f) for f in (
        'connected_ev_departure_time_step',
        'hours_until_departure',
        'time_until_departure_ratio',
    )
}
_CHARGER_INCOMING_DEPARTURE_TIME_ALIASES = {
    ('charger', f) for f in (
        'incoming_ev_departure_time_step',
        'incoming_ev_hours_until_departure',
        'incoming_ev_time_until_departure_ratio',
    )
}
_BUILDING_IMPORT_HEADROOM_ALIASES = {
    ('building', 'charging_building_headroom_kw'),
    ('building', 'building_import_headroom_kw'),
}
_BUILDING_EXPORT_HEADROOM_ALIASES = {
    ('building', 'charging_building_export_headroom_kw'),
    ('building', 'building_export_headroom_kw'),
}
_MARKET_CLEARED_PRICE_ALIASES = {
    ('building', 'market_cleared_price'),
    ('district', 'market_cleared_price'),
}

ALIASES = (
    _BUILDING_LOAD_ALIASES,
    _PV_GENERATION_ALIASES,
    _PV_SURPLUS_ALIASES,
    _STORAGE_SOC_ALIASES,
    _BESS_POWER_ALIASES,
    _EV_SOC_ALIASES,
    _CHARGER_APPLIED_POWER_ALIASES,
    _CHARGER_COMMANDED_POWER_ALIASES,
    _STORAGE_LIMITED_POWER_ALIASES,
    _STORAGE_REQUESTED_POWER_ALIASES,
    _CHARGER_REQUESTED_POWER_ALIASES,
    _STORAGE_APPLIED_PREV_15M_ALIASES,
    _CHARGER_APPLIED_PREV_15M_ALIASES,
    _EV_BATTERY_CAPACITY_ALIASES,
    _EV_SOC_MIN_ALIASES,
    *_PRICE_PREDICTED_ALIASES,
    _BUILDING_EV_POWER_ALIASES,
    _BUILDING_NET_ALIASES,
    _BUILDING_IMPORT_ALIASES,
    _BUILDING_EXPORT_ALIASES,
    _BUILDING_IMPORT_HEADROOM_ALIASES,
    _BUILDING_EXPORT_HEADROOM_ALIASES,
    _MARKET_CLEARED_PRICE_ALIASES,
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
    _CHARGER_DEPARTURE_TIME_ALIASES,
    _CHARGER_INCOMING_DEPARTURE_TIME_ALIASES,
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
_CHARGER_DEPARTURE_DERIVED = {
    ('charger', f) for f in (
        'required_average_power_kw',
        'charging_slack_kw',
        'charging_priority_ratio',
        'max_deliverable_energy_until_departure_kwh',
        'departure_energy_margin_kwh',
        'departure_feasibility_ratio',
        'min_required_action_normalized',
    )
}
_CHARGER_CONNECTED_EV_DERIVED = (
    _CHARGER_DEPARTURE_TIME_ALIASES
    | _CHARGER_DEPARTURE_DERIVED
    | _CHARGER_AVAIL_CHARGE_ALIASES
    | _CHARGER_AVAIL_DISCHARGE_ALIASES
    | {
        ('charger', f) for f in (
            'connected_ev_soc',
            'connected_ev_required_soc_departure',
            'connected_ev_battery_capacity_kwh',
            'connected_ev_soc_min_ratio',
            'energy_to_required_soc_kwh',
            'can_charge',
            'can_discharge',
        )
    }
)
_CHARGER_INCOMING_EV_DERIVED = (
    _CHARGER_INCOMING_DEPARTURE_TIME_ALIASES
    | {
        ('charger', f) for f in (
            'incoming_ev_estimated_soc_arrival',
            'incoming_ev_estimated_arrival_time_step',
            'incoming_ev_required_soc_departure',
        )
    }
)
_EV_DYNAMIC_TELEMETRY = {
    ('ev', f) for f in ('soc', 'energy_available_kwh', 'energy_to_full_kwh')
}
_CHARGER_APPLIED_WINDOW_DERIVED = {
    ('charger', f) for f in (
        'applied_power_mean_prev_15m_kw',
        'applied_energy_prev_15m_kwh',
        'last_projection_error_kw',
    )
}
_STORAGE_APPLIED_WINDOW_DERIVED = {
    ('storage', f) for f in (
        'applied_power_mean_prev_15m_kw',
        'applied_energy_prev_15m_kwh',
        'last_projection_error_kw',
    )
}
_EXISTING_PRICE_FORECASTS = {
    (table, f'electricity_pricing_predicted_{h}')
    for table in ('district', 'building') for h in (1, 2, 3)
}
_FORECAST_HORIZON_LABELS = ('15m', '1h', '3h', '6h', '24h')
_DERIVED_PRICE_FORECASTS = {
    ('district', f'forecast_price_next_{label}')
    for label in _FORECAST_HORIZON_LABELS
}
_DERIVED_PV_FORECASTS = (
    {('building', f'forecast_pv_next_{label}_kw') for label in _FORECAST_HORIZON_LABELS}
    | {('building', f'forecast_net_next_{label}_kw') for label in _FORECAST_HORIZON_LABELS}
    | {('district', f'forecast_community_pv_next_{label}_kw') for label in _FORECAST_HORIZON_LABELS}
    | {('district', f'forecast_community_net_next_{label}_kw') for label in _FORECAST_HORIZON_LABELS}
)
_DERIVED_LOAD_FORECASTS = (
    {('building', f'forecast_load_next_{label}_kw') for label in _FORECAST_HORIZON_LABELS}
    | {('building', f'forecast_net_next_{label}_kw') for label in _FORECAST_HORIZON_LABELS}
    | {('district', f'forecast_community_load_next_{label}_kw') for label in _FORECAST_HORIZON_LABELS}
    | {('district', f'forecast_community_net_next_{label}_kw') for label in _FORECAST_HORIZON_LABELS}
)
_DEFERRABLE_CAN_START = {('deferrable_appliance', 'can_start')}
_ASSET_CHARGE_AVAILABILITY = (
    _STORAGE_AVAIL_CHARGE_ALIASES
    | _CHARGER_AVAIL_CHARGE_ALIASES
    | {
        ('storage', 'can_charge'),
        ('charger', 'can_charge'),
        ('charger', 'max_deliverable_energy_until_departure_kwh'),
        ('charger', 'departure_energy_margin_kwh'),
        ('charger', 'departure_feasibility_ratio'),
    }
    | _BUILDING_FLEX_CHARGE_ALIASES
    | _DISTRICT_FLEX_CHARGE_ALIASES
)
_ASSET_DISCHARGE_AVAILABILITY = (
    _STORAGE_AVAIL_DISCHARGE_ALIASES
    | _CHARGER_AVAIL_DISCHARGE_ALIASES
    | {('storage', 'can_discharge'), ('charger', 'can_discharge')}
    | _BUILDING_FLEX_DISCHARGE_ALIASES
    | _DISTRICT_FLEX_DISCHARGE_ALIASES
)
_BUILDING_NET_DERIVED = (
    {('building', 'net_energy_prev_3_mean_kwh_step'), ('district', 'community_net_prev_3_mean_kwh_step')}
    | _BUILDING_IMPORT_ALIASES
    | _BUILDING_EXPORT_ALIASES
    | _DISTRICT_NET_ALIASES
    | _DISTRICT_IMPORT_ALIASES
    | _DISTRICT_EXPORT_ALIASES
)
_DEFERRABLE_DEADLINE_GROUP = {
    ('deferrable_appliance', f) for f in (
        'hours_until_deadline',
        'hours_until_latest_start',
        'start_window_width_hours',
        'slack_steps',
        'urgency_ratio',
        'must_start_now',
    )
}
_DEFERRABLE_REMAINING_GROUP = {
    ('deferrable_appliance', 'remaining_energy_kwh'),
    ('deferrable_appliance', 'remaining_duration_steps'),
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
    (_CHARGER_DEPARTURE_TIME_ALIASES, _CHARGER_DEPARTURE_DERIVED),
    (
        {('charger', 'connected_ev_required_soc_departure')},
        {('charger', 'energy_to_required_soc_kwh')} | _CHARGER_DEPARTURE_DERIVED,
    ),
    (
        {('charger', 'connected_state')},
        _CHARGER_CONNECTED_EV_DERIVED
        | _EV_DYNAMIC_TELEMETRY
        | _BUILDING_FLEX_ALL
        | _DISTRICT_FLEX_ALL,
    ),
    ({('charger', 'incoming_state')}, _CHARGER_INCOMING_EV_DERIVED),
    (
        {('building', 'indoor_dry_bulb_temperature')},
        {
            ('building', 'indoor_dry_bulb_temperature_cooling_delta'),
            ('building', 'indoor_dry_bulb_temperature_heating_delta'),
        },
    ),
    (
        {('building', 'indoor_dry_bulb_temperature_cooling_set_point')},
        {('building', 'indoor_dry_bulb_temperature_cooling_delta')},
    ),
    (
        {('building', 'indoor_dry_bulb_temperature_heating_set_point')},
        {('building', 'indoor_dry_bulb_temperature_heating_delta')},
    ),
    (_BUILDING_LOAD_ALIASES | _PV_GENERATION_ALIASES, _PV_SURPLUS_ALIASES),
    (_PV_GENERATION_ALIASES, _DERIVED_PV_FORECASTS),
    (_BUILDING_LOAD_ALIASES, _DERIVED_LOAD_FORECASTS),
    (_BUILDING_NET_ALIASES, _BUILDING_NET_DERIVED),
    (
        _DISTRICT_NET_ALIASES,
        _DISTRICT_IMPORT_ALIASES
        | _DISTRICT_EXPORT_ALIASES
        | {('district', 'community_net_prev_3_mean_kwh_step')},
    ),
    (_PV_GENERATION_ALIASES, _DISTRICT_PV_ALIASES),
    (_BESS_POWER_ALIASES, _DISTRICT_BESS_ALIASES | _STORAGE_APPLIED_WINDOW_DERIVED),
    (_CHARGER_APPLIED_POWER_ALIASES, _BUILDING_EV_POWER_ALIASES | _CHARGER_APPLIED_WINDOW_DERIVED),
    (_CHARGER_APPLIED_POWER_ALIASES | _BUILDING_EV_POWER_ALIASES, _DISTRICT_EV_ALIASES),
    (
        {('building', 'available_grid_power')},
        _BUILDING_IMPORT_HEADROOM_ALIASES
        | {('district', 'community_building_headroom_kw')}
        | _ASSET_CHARGE_AVAILABILITY
        | _DEFERRABLE_CAN_START,
    ),
    (
        _BUILDING_IMPORT_HEADROOM_ALIASES,
        {('district', 'community_building_headroom_kw')}
        | _ASSET_CHARGE_AVAILABILITY
        | _DEFERRABLE_CAN_START,
    ),
    (
        _BUILDING_EXPORT_HEADROOM_ALIASES,
        {('district', 'community_building_export_headroom_kw')}
        | _ASSET_DISCHARGE_AVAILABILITY
        | _DEFERRABLE_CAN_START,
    ),
    (
        {('building', 'power_outage')},
        _ASSET_CHARGE_AVAILABILITY
        | _ASSET_DISCHARGE_AVAILABILITY
        | _BUILDING_IMPORT_HEADROOM_ALIASES
        | _BUILDING_EXPORT_HEADROOM_ALIASES
        | _DEFERRABLE_CAN_START
        | {
            ('building', 'import_phase_headroom_kw'),
            ('building', 'export_phase_headroom_kw'),
            ('district', 'community_building_headroom_kw'),
            ('district', 'community_building_export_headroom_kw'),
            ('district', 'community_phase_headroom_kw'),
            ('district', 'community_phase_export_headroom_kw'),
        },
    ),
    (
        {('building', 'import_phase_headroom_kw')},
        {('district', 'community_phase_headroom_kw')}
        | _ASSET_CHARGE_AVAILABILITY
        | _DEFERRABLE_CAN_START,
    ),
    (
        {('building', 'export_phase_headroom_kw')},
        {('district', 'community_phase_export_headroom_kw')}
        | _ASSET_DISCHARGE_AVAILABILITY
        | _DEFERRABLE_CAN_START,
    ),
    (_DEFERRABLE_DEADLINE_GROUP, _DEFERRABLE_DEADLINE_GROUP),
    (
        {('deferrable_appliance', 'pending')},
        _DEFERRABLE_DEADLINE_GROUP
        | _DEFERRABLE_REMAINING_GROUP
        | {
            ('deferrable_appliance', 'can_start'),
            ('deferrable_appliance', 'hours_until_earliest_start'),
            ('deferrable_appliance', 'start_window_width_hours'),
        },
    ),
    (
        {('deferrable_appliance', 'can_start')},
        {
            ('deferrable_appliance', 'pending'),
            ('deferrable_appliance', 'running'),
            ('deferrable_appliance', 'hours_until_earliest_start'),
            ('deferrable_appliance', 'hours_until_latest_start'),
            ('deferrable_appliance', 'must_start_now'),
        },
    ),
    (
        {('deferrable_appliance', 'running')},
        _DEFERRABLE_REMAINING_GROUP
        | {
            ('deferrable_appliance', 'can_start'),
            ('deferrable_appliance', 'current_step_power_kw'),
        },
    ),
    (
        _DEFERRABLE_REMAINING_GROUP,
        _DEFERRABLE_REMAINING_GROUP
        | {
            ('deferrable_appliance', 'running'),
            ('deferrable_appliance', 'current_step_power_kw'),
        },
    ),
    (
        {('deferrable_appliance', 'hours_until_earliest_start')},
        {
            ('deferrable_appliance', 'start_window_width_hours'),
            ('deferrable_appliance', 'can_start'),
        },
    ),
    (
        {
            ('deferrable_appliance', 'last_start_requested'),
            ('deferrable_appliance', 'last_start_applied'),
        },
        {('deferrable_appliance', 'start_blocked')},
    ),
    (
        {('district', 'dr_active')},
        {
            ('district', 'dr_time_remaining_hours'),
            ('district', 'dr_target_power_kw'),
            ('district', 'dr_direction'),
            ('district', 'dr_baseline_valid'),
            ('district', 'dr_baseline_power_kw'),
            ('district', 'dr_issuer_code'),
            ('district', 'dr_activation_price_eur_per_kwh'),
            ('district', 'dr_shortfall_penalty_eur_per_kwh'),
        },
    ),
    ({('district', 'dr_baseline_valid')}, {('district', 'dr_baseline_power_kw')}),
    (
        {
            ('district', 'hour'), ('building', 'hour'),
            ('district', 'minutes'), ('building', 'minutes'),
            ('district', 'seconds'), ('building', 'seconds'),
        },
        {('district', 'hour_sin'), ('district', 'hour_cos')},
    ),
    (
        {('district', 'day_type'), ('building', 'day_type')},
        {('district', 'day_type_sin'), ('district', 'day_type_cos'), ('district', 'is_weekend')},
    ),
    (
        {('district', 'month'), ('building', 'month')},
        {('district', 'month_sin'), ('district', 'month_cos')},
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
    raw_config = (env.schema.get('robustness') or {}).get('agent_observation_contract')
    if raw_config is not None and not isinstance(raw_config, Mapping):
        raise ValueError('robustness.agent_observation_contract must be a mapping.')
    config = raw_config or {}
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
                masked_value=MASKED_CONTRACT_VALUE, unlisted_features='masked' if mode == 'hidden_faults' else 'available',
                fault_labels_visible=mode == 'known_faults')


def validate(service):
    raw_config = (service.env.schema.get('robustness') or {}).get('agent_observation_contract')
    if raw_config is not None and not isinstance(raw_config, Mapping):
        raise ValueError('robustness.agent_observation_contract must be a mapping.')
    config = raw_config or {}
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
    building_features = set((tables.get('building') or {}).get('features', ()))
    building_features.update(contract['features'].get('building', ()))
    phase_power_cols = {
        ('building', f) for f in building_features
        if f.startswith('charging_phase_') and f.endswith('_power_kw')
    }
    phase_export_headroom_cols = {
        ('building', f) for f in building_features
        if f.startswith('charging_phase_') and f.endswith('_export_headroom_kw')
    }
    phase_import_headroom_cols = {
        ('building', f) for f in building_features
        if f.startswith('charging_phase_') and f.endswith('_headroom_kw') and not f.endswith('_export_headroom_kw')
    }
    derived_channels = list(DERIVED_CHANNELS)
    if phase_power_cols:
        derived_channels.append((_BUILDING_NET_ALIASES, phase_power_cols))
        derived_channels.append((phase_power_cols, _BUILDING_NET_ALIASES | _BUILDING_NET_DERIVED))
    if phase_import_headroom_cols:
        derived_channels.append(({('building', 'import_phase_headroom_kw')}, phase_import_headroom_cols))
        derived_channels.append((
            phase_import_headroom_cols,
            {('building', 'import_phase_headroom_kw'), ('district', 'community_phase_headroom_kw')}
            | _ASSET_CHARGE_AVAILABILITY
            | _DEFERRABLE_CAN_START,
        ))
    if phase_export_headroom_cols:
        derived_channels.append(({('building', 'export_phase_headroom_kw')}, phase_export_headroom_cols))
        derived_channels.append((
            phase_export_headroom_cols,
            {('building', 'export_phase_headroom_kw'), ('district', 'community_phase_export_headroom_kw')}
            | _ASSET_DISCHARGE_AVAILABILITY
            | _DEFERRABLE_CAN_START,
        ))
    if phase_import_headroom_cols or phase_export_headroom_cols:
        derived_channels.append((
            {('building', 'power_outage')},
            phase_import_headroom_cols | phase_export_headroom_cols,
        ))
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
        for sources, derived in derived_channels:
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
