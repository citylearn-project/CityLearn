# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Validation and resolution of the ``community_market`` schema block.

``community_market`` follows the extensible ``type`` + ``attributes`` contract used by
``reward_function``:

- omitted or ``{"enabled": false}``: market disabled, zero runtime overhead;
- ``{"enabled": true, "type": "settlement", "attributes": {...}}``: ex-post community settlement;
- ``{"enabled": true, "type": "uniform_double_auction", "attributes": {...}}``: endogenous P2P double auction;
- ``{"enabled": true, "type": "pkg.CustomMechanism", "attributes": {...}}``: user-defined :class:`MarketMechanism`.

Every key is checked at construction; unknown keys, legacy flat v3.9 keys or out-of-range values
fail immediately with ``ValueError``.
"""
from __future__ import annotations

import difflib
import hashlib
import importlib
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from citylearn.market import (
    MarketMechanism,
    SettlementMechanism,
    UniformDoubleAuction,
)
from citylearn.utilities import parse_bool

DEFAULT_LOCAL_PRICE_RATIO = 0.8
SETTLEMENT_VERSIONS = SettlementMechanism.SETTLEMENT_VERSIONS
KNOWN_KEYS = ('enabled', 'type', 'attributes', 'kpis')
KNOWN_KPI_KEYS = ('community_local_traded_enabled', 'community_self_consumption_enabled')
SETTLEMENT_ATTRIBUTE_KEYS = (
    'local_price_ratio_to_grid_import',
    'settlement_version',
    'grid_export_price',
    'tariff_files',
    'local_trading_enabled',
    'import_member_weights',
    'matching_granularity',
    'counterfactual',
)
UNIFORM_DOUBLE_AUCTION_ATTRIBUTE_KEYS = (
    'price_step',
    'bid_levels',
    'grid_export_price',
    'participants',
    'max_bid_quantity_kwh',
)

BUILTIN_MECHANISMS: Mapping[str, Tuple[str, type, Tuple[str, ...]]] = {
    'settlement': ('settlement', SettlementMechanism, SETTLEMENT_ATTRIBUTE_KEYS),
    'SettlementMechanism': ('settlement', SettlementMechanism, SETTLEMENT_ATTRIBUTE_KEYS),
    'citylearn.market.SettlementMechanism': ('settlement', SettlementMechanism, SETTLEMENT_ATTRIBUTE_KEYS),
    'uniform_double_auction': ('uniform_double_auction', UniformDoubleAuction, UNIFORM_DOUBLE_AUCTION_ATTRIBUTE_KEYS),
    'UniformDoubleAuction': ('uniform_double_auction', UniformDoubleAuction, UNIFORM_DOUBLE_AUCTION_ATTRIBUTE_KEYS),
    'citylearn.market.UniformDoubleAuction': (
        'uniform_double_auction',
        UniformDoubleAuction,
        UNIFORM_DOUBLE_AUCTION_ATTRIBUTE_KEYS,
    ),
}

_LEGACY_V39_FLAT_KEYS = frozenset({
    'local_price_ratio_to_grid_import',
    'intra_community_sell_ratio',
    'settlement_version',
    'grid_export_price',
    'tariff_files',
    'local_trading_enabled',
    'import_member_weights',
    'matching_granularity',
    'counterfactual',
})


def _unknown(keys: Iterable[Any], known: Iterable[str], path: str) -> None:
    known_list = list(known)
    details = []
    legacy_seen = []
    for key in keys:
        if key in known_list:
            continue
        if path == 'community_market' and key in _LEGACY_V39_FLAT_KEYS:
            legacy_seen.append(str(key))
        match = difflib.get_close_matches(str(key), known_list, n=1)
        details.append(f"'{key}'" + (f" (did you mean '{match[0]}'?)" if match else ''))
    if details:
        hint = (
            " Set community_market.type ('settlement', 'uniform_double_auction', "
            "or a custom class path) and place mechanism parameters under community_market.attributes."
            if legacy_seen
            else ''
        )
        raise ValueError(
            f"{path} has unknown key(s): {', '.join(details)}. Accepted keys: {', '.join(known_list)}.{hint}"
        )


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f'{path} must be a mapping, got {type(value).__name__}.')
    return value


def _import_mechanism_class(type_spec: Any) -> Tuple[str, type, Optional[Tuple[str, ...]]]:
    if isinstance(type_spec, type) and issubclass(type_spec, MarketMechanism):
        for canonical, cls, known_attrs in BUILTIN_MECHANISMS.values():
            if type_spec is cls:
                return canonical, cls, known_attrs
        return f'{type_spec.__module__}.{type_spec.__qualname__}', type_spec, None

    if not isinstance(type_spec, str) or not type_spec.strip():
        raise ValueError(
            "community_market.type must be 'settlement', 'uniform_double_auction', or an importable "
            f'MarketMechanism class path, got {type_spec!r}.'
        )

    key = type_spec.strip()
    if key in BUILTIN_MECHANISMS:
        return BUILTIN_MECHANISMS[key]

    if '.' not in key:
        accepted = ("'settlement'", "'uniform_double_auction'", "'package.CustomMechanism'")
        raise ValueError(
            f"Unknown community_market.type {type_spec!r}. Expected {', '.join(accepted)}."
        )

    module_name, class_name = key.rsplit('.', 1)
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ValueError(f'Cannot import community_market.type module {module_name!r}: {exc}') from exc
    if not hasattr(module, class_name):
        raise ValueError(f'Module {module_name!r} has no attribute {class_name!r} for community_market.type.')
    cls = getattr(module, class_name)
    if not isinstance(cls, type) or not issubclass(cls, MarketMechanism):
        raise ValueError(
            f'community_market.type {key!r} must resolve to a citylearn.market.MarketMechanism subclass, '
            f'got {cls!r}.'
        )
    return key, cls, None


def parse_community_market(config: Any, building_names: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Validate ``schema['community_market']`` and instantiate its :class:`MarketMechanism`."""
    section = _mapping(config, 'community_market')
    _unknown(section, KNOWN_KEYS, 'community_market')

    enabled = parse_bool(section.get('enabled', False), default=False, path='community_market.enabled')
    raw_type = section.get('type')
    raw_attributes = _mapping(section.get('attributes'), 'community_market.attributes')
    kpis = _mapping(section.get('kpis'), 'community_market.kpis')
    _unknown(kpis, KNOWN_KPI_KEYS, 'community_market.kpis')
    kpi_local_traded = parse_bool(
        kpis.get('community_local_traded_enabled', True),
        default=True,
        path='community_market.kpis.community_local_traded_enabled',
    )
    kpi_self_consumption = parse_bool(
        kpis.get('community_self_consumption_enabled', True),
        default=True,
        path='community_market.kpis.community_self_consumption_enabled',
    )

    if raw_type is None:
        if enabled or raw_attributes:
            raise ValueError(
                "community_market.type is required when community_market is enabled or attributes are set; "
                "choose 'settlement', 'uniform_double_auction', or a custom MarketMechanism class path."
            )
        return {
            'enabled': False,
            'type': None,
            'mechanism': None,
            'attributes': {},
            'kpis': {
                'community_local_traded_enabled': kpi_local_traded,
                'community_self_consumption_enabled': kpi_self_consumption,
            },
            'local_price_ratio_to_grid_import': DEFAULT_LOCAL_PRICE_RATIO,
            'settlement_version': 1,
            'grid_export_price': 0.0,
            'local_trading_enabled': True,
            'import_member_weights': {},
            'tariff_files': {},
        }

    if isinstance(raw_type, MarketMechanism):
        if raw_attributes:
            raise ValueError(
                'community_market.attributes cannot be combined with an already-instantiated MarketMechanism.'
            )
        mechanism = raw_type
        canonical_type = (
            'settlement'
            if isinstance(mechanism, SettlementMechanism)
            else 'uniform_double_auction'
            if isinstance(mechanism, UniformDoubleAuction)
            else f'{type(mechanism).__module__}.{type(mechanism).__qualname__}'
        )
    else:
        canonical_type, cls, known_attr_keys = _import_mechanism_class(raw_type)
        if known_attr_keys is not None:
            _unknown(raw_attributes, known_attr_keys, 'community_market.attributes')
        mechanism = cls(**dict(raw_attributes))

    mechanism.validate_buildings(building_names)

    if isinstance(mechanism, SettlementMechanism):
        ratio = mechanism.local_price_ratio_to_grid_import
        version = mechanism.settlement_version
        export_price = mechanism.grid_export_price
        local_trading_enabled = mechanism.local_trading_enabled
        weights = dict(mechanism.import_member_weights)
        tariff_files = dict(mechanism.tariff_files)
    else:
        ratio = DEFAULT_LOCAL_PRICE_RATIO
        version = 1
        export_price = mechanism.grid_export_price
        local_trading_enabled = True
        weights = {}
        tariff_files = {}

    return {
        'enabled': enabled,
        'type': canonical_type,
        'mechanism': mechanism,
        'attributes': mechanism.get_metadata(),
        'kpis': {
            'community_local_traded_enabled': kpi_local_traded,
            'community_self_consumption_enabled': kpi_self_consumption,
        },
        'local_price_ratio_to_grid_import': ratio,
        'settlement_version': version,
        'grid_export_price': export_price,
        'local_trading_enabled': local_trading_enabled,
        'import_member_weights': weights,
        'tariff_files': tariff_files,
    }


def market_configuration(env: Any) -> Dict[str, Any]:
    """Snapshot of ``env``'s live community-market configuration for BAU sidecar consistency checks."""
    tariffs = getattr(env, 'community_tariffs', None) or {}
    service = getattr(env, '_community_market_service', None)
    mechanism = getattr(service, 'mechanism', None) if service is not None else None
    mechanism_type = getattr(service, 'mechanism_type', None) if service is not None else None
    participant_by_building: Dict[str, str] = {}
    if mechanism is not None and getattr(mechanism, 'participants', None):
        for pid, members in mechanism.participants.items():
            for name in members:
                participant_by_building[str(name)] = str(pid)

    return {
        'enabled': bool(getattr(env, 'community_market_enabled', False)),
        'type': mechanism_type,
        'uses_bids': bool(getattr(service, 'uses_bids', False)),
        'local_price_ratio_to_grid_import': getattr(env, 'community_market_sell_ratio', None),
        'grid_export_price': getattr(env, 'community_market_grid_export_price', None),
        'local_trading_enabled': getattr(env, 'community_market_local_enabled', True),
        'import_member_weights': dict(sorted((getattr(env, 'community_market_import_member_weights', None) or {}).items())),
        'tariffs': {
            str(name): hashlib.sha256(np.ascontiguousarray(values, dtype='float64').tobytes()).hexdigest()
            for name, values in sorted(tariffs.items())
        },
        'price_step': getattr(mechanism, 'price_step', None) if mechanism is not None else None,
        'bid_levels': getattr(mechanism, 'bid_levels', None) if mechanism is not None else None,
        'max_bid_quantity_kwh': getattr(mechanism, 'max_bid_quantity_kwh', None) if mechanism is not None else None,
        'participants': dict(sorted(participant_by_building.items())),
    }


def market_differences(left: Mapping[str, Any], right: Mapping[str, Any]) -> list:
    """``setting (left vs right)`` for each :func:`market_configuration` entry that differs."""
    return [
        f'community_market {key} ({left.get(key)!r} vs {right.get(key)!r})'
        for key in sorted(set(left) | set(right))
        if left.get(key) != right.get(key)
    ]
