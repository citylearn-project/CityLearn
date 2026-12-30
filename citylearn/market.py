# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Configurable peer-to-peer and community electricity market mechanisms.

CityLearn separates exogenous public-grid tariffs (`pricing.csv`) from the optional
community layer configured under ``schema['community_market']``:

- ``enabled: false`` (or omitted): pure public-grid billing with zero market overhead.
- ``type: 'settlement'`` (:class:`SettlementMechanism`): ex-post community sharing
  settled after each interval's physical flows are realized, with no bid actions.
- ``type: 'uniform_double_auction'`` (:class:`UniformDoubleAuction`): endogenous
  discrete-price uniform-price double auction with step-ahead gate closure inside
  :meth:`citylearn.citylearn.CityLearnEnv.step`.
- ``type: 'package.CustomMechanism'``: any user-defined :class:`MarketMechanism`
  subclass configured via ``attributes``, mirroring ``reward_function``.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import difflib
import inspect
import math
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from citylearn.internal.versions import parse_version
from citylearn.utilities import parse_bool

if TYPE_CHECKING:
    from citylearn.citylearn import CityLearnEnv

TOL = 1.0e-9

MARKET_OBSERVATION_NAMES: Tuple[str, ...] = (
    'market_cleared_price',
    'market_cleared_quantity_kwh',
    'market_next_grid_import_price',
    'market_next_grid_export_price',
    'market_last_clearing_price',
    'market_last_clearing_volume_kwh',
)
MARKET_SHARED_OBSERVATION_NAMES: Tuple[str, ...] = (
    'market_last_clearing_price',
    'market_last_clearing_volume_kwh',
)


def _unknown_mechanism_arguments(cls: type, kwargs: Mapping[str, Any]) -> str:
    """Helpful error message for unexpected keyword arguments on built-in mechanisms."""
    valid = set()
    for klass in cls.__mro__:
        init = klass.__dict__.get('__init__')
        if init is not None:
            valid |= {
                name
                for name, parameter in inspect.signature(init).parameters.items()
                if name != 'self' and parameter.kind is not parameter.VAR_KEYWORD
            }
    parts = []
    for key in sorted(kwargs):
        close = difflib.get_close_matches(str(key), sorted(valid), n=1)
        parts.append(f'{key!r}' + (f' (did you mean {close[0]!r}?)' if close else ''))
    return f"{cls.__name__} got unexpected keyword argument(s) {', '.join(parts)}; valid: {sorted(valid)}."


def _finite_number(value: Any, path: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (Real, np.integer, np.floating)):
        raise ValueError(f'{path} must be a number, got {value!r}.')
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f'{path} must be finite, got {value!r}.')
    return scalar


def _positive_int(value: Any, path: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (Integral, np.integer)):
        raise ValueError(f'{path} must be a positive integer, got {value!r}.')
    integer = int(value)
    if integer < 1:
        raise ValueError(f'{path} must be >= 1, got {value!r}.')
    return integer


@dataclass
class MarketClearingResult:
    """Cleared peer-to-peer market positions and prices for one interval."""

    price: Optional[float]
    volume_kwh: float
    participant_quantities_kwh: Dict[str, float]
    building_quantities_kwh: Dict[str, float]
    building_prices: Dict[str, float] = field(default_factory=dict)
    bids_by_building: Dict[str, List[Tuple[float, float]]] = field(repr=False, default_factory=dict)
    price_grid: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0, dtype='float64'))
    demand_curve_kwh: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0, dtype='float64'))
    supply_curve_kwh: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0, dtype='float64'))
    level_index: Optional[int] = None

    @property
    def traded(self) -> bool:
        return (self.price is not None or bool(self.building_prices)) and float(self.volume_kwh) > TOL

    @classmethod
    def empty(cls, building_names: Sequence[str] = (), participant_ids: Sequence[str] = ()) -> "MarketClearingResult":
        b_names = [str(name) for name in building_names]
        p_ids = [str(pid) for pid in participant_ids] if participant_ids else list(b_names)
        return cls(
            price=None,
            volume_kwh=0.0,
            participant_quantities_kwh={pid: 0.0 for pid in p_ids},
            building_quantities_kwh={name: 0.0 for name in b_names},
            building_prices={name: 0.0 for name in b_names},
            bids_by_building={name: [] for name in b_names},
        )


def build_price_grid(import_price: float, step: float = 0.01, export_price: float = 0.0) -> np.ndarray:
    """Discrete legal bid prices from ``export_price`` up to ``import_price`` in ``step`` increments.

    When ``export_price == 0.0`` (default), levels run ``0.00, step, ... <= import_price``,
    never exceeding the outside-option grid import tariff.
    """
    step = float(step)
    if step <= 0.0 or not math.isfinite(step):
        raise ValueError(f'price_step must be a positive finite number, got {step!r}.')
    p_min = float(export_price)
    p_max = float(import_price)
    if p_max <= p_min:
        return np.array([round(p_min, 10)], dtype='float64')
    spread = p_max - p_min
    count = int(np.floor(round(spread / step, 6))) + 1
    count = max(count, 1)
    return np.round(p_min + np.arange(count, dtype='float64') * step, 10)


def clear_price_grid(
    bids: Mapping[str, np.ndarray],
    price_grid: np.ndarray,
) -> Tuple[Optional[float], float, Dict[str, float], np.ndarray, np.ndarray, Optional[int]]:
    """Clear a discrete uniform-price double auction over ``price_grid``.

    1. Intra-participant netting at every price level so no participant trades with itself.
    2. Maximize cleared volume ``min(demand(p), supply(p))``.
    3. Break ties by smallest absolute imbalance ``|demand(p) - supply(p)|``, then midpoint index.
    4. Fill the short side completely and ration the long side pro rata so ``sum(q_i) == 0``.
    """
    grid = np.asarray(price_grid, dtype='float64')
    n_levels = int(grid.size)
    names = [str(k) for k in bids.keys()]
    if n_levels == 0 or not names:
        return None, 0.0, {k: 0.0 for k in names}, np.zeros(n_levels, dtype='float64'), np.zeros(n_levels, dtype='float64'), None

    stacked = np.zeros((len(names), n_levels), dtype='float64')
    for idx, name in enumerate(names):
        arr = np.asarray(bids[name], dtype='float64').ravel()
        if arr.size > 0:
            clean = np.where(np.isfinite(arr), arr, 0.0)
            limit = min(n_levels, clean.size)
            stacked[idx, :limit] = clean[:limit]

    wants = np.cumsum(np.maximum(stacked, 0.0)[:, ::-1], axis=1)[:, ::-1]
    offers = np.cumsum(np.maximum(-stacked, 0.0), axis=1)
    net = wants - offers
    buys = np.maximum(net, 0.0)
    sells = np.maximum(-net, 0.0)
    buy_at = np.maximum(buys - np.append(buys[:, 1:], np.zeros((len(names), 1), dtype='float64'), axis=1), 0.0)
    sell_at = np.maximum(sells - np.insert(sells[:, :-1], 0, 0.0, axis=1), 0.0)

    demand = np.cumsum(buy_at.sum(axis=0)[::-1])[::-1]
    supply = np.cumsum(sell_at.sum(axis=0))
    volume = np.minimum(demand, supply)

    best = float(volume.max())
    if best <= TOL:
        return None, 0.0, {k: 0.0 for k in names}, demand, supply, None

    tied = np.flatnonzero(volume >= best - TOL)
    gap = np.abs(demand[tied] - supply[tied])
    tied = tied[gap <= gap.min() + TOL]
    level_idx = int(tied[len(tied) // 2])

    total_buy = float(demand[level_idx])
    total_sell = float(supply[level_idx])
    cleared = float(volume[level_idx])
    buy_fill = cleared / total_buy if total_buy > TOL else 0.0
    sell_fill = cleared / total_sell if total_sell > TOL else 0.0

    quantities: Dict[str, float] = {}
    for idx, name in enumerate(names):
        eligible_buy = float(buy_at[idx, level_idx:].sum())
        eligible_sell = float(sell_at[idx, :level_idx + 1].sum())
        quantities[name] = eligible_buy * buy_fill - eligible_sell * sell_fill

    residual = sum(quantities.values())
    if abs(residual) > TOL and names:
        biggest = max(names, key=lambda key: abs(quantities[key]))
        quantities[biggest] -= residual

    return float(grid[level_idx]), cleared, quantities, demand, supply, level_idx


class MarketMechanism:
    """Base class for pluggable peer-to-peer and community market mechanisms."""

    uses_bids: bool = True

    def __init__(self, **kwargs: Any):
        bid_levels = kwargs.pop('bid_levels', 1)
        grid_export_price = kwargs.pop('grid_export_price', 0.0)
        participants = kwargs.pop('participants', None)
        max_bid_quantity_kwh = kwargs.pop('max_bid_quantity_kwh', None)
        if kwargs and type(self).__module__ == __name__:
            raise TypeError(_unknown_mechanism_arguments(type(self), kwargs))
        self.bid_levels = _positive_int(bid_levels, 'community_market.attributes.bid_levels') if self.uses_bids else 0
        self.grid_export_price = _finite_number(grid_export_price, 'community_market.attributes.grid_export_price')
        if max_bid_quantity_kwh is not None:
            scale = _finite_number(max_bid_quantity_kwh, 'community_market.attributes.max_bid_quantity_kwh')
            if scale <= 0.0:
                raise ValueError(
                    f'community_market.attributes.max_bid_quantity_kwh must be > 0, got {max_bid_quantity_kwh!r}.'
                )
            self.max_bid_quantity_kwh: Optional[float] = scale
        else:
            self.max_bid_quantity_kwh = None
        self.participants = self._parse_participants(participants)

    @staticmethod
    def _parse_participants(
        participants: Optional[Mapping[str, Sequence[str]]],
    ) -> Optional[Dict[str, Tuple[str, ...]]]:
        if participants is None:
            return None
        if not isinstance(participants, Mapping):
            raise ValueError(
                f'community_market.attributes.participants must be a mapping or null, got {type(participants).__name__}.'
            )
        parsed: Dict[str, Tuple[str, ...]] = {}
        claimed: Dict[str, str] = {}
        for raw_pid, members in participants.items():
            pid = str(raw_pid).strip()
            if not pid:
                raise ValueError('community_market.attributes.participants keys must be non-empty strings.')
            if isinstance(members, (str, bytes)) or not isinstance(members, Sequence):
                raise ValueError(
                    f'community_market.attributes.participants.{pid} must be a non-empty sequence of building names.'
                )
            member_list = [str(name) for name in members]
            if not member_list:
                raise ValueError(f'community_market.attributes.participants.{pid} must not be empty.')
            deduped: List[str] = []
            for b_name in member_list:
                owner = claimed.get(b_name)
                if owner is not None:
                    if owner == pid:
                        raise ValueError(
                            f'community_market.attributes.participants.{pid} lists building {b_name!r} more than once.'
                        )
                    raise ValueError(
                        f'Building {b_name!r} is claimed by multiple participants ({owner!r} and {pid!r}).'
                    )
                claimed[b_name] = pid
                deduped.append(b_name)
            parsed[pid] = tuple(deduped)
        return parsed

    def validate_buildings(self, building_names: Optional[Sequence[str]]) -> None:
        if building_names is None or self.participants is None:
            return
        known = {str(name) for name in building_names}
        unknown = [
            b_name
            for members in self.participants.values()
            for b_name in members
            if b_name not in known
        ]
        if unknown:
            raise ValueError(
                'community_market.attributes.participants names building(s) that are not in the schema: '
                + ', '.join(repr(name) for name in unknown)
                + '.'
            )

    def resolve_participants(self, building_names: Sequence[str]) -> Dict[str, Tuple[str, ...]]:
        """Map active participant IDs to active building tuples, keeping unclaimed buildings individual."""
        active = [str(name) for name in building_names]
        active_set = set(active)
        if not self.participants:
            return {name: (name,) for name in active}
        resolved: Dict[str, Tuple[str, ...]] = {}
        claimed: set = set()
        for pid, members in self.participants.items():
            present = tuple(name for name in members if name in active_set)
            if present:
                resolved[pid] = present
                claimed.update(present)
        for name in active:
            if name not in claimed:
                other_pid = name if name not in resolved else f'building:{name}'
                resolved[other_pid] = (name,)
        return resolved

    def action_names(self) -> Tuple[str, ...]:
        if not self.uses_bids or self.bid_levels <= 0:
            return ()
        if self.bid_levels == 1:
            return ('market_bid_quantity', 'market_bid_price')
        names: List[str] = []
        for level in range(1, self.bid_levels + 1):
            names.append(f'market_bid_quantity_{level}')
            names.append(f'market_bid_price_{level}')
        return tuple(names)

    @staticmethod
    def action_bounds(action_name: str) -> Tuple[float, float]:
        if action_name == 'market_bid_quantity' or action_name.startswith('market_bid_quantity_'):
            return (-1.0, 1.0)
        if action_name == 'market_bid_price' or action_name.startswith('market_bid_price_'):
            return (0.0, 1.0)
        raise ValueError(f'Unknown market bid action name: {action_name!r}.')

    def reset(self) -> None:
        """Reset episode-local state for stateful custom mechanisms."""
        pass

    def price_bounds(self, grid_min: float, grid_max: float) -> Tuple[float, float]:
        """Allowed observation-space price bounds ``(low, high)`` for cleared P2P prices."""
        return (min(-1.0e6, float(grid_min)), max(1.0e6, float(grid_max)))

    def clear(
        self,
        *,
        bids_by_building: Mapping[str, Sequence[Tuple[float, float]]],
        grid_import_prices: Mapping[str, float],
        grid_export_prices: Mapping[str, float],
        building_names: Sequence[str],
        time_step: int,
    ) -> MarketClearingResult:
        """Clear bids ``[(quantity_kwh, limit_price_eur_per_kwh), ...]`` for ``time_step``."""
        raise NotImplementedError

    def get_metadata(self) -> Dict[str, Any]:
        return {
            'uses_bids': bool(self.uses_bids),
            'bid_levels': int(self.bid_levels),
            'grid_export_price': float(self.grid_export_price),
            'max_bid_quantity_kwh': self.max_bid_quantity_kwh,
            'participants': (
                None
                if self.participants is None
                else {pid: list(members) for pid, members in self.participants.items()}
            ),
        }


class SettlementMechanism(MarketMechanism):
    """Ex-post community settlement sharing physical imports and exports without bids."""

    uses_bids: bool = False
    SETTLEMENT_VERSIONS: Tuple[int, ...] = (1, 2)
    MATCHING_GRANULARITIES: Tuple[str, ...] = ('aggregate_building',)
    COUNTERFACTUALS: Tuple[str, ...] = ('grid_only',)

    def __init__(
        self,
        *,
        local_price_ratio_to_grid_import: float = 0.8,
        settlement_version: Union[int, str, None] = 1,
        grid_export_price: float = 0.0,
        tariff_files: Optional[Mapping[str, str]] = None,
        local_trading_enabled: Optional[bool] = True,
        import_member_weights: Optional[Mapping[str, float]] = None,
        matching_granularity: str = 'aggregate_building',
        counterfactual: str = 'grid_only',
        **kwargs: Any,
    ):
        if kwargs and type(self).__module__ == __name__:
            raise TypeError(_unknown_mechanism_arguments(type(self), kwargs))
        ratio = _finite_number(
            local_price_ratio_to_grid_import,
            'community_market.attributes.local_price_ratio_to_grid_import',
        )
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(
                'community_market.attributes.local_price_ratio_to_grid_import must be between 0 and 1, '
                f'got {ratio!r}: a member cannot pay more for local energy than for grid energy.'
            )
        version = parse_version(
            settlement_version,
            self.SETTLEMENT_VERSIONS,
            'community_market.attributes.settlement_version',
            default=1,
        )
        export_price = _finite_number(grid_export_price, 'community_market.attributes.grid_export_price')
        if version != 2 and export_price != 0.0:
            raise ValueError(
                f'community_market.attributes.grid_export_price is {export_price!r}, but residual grid exports are '
                'paid only with "settlement_version": 2; settlement version 1 pays nothing for them. '
                'Add "settlement_version": 2 or set grid_export_price to 0.'
            )
        if tariff_files is not None and not isinstance(tariff_files, Mapping):
            raise ValueError(
                f'community_market.attributes.tariff_files must be a mapping, got {type(tariff_files).__name__}.'
            )
        if import_member_weights is not None and not isinstance(import_member_weights, Mapping):
            raise ValueError(
                'community_market.attributes.import_member_weights must be a mapping, '
                f'got {type(import_member_weights).__name__}.'
            )
        weights: Dict[str, float] = {}
        for key, raw_weight in (import_member_weights or {}).items():
            weight = _finite_number(raw_weight, f'community_market.attributes.import_member_weights.{key}')
            if weight < 0.0:
                raise ValueError(
                    f'community_market.attributes.import_member_weights.{key} must not be negative, got {weight!r}.'
                )
            weights[str(key)] = weight

        resolved_local_trading = (
            False
            if local_trading_enabled is None
            else parse_bool(
                local_trading_enabled,
                default=True,
                path='community_market.attributes.local_trading_enabled',
            )
        )
        if matching_granularity not in self.MATCHING_GRANULARITIES:
            raise ValueError(
                f"community_market.attributes.matching_granularity must be one of "
                f"{', '.join(self.MATCHING_GRANULARITIES)}, got {matching_granularity!r}."
            )
        if counterfactual not in self.COUNTERFACTUALS:
            raise ValueError(
                f"community_market.attributes.counterfactual must be one of "
                f"{', '.join(self.COUNTERFACTUALS)}, got {counterfactual!r}."
            )

        super().__init__(grid_export_price=export_price if version == 2 else 0.0)
        self.local_price_ratio_to_grid_import = ratio
        self.settlement_version = version
        self.tariff_files: Dict[str, str] = {str(k): str(v) for k, v in (tariff_files or {}).items()}
        self.local_trading_enabled = bool(resolved_local_trading)
        self.import_member_weights = weights
        self.matching_granularity = str(matching_granularity)
        self.counterfactual = str(counterfactual)

    def validate_buildings(self, building_names: Optional[Sequence[str]]) -> None:
        super().validate_buildings(building_names)
        if building_names is None:
            return
        known = {str(name) for name in building_names}
        for label, mapping in (
            ('community_market.attributes.import_member_weights', self.import_member_weights),
            ('community_market.attributes.tariff_files', self.tariff_files),
        ):
            unknown = [str(key) for key in mapping if str(key) not in known]
            if unknown:
                raise ValueError(
                    f"{label} names building(s) that are not in the schema: "
                    f"{', '.join(repr(k) for k in unknown)}."
                )

    def get_metadata(self) -> Dict[str, Any]:
        return {
            'uses_bids': False,
            'local_price_ratio_to_grid_import': float(self.local_price_ratio_to_grid_import),
            'grid_export_price': float(self.grid_export_price),
            'local_trading_enabled': bool(self.local_trading_enabled),
            'settlement_version': int(self.settlement_version),
            'import_member_weights': dict(self.import_member_weights),
            'matching_granularity': self.matching_granularity,
            'counterfactual': self.counterfactual,
        }


class UniformDoubleAuction(MarketMechanism):
    """Discrete-price uniform-price double auction (IEA EBC Annex 96 P2P mechanism)."""

    uses_bids: bool = True

    def __init__(
        self,
        *,
        price_step: float = 0.01,
        bid_levels: int = 1,
        grid_export_price: float = 0.0,
        participants: Optional[Mapping[str, Sequence[str]]] = None,
        max_bid_quantity_kwh: Optional[float] = None,
        **kwargs: Any,
    ):
        step = _finite_number(price_step, 'community_market.attributes.price_step')
        if step <= 0.0:
            raise ValueError(f'community_market.attributes.price_step must be > 0, got {price_step!r}.')
        super().__init__(
            bid_levels=bid_levels,
            grid_export_price=grid_export_price,
            participants=participants,
            max_bid_quantity_kwh=max_bid_quantity_kwh,
            **kwargs,
        )
        self.price_step = step

    @staticmethod
    def _steps_to_grid_vector(
        steps: Sequence[Tuple[float, float]],
        price_grid: np.ndarray,
    ) -> np.ndarray:
        buys = np.zeros(price_grid.size, dtype='float64')
        sells = np.zeros(price_grid.size, dtype='float64')
        if price_grid.size == 0:
            return buys
        low_grid = float(price_grid[0])
        high_grid = float(price_grid[-1])
        grid_step = float(price_grid[1] - price_grid[0]) if price_grid.size > 1 else 1.0
        price_tol = min(max(TOL, 5.0e-7 * max(1.0, abs(high_grid), abs(low_grid))), 0.01 * max(grid_step, TOL))
        for raw_qty, raw_price in steps:
            qty = float(raw_qty)
            price = float(raw_price)
            if not (math.isfinite(qty) and math.isfinite(price)) or abs(qty) <= TOL:
                continue
            if qty > 0.0:
                if price < low_grid - price_tol:
                    continue
                idx = int(np.searchsorted(price_grid, price + price_tol, side='right')) - 1
                idx = min(max(idx, 0), price_grid.size - 1)
                buys[idx] += qty
            else:
                if price > high_grid + price_tol:
                    continue
                idx = int(np.searchsorted(price_grid, price - price_tol, side='left'))
                idx = min(max(idx, 0), price_grid.size - 1)
                sells[idx] -= qty
        return UniformDoubleAuction._net_orders(buys, sells)

    @staticmethod
    def _net_orders(buys: np.ndarray, sells: np.ndarray) -> np.ndarray:
        """Combine one participant's buy and sell quantities [kWh] per price level into one signed vector.

        A buy stands at every price up to its level and a sell at every price from its level, so a buy and a sell on
        the same level offset each other at that price only. A signed vector holds one of them per level, so in that
        case the net demand at each price is converted to the orders that give the same net demand.
        """
        if not np.any((buys > 0.0) & (sells > 0.0)):
            return buys - sells
        net = np.cumsum(buys[::-1])[::-1] - np.cumsum(sells)
        demand, supply = np.maximum(net, 0.0), np.maximum(-net, 0.0)
        return (demand - np.append(demand[1:], 0.0)) - (supply - np.insert(supply[:-1], 0, 0.0))

    def price_bounds(self, grid_min: float, grid_max: float) -> Tuple[float, float]:
        return (min(0.0, float(grid_min)), max(0.0, float(grid_max)))

    @staticmethod
    def _eligible_net_at_level(vec: np.ndarray, level_idx: int) -> float:
        """Net demand (+) or supply (-) a single building vector asked for at ``level_idx``."""
        wants = np.cumsum(np.maximum(vec, 0.0)[::-1])[::-1]
        offers = np.cumsum(np.maximum(-vec, 0.0))
        return float(wants[level_idx] - offers[level_idx])

    def clear(
        self,
        *,
        bids_by_building: Mapping[str, Sequence[Tuple[float, float]]],
        grid_import_prices: Mapping[str, float],
        grid_export_prices: Mapping[str, float],
        building_names: Sequence[str],
        time_step: int,
    ) -> MarketClearingResult:
        b_names = [str(name) for name in building_names]
        participants = self.resolve_participants(b_names)
        if not b_names or not participants:
            return MarketClearingResult.empty(b_names, list(participants.keys()))

        p_min = min((float(grid_export_prices.get(name, self.grid_export_price)) for name in b_names), default=0.0)
        p_max = max((float(grid_import_prices.get(name, 0.0)) for name in b_names), default=0.0)
        recorded_bids = {
            name: [(float(q), float(p)) for q, p in bids_by_building.get(name, ())]
            for name in b_names
        }
        if p_max < p_min - TOL:
            grid = np.zeros(0, dtype='float64')
            result = MarketClearingResult.empty(b_names, list(participants.keys()))
            result.bids_by_building = recorded_bids
            result.price_grid = grid
            result.demand_curve_kwh = np.zeros(0, dtype='float64')
            result.supply_curve_kwh = np.zeros(0, dtype='float64')
            return result

        price_grid = build_price_grid(p_max, step=self.price_step, export_price=p_min)
        building_vectors: Dict[str, np.ndarray] = {
            name: self._steps_to_grid_vector(bids_by_building.get(name, ()), price_grid)
            for name in b_names
        }
        participant_vectors: Dict[str, np.ndarray] = {}
        for pid, members in participants.items():
            if len(members) == 1:
                participant_vectors[pid] = building_vectors[members[0]]
                continue
            buys = np.zeros(price_grid.size, dtype='float64')
            sells = np.zeros(price_grid.size, dtype='float64')
            for name in members:
                buys += np.maximum(building_vectors[name], 0.0)
                sells += np.maximum(-building_vectors[name], 0.0)
            participant_vectors[pid] = self._net_orders(buys, sells)

        price, volume, p_quantities, demand, supply, level_idx = clear_price_grid(participant_vectors, price_grid)
        if price is None or volume <= TOL or level_idx is None:
            result = MarketClearingResult.empty(b_names, list(participants.keys()))
            result.bids_by_building = recorded_bids
            result.price_grid = price_grid
            result.demand_curve_kwh = demand
            result.supply_curve_kwh = supply
            return result

        b_quantities: Dict[str, float] = {}
        for pid, members in participants.items():
            q_pid = float(p_quantities.get(pid, 0.0))
            if len(members) == 1:
                b_quantities[members[0]] = q_pid
                continue
            if abs(q_pid) <= TOL:
                for name in members:
                    b_quantities[name] = 0.0
                continue
            same_side = []
            for name in members:
                net_b = self._eligible_net_at_level(building_vectors[name], level_idx)
                aligned = net_b if q_pid > 0.0 else -net_b
                same_side.append(max(aligned, 0.0))
            weight_sum = sum(same_side)
            if weight_sum > TOL:
                shares = [q_pid * (w / weight_sum) for w in same_side]
            else:
                shares = [q_pid / float(len(members)) for _ in members]
            drift = q_pid - sum(shares)
            if abs(drift) > 0.0:
                shares[0] += drift
            for name, q_b in zip(members, shares):
                b_quantities[name] = float(q_b)

        b_residual = sum(b_quantities.values())
        if abs(b_residual) > TOL and b_names:
            biggest = max(b_names, key=lambda key: abs(b_quantities[key]))
            b_quantities[biggest] -= b_residual

        b_prices = {name: float(price) for name in b_names}
        return MarketClearingResult(
            price=float(price),
            volume_kwh=float(volume),
            participant_quantities_kwh=p_quantities,
            building_quantities_kwh=b_quantities,
            building_prices=b_prices,
            bids_by_building=recorded_bids,
            price_grid=price_grid,
            demand_curve_kwh=demand,
            supply_curve_kwh=supply,
            level_index=level_idx,
        )

    def get_metadata(self) -> Dict[str, Any]:
        meta = super().get_metadata()
        meta['price_step'] = float(self.price_step)
        return meta


class CityLearnCommunityMarketService:
    """Runtime orchestrator for optional community settlement and peer-to-peer market clearing."""

    def __init__(self, env: "CityLearnEnv"):
        self.env = env
        self.enabled: bool = False
        self.mechanism_type: Optional[str] = None
        self.mechanism: Optional[MarketMechanism] = None
        self._bid_scales_kwh: Dict[str, float] = {}
        self._initial_buildings: List[Any] = []
        self._known_buildings: List[Any] = []
        self._scales_topology_version: int = -1
        self._had_dynamic_scale_mutation: bool = False
        self._current_contract: MarketClearingResult = MarketClearingResult.empty()
        self._auction_held_current_step: bool = False
        self._last_settled_clearing: Optional[MarketClearingResult] = None
        self._step_auction_records: List[Dict[str, Any]] = []

    @property
    def uses_bids(self) -> bool:
        return bool(self.enabled and self.mechanism is not None and self.mechanism.uses_bids)

    @property
    def is_settlement(self) -> bool:
        return bool(self.enabled and self.mechanism is not None and not self.mechanism.uses_bids)

    @property
    def current_contract(self) -> MarketClearingResult:
        return self._current_contract

    @property
    def last_settled_clearing(self) -> Optional[MarketClearingResult]:
        return self._last_settled_clearing

    @property
    def clearing_history(self) -> List[Dict[str, Any]]:
        """Detached step-by-step clearing and order-book history over executed intervals."""
        executed_end = max(min(int(getattr(self.env, 'time_step', 0) or 0), len(self._step_auction_records)), 0)
        return deepcopy(self._step_auction_records[:executed_end])

    def configure(self, *, enabled: bool, mechanism_type: Optional[str], mechanism: Optional[MarketMechanism]) -> None:
        self.enabled = bool(enabled)
        self.mechanism_type = mechanism_type
        self.mechanism = mechanism
        self._bid_scales_kwh = {}
        self._initial_buildings = []
        self._known_buildings = []
        self._scales_topology_version = -1
        self._had_dynamic_scale_mutation = False
        self.reset()

    def action_names(self) -> Tuple[str, ...]:
        if not self.uses_bids or self.mechanism is None:
            return ()
        return self.mechanism.action_names()

    def _collect_all_known_buildings(self, buildings: Sequence[Any]) -> List[Any]:
        by_name: Dict[str, Any] = {}
        for candidate in buildings:
            by_name[str(candidate.name)] = candidate
        for candidate in getattr(self.env, '_all_buildings', None) or ():
            by_name.setdefault(str(candidate.name), candidate)
        topology = getattr(self.env, '_topology_service', None)
        pool = getattr(topology, '_member_pool', None)
        if isinstance(pool, Mapping):
            for name, candidate in pool.items():
                by_name.setdefault(str(name), candidate)
        return list(by_name.values())

    def _known_building_names_from_schema(self, all_known_buildings: Sequence[Any]) -> List[str]:
        schema = getattr(self.env, 'schema', None)
        schema_buildings = schema.get('buildings') if isinstance(schema, Mapping) else None
        dynamic_targets: List[str] = []
        if isinstance(schema, Mapping):
            events = schema.get('topology_events')
            if isinstance(events, Sequence) and not isinstance(events, (str, bytes)):
                for ev_item in events:
                    if isinstance(ev_item, Mapping):
                        for field_key in ('member_id', 'target_member_id', 'source_member_id'):
                            val = ev_item.get(field_key)
                            if isinstance(val, str) and val.strip():
                                dynamic_targets.append(val.strip())
        return list(
            dict.fromkeys([
                *(list(schema_buildings) if isinstance(schema_buildings, Mapping) else []),
                *dynamic_targets,
                *(str(b.name) for b in all_known_buildings),
            ])
        )

    def initialize_buildings(self, buildings: Sequence[Any]) -> None:
        """Compute fixed, deterministic per-building bid quantity scales (kWh/step)."""
        self._initial_buildings = list(buildings)
        self._bid_scales_kwh = {}
        self._known_buildings = self._collect_all_known_buildings(buildings)
        self._scales_topology_version = int(getattr(self.env, 'topology_version', 0) or 0)
        self._had_dynamic_scale_mutation = False
        if self.mechanism is None:
            return
        known_names = self._known_building_names_from_schema(self._known_buildings)
        self.mechanism.validate_buildings(known_names)
        if not self.uses_bids:
            return
        fixed = self.mechanism.max_bid_quantity_kwh
        for building in self._known_buildings:
            if fixed is not None:
                self._bid_scales_kwh[str(building.name)] = float(fixed)
            else:
                self._bid_scales_kwh[str(building.name)] = self._estimate_building_exchange_limit_kwh(building)

    @staticmethod
    def _step_hours_for_building(building: Any) -> float:
        secs = getattr(building, 'seconds_per_time_step', None)
        try:
            secs_f = float(secs) if secs is not None else 3600.0
        except (TypeError, ValueError):
            secs_f = 3600.0
        if not math.isfinite(secs_f) or secs_f <= 0.0:
            secs_f = 3600.0
        return max(secs_f / 3600.0, 1.0e-6)

    @classmethod
    def _estimate_building_exchange_limit_kwh(cls, building: Any) -> float:
        step_hours = cls._step_hours_for_building(building)
        min_floor = 1.0 * step_hours
        fallback = 10.0 * step_hours
        try:
            low_bounds, high_bounds = building.estimate_observation_space_limits(
                include_all=True,
                periodic_normalization=False,
            )
            low_net = abs(float(low_bounds.get('net_electricity_consumption', 0.0)))
            high_net = abs(float(high_bounds.get('net_electricity_consumption', 0.0)))
            bound = max(low_net, high_net)
            if math.isfinite(bound) and bound > 0.0:
                return float(max(bound, min_floor))
        except Exception:
            pass
        return float(fallback)

    def bid_quantity_scale_kwh(self, building_name: str) -> float:
        scale = self._bid_scales_kwh.get(str(building_name))
        if scale is not None:
            return scale
        if self.mechanism is not None and self.mechanism.max_bid_quantity_kwh is not None:
            return float(self.mechanism.max_bid_quantity_kwh)
        candidates = list(self._known_buildings) + list(getattr(self.env, 'buildings', ()) or ())
        for building in candidates:
            if str(building.name) == str(building_name):
                computed = self._estimate_building_exchange_limit_kwh(building)
                self._bid_scales_kwh[str(building_name)] = computed
                return computed
        ref = candidates[0] if candidates else None
        step_hours = self._step_hours_for_building(ref) if ref is not None else 1.0
        return float(10.0 * step_hours)

    def max_community_exchange_kwh(self) -> float:
        all_buildings = self._collect_all_known_buildings(getattr(self.env, 'buildings', ()) or ())
        ref = all_buildings[0] if all_buildings else None
        step_hours = self._step_hours_for_building(ref) if ref is not None else 1.0
        min_floor = 1.0 * step_hours
        scales: Dict[str, float] = dict(self._bid_scales_kwh)
        for building in all_buildings:
            b_name = str(building.name)
            if b_name not in scales:
                scales[b_name] = self.bid_quantity_scale_kwh(b_name)
        if not scales:
            return float(100.0 * step_hours)
        total = sum(float(v) for v in scales.values())
        levels = max(int(getattr(self.mechanism, 'bid_levels', 1) or 1), 1)
        return float(max(total * levels, min_floor))

    def community_price_bounds(self) -> Tuple[float, float]:
        exp_p = float(getattr(self.mechanism, 'grid_export_price', 0.0) if self.mechanism is not None else 0.0)
        lo = min(0.0, exp_p)
        hi = max(0.0, exp_p)
        all_buildings = self._collect_all_known_buildings(getattr(self.env, 'buildings', ()) or ())
        for building in all_buildings:
            series = getattr(getattr(building, 'pricing', None), 'electricity_pricing', None)
            if series is None or len(series) == 0:
                continue
            arr = np.asarray(series, dtype='float64')
            finite = arr[np.isfinite(arr)]
            if finite.size > 0:
                lo = min(lo, float(np.min(finite)))
                hi = max(hi, float(np.max(finite)))
        if self.mechanism is not None:
            return self.mechanism.price_bounds(lo, hi)
        return float(lo), float(hi)

    def clear_terminal_state(self) -> None:
        """Clear pending step-ahead contract on terminal episode transition without running an extra auction."""
        buildings = getattr(self.env, 'buildings', None) or ()
        b_names = [str(b.name) for b in buildings]
        p_ids = list(self.mechanism.resolve_participants(b_names).keys()) if self.mechanism is not None and b_names else b_names
        self._current_contract = MarketClearingResult.empty(b_names, p_ids)
        self._auction_held_current_step = False

    def reset(self) -> None:
        if self.mechanism is not None:
            self.mechanism.reset()
        if self.uses_bids and (self._initial_buildings or getattr(self.env, '_all_buildings', None)):
            seed_buildings = self._initial_buildings or list(getattr(self.env, 'buildings', ()) or ())
            was_mutated = self._had_dynamic_scale_mutation
            self._bid_scales_kwh = {}
            self._known_buildings = self._collect_all_known_buildings(seed_buildings)
            self._scales_topology_version = int(getattr(self.env, 'topology_version', 0) or 0)
            self._had_dynamic_scale_mutation = False
            fixed = self.mechanism.max_bid_quantity_kwh if self.mechanism is not None else None
            for building in self._known_buildings:
                if fixed is not None:
                    self._bid_scales_kwh[str(building.name)] = float(fixed)
                else:
                    self._bid_scales_kwh[str(building.name)] = self._estimate_building_exchange_limit_kwh(building)
            if was_mutated:
                for building in self._known_buildings:
                    building.observation_space = building.estimate_observation_space()
        self.clear_terminal_state()
        self._last_settled_clearing = None
        self._step_auction_records = []

    def _find_building(self, building_name: str) -> Optional[Any]:
        target = str(building_name)
        for building in getattr(self.env, 'buildings', ()) or ():
            if str(building.name) == target:
                return building
        for building in self._known_buildings:
            if str(building.name) == target:
                return building
        return None

    def _next_bidding_step(self) -> int:
        t_cur = int(getattr(self.env, 'time_step', 0) or 0)
        if bool(getattr(self.env, 'terminated', False)):
            return max(t_cur, 0)
        return max(t_cur + 1, 0)

    def observation_values_for_building(self, building_name: str) -> Dict[str, float]:
        if not self.uses_bids:
            return {
                'market_cleared_price': 0.0,
                'market_cleared_quantity_kwh': 0.0,
                'market_next_grid_import_price': 0.0,
                'market_next_grid_export_price': 0.0,
                'market_last_clearing_price': 0.0,
                'market_last_clearing_volume_kwh': 0.0,
            }
        name = str(building_name)
        contract = self._current_contract
        cleared_price = (
            float(contract.building_prices.get(name, contract.price if contract.price is not None else 0.0))
            if contract.traded
            else 0.0
        )
        cleared_qty = float(contract.building_quantities_kwh.get(name, 0.0))
        b_obj = self._find_building(name)
        if b_obj is not None:
            next_imp, next_exp = self._grid_prices_at(b_obj, self._next_bidding_step())
        else:
            next_imp = 0.0
            next_exp = float(getattr(self.mechanism, 'grid_export_price', 0.0) if self.mechanism is not None else 0.0)
        prev = self._last_settled_clearing
        prev_price = float(prev.price) if prev is not None and prev.traded and prev.price is not None else 0.0
        prev_vol = float(prev.volume_kwh) if prev is not None else 0.0
        return {
            'market_cleared_price': cleared_price,
            'market_cleared_quantity_kwh': cleared_qty,
            'market_next_grid_import_price': float(next_imp),
            'market_next_grid_export_price': float(next_exp),
            'market_last_clearing_price': prev_price,
            'market_last_clearing_volume_kwh': prev_vol,
        }

    def district_observation_values(self) -> Dict[str, float]:
        if not self.uses_bids:
            return {
                'market_cleared_price': 0.0,
                'market_cleared_volume_kwh': 0.0,
                'market_last_clearing_price': 0.0,
                'market_last_clearing_volume_kwh': 0.0,
            }
        contract = self._current_contract
        cleared_price = float(contract.price) if contract.traded and contract.price is not None else 0.0
        cleared_vol = float(contract.volume_kwh) if contract.traded else 0.0
        prev = self._last_settled_clearing
        prev_price = float(prev.price) if prev is not None and prev.traded and prev.price is not None else 0.0
        prev_vol = float(prev.volume_kwh) if prev is not None else 0.0
        return {
            'market_cleared_price': cleared_price,
            'market_cleared_volume_kwh': cleared_vol,
            'market_last_clearing_price': prev_price,
            'market_last_clearing_volume_kwh': prev_vol,
        }

    def observation_meta(self) -> Dict[str, Any]:
        contract = self._current_contract
        next_imp_max = 0.0
        next_exp_min = float(getattr(self.mechanism, 'grid_export_price', 0.0) if self.mechanism is not None else 0.0)
        if self.uses_bids:
            buildings = list(getattr(self.env, 'buildings', ()) or ())
            t_bid = self._next_bidding_step()
            if buildings:
                pairs = [self._grid_prices_at(b, t_bid) for b in buildings]
                next_imp_max = max(p[0] for p in pairs)
                next_exp_min = min(p[1] for p in pairs)
        return {
            'enabled': bool(self.enabled),
            'type': self.mechanism_type,
            'uses_bids': bool(self.uses_bids),
            'cleared_price': contract.price if self.uses_bids and contract.traded else None,
            'cleared_volume_kwh': float(contract.volume_kwh) if self.uses_bids else 0.0,
            'next_grid_import_price': float(next_imp_max) if self.uses_bids else 0.0,
            'next_grid_export_price': float(next_exp_min) if self.uses_bids else 0.0,
        }

    def _grid_prices_at(self, building: Any, time_step: int) -> Tuple[float, float]:
        pricing_series = getattr(getattr(building, 'pricing', None), 'electricity_pricing', None)
        if pricing_series is not None and len(pricing_series) > 0:
            idx = min(max(int(time_step), 0), len(pricing_series) - 1)
            raw_imp = float(pricing_series[idx])
            imp = raw_imp if math.isfinite(raw_imp) else 0.0
        else:
            imp = 0.0
        exp = float(getattr(self.mechanism, 'grid_export_price', 0.0) if self.mechanism is not None else 0.0)
        return imp, exp

    def decode_building_bids(
        self,
        building_name: str,
        bid_actions: Optional[Mapping[str, float]],
        *,
        grid_import_price: float,
        grid_export_price: float,
    ) -> List[Tuple[float, float]]:
        """Convert normalized bid action dict into ``[(quantity_kwh, limit_price_eur_per_kwh), ...]``."""
        if not self.uses_bids or self.mechanism is None or not bid_actions:
            return []
        scale = self.bid_quantity_scale_kwh(building_name)
        spread = max(float(grid_import_price) - float(grid_export_price), 0.0)
        levels = self.mechanism.bid_levels
        decoded: List[Tuple[float, float]] = []
        if levels == 1:
            q_norm = float(np.clip(float(bid_actions.get('market_bid_quantity', 0.0)), -1.0, 1.0))
            p_norm = float(np.clip(float(bid_actions.get('market_bid_price', 0.0)), 0.0, 1.0))
            decoded.append((q_norm * scale, float(grid_export_price) + p_norm * spread))
        else:
            for level in range(1, levels + 1):
                q_norm = float(np.clip(float(bid_actions.get(f'market_bid_quantity_{level}', 0.0)), -1.0, 1.0))
                p_norm = float(np.clip(float(bid_actions.get(f'market_bid_price_{level}', 0.0)), 0.0, 1.0))
                decoded.append((q_norm * scale, float(grid_export_price) + p_norm * spread))
        if grid_import_price < grid_export_price:
            # No buyer pays more than the grid charges it.
            decoded = [(qty, float(grid_import_price) if qty > 0.0 else price) for qty, price in decoded]
        return decoded

    def clear_next_time_step(self, bid_actions_by_building: Mapping[str, Optional[Mapping[str, float]]]) -> Optional[MarketClearingResult]:
        """Run gate closure for the newly entered ``env.time_step`` (`t + 1`)."""
        if not self.uses_bids or self.mechanism is None:
            return None
        buildings = list(getattr(self.env, 'buildings', ()) or ())
        b_names = [str(b.name) for b in buildings]
        if not b_names:
            self._current_contract = MarketClearingResult.empty()
            self._auction_held_current_step = False
            return self._current_contract

        t_next = int(getattr(self.env, 'time_step', 0))
        cur_topo_ver = int(getattr(self.env, 'topology_version', 0) or 0)
        topo_changed = cur_topo_ver != self._scales_topology_version
        grid_import_prices: Dict[str, float] = {}
        grid_export_prices: Dict[str, float] = {}
        bids_by_building: Dict[str, List[Tuple[float, float]]] = {}
        scales_mutated = False
        for building in buildings:
            name = str(building.name)
            if name not in self._bid_scales_kwh or (topo_changed and self.mechanism.max_bid_quantity_kwh is None):
                new_scale = (
                    float(self.mechanism.max_bid_quantity_kwh)
                    if self.mechanism.max_bid_quantity_kwh is not None
                    else self._estimate_building_exchange_limit_kwh(building)
                )
                if self._bid_scales_kwh.get(name) != new_scale:
                    self._bid_scales_kwh[name] = new_scale
                    scales_mutated = True
        if topo_changed:
            self._scales_topology_version = cur_topo_ver
        if scales_mutated:
            self._had_dynamic_scale_mutation = True
            self._known_buildings = self._collect_all_known_buildings(buildings)
            for b_existing in self._known_buildings:
                b_existing.observation_space = b_existing.estimate_observation_space()
            entity_svc = getattr(self.env, '_entity_service', None)
            if entity_svc is not None:
                entity_svc.invalidate()
            rf = getattr(self.env, 'reward_function', None)
            if rf is not None:
                rf.env_metadata = self.env.get_metadata()
        for building in buildings:
            name = str(building.name)
            p_imp, p_exp = self._grid_prices_at(building, t_next)
            grid_import_prices[name] = p_imp
            grid_export_prices[name] = p_exp
            bids_by_building[name] = self.decode_building_bids(
                name,
                bid_actions_by_building.get(name),
                grid_import_price=p_imp,
                grid_export_price=p_exp,
            )

        result = self.mechanism.clear(
            bids_by_building=bids_by_building,
            grid_import_prices=grid_import_prices,
            grid_export_prices=grid_export_prices,
            building_names=b_names,
            time_step=t_next,
        )
        if not result.bids_by_building:
            result.bids_by_building = {
                name: [(float(q), float(p)) for q, p in bids_by_building.get(name, ())]
                for name in b_names
            }
        self._validate_clearing_result(result, b_names)
        self._current_contract = result
        self._auction_held_current_step = True
        return result

    @staticmethod
    def _validate_clearing_result(result: MarketClearingResult, building_names: Sequence[str]) -> None:
        if not isinstance(result, MarketClearingResult):
            raise TypeError(f'MarketMechanism.clear() must return MarketClearingResult, got {type(result).__name__}.')
        if result.price is not None and not math.isfinite(float(result.price)):
            raise ValueError(f'MarketMechanism.clear() returned non-finite clearing price {result.price!r}.')
        if result.building_prices and not all(math.isfinite(float(v)) for v in result.building_prices.values()):
            raise ValueError('MarketMechanism.clear() returned non-finite building_prices.')
        if not math.isfinite(float(result.volume_kwh)) or float(result.volume_kwh) < -TOL:
            raise ValueError(f'MarketMechanism.clear() returned invalid volume_kwh {result.volume_kwh!r}.')
        if float(result.volume_kwh) > TOL and result.price is None and not result.building_prices:
            raise ValueError('MarketMechanism.clear() returned positive volume_kwh without clearing price.')
        quantities = [float(result.building_quantities_kwh.get(str(name), 0.0)) for name in building_names]
        if not all(math.isfinite(q) for q in quantities):
            raise ValueError('MarketMechanism.clear() returned non-finite building quantities.')
        imbalance = sum(quantities)
        if abs(imbalance) > 1.0e-6:
            raise ValueError(
                f'MarketMechanism.clear() positions must balance to zero across active buildings, got sum={imbalance!r}.'
            )

    @staticmethod
    def _settle_team_mismatches(
        mismatches: np.ndarray,
        p_imp_vec: np.ndarray,
        p_exp_vec: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Pool opposing member mismatches within one multi-building participant without external P2P distortion."""
        pos = np.maximum(mismatches, 0.0)
        neg = np.maximum(-mismatches, 0.0)
        pos_sum = float(pos.sum())
        neg_sum = float(neg.sum())
        internal = min(pos_sum, neg_sum)
        int_in = pos * (internal / pos_sum) if pos_sum > TOL else np.zeros_like(pos)
        int_out = neg * (internal / neg_sum) if neg_sum > TOL else np.zeros_like(neg)
        grid_in = np.maximum(pos - int_in, 0.0)
        grid_out = np.maximum(neg - int_out, 0.0)
        p_int = 0.5 * (float(np.mean(p_imp_vec)) + float(np.mean(p_exp_vec)))
        internal_transfer_eur = (int_in - int_out) * p_int
        cost_vec = internal_transfer_eur + grid_in * p_imp_vec - grid_out * p_exp_vec
        return int_in, int_out, grid_in, grid_out, cost_vec

    def pooled_grid_only_cost_series(
        self,
        *,
        net_series_by_building: Mapping[str, np.ndarray],
        imp_price_by_building: Mapping[str, np.ndarray],
        export_price: float,
        active_mask_by_building: Optional[Mapping[str, np.ndarray]] = None,
        steps: int,
    ) -> Dict[str, np.ndarray]:
        """Compute per-building grid-only counterfactual cost series respecting multi-building participant meter pooling."""
        all_names = list(net_series_by_building.keys())
        out = {name: np.zeros(steps, dtype='float64') for name in all_names}
        if steps <= 0 or not all_names:
            return out
        participants = (
            self.mechanism.resolve_participants(all_names)
            if self.mechanism is not None
            else {name: [name] for name in all_names}
        )
        has_team = any(len(members) > 1 for members in participants.values())
        if not has_team:
            for name in all_names:
                net_vals = net_series_by_building[name][:steps]
                imp_p = imp_price_by_building[name][:steps]
                costs = np.clip(net_vals, 0.0, None) * imp_p - np.clip(-net_vals, 0.0, None) * float(export_price)
                if active_mask_by_building is not None and name in active_mask_by_building:
                    costs = np.where(active_mask_by_building[name][:steps], costs, 0.0)
                out[name] = costs
            return out

        for t in range(steps):
            if active_mask_by_building is not None:
                active_names = [n for n in all_names if bool(active_mask_by_building[n][t])]
            else:
                active_names = all_names
            if not active_names:
                continue
            step_participants = (
                self.mechanism.resolve_participants(active_names)
                if self.mechanism is not None
                else {n: [n] for n in active_names}
            )
            for members in step_participants.values():
                if len(members) == 1:
                    m = members[0]
                    e_m = float(net_series_by_building[m][t])
                    p_imp = float(imp_price_by_building[m][t])
                    out[m][t] = max(e_m, 0.0) * p_imp - max(-e_m, 0.0) * float(export_price)
                else:
                    e_vec = np.array([float(net_series_by_building[m][t]) for m in members], dtype='float64')
                    p_imp_vec = np.array([float(imp_price_by_building[m][t]) for m in members], dtype='float64')
                    p_exp_vec = np.full(len(members), float(export_price), dtype='float64')
                    _, _, _, _, cost_vec = self._settle_team_mismatches(e_vec, p_imp_vec, p_exp_vec)
                    for idx, m in enumerate(members):
                        out[m][t] = float(cost_vec[idx])
        return out

    def settle_current_time_step(self) -> List[Dict[str, Any]]:
        """Settle step ``t`` using the locked peer-to-peer contract ``(p*_t, q_{i,t})`` and grid residual."""
        env = self.env
        t = int(env.time_step)
        buildings = list(env.buildings)
        if not buildings or not self.uses_bids or self.mechanism is None:
            return []

        contract = self._current_contract
        b_names = [str(b.name) for b in buildings]
        building_by_name = {str(b.name): b for b in buildings}
        participants = self.mechanism.resolve_participants(b_names)

        net_by_name: Dict[str, float] = {}
        imp_price_by_name: Dict[str, float] = {}
        exp_price_by_name: Dict[str, float] = {}
        for building in buildings:
            name = str(building.name)
            raw_net = float(building.net_electricity_consumption[t])
            net_by_name[name] = raw_net if math.isfinite(raw_net) else 0.0
            p_imp, p_exp = self._grid_prices_at(building, t)
            imp_price_by_name[name] = p_imp
            exp_price_by_name[name] = p_exp

        rows_by_name: Dict[str, Dict[str, Any]] = {}
        step_backed: Dict[str, float] = {}
        for pid, members in participants.items():
            if len(members) == 1:
                name = members[0]
                e_b = net_by_name[name]
                q_b = float(contract.building_quantities_kwh.get(name, 0.0))
                p_clear = (
                    float(contract.building_prices.get(name, contract.price if contract.price is not None else 0.0))
                    if contract.traded
                    else 0.0
                )
                p_imp = imp_price_by_name[name]
                p_exp = exp_price_by_name[name]
                residual = e_b - q_b
                local_in = max(q_b, 0.0)
                local_out = max(-q_b, 0.0)
                grid_in = max(residual, 0.0)
                grid_out = max(-residual, 0.0)
                counterfactual = max(e_b, 0.0) * p_imp - max(-e_b, 0.0) * p_exp
                cost = local_in * p_clear - local_out * p_clear + grid_in * p_imp - grid_out * p_exp
                step_backed[name] = float(min(local_out, max(-e_b, 0.0)))
                rows_by_name[name] = {
                    'building': name,
                    'local_import_kwh': float(local_in),
                    'local_export_kwh': float(local_out),
                    'grid_import_kwh': float(grid_in),
                    'grid_export_kwh': float(grid_out),
                    'local_price': float(p_clear),
                    'local_buy_price': float(p_clear),
                    'local_sell_price': float(p_clear),
                    'operator_balance_eur': float(local_in * p_clear - local_out * p_clear),
                    'grid_import_price': float(p_imp),
                    'grid_export_price': float(p_exp),
                    'counterfactual_cost_eur': float(counterfactual),
                    'settled_cost_eur': float(cost),
                    'market_savings_eur': float(counterfactual - cost),
                }
            else:
                # Multi-building participant (aggregator/team): anchor each member to its cleared external P2P
                # share q_m, then pool opposing post-contract mismatches d_m = e_m - q_m internally across the team.
                q_shares = np.array([float(contract.building_quantities_kwh.get(m, 0.0)) for m in members], dtype='float64')
                if pid in contract.participant_quantities_kwh:
                    q_pid = float(contract.participant_quantities_kwh[pid])
                    drift = q_pid - float(q_shares.sum())
                    if abs(drift) > TOL and len(members) > 0:
                        q_shares[0] += drift
                else:
                    q_pid = float(q_shares.sum())

                e_vec = np.array([net_by_name[m] for m in members], dtype='float64')
                p_imp_vec = np.array([imp_price_by_name[m] for m in members], dtype='float64')
                p_exp_vec = np.array([exp_price_by_name[m] for m in members], dtype='float64')

                mismatches = e_vec - q_shares
                int_in_vec, int_out_vec, grid_in_vec, grid_out_vec, mismatch_cost_vec = self._settle_team_mismatches(
                    mismatches, p_imp_vec, p_exp_vec
                )
                _, _, _, _, counterfactual_vec = self._settle_team_mismatches(
                    e_vec, p_imp_vec, p_exp_vec
                )

                team_ext_sell = max(-q_pid, 0.0)
                team_net_export = max(-float(e_vec.sum()), 0.0)
                team_backed = min(team_ext_sell, team_net_export)
                phys_exports = np.maximum(-e_vec, 0.0)
                member_ext_sells = np.maximum(-q_shares, 0.0)
                # First credit each selling member up to its own realized physical export; attribute any
                # remaining team-backed export across physically exporting teammates up to their remaining export.
                direct_cap = np.minimum(member_ext_sells, phys_exports)
                direct_sum = float(direct_cap.sum())
                if team_backed <= TOL:
                    backed_vec = np.zeros(len(members), dtype='float64')
                elif direct_sum >= team_backed - TOL and direct_sum > TOL:
                    backed_vec = direct_cap * (team_backed / direct_sum)
                else:
                    backed_vec = direct_cap.copy()
                    rem_backed = max(team_backed - direct_sum, 0.0)
                    rem_cap = np.maximum(phys_exports - backed_vec, 0.0)
                    rem_cap_sum = float(rem_cap.sum())
                    if rem_backed > TOL and rem_cap_sum > TOL:
                        backed_vec += rem_cap * min(1.0, rem_backed / rem_cap_sum)

                for idx, name in enumerate(members):
                    p_imp = float(p_imp_vec[idx])
                    p_exp = float(p_exp_vec[idx])
                    ext_q = float(q_shares[idx])
                    p_clear_m = (
                        float(contract.building_prices.get(name, contract.price if contract.price is not None else 0.0))
                        if contract.traded
                        else 0.0
                    )
                    net_local = ext_q + float(int_in_vec[idx] - int_out_vec[idx])
                    local_in = max(net_local, 0.0)
                    local_out = max(-net_local, 0.0)
                    grid_in = float(grid_in_vec[idx])
                    grid_out = float(grid_out_vec[idx])
                    external_p2p_cost = ext_q * p_clear_m
                    internal_and_grid_cost = float(mismatch_cost_vec[idx])
                    internal_transfer_eur = internal_and_grid_cost - (grid_in * p_imp - grid_out * p_exp)
                    total_local_eur = external_p2p_cost + internal_transfer_eur
                    eff_price = (
                        abs(total_local_eur) / max(local_in, local_out)
                        if max(local_in, local_out) > TOL
                        else p_clear_m
                    )
                    cost = external_p2p_cost + internal_and_grid_cost
                    counterfactual = float(counterfactual_vec[idx])
                    step_backed[name] = float(backed_vec[idx])
                    rows_by_name[name] = {
                        'building': name,
                        'local_import_kwh': float(local_in),
                        'local_export_kwh': float(local_out),
                        'grid_import_kwh': float(grid_in),
                        'grid_export_kwh': float(grid_out),
                        'local_price': float(eff_price),
                        'local_buy_price': float(eff_price),
                        'local_sell_price': float(eff_price),
                        'operator_balance_eur': float(total_local_eur),
                        'grid_import_price': float(p_imp),
                        'grid_export_price': float(p_exp),
                        'counterfactual_cost_eur': float(counterfactual),
                        'settled_cost_eur': float(cost),
                        'market_savings_eur': float(counterfactual - cost),
                    }

        market_settlement: List[Dict[str, Any]] = []
        for name in b_names:
            row = rows_by_name[name]
            building_by_name[name].set_net_electricity_consumption_cost(row['settled_cost_eur'], time_step=t)
            market_settlement.append(row)

        step_traded = bool(contract.traded)
        if contract.price is not None:
            step_price = float(contract.price) if step_traded else 0.0
        elif step_traded and contract.building_prices:
            step_price = float(np.mean(list(contract.building_prices.values())))
        else:
            step_price = 0.0
        step_vol = float(contract.volume_kwh) if step_traded else 0.0
        step_record: Dict[str, Any] = {
            'time_step': int(t),
            'auction_held': bool(self._auction_held_current_step and t > 0),
            'traded': bool(step_traded),
            'clearing_price': float(step_price) if step_traded else None,
            'cleared_volume_kwh': float(step_vol),
            'backed_volume_kwh': float(sum(step_backed.values())),
            'backed_export_by_building_kwh': dict(step_backed),
            'participant_quantities_kwh': dict(contract.participant_quantities_kwh),
            'building_quantities_kwh': dict(contract.building_quantities_kwh),
            'building_prices': dict(contract.building_prices),
            'bids_by_building': {
                name: list(contract.bids_by_building.get(name, ()))
                for name in b_names
            },
            'price_grid': contract.price_grid.tolist(),
            'demand_curve_kwh': contract.demand_curve_kwh.tolist(),
            'supply_curve_kwh': contract.supply_curve_kwh.tolist(),
        }
        empty_placeholder = {
            'time_step': -1,
            'auction_held': False,
            'traded': False,
            'clearing_price': None,
            'cleared_volume_kwh': 0.0,
            'backed_volume_kwh': 0.0,
            'backed_export_by_building_kwh': {},
            'participant_quantities_kwh': {},
            'building_quantities_kwh': {},
            'building_prices': {},
            'bids_by_building': {},
            'price_grid': [],
            'demand_curve_kwh': [],
            'supply_curve_kwh': [],
        }
        if len(self._step_auction_records) == t:
            self._step_auction_records.append(step_record)
        elif len(self._step_auction_records) == t + 1:
            self._step_auction_records[t] = step_record
        else:
            del self._step_auction_records[t + 1:]
            if len(self._step_auction_records) < t:
                self._step_auction_records.extend(
                    [dict(empty_placeholder, time_step=idx) for idx in range(len(self._step_auction_records), t)]
                )
            self._step_auction_records.append(step_record)
        self._last_settled_clearing = contract

        env._last_community_market_settlement = market_settlement
        history = getattr(env, '_community_market_settlement_history', None)
        if history is not None:
            if len(history) == t:
                history.append(market_settlement)
            elif len(history) == t + 1:
                history[t] = market_settlement
            else:
                del history[t + 1:]
                if len(history) < t:
                    history.extend([[] for _ in range(t - len(history))])
                history.append(market_settlement)
        return market_settlement

    def auction_kpi_summary(self, building_names: Sequence[str]) -> Tuple[Dict[str, float], Dict[str, Optional[float]]]:
        """Return ``(backed_export_by_building, district_auction_kpis)`` over executed intervals."""
        executed_end = max(min(int(getattr(self.env, 'time_step', 0) or 0), len(self._step_auction_records)), 0)
        records = self._step_auction_records[:executed_end]
        by_building = {str(name): 0.0 for name in building_names}
        held_steps = 0
        cleared = 0
        price_sum = 0.0
        price_vol_sum = 0.0
        traded_vol = 0.0
        for rec in records:
            if bool(rec.get('auction_held', False)):
                held_steps += 1
            if bool(rec.get('traded', False)):
                cleared += 1
                step_price = float(rec.get('clearing_price') or 0.0)
                step_vol = float(rec.get('cleared_volume_kwh') or 0.0)
                price_sum += step_price
                price_vol_sum += step_price * step_vol
                traded_vol += step_vol
            for name, val in (rec.get('backed_export_by_building_kwh') or {}).items():
                if name in by_building:
                    by_building[name] += float(val)
        clearing_rate: Optional[float] = None if held_steps <= 0 else float(cleared) / float(held_steps)
        mean_price: Optional[float] = None if cleared <= 0 else price_sum / float(cleared)
        vwap: Optional[float] = None if traded_vol <= TOL else price_vol_sum / traded_vol
        district: Dict[str, Optional[float]] = {
            'clearing_rate_ratio': clearing_rate,
            'clearing_price_mean_eur_per_kwh': mean_price,
            'clearing_price_volume_weighted_eur_per_kwh': vwap,
            'traded_volume_total_kwh': traded_vol,
            'backed_export_total_kwh': float(sum(by_building.values())),
        }
        return by_building, district

    def get_metadata(self) -> Dict[str, Any]:
        kpis = {
            'community_local_traded_enabled': bool(getattr(self.env, 'community_market_kpi_local_traded_enabled', True)),
            'community_self_consumption_enabled': bool(getattr(self.env, 'community_market_kpi_self_consumption_enabled', True)),
        }
        if self.mechanism is None:
            return {
                'enabled': False,
                'type': None,
                'uses_bids': False,
                'attributes': {},
                'kpis': kpis,
            }
        attrs = self.mechanism.get_metadata()
        meta: Dict[str, Any] = {
            'enabled': bool(self.enabled),
            'type': self.mechanism_type,
            'uses_bids': bool(self.uses_bids),
            'attributes': attrs,
            'kpis': kpis,
        }
        if self.mechanism.uses_bids:
            meta['action_names'] = list(self.action_names())
            meta['bid_quantity_scale_kwh'] = dict(self._bid_scales_kwh)
        elif isinstance(self.mechanism, SettlementMechanism):
            meta.update(
                local_price_ratio_to_grid_import=attrs['local_price_ratio_to_grid_import'],
                grid_export_price=attrs['grid_export_price'],
                local_trading_enabled=attrs['local_trading_enabled'],
                settlement_version=attrs['settlement_version'],
                import_member_weights=attrs['import_member_weights'],
                matching_granularity=attrs['matching_granularity'],
            )
        return meta


__all__ = [
    'MARKET_OBSERVATION_NAMES',
    'MARKET_SHARED_OBSERVATION_NAMES',
    'CityLearnCommunityMarketService',
    'MarketClearingResult',
    'MarketMechanism',
    'SettlementMechanism',
    'UniformDoubleAuction',
    'build_price_grid',
    'clear_price_grid',
]
