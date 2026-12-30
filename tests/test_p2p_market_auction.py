# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Comprehensive verification of the CityLearn configurable P2P market architecture.

Covers:
1. Exact numerical parity of UniformDoubleAuction price-grid clearing and contractual
   settlement against the IEA EBC Annex 96 reference rules (volume maximization,
   minimum-|D - S| + midpoint tie-breaking, intra-participant buy-above-sell netting,
   pro-rata rationing, zero-sum conservation).
2. Single-call `env.step(actions)` step-ahead lifecycle (`q_{i,0} = 0`, gate closure
   after `next_time_step()`, `obs_{t+1}` exposure, `IndependentBalanceAudit`).
3. Phantom-sale stress test: financial buy-back penalty at `p_imp` while `provenance.py`
   preserves exact physical PV, grid and carbon conservation.
4. Multi-building aggregator `participants` with internal netting and pooled meter billing.
5. End-to-end cross-validation running Tim Diller's `MarginalValueAgent` (`BatteryDP` +
   `PriceForecaster` + 8-level stepped marginal-value bid curve) against a diverse
   opponent field (`RBCMarketPolicy`, `MinimumTariffAgent`, `NaiveSpotAgent`) on a
   heterogeneous PV-rich / storage-rich community.
6. `RBCMarketPolicy` `flat` vs `entity` parity, custom `MarketMechanism` plugin loading,
   `CostReward`, `evaluate_v2(include_business_as_usual=True)`, dynamic topology
   (`add_member` / `remove_member`) and `MultiCommunityEnv` portfolio aggregation.
"""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest

from citylearn.agents.baseline import BusinessAsUsualAgent, RBCMarketPolicy
from citylearn.citylearn import CityLearnEnv
from citylearn.internal.balance_audit import IndependentBalanceAudit
from citylearn.market import (
    TOL,
    MarketClearingResult,
    MarketMechanism,
    UniformDoubleAuction,
    build_price_grid,
    clear_price_grid,
)
from citylearn.multi_community import MultiCommunityEnv

ROOT = Path(__file__).resolve().parents[1]
PHASE_1_SCHEMA = ROOT / "data" / "datasets" / "citylearn_challenge_2022_phase_1" / "schema.json"
DYNAMIC_DEMO_SCHEMA = ROOT / "data" / "datasets" / "citylearn_three_phase_dynamic_topology_demo" / "schema.json"


# ---------------------------------------------------------------------------
# Reference Annex 96 clearing & settlement oracle (for randomized parity checks)
# ---------------------------------------------------------------------------

def _reference_annex96_clear(
    bids: Dict[str, np.ndarray],
    price_grid: np.ndarray,
) -> Tuple[Optional[float], float, Dict[str, float]]:
    """Verbatim reference implementation of Annex 96 discrete uniform double auction."""
    grid = np.asarray(price_grid, dtype=float)
    n = len(grid)
    names = list(bids.keys())
    if n == 0 or not names:
        return None, 0.0, {k: 0.0 for k in names}

    stacked = np.zeros((len(names), n), dtype=float)
    for i, name in enumerate(names):
        arr = np.asarray(bids[name], dtype=float).ravel()
        stacked[i, :min(n, arr.size)] = arr[:n]

    wants = np.cumsum(np.maximum(stacked, 0.0)[:, ::-1], axis=1)[:, ::-1]
    offers = np.cumsum(np.maximum(-stacked, 0.0), axis=1)
    net = wants - offers
    buys, sells = np.maximum(net, 0.0), np.maximum(-net, 0.0)
    buy_at = np.maximum(buys - np.append(buys[:, 1:], np.zeros((len(names), 1)), axis=1), 0.0)
    sell_at = np.maximum(sells - np.insert(sells[:, :-1], 0, 0.0, axis=1), 0.0)

    demand = np.cumsum(buy_at.sum(axis=0)[::-1])[::-1]
    supply = np.cumsum(sell_at.sum(axis=0))
    volume = np.minimum(demand, supply)

    best = float(volume.max())
    if best <= TOL:
        return None, 0.0, {k: 0.0 for k in names}

    tied = np.flatnonzero(volume >= best - TOL)
    gap = np.abs(demand[tied] - supply[tied])
    tied = tied[gap <= gap.min() + TOL]
    j = int(tied[len(tied) // 2])

    total_buy = float(demand[j])
    total_sell = float(supply[j])
    cleared = float(volume[j])
    buy_fill = cleared / total_buy if total_buy > TOL else 0.0
    sell_fill = cleared / total_sell if total_sell > TOL else 0.0

    quantities: Dict[str, float] = {}
    for i, name in enumerate(names):
        eligible_buy = float(buy_at[i, j:].sum())
        eligible_sell = float(sell_at[i, :j + 1].sum())
        quantities[name] = eligible_buy * buy_fill - eligible_sell * sell_fill

    residual = sum(quantities.values())
    if abs(residual) > TOL and names:
        biggest = max(names, key=lambda k: abs(quantities[k]))
        quantities[biggest] -= residual

    return float(grid[j]), cleared, quantities


# ---------------------------------------------------------------------------
# Custom mechanism plugin used to verify dynamic import & extensibility
# ---------------------------------------------------------------------------

class MidpointSplitAuction(MarketMechanism):
    """Custom bilateral-pool mechanism clearing at a configurable blend between export and import price."""

    uses_bids = True

    def __init__(self, *, price_blend: float = 0.5, bid_levels: int = 1, grid_export_price: float = 0.0, **kwargs):
        super().__init__(bid_levels=bid_levels, grid_export_price=grid_export_price, **kwargs)
        self.price_blend = float(price_blend)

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
        if not b_names:
            return MarketClearingResult.empty()
        p_min = min(float(grid_export_prices.get(b, self.grid_export_price)) for b in b_names)
        p_max = max(float(grid_import_prices.get(b, 0.0)) for b in b_names)
        p_clear = p_min + self.price_blend * max(p_max - p_min, 0.0)

        buys: Dict[str, float] = {}
        sells: Dict[str, float] = {}
        for name in b_names:
            net_q = 0.0
            for qty, limit_price in bids_by_building.get(name, ()):
                if qty > TOL and limit_price + TOL >= p_clear:
                    net_q += float(qty)
                elif qty < -TOL and limit_price - TOL <= p_clear:
                    net_q += float(qty)
            if net_q > TOL:
                buys[name] = net_q
            elif net_q < -TOL:
                sells[name] = -net_q

        total_buy = sum(buys.values())
        total_sell = sum(sells.values())
        volume = min(total_buy, total_sell)
        if volume <= TOL:
            return MarketClearingResult.empty(b_names)

        quantities = {name: 0.0 for name in b_names}
        for name, q in buys.items():
            quantities[name] = volume * (q / total_buy)
        for name, q in sells.items():
            quantities[name] = -volume * (q / total_sell)
        quantities[b_names[0]] -= sum(quantities.values())
        return MarketClearingResult(
            price=float(p_clear),
            volume_kwh=float(volume),
            participant_quantities_kwh=dict(quantities),
            building_quantities_kwh=dict(quantities),
            building_prices={name: float(p_clear) for name in b_names},
        )


# ---------------------------------------------------------------------------
# Synthetic dataset builder for controlled & heterogeneous P2P scenarios
# ---------------------------------------------------------------------------

DUCK_PRICES_24H = np.array([
    0.14, 0.12, 0.11, 0.10, 0.11, 0.14,
    0.20, 0.24, 0.22, 0.18, 0.14, 0.12,
    0.11, 0.11, 0.13, 0.18, 0.26, 0.34,
    0.36, 0.33, 0.28, 0.22, 0.18, 0.15,
], dtype=float)


def _write_synthetic_p2p_dataset(
    tmp_path: Path,
    *,
    building_specs: Sequence[Mapping[str, object]],
    n_steps: int = 96,
    community_market: Optional[Mapping[str, object]] = None,
    interface: str = "flat",
    central_agent: bool = False,
    reward_function: Optional[Mapping[str, object]] = None,
    prices: Optional[Sequence[float]] = None,
) -> Dict[str, object]:
    """Create a deterministic hourly dataset with configurable PV/BESS heterogeneity."""
    rows = n_steps + 1
    hours = (np.arange(rows) % 24) + 1
    day_types = ((np.arange(rows) // 24) % 7) + 1

    # Realistic bell-shaped daytime solar profile in W/kW (peaks at 850 W/kW at solar noon).
    hod = np.arange(rows) % 24
    solar_w_per_kw = np.maximum(0.0, np.sin((hod - 6.0) / 12.0 * np.pi)) ** 1.4 * 850.0
    solar_w_per_kw[(hod < 6) | (hod > 18)] = 0.0

    # Daily price profile with slight day-to-day factor variation (1.00, 1.08, 0.95, 1.05, ...).
    day_factors = np.array([1.00, 1.08, 0.94, 1.06, 1.02], dtype=float)
    if prices is not None:
        prices = np.asarray(prices, dtype=float)
        assert prices.size == rows
    else:
        prices = np.array(
            [round(float(DUCK_PRICES_24H[t % 24] * day_factors[(t // 24) % len(day_factors)]), 4) for t in range(rows)],
            dtype=float,
        )
    p1 = np.roll(prices, -1)
    p2 = np.roll(prices, -2)
    p3 = np.roll(prices, -3)
    p1[-1] = prices[-1]
    p2[-2:] = prices[-1]
    p3[-3:] = prices[-1]

    weather_df = pd.DataFrame({
        "outdoor_dry_bulb_temperature": 18.0 + 5.0 * np.sin((hod - 8.0) / 24.0 * 2.0 * np.pi),
        "outdoor_relative_humidity": np.full(rows, 55.0),
        "diffuse_solar_irradiance": solar_w_per_kw * 0.25,
        "direct_solar_irradiance": solar_w_per_kw * 0.85,
    })
    for col in list(weather_df.columns):
        base_vals = weather_df[col].to_numpy()
        for h in (1, 2, 3):
            idx_arr = np.minimum(np.arange(rows) + h, rows - 1)
            weather_df[f"{col}_predicted_{h}"] = base_vals[idx_arr]
    weather_df.to_csv(tmp_path / "weather.csv", index=False)

    pricing_df = pd.DataFrame({
        "electricity_pricing": prices,
        "electricity_pricing_predicted_1": p1,
        "electricity_pricing_predicted_2": p2,
        "electricity_pricing_predicted_3": p3,
    })
    pricing_df.to_csv(tmp_path / "pricing.csv", index=False)

    carbon_df = pd.DataFrame({
        "carbon_intensity": 0.18 + 0.12 * (1.0 - np.clip(solar_w_per_kw / 850.0, 0.0, 1.0)),
    })
    carbon_df.to_csv(tmp_path / "carbon_intensity.csv", index=False)

    buildings_cfg: Dict[str, object] = {}
    for idx, spec in enumerate(building_specs):
        name = str(spec["name"])
        load_series = np.asarray(spec["load_kwh"], dtype=float)
        if load_series.size == 1:
            load_series = np.full(rows, float(load_series.item()), dtype=float)
        assert load_series.size == rows
        solar_override = spec.get("solar_w_per_kw")
        b_solar = solar_w_per_kw if solar_override is None else np.asarray(solar_override, dtype=float)

        b_df = pd.DataFrame({
            "month": np.full(rows, 6, dtype=int),
            "hour": hours,
            "day_type": day_types,
            "daylight_savings_status": np.zeros(rows, dtype=int),
            "indoor_dry_bulb_temperature": np.full(rows, 22.0),
            "average_unmet_cooling_setpoint_difference": np.zeros(rows),
            "indoor_relative_humidity": np.full(rows, 50.0),
            "non_shiftable_load": load_series,
            "dhw_demand": np.zeros(rows),
            "cooling_demand": np.zeros(rows),
            "heating_demand": np.zeros(rows),
            "solar_generation": b_solar,
        })
        b_df.to_csv(tmp_path / f"{name}.csv", index=False)

        b_entry: Dict[str, object] = {
            "include": True,
            "type": "citylearn.building.Building",
            "energy_simulation": f"{name}.csv",
            "weather": "weather.csv",
            "pricing": str(spec.get("pricing_file", "pricing.csv")),
            "carbon_intensity": "carbon_intensity.csv",
            "inactive_observations": [],
            "inactive_actions": list(spec.get("inactive_actions", ())),
        }
        batt_cap = float(spec.get("battery_capacity_kwh", 0.0))
        batt_pow = float(spec.get("battery_power_kw", 0.0))
        if batt_cap > 0.0 and batt_pow > 0.0:
            eff = float(spec.get("battery_efficiency", 0.9025))
            b_entry["electrical_storage"] = {
                "type": "citylearn.energy_model.Battery",
                "autosize": False,
                "attributes": {
                    "capacity": batt_cap,
                    "nominal_power": batt_pow,
                    "efficiency": eff,
                    "initial_soc": float(spec.get("initial_soc", 0.35)),
                    "depth_of_discharge": 1.0,
                    "loss_coefficient": 0.0,
                    "capacity_loss_coefficient": 0.0,
                    "power_efficiency_curve": [[0.0, eff], [1.0, eff]],
                    "capacity_power_curve": [[0.0, 1.0], [1.0, 1.0]],
                    "discharge_power_curve": [[0.0, 1.0], [1.0, 1.0]],
                },
            }
        else:
            if "electrical_storage" not in b_entry["inactive_actions"]:
                b_entry["inactive_actions"].append("electrical_storage")

        pv_kw = float(spec.get("pv_nominal_power_kw", 0.0))
        if pv_kw > 0.0:
            b_entry["pv"] = {
                "type": "citylearn.energy_model.PV",
                "autosize": False,
                "attributes": {
                    "nominal_power": pv_kw,
                    "generation_mode": "per_kw",
                },
            }
        buildings_cfg[name] = b_entry

    schema: Dict[str, object] = {
        "root_directory": str(tmp_path),
        "random_seed": 42,
        "central_agent": bool(central_agent),
        "interface": str(interface),
        "seconds_per_time_step": 3600,
        "simulation_start_time_step": 0,
        "simulation_end_time_step": n_steps,
        "observations": {
            "hour": {"active": True, "shared_in_central_agent": True},
            "day_type": {"active": True, "shared_in_central_agent": True},
            "electricity_pricing": {"active": True, "shared_in_central_agent": True},
            "electricity_pricing_predicted_1": {"active": True, "shared_in_central_agent": True},
            "electricity_pricing_predicted_2": {"active": True, "shared_in_central_agent": True},
            "electricity_pricing_predicted_3": {"active": True, "shared_in_central_agent": True},
            "non_shiftable_load": {"active": True, "shared_in_central_agent": False},
            "solar_generation": {"active": True, "shared_in_central_agent": False},
            "net_electricity_consumption": {"active": True, "shared_in_central_agent": False},
            "electrical_storage_soc": {"active": True, "shared_in_central_agent": False},
        },
        "actions": {
            "electrical_storage": {"active": True},
        },
        "observation_bundles": {
            "entity_core_electrical": True,
            "entity_community_operational": True,
            "entity_forecasts_existing": True,
            "entity_forecasts_derived": True,
            "entity_market": True,
        },
        "reward_function": dict(
            reward_function or {
                "type": "citylearn.reward_function.CostReward",
                "attributes": {"scale": 1.0},
            }
        ),
        "buildings": buildings_cfg,
    }
    if community_market is not None:
        schema["community_market"] = deepcopy(dict(community_market))
    return schema


# ===========================================================================
# 1. Pure Mechanism & Annex 96 Clearing / Settlement Parity Tests
# ===========================================================================

def test_price_grid_and_uniform_double_auction_edge_cases():
    # Exact grid bounds: never exceeds import_price
    grid = build_price_grid(0.237, step=0.01, export_price=0.0)
    assert np.isclose(grid[0], 0.0)
    assert np.isclose(grid[-1], 0.23)
    assert len(grid) == 24

    grid_with_floor = build_price_grid(0.25, step=0.05, export_price=0.05)
    assert np.allclose(grid_with_floor, [0.05, 0.10, 0.15, 0.20, 0.25])

    # 1) Disjoint bids (no overlap): buyer <= 0.10, seller >= 0.15 -> no trade
    g = build_price_grid(0.30, step=0.05)
    b1 = np.zeros(len(g))
    b2 = np.zeros(len(g))
    b1[2] = 4.0    # buy 4 kWh up to 0.10
    b2[3] = -4.0   # sell 4 kWh down to 0.15
    p, vol, q, _, _, _ = clear_price_grid({"buyer": b1, "seller": b2}, g)
    assert p is None
    assert vol == 0.0
    assert q == {"buyer": 0.0, "seller": 0.0}

    # 2) Tied volume stretch [0.05 .. 0.25] with stepped EXCESS DEMAND below 0.20:
    # buyer A wants 4 kWh up to 0.25; buyer B wants 2 kWh up to 0.15; seller offers 4 kWh from 0.05.
    # Volume is 4 kWh across [0.05..0.25], but |D - S| is |6 - 4| = 2 on [0.05..0.15] and |4 - 4| = 0 on [0.20..0.25]
    # -> excess demand pushes clearing up into [0.20..0.25] (midpoint 0.25 of 2-element tie [0.20, 0.25])!
    b_a = np.zeros(len(g))
    b_b = np.zeros(len(g))
    b_s = np.zeros(len(g))
    b_a[5] = 4.0   # buy 4 kWh up to 0.25
    b_b[3] = 2.0   # buy 2 kWh up to 0.15
    b_s[1] = -4.0  # sell 4 kWh from 0.05
    p, vol, q, _, _, _ = clear_price_grid({"buyer_a": b_a, "buyer_b": b_b, "seller": b_s}, g)
    assert np.isclose(p, 0.25)
    assert np.isclose(vol, 4.0)
    assert np.isclose(q["buyer_a"], 4.0)
    assert np.isclose(q["buyer_b"], 0.0)
    assert np.isclose(q["seller"], -4.0)

    # 3) Tied volume stretch [0.05 .. 0.25] with stepped EXCESS SUPPLY above 0.10:
    # buyer wants 3 kWh up to 0.25; seller A offers 3 kWh from 0.05; seller B offers 2 kWh from 0.15.
    # Volume is 3 kWh across [0.05..0.25], |D - S| is 0 on [0.05, 0.10] and 2 on [0.15..0.25]
    # -> excess supply pulls clearing down into [0.05, 0.10] (index 1//2 -> 0.10)!
    b1 = np.zeros(len(g))
    s_a = np.zeros(len(g))
    s_b = np.zeros(len(g))
    b1[5] = 3.0    # buy 3 kWh up to 0.25
    s_a[1] = -3.0  # sell 3 kWh from 0.05
    s_b[3] = -2.0  # sell 2 kWh from 0.15
    p, vol, q, _, _, _ = clear_price_grid({"buyer": b1, "seller_a": s_a, "seller_b": s_b}, g)
    assert np.isclose(p, 0.10)
    assert np.isclose(vol, 3.0)
    assert np.isclose(q["buyer"], 3.0)
    assert np.isclose(q["seller_a"], -3.0)
    assert np.isclose(q["seller_b"], 0.0)

    # 4) Tied volume stretch [0.05, 0.10, 0.15, 0.20, 0.25] with constant |D - S| -> midpoint (0.15)
    b1 = np.zeros(len(g))
    b2 = np.zeros(len(g))
    b1[5] = 4.0    # buy 4 kWh up to 0.25
    b2[1] = -4.0   # sell 4 kWh from 0.05
    p, vol, q, _, _, _ = clear_price_grid({"buyer": b1, "seller": b2}, g)
    assert np.isclose(p, 0.15)
    assert np.isclose(vol, 4.0)

    # 5) Intra-participant buy-above-sell self-overlap netting:
    # Self-overlapping bidder bids +5 @ 0.25 and -3 @ 0.05. Net position:
    # +5 at 0.00, +2 on [0.05..0.25], -3 at 0.30. Against a seller of -2 @ 0.15,
    # must clear identically to the clean non-overlapping net bid and never self-trade.
    self_overlap = np.zeros(len(g))
    self_overlap[5] = 5.0
    self_overlap[1] = -3.0

    clean_equivalent = np.zeros(len(g))
    clean_equivalent[0] = 3.0   # extra +3 only at 0.00 -> total +5 at 0.00
    clean_equivalent[5] = 2.0   # +2 up to 0.25
    clean_equivalent[6] = -3.0  # -3 at 0.30

    counterparty = np.zeros(len(g))
    counterparty[3] = -2.0      # sell 2 from 0.15

    res_overlap = clear_price_grid({"p1": self_overlap, "p2": counterparty}, g)
    res_clean = clear_price_grid({"p1": clean_equivalent, "p2": counterparty}, g)
    assert res_overlap[0] == res_clean[0]
    assert np.isclose(res_overlap[1], res_clean[1])
    for key in ("p1", "p2"):
        assert np.isclose(res_overlap[2][key], res_clean[2][key], atol=1e-12)

    # Alone in the market, self_overlap must NEVER trade with itself!
    p_alone, vol_alone, q_alone, _, _, _ = clear_price_grid({"p1": self_overlap}, g)
    assert p_alone is None
    assert vol_alone == 0.0
    assert q_alone["p1"] == 0.0


def _clear_auction(bids, participants=None):
    names = list(bids)
    return UniformDoubleAuction(price_step=0.01, grid_export_price=0.04, bid_levels=2, participants=participants).clear(
        bids_by_building=bids,
        grid_import_prices=dict.fromkeys(names, 0.20),
        grid_export_prices=dict.fromkeys(names, 0.04),
        building_names=names,
        time_step=1,
    )


def _maximum_volume_kwh(bids, participants, price_grid):
    """Largest volume over the grid prices when each participant's orders are netted at each price."""
    owner = {name: pid for pid, members in (participants or {}).items() for name in members}
    volumes = []
    for price in price_grid:
        net = {}
        for name, steps in bids.items():
            pid = owner.get(name, name)
            stands = [q for q, limit in steps if (limit >= price - 1e-9 if q > 0.0 else limit <= price + 1e-9)]
            net[pid] = net.get(pid, 0.0) + sum(stands)
        volumes.append(min(sum(max(q, 0.0) for q in net.values()), sum(max(-q, 0.0) for q in net.values())))
    return max(volumes)


def test_buy_and_sell_orders_of_one_participant_on_one_price_level_offset_at_that_price_only():
    # Below 0.20 only member A's order stands, so the team buys from C.
    team = _clear_auction({"A": [(4.0, 0.20)], "B": [(-4.0, 0.20)], "C": [(-4.0, 0.04)]}, {"team": ["A", "B"]})
    assert team.volume_kwh == pytest.approx(4.0)
    assert team.price < 0.20
    assert team.building_quantities_kwh == pytest.approx({"A": 4.0, "B": 0.0, "C": -4.0})

    # Member A pays up to 0.20 for the energy of member E, so nothing is left for D, who pays up to 0.12.
    inside = _clear_auction(
        {"A": [(4.0, 0.20)], "B": [(-4.0, 0.20)], "E": [(-3.0, 0.04)], "D": [(3.0, 0.12)]}, {"team": ["A", "B", "E"]})
    assert inside.volume_kwh == 0.0

    # Below 0.20 the team wants 6 kWh and C offers 3 kWh. A and D share them by their orders, and B, whose order does
    # not stand there, sells nothing.
    rationed = _clear_auction(
        {"A": [(4.0, 0.20)], "B": [(-6.0, 0.20)], "D": [(2.0, 0.20)], "C": [(-3.0, 0.04)]}, {"team": ["A", "B", "D"]})
    assert rationed.price < 0.20
    assert rationed.building_quantities_kwh == pytest.approx({"A": 2.0, "B": 0.0, "D": 1.0, "C": -3.0})

    # Above 0.10 only the sell order of building A stands, so A sells to C.
    building = _clear_auction({"A": [(3.0, 0.10), (-3.0, 0.10)], "C": [(3.0, 0.20)]})
    assert building.volume_kwh == pytest.approx(3.0)
    assert building.price > 0.10
    assert building.building_quantities_kwh == pytest.approx({"A": -3.0, "C": 3.0})


def test_auction_clears_the_maximum_volume_for_random_orders_of_teams_and_buildings():
    rng = np.random.default_rng(20261222)
    for trial in range(300):
        names = [f"B{i}" for i in range(int(rng.integers(3, 6)))]
        participants = {"team": names[:2]} if trial % 2 else None
        bids = {
            name: [
                (float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 3.0)), 0.04 + 0.01 * int(rng.integers(0, 17)))
                for _ in range(2)
            ]
            for name in names
        }
        result = _clear_auction(bids, participants)

        assert result.volume_kwh == pytest.approx(
            _maximum_volume_kwh(bids, participants, result.price_grid), abs=1e-9), f"trial {trial}"
        assert sum(result.building_quantities_kwh.values()) == pytest.approx(0.0, abs=1e-9)
        if participants:
            team_kwh = sum(result.building_quantities_kwh[name] for name in names[:2])
            assert team_kwh == pytest.approx(result.participant_quantities_kwh["team"], abs=1e-9)


def test_randomized_parity_with_reference_annex96_clearing_and_pro_rata_rationing():
    rng = np.random.default_rng(20261213)
    for trial in range(60):
        p_imp = float(rng.uniform(0.08, 0.45))
        grid = build_price_grid(p_imp, step=0.01, export_price=0.0)
        n_participants = int(rng.integers(2, 12))
        bids = {
            f"P_{i}": rng.normal(loc=0.0, scale=3.5, size=len(grid)) * (rng.random(len(grid)) < 0.35)
            for i in range(n_participants)
        }
        p_city, vol_city, q_city, _, _, _ = clear_price_grid(bids, grid)
        p_ref, vol_ref, q_ref = _reference_annex96_clear(bids, grid)

        assert (p_city is None) == (p_ref is None), f"trial {trial}"
        if p_ref is not None:
            assert math.isclose(p_city, p_ref, rel_tol=0.0, abs_tol=1e-12)
        assert math.isclose(vol_city, vol_ref, rel_tol=0.0, abs_tol=1e-12)
        assert abs(sum(q_city.values())) <= 1e-11
        for k in bids:
            assert math.isclose(q_city[k], q_ref[k], rel_tol=0.0, abs_tol=1e-12)


# ===========================================================================
# 2. Step-Ahead Lifecycle, Contractual Settlement & Phantom-Sale Provenance
# ===========================================================================

def test_step_ahead_lifecycle_and_phantom_sale_provenance_conservation(tmp_path):
    """Verify:
    - t = 0 starts with q_{i,0} = 0 (grid-only settlement).
    - Bids submitted in step(actions_0) lock contract (p*_1, q_{i,1}) for t = 1 and appear in obs_1.
    - At t = 1, seller Building_1 commits a PHANTOM SALE: clears q_1 = -4 kWh at p*_1,
      but physically imports e_1 = +2 kWh instead of exporting!
    - Financial settlement charges Building_1 for 6 kWh at p_imp minus 4 kWh * p*_1
      (strict loss vs grid-only!), backed_export_kwh == 0, AND physical energy provenance
      has zero PV/grid/carbon balance residual!
    """
    specs = [
        # Building_1: pure consumer at t=1 (load=2 kWh, PV=0), yet will bid to SELL 4 kWh for t=1!
        {"name": "Building_1", "load_kwh": np.array([1.5, 2.0, 1.0, 1.0]), "pv_nominal_power_kw": 0.0},
        # Building_2: consumer at t=1 (load=5 kWh) and solar exporter at t=2 (load=1 kWh, large PV)
        {
            "name": "Building_2",
            "load_kwh": np.array([2.0, 5.0, 1.0, 2.0]),
            "pv_nominal_power_kw": 10.0,
            "solar_w_per_kw": np.array([0.0, 0.0, 600.0, 0.0]),  # 6.0 kWh PV at t=2 -> e_2 = -5.0 kWh
        },
    ]
    schema = _write_synthetic_p2p_dataset(
        tmp_path,
        building_specs=specs,
        n_steps=3,
        community_market={
            "enabled": True,
            "type": "uniform_double_auction",
            "attributes": {
                "price_step": 0.01,
                "bid_levels": 1,
                "grid_export_price": 0.02,
                "max_bid_quantity_kwh": 10.0,
            },
        },
    )
    env = CityLearnEnv(schema, physics_invariant_checks=True)
    obs0, _ = env.reset()

    b1_names = env.observation_names[0]
    b2_names = env.observation_names[1]
    assert env.action_names[0] == ["market_bid_quantity", "market_bid_price"]
    assert env.action_names[1] == ["market_bid_quantity", "market_bid_price"]

    # At t = 0 after reset, cleared price and quantity must be 0.0
    assert obs0[0][b1_names.index("market_cleared_price")] == pytest.approx(0.0)
    assert obs0[0][b1_names.index("market_cleared_quantity_kwh")] == pytest.approx(0.0)

    with IndependentBalanceAudit(env) as audit:
        # Step 0 (t=0 -> t=1):
        # Building_1 submits PHANTOM SELL bid for t=1: -4.0 kWh (-0.4 * 10) at normalized price 0.25
        # Building_2 submits BUY bid for t=1: +4.0 kWh (+0.4 * 10) at normalized price 0.75
        obs1, rewards0, terminated, truncated, _ = env.step([
            [-0.4, 0.25],
            [0.4, 0.75],
        ])
        assert not (terminated or truncated)

        # Step 0 settled on grid alone (q_{i,0} = 0): CostReward == -grid_cost_0
        p_imp_0 = float(env.buildings[0].pricing.electricity_pricing[0])
        assert rewards0[0] == pytest.approx(-1.5 * p_imp_0, abs=1e-7)
        assert rewards0[1] == pytest.approx(-2.0 * p_imp_0, abs=1e-7)

        # obs_1 must expose the locked t=1 contract (q_1 = -4.0, q_2 = +4.0, 0.02 < p*_1 < p_imp_1)
        p_imp_1 = float(env.buildings[0].pricing.electricity_pricing[1])
        p_clear_1 = float(obs1[0][b1_names.index("market_cleared_price")])
        assert 0.02 < p_clear_1 < p_imp_1
        assert obs1[0][b1_names.index("market_cleared_quantity_kwh")] == pytest.approx(-4.0, abs=1e-6)
        assert obs1[1][b2_names.index("market_cleared_quantity_kwh")] == pytest.approx(4.0, abs=1e-6)
        assert obs1[1][b2_names.index("market_cleared_price")] == pytest.approx(p_clear_1, abs=1e-7)
        # Settled t=0 had no trade, so last_clearing_price in obs_1 is still 0.0
        assert obs1[0][b1_names.index("market_last_clearing_price")] == pytest.approx(0.0)

        # Step 1 (t=1 -> t=2):
        # Physically at t=1: Building_1 has e_1 = +2.0 kWh (phantom seller!), Building_2 has e_2 = +5.0 kWh.
        # Simultaneously submit backed bids for t=2: Building_1 buys +1.0 kWh @ 0.9, Building_2 sells -4.0 kWh @ 0.1.
        obs2, rewards1, _, _, _ = env.step([
            [0.1, 0.9],
            [-0.4, 0.1],
        ])

        # Verify exact contractual financial settlement at t=1!
        # Building_1: e_1 = +2.0, q_1 = -4.0 -> r_1 = e_1 - q_1 = +6.0 kWh bought from grid at p_imp_1!
        expected_bill_b1 = p_clear_1 * (-4.0) + p_imp_1 * 6.0
        grid_only_b1 = p_imp_1 * 2.0
        assert expected_bill_b1 > grid_only_b1  # Phantom seller strictly loses money!
        assert env.buildings[0].net_electricity_consumption_cost[1] == pytest.approx(expected_bill_b1, abs=1e-7)
        assert rewards1[0] == pytest.approx(-expected_bill_b1, abs=1e-7)

        # Building_2: e_2 = +5.0, q_2 = +4.0 -> r_2 = +1.0 kWh from grid + 4.0 kWh at p*_1
        expected_bill_b2 = p_clear_1 * 4.0 + p_imp_1 * 1.0
        assert env.buildings[1].net_electricity_consumption_cost[1] == pytest.approx(expected_bill_b2, abs=1e-7)
        assert rewards1[1] == pytest.approx(-expected_bill_b2, abs=1e-7)

        # obs_2 must expose settled t=1 summary in market_last_clearing_*
        assert obs2[0][b1_names.index("market_last_clearing_price")] == pytest.approx(p_clear_1, abs=1e-6)
        assert obs2[0][b1_names.index("market_last_clearing_volume_kwh")] == pytest.approx(4.0, abs=1e-6)

        # Finish final step t=2 -> t=3 (where Building_2 physically exports 5 kWh and backs its 1 kWh sale!)
        env.step([[0.0, 0.0], [0.0, 0.0]])
        audit_report = audit.finish()

    assert audit_report["status"] == "pass", audit_report

    # Physical provenance MUST hold with zero residual despite phantom sale at t=1!
    prov_members, prov_district = env._provenance_service.summary()
    assert abs(float(prov_district["pv_balance_residual_kwh"])) <= 1e-9
    assert abs(float(prov_district["grid_balance_residual_kwh"])) <= 1e-9
    assert abs(float(prov_district["carbon_balance_residual_kgco2"])) <= 1e-9
    # At t=1 neither building exported physically; at t=2 Building_1 imported 1 kWh while Building_2 exported 5 kWh -> 1 kWh physical peer trade!
    assert float(prov_members["Building_1"]["local_import_kwh"]) == pytest.approx(1.0, abs=1e-7)
    assert float(prov_members["Building_1"]["local_export_kwh"]) == pytest.approx(0.0, abs=1e-9)
    assert float(prov_members["Building_2"]["local_export_kwh"]) == pytest.approx(1.0, abs=1e-7)

    kpis = env.evaluate_v2(include_business_as_usual=True)
    d_kpis = dict(
        zip(
            kpis.loc[kpis["level"] == "district", "cost_function"],
            kpis.loc[kpis["level"] == "district", "value"],
        )
    )
    b1_kpis = dict(
        zip(
            kpis.loc[kpis["name"] == "Building_1", "cost_function"],
            kpis.loc[kpis["name"] == "Building_1", "value"],
        )
    )
    b2_kpis = dict(
        zip(
            kpis.loc[kpis["name"] == "Building_2", "cost_function"],
            kpis.loc[kpis["name"] == "Building_2", "value"],
        )
    )
    # Both held step-ahead auctions cleared (t=1 with 4 kWh, t=2 with 1 kWh -> 2/2 = 1.0; non-auctioned t=0 excluded)
    assert d_kpis["district_community_market_clearing_rate_ratio"] == pytest.approx(1.0, abs=1e-9)
    assert d_kpis["district_community_market_traded_volume_total_kwh"] == pytest.approx(5.0, abs=1e-7)
    # Backed export: Building_1 exported 0 kWh at t=1 (phantom sale -> 0 backed!), Building_2 backed 1 kWh at t=2!
    assert b1_kpis["building_community_market_backed_export_total_kwh"] == pytest.approx(0.0, abs=1e-9)
    assert b2_kpis["building_community_market_backed_export_total_kwh"] == pytest.approx(1.0, abs=1e-7)
    assert d_kpis["district_community_market_backed_export_total_kwh"] == pytest.approx(1.0, abs=1e-7)
    assert abs(d_kpis["district_cost_community_market_operator_balance_total_eur"]) <= 1e-8


# ===========================================================================
# 3. Multi-Building Aggregator `participants` Internal Netting & Pooled Billing
# ===========================================================================

def test_multi_building_participants_internal_netting_and_pooled_settlement(tmp_path):
    """When `participants={'team_alpha': ['Building_1', 'Building_2']}`:
    - Building_1 (PV exporter: e_1 = -3 kWh) and Building_2 (consumer: e_2 = +2 kWh) form `team_alpha`
      with pooled physical net e_team = -1 kWh.
    - Building_1 bids -3 kWh @ 0.10, Building_2 bids +2 kWh @ 0.90 -> internal netting leaves `team_alpha`
      offering only -1 kWh externally!
    - Unclaimed `Building_3` (e_3 = +1 kWh) bids +1 kWh @ 0.90 -> external market clears 1 kWh between
      `team_alpha` (q_team = -1 kWh) and `Building_3` (q_3 = +1 kWh).
    - In settlement, `team_alpha`'s pooled bill equals `p* * (-1.0) + 0.0` (since e_team - q_team == 0!),
      avoiding paying p_imp on Building_2's 2 kWh covered internally by Building_1!
    """
    specs = [
        {
            "name": "Building_1",
            "load_kwh": np.array([1.0, 1.0, 1.0]),
            "pv_nominal_power_kw": 4.0,
            "solar_w_per_kw": np.array([0.0, 1000.0, 0.0]),  # 4 kWh PV at t=1 -> e_1 = -3.0 kWh
        },
        {
            "name": "Building_2",
            "load_kwh": np.array([1.0, 2.0, 1.0]),
            "pv_nominal_power_kw": 0.0,  # e_2 = +2.0 kWh at t=1
        },
        {
            "name": "Building_3",
            "load_kwh": np.array([1.0, 1.0, 1.0]),
            "pv_nominal_power_kw": 0.0,  # e_3 = +1.0 kWh at t=1
        },
    ]
    schema = _write_synthetic_p2p_dataset(
        tmp_path,
        building_specs=specs,
        n_steps=2,
        community_market={
            "enabled": True,
            "type": "uniform_double_auction",
            "attributes": {
                "price_step": 0.01,
                "bid_levels": 1,
                "grid_export_price": 0.0,
                "participants": {"team_alpha": ["Building_1", "Building_2"]},
                "max_bid_quantity_kwh": 10.0,
            },
        },
    )
    env = CityLearnEnv(schema, physics_invariant_checks=True)
    env.reset()

    with IndependentBalanceAudit(env) as audit:
        # At t=0, submit bids for t=1:
        # Building_1: -3 kWh @ 0.10; Building_2: +2 kWh @ 0.90; Building_3: +1 kWh @ 0.90
        obs1, _, _, _, _ = env.step([
            [-0.3, 0.10],
            [0.2, 0.90],
            [0.1, 0.90],
        ])
        names = env.observation_names
        q1 = obs1[0][names[0].index("market_cleared_quantity_kwh")]
        q2 = obs1[1][names[1].index("market_cleared_quantity_kwh")]
        q3 = obs1[2][names[2].index("market_cleared_quantity_kwh")]
        p_clear = obs1[2][names[2].index("market_cleared_price")]

        # External volume MUST be 1.0 kWh (not 3.0 kWh!), because team_alpha netted +2 against -3 internally!
        assert q1 + q2 == pytest.approx(-1.0, abs=1e-7)
        assert q3 == pytest.approx(1.0, abs=1e-7)
        assert p_clear > 0.0

        # Execute t=1 -> t=2
        env.step([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        audit_report = audit.finish()

    # Pooled bill for team_alpha at t=1: e_team = (-3 + 2) = -1, q_team = -1 -> residual = 0 -> bill = -p_clear * 1.0!
    team_bill_t1 = (
        env.buildings[0].net_electricity_consumption_cost[1]
        + env.buildings[1].net_electricity_consumption_cost[1]
    )
    b3_bill_t1 = env.buildings[2].net_electricity_consumption_cost[1]
    assert team_bill_t1 == pytest.approx(-p_clear * 1.0, abs=1e-7)
    assert b3_bill_t1 == pytest.approx(p_clear * 1.0, abs=1e-7)
    assert audit_report["status"] == "pass", audit_report


# ===========================================================================
# 4. End-to-End Cross-Validation with Tim Diller's `MarginalValueAgent`
#    (`BatteryDP` + `PriceForecaster` + 8-step Marginal Value Curve)
#    Competing Against a Diverse Field on Heterogeneous PV/Storage Stock
# ===========================================================================

class _PortedPriceForecaster:
    """Port of Tim Diller's `PriceForecaster` from `annex_96_p2p/agents/advanced/_advanced_common.py`."""

    def __init__(self, prior_share: float = 0.5, alpha: float = 0.3):
        self.alpha = alpha
        self.share = np.full(24, float(prior_share))
        self.cleared = np.ones(24)
        self.seen = np.zeros(24, dtype=int)
        self.seen_cleared = np.zeros(24, dtype=int)
        self.last: Optional[Tuple[int, int, float]] = None
        self.hour = 0
        self.factor = 1.0

    def observe(self, timestep: int, hour0: int, grid_import_price: float, last_price: float, last_vol: float) -> None:
        if self.last is not None and self.last[0] == timestep - 1:
            _, h, grid = self.last
            ok = last_price > 1e-9 and last_vol > 1e-9 and grid > 1e-9
            a = 1.0 if self.seen[h] == 0 else self.alpha
            self.cleared[h] += a * (float(ok) - self.cleared[h])
            self.seen[h] += 1
            if ok:
                a_c = 1.0 if self.seen_cleared[h] == 0 else self.alpha
                self.share[h] += a_c * (min(last_price / grid, 1.0) - self.share[h])
                self.seen_cleared[h] += 1
        self.last = (timestep, hour0, grid_import_price)
        self.hour = hour0
        self.factor = grid_import_price / max(float(DUCK_PRICES_24H[hour0]), 1e-6)

    def grid(self, ahead: np.ndarray) -> np.ndarray:
        return DUCK_PRICES_24H[(self.hour + np.asarray(ahead)) % 24] * self.factor

    def clearing(self, ahead: np.ndarray) -> np.ndarray:
        return self.share[(self.hour + np.asarray(ahead)) % 24] * self.grid(ahead)

    def buy_price(self, ahead: np.ndarray) -> np.ndarray:
        q = self.cleared[(self.hour + np.asarray(ahead)) % 24]
        return q * self.clearing(ahead) + (1.0 - q) * self.grid(ahead)

    def sell_price(self, ahead: np.ndarray) -> np.ndarray:
        q = self.cleared[(self.hour + np.asarray(ahead)) % 24]
        return q * self.clearing(ahead)


class _PortedBatteryDP:
    """Verbatim port of Tim Diller's `BatteryDP` backward dynamic programming solver."""

    LEVELS = 81
    UNREACHABLE = 1e6

    def __init__(self, capacity: float, power: float, eta: float = 0.95):
        self.levels = np.linspace(0.0, capacity, self.LEVELS)
        stored = self.levels[None, :] - self.levels[:, None]
        self.meter = np.where(stored > 0, stored / eta, stored * eta)
        self.blocked = np.abs(self.meter) > power + 1e-9

    def costs(self, starts: np.ndarray, net: np.ndarray, buy: np.ndarray, sell: np.ndarray, terminal: float) -> np.ndarray:
        end = int(np.argmin(np.abs(self.levels - terminal)))
        value = np.full(self.LEVELS, self.UNREACHABLE)
        value[end] = 0.0
        for t in range(len(net) - 1, -1, -1):
            flow = net[t] + self.meter
            step = np.where(flow > 0, buy[t] * flow, sell[t] * flow)
            step[self.blocked] = self.UNREACHABLE
            value = np.min(step + value[None, :], axis=1)
        return np.interp(starts, self.levels, value)


class _PortedMarginalValueController:
    """Port of Tim Diller's `MarginalValueAgent` (`agents/advanced/_marginal_value.py`) to CityLearn.

    Uses only causal per-building observations (`t - 1` realized load/PV learned per hour of day,
    current SOC, current/next grid price, and public `market_last_clearing_*` + `market_cleared_quantity_kwh`),
    solves `BatteryDP` over a 30-hour horizon to price 3 charging and 3 discharging marginal-value slices
    plus base need into `bid_levels = 8` CityLearn bid actions, and dispatches the battery at `t`
    to track the cleared contract `q_{i,t}`!
    """

    HORIZON = 30
    TERMINAL = 0.5
    DELTA = 0.01
    STEPS = 3
    ETA = 0.95

    def __init__(self, env: CityLearnEnv, claimed_buildings: Sequence[str]):
        self.env = env
        self.claimed = set(claimed_buildings)
        self.forecaster = _PortedPriceForecaster()
        self.load_by_hour: Dict[str, Dict[int, float]] = {b: {} for b in self.claimed}
        self.pv_by_hour: Dict[str, Dict[int, float]] = {b: {} for b in self.claimed}
        self.solvers: Dict[str, _PortedBatteryDP] = {}
        self.bid_levels = int(env.community_market_mechanism.bid_levels)

    def act_for_buildings(self, observations: List[List[float]]) -> Dict[str, List[float]]:
        t = int(self.env.time_step)
        out: Dict[str, List[float]] = {}
        observed_public = False

        for idx, building in enumerate(self.env.buildings):
            b_name = building.name
            if b_name not in self.claimed:
                continue
            names = self.env.observation_names[idx]
            obs_map = dict(zip(names, observations[idx]))

            hour0 = (int(round(obs_map["hour"])) - 1) % 24
            p_imp_now = float(obs_map["electricity_pricing"])
            p_imp_next = float(obs_map.get("market_next_grid_import_price", p_imp_now))
            p_exp_next = float(obs_map.get("market_next_grid_export_price", 0.0))
            last_p = float(obs_map.get("market_last_clearing_price", 0.0))
            last_v = float(obs_map.get("market_last_clearing_volume_kwh", 0.0))
            if not observed_public:
                self.forecaster.observe(t, hour0, p_imp_now, last_p, last_v)
                observed_public = True

            # Record causal settled t - 1 load and PV at previous hour
            prev_load = float(obs_map.get("non_shiftable_load", 0.0))
            prev_pv = float(obs_map.get("solar_generation", 0.0))
            if t > 0:
                prev_h = (hour0 - 1) % 24
                self.load_by_hour[b_name][prev_h] = prev_load
                self.pv_by_hour[b_name][prev_h] = prev_pv

            cap = float(building.electrical_storage.capacity or 0.0)
            power = float(building.electrical_storage.nominal_power or 0.0)
            soc_frac = float(obs_map.get("electrical_storage_soc", 0.0))
            soc_kwh = soc_frac * cap

            # 1) Equipment dispatch for current step t: track cleared P2P position q_{i,t} + causal net need
            q_cleared_t = float(obs_map.get("market_cleared_quantity_kwh", 0.0))
            est_load_t = self.load_by_hour[b_name].get(hour0, prev_load if t > 0 else 1.2)
            est_pv_t = self.pv_by_hour[b_name].get(hour0, prev_pv)
            passive_net_t = est_load_t - est_pv_t
            bess_cmd = 0.0
            if cap > 0.0 and power > 0.0:
                # Target net draw = q_cleared_t when market cleared, else self-consume PV surplus / cover dear load
                if abs(q_cleared_t) > 1e-6:
                    desired_bess_kwh = q_cleared_t - passive_net_t
                elif p_imp_now >= 0.24 and passive_net_t > 0.0:
                    desired_bess_kwh = -passive_net_t
                elif passive_net_t < 0.0:
                    desired_bess_kwh = -passive_net_t
                else:
                    desired_bess_kwh = 0.0
                bess_cmd = float(np.clip(desired_bess_kwh / power, -1.0, 1.0))

            # 2) Build stepped marginal-value bid curve for step t + 1 (at most 1 + 2*STEPS = 7 <= 8 steps)
            ahead = np.arange(1, self.HORIZON + 1)
            net_horizon = np.array([
                self.load_by_hour[b_name].get((hour0 + int(k)) % 24, est_load_t)
                - self.pv_by_hour[b_name].get((hour0 + int(k)) % 24, 0.0)
                for k in ahead
            ], dtype=float)
            need_next = float(net_horizon[0])

            # Base need step: buy inelastic demand up to grid price, offer PV surplus from export floor
            steps_kwh_price: List[Tuple[float, float]] = []
            if abs(need_next) > 1e-6:
                steps_kwh_price.append((need_next, p_imp_next if need_next > 0.0 else 0.01))

            if cap > 0.0 and power > 0.0:
                # Projected SOC at start of t + 1 after executing bess_cmd at t
                meter_t = bess_cmd * power
                stored_delta = meter_t * self.ETA if meter_t >= 0.0 else meter_t / self.ETA
                soc_next = float(np.clip(soc_kwh + stored_delta, 0.0, cap))

                dp = self.solvers.get(b_name)
                if dp is None:
                    dp = self.solvers[b_name] = _PortedBatteryDP(cap, power, eta=self.ETA)
                delta = self.DELTA * cap
                up = power * self.ETA / self.STEPS
                down = power / self.ETA / self.STEPS
                pts = [soc_next - delta, soc_next, soc_next + delta]
                pts += [soc_next + k * up for k in range(1, self.STEPS + 1)]
                pts += [soc_next - k * down for k in range(1, self.STEPS + 1)]
                points = np.unique(np.round(np.clip(pts, 0.0, cap), 6))
                buy_h = self.forecaster.buy_price(ahead + 1)
                sell_h = self.forecaster.sell_price(ahead + 1)
                costs = dp.costs(points, net_horizon, buy_h, sell_h, self.TERMINAL * cap)
                ok = np.isfinite(costs)
                points, costs = points[ok], costs[ok]
                if len(points) >= 2:
                    worth = (costs[:-1] - costs[1:]) / np.diff(points)
                    for a, b, v in zip(points[:-1], points[1:], worth):
                        # Skip tiny +/-DELTA finite-difference probe slices around soc_next; bid the STEPS slices
                        slice_kwh = float(b - a)
                        if slice_kwh <= 1.5 * delta + 1e-6:
                            continue
                        if a >= soc_next - 1e-9:
                            limit_eur = float(np.clip(v * self.ETA, 0.0, p_imp_next))
                            steps_kwh_price.append((slice_kwh / self.ETA, limit_eur))
                        elif b <= soc_next + 1e-9:
                            limit_eur = float(np.clip(v / self.ETA, 0.01, p_imp_next))
                            steps_kwh_price.append((-(slice_kwh * self.ETA), limit_eur))

            # Encode steps into CityLearn normalized bid actions [q_1, p_1, ..., q_K, p_K]
            scale = self.env._community_market_service.bid_quantity_scale_kwh(b_name)
            spread = max(p_imp_next - p_exp_next, 1e-6)
            act_names = self.env.action_names[idx]
            act_vec: List[float] = []
            if "electrical_storage" in act_names:
                act_vec.append(bess_cmd)
            for level in range(self.bid_levels):
                if level < len(steps_kwh_price):
                    q_kwh, p_eur = steps_kwh_price[level]
                    q_norm = float(np.clip(q_kwh / scale, -1.0, 1.0))
                    p_norm = float(np.clip((p_eur - p_exp_next) / spread, 0.0, 1.0))
                else:
                    q_norm, p_norm = 0.0, 0.5
                act_vec.extend([q_norm, p_norm])
            out[b_name] = act_vec
        return out


class _PortedOpponentFieldController:
    """Diverse opponent field for unclaimed buildings (`MinimumTariffAgent` + `NaiveSpotAgent`)."""

    def __init__(self, env: CityLearnEnv, assignments: Mapping[str, str]):
        self.env = env
        self.assignments = dict(assignments)
        self.bid_levels = int(env.community_market_mechanism.bid_levels)
        self.load_by_hour: Dict[str, Dict[int, float]] = {b: {} for b in assignments}
        self.pv_by_hour: Dict[str, Dict[int, float]] = {b: {} for b in assignments}

    def act_for_buildings(self, observations: List[List[float]]) -> Dict[str, List[float]]:
        t = int(self.env.time_step)
        out: Dict[str, List[float]] = {}
        for idx, building in enumerate(self.env.buildings):
            b_name = building.name
            role = self.assignments.get(b_name)
            if role is None:
                continue
            names = self.env.observation_names[idx]
            obs_map = dict(zip(names, observations[idx]))
            hour0 = (int(round(obs_map["hour"])) - 1) % 24
            next_h = (hour0 + 1) % 24
            p_now = float(obs_map["electricity_pricing"])
            p_next = float(obs_map.get("market_next_grid_import_price", p_now))
            prev_load = float(obs_map.get("non_shiftable_load", 0.0))
            prev_pv = float(obs_map.get("solar_generation", 0.0))
            if t > 0:
                prev_h = (hour0 - 1) % 24
                self.load_by_hour[b_name][prev_h] = prev_load
                self.pv_by_hour[b_name][prev_h] = prev_pv

            cap = float(building.electrical_storage.capacity or 0.0)
            power = float(building.electrical_storage.nominal_power or 0.0)
            soc = float(obs_map.get("electrical_storage_soc", 0.0)) * cap
            q_cleared_t = float(obs_map.get("market_cleared_quantity_kwh", 0.0))

            est_need_t = self.load_by_hour[b_name].get(hour0, 1.2) - self.pv_by_hour[b_name].get(hour0, 0.0)
            est_need_next = self.load_by_hour[b_name].get(next_h, est_need_t) - self.pv_by_hour[b_name].get(next_h, 0.0)

            bess_cmd = 0.0
            bid_q, bid_p = 0.0, 0.5
            if role == "naive_spot":
                # Idle battery (or self-consume local PV), buy demand at grid price, sell surplus at $0.01
                if cap > 0.0 and power > 0.0 and est_need_t < 0.0:
                    charge_room = min(power, max(0.0, 0.9 * cap - soc))
                    bess_cmd = float(np.clip(min(charge_room, -est_need_t) / power, 0.0, 1.0))
                bid_q = est_need_next
                bid_p = p_next if bid_q >= 0.0 else 0.01
            elif role == "minimum_tariff":
                # Buy cheap (< 0.14), discharge & sell dear (>= 0.24) above $0.15 reservation price
                discharge_lim = min(power, 0.90 * soc)
                charge_lim = min(power, max(0.0, 0.90 * cap - soc))
                if cap > 0.0 and power > 0.0:
                    if q_cleared_t < -1e-6:
                        bess_cmd = float(np.clip((q_cleared_t - est_need_t) / power, -1.0, 1.0))
                    elif p_now <= 0.14:
                        bess_cmd = float(np.clip(charge_lim / power, 0.0, 1.0))
                    elif p_now >= 0.24 and est_need_t > 0.0:
                        bess_cmd = -float(np.clip(min(discharge_lim, est_need_t) / power, 0.0, 1.0))
                planned_next_bess = charge_lim if p_next <= 0.14 else (-discharge_lim if p_next >= 0.24 else 0.0)
                bid_q = est_need_next + planned_next_bess
                bid_p = (p_next * 0.95) if bid_q >= 0.0 else (0.15 if p_next >= 0.24 else 0.02)

            scale = self.env._community_market_service.bid_quantity_scale_kwh(b_name)
            q_norm = float(np.clip(bid_q / scale, -1.0, 1.0))
            p_norm = float(np.clip(bid_p / max(p_next, 1e-6), 0.0, 1.0))
            act_vec: List[float] = []
            if "electrical_storage" in self.env.action_names[idx]:
                act_vec.append(bess_cmd)
            for level in range(self.bid_levels):
                if level == 0:
                    act_vec.extend([q_norm, p_norm])
                else:
                    act_vec.extend([0.0, 0.5])
            out[b_name] = act_vec
        return out


def test_end_to_end_tim_marginal_value_agent_against_diverse_field_on_heterogeneous_stock(tmp_path):
    """Cross-validate CityLearn with Tim's `MarginalValueAgent` (`K = 8` stepped curve)
    claiming 2 buildings against a diverse field (`RBCMarketPolicy`, `MinimumTariffAgent`, `NaiveSpotAgent`)
    managing the remaining 4 buildings on a heterogeneous PV-rich + storage-rich stock over 96 hours."""
    n_steps = 96
    rows = n_steps + 1
    hod = np.arange(rows) % 24
    # Distinct residential load shapes (morning + evening peaks)
    res_load_a = 0.8 + 1.4 * ((hod >= 7) & (hod <= 9)) + 2.2 * ((hod >= 18) & (hod <= 22))
    res_load_b = 1.1 + 0.9 * ((hod >= 6) & (hod <= 8)) + 2.6 * ((hod >= 17) & (hod <= 21))
    res_load_c = 1.4 + 1.2 * ((hod >= 12) & (hod <= 15)) + 1.8 * ((hod >= 19) & (hod <= 23))

    specs = [
        # 3 PV-rich prosumers (large 14-18 kW PV, small or no stationary battery)
        {"name": "PV_Home_1", "load_kwh": res_load_a, "pv_nominal_power_kw": 16.0, "battery_capacity_kwh": 0.0, "battery_power_kw": 0.0},
        {"name": "PV_Home_2", "load_kwh": res_load_b, "pv_nominal_power_kw": 18.0, "battery_capacity_kwh": 6.0, "battery_power_kw": 3.0},
        {"name": "PV_Home_3", "load_kwh": res_load_c, "pv_nominal_power_kw": 15.0, "battery_capacity_kwh": 0.0, "battery_power_kw": 0.0},
        # 3 Storage-rich homes (40-60 kWh BESS, little or no PV -> natural daytime buyers & evening sellers!)
        {"name": "Storage_Fast_1", "load_kwh": res_load_b, "pv_nominal_power_kw": 0.0, "battery_capacity_kwh": 60.0, "battery_power_kw": 20.0},
        {"name": "Storage_Fast_2", "load_kwh": res_load_a, "pv_nominal_power_kw": 2.0, "battery_capacity_kwh": 50.0, "battery_power_kw": 15.0},
        {"name": "Storage_Med_3", "load_kwh": res_load_c, "pv_nominal_power_kw": 0.0, "battery_capacity_kwh": 40.0, "battery_power_kw": 10.0},
    ]
    schema = _write_synthetic_p2p_dataset(
        tmp_path,
        building_specs=specs,
        n_steps=n_steps,
        community_market={
            "enabled": True,
            "type": "uniform_double_auction",
            "attributes": {
                "price_step": 0.01,
                "bid_levels": 8,
                "grid_export_price": 0.0,
            },
        },
    )

    env = CityLearnEnv(schema, physics_invariant_checks=True)
    obs, _ = env.reset()

    # Claimed by Tim's MarginalValueAgent: 1 fast storage home + 1 PV-prosumer with small battery
    claimed = ("Storage_Fast_1", "PV_Home_2")
    mv_agent = _PortedMarginalValueController(env, claimed_buildings=claimed)
    # Diverse field on unclaimed buildings: RBCMarketPolicy on PV_Home_1 & Storage_Fast_2,
    # MinimumTariffAgent on Storage_Med_3, NaiveSpotAgent on PV_Home_3
    rbc_field = RBCMarketPolicy(env)
    rbc_managed = {"PV_Home_1", "Storage_Fast_2"}
    other_field = _PortedOpponentFieldController(
        env,
        assignments={"Storage_Med_3": "minimum_tariff", "PV_Home_3": "naive_spot"},
    )

    with IndependentBalanceAudit(env) as audit:
        while not env.terminated:
            mv_actions = mv_agent.act_for_buildings(obs)
            rbc_all = rbc_field.predict(obs)
            other_actions = other_field.act_for_buildings(obs)

            combined_actions: List[List[float]] = []
            for idx, b in enumerate(env.buildings):
                if b.name in mv_actions:
                    combined_actions.append(mv_actions[b.name])
                elif b.name in rbc_managed:
                    combined_actions.append(list(rbc_all[idx]))
                else:
                    combined_actions.append(other_actions[b.name])
            obs, _, _, _, _ = env.step(combined_actions)
        audit_report = audit.finish()

    # 1. Full physical & contractual balance audit
    assert audit_report["status"] == "pass", audit_report

    # 2. Evaluate KPIs including BAU comparison
    kpis = env.evaluate_v2(include_business_as_usual=True)
    district = dict(
        zip(
            kpis.loc[kpis["level"] == "district", "cost_function"],
            kpis.loc[kpis["level"] == "district", "value"],
        )
    )

    # Liquidity, interior price discovery, zero-sum operator balance & positive community savings
    assert district["district_community_market_clearing_rate_ratio"] > 0.30
    assert district["district_community_market_traded_volume_total_kwh"] > 80.0
    assert 0.02 < district["district_community_market_clearing_price_volume_weighted_eur_per_kwh"] < 0.34
    assert abs(district["district_cost_community_market_operator_balance_total_eur"]) <= 1e-8
    assert district["district_cost_community_market_savings_total_eur"] > 10.0
    assert district["district_cost_ratio_to_business_as_usual_total_ratio"] < 0.92

    # 3. Verify Tim's MarginalValueAgent claimed portfolio beats passive BAU on the exact same claimed buildings!
    bau_env = CityLearnEnv(deepcopy(schema))
    bau_agent = BusinessAsUsualAgent(bau_env)
    bau_obs, _ = bau_env.reset()
    while not bau_env.terminated:
        bau_obs, _, _, _, _ = bau_env.step(bau_agent.predict(bau_obs))
    bau_kpis = bau_env.evaluate_v2(include_business_as_usual=False)

    mv_claimed_cost = sum(
        float(
            kpis.loc[
                (kpis["name"] == b_name) & (kpis["cost_function"] == "building_cost_total_control_eur"),
                "value",
            ].iloc[0]
        )
        for b_name in claimed
    )
    bau_claimed_cost = sum(
        float(
            bau_kpis.loc[
                (bau_kpis["name"] == b_name) & (bau_kpis["cost_function"] == "building_cost_total_control_eur"),
                "value",
            ].iloc[0]
        )
        for b_name in claimed
    )
    assert mv_claimed_cost < bau_claimed_cost * 0.85, (mv_claimed_cost, bau_claimed_cost)


# ===========================================================================
# 5. RBCMarketPolicy Flat/Entity Parity, Custom Mechanism, Dynamic Topology
#    & MultiCommunityEnv Portfolio Aggregation
# ===========================================================================

@pytest.mark.parametrize("bid_levels", [1, 3])
def test_rbc_market_policy_flat_and_entity_parity(tmp_path, bid_levels):
    """`RBCMarketPolicy` must produce identical trajectories, clearing prices and KPIs
    across `flat` and `entity` interfaces and across `central_agent=False` and `True`."""
    hod = np.arange(49) % 24
    specs = [
        {"name": "B_PV", "load_kwh": 0.9 + 1.2 * (hod >= 18), "pv_nominal_power_kw": 12.0, "battery_capacity_kwh": 5.0, "battery_power_kw": 2.5},
        {"name": "B_Storage", "load_kwh": 1.3 + 1.6 * (hod >= 17), "pv_nominal_power_kw": 0.0, "battery_capacity_kwh": 25.0, "battery_power_kw": 8.0},
    ]
    market_cfg = {
        "enabled": True,
        "type": "uniform_double_auction",
        "attributes": {"price_step": 0.01, "bid_levels": bid_levels, "grid_export_price": 0.0},
    }

    results = []
    for interface in ("flat", "entity"):
        for central_agent in (False, True):
            sub = tmp_path / f"{interface}_{central_agent}_{bid_levels}"
            sub.mkdir(parents=True, exist_ok=True)
            schema = _write_synthetic_p2p_dataset(
                sub,
                building_specs=specs,
                n_steps=48,
                community_market=market_cfg,
                interface=interface,
                central_agent=central_agent,
            )
            env = CityLearnEnv(schema, physics_invariant_checks=True)
            agent = RBCMarketPolicy(env)
            obs, _ = env.reset()
            if interface == "entity":
                assert env.observation_space.contains(obs)
                assert "community_market" in obs["meta"]
                assert obs["meta"]["community_market"]["uses_bids"] is True
                for feat in ("market_cleared_price", "market_cleared_volume_kwh"):
                    assert feat in env.entity_specs["tables"]["district"]["features"]
                assert "unknown" not in env.entity_specs["tables"]["district"]["units"]
                assert "unknown" not in env.entity_specs["tables"]["building"]["units"]
                assert "unknown" not in env.entity_specs["actions"]["building"]["units"]

            while not env.terminated:
                obs, _, _, _, _ = env.step(agent.predict(obs))

            kpis = env.evaluate_v2(include_business_as_usual=True)
            d_map = dict(
                zip(
                    kpis.loc[kpis["level"] == "district", "cost_function"],
                    kpis.loc[kpis["level"] == "district", "value"],
                )
            )
            results.append(d_map)

    ref = results[0]
    assert ref["district_community_market_traded_volume_total_kwh"] > 10.0
    assert ref["district_cost_community_market_savings_total_eur"] > 0.5
    for other in results[1:]:
        for k, v in ref.items():
            if math.isnan(float(v)):
                assert math.isnan(float(other[k])), k
            else:
                assert float(other[k]) == pytest.approx(float(v), rel=1e-9, abs=1e-9), k


def test_custom_market_mechanism_plugin_class_loading(tmp_path):
    specs = [
        {
            "name": "Seller",
            "load_kwh": np.array([1.0, 1.0, 1.0]),
            "pv_nominal_power_kw": 8.0,
            "solar_w_per_kw": np.array([0.0, 1000.0, 0.0]),
        },
        {
            "name": "Buyer",
            "load_kwh": np.array([2.0, 4.0, 2.0]),
            "pv_nominal_power_kw": 0.0,
        },
    ]
    schema = _write_synthetic_p2p_dataset(
        tmp_path,
        building_specs=specs,
        n_steps=2,
        community_market={
            "enabled": True,
            "type": "tests.test_p2p_market_auction.MidpointSplitAuction",
            "attributes": {"price_blend": 0.4, "grid_export_price": 0.02, "max_bid_quantity_kwh": 10.0},
        },
    )
    env = CityLearnEnv(schema, physics_invariant_checks=True)
    assert type(env.community_market_mechanism).__name__ == "MidpointSplitAuction"
    assert isinstance(env.community_market_mechanism, MarketMechanism)
    env.reset()

    p_imp_1 = float(env.buildings[0].pricing.electricity_pricing[1])
    expected_p = 0.02 + 0.4 * (p_imp_1 - 0.02)
    with IndependentBalanceAudit(env) as audit:
        obs1, _, _, _, _ = env.step([[-0.5, 0.1], [0.3, 0.9]])
        assert obs1[0][env.observation_names[0].index("market_cleared_price")] == pytest.approx(expected_p, abs=1e-6)
        assert obs1[0][env.observation_names[0].index("market_cleared_quantity_kwh")] == pytest.approx(-3.0, abs=1e-6)
        assert obs1[1][env.observation_names[1].index("market_cleared_quantity_kwh")] == pytest.approx(3.0, abs=1e-6)
        env.step([[0.0, 0.5], [0.0, 0.5]])
        assert audit.finish()["status"] == "pass"


def test_dynamic_topology_with_uniform_double_auction_preserves_zero_sum_across_member_events():
    schema = json.loads(DYNAMIC_DEMO_SCHEMA.read_text(encoding="utf-8"))
    schema["root_directory"] = str(DYNAMIC_DEMO_SCHEMA.parent)
    schema["simulation_start_time_step"] = 0
    schema["simulation_end_time_step"] = 8
    schema["community_market"] = {
        "enabled": True,
        "type": "uniform_double_auction",
        "attributes": {"price_step": 0.01, "bid_levels": 1, "grid_export_price": 0.0},
    }
    env = CityLearnEnv(schema, interface="entity", topology_mode="dynamic")
    agent = RBCMarketPolicy(env)
    obs, _ = env.reset()
    with IndependentBalanceAudit(env) as audit:
        while not env.terminated:
            obs, _, _, _, _ = env.step(agent.predict(obs))
            contract = env._community_market_service.current_contract
            assert abs(sum(contract.building_quantities_kwh.values())) <= 1e-9
        audit_report = audit.finish()

    assert audit_report["status"] == "pass", audit_report
    kpis = env.evaluate_v2(include_business_as_usual=True)
    op = float(
        kpis.loc[
            (kpis["level"] == "district")
            & (kpis["cost_function"] == "district_cost_community_market_operator_balance_total_eur"),
            "value",
        ].iloc[0]
    )
    assert abs(op) <= 1e-8


def test_multi_community_portfolio_aggregates_auction_settlement_and_grid_only_communities(tmp_path):
    hod = np.arange(25) % 24
    specs = [
        {"name": "B1", "load_kwh": 1.0 + 1.0 * (hod >= 18), "pv_nominal_power_kw": 10.0, "battery_capacity_kwh": 6.0, "battery_power_kw": 3.0},
        {"name": "B2", "load_kwh": 1.5 + 1.5 * (hod >= 17), "pv_nominal_power_kw": 0.0, "battery_capacity_kwh": 20.0, "battery_power_kw": 6.0},
    ]
    dir_a = tmp_path / "comm_auction"
    dir_s = tmp_path / "comm_settlement"
    dir_g = tmp_path / "comm_grid"
    for d in (dir_a, dir_s, dir_g):
        d.mkdir(parents=True, exist_ok=True)

    schema_auction = _write_synthetic_p2p_dataset(
        dir_a,
        building_specs=specs,
        n_steps=24,
        community_market={"enabled": True, "type": "uniform_double_auction", "attributes": {"price_step": 0.01}},
    )
    schema_settlement = _write_synthetic_p2p_dataset(
        dir_s,
        building_specs=specs,
        n_steps=24,
        community_market={"enabled": True, "type": "settlement", "attributes": {"local_price_ratio_to_grid_import": 0.8}},
    )
    schema_grid = _write_synthetic_p2p_dataset(
        dir_g,
        building_specs=specs,
        n_steps=24,
        community_market={"enabled": False},
    )

    multi = MultiCommunityEnv(communities=[
        {"community_id": "auction_rec", "schema": schema_auction},
        {"community_id": "settlement_rec", "schema": schema_settlement},
        {"community_id": "plain_grid", "schema": schema_grid},
    ])
    policies = {cid: RBCMarketPolicy(c_env) for cid, c_env in multi.envs.items()}
    obs, _ = multi.reset()
    while not multi.terminated:
        actions = {cid: policies[cid].predict(obs[cid]) for cid in multi.community_ids}
        obs, _, _, _, _ = multi.step(actions)

    kpis = multi.evaluate_v2(include_business_as_usual=True)
    p_rows = dict(
        zip(
            kpis.loc[kpis["level"] == "portfolio", "cost_function"],
            kpis.loc[kpis["level"] == "portfolio", "value"],
        )
    )
    assert p_rows["portfolio_cost_community_market_settled_total_eur"] == pytest.approx(p_rows["portfolio_cost_total_control_eur"], abs=1e-6)
    assert p_rows["portfolio_cost_community_market_savings_total_eur"] > 0.0
    assert p_rows["portfolio_community_market_traded_volume_total_kwh"] > 0.0
    assert 0.0 < p_rows["portfolio_community_market_clearing_rate_ratio"] <= 1.0


def test_portfolio_mean_clearing_price_is_the_weighted_mean_of_the_community_prices(tmp_path):
    specs = [
        {"name": "Seller", "load_kwh": np.ones(5), "pv_nominal_power_kw": 0.0},
        {"name": "Buyer", "load_kwh": np.ones(5), "pv_nominal_power_kw": 0.0},
    ]
    communities = []
    for community_id, tariff, weight in (("low", 0.20, 1.0), ("high", 0.40, 3.0)):
        folder = tmp_path / community_id
        folder.mkdir()
        schema = _write_synthetic_p2p_dataset(
            folder, building_specs=specs, n_steps=4, prices=[tariff] * 5,
            community_market={"enabled": True, "type": "uniform_double_auction", "attributes": {"price_step": 0.01}},
        )
        communities.append({"community_id": community_id, "schema": schema, "weight": weight})

    multi = MultiCommunityEnv(communities=communities)
    multi.reset()
    while not multi.terminated:
        multi.step({community_id: [[-1.0, 0.0], [1.0, 1.0]] for community_id in multi.community_ids})

    kpis = multi.evaluate_v2(include_business_as_usual=False)
    name = "community_market_clearing_price_mean_eur_per_kwh"
    prices = kpis[kpis["cost_function"] == f"district_{name}"].set_index("community_id")["value"].astype(float)
    portfolio = kpis.loc[kpis["cost_function"] == f"portfolio_{name}", "value"].astype(float).item()

    assert 0.0 < prices["low"] < prices["high"]
    assert portfolio == pytest.approx((prices["low"] + 3.0 * prices["high"]) / 4.0)
    assert kpis.attrs["portfolio_aggregation"][f"portfolio_{name}"]["rule"] == "weighted_mean"


# ===========================================================================
# 6. Deep Integration: t=0 / Multi-Episode Isolation, RL Wrappers + SACRBC,
#    Robustness Faults (`known_faults` & `hidden_faults`), and Export Manifests
# ===========================================================================

def test_t0_evaluation_and_multi_episode_reset_isolation(tmp_path):
    specs = [
        {"name": "B1", "load_kwh": np.ones(13) * 1.5, "pv_nominal_power_kw": 8.0, "battery_capacity_kwh": 6.0, "battery_power_kw": 3.0},
        {"name": "B2", "load_kwh": np.ones(13) * 2.0, "pv_nominal_power_kw": 0.0, "battery_capacity_kwh": 12.0, "battery_power_kw": 4.0},
    ]
    schema = _write_synthetic_p2p_dataset(
        tmp_path,
        building_specs=specs,
        n_steps=12,
        community_market={"enabled": True, "type": "uniform_double_auction", "attributes": {"price_step": 0.01}},
    )
    env = CityLearnEnv(schema)
    env.reset()

    # Right after reset (t = 0, 0 executed steps): rate/prices are NaN, traded/backed volumes are 0.0
    t0_kpis = env.evaluate_v2(include_business_as_usual=False)
    d0 = dict(zip(t0_kpis.loc[t0_kpis["level"] == "district", "cost_function"], t0_kpis.loc[t0_kpis["level"] == "district", "value"]))
    assert math.isnan(float(d0["district_community_market_clearing_rate_ratio"]))
    assert math.isnan(float(d0["district_community_market_clearing_price_mean_eur_per_kwh"]))
    assert math.isnan(float(d0["district_community_market_clearing_price_volume_weighted_eur_per_kwh"]))
    assert float(d0["district_community_market_traded_volume_total_kwh"]) == 0.0
    assert float(d0["district_community_market_backed_export_total_kwh"]) == 0.0

    # Episode 1 rollout
    agent = RBCMarketPolicy(env)
    obs, _ = env.reset()
    while not env.terminated:
        obs, _, _, _, _ = env.step(agent.predict(obs))
    ep1 = env.evaluate_v2(include_business_as_usual=False)

    # Episode 2 rollout after reset must produce identical numbers (zero cross-episode leakage)
    obs, _ = env.reset()
    assert obs[0][env.observation_names[0].index("market_cleared_price")] == 0.0
    assert obs[0][env.observation_names[0].index("market_last_clearing_price")] == 0.0
    while not env.terminated:
        obs, _, _, _, _ = env.step(agent.predict(obs))
    ep2 = env.evaluate_v2(include_business_as_usual=False)

    for (cf1, v1), (cf2, v2) in zip(
        zip(ep1["cost_function"], ep1["value"]),
        zip(ep2["cost_function"], ep2["value"]),
    ):
        assert cf1 == cf2
        if math.isnan(float(v1)):
            assert math.isnan(float(v2))
        else:
            assert float(v1) == pytest.approx(float(v2), rel=1e-9, abs=1e-9)


def test_rl_wrappers_and_sacrbc_training_with_rbc_market_policy(tmp_path):
    from citylearn.agents.sac import SACRBC
    from citylearn.wrappers import ClippedObservationWrapper, NormalizedObservationWrapper

    hod = np.arange(17) % 24
    specs = [
        {"name": "B1", "load_kwh": 1.0 + 0.5 * (hod >= 18), "pv_nominal_power_kw": 8.0, "battery_capacity_kwh": 6.0, "battery_power_kw": 3.0},
        {"name": "B2", "load_kwh": 1.4 + 0.8 * (hod >= 17), "pv_nominal_power_kw": 0.0, "battery_capacity_kwh": 10.0, "battery_power_kw": 4.0},
    ]
    schema = _write_synthetic_p2p_dataset(
        tmp_path,
        building_specs=specs,
        n_steps=16,
        community_market={"enabled": True, "type": "uniform_double_auction", "attributes": {"price_step": 0.01}},
    )
    wrapped = NormalizedObservationWrapper(ClippedObservationWrapper(CityLearnEnv(schema)))
    w_obs, _ = wrapped.reset()
    for vec in w_obs:
        arr = np.asarray(vec, dtype=float)
        assert np.all(np.isfinite(arr))
        assert np.all((arr >= -1e-6) & (arr <= 1.0 + 1e-6))

    # Train SACRBC guided by RBCMarketPolicy across exploration -> gradient updates
    train_env = CityLearnEnv(deepcopy(schema))
    learner = SACRBC(
        train_env,
        rbc=RBCMarketPolicy,
        standardize_start_time_step=4,
        end_exploration_time_step=6,
        batch_size=4,
        hidden_dimension=[16, 16],
    )
    learner.learn(episodes=2, deterministic_finish=True)
    kpis = train_env.evaluate_v2(include_business_as_usual=False)
    op = float(
        kpis.loc[
            (kpis["level"] == "district")
            & (kpis["cost_function"] == "district_cost_community_market_operator_balance_total_eur"),
            "value",
        ].iloc[0]
    )
    assert abs(op) <= 1e-8


def test_robustness_faults_and_hidden_faults_allowlist_on_market_channels(tmp_path):
    specs = [
        {"name": "B1", "load_kwh": np.ones(9) * 1.2, "pv_nominal_power_kw": 8.0, "battery_capacity_kwh": 6.0, "battery_power_kw": 3.0},
        {"name": "B2", "load_kwh": np.ones(9) * 1.8, "pv_nominal_power_kw": 0.0, "battery_capacity_kwh": 10.0, "battery_power_kw": 4.0},
    ]
    events_df = pd.DataFrame([
        {
            "event_id": "drop_bid_b1",
            "module": "action",
            "target_type": "building",
            "target_id": "B1",
            "target_feature": "market_bid_quantity",
            "start_time_step": 1,
            "end_time_step": 2,
            "mode": "dropout",
            "value": 0.0,
        },
        {
            "event_id": "missing_mkt_price",
            "module": "observation",
            "target_type": "building",
            "target_id": "B2",
            "target_feature": "market_cleared_price",
            "start_time_step": 2,
            "end_time_step": 3,
            "mode": "missing",
            "value": 0.0,
        },
    ])
    events_df.to_csv(tmp_path / "robustness_events.csv", index=False)

    schema = _write_synthetic_p2p_dataset(
        tmp_path,
        building_specs=specs,
        n_steps=8,
        interface="entity",
        community_market={"enabled": True, "type": "uniform_double_auction", "attributes": {"price_step": 0.01}},
    )
    schema["robustness"] = {
        "enabled": True,
        "events_file": "robustness_events.csv",
        "random_seed": 7,
        "missing_replacement_value": -9999.0,
        "agent_observation_contract": {
            "mode": "hidden_faults",
            "features": {
                "district": ["electricity_pricing", "market_last_clearing_price"],
                "building": ["non_shiftable_load", "solar_generation", "market_cleared_price", "market_cleared_quantity_kwh"],
                "storage": ["soc", "capacity_kwh", "nominal_power_kw"],
            },
        },
    }

    env = CityLearnEnv(schema)
    agent = RBCMarketPolicy(env)
    obs, _ = env.reset()
    with IndependentBalanceAudit(env) as audit:
        while not env.terminated:
            obs, _, _, _, _ = env.step(agent.predict(obs))
        assert audit.finish()["status"] == "pass"


def test_kpi_export_manifest_comparison_pairs_matching_auctions_and_flags_mismatches(tmp_path):
    from citylearn.internal.comparison import compare_exports

    hod = np.arange(13) % 24
    specs = [
        {"name": "B1", "load_kwh": 1.0 + 0.6 * (hod >= 18), "pv_nominal_power_kw": 10.0, "battery_capacity_kwh": 6.0, "battery_power_kw": 3.0},
        {"name": "B2", "load_kwh": 1.4 + 0.8 * (hod >= 17), "pv_nominal_power_kw": 0.0, "battery_capacity_kwh": 12.0, "battery_power_kw": 4.0},
    ]
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    base_schema = _write_synthetic_p2p_dataset(
        data_dir,
        building_specs=specs,
        n_steps=12,
        community_market={"enabled": True, "type": "uniform_double_auction", "attributes": {"price_step": 0.01}},
    )

    def _run_and_export(run_name: str, market_override: dict, controller_cls, identity_name: str) -> Path:
        sc = deepcopy(base_schema)
        sc["community_market"] = market_override
        out_root = tmp_path / "exports" / run_name
        env = CityLearnEnv(sc, render_directory=out_root, export_kpis_on_episode_end=False)
        ctrl = controller_cls(env)
        obs, _ = env.reset()
        env.set_experiment_identity(identity_name, "v1", {})
        while not env.terminated:
            obs, _, _, _, _ = env.step(ctrl.predict(obs))
        env.export_final_kpis(filepath="exported_kpis.csv")
        out_csv = Path(env.new_folder_path) / "exported_kpis.csv"
        env.close()
        return out_csv

    csv_bau = _run_and_export(
        "bau_auction",
        {"enabled": True, "type": "uniform_double_auction", "attributes": {"price_step": 0.01}},
        BusinessAsUsualAgent,
        "bau-ctrl",
    )
    csv_rbc = _run_and_export(
        "rbc_auction",
        {"enabled": True, "type": "uniform_double_auction", "attributes": {"price_step": 0.01}},
        RBCMarketPolicy,
        "rbc-market-ctrl",
    )
    csv_diff = _run_and_export(
        "rbc_coarse_auction",
        {"enabled": True, "type": "uniform_double_auction", "attributes": {"price_step": 0.05}},
        RBCMarketPolicy,
        "rbc-market-coarse",
    )

    paired = compare_exports(csv_bau, csv_rbc)
    assert paired["status"] == "paired", paired

    incompatible = compare_exports(csv_rbc, csv_diff)
    assert incompatible["status"] == "incompatible"
    assert "market" in incompatible["mismatches"]


# ===========================================================================
# 11. Blind Audit Regression & Scientific Invariant Verification Suite
# ===========================================================================


class _SpreadFeeAuction(MarketMechanism):
    """Custom P2P mechanism with a non-zero operator network-usage spread (`M4`) and clear-call counter (`LOW-1`)."""

    uses_bids = True

    def __init__(self, *, fee_per_kwh: float = 0.04, **kwargs):
        super().__init__(**kwargs)
        self.fee_per_kwh = float(fee_per_kwh)
        self.clear_calls = 0

    def clear(self, *, bids_by_building, grid_import_prices, grid_export_prices, building_names, time_step):
        self.clear_calls += 1
        b_names = [str(n) for n in building_names]
        if len(b_names) < 2:
            return MarketClearingResult.empty(b_names)
        b0, b1 = b_names[0], b_names[1]
        q0 = sum(q for q, _ in bids_by_building.get(b0, ()) if q > 0.0)
        q1 = sum(-q for q, _ in bids_by_building.get(b1, ()) if q < 0.0)
        vol = min(q0, q1)
        if vol <= 1e-9:
            return MarketClearingResult.empty(b_names)
        mid = 0.12
        half_fee = 0.5 * self.fee_per_kwh
        return MarketClearingResult(
            price=mid,
            volume_kwh=vol,
            participant_quantities_kwh={b0: vol, b1: -vol, **{n: 0.0 for n in b_names[2:]}},
            building_quantities_kwh={b0: vol, b1: -vol, **{n: 0.0 for n in b_names[2:]}},
            building_prices={b0: mid + half_fee, b1: mid - half_fee, **{n: mid for n in b_names[2:]}},
        )


def test_blind_audit_regressions_and_scientific_invariants(tmp_path):
    """Verify every edge case uncovered by the dual blind scientific and core regression audits:
    - C1: `enabled: false` with `type: 'uniform_double_auction'` initializes cleanly without KeyError.
    - C2 / CRIT-1: `flat` `observation_space.contains(obs)` holds when a tiny building observes large community trades
      and heterogeneous tariffs.
    - CRIT-2: `market_next_grid_import_price` exposes true `p_imp(t+1)` even when `electricity_pricing_predicted_1`
      in `pricing.csv` is a 6h-ahead forecast.
    - C3: Schemas copied from `schema_full_reference.json` (with `market_bid_*: {active: false}`) auto-activate
      bid actions when `uniform_double_auction` is enabled, while mismatched active `market_bid_*` levels fail fast.
    - M1: Sub-hourly (`15s`) `auto` `max_bid_quantity_kwh` scales its floor with `seconds_per_time_step`.
    - M2 / MED-1 / MED-2: Multi-building `participants` attributes phantom-sale shortfalls strictly to the offending
      member (zero contagion to 0-bidding teammates) and gives zero fake savings / `ratio_to_baseline == 1.0` on a
      storage-free zero-trade run.
    - MED-3 / LOW-1 / M5: Public `env.community_market_settlement_history` and `env.community_market_clearing_history`
      expose step-by-step settlement, bids, and order-book curves; terminal step `T-1` runs no extra `clear()`;
      `t=0` `evaluate_v2()` has `settled_total_eur == 0.0`.
    - M4: Non-zero-sum custom `MarketMechanism` with network fee spread passes `IndependentBalanceAudit`.
    - LOW-4: `UniformDoubleAuction.clear()` evaluates the 1-point grid when `p_imp == p_exp`.
    """
    # LOW-4: p_imp == p_exp 1-point grid clears volume at p_min
    uda = UniformDoubleAuction(price_step=0.01, grid_export_price=0.10)
    deg_res = uda.clear(
        bids_by_building={"B1": [(3.0, 0.10)], "B2": [(-2.0, 0.10)]},
        grid_import_prices={"B1": 0.10, "B2": 0.10},
        grid_export_prices={"B1": 0.10, "B2": 0.10},
        building_names=["B1", "B2"],
        time_step=1,
    )
    assert deg_res.traded is True
    assert deg_res.price == pytest.approx(0.10, abs=1e-9)
    assert deg_res.volume_kwh == pytest.approx(2.0, abs=1e-9)

    # C1: enabled=False on uniform_double_auction
    c1_dir = tmp_path / "c1"
    c1_dir.mkdir()
    c1_schema = _write_synthetic_p2p_dataset(
        c1_dir,
        building_specs=[
            {"name": "B1", "load_kwh": np.ones(4)},
            {"name": "B2", "load_kwh": np.ones(4)},
        ],
        n_steps=3,
        community_market={"enabled": False, "type": "uniform_double_auction", "attributes": {"price_step": 0.01}},
    )
    env_c1 = CityLearnEnv(c1_schema)
    assert env_c1.community_market_enabled is False
    assert env_c1.get_metadata()["community_market"]["uses_bids"] is False

    # C2/CRIT-1 + CRIT-2 + C3 + M1 + M5: tiny building + huge trading peers + heterogeneous tariffs + 6h predicted_1
    c2_dir = tmp_path / "c2"
    c2_dir.mkdir()
    c2_schema = _write_synthetic_p2p_dataset(
        c2_dir,
        building_specs=[
            {"name": "TinyApt", "load_kwh": np.full(4, 0.4), "pv_nominal_power_kw": 0.0},
            {"name": "BigSolar", "load_kwh": np.full(4, 1.0), "pv_nominal_power_kw": 35.0, "solar_w_per_kw": np.full(4, 1000.0)},
            {"name": "BigBuyer", "load_kwh": np.full(4, 30.0), "pv_nominal_power_kw": 0.0},
        ],
        n_steps=3,
        prices=np.array([0.10, 0.22, 0.35, 0.18]),
        community_market={"enabled": True, "type": "uniform_double_auction", "attributes": {"price_step": 0.01}},
    )
    # Overwrite TinyApt pricing to lower ceiling (0.15) and distort predicted_1 on all buildings to 0.99 (6h-ahead)
    for b_name in ("TinyApt", "BigSolar", "BigBuyer"):
        p_csv = c2_dir / f"{b_name}_pricing.csv"
        df_p = pd.read_csv(c2_dir / "pricing.csv")
        if b_name == "TinyApt":
            df_p["electricity_pricing"] = [0.10, 0.15, 0.15, 0.12]
        df_p["electricity_pricing_predicted_1"] = 0.99
        p_csv.write_text(df_p.to_csv(index=False), encoding="utf-8")
        c2_schema["buildings"][b_name]["pricing"] = f"{b_name}_pricing.csv"
    # C3: explicitly put inactive schema_full_reference-style market keys into schema
    c2_schema["observations"]["market_cleared_price"] = {"active": False, "shared_in_central_agent": False}
    c2_schema["actions"]["market_bid_quantity"] = {"active": False}
    c2_schema["actions"]["market_bid_price"] = {"active": False}

    env_c2 = CityLearnEnv(c2_schema)
    assert "market_bid_quantity" in env_c2.action_names[0]
    assert "market_next_grid_import_price" in env_c2.observation_names[0]
    obs0, _ = env_c2.reset()

    # M5: at t=0 before any step, community_settled_cost_total_eur == 0.0 == cost_total_control_eur
    df_t0 = env_c2.evaluate_v2(include_business_as_usual=False)
    d_t0 = dict(zip(df_t0.loc[df_t0["level"] == "district", "cost_function"], df_t0.loc[df_t0["level"] == "district", "value"]))
    assert d_t0["district_cost_total_control_eur"] == pytest.approx(0.0, abs=1e-12)
    assert d_t0["district_cost_community_market_settled_total_eur"] == pytest.approx(0.0, abs=1e-12)
    assert env_c2.community_market_settlement_history == []
    assert env_c2.community_market_clearing_history == []

    # CRIT-2: at t=0, BigBuyer sees true p_imp(t=1) = 0.22 (NOT 0.99 from predicted_1!)
    idx_next_p = env_c2.observation_names[2].index("market_next_grid_import_price")
    assert obs0[2][idx_next_p] == pytest.approx(0.22, abs=1e-6)

    # BigSolar and BigBuyer trade ~25 kWh at price 0.20 (> TinyApt's 0.15 tariff ceiling and >> TinyApt's 0.4 kWh load)
    obs1, _, _, _, _ = env_c2.step([[0.0, 0.5], [-0.9, 0.10], [0.9, 0.95]])
    obs2, _, _, _, _ = env_c2.step([[0.0, 0.5], [-0.9, 0.10], [0.9, 0.95]])
    for i in range(3):
        assert env_c2.observation_space[i].contains(np.asarray(obs1[i], dtype=env_c2.observation_space[i].dtype))
        assert env_c2.observation_space[i].contains(np.asarray(obs2[i], dtype=env_c2.observation_space[i].dtype))

    # MED-3: public histories contain step-by-step settlement and order-book snapshots
    assert len(env_c2.community_market_settlement_history) == 2
    assert len(env_c2.community_market_clearing_history) == 2
    assert env_c2.community_market_clearing_history[0]["auction_held"] is False
    assert env_c2.community_market_clearing_history[1]["auction_held"] is True
    assert env_c2.community_market_clearing_history[1]["traded"] is True
    assert len(env_c2.community_market_clearing_history[1]["price_grid"]) > 5
    assert "BigSolar" in env_c2.community_market_clearing_history[1]["bids_by_building"]

    # C3 negative check: active single-level market_bid_quantity alongside bid_levels=2 fails fast
    bad_c3 = deepcopy(c2_schema)
    bad_c3["community_market"]["attributes"]["bid_levels"] = 2
    bad_c3["actions"]["market_bid_quantity"] = {"active": True}
    with pytest.raises(ValueError, match="bid_levels"):
        CityLearnEnv(bad_c3)

    # M1 + M3: sub-hourly 15s auto bid scale and RBCMarketPolicy with time_step_ratio_mode='compress'
    sub_schema = deepcopy(c2_schema)
    sub_schema["seconds_per_time_step"] = 15
    sub_schema["time_step_ratio_mode"] = "compress"
    env_sub = CityLearnEnv(sub_schema)
    tiny_scale = env_sub._community_market_service.bid_quantity_scale_kwh("TinyApt")
    assert tiny_scale < 0.05  # << 1.0 kWh!
    rbc_sub = RBCMarketPolicy(env_sub)
    obs_sub, _ = env_sub.reset()
    obs_sub, _, _, _, _ = env_sub.step(rbc_sub.predict(obs_sub))
    acts_sub_t1 = rbc_sub.predict(obs_sub)
    # At t=1, causal settled non_shiftable_load is 0.4 * (15/3600) = 0.00167 kWh/step, tiny_scale = 0.00417 kWh -> bid_q_norm ~ 0.40 (NOT saturated at 1.0!)
    assert 0.0 < acts_sub_t1[0][env_sub.action_names[0].index("market_bid_quantity")] < 0.80
    obs_sub, _, _, _, _ = env_sub.step(acts_sub_t1)
    for m_col in ("market_cleared_price", "market_cleared_quantity_kwh", "market_last_clearing_volume_kwh"):
        c_idx = env_sub.observation_names[0].index(m_col)
        assert env_sub.observation_space[0].low[c_idx] <= obs_sub[0][c_idx] <= env_sub.observation_space[0].high[c_idx]

    # M2 / MED-1 / MED-2: multi-building team zero-trade storage-free baseline parity & phantom-sale non-contagion
    team_dir = tmp_path / "team"
    team_dir.mkdir()
    team_schema = _write_synthetic_p2p_dataset(
        team_dir,
        building_specs=[
            {"name": "T1", "load_kwh": np.array([1.0, 1.0, 1.0]), "pv_nominal_power_kw": 3.0, "solar_w_per_kw": np.array([1000.0, 0.0, 0.0])},
            {"name": "T2", "load_kwh": np.array([2.0, 1.5, 1.5]), "pv_nominal_power_kw": 0.0},
            {"name": "Peer", "load_kwh": np.array([2.0, 5.0, 2.0]), "pv_nominal_power_kw": 0.0},
        ],
        n_steps=2,
        prices=np.array([0.25, 0.30, 0.25]),
        community_market={
            "enabled": True,
            "type": "uniform_double_auction",
            "attributes": {
                "price_step": 0.01,
                "participants": {"team_alpha": ["T1", "T2"]},
                "max_bid_quantity_kwh": 10.0,
            },
        },
    )
    # Run 1: zero bids (0 trades) on storage-free stock -> control == bau == baseline, 0 market savings, 0 local traded
    env_team0 = CityLearnEnv(deepcopy(team_schema))
    env_team0.reset()
    while not env_team0.terminated:
        env_team0.step([[0.0, 0.5], [0.0, 0.5], [0.0, 0.5]])
    kpis_t0 = env_team0.evaluate_v2(include_business_as_usual=True)
    dt0 = dict(zip(kpis_t0.loc[kpis_t0["level"] == "district", "cost_function"], kpis_t0.loc[kpis_t0["level"] == "district", "value"]))
    assert dt0["district_cost_total_control_eur"] == pytest.approx(dt0["district_cost_total_baseline_eur"], abs=1e-6)
    assert dt0["district_cost_ratio_to_baseline_total_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert dt0["district_cost_community_market_savings_total_eur"] == pytest.approx(0.0, abs=1e-6)
    assert dt0["district_community_market_traded_volume_total_kwh"] == pytest.approx(0.0, abs=1e-6)

    # Run 2: T1 phantom-sells -5 kWh at t=1 (with 0 PV at t=1!) while teammate T2 bids 0 -> T2 pays 0 penalty!
    env_ph = CityLearnEnv(deepcopy(team_schema))
    env_ph.reset()
    with IndependentBalanceAudit(env_ph) as audit_ph:
        env_ph.step([[-0.5, 0.20], [0.0, 0.5], [0.5, 0.90]])
        env_ph.step([[0.0, 0.5], [0.0, 0.5], [0.0, 0.5]])
        assert audit_ph.finish()["status"] == "pass"
    # T2 had load 1.5 kWh at t=1, p_imp = 0.30, and bid 0 -> T2's bill at t=1 must equal pure grid 1.5 * 0.30 = 0.45!
    assert env_ph.buildings[1].net_electricity_consumption_cost[1] == pytest.approx(1.5 * 0.30, abs=1e-6)
    # T1 absorbs 100% of its phantom-sale loss (> 1.0 * 0.30 = 0.30)
    assert env_ph.buildings[0].net_electricity_consumption_cost[1] > 1.0 * 0.30 + 0.10

    # M4 + LOW-1: custom spread mechanism passes IndependentBalanceAudit and runs clear() exactly N-1 times (no terminal extra call)
    m4_dir = tmp_path / "m4"
    m4_dir.mkdir()
    m4_schema = _write_synthetic_p2p_dataset(
        m4_dir,
        building_specs=[
            {"name": "Buyer", "load_kwh": np.full(4, 3.0), "pv_nominal_power_kw": 0.0},
            {"name": "Seller", "load_kwh": np.full(4, 0.5), "pv_nominal_power_kw": 5.0, "solar_w_per_kw": np.full(4, 1000.0)},
        ],
        n_steps=3,
        community_market={
            "enabled": True,
            "type": f"{__name__}._SpreadFeeAuction",
            "attributes": {"fee_per_kwh": 0.04, "max_bid_quantity_kwh": 10.0},
        },
    )
    env_m4 = CityLearnEnv(m4_schema)
    env_m4.reset()
    with IndependentBalanceAudit(env_m4) as audit_m4:
        while not env_m4.terminated:
            obs_end, _, _, _, _ = env_m4.step([[0.2, 0.9], [-0.2, 0.1]])
        rep_m4 = audit_m4.finish()
    assert rep_m4["status"] == "pass", rep_m4
    # 3 executed steps (t=0, 1, 2) -> exactly 2 step-ahead auctions (for t=1 and t=2), NOT 3!
    assert env_m4.community_market_mechanism.clear_calls == 2
    assert env_m4._community_market_service.current_contract.traded is False


class _HighPriceCustomAuction(MarketMechanism):
    """Custom mechanism clearing at 0.55 EUR/kWh (> 0.20 grid tariff) to verify observation_space bounds (`MED-4`)."""

    uses_bids = True

    def clear(self, *, bids_by_building, grid_import_prices, grid_export_prices, building_names, time_step):
        b_names = [str(n) for n in building_names]
        if len(b_names) < 2:
            return MarketClearingResult.empty(b_names)
        b0, b1 = b_names[0], b_names[1]
        return MarketClearingResult(
            price=0.50,
            volume_kwh=1.0,
            participant_quantities_kwh={b0: 1.0, b1: -1.0, **{n: 0.0 for n in b_names[2:]}},
            building_quantities_kwh={b0: 1.0, b1: -1.0, **{n: 0.0 for n in b_names[2:]}},
            building_prices={b0: 0.55, b1: 0.45, **{n: 0.50 for n in b_names[2:]}},
        )


def test_postfix_blind_audit_float32_and_edge_invariants(tmp_path):
    """Verify every item uncovered by the post-fix differential Annex 96 and merge-gate blind audits:
    - DEFECT-1: `np.float32` Gymnasium/entity action vectors and `float32`-cast `Pricing` series snap exact
      discrete grid prices (`$0.10/kWh` on `$0.30/kWh` tariff and across 100 random tariffs) with 0 level shifts,
      while off-grid limit prices still preserve strict individual rationality (`buy <= limit`, `sell >= limit`).
    - MED-1: `RBCMarketPolicy` in `interface='flat'` produces identical trajectories regardless of
      `schema['observation_bundles']['entity_market'] = False`.
    - MED-2: Per-building `inactive_observations=['market_cleared_quantity_kwh']` (`-1.0` sentinel) does not
      trigger a hallucinated `-1.0 kWh` battery discharge at `t = 0`.
    - MED-3: Dynamic topology `add_member` cloning resets `_bid_scales_kwh` and `observation_space` cleanly across `env.reset()`.
    - MED-4: Custom `MarketMechanism` clearing outside public grid tariffs satisfies `observation_space.contains(obs)`.
    - MED-6a: Per-building `building_community_market_backed_export_total_kwh` never exceeds realized physical export
      in multi-building `participants` teams even when one member phantom-sells and a 0-bidding teammate exports.
    - LOW-1: `IndependentBalanceAudit` passes when `community_market.type` is an instantiated `SettlementMechanism`.
    """
    from citylearn.market import SettlementMechanism

    # DEFECT-1a: Exhaustive float32 grid-snapping across 100 tariffs + strict off-grid IR check
    uda = UniformDoubleAuction(price_step=0.01, grid_export_price=0.0)
    for p_imp_raw in np.linspace(0.05, 0.95, 100):
        p_imp_f32 = float(np.float32(p_imp_raw))
        grid = build_price_grid(p_imp_f32, step=0.01, export_price=0.0)
        for k, target_p in enumerate(grid):
            # Encode via float32 action normalized against both float32 obs price and float64 CSV price
            for denom in (p_imp_f32, float(p_imp_raw)):
                p_norm_f32 = float(np.float32(target_p / denom))
                decoded_p = min(p_norm_f32, 1.0) * p_imp_f32
                buy_vec = uda._steps_to_grid_vector([(2.0, decoded_p)], grid)
                sell_vec = uda._steps_to_grid_vector([(-2.0, decoded_p)], grid)
                assert buy_vec[k] == pytest.approx(2.0, abs=1e-9)
                if target_p <= p_imp_f32 + 1e-7:
                    assert sell_vec[k] == pytest.approx(-2.0, abs=1e-9)
        # Strict off-grid midpoint (0.015 -> buy must floor to 0.01, sell must ceil to 0.02)
        if grid.size >= 3:
            mid_p = float(grid[1]) + 0.004  # 40% into interval -> well outside price_tol (<= 1% of step)
            assert uda._steps_to_grid_vector([(1.0, mid_p)], grid)[1] == pytest.approx(1.0, abs=1e-9)
            assert uda._steps_to_grid_vector([(-1.0, mid_p)], grid)[2] == pytest.approx(-1.0, abs=1e-9)

    # DEFECT-1b: Native float32 entity table action at $0.10 on $0.30 tariff clears 5.0 kWh at $0.10
    f32_dir = tmp_path / "f32"
    f32_dir.mkdir()
    f32_schema = _write_synthetic_p2p_dataset(
        f32_dir,
        building_specs=[
            {"name": "B1", "load_kwh": np.full(3, 5.0)},
            {"name": "B2", "load_kwh": np.full(3, 0.5), "pv_nominal_power_kw": 6.0, "solar_w_per_kw": np.full(3, 1000.0)},
        ],
        n_steps=2,
        prices=np.full(3, 0.30),
        interface="entity",
        community_market={"enabled": True, "type": "uniform_double_auction", "attributes": {"price_step": 0.01, "max_bid_quantity_kwh": 10.0}},
    )
    env_f32 = CityLearnEnv(f32_schema)
    obs_e, _ = env_f32.reset()
    p_next_col = env_f32.entity_specs["tables"]["building"]["features"].index("market_next_grid_import_price")
    p_next_val = float(obs_e["tables"]["building"][0, p_next_col])
    act_e = {
        "tables": {
            "building": np.array(
                [[0.5, 0.10 / p_next_val], [-0.5, 0.10 / p_next_val]],
                dtype=np.float32,
            ),
            "charger": np.zeros((0, 0), dtype=np.float32),
            "deferrable_appliance": np.zeros((0, 0), dtype=np.float32),
        }
    }
    assert env_f32.action_space.contains(act_e)
    obs_e1, _, _, _, _ = env_f32.step(act_e)
    assert obs_e1["meta"]["community_market"]["cleared_price"] == pytest.approx(0.10, abs=1e-9)
    assert obs_e1["meta"]["community_market"]["cleared_volume_kwh"] == pytest.approx(5.0, abs=1e-6)

    # MED-1 + MED-2: flat RBCMarketPolicy unaffected by entity_market=False; inactive_observations sentinel safe
    m1_dir = tmp_path / "m1"
    m1_dir.mkdir()
    m1_base = _write_synthetic_p2p_dataset(
        m1_dir,
        building_specs=[
            {"name": "B1", "load_kwh": np.array([1.5, 2.0, 2.5, 1.5]), "battery_capacity_kwh": 10.0, "battery_power_kw": 5.0},
            {"name": "B2", "load_kwh": np.array([0.5, 0.5, 0.5, 0.5]), "pv_nominal_power_kw": 6.0, "solar_w_per_kw": np.full(4, 1000.0), "battery_capacity_kwh": 10.0, "battery_power_kw": 5.0},
        ],
        n_steps=3,
        prices=np.full(4, 0.15),
        community_market={"enabled": True, "type": "uniform_double_auction", "attributes": {"price_step": 0.01, "max_bid_quantity_kwh": 10.0}},
    )
    m1_with_false_bundle = deepcopy(m1_base)
    m1_with_false_bundle["observation_bundles"] = {"entity_market": False}
    costs_pair = []
    for sc in (m1_base, m1_with_false_bundle):
        e = CityLearnEnv(sc)
        pol = RBCMarketPolicy(e)
        o, _ = e.reset()
        while not e.terminated:
            o, _, _, _, _ = e.step(pol.predict(o))
        costs_pair.append(sum(float(sum(b.net_electricity_consumption_cost[:e.time_step])) for b in e.buildings))
    assert costs_pair[0] == pytest.approx(costs_pair[1], abs=1e-12)

    m2_sc = deepcopy(m1_base)
    m2_sc["buildings"]["B1"]["inactive_observations"] = ["market_cleared_quantity_kwh"]
    env_m2 = CityLearnEnv(m2_sc)
    pol_m2 = RBCMarketPolicy(env_m2)
    obs_m2, _ = env_m2.reset()
    act_m2_t0 = pol_m2.predict(obs_m2)
    bess_idx = env_m2.action_names[0].index("electrical_storage")
    assert act_m2_t0[0][bess_idx] == pytest.approx(0.0, abs=1e-9)

    # MED-3: dynamic add_member cloning leaves zero leaked member in Episode 2 metadata or observation_space
    dyn_dir = tmp_path / "dyn_reset"
    dyn_dir.mkdir()
    dyn_sc = _write_synthetic_p2p_dataset(
        dyn_dir,
        building_specs=[
            {"name": "B1", "load_kwh": np.full(5, 2.0)},
            {"name": "B2", "load_kwh": np.full(5, 1.0), "pv_nominal_power_kw": 5.0, "solar_w_per_kw": np.full(5, 1000.0)},
        ],
        n_steps=4,
        interface="entity",
        community_market={"enabled": True, "type": "uniform_double_auction", "attributes": {"price_step": 0.01}},
    )
    dyn_sc["topology_mode"] = "dynamic"
    dyn_sc["topology_events"] = [
        {"time_step": 2, "operation": "add_member", "source_member_id": "B2", "target_member_id": "Clone_99"},
    ]
    env_dyn = CityLearnEnv(dyn_sc)
    env_dyn.reset()
    ep1_t0_scales = dict(env_dyn.get_metadata()["community_market"]["bid_quantity_scale_kwh"])
    ep1_t0_high = env_dyn.observation_space["tables"]["district"].high.copy()
    pol_dyn = RBCMarketPolicy(env_dyn)
    obs_d = env_dyn.observations
    while not env_dyn.terminated:
        obs_d, _, _, _, _ = env_dyn.step(pol_dyn.predict(obs_d))
    assert "Clone_99" in env_dyn.get_metadata()["community_market"]["bid_quantity_scale_kwh"]
    env_dyn.reset()
    ep2_t0_scales = dict(env_dyn.get_metadata()["community_market"]["bid_quantity_scale_kwh"])
    ep2_t0_high = env_dyn.observation_space["tables"]["district"].high.copy()
    assert ep2_t0_scales == ep1_t0_scales
    assert np.allclose(ep2_t0_high, ep1_t0_high)

    # MED-4: custom mechanism clearing above grid tariff satisfies observation_space.contains(obs) in flat and entity
    for iface in ("flat", "entity"):
        hp_dir = tmp_path / f"hp_{iface}"
        hp_dir.mkdir()
        hp_sc = _write_synthetic_p2p_dataset(
            hp_dir,
            building_specs=[
                {"name": "B1", "load_kwh": np.full(3, 2.0)},
                {"name": "B2", "load_kwh": np.full(3, 1.0)},
            ],
            n_steps=2,
            prices=np.full(3, 0.20),
            interface=iface,
            community_market={"enabled": True, "type": f"{__name__}._HighPriceCustomAuction", "attributes": {"max_bid_quantity_kwh": 5.0}},
        )
        env_hp = CityLearnEnv(hp_sc)
        env_hp.reset()
        pol_hp = RBCMarketPolicy(env_hp)
        o_hp, _, _, _, _ = env_hp.step(pol_hp.predict(env_hp.observations))
        if iface == "flat":
            for i in range(2):
                assert env_hp.observation_space[i].contains(np.asarray(o_hp[i], dtype=env_hp.observation_space[i].dtype))
        else:
            assert env_hp.observation_space["tables"]["building"].contains(o_hp["tables"]["building"])
            assert env_hp.observation_space["tables"]["district"].contains(o_hp["tables"]["district"])

    # MED-6a: in multi-building participants, phantom seller T1 (physically importing +1 kWh) gets 0.0 backed export!
    bk_dir = tmp_path / "bk"
    bk_dir.mkdir()
    bk_sc = _write_synthetic_p2p_dataset(
        bk_dir,
        building_specs=[
            {"name": "T1", "load_kwh": np.full(3, 1.0), "pv_nominal_power_kw": 0.0},
            {"name": "T2", "load_kwh": np.full(3, 0.0), "pv_nominal_power_kw": 4.0, "solar_w_per_kw": np.full(3, 1000.0)},
            {"name": "Buyer", "load_kwh": np.full(3, 4.0), "pv_nominal_power_kw": 0.0},
        ],
        n_steps=2,
        community_market={
            "enabled": True,
            "type": "uniform_double_auction",
            "attributes": {"price_step": 0.01, "participants": {"team": ["T1", "T2"]}, "max_bid_quantity_kwh": 10.0},
        },
    )
    env_bk = CityLearnEnv(bk_sc)
    env_bk.reset()
    env_bk.step([[-0.4, 0.10], [0.0, 0.50], [0.4, 0.90]])
    env_bk.step([[0.0, 0.50], [0.0, 0.50], [0.0, 0.50]])
    df_bk = env_bk.evaluate_v2(include_business_as_usual=False)
    t1_backed = float(df_bk.loc[(df_bk["name"] == "T1") & (df_bk["cost_function"] == "building_community_market_backed_export_total_kwh"), "value"].iloc[0])
    t2_backed = float(df_bk.loc[(df_bk["name"] == "T2") & (df_bk["cost_function"] == "building_community_market_backed_export_total_kwh"), "value"].iloc[0])
    assert t1_backed == pytest.approx(0.0, abs=1e-9)
    assert t2_backed == pytest.approx(3.0, abs=1e-6)

    # LOW-1: instantiated SettlementMechanism object passes IndependentBalanceAudit
    sm_dir = tmp_path / "sm_obj"
    sm_dir.mkdir()
    sm_sc = _write_synthetic_p2p_dataset(
        sm_dir,
        building_specs=[
            {"name": "B1", "load_kwh": np.full(3, 2.0)},
            {"name": "B2", "load_kwh": np.full(3, 0.5), "pv_nominal_power_kw": 3.0, "solar_w_per_kw": np.full(3, 1000.0)},
        ],
        n_steps=2,
        community_market={
            "enabled": True,
            "type": SettlementMechanism(local_price_ratio_to_grid_import=0.6, settlement_version=2, grid_export_price=0.04),
        },
    )
    env_sm = CityLearnEnv(sm_sc)
    env_sm.reset()
    with IndependentBalanceAudit(env_sm) as audit_sm:
        while not env_sm.terminated:
            env_sm.step([[], []])
        assert audit_sm.finish()["status"] == "pass"


@pytest.mark.parametrize("bid_levels", [1, 2])
def test_buyer_with_an_import_price_below_the_export_price_takes_the_grid(tmp_path, bid_levels):
    """A buy bid was raised to the export price, so the buyer paid 0.08 EUR/kWh for energy that costs it 0.03."""

    schema = _write_synthetic_p2p_dataset(
        tmp_path,
        building_specs=[{"name": name, "load_kwh": 2.0, "pv_nominal_power_kw": 0.0} for name in ("Buyer", "Seller")],
        n_steps=2,
        community_market={
            "enabled": True,
            "type": "uniform_double_auction",
            "attributes": {"bid_levels": bid_levels, "grid_export_price": 0.08, "max_bid_quantity_kwh": 2.0},
        },
        prices=[0.30, 0.30, 0.30],
    )
    pricing = pd.read_csv(tmp_path / "pricing.csv")
    pricing[:] = 0.03
    pricing.to_csv(tmp_path / "cheap.csv", index=False)
    schema["buildings"]["Buyer"]["pricing"] = "cheap.csv"
    env = CityLearnEnv(schema)
    try:
        env.reset()

        # The buyer accepts the highest price it can state, and the seller the lowest.
        bids = {"Buyer": {"quantity": 1.0, "price": 1.0}, "Seller": {"quantity": -1.0, "price": 0.0}}
        actions = [
            [bids[building.name]["price" if "price" in action else "quantity"] for action in names]
            for building, names in zip(env.buildings, env.action_names)
        ]
        observations, *_ = env.step(actions)
        cleared = [o[n.index("market_cleared_quantity_kwh")] for o, n in zip(observations, env.observation_names)]
        assert cleared == pytest.approx([0.0, 0.0])

        env.step(actions)
        assert env.buildings[0].net_electricity_consumption_cost[1] == pytest.approx(2.0 * 0.03)
    finally:
        env.close()
