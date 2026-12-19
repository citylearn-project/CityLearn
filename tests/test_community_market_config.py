# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Invalid `community_market` settings fail at construction instead of being ignored (#366)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("gymnasium")

from citylearn.citylearn import CityLearnEnv
from citylearn.internal.market_config import parse_community_market
from citylearn.market import MarketClearingResult, MarketMechanism
from test_market_phase_invariants import _rollout_zero_actions, _write_residual_market_schema

ROOT = Path(__file__).resolve().parents[1]
BUILDINGS = ["Building_A", "Building_B"]


class _DummyCustomMechanism(MarketMechanism):
    def __init__(self, *, spread_factor: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.spread_factor = float(spread_factor)

    def clear(self, *, bids_by_building, grid_import_prices, grid_export_prices, building_names, time_step):
        return MarketClearingResult.empty(building_names)


def _schema(tmp_path, *, enabled=True, market_type="settlement", attributes=None, top_extra=None):
    path = _write_residual_market_schema(tmp_path)
    schema = json.loads(path.read_text(encoding="utf-8"))
    schema["root_directory"] = str(path.parent)
    base_attrs = {"local_price_ratio_to_grid_import": 0.8} if market_type == "settlement" else {}
    if attributes is not None:
        base_attrs.update(attributes)
    market_block = {"enabled": enabled}
    if market_type is not None:
        market_block["type"] = market_type
    if attributes is not None or market_type == "settlement":
        market_block["attributes"] = base_attrs
    if top_extra:
        market_block.update(top_extra)
    schema["community_market"] = market_block
    return schema


@pytest.mark.parametrize(
    "market_type, attributes, top_extra, message",
    [
        ("settlement", {}, {"enable": True}, r"unknown key\(s\): 'enable' \(did you mean 'enabled'\?\)"),
        # Clean break: flat v3.9 keys at top level of community_market fail with migration guidance.
        (None, None, {"local_price_ratio_to_grid_import": 0.8}, "community_market.type"),
        (None, None, {"intra_community_sell_ratio": 0.8}, "community_market.type"),
        (None, None, {}, "community_market.type is required"),
        ("unknown_auction", {}, None, "Unknown community_market.type"),
        ("settlement", {"intra_community_sell_ratio": 0.5}, None, "unknown key"),
        ("settlement", {"local_price_ratio_to_grid_import": "0,7"}, None, "must be a number"),
        ("settlement", {"local_price_ratio_to_grid_import": "0.7"}, None, "must be a number"),
        ("settlement", {"local_price_ratio_to_grid_import": None}, None, "must be a number"),
        ("settlement", {"local_price_ratio_to_grid_import": True}, None, "must be a number"),
        ("settlement", {"local_price_ratio_to_grid_import": float("nan")}, None, "must be finite"),
        ("settlement", {"local_price_ratio_to_grid_import": 1.5}, None, "between 0 and 1"),
        ("settlement", {"local_price_ratio_to_grid_import": -0.1}, None, "between 0 and 1"),
        ("settlement", {"grid_export_price": 0.05}, None, 'settlement_version": 2'),
        ("settlement", {"grid_export_price": 0.05, "settlement_version": 1}, None, 'settlement_version": 2'),
        ("settlement", {"grid_export_price": 0.05, "settlement_version": 2.0}, None, "must be one of 1, 2"),
        ("settlement", {"settlement_version": 2.5}, None, "must be one of 1, 2"),
        ("settlement", {"settlement_version": 3}, None, "must be one of 1, 2"),
        ("settlement", {"settlement_version": True}, None, "must be one of 1, 2"),
        ("settlement", {"grid_export_price": "0.05", "settlement_version": 2}, None, "grid_export_price must be a number"),
        ("settlement", {"grid_export_price": float("inf"), "settlement_version": 2}, None, "grid_export_price must be finite"),
        ("settlement", {"import_member_weights": {"Building_Z": 1.0}}, None, "not in the schema: 'Building_Z'"),
        ("settlement", {"import_member_weights": {"Building_A": "heavy"}}, None, "import_member_weights.Building_A must be a number"),
        ("settlement", {"import_member_weights": {"Building_A": -1.0}}, None, "must not be negative"),
        ("settlement", {"import_member_weights": [1.0, 2.0]}, None, "import_member_weights must be a mapping"),
        ("settlement", {"tariff_files": {"Building_Z": "tariff.csv"}}, None, "tariff_files names building"),
        ("settlement", {}, {"kpis": {"community_local_trade_enabled": False}}, r"did you mean 'community_local_traded_enabled'"),
        ("settlement", {"matching_granularity": "per_device"}, None, "matching_granularity"),
        ("settlement", {"counterfactual": "grid_only_without_local_matching"}, None, "counterfactual must be one of grid_only"),
        ("uniform_double_auction", {"price_step": 0.0}, None, "price_step must be > 0"),
        ("uniform_double_auction", {"price_step": -0.01}, None, "price_step must be > 0"),
        ("uniform_double_auction", {"bid_levels": 0}, None, "bid_levels must be >= 1"),
        ("uniform_double_auction", {"bid_levels": 1.5}, None, "bid_levels must be a positive integer"),
        ("uniform_double_auction", {"bid_levels": True}, None, "bid_levels must be a positive integer"),
        ("uniform_double_auction", {"max_bid_quantity_kwh": -5.0}, None, "max_bid_quantity_kwh must be > 0"),
        ("uniform_double_auction", {"participants": {"team": ["Building_Z"]}}, None, "not in the schema: 'Building_Z'"),
        ("uniform_double_auction", {"participants": {"t1": ["Building_A"], "t2": ["Building_A"]}}, None, "claimed by multiple participants"),
        ("uniform_double_auction", {"participants": {"team": []}}, None, "must not be empty"),
    ],
)
def test_invalid_market_settings_fail_at_construction(tmp_path, market_type, attributes, top_extra, message):
    schema = _schema(tmp_path, market_type=market_type, attributes=attributes, top_extra=top_extra)
    with pytest.raises(ValueError, match=message):
        CityLearnEnv(schema, central_agent=True, random_seed=0)


def test_market_section_must_be_a_mapping(tmp_path):
    schema = _schema(tmp_path)
    schema["community_market"] = True
    with pytest.raises(ValueError, match="community_market must be a mapping"):
        CityLearnEnv(schema, central_agent=True, random_seed=0)


@pytest.mark.parametrize(
    "attrs, ratio, export_price, weights",
    [
        ({}, 0.8, 0.0, {}),
        ({"local_price_ratio_to_grid_import": 1}, 1.0, 0.0, {}),
        ({"local_price_ratio_to_grid_import": 0}, 0.0, 0.0, {}),
        ({"grid_export_price": 0.0, "settlement_version": 1}, 0.8, 0.0, {}),
        ({"grid_export_price": 0.05, "settlement_version": 2}, 0.8, 0.05, {}),
        ({"grid_export_price": 0.05, "settlement_version": "2"}, 0.8, 0.05, {}),
        ({"counterfactual": "grid_only", "matching_granularity": "aggregate_building"}, 0.8, 0.0, {}),
        ({"import_member_weights": {"Building_A": 2, "Building_B": 0.0}}, 0.8, 0.0, {"Building_A": 2.0, "Building_B": 0.0}),
        ({"import_member_weights": None, "tariff_files": None}, 0.8, 0.0, {}),
    ],
)
def test_valid_settlement_settings_resolve(attrs, ratio, export_price, weights):
    parsed = parse_community_market({"enabled": True, "type": "settlement", "attributes": attrs}, BUILDINGS)
    assert parsed["type"] == "settlement"
    assert parsed["local_price_ratio_to_grid_import"] == ratio
    assert parsed["grid_export_price"] == export_price
    assert parsed["import_member_weights"] == weights


def test_custom_market_mechanism_resolves_by_python_path():
    path = f"{__name__}._DummyCustomMechanism"
    parsed = parse_community_market(
        {"enabled": True, "type": path, "attributes": {"spread_factor": 0.25, "bid_levels": 2}},
        BUILDINGS,
    )
    assert parsed["enabled"] is True
    assert parsed["type"] == path
    assert isinstance(parsed["mechanism"], _DummyCustomMechanism)
    assert parsed["mechanism"].spread_factor == 0.25
    assert parsed["mechanism"].bid_levels == 2


def test_disabled_market_is_still_validated(tmp_path):
    schema = _schema(tmp_path, enabled=False, attributes={"local_price_ratio_to_grid_import": 1.5})
    with pytest.raises(ValueError, match="between 0 and 1"):
        CityLearnEnv(schema, central_agent=True, random_seed=0)


def test_every_bundled_market_configuration_is_valid():
    found = 0
    for path in sorted((ROOT / "data" / "datasets").glob("**/*.json")):
        try:
            schema = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(schema, dict) or "community_market" not in schema:
            continue
        buildings = schema.get("buildings")
        parsed = parse_community_market(schema["community_market"], list(buildings) if buildings else None)
        assert parsed["type"] == "settlement", path
        assert (parsed["local_price_ratio_to_grid_import"], parsed["grid_export_price"]) == (0.8, 0.0), path
        found += 1
    assert found >= 10


@pytest.mark.parametrize(
    "mutate",
    [
        lambda env: setattr(env, "community_market_sell_ratio", 0.5),
        lambda env: setattr(env, "community_market_grid_export_price", 0.05),
        lambda env: setattr(env, "community_market_import_member_weights", {"Building_A": 3.0}),
        lambda env: setattr(env, "community_market_local_enabled", False),
    ],
)
@pytest.mark.parametrize("before_reset", [True, False])
def test_bau_reference_rejects_market_attributes_changed_after_construction(tmp_path, mutate, before_reset):
    env = CityLearnEnv(_schema(tmp_path), central_agent=True, random_seed=0)
    try:
        if before_reset:
            mutate(env)
            _rollout_zero_actions(env)
        else:
            _rollout_zero_actions(env)
            mutate(env)
        with pytest.raises(ValueError, match="community market settings differ"):
            env.evaluate_v2(include_business_as_usual=True)
        env.evaluate_v2(include_business_as_usual=False)
    finally:
        env.close()


def test_bau_reference_follows_market_changed_through_the_schema(tmp_path):
    env = CityLearnEnv(_schema(tmp_path), central_agent=True, random_seed=0)
    try:
        env.schema["community_market"]["attributes"]["local_price_ratio_to_grid_import"] = 0.5
        env._configure_community_market()
        _rollout_zero_actions(env)
        env.evaluate_v2(include_business_as_usual=True)
    finally:
        env.close()


def test_annual_rec_generator_market_block_loads(tmp_path):
    """The annual REC suite generator writes `counterfactual`; its schemas must still load."""
    from scripts.generate_annual_rec_suite import community_market_config

    market = community_market_config(BUILDINGS)
    assert market["type"] == "settlement"
    assert market["attributes"]["counterfactual"] == "grid_only"
    schema = _schema(tmp_path)
    schema["community_market"] = market
    env = CityLearnEnv(schema, central_agent=True, random_seed=0)
    try:
        assert env.community_market_enabled
        assert env.community_market_import_member_weights == {name: 1.0 for name in BUILDINGS}
    finally:
        env.close()
