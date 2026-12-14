# Community market and settlement modes

Portuguese version: [pt/community_market_modes.md](pt/community_market_modes.md).

CityLearn separates each building's public electricity grid tariff (`pricing.csv`) from the community layer configured under `schema["community_market"]`. Choose the mode that matches the decision problem of your study:

| Mode | Schema configuration | Choose it when | Added actions and observations |
|---|---|---|---|
| Grid-only | Omit `community_market` or set `{"enabled": false}` | Each building settles independently with the electricity grid at its retail import and export tariffs. | None |
| Ex-post community settlement | `{"enabled": true, "type": "settlement", "attributes": {...}}` | Same-step community surpluses and deficits are matched after physical execution using a tariff ratio, per-member tariffs, or importer weights, without bidding. | None (`uses_bids = False`) |
| Step-ahead P2P uniform double auction | `{"enabled": true, "type": "uniform_double_auction", "attributes": {...}}` | Controllers submit step-ahead buy and sell price-quantity bid curves, discover an endogenous clearing price, and dispatch storage or multi-building portfolios against locked forward contracts. | `market_bid_quantity`, `market_bid_price` (or `_1..K`); 6 `market_*` observations and `entity_market` bundle |
| Custom market mechanism | `{"enabled": true, "type": "package.CustomMechanism", "attributes": {...}}` | You want to evaluate a custom clearing rule (such as pay-as-bid, midpoint pricing, or an operator spread) within CityLearn's step lifecycle and KPI suite. | Controlled by `uses_bids` and `bid_levels` on your `MarketMechanism` subclass |

All modes are mutually exclusive within one community environment. In `MultiCommunityEnv`, different communities in the same portfolio can run different configurations (`enabled: false`, `settlement`, `uniform_double_auction`, or a custom `MarketMechanism`).

## Grid-only operation

Omit `community_market` or set `"enabled": false` when buildings do not trade locally:

```json
{
  "community_market": {
    "enabled": false
  }
}
```

Each building pays the retail import price in `pricing.csv` for positive net consumption (`e_{i,t} > 0`) and earns zero on exports unless a market mechanism with `grid_export_price` is active. No bidding actions or market observations are added, and runtime overhead is zero.

## Ex-post community settlement

Ex-post settlement (`type: "settlement"`, implemented by `citylearn.market.SettlementMechanism`) is an accounting rule applied after physical imports and exports are realized at interval `t`, rather than a bidding market. Controllers choose only physical equipment actions (`electrical_storage`, chargers, HVAC, flexible appliances). Once interval `t` finishes, CityLearn pools realized member exports `max(-e_{i,t}, 0)` against realized member imports `max(e_{i,t}, 0)` within the same step:

1. Local volume equals `min(total_export, total_import)` when `local_trading_enabled` is `true` (or `0` when `local_trading_enabled` is `false`, which prices pure grid operation with per-member tariffs and feed-in export revenue).
2. Exporters share local sales proportionally to their physical export, while importers receive local supply proportionally to `max(e_{i,t}, 0) * weight_i` (`import_member_weights`).
3. Each matched kWh is billed at `local_price_ratio_to_grid_import * grid_import_price` (or the local buy/sell columns in `tariff_files`), while unmatched imports pay the grid import tariff and unmatched exports receive `grid_export_price` when `"settlement_version": 2` (`0` under `"settlement_version": 1`).

```python
from citylearn.agents.baseline import RBCCommunityPolicy
from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet

schema = DataSet().get_schema("citylearn_challenge_2022_phase_all_plus_evs")
schema["community_market"] = {
    "enabled": True,
    "type": "settlement",
    "attributes": {
        "local_price_ratio_to_grid_import": 0.8,
        "settlement_version": 2,
        "grid_export_price": 0.04,
    },
}

env = CityLearnEnv(schema, episode_time_steps=25, render_mode="none", random_seed=0)
try:
    agent = RBCCommunityPolicy(env)
    observations, _ = env.reset(seed=0)
    while not env.terminated:
        observations, _, _, _, _ = env.step(agent.predict(observations))
    kpis = env.evaluate_v2(include_business_as_usual=False)
    savings = float(
        kpis.loc[
            kpis["cost_function"] == "district_cost_community_market_savings_total_eur",
            "value",
        ].iloc[0]
    )
finally:
    env.close()
```

See [Settlement attributes](schema_reference.md#settlement-attributes-settlementmechanism) for every `attributes` key, including per-member `tariff_files` and `import_member_weights`. Legacy CityLearn 3.9 flat keys placed directly under `community_market` outside `attributes` raise `ValueError` at environment construction.

## Step-ahead P2P uniform double auction

The uniform double auction (`type: "uniform_double_auction"`, implemented by `citylearn.market.UniformDoubleAuction`) introduces endogenous price discovery while preserving the standard single-call Gymnasium `env.step(actions)` loop.

### Single-step lifecycle

Each building's action vector bundles physical equipment commands for interval `t` with step-ahead market bids for interval `t + 1`:

1. **Initial state (`env.reset()`):** At `t = 0`, no prior auction has cleared for the opening interval, so locked contracts start at zero (`q_{i,0} = 0`, `market_cleared_price = 0.0`, `market_cleared_quantity_kwh = 0.0`) while `market_next_grid_import_price` and `market_next_grid_export_price` already publish the tariff bounds for slot `t = 1`.
2. **Physical execution (`t`):** Calling `env.step(actions)` applies physical equipment commands at interval `t`. Stationary battery commands remain normalized power actions in `[-1, 1]`.
3. **Contractual financial settlement (`t`):** Each participant settles its locked forward quantity `q_{i,t}` at the locked clearing price `p*_t`, while any physical deviation `e_{i,t} - q_{i,t}` settles against the electricity grid (`max(e_{i,t} - q_{i,t}, 0)` at `grid_import_price`, `max(q_{i,t} - e_{i,t}, 0)` at `grid_export_price`). Selling locally without exporting physical energy (`q_{i,t} < 0` with `e_{i,t} >= 0`) therefore triggers automatic grid buy-back at the retail import tariff.
4. **Clock advance and step-ahead clearing (`t + 1`):** CityLearn advances to `t + 1`, applies any scheduled dynamic topology events, and clears the bids submitted during `step(actions)` across the active community members to lock `(p*_{t+1}, q_{i,t+1})`. The observations returned by `step(actions)` expose this locked contract so the controller can adjust physical dispatch during interval `t + 1`.

### Bid encoding, stepped curves, and observations

When `bid_levels` is `1` (default), CityLearn appends `market_bid_quantity` in `[-1, 1]` and `market_bid_price` in `[0, 1]` to each building's active actions. Setting `"bid_levels": K` (`K > 1`) appends `market_bid_quantity_1`, `market_bid_price_1`, ..., `market_bid_quantity_K`, `market_bid_price_K` so an agent can submit a stepped marginal-value bid curve (for example, one price-quantity pair for inflexible solar surplus and another for discretionary battery arbitrage):

- **Quantity decoding:** `quantity_kwh = action_q * scale_kwh`, where positive values buy (`> 0`) and negative values sell (`< 0`). By default, `scale_kwh` is derived automatically from each building's peak load, PV capacity, storage power, and EV charger limits over the step duration; set `attributes.max_bid_quantity_kwh` to impose an explicit uniform scale.
- **Limit-price decoding:** `limit_price = p_exp + action_p * (p_imp - p_exp)`, using the target slot's `market_next_grid_export_price` (`p_exp`) and `market_next_grid_import_price` (`p_imp`), snapped onto the discrete price grid `build_price_grid(p_imp, step=price_step, export_price=p_exp)`.
- **Clearing rule:** `UniformDoubleAuction` nets opposing buy and sell bids within the same participant so nobody trades with itself, maximizes cleared volume `min(D(p), S(p))`, breaks ties by minimum imbalance `|D(p) - S(p)|` and then the midpoint grid index, fills the short side in full, and rations the long side pro rata.
- **Observations:** In `flat` mode, every building receives `market_cleared_price`, `market_cleared_quantity_kwh`, `market_next_grid_import_price`, `market_next_grid_export_price`, `market_last_clearing_price`, and `market_last_clearing_volume_kwh`. In `entity` mode, the `entity_market` bundle adds the building-level contract columns, district clearing columns, and `observations["meta"]["community_market"]` ([Interfaces](interfaces_flat_entity.md), [Observations reference](observations_reference.md)).

### Multi-building teams and physical provenance

To group several buildings into one bidding portfolio or student team, map participant identifiers to building lists under `attributes.participants`:

```json
{
  "community_market": {
    "enabled": true,
    "type": "uniform_double_auction",
    "attributes": {
      "price_step": 0.01,
      "bid_levels": 2,
      "grid_export_price": 0.04,
      "participants": {
        "team_alpha": ["Building_1", "Building_2"]
      }
    }
  }
}
```

Unclaimed buildings trade individually. Within a multi-building participant, orders are aggregated before market clearing and opposing delivery mismatches (`e_{m,t} - q_{m,t}`) are pooled internally across teammates before any residual hits the grid, without affecting external peers.

CityLearn keeps financial billing separate from physical energy and carbon provenance. While financial settlement prices forward contracts `q_{i,t}` and grid residuals `e_{i,t} - q_{i,t}`, physical solar self-consumption and carbon accounting track realized physical exports and imports `min(physical_export, physical_import)`. Unbacked financial sales never create synthetic solar energy or distort carbon emissions, and `*_community_market_backed_export_total_kwh` measures how much cleared local export was physically delivered ([KPIs reference](kpis_reference.md#community-market)).

### Reference policy, reward, and histories

Use `citylearn.agents.baseline.RBCMarketPolicy` ([Baselines](baselines.md#rule-based-baselines)) as a causal non-learning reference controller when a bid-based market is active, and `citylearn.reward_function.CostReward` when training learning agents on settled electricity bills. After or during an episode, inspect `env.community_market_clearing_history` (order books, demand and supply curves, cleared prices, and volumes) and `env.community_market_settlement_history` (per-building settled costs, local/grid kWh, and counterfactual savings):

```python
from citylearn.agents.baseline import RBCMarketPolicy
from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet
from citylearn.reward_function import CostReward

schema = DataSet().get_schema("citylearn_challenge_2022_phase_all_plus_evs")
schema["community_market"] = {
    "enabled": True,
    "type": "uniform_double_auction",
    "attributes": {
        "price_step": 0.01,
        "bid_levels": 2,
        "grid_export_price": 0.04,
    },
}

env = CityLearnEnv(
    schema,
    episode_time_steps=25,
    reward_function=CostReward,
    render_mode="none",
    random_seed=0,
)
try:
    agent = RBCMarketPolicy(env)
    observations, _ = env.reset(seed=0)
    while not env.terminated:
        observations, _, _, _, _ = env.step(agent.predict(observations))
    kpis = env.evaluate_v2(include_business_as_usual=False)
    clearing_steps = len(env.community_market_clearing_history)
finally:
    env.close()
```

## Write a custom market mechanism

Just as `reward_function` accepts any `RewardFunction` subclass, `schema["community_market"]["type"]` accepts any importable `citylearn.market.MarketMechanism` subclass (or an instantiated `MarketMechanism` object in Python).

### Contract of `MarketMechanism`

Subclass `citylearn.market.MarketMechanism` (`uses_bids = True` by default) to implement a custom bidding and clearing rule:

1. **`__init__(self, ..., **kwargs)`:** Accept your mechanism's parameters from `community_market.attributes` and forward `**kwargs` to `super().__init__(**kwargs)` so `bid_levels`, `grid_export_price`, `participants`, and `max_bid_quantity_kwh` remain configurable from the schema.
2. **`clear(self, *, bids_by_building, grid_import_prices, grid_export_prices, building_names, time_step) -> MarketClearingResult`:** Receive decoded physical-unit bids `[(quantity_kwh, limit_price_eur_per_kwh), ...]` per active building (`quantity_kwh > 0` for buy orders, `< 0` for sell orders) and return a `MarketClearingResult`:
   - `building_quantities_kwh` must be finite and balance to zero across `building_names` (`abs(sum(building_quantities_kwh.values())) <= 1e-6`). Use `MarketClearingResult.empty(building_names=building_names)` when no trade clears.
   - Set `price` for uniform-price clearing. When buyers and sellers settle at distinct prices (such as pay-as-bid auctions or mechanisms with an operator fee), populate `building_prices={building_name: price_eur_per_kwh}`; CityLearn settles each building at its own price and records the net operator surplus or subsidy in `district_cost_community_market_operator_balance_total_eur`.
   - Call `self.resolve_participants(building_names)` if you want your mechanism to support multi-building portfolios configured in `attributes.participants`.
3. **Optional hooks:** Override `reset(self)` to clear episode-local state on stateful mechanisms, `price_bounds(self, grid_min, grid_max)` to tighten observation-space price bounds if your clearing prices obey known limits, and `get_metadata(self)` to record custom hyperparameters in exported experiment manifests.

```python
from citylearn.agents.baseline import RBCMarketPolicy
from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet
from citylearn.market import MarketClearingResult, MarketMechanism
from citylearn.reward_function import CostReward


class MidpointAuction(MarketMechanism):
    def __init__(self, fee_eur_per_kwh=0.01, **kwargs):
        super().__init__(**kwargs)
        self.fee_eur_per_kwh = float(fee_eur_per_kwh)

    def clear(self, *, bids_by_building, grid_import_prices, grid_export_prices, building_names, time_step):
        names = [str(n) for n in building_names]
        midpoint = 0.5 * (
            sum(grid_import_prices[n] for n in names) / len(names)
            + sum(grid_export_prices[n] for n in names) / len(names)
        )
        buy_p = midpoint + 0.5 * self.fee_eur_per_kwh
        sell_p = midpoint - 0.5 * self.fee_eur_per_kwh
        buys = {n: sum(q for q, p in bids_by_building.get(n, ()) if q > 0 and p >= buy_p) for n in names}
        sells = {n: sum(-q for q, p in bids_by_building.get(n, ()) if q < 0 and p <= sell_p) for n in names}
        net_buy = {n: max(buys[n] - sells[n], 0.0) for n in names}
        net_sell = {n: max(sells[n] - buys[n], 0.0) for n in names}
        vol = min(sum(net_buy.values()), sum(net_sell.values()))
        if vol <= 1.0e-9:
            return MarketClearingResult.empty(building_names=names)
        b_fill = vol / sum(net_buy.values())
        s_fill = vol / sum(net_sell.values())
        quantities = {n: net_buy[n] * b_fill - net_sell[n] * s_fill for n in names}
        prices = {n: (buy_p if quantities[n] > 0 else sell_p if quantities[n] < 0 else midpoint) for n in names}
        return MarketClearingResult(
            price=midpoint,
            volume_kwh=vol,
            participant_quantities_kwh=dict(quantities),
            building_quantities_kwh=quantities,
            building_prices=prices,
        )


schema = DataSet().get_schema("citylearn_challenge_2022_phase_all_plus_evs")
schema["community_market"] = {
    "enabled": True,
    "type": MidpointAuction(fee_eur_per_kwh=0.01, bid_levels=1, grid_export_price=0.04),
}

env = CityLearnEnv(schema, episode_time_steps=25, reward_function=CostReward, render_mode="none", random_seed=0)
try:
    agent = RBCMarketPolicy(env)
    observations, _ = env.reset(seed=0)
    while not env.terminated:
        observations, _, _, _, _ = env.step(agent.predict(observations))
    kpis = env.evaluate_v2(include_business_as_usual=False)
finally:
    env.close()
```

To declare the same mechanism in a standalone `schema.json` file, place the class in an importable module (for example `my_project/markets.py`) and reference its dotted path:

```json
{
  "community_market": {
    "enabled": true,
    "type": "my_project.markets.MidpointAuction",
    "attributes": {
      "fee_eur_per_kwh": 0.01,
      "bid_levels": 1,
      "grid_export_price": 0.04
    }
  }
}
```

For a complete runnable script covering both `UniformDoubleAuction` and multi-building participant support in a custom `MarketMechanism`, see `examples/p2p_market_auction.py`.
