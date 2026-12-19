# Share energy inside the community

When one building produces more solar energy than it needs, CityLearn can sell
that surplus to the neighbours that need energy at the same moment, before any
of it goes to the grid. The seller earns more than the grid would pay, and the
buyer pays less than the grid would charge.

This page describes the simplest form of sharing, called *settlement*. It is an
accounting rule that CityLearn applies after each time step. Nobody bids, and
your controller does not change.

| | |
|---|---|
| On by default | No |
| Turned on with | `community_market.enabled` in the schema |
| New actions or observations | None |
| New KPIs | The community bill with and without sharing, the saving and the energy traded |

## How it works

Without sharing, every building deals with the grid alone. It pays its own
tariff for the energy that it imports, and the energy that it exports earns
nothing.

With sharing turned on, CityLearn does three things at the end of every time
step:

1. **It finds the energy that can stay in the community.** It adds up the
   surplus of the buildings that exported and the shortfall of the buildings
   that imported. The smaller of the two totals can be traded between
   neighbours.
2. **It divides that energy.** Each seller sells in proportion to what it
   exported, and each buyer receives in proportion to what it imported.
3. **It prices each part.** Energy traded inside the community costs a fraction
   of the grid import price of the member, 80 % by default. The rest is traded
   with the grid: the remaining imports pay the normal tariff, and the
   remaining exports receive the export price that you set.

The physical simulation is the same with and without sharing. For the same
actions, the batteries, the heat pumps and the chargers behave as before, and
only the bills change.

## When to use it

Use settlement when the members of a community share their surplus and the
bills are computed afterwards. It answers the question "how much does this
community save by sharing?" for any controller, because the controller needs no
change.

Choose the
[peer-to-peer market](community_market_modes.md#step-ahead-p2p-uniform-double-auction)
instead when the controllers must decide prices and quantities themselves.

## Turn it on

Add this block to the schema, the file that describes your community:

```json
{
  "community_market": {
    "enabled": true,
    "type": "settlement",
    "attributes": {
      "local_price_ratio_to_grid_import": 0.8,
      "settlement_version": 2,
      "grid_export_price": 0.04
    }
  }
}
```

| Key | What it means |
|---|---|
| `enabled` | The switch. With `false`, or with no block at all, every building deals with the grid alone. |
| `type` | The kind of sharing. `"settlement"` is the one that this page describes. |
| `local_price_ratio_to_grid_import` | The price of the energy traded inside the community, as a fraction of the grid import price. A number from 0 to 1; the default is 0.8. |
| `grid_export_price` | What the grid pays for the surplus that the community could not use, in EUR/kWh. The default is 0. |
| `settlement_version` | `2` lets the grid pay for exports. With the default, `1`, exports to the grid earn nothing and `grid_export_price` must stay at 0. |

## Try it

This example runs one day of a public community with the business-as-usual
controller and prints the bill with and without sharing. It runs with the core
installation.

```python
from citylearn.agents.baseline import BusinessAsUsualAgent
from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet

schema = DataSet().get_schema("citylearn_challenge_2022_phase_all_plus_evs")

# The switch: surplus solar energy is sold to the neighbours before the grid.
schema["community_market"] = {
    "enabled": True,
    "type": "settlement",
    "attributes": {
        "local_price_ratio_to_grid_import": 0.8,
        "settlement_version": 2,
        "grid_export_price": 0.04,
    },
}

env = CityLearnEnv(schema, episode_time_steps=24, render_mode="none")
agent = BusinessAsUsualAgent(env)
observations, info = env.reset(seed=0)
terminated = truncated = False

while not (terminated or truncated):
    actions = agent.predict(observations)
    observations, rewards, terminated, truncated, info = env.step(actions)

kpis = env.evaluate_v2()
selected = [
    "district_cost_community_market_counterfactual_total_eur",
    "district_cost_community_market_settled_total_eur",
    "district_cost_community_market_savings_total_eur",
    "district_energy_grid_community_market_local_traded_total_kwh",
]
print(kpis.loc[
    (kpis["level"] == "district") & kpis["cost_function"].isin(selected),
    ["cost_function", "value"],
].to_string(index=False))
env.close()
```

It prints:

```text
                                               cost_function      value
     district_cost_community_market_counterfactual_total_eur 122.969216
            district_cost_community_market_savings_total_eur  10.311716
            district_cost_community_market_settled_total_eur 112.657500
district_energy_grid_community_market_local_traded_total_kwh 101.844670
```

| Result | Meaning |
|---|---|
| `..._counterfactual_total_eur` | The bill of the community if every member had bought from and sold to the grid alone. |
| `..._settled_total_eur` | The bill of the community with sharing. |
| `..._savings_total_eur` | The difference between the two. |
| `..._local_traded_total_kwh` | The energy that the members traded among themselves. |

In the names of the indicators, `district` means the whole community.

On this day the members traded 101.8 kWh among themselves. The community paid
112.66 EUR instead of 122.97 EUR, a saving of 10.31 EUR, or about 8 %. The
controller did nothing different.

The file is
[`examples/share_energy_in_the_community.py`](https://github.com/citylearn-project/CityLearn/blob/master/examples/share_energy_in_the_community.py).

## What it adds

- **Actions and observations:** none. A controller that works without sharing
  works with it.
- **KPIs:** the bill with sharing, the bill without it, the saving and the
  energy traded, for the community and for each member. The
  [KPI reference](kpis_reference.md) lists them.

## Works with, and limits

- **One kind of sharing in each community.** A community uses the grid alone,
  settlement, the peer-to-peer market or your own rule. They cannot be
  combined.
- **Several communities.** In a
  [multi-community run](multi_community_reference.md), each community chooses
  its own kind of sharing.
- **A different price for each member.** `tariff_files` gives a member its own
  prices for each time step, in place of the single ratio.
- **Uneven shares.** `import_member_weights` gives some buyers a larger share
  of the local energy.

## All the options

- [Settlement attributes](schema_reference.md#settlement-attributes-settlementmechanism)
  lists every key, its default and its unit.
- [Community market and settlement modes](community_market_modes.md) explains
  the rules in full, the peer-to-peer market and how to write your own rule.
