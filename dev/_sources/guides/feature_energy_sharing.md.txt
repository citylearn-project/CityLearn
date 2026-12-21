# Energy sharing

When one member of a community produces more solar energy than it needs,
CityLearn can pass that surplus to the members that need energy at the same
moment, before any of it goes to the grid. The seller earns more than the grid
would pay, and the buyer pays less than the grid would charge. This is an
accounting rule that CityLearn applies after each time step, called
*settlement*: nobody bids, and the controller does not change.

| | |
|---|---|
| Part of the schema | `community_market`, with `type: "settlement"` |
| What the controller decides | Nothing new: sharing changes the bills, not the actions |
| How it is measured | The bill of the community with and without sharing, and the energy shared |
| Public dataset to try | `pt_rec_4` (needs the `parquet` extra) |

## How it works

Without sharing, every member deals with the grid alone. It pays its own price
for the energy that it imports, and the energy that it exports earns nothing.

With sharing turned on, CityLearn does three things at the end of every time
step:

1. **It finds the energy that can stay in the community.** It adds up the
   surplus of the members that export and the needs of the members that
   import. The smaller of the two totals is shared.
2. **It divides that energy.** Each seller provides a share in proportion to
   its surplus. The buyers receive equal shares, but none receives more than it
   needs, and what one cannot take goes to the others.
3. **It prices each part.** For the energy that it shares, a member pays or
   receives a fraction of its own grid import price, 80 % by default. The rest
   is traded with the grid: the remaining imports pay the normal price, and the
   remaining exports receive the export price set in the schema, zero by
   default.

The physical simulation is the same with and without sharing. For the same
actions, the batteries, the heat pumps and the chargers behave as before, and
only the bills change.

## In the schema

This excerpt is from `pt_rec_4`, a renewable energy community of four homes:

```json
{
  "community_market": {
    "enabled": true,
    "type": "settlement",
    "attributes": {
      "local_price_ratio_to_grid_import": 0.8,
      "grid_export_price": 0.0
    }
  }
}
```

| Key | What it means |
|---|---|
| `enabled` | The switch. With `false`, or with no block at all, every member deals with the grid alone. |
| `type` | The kind of sharing. `"settlement"` is the one that this page describes. |
| `local_price_ratio_to_grid_import` | The price of the energy shared, as a fraction of the grid import price. A number from 0 to 1; the default is 0.8. |
| `grid_export_price` | What the grid pays for the surplus that the community could not use, in EUR/kWh. The default is 0. |
| `settlement_version` | `2` lets the grid pay for exports. With the default, `1`, exports to the grid earn nothing and `grid_export_price` must stay at 0. |

Two more keys change the rule for some members: `tariff_files` gives a member
its own prices for each time step, in place of the single ratio, and
`import_member_weights` gives some buyers a larger share of the energy shared.

## What the controller sees and does

Sharing adds no action and no observation. A controller that works without
sharing works with it. A reward based on the bill, such as `CostReward`,
receives the bill after sharing.

## What it is not

- **Not a market.** Nobody bids, and the price follows a fixed rule. When the
  controllers must decide prices and quantities themselves, use the
  [peer-to-peer market](community_market_modes.md).
- **One kind of sharing in each community.** A community uses the grid alone,
  settlement, the peer-to-peer market or a rule of your own. They cannot be
  combined. With [several communities](feature_several_communities.md), each
  community chooses its own.
- **No network between the members.** Any member can supply any other:
  settlement does not look at the lines between them or at their limits.

## How it is measured

The [community market](kpis_reference.md#community-market) family compares two
bills for the same energy flows: the bill with sharing,
`district_cost_community_market_settled_total_eur`, and the bill if every member
had dealt with the grid alone,
`district_cost_community_market_counterfactual_total_eur`. The difference is the
saving, `district_cost_community_market_savings_total_eur`, and
`district_energy_grid_community_market_local_traded_total_kwh` is the energy
shared. The three bills also exist for each member, with `building` in place
of `district`. In these names, `district` means the whole community.

This example runs one day of `citylearn_challenge_2022_phase_all_plus_evs`
with sharing turned on and the business-as-usual controller, and prints these
four KPIs. It sets `settlement_version` to 2 so that the grid pays 0.04 EUR/kWh
for exports. It runs with the core installation.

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

On this day the members shared 101.8 kWh. The community paid 112.66 EUR
instead of 122.97 EUR, a saving of 10.31 EUR, or about 8 %. The controller did
nothing different.

The file is
[`examples/share_energy_in_the_community.py`](https://github.com/citylearn-project/CityLearn/blob/master/examples/share_energy_in_the_community.py).

## All the options

- [Settlement attributes](schema_reference.md#settlement-attributes-settlementmechanism)
  in the schema reference, with every key, its default and its unit.
- [Community market](kpis_reference.md#community-market) in the KPIs reference,
  with the rule of settlement written as formulas.

## Next

[Peer-to-peer market](community_market_modes.md)
