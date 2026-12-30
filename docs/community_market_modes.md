# Peer-to-peer market

In a peer-to-peer market the members of a community trade energy with one
another at a price that they set themselves. At each time step every building
bids to buy or to sell energy for the next time step, and an auction sets one
local price for all of them. Unlike [energy sharing](feature_energy_sharing.md),
the controller takes part: the bids are part of its actions.

| | |
|---|---|
| Part of the schema | `community_market`, with `type: "uniform_double_auction"` |
| What the controller decides | A bid for each building: how much energy to buy or sell in the next time step, and at what price |
| How it is measured | The energy traded, the local price, and the bill of the community with and without the market |
| Public dataset to try | None turns it on: [Run a peer-to-peer market](https://www.citylearn.net/usage/p2p_market.html) adds it to `citylearn_challenge_2022_phase_all_plus_evs` |

## How it works

The market runs inside the usual call to `env.step(actions)`. At each time
step:

1. **The controller acts and bids.** Its actions hold the commands for the
   devices in this time step and the bids of each building for the next one.
2. **CityLearn runs the time step** with the device commands, as it does
   without a market.
3. **CityLearn settles the time step.** Each building pays or receives the
   local price for the energy of its contract. The difference between the
   contract and what the building really imported or exported is traded with
   the grid.
4. **CityLearn clears the bids for the next time step.** The auction sets the
   local price and the contract of each building, and the observations that
   `step` returns show them, so the controller can prepare.

At the first time step there is no contract yet, and every building deals with
the grid alone.

**The auction.** The possible prices run from the grid export price to the
grid import price, in steps of `price_step`. At each price, the auction adds up
the energy that the buyers want and the energy that the sellers offer, and it
chooses the price at which the most energy changes hands. Every trade happens
at that one price. If the buyers want more than the sellers offer, every seller
sells all that it offered, and the buyers share that energy in proportion to
their bids; the reverse holds when the sellers offer more. A building never
trades with itself. Because a bid price lies between the grid prices of the
building, a building that bids alone never buys above its grid import price or
sells below the grid export price. If its import price is below the export
price, it can only sell, because the grid is cheaper than any seller.

**A contract is a promise, not energy.** The devices do what the controller
commands, whatever the contract says. A building that sold 2 kWh but exports
only 1 kWh buys the missing 1 kWh from the grid at the import price. A building
that bought 2 kWh but needs only 1 kWh sells the extra 1 kWh to the grid at the
export price.

**Teams.** `participants` groups several buildings into one bidder. Their bids
are added up before the auction: at each price, the members' orders that stand
at that price offset each other. After the time step, the gaps between the
contracts and the real flows of the members are balanced inside the team
first, and only the rest goes to the grid. The energy inside a team has one
price, halfway between the mean import price and the mean export price of its
members. A member can therefore pay more than its own import price or, when
import prices are below the export price, receive less than the export price.

## In the schema

No public dataset has a peer-to-peer market. This is the block that
[Run a peer-to-peer market](https://www.citylearn.net/usage/p2p_market.html)
adds to the schema of `citylearn_challenge_2022_phase_all_plus_evs`:

```json
{
  "community_market": {
    "enabled": true,
    "type": "uniform_double_auction",
    "attributes": {
      "price_step": 0.01,
      "bid_levels": 2,
      "grid_export_price": 0.04
    }
  }
}
```

| Key | What it means |
|---|---|
| `enabled` | The switch. With `false`, or with no block at all, every building deals with the grid alone. |
| `type` | The kind of sharing. `"uniform_double_auction"` is the auction that this page describes. |
| `price_step` | The step between two possible prices, in EUR/kWh. The default is 0.01. |
| `bid_levels` | The number of price and quantity pairs in the bid of each building. The default is 1. |
| `grid_export_price` | What the grid pays for exports, in EUR/kWh, and the lowest price of the auction. The default is 0. |
| `participants` | Teams of buildings that bid as one, for example `{"team_a": ["Building_1", "Building_2"]}`. By default each building bids alone. |
| `max_bid_quantity_kwh` | The energy of a bid of 1, in kWh. By default CityLearn sets it for each building from the most energy that the building can exchange with the grid in one time step. |

**A market rule of your own.** `type` can also be the import path of your own
class, for example `"my_project.markets.MidpointAuction"`, with its parameters
in `attributes`. The class is a subclass of `citylearn.market.MarketMechanism`
with a method `clear`: it receives the bids of each building, in kWh and
EUR/kWh, and the grid prices, and it returns the price and what each building
buys or sells, which must add up to zero.
[Run a peer-to-peer market](https://www.citylearn.net/usage/p2p_market.html)
has a complete example, a midpoint auction with a fee for the market operator.

## What the controller sees and does

With `bid_levels` at 1, each building has two more actions:

| Action | What it does |
|---|---|
| `market_bid_quantity` | From -1 to 1. A positive value buys and a negative value sells. CityLearn multiplies it by `max_bid_quantity_kwh` of the building. |
| `market_bid_price` | From 0 to 1. 0 is the grid export price and 1 the grid import price of the next time step. For a buyer it is the highest price it accepts, and for a seller the lowest. The price of a buy bid is never above the import price, also when that is below the export price. |

With `bid_levels` above 1, the pairs are numbered, `market_bid_quantity_1`,
`market_bid_price_1` and so on, and make a curve: for example, one price for
the solar surplus and another for the energy of the battery.

With the entity interface, the bids are columns of the `building` table of
actions, and the observation bundle `entity_market` is turned on. Its
`building` table shows the contract of the building for the coming time step,
`market_cleared_price` and `market_cleared_quantity_kwh`, and the grid prices
that bound the next bid, `market_next_grid_import_price` and
`market_next_grid_export_price`. Its `district` table shows the price and the
volume of the coming contract and of the last one. With the flat interface,
each building receives six `market_*` observations with the same content.

`RBCMarketPolicy` is a rule-based controller that bids, and it is the reference
to compare with. `CostReward` gives as reward the bill after the market.

## What it is not

- **A contract does not create energy.** A building that sells without
  exporting adds no solar energy to the community. The provenance and emission
  KPIs follow the real flows, whatever the contracts say.
- **One kind of sharing in each community.** A community uses the grid alone,
  [energy sharing](feature_energy_sharing.md), the peer-to-peer market or a rule
  of your own. They cannot be combined. With
  [several communities](feature_several_communities.md), each community chooses
  its own.
- **Not a wholesale market.** The grid prices are data. The local price moves
  between them, and the community cannot change them.
- **The auction does not know the electrical limits.** It clears bids, not
  flows. A building that cannot deliver its contract settles the difference
  with the grid.

## How it is measured

The [community market](kpis_reference.md#community-market) family compares the
bill with the market, `district_cost_community_market_settled_total_eur`, with
the bill if every member had dealt with the grid alone,
`district_cost_community_market_counterfactual_total_eur`. The difference is the
saving, `district_cost_community_market_savings_total_eur`.

Five KPIs describe the auction: the share of the auctions that traded,
`district_community_market_clearing_rate_ratio`, the average local price,
`district_community_market_clearing_price_mean_eur_per_kwh`, the same weighted
by the energy traded,
`district_community_market_clearing_price_volume_weighted_eur_per_kwh`, the
energy traded, `district_community_market_traded_volume_total_kwh`, and the
part of the energy sold that was really exported,
`district_community_market_backed_export_total_kwh`. With a rule of your own
that gives buyers and sellers different prices,
`district_cost_community_market_operator_balance_total_eur` is the money that
the market keeps.

After a run, `env.community_market_clearing_history` holds every auction, with
its bids, its price and its volume, and
`env.community_market_settlement_history` holds the bill of each building at
each time step.

## All the options

- [Auction attributes](schema_reference.md#uniform_double_auction-attributes-uniformdoubleauction)
  in the schema reference, with every key and its default, and
  [how bids are cleared and settled](schema_reference.md#ex-post-settlement-vs-step-ahead-auction-clearing),
  step by step.
- The bid actions in the [actions reference](actions_reference.md#action-names),
  and the market observations in the
  [observations reference](observations_reference.md#entity-tables).
- [Community market](kpis_reference.md#community-market) in the KPIs reference,
  with every formula.
- [Run a peer-to-peer market](https://www.citylearn.net/usage/p2p_market.html),
  with a complete script for the auction and for a rule of your own.

## Next

[Demand response](feature_demand_response.md)
