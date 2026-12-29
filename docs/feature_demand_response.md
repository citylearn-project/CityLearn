# Demand response

In demand response, a grid operator asks the community to use less power, or
more, during a given period, and pays for it. CityLearn reads these requests
from a file, shows them to the controller and settles them afterwards: what was
asked, what was delivered and what it earned.

| | |
|---|---|
| Part of the schema | `demand_response`, with `enabled: true` |
| What the controller decides | Nothing new: it answers with the batteries, the chargers and the appliances it already controls |
| How it is measured | The response delivered, the revenue and the penalties |
| Public dataset to try | `citylearn_challenge_2022_phase_all_demand_response` |
| Interface | Entity only |

## How it works

Each request has a start, an end, a direction and a target power for the whole
community. A direction of `down` asks for less load and `up` asks for more.

To know how much the community changed, CityLearn needs a reference. It takes
the average power of the community in the period just before the request, one
hour by default, and keeps it fixed for the request. The response delivered is
the difference between that reference and the real power.

After each time step of a request, CityLearn pays the energy delivered up to
the target at the price of the request, and it charges a penalty for the part
of the target that was not delivered, beyond a small tolerance.

## In the schema

This excerpt is from `citylearn_challenge_2022_phase_all_demand_response`:

```json
{
  "interface": "entity",
  "demand_response": {
    "enabled": true,
    "requests_file": "demand_response_requests.csv",
    "baseline_method": "rolling_pre_event_average",
    "baseline_window_seconds": 3600
  }
}
```

The requests file has one row for each request. These are the first two of that
dataset:

```text
request_id,issuer,direction,start_time_step,end_time_step,target_power_kw,activation_price_eur_per_kwh,shortfall_penalty_eur_per_kwh,tolerance_power_kw
dr_day_002_evening_down,dso,down,24,26,20.0,0.35,1.20,1.0
dr_day_004_midday_up,tso,up,84,86,10.0,0.25,0.80,0.5
```

The first asks the community to lower its load by 20 kW from time step 24 to
26. It pays 0.35 EUR for each kWh delivered and charges 1.20 EUR for each kWh
that is missing, with a tolerance of 1 kW.

## What the controller sees and does

With the observation bundle `entity_demand_response` turned on, the `district`
table shows whether a request is active, its direction, its target and the
reference power. There is no action for demand response. The controller
changes the load of the community with the devices that it already controls.

## What it is not

- **Not a market.** The requests and their prices are data. The community does
  not bid, and it cannot refuse a request.
- **One request at a time.** Requests that overlap are not accepted.
- **Some requests are settled with zeros.** This happens when the period before
  the request starts before the episode, or when members join or leave during
  the request.
- **An outage counts as a response.** A building without grid power draws
  nothing from the grid. In a `down` request, CityLearn then counts the
  average power of the building before the request as its delivery: a positive
  amount if the building drew grid power, a negative amount if it exported.

## How it is measured

The [demand response](kpis_reference.md#demand-response) family reports the
revenue, the penalties and their balance,
`district_demand_response_net_revenue_total_eur`, and the share of the target
that was delivered, `district_demand_response_compliance_ratio`.

## All the options

- [Demand response](schema_reference.md#demand-response) in the schema
  reference, with every column of the requests file and the settlement rules.

## Next

[Several communities](feature_several_communities.md)
