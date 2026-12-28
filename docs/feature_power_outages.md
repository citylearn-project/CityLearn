# Power outages

During a power outage a building is cut from the grid. It can use only what it
has: its PV system, its battery, its storage tanks and, if you allow it, the
cars that are connected. CityLearn simulates outages to show how long a
building keeps its services and how much demand is left without supply.

| | |
|---|---|
| Part of the schema | `power_outage` of each building |
| What the controller decides | Nothing new: it prepares for outages with the storage it controls |
| How it is measured | The energy that was not served and the comfort during outages |
| Public dataset to try | `citylearn_challenge_2023_phase_1` (needs the `dynamics` extra) |

## How it works

Outages come from one of two sources. A column of the dataset can say, for each
time step, whether there is an outage. Or CityLearn can draw them at random
from two numbers that grid operators publish: how often the supply is
interrupted in a year, and how long an interruption lasts.

During an outage the building serves its loads in a fixed order with the energy
that it has. The loads that cannot wait come first, then the flexible
appliances, and the storage charges with what is left. Demand that cannot be
served is recorded as unserved energy. The limits of the connection do not
apply, because there is no connection.

## In the schema

This excerpt is from the building `Building_1` of
`citylearn_challenge_2023_phase_1`. Outages are drawn at random, with about 1.4
interruptions in a year that last about 5.5 hours each:

```json
{
  "power_outage": {
    "stochastic_power_outage": true,
    "stochastic_power_outage_model": {
      "type": "citylearn.power_outage.ReliabilityMetricsPowerOutage",
      "attributes": {"saifi": 1.436, "caidi": 331.2}
    }
  }
}
```

| Key | What it means |
|---|---|
| `simulate_power_outage` | The switch for this building. It can also be set when the environment is created. |
| `stochastic_power_outage` | `true` draws the outages at random. `false` reads the `power_outage` column of the dataset. |
| `saifi` | Interruptions in a year. |
| `caidi` | Minutes that an interruption lasts. |
| `start_time_steps` | Time steps of the day, counted from midnight, at which an interruption can start. Step 0 starts at 00:00, which is hour 1 of the dataset. In an hourly simulation, `[16, 17, 18]` allows starts at 16:00, 17:00 and 18:00. The default, `null`, allows every step. |
| `vehicle_to_building` | `true` lets a connected car supply the building during an outage. |

In this dataset the switch is off in the schema, so turn it on when you create
the environment. The dataset covers one month, and at 1.4 interruptions in a
year its buildings have no outage in that month, so this example also raises
`saifi` to one interruption every ten days:

```python
from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet

schema = DataSet().get_schema("citylearn_challenge_2023_phase_1")

for building in schema["buildings"].values():
    building["power_outage"]["stochastic_power_outage_model"]["attributes"]["saifi"] = 36.5

env = CityLearnEnv(schema, simulate_power_outage=True)
```

## What the controller sees and does

The observation `power_outage` is 1 during an outage. There is no action for
outages. A controller prepares by keeping energy in the battery and in the
tanks, which has a cost on normal days.

## What it is not

- **An outage affects a building, not the grid.** Each building has its own
  outages. CityLearn does not model a fault that spreads through a network.
- **A car is not a backup by default.** A connected car supplies the building
  only with `vehicle_to_building`, and it can then leave with less charge than
  it needs.
- **Not the same as a limit of zero.** With an electrical limit of 0 kW the
  building stays connected. See [electrical limits](feature_electrical_limits.md).

## How it is measured

The [thermal-service audit](kpis_reference.md#thermal-service-audit) reports
the share of the demand that was not served during outages,
`district_thermal_service_audit_outage_unserved_service_ratio`, and the comfort
during outages, `district_thermal_service_audit_outage_discomfort_ratio`. Both
are empty in a run without outages.

## All the options

- [Power outages](schema_reference.md#power-outages) in the schema reference,
  with the order in which the loads are served.

## Next

[Time steps from one hour to one second](feature_time_resolution.md)
