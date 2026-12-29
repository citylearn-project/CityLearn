# Electric vehicles and chargers

A building can have chargers, and electric vehicles (EVs) come and go at them.
Each visit has an arrival, a departure and a charge that the driver needs at
departure. The controller decides how fast each car charges while it is
connected.

![An EV's connection window runs from its state of charge at arrival to the state of charge it needs at departure, with charging actions while connected.](../assets/images/ev-service-window.svg)

| | |
|---|---|
| Part of the schema | `chargers` of each building, and `electric_vehicles_def` for the cars |
| What the controller decides | The charging power of each connected car, and the discharge where the charger allows it |
| How it is measured | The share of cars that left with the charge they needed |
| Public dataset to try | `citylearn_challenge_2022_phase_all_plus_evs` |

## How it works

A charger and a car are two different things. The charger belongs to a
building and has a maximum power. The car has a battery. A schedule file for
each charger says which car is connected at each time step, when it leaves and
the state of charge it needs by then, so different cars can use the same
charger.

While a car is connected, the controller sets the power of the charger. A
charger with a discharging power above zero can also take energy from the car
and give it to the building, which is called vehicle-to-grid (V2G).

When the car leaves, CityLearn compares its state of charge with the one it
needed. This is the service that the controller must keep while it saves
money.

### Trips from a traffic simulator

By default the schedule file of a charger fixes the arrivals and the
departures. When the trips themselves matter, the schedule can come from the
traffic simulator SUMO (Simulation of Urban MObility). You can record the trips
once and replay them for every controller, or run SUMO beside CityLearn, so
that a charging decision changes a departure or a route.
[EV trips from a traffic simulator](mobility_modes.md) compares the two ways and
has an example of each. [External mobility providers](mobility_provider.md)
describes the interface of the live coupling.

## In the schema

This excerpt is from `citylearn_challenge_2022_phase_all_plus_evs`. The charger
is a key of the building `Building_1`, and the car is defined once for the
whole community:

```json
{
  "buildings": {
    "Building_1": {
      "chargers": {
        "charger_1_1": {
          "type": "citylearn.electric_vehicle_charger.Charger",
          "charger_simulation": "charger_1_1.csv",
          "attributes": {
            "max_charging_power": 11,
            "min_charging_power": 1.4,
            "max_discharging_power": 7.2,
            "efficiency": 0.95
          }
        }
      }
    }
  },
  "electric_vehicles_def": {
    "Electric_Vehicle_1": {
      "battery": {
        "type": "citylearn.energy_model.Battery",
        "attributes": {"capacity": 40, "nominal_power": 50, "depth_of_discharge": 0.85}
      }
    }
  }
}
```

| Key | What it means |
|---|---|
| `charger_simulation` | The schedule file of the charger: who is connected, until when and with which target. |
| `max_charging_power` | Power for an action of 1, in kW. |
| `min_charging_power` | Smallest charging power, in kW. A request below it gives no charging. |
| `max_discharging_power` | Power for an action of -1, in kW. With 0, the charger cannot discharge the car. |
| `battery.attributes.capacity` | Size of the battery of the car, in kWh. |

A charger power that is negative, infinite or not a number raises a
`ValueError` when the environment is created.

## What the controller sees and does

The action of a charger, `electric_vehicle_storage`
(`electric_vehicle_storage_<charger>` with the flat interface), goes from 0 to
1, as a share of its maximum charging power. When the charger can discharge,
the range starts at -1.

For each charger the controller observes whether a car is connected, its state
of charge, the state of charge it needs, the time left until it leaves and,
with the entity interface, the power that would get it there in time.
[Write your own controller](https://www.citylearn.net/usage/custom_controller.html)
uses these values in a complete example.

## What it is not

- **Driving is not simulated by CityLearn.** Arrivals and departures come from
  the schedule file. While a car is away, CityLearn does not follow its trip.
- **A car is not a battery of the building.** It can discharge only while it is
  connected, and only through a charger that allows it.
- **Discharging can cost the driver.** Nothing stops a controller from sending a
  car away with less charge than it needs. The KPIs report it.

## How it is measured

The [EV departure audit](kpis_reference.md#ev-departure-audit) counts every
departure and says whether the car had the charge it needed, when that was
possible at all. Start with
`district_ev_departure_audit_min_acceptable_service_feasible_ratio`: 1.0 means
that every car that could be served was served. The
[electric vehicles](kpis_reference.md#electric-vehicles) family adds the energy
charged and the energy given back, `district_ev_total_v2g_export_kwh`.

## All the options

- [Chargers](schema_reference.md#chargers) and
  [EV definitions](schema_reference.md#ev-definitions) in the schema reference.
- [Charger simulation columns](dataset_reference.md#charger-simulation-columns)
  in the dataset reference.
- [EV trips from a traffic simulator](mobility_modes.md), to take arrivals and
  trips from SUMO.
- [External mobility providers](mobility_provider.md), to connect EVs from
  another simulator while CityLearn runs.

## Next

[Flexible appliances](feature_flexible_appliances.md)
