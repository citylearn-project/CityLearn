# Batteries

A building can have a battery. It stores energy at one time and gives it back
at another: it keeps the midday solar energy for the evening, or it buys from
the grid when the price is low. Moving energy in time is the simplest thing a
controller can do to lower a bill.

![PV generation, battery charge/discharge, building demand and grid exchange share the building connection.](../assets/images/pv-storage-flow.svg)

| | |
|---|---|
| Part of the schema | `electrical_storage` of each building |
| What the controller decides | When the battery charges and discharges, and how fast |
| How it is measured | The use and the wear of the batteries |
| Public dataset to try | `citylearn_challenge_2022_phase_all_plus_evs` |

## How it works

The battery has a capacity in kWh and a power in kW. Three things make it
different from an ideal store of energy:

- Charging and discharging lose some energy.
- The charging power falls when the battery is nearly full.
- The capacity shrinks slowly with use.

A battery cannot go below the reserve that `depth_of_discharge` sets.

## In the schema

This excerpt is from the building `Building_1` of
`citylearn_challenge_2022_phase_all_plus_evs`:

```json
{
  "electrical_storage": {
    "type": "citylearn.energy_model.Battery",
    "attributes": {
      "capacity": 6.4,
      "nominal_power": 5.0,
      "efficiency": 0.9,
      "capacity_loss_coefficient": 1e-05,
      "loss_coefficient": 0.0
    }
  }
}
```

| Key | What it means |
|---|---|
| `capacity` | Size of the battery, in kWh. |
| `nominal_power` | Power of the battery, in kW. |
| `efficiency` | Share of the energy that comes back after a full charge and discharge. |
| `capacity_loss_coefficient` | Share of the capacity lost for each full cycle. |
| `loss_coefficient` | Share of the stored energy that leaks away each hour. |

## What the controller sees and does

The action `electrical_storage` goes from -1 to 1, as a share of the power of
the battery. A positive value charges the battery and a negative value
discharges it. The battery applies what its power, its state of charge and the
limits of the connection allow, which can be less than the request.

The controller observes the state of charge of the battery and the energy that
the building exchanges with the grid.

## What it is not

- **Not the battery of a car.** The battery of an electric vehicle is part of
  the car and is controlled through its charger. See
  [electric vehicles and chargers](feature_electric_vehicles.md).
- **Efficiency is for the round trip.** A datasheet value for one direction,
  such as 0.95, must be entered as its square, 0.9025.
- **Values left out are drawn at random.** Several attributes that the schema
  leaves out, such as the efficiency and the power curves, are drawn at random,
  so they change with the seed. Set them to keep them fixed.
- **No cell chemistry.** The battery is a store of energy with losses and wear,
  without voltages or temperatures.

## How it is measured

The [batteries](kpis_reference.md#batteries) family reports the energy that
went through the batteries, `district_battery_total_throughput_kwh`, the number
of full cycles, `district_battery_health_equivalent_full_cycles_count`, and the
capacity that was lost, `district_battery_health_capacity_fade_ratio`. More use
is not better or worse in itself: read it beside the cost.

## All the options

- [Battery](schema_reference.md#battery) in the schema reference, with every
  attribute, its default and its unit.
- [Autosizing](schema_reference.md#autosizing), to let CityLearn size the
  battery from the data.

## Next

[Electric vehicles and chargers](feature_electric_vehicles.md)
