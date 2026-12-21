# Heating, cooling and hot water

A building can have a device for cooling, one for heating and one for domestic
hot water. Each device can have a storage tank beside it, which lets the
building produce cold or heat at one time and use it at another.

| | |
|---|---|
| Part of the schema | `cooling_device`, `heating_device`, `dhw_device` and the three `..._storage` keys of each building |
| What the controller decides | When each tank charges and discharges. In buildings with a temperature model, also how much the heat pump delivers |
| How it is measured | Comfort, and the service during outages |
| Public dataset to try | `citylearn_challenge_2023_phase_1` (needs the `dynamics` extra) |

## How it works

CityLearn models a building in one of two ways, and the `type` of the building
chooses between them.

**The demand comes from the data.** This is the default. The dataset says how
much cooling, heating and hot water the building needs at each time step. The
devices deliver it and their electricity use follows. The controller cannot
change the demand; it decides when the tanks charge and discharge, which moves
the electricity use in time.

**The indoor temperature responds to the controller.** With the building type
`citylearn.building.LSTMDynamicsBuilding`, a model trained on data of that
building predicts the indoor temperature from the weather and from the heating
or cooling delivered. The controller now chooses how much the heat pump
delivers, and comfort becomes a result of its decisions.

The devices are heat pumps (`HeatPump`) or electric heaters (`ElectricHeater`).
The efficiency of a heat pump changes with the outdoor temperature. The tanks
(`StorageTank`) lose a small share of their energy each hour.

## In the schema

The devices are keys of a building. This excerpt is from the building
`Building_1` of `citylearn_challenge_2023_phase_1`:

```json
{
  "type": "citylearn.building.LSTMDynamicsBuilding",
  "cooling_device": {
    "type": "citylearn.energy_model.HeatPump",
    "attributes": {"nominal_power": 4.11, "efficiency": 0.2535}
  },
  "dhw_storage": {
    "type": "citylearn.energy_model.StorageTank",
    "attributes": {"capacity": 2.283}
  }
}
```

`nominal_power` is the electric power of the heat pump in kW, and `efficiency`
scales how much cooling or heating it gives for each kWh of electricity.
`capacity` is the size of the tank in kWh of heat. A device that is absent from
the schema does not exist in the building.

## What the controller sees and does

| Action | What it does |
|---|---|
| `cooling_storage`, `heating_storage`, `dhw_storage` | Charge the tank with a positive value and discharge it with a negative one. |
| `cooling_device`, `heating_device` | In a building with a temperature model: how much cooling or heating to deliver, from 0 to 1. |
| `cooling_or_heating_device` | The same in one action: negative cools and positive heats. |

The controller observes, among others, the indoor temperature, its set point,
the demand and the state of charge of each tank.

## What it is not

- **Not a building physics engine.** CityLearn does not compute heat flows
  through walls and windows. The demand is data, or the temperature comes from a
  model that was trained for one building. You cannot change the insulation of
  a building in the schema.
- **A temperature model belongs to its building.** Each one is a file of
  trained weights in the dataset. A new building needs its own trained model.
- **Comfort needs set points and occupants.** Comfort is measured only at the
  time steps when someone is in the building. Without the set-point or the
  occupant-count columns in the data of a building, its comfort KPIs are empty.

## How it is measured

The [thermal-service audit](kpis_reference.md#thermal-service-audit) reports
the share of the occupied time steps outside the comfort band, pooled over all
the members, in `district_thermal_service_audit_discomfort_ratio`. It is the row
to use when you compare controllers. The
[comfort and resilience](kpis_reference.md#comfort-and-resilience) family
reports too cold and too hot apart, as the mean of the buildings, for example
`district_comfort_resilience_discomfort_cold_ratio`.

## All the options

- [HVAC devices](schema_reference.md#hvac-devices),
  [thermal storage](schema_reference.md#thermal-storage) and
  [thermal dynamics](schema_reference.md#thermal-dynamics) in the schema
  reference.
- [Building types](schema_reference.md#building-types), including the ones
  where occupants change the set point.

## Next

[Photovoltaics (PV)](feature_photovoltaics.md)
