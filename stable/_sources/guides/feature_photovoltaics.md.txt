# Photovoltaics (PV)

A building can have a photovoltaic (PV) system: solar panels that produce
electricity when the sun shines. The building uses that energy first, and what
is left can charge a battery, supply the other members or go to the grid.

| | |
|---|---|
| Part of the schema | `pv` of each building |
| What the controller decides | Nothing: the generation is given. The controller decides what to do with it |
| How it is measured | Solar self-consumption |
| Public dataset to try | `citylearn_challenge_2022_phase_all_plus_evs` |

## How it works

The energy that a PV system produces comes from the dataset, in one of two
forms.

**A profile for 1 kW.** This is the default (`generation_mode: "per_kw"`). The
dataset holds what 1 kW of panels produces at each time step, and CityLearn
multiplies it by the installed power. Changing the installed power in the
schema changes the generation.

**The measured energy.** With `generation_mode: "absolute"` the dataset holds
the energy that the real system produced, and CityLearn uses it as it is.

At each time step the building adds up its loads and its generation. A surplus
leaves the building, and a controller with a battery, a car or a flexible
appliance can use it instead.

## In the schema

This excerpt is from the building `Building_1` of
`citylearn_challenge_2022_phase_all_plus_evs`:

```json
{
  "pv": {
    "type": "citylearn.energy_model.PV",
    "attributes": {"nominal_power": 12.0}
  }
}
```

`nominal_power` is the installed PV power, in kW. The generation series is the
column `solar_generation` of the data file of the building.

## What the controller sees and does

There is no action for the PV system. The controller observes the generation of
the current time step and the solar irradiance of the weather file, with its
forecasts, which it can use to estimate the generation of the coming hours.

## What it is not

- **The generation is not computed from the weather.** It is a series in the
  dataset. Changing the weather file does not change it.
- **The controller cannot curtail the PV system.** It produces what the data
  say.
- **No inverter or voltage model.** The PV system is a flow of energy at the
  connection of the building.
- **Sizing from a weather file is a separate step.** CityLearn can size a PV
  system before the simulation with NREL's PVWatts model. See
  [Connect with other simulators](https://www.citylearn.net/other_simulators.html).

## How it is measured

The [solar self-consumption](kpis_reference.md#solar-self-consumption) family
reports the share of the PV energy that the community uses itself,
`district_solar_self_consumption_ratio_self_consumption_ratio`. The
[energy provenance](kpis_reference.md#energy-provenance) family follows where
the PV energy went: to the buildings, into storage or to the grid, for example
`district_energy_provenance_pv_grid_export_kwh`.

## All the options

- [PV](schema_reference.md#pv) in the schema reference, with every attribute.
- [Autosizing](schema_reference.md#autosizing), to let CityLearn size the
  system.
- [PV datasets](dataset_reference.md#pv-datasets) in the dataset reference.

## Next

[Batteries](feature_batteries.md)
