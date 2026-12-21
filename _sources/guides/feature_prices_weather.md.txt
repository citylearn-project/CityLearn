# Prices, carbon and weather

Every community runs under three outside conditions: the price of electricity,
the carbon that each kWh from the grid carries, and the weather. They are data
of the dataset. The controller cannot change them, but most of what it does is
an answer to them: charge when the price is low, use the grid when it is clean.

| | |
|---|---|
| Part of the schema | `pricing`, `carbon_intensity` and `weather` of each building |
| What the controller decides | Nothing: it reads them, with forecasts |
| How it is measured | The cost and the emissions of the community |
| Public dataset to try | `citylearn_challenge_2022_phase_all_plus_evs` |

## How it works

Each of the three is a file with one row for each time step.

**Price.** The price of the electricity that a building imports, for each kWh.
It can change at every time step, which is how a tariff with cheap and
expensive hours is written. The file also holds three forecasts of the price.

**Carbon.** The carbon dioxide that one kWh from the grid carries at that time,
in kg. It changes with the power plants that are running.

**Weather.** The outdoor temperature, the humidity and the solar irradiance,
each with three forecasts. The temperature changes the efficiency of heat
pumps, and it is an input of the buildings that have a temperature model.

A building names its own three files, so two members of a community can have
different tariffs.

## In the schema

This excerpt is from the building `Building_1` of
`citylearn_challenge_2022_phase_all_plus_evs`:

```json
{
  "weather": "weather.csv",
  "carbon_intensity": "carbon_intensity.csv",
  "pricing": "pricing.csv"
}
```

| File | Columns | Unit |
|---|---|---|
| `pricing` | `electricity_pricing` and three forecasts | Currency for each kWh |
| `carbon_intensity` | `carbon_intensity` | kg of CO2 for each kWh |
| `weather` | Outdoor temperature, relative humidity, diffuse and direct solar irradiance, each with three forecasts | °C, %, W/m² |

## What the controller sees and does

There is no action for these conditions. The controller can observe the price,
the carbon intensity and the weather of the current time step, and the
forecasts of the price and the weather. These forecasts are columns of the
dataset: CityLearn does not compute them, and how far ahead each one looks is a
choice of whoever made the dataset. The entity interface can add forecasts that
CityLearn computes, such as `forecast_price_next_1h`, with the observation
bundle `entity_forecasts_derived`. By default the price forecast reads the real
future price; [`derived_forecasts`](schema_reference.md#derived_forecasts) in
the schema reference sets other sources.

## What it is not

- **The weather does not produce the solar energy.** PV generation is its own
  series in the data of each building. A different weather file does not change
  it. See [photovoltaics](feature_photovoltaics.md).
- **Not a wholesale market.** The price is given. The community does not change
  it by using more or less energy.
- **Exports are not paid by default.** A building pays for what it imports.
  A price for the energy that the community sends to the grid is part of
  [energy sharing](feature_energy_sharing.md) and of the
  [peer-to-peer market](community_market_modes.md).
- **The forecast columns are not made by CityLearn.** If the dataset has
  perfect forecasts, the controller sees perfect forecasts.

## How it is measured

The [cost](kpis_reference.md#cost) family reports the bill,
`district_cost_total_control_eur`, and the [emissions](kpis_reference.md#emissions)
family reports the carbon of the imported energy,
`district_emissions_total_control_kgco2`. The price and the carbon intensity do
not always move together, so a controller that lowers the bill can raise the
emissions. Read both.

## All the options

- [Weather, pricing and carbon files](dataset_reference.md#weather-pricing-and-carbon-files)
  in the dataset reference.
- The [data and unit contract](data_unit_contract.md), for the units.

## Next

[Electrical limits](feature_electrical_limits.md)
