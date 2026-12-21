# Data and unit contract

This page lists the unit of every input of a dataset and of the values that a
controller reads, with the formulas to convert measured data. The
[dataset reference](dataset_reference.md) lists the columns of each file, and
[How a dataset is organised](https://www.citylearn.net/overview/dataset.html)
explains how the files fit together.

## Base rule

CityLearn counts energy for each time step.

| Quantity | Unit |
|---|---|
| Energy in a time series | kWh/step: the energy of one time step |
| Nominal power, limits, contracts and power actions | kW |
| Storage capacity | kWh |
| State of charge (SOC) | fraction from 0 to 1 |
| Energy prices | currency/kWh |
| Carbon intensity | kgCO2/kWh |

`seconds_per_time_step` in the schema must be the length of a row of the
data. If the data have another resolution, CityLearn converts the energy at
run time and prints a warning that starts with `[CityLearn][unit-conversion]`.
This works, but a dataset written at the resolution of its schema is the safer
choice. After the conversion, every simulated electricity series, including
the baselines without storage, is in kWh for each control step.

## Main time series

| Field | Unit | Notes |
|---|---|---|
| `energy_simulation.non_shiftable_load` | kWh/step | Energy used in the step. |
| `energy_simulation.cooling_demand`, `heating_demand`, `dhw_demand` | kWh/step | Thermal energy needed in the step. |
| `energy_simulation.solar_generation` | W/kW or kWh/step | Depends on `generation_mode`; see [PV](#pv). |
| `energy_simulation.indoor_dry_bulb_temperature` | C | |
| `pricing.electricity_pricing` | currency/kWh | Not scaled by the length of the step. |
| `carbon_intensity.carbon_intensity` | kgCO2/kWh | Not scaled by the length of the step. |
| `weather` temperatures | C | |
| `weather.outdoor_relative_humidity` | percent | |
| `weather` irradiance | W/m2 | |
| Charger SOC columns | percent or fraction | Converted to a fraction; see [SOC unit](dataset_reference.md#soc-unit). |
| Charger countdowns | time steps of the dataset | Not clock hours. |
| Demand-response target and tolerance | kW | |
| Demand-response prices and penalties | currency/kWh | |

## Equipment

| Element | Field | Unit |
|---|---|---|
| Battery | `capacity` | kWh |
| Battery | `nominal_power` | kW |
| Thermal storage | `capacity` | kWh |
| Thermal storage | `max_input_power`, `max_output_power` | kW |
| Heat pumps, heaters, chillers | `nominal_power` | electrical kW |
| PV | `nominal_power` | kW |
| EV charger | `max_charging_power`, `max_discharging_power` | kW |
| Electric vehicle | battery `capacity` | kWh |
| Flexible appliance | cycle `load_profile` | kWh/step |
| Flexible appliance | cycle `total_energy_kwh` | kWh |
| Grid, phase and contract limits | power limits | kW |

A limit in kW becomes the most energy allowed in one step:

```text
max_energy_kwh_step = limit_kw * seconds_per_time_step / 3600
```

## Real data conversion

Data measured as power must become energy in kWh/step before you write the
dataset:

```text
energy_kwh_step = mean_power_kw_over_step * seconds_per_time_step / 3600
```

For example, 55 kW for 15 seconds:

```text
load_kwh_step = 55.0 * 15 / 3600 = 0.2291667
```

At 15 seconds the energy of a step is a small number; that is expected. If a
controller needs kW, convert in the controller, not in the data.

| Source | Conversion |
|---|---|
| Power in kW | Average over each time step, then convert to kWh/step. |
| Interval readings already in kWh | Add up the readings that fall in each time step. |
| Cumulative kWh meters | Take the difference between consecutive readings, then add them up for each time step. |
| Prices and emissions | Align them to the time steps, or carry each value forward; do not multiply by the step length. |
| Phase limits, contracted power and device ratings | Keep them in kW. |
| EV times | Convert clock times to whole time steps of the dataset. |
| EV countdowns | `electric_vehicle_departure_time` and `electric_vehicle_estimated_arrival_time` count time steps, not hours. |
| Flexible appliance times | `earliest_start_time_step`, `latest_start_time_step` and `deadline_time_step` count time steps from the first row of the dataset. |
| Appliance cycles measured in kW | `cycle_step_kwh = cycle_step_kw * seconds_per_time_step / 3600`. |
| Steps shorter than a minute | Include the `seconds` column in `energy_simulation`. |
| Quality flags, such as `generated` | Keep them in your conversion pipeline; CityLearn does not read them. |

## What the controller reads

| Values | Unit |
|---|---|
| Action feedback: the requested and limited actions | The normalized command, as in the action |
| Action feedback: the requested, limited and applied powers | kW |
| Action feedback: energies over a short window | kWh |
| Battery power: `max_charge_power_kw`, `max_discharge_power_kw`, `available_charge_power_kw`, `available_discharge_power_kw` | kW, after the limits of the SOC, the connection and outages |
| Battery energy: `energy_to_full_kwh`, `energy_available_kwh` | kWh |
| Derived forecasts | Horizons of 15 minutes and 1, 3, 6 and 24 hours; only those of at least one time step are kept |

The derived forecasts of load and PV repeat the previous day by default
(`load_pv_method="daily_persistence"`); `actual_future` reads the future data
instead. The [observations reference](observations_reference.md) gives the unit
of every observation.

## Robustness noise

A building's `noise_std` adds zero-mean Gaussian noise to its indoor and
outdoor temperature, indoor and outdoor relative humidity, diffuse and direct
solar irradiance, solar generation, electricity price and carbon intensity, and
to the forecasts of the weather and the price. The standard deviation is in the
unit of each series; the noise is not scaled by the series. Noise that would
leave the physical range is clipped:

| Series | Range |
|---|---|
| `solar_generation`, `diffuse_solar_irradiance`, `direct_solar_irradiance` and their forecasts | 0 or more; no noise where the value without noise is 0 (night) |
| `outdoor_relative_humidity` and its forecasts | 0 to 100 % |
| `carbon_intensity` | 0 or more |

A dataset value that is already outside the range keeps its noise. Outdoor
temperature and electricity prices, which can be negative, have no range;
indoor temperature stays between -90 and 57 C, and indoor relative humidity
between 0 and 100 %. With `noise_std = 0` every series is unchanged.

## Flexible appliances

The cycle profiles are energy: each value of `load_profile` is the kWh of one
step of the cycle, and `total_energy_kwh` is their sum. The times of the
schedule count time steps from the first row of the dataset. The
[dataset reference](dataset_reference.md#cycle_profiles_file) lists both files.

## EV flexibility features

The entity interface gives the controller features that say how much an EV
still needs and how hard it is to deliver. Energies are energy stored in the EV
battery; powers are on the AC side, at the charger. The two are linked by

```text
eta = charger efficiency * EV battery one-way efficiency
```

both read at full charger power: the charger `charge_efficiency_curve` (or
`efficiency`) at 1.0, and the square root of the round-trip
`power_efficiency_curve` of the EV battery at the battery power that full
charger power delivers.

| Feature | Meaning |
|---|---|
| `hours_until_departure` | Time until departure, in hours. |
| `time_until_departure_ratio` | `hours_until_departure / 24`, clipped to 0-1. |
| `energy_to_required_soc_kwh` | Stored energy still needed to reach the target SOC. |
| `required_average_power_kw` | Average AC charger power needed until departure: `energy_to_required_soc_kwh / (hours_until_departure * eta)`. |
| `charging_slack_kw` | Maximum charger power minus `required_average_power_kw`. |
| `charging_priority_ratio` | Urgency from 0 to 1: `required_average_power_kw` divided by the maximum charger power. |
| `max_deliverable_energy_until_departure_kwh` | Stored energy that can still be delivered by departure: the AC charging power possible now * `hours_until_departure` * `eta`, at most the energy to full. |
| `departure_energy_margin_kwh` | `max_deliverable_energy_until_departure_kwh - energy_to_required_soc_kwh`; negative means the target cannot be reached now. |
| `departure_feasibility_ratio` | `energy_to_required_soc_kwh / max_deliverable_energy_until_departure_kwh`; above 1 means the target cannot be reached under the current limits. |
| `min_required_action_normalized` | `required_average_power_kw` divided by the maximum charging power of the charger; above 1 means the charger is too weak for the deadline. |

## PV

`energy_simulation.solar_generation` is the field that is easiest to get wrong.
Its meaning depends on `generation_mode` in the `pv` attributes.

With `per_kw`, the default, it is a profile for 1 kW of installed PV, which
CityLearn multiplies by `pv.nominal_power`:

```text
pv_generation_kwh_step = pv.nominal_power_kw * solar_generation / 1000 * step_hours
```

`solar_generation` is then the average AC power per installed kW over the step,
in W/kW, and `step_hours` is the length of a step in hours
(`seconds_per_time_step / 3600`). At hourly resolution the factor is 1, so a
value in Wh/kW gives the same result. At 15 minutes, a profile stored as energy
per step instead of average power is 4 times too small.

For measured production, declare `absolute`:

```json
"pv": {
  "type": "citylearn.energy_model.PV",
  "autosize": false,
  "attributes": {
    "nominal_power": 120.0,
    "generation_mode": "absolute"
  }
}
```

`solar_generation` is then the energy of the PV system in kWh/step:

```text
pv_generation_kwh_step = solar_generation
```

`pv.nominal_power` stays the installed power in kW, but it no longer scales the
series.

## Next

[Run simulations](running_simulations.md), with a public dataset or with your
own.
