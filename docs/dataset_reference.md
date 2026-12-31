# Dataset reference

This page lists the files of a dataset, the columns of each file and their
units. [How a dataset is organised](https://www.citylearn.net/overview/dataset.html)
explains how the files fit together, and the
[data and unit contract](data_unit_contract.md) explains the units and how to
convert measured data. Where and how a dataset is downloaded is on
[Download, cache and offline use](https://www.citylearn.net/dataset_cache.html).

## File formats

| Format | Extensions | Use it for |
|---|---|---|
| CSV | `.csv` | Small and medium datasets, and files you want to read by eye. |
| Parquet | `.parquet`, `.pq`, `.parq` | Large datasets: a year or more, steps shorter than an hour, many buildings. Needs the `parquet` extra (pyarrow). |

The two formats hold the same columns in the same units. The schema names each
file, so a dataset can switch format by changing the file names in its schema.

## `energy_simulation` columns

One file for each building, with one row for each time step.

| Column | Required | Unit | Meaning |
|---|---:|---:|---|
| `month` | yes | 1-12 | Month. |
| `hour` | yes | 1-24 | Hour; hour 1 starts at 00:00 and hour 24 at 23:00. Exported timestamps, the evaluation window, the calendar observations and the `start_time_steps` of random outages read it this way ([Exported timestamps](running_simulations.md#exported-timestamps)). |
| `day_type` | yes | 1-8 | Day of the week, 1 Monday to 7 Sunday, or 8 for a holiday or special day. |
| `minutes` | for steps shorter than an hour | 0-59 | Minute. |
| `seconds` | for steps shorter than a minute | 0-59 | Second. |
| `indoor_dry_bulb_temperature` | yes | C | Indoor temperature. |
| `non_shiftable_load` | yes | kWh/step | Load that the controller cannot move. |
| `dhw_demand` | yes | kWh/step | Domestic hot water demand. |
| `cooling_demand` | yes | kWh/step | Cooling demand. |
| `heating_demand` | yes | kWh/step | Heating demand. |
| `solar_generation` | yes | depends on the PV mode | PV input; see [PV datasets](#pv-datasets). |
| `daylight_savings_status` | no | 0/1 | Daylight saving time. |
| `average_unmet_cooling_setpoint_difference` | no | C | Cooling discomfort. |
| `indoor_relative_humidity` | no | percent | Indoor humidity. |
| `occupant_count` | no | people | Occupancy. |
| `indoor_dry_bulb_temperature_cooling_set_point` | no | C | Cooling set point. |
| `indoor_dry_bulb_temperature_heating_set_point` | no | C | Heating set point. |
| `hvac_mode` | no | 0-3 | 0 off, 1 cooling, 2 heating, 3 auto. |
| `power_outage` | no | 0/1 | 1 when the building is cut from the grid. |
| `comfort_band` | no | C | Comfort band around the set point. |

Cooling and heating demand cannot both be positive in the same time step.

## Weather, pricing and carbon files

| File | Required columns | Units |
|---|---|---|
| `weather` | `outdoor_dry_bulb_temperature`, `outdoor_relative_humidity`, `diffuse_solar_irradiance`, `direct_solar_irradiance`, and the forecasts `*_predicted_1`, `*_predicted_2`, `*_predicted_3` of each | C, percent, W/m2 |
| `pricing` | `electricity_pricing`, `electricity_pricing_predicted_1`, `electricity_pricing_predicted_2`, `electricity_pricing_predicted_3` | currency/kWh |
| `carbon_intensity` | `carbon_intensity` | kgCO2/kWh |

### Quebec episode 3 irradiance caveat

Both bundled Quebec datasets (`quebec_neighborhood_with_demand_response_set_points`
and `quebec_neighborhood_without_demand_response_set_points`) have a 24-hour
missing-irradiance block in the third episode. The episode covers 0-based time
steps 4320 to 6479 of `episode_time_steps`.

The measured `direct_solar_irradiance` and `diffuse_solar_irradiance` columns
contain `-999.0` on time steps 4459 to 4482. Each forecast column has 24 negative
entries between `-1095.17` and `-901.63` W/m2. The time steps are 4453 to 4476
for `*_predicted_1`, 4447 to 4470 for `*_predicted_2`, and 4435 to 4458 for
`*_predicted_3`.

All eight irradiance observations are inactive by default. Both Quebec schemas
use `dynamics.attributes.input_preprocessing_version: 2` to map `-999.0` to
`0.0` before the indoor temperature model reads them. If enabled, the
observations still pass negative values to the controller during the third
episode, including when noise is enabled.

When the loaded simulation window includes these steps, `observation_space`
uses the minimum for each enabled column. These minima range from `-1095.17`
to `-999.0` W/m2, so scaling changes in every episode. For example, a diffuse
reading of 0 W/m2 scales to about 0.70 instead of 0.

## Charger simulation columns

One file for each charger, with one row for each time step.

| Column | Unit or format | Meaning |
|---|---:|---|
| `electric_vehicle_charger_state` | 1, 2 or 3 | 1 an EV is connected, 2 an EV is on its way, 3 no EV. |
| `electric_vehicle_id` | text | The EV, as named in `electric_vehicles_def`. |
| `electric_vehicle_session_id` | text | Optional. The charging session. A change separates two sessions of the same EV, including back-to-back ones. Missing or empty values are not a change. |
| `electric_vehicle_departure_time` | steps | Steps until the EV leaves. Missing values become `-1`. |
| `electric_vehicle_required_soc_departure` | percent or fraction | The SOC that the EV needs when it leaves. |
| `electric_vehicle_estimated_arrival_time` | steps | Steps until the EV arrives. Missing values become `-1`. |
| `electric_vehicle_estimated_soc_arrival` | percent or fraction | The SOC with which the EV is expected to arrive, on the rows with state 2. See [Arrival SOC](#arrival-soc). |
| `electric_vehicle_current_soc` | percent or fraction | Optional. The SOC of the connected EV. See [Arrival SOC](#arrival-soc). |
| `electric_vehicle_trip_energy_kwh` | kWh, signed | Optional. The energy that the trip before a session took from the battery, on the first connected row of the session. A negative value adds energy. Blank cells use the arrival SOC columns. See [Trip energy](#trip-energy). |

The countdowns, `electric_vehicle_departure_time` and
`electric_vehicle_estimated_arrival_time`, count time steps of the dataset, not
hours. At 15 seconds, one hour is 240 steps.

### Arrival SOC

When an EV connects, or when an episode starts while it is connected, CityLearn
sets its SOC from the first of these that has a value:

1. `electric_vehicle_current_soc` on the connection row.
2. The latest `electric_vehicle_estimated_soc_arrival` before the connection:
   on the row just before it and on the rows with state 2 of the same EV and
   session before that row. The search stops at a row with state 3, another EV
   or another session.
3. `electric_vehicle_estimated_soc_arrival` on the connection row.

Without any of them, the EV keeps its simulated SOC. While the EV stays
connected, CityLearn simulates its SOC and does not read these columns. The
EV KPIs and the departure audit use the same arrival value. The SOC is a
fraction of the nominal capacity; after the battery has aged, the EV stores at
most its reduced capacity.

When the [simulation window](running_simulations.md#choose-the-episode-window)
starts on the connection row or on the rows with state 2 before it, CityLearn
also uses the rows with state 2 before the window. It does not use a row with
state 3 before the window.

### Trip energy

`electric_vehicle_trip_energy_kwh` replays recorded trips, so that every
controller faces the same routes and parking times.
[EV trips from a traffic simulator](mobility_modes.md#pre-generated-sumo-trace)
explains how to produce it with `citylearn convert_sumo_trace`.

- When the EV connects, CityLearn takes the trip energy from the energy stored
  in the battery. The SOC stops at 0 and at the usable capacity.
  `district_ev_energy_accounting_unserved_trip_energy_kwh` reports the energy
  that the battery did not have, and
  `district_ev_energy_accounting_depleted_trips_count` the trips that emptied
  it.
- An episode that starts after the first row of the dataset takes the first
  SOC of each EV from `electric_vehicle_current_soc` or
  `electric_vehicle_estimated_soc_arrival`, including the rows with state 2
  before the episode. Without either, it takes the trip energy from the initial
  SOC of the EV.
- An EV with trip energy does not get the random SOC change of an EV that is
  away, but it still loses its standby energy.
- With `ev_soc_carryover=True`, consecutive episodes carry the stored energy
  forward and count each trip once.
- The rows with state 2 show the arrival estimate of the file; the real arrival
  SOC is computed when the EV connects.

### SOC unit

Each SOC column of a charger file has one unit, decided once from the whole
column of the file, not only from the simulation window:

- The column is in percent if any of its values is above 1, and in fraction
  otherwise. A margin of 1e-6 is allowed, so `1.0000000000000013` in a fraction
  column stays a fraction.
- In a percent column, a value of 1 is therefore 1 %.
- Negative values and blanks are missing.
- The columns are decided one by one, so `electric_vehicle_current_soc` may be
  a fraction while the targets are in percent.

A column whose values are all between 0 and 1 is read as a fraction. If such a
file is in percent, declare `"soc_unit": "percent"` on the charger in the
schema; the declared unit applies to all its SOC columns. A column read as
percent that also holds values between 0 and 1 gives a warning, because one
stray value above 1 in a fraction column would turn 0.3 into 0.3 %.

## Demand response request files

A demand-response dataset sets `demand_response.enabled` to `true` and names a
requests file, CSV or Parquet, in `demand_response.requests_file`. The
controller sees the requests in the entity interface, with the
`entity_demand_response` bundle. Each row is one request:

| Column | Unit or values | Meaning |
|---|---:|---|
| `request_id` | text | Unique name of the request. |
| `issuer` | `dso` or `tso` | Who asks: the distribution or the transmission system operator. |
| `direction` | `up` or `down` | `up` asks the community to use more power, `down` to use less. |
| `start_time_step`, `end_time_step` | time step of the dataset | First and last step of the request, both included. |
| `target_power_kw` | kW | The power asked of the community, positive. |
| `activation_price_eur_per_kwh` | currency/kWh | Payment for the energy delivered. |
| `shortfall_penalty_eur_per_kwh` | currency/kWh | Penalty for the energy not delivered. |
| `tolerance_power_kw` | kW | Optional column; `0` when the column is absent. An empty cell raises an error. |
| `purpose` | `service`, `stress` or `unspecified` | Optional column; it splits the demand-response audit KPIs. The schema key `request_purposes` overrides it. |

CityLearn computes the baseline of each request when the request starts, from
the `baseline_window_seconds` before it, and settles only the steps when a
request is active. [Demand response](feature_demand_response.md) explains the
feature.

## Robustness event files

A robustness dataset sets `robustness.enabled` to `true` and names an events
file, CSV or Parquet, in `robustness.events_file`. The
[robustness reference](robustness_reference.md#events-file) lists its columns
and modes.

## Deferrable appliances

A flexible appliance has two files: a catalogue of the energy of its cycles,
and a schedule of the cycles that are wanted. Each profile is written once in
the catalogue, and each wanted cycle points to it.

### `cycle_profiles_file`

| Column | Unit | Meaning |
|---|---:|---|
| `profile_id` | text | Name of the profile. |
| `duration_steps` | steps | Length of the cycle. |
| `total_energy_kwh` | kWh | Energy of the whole cycle. |
| `load_profile` | list of kWh/step | Energy of each step of the cycle. |

| Check | Rule |
|---|---|
| `profile_id` | Not empty, and unique. |
| `duration_steps` | Whole number above 0. |
| `load_profile` | Not empty, finite and not negative. |
| Sum | `sum(load_profile)` equals `total_energy_kwh`, within a tolerance. |

### `flexibility_schedule_file`

| Column | Unit | Meaning |
|---|---:|---|
| `cycle_id` | text | Unique name of the wanted cycle. |
| `profile_id` | text | The profile of the catalogue. |
| `announced_time_step` | time step of the dataset | Optional. The step from which the controller sees the cycle; `earliest_start_time_step` by default. It must be between 0 and `earliest_start_time_step`. |
| `earliest_start_time_step` | time step of the dataset | First step at which the cycle may start. |
| `latest_start_time_step` | time step of the dataset | Last step at which the cycle may start. |
| `deadline_time_step` | time step of the dataset | Step by which the cycle must be complete. |
| `priority` | 0-1 | Priority, clipped to 0-1. The controller sees it; CityLearn does not enforce it. |
| `must_run` | true or false | Whether the cycle is mandatory. The controller sees it; CityLearn does not enforce it. |

| Check | Rule |
|---|---|
| `cycle_id` | Not empty, and unique. |
| `profile_id` | Exists in the catalogue. |
| Window | `earliest_start_time_step <= latest_start_time_step`. |
| Deadline | `latest_start_time_step + duration_steps - 1 <= deadline_time_step`. |
| Time steps | Whole numbers, 0 or more, counted from the first row of the dataset. |

## PV datasets

| Case | In the schema | `solar_generation` column |
|---|---|---|
| Measured generation | `"generation_mode": "absolute"` | kWh/step of the PV system. |
| Profile for 1 kW | `"generation_mode": "per_kw"`, the default | W/kW, for 1 kW installed. |

For measured production, use `absolute`. The
[data and unit contract](data_unit_contract.md#pv) gives the formula of each
mode.

## Observation bundles of the public datasets

An observation bundle is a group of extra columns of the entity tables. The
[flat and entity interfaces](interfaces_flat_entity.md) page says what each
bundle holds. These public datasets turn bundles on in their schema:

| Datasets | Bundles |
|---|---|
| `citylearn_challenge_2022_phase_all_plus_evs`, `pt_rec_4`, `pt_rec_15`, and the three `citylearn_three_phase_*_15s_parquet` demonstrations | `entity_core_electrical`, `entity_community_operational`, `entity_forecasts_existing`, `entity_forecasts_derived`, `entity_temporal_derived`, `entity_action_feedback` |
| `citylearn_challenge_2022_phase_all_demand_response`, `pt_rec_30`, `pt_rec_100`, and every scenario of `pt_rec_30` and `pt_rec_100` | The six above, and `entity_demand_response` |
| `citylearn_challenge_2022_phase_all_robustness` | The six above, and `entity_robustness` |
| `citylearn_three_phase_dynamic_assets_only_demo`, `citylearn_three_phase_dynamic_topology_demo` | `entity_core_electrical`, `entity_community_operational`, `entity_forecasts_existing`, `entity_temporal_derived` |

The other public datasets turn on no bundle.

## Datasets to copy

| To build | Start from |
|---|---|
| A community with EVs and flexible appliances | `citylearn_challenge_2022_phase_all_plus_evs` |
| Demand-response requests | `citylearn_challenge_2022_phase_all_demand_response`: the 17 buildings of the 2022 challenge, without EVs, with requests to the community. |
| Faults | `citylearn_challenge_2022_phase_all_robustness`: the same buildings, with a short list of fault events. |
| Equipment that is added and removed, at 15 seconds | `citylearn_three_phase_dynamic_asset_changes_demo_15s_parquet`: 7 days with chargers, PV and batteries that come and go. |

## 15-second datasets

| Topic | What to do |
|---|---|
| `seconds_per_time_step` | `15`. |
| Measured power | Convert kW to kWh/step before you write the energy columns. |
| Measured PV | Write kWh/step and use `generation_mode="absolute"`. |
| EV countdowns | Count `*_departure_time` and `*_arrival_time` in steps of 15 seconds. |
| File format | Prefer Parquet. |
| First run | A short window, then `evaluate_v2()`; see [Smoke-test a large dataset](running_simulations.md#smoke-test-a-large-dataset). |

## How the files are loaded

| Case | What CityLearn does |
|---|---|
| Window | It loads only the rows from `simulation_start_time_step` to `simulation_end_time_step`, and keeps their position in the file, so time steps still count from the first row. The [arrival SOC](#arrival-soc) of an EV that connects at the start of the window can come from an earlier row. The [exported timestamps](running_simulations.md#exported-timestamps) can need the calendar columns of the first 400 days. |
| CSV | It skips the rows before the window and stops after it. |
| Parquet | It reads the file in batches and keeps the rows of the window. |
| Shared files | Buildings that name the same weather, pricing or carbon intensity file share one copy in memory when `noise_std` is 0. |
| Calendar | Buildings whose calendar columns (`month`, `hour`, `minutes`, `seconds`, `day_type`, `daylight_savings_status`) are identical share one read-only copy. Writing into it raises `ValueError`; assign a new array instead. The other columns, including `hvac_mode`, `power_outage` and `comfort_band`, belong to each building and can be changed in place. |

Memory grows with the simulation window, not with the episode: every episode
of the window must be available, and the observation limits and autosizing read
the whole window. A year at 15 seconds is about 2.1 million rows for each
building. For a short study, set `simulation_start_time_step` and
`simulation_end_time_step` to the period you need, not only
`episode_time_steps`. The observation limits and the autosized equipment then
come from that period, so the results are not comparable with runs over the
whole window.

## New dataset checklist

1. Set `seconds_per_time_step` to the length of a row of your data.
2. Convert measured power to kWh/step where CityLearn expects energy.
3. Choose the PV mode, `absolute` or `per_kw`.
4. Count the EV countdowns in time steps of the dataset.
5. Write each flexible appliance as a catalogue and a schedule.
6. For demand response, write a requests file and turn on
   `entity_demand_response`.
7. For faults, write an events file and turn on only the modules you need.
8. Prefer Parquet for a year or more, or for steps shorter than a minute.
9. Run a short episode with `physics_invariant_checks=True`, which checks the
   physical balances at each step, and read `evaluate_v2()`.

## Next

[Data and unit contract](data_unit_contract.md): the unit of every input, and
how to convert measured data.
