# Dataset Reference

This page explains how to build simulator-compatible datasets, including CSV, Parquet, real power data in kW, EVs, absolute PV, normalized deferrable appliances and demand-response requests.

Portuguese version: [pt/dataset_reference.md](pt/dataset_reference.md).

## Supported File Formats

| Format | Extensions | Loader | When to use |
|---|---|---|---|
| CSV | `.csv` | `pandas.read_csv` with `skiprows/nrows` for windows | Small/medium datasets and easy inspection. |
| Parquet | `.parquet`, `.pq`, `.parq` | `pyarrow.parquet` batches for windows | Large datasets, 15s data, many assets or full-year runs. |

CSV and Parquet are interchangeable when the schema path is updated and columns, units and types remain equivalent.

## Public datasets and local data

Resolve all 36 packaged public dataset names with `DataSet().get_dataset_names()` (the authoritative catalogue of bundled challenge, neighbourhood, three-phase, DR, robustness and Portugal REC datasets) or use the CLI after
installing its dependencies. Pass a dataset name to `CityLearnEnv` for automatic
download and caching, or pass your own local `schema.json` path. Use
`offline=True` with locally available files to disable network fallbacks.
`CITYLEARN_OFFLINE=1` makes offline mode the default of `DataSet` and
`CityLearnEnv`, and `CITYLEARN_DATASET_GITHUB_ACCOUNT`, `CITYLEARN_DATASET_REPOSITORY`
and `CITYLEARN_DATASET_TAG` choose where `DataSet` downloads from. Each object reads
them when it is created; explicit arguments take precedence.
Each first download uses two GitHub API requests; anonymous clients get 60 per
hour. Set `CITYLEARN_GITHUB_TOKEN` or `GITHUB_TOKEN` to raise that limit.
A cached dataset is used only when its `schema.json` and every input file the
schema loads exist: the files of the buildings that load and the event, tariff
and calendar files. A complete local copy is cached under the digest of its files, so a
copy made from other files is never read, and a copy in use is never replaced. Without a
local copy, an incomplete cached download is replaced in one step by a new download;
offline without a complete copy, `OfflineDataError` names the missing files.

The [Portugal REC datasets](portugal_rec_datasets.md) provide four 15-minute
communities of 4 to 100 members, each with evaluation scenarios.

## Unit Contract

| Data | Expected unit |
|---|---:|
| Load and consumption series | kWh/step |
| PV with `generation_mode="absolute"` | kWh/step |
| PV with `generation_mode="per_kw"` | W/kW |
| BESS and charger power limits | kW |
| EV required/estimated SOC in charger files | percent or ratio, one unit per column (see [SOC unit](#soc-unit)), converted to ratio internally |
| Prices | currency/kWh |
| DR request target power | kW |
| DR request prices and penalties | currency/kWh |
| Carbon intensity | kgCO2/kWh |
| Weather temperature | C |
| Irradiance | W/m2 |

Real power data must be converted before writing energy columns:

```text
kWh_per_step = kW * seconds_per_time_step / 3600
kW = kWh_per_step * 3600 / seconds_per_time_step
```

For 15 seconds:

```text
1 kW during 15s = 1 * 15 / 3600 = 0.0041666667 kWh
```

## `energy_simulation` Columns

| Column | Required | Unit | Meaning |
|---|---:|---:|---|
| `month` | yes | 1-12 | Month. |
| `hour` | yes | 1-24 | Hour; hour 1 starts at 00:00 and hour 24 at 23:00. Exported timestamps, the evaluation window and the calendar observations read it this way ([Exported timestamps](running_simulations.md#exported-timestamps)). |
| `day_type` | yes | 1-8 | Day of week, 1 Monday to 7 Sunday, or 8 for a holiday or special day. |
| `minutes` | recommended sub-hour | 0-59 | Minute. |
| `seconds` | recommended sub-minute | 0-59 | Second. |
| `indoor_dry_bulb_temperature` | yes | C | Indoor temperature. |
| `non_shiftable_load` | yes | kWh/step | Non-flexible load. |
| `dhw_demand` | yes | kWh/step | Domestic hot water demand. |
| `cooling_demand` | yes | kWh/step | Cooling demand. |
| `heating_demand` | yes | kWh/step | Heating demand. |
| `solar_generation` | yes | depends on PV mode | PV input. |
| `daylight_savings_status` | no | 0/1 | DST. |
| `average_unmet_cooling_setpoint_difference` | no | C | Cooling discomfort. |
| `indoor_relative_humidity` | no | percent | Indoor humidity. |
| `occupant_count` | no | people | Occupancy. |
| `indoor_dry_bulb_temperature_cooling_set_point` | no | C | Cooling setpoint. |
| `indoor_dry_bulb_temperature_heating_set_point` | no | C | Heating setpoint. |
| `hvac_mode` | no | enum | 0 off, 1 cooling, 2 heating, 3 auto. |
| `power_outage` | no | 0/1 | Outage flag. |
| `comfort_band` | no | C | Comfort band. |

Cooling and heating demand cannot both be positive in the same timestep.

## Weather, Pricing and Carbon Files

| File | Required columns | Units |
|---|---|---|
| `weather` | `outdoor_dry_bulb_temperature`, `outdoor_relative_humidity`, `diffuse_solar_irradiance`, `direct_solar_irradiance`, plus `*_predicted_1/2/3` | C, percent, W/m2 |
| `pricing` | `electricity_pricing`, `electricity_pricing_predicted_1/2/3` | currency/kWh |
| `carbon_intensity` | `carbon_intensity` | kgCO2/kWh |

## Charger Simulation Columns

| Column | Unit/format | Meaning |
|---|---:|---|
| `electric_vehicle_charger_state` | enum | 1 connected, 2 incoming, 3 away/commuting. |
| `electric_vehicle_id` | string | EV ID. |
| `electric_vehicle_session_id` | string | Optional charging-session ID. A change separates two sessions of the same EV, including back-to-back ones. Missing or empty values are not a change. |
| `electric_vehicle_departure_time` | steps | Steps until departure. Internal default `-1`. |
| `electric_vehicle_required_soc_departure` | percent or ratio | Required departure SOC. Converted to ratio. |
| `electric_vehicle_estimated_arrival_time` | steps | Steps until arrival. Internal default `-1`. |
| `electric_vehicle_estimated_soc_arrival` | percent or ratio | Estimated arrival SOC on the incoming (state 2) rows. Converted to ratio. At connection the EV starts from the latest estimate on the row just before it and the contiguous incoming rows of the same EV and session before that row, usually the last incoming row. The lookup does not pass an away (state 3) row, another EV or a change of `electric_vehicle_session_id`. Without such an estimate the EV starts from the estimate on its connection row, if any, and otherwise keeps its simulated SOC. The KPI and departure-audit arrival references use the same value. The SOC is a fraction of the nominal capacity; after degradation the EV stores at most its degraded capacity. |
| `electric_vehicle_current_soc` | percent or ratio | Optional current-SOC telemetry. In the annual REC suite this is a neutral constant-rate boundary-initialization reference, used only when an episode starts inside an occupied session; it does not override SOC during an uninterrupted rollout. |
| `electric_vehicle_trip_energy_kwh` | signed kWh | Optional net battery energy used before a session. Enter it on the first connected row of the session. Positive values consume battery energy and negative values add it. Blank cells use the ordinary arrival SOC fields. |

For sub-hourly datasets, countdown fields must be expressed in timesteps at the dataset resolution. Example: 1 hour at 15s is 240 steps.

### Fixed mobility trace replay

Fixed mobility trace replay loads a pre-generated vehicle and charger schedule through the standard `charger_simulation` file on whole CityLearn steps, placing each finite `electric_vehicle_trip_energy_kwh` value on the first connected row of its session. At connection, CityLearn deducts that signed trip energy from the EV's simulated battery stock within `[0, min(max_soc, degraded_capacity / capacity)]`, clamping arrival SOC at `0.0` on depleted arrivals and reporting `district_ev_energy_accounting_unserved_trip_energy_kwh` and `district_ev_energy_accounting_depleted_trips_count`. An independent episode starting after dataset step zero initializes each traced EV's first visit from `electric_vehicle_current_soc` or `electric_vehicle_estimated_soc_arrival`, including contiguous incoming (state `2`) rows within the loaded simulation before the episode slice. When neither arrival reference is recorded for that first visit, CityLearn deducts the trip energy from the configured initial SOC, and subsequent visits use the simulated stock. Traced EVs skip random away-state SOC drift while still incurring standby loss, and consecutive episodes with `ev_soc_carryover=True` carry the simulated battery stock forward while counting each recorded trip once.

Fixed mobility trace replay holds routes and parking visits constant across charging policies so departure SOC changes propagate into subsequent visits. Incoming (state `2`) observations report the CSV arrival estimate when present, whereas the realized arrival SOC is computed at connection (see [EV mobility modes](mobility_modes.md) for the SUMO workflow).

### SOC unit

Each SOC column of a charger file has one unit. Under physics version 2 it is decided once from the
whole column of the file, not only the simulation window: the column is in percent if any of its
values is above 1 (a rounding margin of 1e-6 is allowed, so `1.0000000000000013` in a ratio column
stays a ratio), and in ratio otherwise. In a percent column a value of 1 is therefore 1 %. Negative
values and blanks are missing. The columns are decided separately, so `electric_vehicle_current_soc`
may be in ratio while the targets are in percent. A column whose values are all between 0 and 1 is
read as ratio; declare `"soc_unit": "percent"` on the charger in the schema if such a file is in
percent (the declared unit applies to all its SOC columns). A column read as percent that also
holds values between 0 and 1 gives a warning, since one stray value above 1 in a ratio column would
turn 0.3 into 0.3 %. CityLearn 3.6.0 decided the unit value by value: a value in [0, 1] was a ratio and
a value above 1 a percentage, so 1 (1 %) in a percent file was read as 100 %
([#368](https://github.com/citylearn-project/CityLearn/issues/368)).

### Generate a charger schedule from SUMO

Run SUMO with fixed EV routes and stops. Attach a battery device to each participating EV, select an electric emission class, and map one SUMO parking area or charging station ID to each CityLearn charger. Use zero SUMO charging power throughout the reference run and give each EV enough initial charge for its trips. Let SUMO run until the mapped stops have ended.

Create `initial-charge.json` with the initial stored charge in Wh of each participating EV. Take each value from the configuration that sets its SUMO battery. The first battery output row may already reflect movement.

```json
{"ev_1": 20000}
```

```console
sumo -c scenario.sumocfg --stop-output stops.xml --stop-output.write-unfinished true --battery-output battery.xml --battery-output.precision 6
citylearn sumo-convert stops.xml battery.xml --initial-charge-wh initial-charge.json --charger depot charger_depot.csv --step-seconds 60 --steps 1440
```

Repeat `--charger SUMO_STOP_ID OUTPUT.csv` for each charger. Include only stops where the EV can connect to a CityLearn charger. Use CityLearn's dataset step length for `--step-seconds` and the number of dataset rows for `--steps`. Row zero starts at SUMO time zero. Set `--sumo-step-seconds` if SUMO uses a step length other than one second. The converter accepts compressed `.xml.gz` inputs. It rejects nonzero `energyCharged` readings for participating EVs, including charging while they are driving.

In the CityLearn schema, point each `charger_simulation` to its generated file and define the EVs with the same IDs as in SUMO. Match their battery capacities and initial SOC to the reference run. The converter retains only whole CityLearn intervals inside each stop. It omits visits without a complete aligned interval. Use a finer dataset step when the omitted time matters. Each mapped stop can serve at most one EV per retained interval.

The first row of each visit holds the recorded SUMO arrival SOC and `electric_vehicle_trip_energy_kwh`. The converter subtracts the arrival stored charge from the departure stored charge and divides by 1,000. It reads `actualBatteryCapacity` on the arrival step and on the last SUMO step before the previous mapped stop ends. For the first visit it uses the initial stored charge from the JSON file. A rise in stored charge gives a negative trip energy. The difference reflects battery capacity limits during the reference trip. CityLearn versions with trip-energy replay carry charging outcomes across visits. Earlier versions use the recorded arrival SOC at each visit. The trip schedule stays fixed for every training episode.

## Entity Observation Bundles in Packaged Datasets

The packaged 15-second entity demos and `citylearn_challenge_2022_phase_all_plus_evs` enable the six core operational, forecast, temporal and action-feedback bundles (`entity_core_electrical`, `entity_community_operational`, `entity_forecasts_existing`, `entity_forecasts_derived`, `entity_temporal_derived` and `entity_action_feedback`). Optional service bundles are enabled only in matching scenarios (`entity_demand_response` in `*_demand_response` and `pt_rec_{30,100}`; `entity_robustness` in `*_robustness`; `citylearn_three_phase_electrical_service_demo` declares no `observation_bundles`):

| Bundle | Purpose |
|---|---|
| `entity_core_electrical` | Physical power, energy, SOC and asset capability descriptors. |
| `entity_community_operational` | Community power, headroom and flexible capacity aggregates. |
| `entity_forecasts_existing` | Existing dataset `*_predicted_*` observations. |
| `entity_forecasts_derived` | Compact point forecasts; the annual REC suite uses causal daily persistence for load/PV and publication-aware OMIE prices. |
| `entity_temporal_derived` | 3-step rolling net-energy means (`district` and `building`) and cyclical calendar features (`district` only). |
| `entity_action_feedback` | Requested, limited and applied action feedback with clipping reasons. |
| `entity_demand_response` | Current district demand-response request, baseline (`dr_baseline_power_kw` with `dr_baseline_valid`) and previous delivery/shortfall. |
| `entity_robustness` | Active robustness state and previous-step corruption counters. |

Other schemas keep the default-compatible behavior unless they declare `observation_bundles`.

## Demand Response Request Files

Demand-response datasets set `schema["demand_response"]["enabled"] = true`, point `requests_file` to a CSV or Parquet file, use `interface="entity"` and normally enable `observation_bundles.entity_demand_response`.

| Column | Unit/domain | Meaning |
|---|---:|---|
| `request_id` | string | Unique request ID. |
| `issuer` | `dso`/`tso` | Request issuer. |
| `direction` | `up`/`down` | Load perspective: `up` increases net load, `down` reduces net load. |
| `start_time_step`, `end_time_step` | global timestep | Inclusive activation window. |
| `target_power_kw` | kW | Positive community/district power target. |
| `activation_price_eur_per_kwh` | currency/kWh | Payment for credited delivered energy. |
| `shortfall_penalty_eur_per_kwh` | currency/kWh | Penalty for shortfall energy. |
| `tolerance_power_kw` | kW | Optional tolerance; defaults to `0`. |

The v1 simulator computes a frozen baseline at event start from the previous `baseline_window_seconds`, settles only active request steps, and keeps history sparse instead of writing dense per-timestep arrays.

## Robustness Event Files

Robustness datasets set `schema["robustness"]["enabled"] = true`, point `events_file` to a CSV or Parquet file, and enable only the modules they want to study. Flat and entity interfaces are supported; entity datasets can add `observation_bundles.entity_robustness` for diagnostics.

| Column | Unit/domain | Meaning |
|---|---:|---|
| `event_id` | string | Unique event ID. |
| `module` | enum | `observation`, `forecast`, `action` or `asset`. |
| `target_type` | entity type | `district`, `building`, `storage`, `charger`, `ev`, `pv` or `deferrable_appliance`. |
| `target_id` | id or `*` | Entity id/name or all compatible targets. |
| `target_feature` | feature/action | For assets use `telemetry`, `control` or `both`. |
| `start_time_step`, `end_time_step` | global timestep | Inclusive event window. |
| `mode` | enum | Mode supported by the selected module. |
| `value`, `std`, `min_value`, `max_value`, `replacement_value`, `delay_steps` | optional | Mode parameters. |

## Deferrable Appliances

The official format is sparse: a cycle profile catalog plus a flexibility request schedule. Do not repeat the full `load_profile` at every timestep.

### `cycle_profiles_file`

| Column | Unit | Meaning |
|---|---:|---|
| `profile_id` | string | Profile ID. |
| `duration_steps` | steps | Cycle duration. |
| `total_energy_kwh` | kWh | Sum of the profile. |
| `load_profile` | list of kWh/step | Step energy profile. |

Validation:

| Check | Rule |
|---|---|
| `profile_id` | Non-empty and unique. |
| `duration_steps` | Integer > 0. |
| `load_profile` | Non-empty, finite and non-negative. |
| Sum | `sum(load_profile) == total_energy_kwh` within tolerance. |

### `flexibility_schedule_file`

| Column | Unit | Meaning |
|---|---:|---|
| `cycle_id` | string | Unique request/cycle ID. |
| `profile_id` | string | Reference to the profile catalog. |
| `announced_time_step` | global timestep | Optional. Step at which the request becomes visible in observations (defaults to `earliest_start_time_step`; must satisfy `0 <= announced_time_step <= earliest_start_time_step`). |
| `earliest_start_time_step` | global timestep | First allowed start. |
| `latest_start_time_step` | global timestep | Last allowed start. |
| `deadline_time_step` | global timestep | Completion deadline. |
| `priority` | ratio | Priority 0-1, clipped (observational-only; not enforced by the simulator). |
| `must_run` | bool | Mandatory request flag (observational-only; not enforced by the simulator). |

Validation:

| Check | Rule |
|---|---|
| `cycle_id` | Unique and non-empty. |
| `profile_id` | Must exist in the catalog. |
| Windows | `earliest <= latest`. |
| Deadline | `latest + duration_steps - 1 <= deadline`. |
| Timesteps | Global integer indices >= 0. |

## PV Datasets

| Case | Schema | `solar_generation` column |
|---|---|---|
| Real/measured generation | `"generation_mode": "absolute"` | `kWh/step`. |
| Normalized profile | `"generation_mode": "per_kw"` | `W/kW` per 1 kW installed. |

For real production datasets, `absolute` is the recommended mode.

## 15-Second Datasets

| Topic | Recommendation |
|---|---|
| `seconds_per_time_step` | `15`. |
| Real power data | Convert kW to kWh/step before writing dataset energy columns. |
| Real PV | Write kWh/step and use `generation_mode="absolute"`. |
| EV countdowns | Express `*_departure_time` and `*_arrival_time` in 15s steps. |
| Large files | Prefer Parquet. |
| Pre-training smoke test | Run a short window and call `evaluate_v2()`. |
| Compact dynamic-assets example | `data/datasets/citylearn_three_phase_dynamic_asset_changes_demo_15s_parquet/schema.json` contains 7 days at 15s with charger, PV and BESS add/remove events. |
| Demand-response example | `data/datasets/citylearn_challenge_2022_phase_all_demand_response/schema.json` contains 2022 phase-all buildings without EVs plus district DR requests. |
| Robustness example | `data/datasets/citylearn_challenge_2022_phase_all_robustness/schema.json` contains 2022 phase-all buildings without EVs plus sparse robustness events. |

## Performance and Loader Behavior

| Optimization | Effect |
|---|---|
| Windowed CSV | Uses `skiprows/nrows` to load only the requested window. |
| Windowed Parquet | Reads batches and slices rows. |
| Shared cache | Reuses weather/pricing/carbon when several buildings point to the same file and `noise_std=0`. |
| Parquet | Smaller files, typed reads and better large-dataset behavior. |

## New Dataset Checklist

1. Define `seconds_per_time_step`.
2. Convert measured power to `kWh/step` where the simulator expects energy.
3. Choose PV `absolute` or `per_kw`.
4. Ensure EV schedules use countdowns in dataset timesteps.
5. Write deferrables as catalog plus schedule.
6. For demand response, write a sparse request file and enable entity mode plus `entity_demand_response`.
7. For robustness, write sparse event files and enable only the needed modules.
8. Prefer Parquet for annual or sub-minute datasets.
9. Run a smoke episode and `evaluate_v2()`.
10. Run `audit_physics.py` for new critical datasets.
