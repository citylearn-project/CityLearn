# Observations reference

This page lists every observation a controller can read, with its unit and meaning: the columns of the
entity tables, the edges between them, the names of the flat vectors and the values that mark a missing or
unlimited quantity. [Observations](https://www.citylearn.net/overview/observations.html) explains what an
observation is and when it is measured, and [Flat and entity interfaces](interfaces_flat_entity.md) compares
the two forms.

- [Units](#units) and [sentinel values](#sentinel-values)
- [Entity tables](#entity-tables): [`district`](#district), [`building`](#building), [`charger`](#charger),
  [`ev`](#ev), [`storage`](#storage), [`pv`](#pv), [`deferrable_appliance`](observations_reference.md#deferrable_appliance)
- [Entity edges](#entity-edges)
- [Flat observations](#flat-observations)

## Units

Each entity column has a unit string in `entity_specs`, and its name usually says which. The tables below write
the units in their usual form (`kW`, `kWh/step`).

| Name pattern | Unit in `entity_specs` | Example |
|---|---:|---|
| `_power_kw`, `_kw`, `headroom_kw` | `kw` | `generation_power_kw`, `charging_slack_kw`. |
| `_kwh_step` | `kwh_step` | `net_energy_prev_3_mean_kwh_step`. |
| `_kwh` | `kwh` | `capacity_kwh`, `energy_to_full_kwh`. |
| Energies taken from a flat observation | `kwh` | `non_shiftable_load`, `solar_generation`, `net_electricity_consumption`: energy in one control step. |
| `soc`, `_soc`, `_ratio`, `_action_normalized` | `ratio` | `soc`, `electrical_storage_soc`, `urgency_ratio`, `available_charge_action_normalized`. |
| `_time_step`, `_steps` | `time_step` | `connected_ev_departure_time_step`, `slack_steps` (relative countdown steps). |
| `hours_until_*`, `*_hours` | `h` | `hours_until_departure`, `start_window_width_hours`. |
| `*_count`, `*_count_previous` | `count` | `active_buildings_count`, `robustness_observation_corruption_count_previous`. |
| `electricity_pricing`, `forecast_price_*` | `currency_per_kwh` | Dataset-defined currency. |
| `dr_*_eur_per_kwh` | `eur_per_kwh` | Demand-response settlement prices. |
| `carbon_intensity` | `kgco2_per_kwh` | Grid emissions factor. |
| Temperatures | `deg_c` | `outdoor_dry_bulb_temperature`. |
| Relative humidity | `percent` | `outdoor_relative_humidity`. |
| Irradiance | `w_per_m2` | `direct_solar_irradiance`. |
| Yes/no values | `flag` | `can_charge`, `pending`, `is_weekend`, `phase_connection_L1`; 1.0 for yes, 0.0 for no. |
| Calendar fields and the topology version | `index` | `month`, `day_type`, `hour`, `minutes`, `topology_version`. |
| Coded values | `code` | `hvac_mode`, `dr_issuer_code`, `dr_direction`. |
| Cyclical calendar features | `unitless` | `hour_sin`, `month_cos`. |
| HVAC device efficiency | `cop` | `cooling_device_efficiency`, `heating_device_efficiency`, `dhw_device_efficiency`. |

The columns of the entity `actions` tables have the unit `action_normalized`, except the `start` column of a
deferrable appliance, which is a `flag`. No column of a public dataset has the unit `"unknown"`.

## Sentinel values

These values mark a quantity that is missing, unlimited or masked. `entity_specs["sentinels"]` gives the
same list.

| Value | Meaning |
|---:|---|
| `-1.0` | Unavailable/disconnected quantity (`UNAVAILABLE_SENTINEL`): disconnected EV SOC, missing charger EV fields, unavailable deadlines/countdowns, or absent edge indices (`-1`). |
| `1e6` | Unlimited electrical headroom (`UNLIMITED_HEADROOM_KW`). |
| `-9999.0` | A feature masked under the `hidden_faults` mode of `robustness.agent_observation_contract`, because it is not in the contract's `features` list (`MASKED_CONTRACT_VALUE`). |
| `0.0` | Physically zero quantity, false binary flag, or inactive/invalid `dr_baseline_power_kw` (paired with `dr_baseline_valid = 0.0`). |

## Entity tables

The entity interface returns `tables`, `edges` and `meta`. Which columns a table has depends on the schema, the active devices and the bundles that are on; the Bundle column gives the bundle of each column, and `legacy` marks a column taken from a flat observation.

### `district`

| Feature group | Bundle | Unit | Meaning |
|---|---|---:|---|
| Shared flat observations | legacy | varies | Shared observations from the first building. |
| Forecasts `*_predicted_*` | `entity_forecasts_existing` | varies | Dataset forecasts. |
| `community_*_power_kw` | `entity_community_operational` | kW | Community power aggregates (`net`, `import`, `export`, `pv`, `bess`, `ev`); `community_import_power_kw` and `community_export_power_kw` report feeder net import (`max(community_net, 0)`) and export (`max(-community_net, 0)`). |
| `community_*_headroom_kw` | `entity_community_operational` | kW | Import/export headroom aggregates (`1e6` when any active member or phase is unlimited, matching building headroom). |
| `community_flexible_*_power_capacity_kw`, `community_flexible_energy_*_kwh` | `entity_community_operational` | mixed | Aggregate flexible charge/discharge power capacity and stored energy slack. |
| `active_buildings_count`, `active_chargers_count`, `active_evs_count` | `entity_community_operational` | count | Active topology counts. |
| `topology_version` | `entity_community_operational` | index | Current topology version. |
| `dr_active` | `entity_demand_response` | binary | Whether a demand-response request is active at this timestep. |
| `dr_issuer_code` | `entity_demand_response` | enum | Request issuer code: `1=dso`, `2=tso`, `0=none/unknown`. |
| `dr_direction` | `entity_demand_response` | enum | Load-perspective direction: `1=up`, `-1=down`, `0=none`. |
| `dr_target_power_kw` | `entity_demand_response` | kW | Target power of the community for the active request. |
| `dr_baseline_power_kw` | `entity_demand_response` | kW | Frozen signed baseline net power for the active request when `dr_baseline_valid == 1.0` (`0.0` when inactive or invalid). |
| `dr_baseline_valid` | `entity_demand_response` | binary | Explicit validity flag for `dr_baseline_power_kw` (`1.0` when active with a valid baseline, `0.0` when inactive or invalid), avoiding sentinel collisions with negative net-export baselines. |
| `dr_time_remaining_hours` | `entity_demand_response` | hours | Time remaining in the inclusive activation window. |
| `dr_activation_price_eur_per_kwh` | `entity_demand_response` | EUR/kWh | Credited price for delivered energy. |
| `dr_shortfall_penalty_eur_per_kwh` | `entity_demand_response` | EUR/kWh | Penalty price for shortfall energy. |
| `dr_previous_delivered_power_kw` | `entity_demand_response` | kW | Delivered power settled at the previous active DR step (including at `t_end + 1`, then `0.0`). |
| `dr_previous_shortfall_power_kw` | `entity_demand_response` | kW | Shortfall power settled at the previous active DR step (including at `t_end + 1`, then `0.0`). |
| `community_net_prev_3_mean_kwh_step` | `entity_temporal_derived` | kWh/step | 3-step rolling mean of the community's net energy. |
| `hour_sin/cos`, `day_type_sin/cos`, `month_sin/cos`, `is_weekend` | `entity_temporal_derived` | unitless/flag | Cyclical calendar features (emitted on `district` only; `hour_sin/cos` use fractional time of day including minutes and seconds; `day_type == 8` maps to Sunday with `is_weekend = 1.0`). Raw `time_step` remains only in payload `meta`. |
| `forecast_price_next_*`, `forecast_community_{load,pv,net}_next_*` | `entity_forecasts_derived` | mixed | Point forecasts at horizons `>= seconds_per_time_step` (e.g. 15m/1h/3h/6h/24h on 15-minute data, 1h/3h/6h/24h on hourly data); their source is declared in `meta.forecast_config`. |
| `market_cleared_price`, `market_cleared_volume_kwh`, `market_last_clearing_price`, `market_last_clearing_volume_kwh` | `entity_market` | currency/kWh, kWh | P2P clearing price and volume of the community locked for incoming interval `t` plus settled `t - 1` clearing summary (`observations["meta"]["community_market"]` also exposes `enabled`, `type`, `uses_bids`, `cleared_price`, `cleared_volume_kwh`, `next_grid_import_price` and `next_grid_export_price`). |
| `robustness_active` | `entity_robustness` | flag | Whether a robustness event of an enabled module is active at this step. |
| `robustness_observation_corruption_count_previous`, `robustness_forecast_corruption_count_previous`, `robustness_action_corruption_count_previous` | `entity_robustness` | count | Number of observation, forecast and action values corrupted in the previous step. |
| `robustness_asset_unavailable_count` | `entity_robustness` | count | Number of asset-unavailability events active now. |

The derived forecasts (`forecast_*`) follow [`derived_forecasts`](schema_reference.md#derived_forecasts). By
default, load and PV use causal daily persistence and prices use the future dataset prices;
`meta.forecast_config` records the sources in use. An adapter for a real site fills these columns from its
own forecasts.

Demand-response `request_id` and structured request metadata are exposed in `observations["meta"]["demand_response"]` only when `demand_response` is enabled, while numeric baseline validity is emitted directly as `dr_baseline_valid` on `district`. Similarly, `observations["meta"]["robustness"]` and `observations["meta"]["runtime_status"]` are included only when robustness or `entity_robustness` is enabled (and withheld under `hidden_faults`). Explicit `active: false` toggles in `schema["observations"]` are respected across all flat, legacy, base, deferrable and bundle tables (except for `market_*` channels, which auto-activate when an enabled bid-based `community_market` is configured unless suppressed via `inactive_observations`, with either interface, or `"observation_bundles": {"entity_market": false}`, with the entity interface only).

### `building`

| Feature group | Bundle | Unit | Meaning |
|---|---|---:|---|
| Active building flat observations | legacy | varies | Non-shared, non-asset-specific flat features (when `entity_core_electrical` is enabled, legacy `charging_building_headroom_kw` and `charging_building_export_headroom_kw` are omitted in favour of canonical `building_import_headroom_kw` and `building_export_headroom_kw`). |
| `net/import/export/load/pv/bess/ev_charging_power_kw` | `entity_core_electrical` | kW | Canonical settled `t - 1` electrical power by component (`load_power_kw` is total settled building electrical load: `cooling + heating + dhw + non_shiftable + deferrable + escalators + positive per-charger EV charging`, excluding BESS and V2G discharge). |
| `charging_total_service_power_kw` | `entity_core_electrical` | kW | Total charging service power. |
| `charging_phase_{L}_power_kw` | `entity_core_electrical` | kW | Current charging power by phase. |
| `pv_surplus_power_kw` | `entity_core_electrical` | kW | Local PV surplus power after total building load: `max(pv_power_kw - load_power_kw, 0)`. |
| `building_import/export_headroom_kw`, `import/export_phase_headroom_kw` | `entity_core_electrical` | kW | Current local electrical headroom (`1e6` when unlimited or when any active phase is unlimited; reflects live step `t` `available_grid_power` when configured). |
| `flexible_*_power_capacity_kw`, `flexible_energy_*_kwh` | `entity_core_electrical` | mixed | Aggregate BESS and connected-EV charge/discharge power capability and stored energy slack. |
| `net_energy_prev_3_mean_kwh_step` | `entity_temporal_derived` | kWh/step | Building 3-step rolling mean net energy. |
| `forecast_{load,pv,net}_next_*` | `entity_forecasts_derived` | kW | Building point forecasts at horizons `>= seconds_per_time_step`. |
| `market_cleared_price`, `market_cleared_quantity_kwh`, `market_next_grid_import_price`, `market_next_grid_export_price` | `entity_market` | currency/kWh, kWh | Building's cleared P2P price and signed contract quantity locked for incoming interval `t`, plus the published grid import ceiling and export floor of the `t + 1` auction slot. |

### `charger`

| Feature | Bundle | Unit | Meaning |
|---|---|---:|---|
| `connected_state`, `incoming_state` | legacy | flag | Current EV connection/incoming state. |
| `connected_ev_soc`, `connected_ev_required_soc_departure` | legacy | ratio | Connected EV SOC fields (`-1.0` when disconnected). |
| `connected_ev_battery_capacity_kwh` | legacy | kWh | Connected EV capacity (`-1.0` when disconnected). |
| `connected_ev_departure_time_step` | legacy | steps | Relative countdown steps until departure (`-1.0` when disconnected or unknown). |
| `incoming_ev_estimated_soc_arrival` | legacy | ratio | Incoming EV arrival SOC (`-1.0` when no incoming EV). |
| `incoming_ev_estimated_arrival_time_step` | legacy | steps | Relative countdown steps until incoming arrival (`-1.0` when no incoming EV). |
| `max_charging_power_kw`, `max_discharging_power_kw` | legacy | kW | Charger power limits. |
| `min_charging_power_kw`, `min_discharging_power_kw` | `entity_base` | kW | Technical minimum powers. |
| `charger_efficiency_ratio` | `entity_base` | ratio | Fixed/default efficiency. |
| `phase_connection_L1/L2/L3` | `entity_base` | flag | 1.0 for each phase the charger is connected to; `"phase_connection": "all_phases"` sets all three. Present only when a building sets `observations.phase_encoding: true` under `electrical_service` or `charging_constraints`, one column per phase name. |
| `commanded_power_kw`, `applied_power_kw` | `entity_core_electrical` | kW | Canonical settled `t - 1` commanded and applied charger power. |
| `hours_until_departure`, `time_until_departure_ratio` | `entity_core_electrical` | hours/ratio | Connected EV usable remaining charging time until departure, including the current connected step across both 0-based and 1-based schedules (`-1.0` when unavailable). |
| `energy_to_required_soc_kwh`, `required_average_power_kw` | `entity_core_electrical` | kWh/kW | Stored energy still required to meet the departure SOC, and the average AC charger power that stores it by departure (charger efficiency times EV battery one-way efficiency, at full charger power). |
| `charging_slack_kw`, `charging_priority_ratio` | `entity_core_electrical` | kW/ratio | Charging urgency descriptors, from the AC `required_average_power_kw` and the charger power. |
| `connected_ev_soc_min_ratio` | `entity_core_electrical` | ratio | Connected EV minimum allowed SOC (`-1.0` when disconnected); EV stored energy headroom (`energy_available_kwh`, `energy_to_full_kwh`) lives on the `ev` table. |
| `can_charge`, `can_discharge`, `available_charge/discharge_power_kw`, `available_charge/discharge_action_normalized` | `entity_core_electrical` | mixed | Current feasible charger action capacity after EV battery power curves, SOC, availability, outage and headroom limits. Powers are AC-side, at the charger. |
| `max_deliverable_energy_until_departure_kwh`, `departure_energy_margin_kwh` | `entity_core_electrical` | kWh | Stored energy still deliverable by departure under current limits (AC power times charger and EV battery efficiencies) and its margin over required energy. |
| `departure_feasibility_ratio`, `min_required_action_normalized` | `entity_core_electrical` | ratio | Deadline pressure; values above `1` indicate the target needs more than the current feasible/max action. `min_required_action_normalized` is `required_average_power_kw / max_charging_power_kw`. |
| `charge_efficiency_at_max_ratio`, `discharge_efficiency_at_max_ratio` | `entity_core_electrical` | ratio | Efficiency curve values at max power. |
| `incoming_ev_required_soc_departure`, `incoming_ev_departure_time_step` | `entity_core_electrical` | ratio/steps | Incoming EV departure requirement and relative countdown steps when known (`-1.0` when absent). |
| `incoming_ev_hours_until_departure`, `incoming_ev_time_until_departure_ratio` | `entity_core_electrical` | hours/ratio | Incoming EV time pressure (`-1.0` when absent). |
| `last_requested_*`, `last_limited_*`, `last_projection_error_kw` | `entity_action_feedback` | mixed | Previous raw policy request, post-constraint command and projection error (`applied_power_kw` in `entity_core_electrical` is canonical for applied charger power). |
| `applied_energy_prev_15m_kwh`, `applied_power_mean_prev_15m_kw`, `time_since_last_nonzero_action_hours` | `entity_action_feedback` | mixed | Short action/application history (`applied_energy_prev_15m_kwh` and `applied_power_mean_prev_15m_kw` are emitted only when `seconds_per_time_step <= 900`, and are omitted on hourly schemas). |
| `clip_reason_*` | `entity_action_feedback` | flag | One-hot clipping causes applicable to chargers: availability, power/deadband, SOC, building/phase/export headroom or outage. |

### `ev`

Dynamic EV telemetry (`soc`, `energy_available_kwh`, `energy_to_full_kwh`) is masked (`-1.0` for SOC, `0.0` for energies) whenever the vehicle is not currently plugged in (`charger_state != 1`) to an active charger, while static nameplate metadata remains visible.

| Feature | Bundle | Unit | Meaning |
|---|---|---:|---|
| `soc` | legacy | ratio | Connected EV SOC (`-1.0` when unconnected). |
| `battery_capacity_kwh` | legacy | kWh | EV battery capacity. |
| `depth_of_discharge_ratio` | legacy | ratio | Allowed depth of discharge. |
| `soc_min_ratio`, `soc_max_ratio` | `entity_core_electrical` | ratio | Canonical static EV SOC bounds. |
| `energy_available_kwh`, `energy_to_full_kwh` | `entity_core_electrical` | kWh | Connected EV usable energy and [energy to full](#energy-to-full) (`0.0` when unconnected). |

### `storage`

| Feature | Bundle | Unit | Meaning |
|---|---|---:|---|
| `soc`, `capacity_kwh`, `nominal_power_kw`, `electricity_consumption_kwh` | legacy | mixed | Canonical BESS SOC, static nameplate capacity/power and settled consumption. |
| `efficiency_ratio` | `entity_base` | ratio | Rated static round-trip efficiency. |
| `phase_connection_L1/L2/L3` | `entity_base` | flag | Storage phase connection, under the same condition as for chargers. |
| `max_charge_power_kw`, `max_discharge_power_kw` | `entity_core_electrical` | kW | Current max powers (`nominal_power` times SOC-dependent power curves). |
| `energy_to_full_kwh`, `energy_available_kwh` | `entity_core_electrical` | kWh | Energy headroom ([energy to full](#energy-to-full)) and available energy. |
| `can_charge`, `can_discharge`, `available_charge/discharge_power_kw`, `available_charge/discharge_action_normalized` | `entity_core_electrical` | mixed | Current feasible BESS action capacity after SOC, outage and headroom limits, at the battery terminals. During a power outage, charging uses causal local PV availability from settled `t - 1` PV surplus (or installed PV capacity at `t = 0`). |
| `charge_headroom_ratio`, `discharge_available_ratio`, `usable_soc_ratio` | `entity_core_electrical` | ratio | Normalized BESS charge room, discharge energy and SOC within usable range. |
| `soc_min_ratio` | `entity_core_electrical` | ratio | Minimum allowed SOC from static depth of discharge. |
| `last_requested_*`, `last_limited_*`, `last_applied_power_kw`, `last_projection_error_kw`, `clip_reason_*` | `entity_action_feedback` | mixed | Previous BESS action request, limited command, applied power and applicable clipping causes (power limit, SOC limit, building/phase/export headroom or outage). |
| `applied_energy_prev_15m_kwh`, `applied_power_mean_prev_15m_kw`, `time_since_last_nonzero_action_hours` | `entity_action_feedback` | mixed | Short BESS action/application history (`applied_energy_prev_15m_kwh` and `applied_power_mean_prev_15m_kw` are emitted only when `seconds_per_time_step <= 900`, and are omitted on hourly schemas). |

### Energy to full

SOC is relative to the nominal capacity (`capacity_kwh`, `battery_capacity_kwh`).
Storage and connected-EV SOC observations (`electrical_storage_soc`,
`cooling/heating/dhw_storage_soc`, `storage.soc`, `ev.soc` and
`charger.connected_ev_soc`) consistently report post-standby SOC
(`energy_init / capacity`, after standby loss from the preceding transition).
Capacity fade lowers a battery's internal degraded capacity where `Battery.charge`
stops, so a faded battery is full below an SOC of 1. Under physics version 2,
the default, `storage.energy_to_full_kwh`, `ev.energy_to_full_kwh` and
`building.flexible_energy_to_full_kwh` reflect the energy the battery still
accepts. The charge features derived from them (`can_charge`,
`available_charge_power_kw`, `available_charge_action_normalized`,
`charge_headroom_ratio`, `max_deliverable_energy_until_departure_kwh`,
`departure_energy_margin_kwh`, `departure_feasibility_ratio` and the
`flexible_charge_*` and `community_flexible_*` sums) follow. Internal degradation
and step-varying curve scalars (`degraded_capacity_kwh`,
`current_efficiency_ratio` and `one_way_efficiency_ratio`) are not exposed as
direct agent observations.

### `pv`

Populated by default in `entity_base` whenever a building has a PV asset (even when `entity_core_electrical` is disabled), while still respecting explicit `solar_generation: {"active": false}` (which removes dynamic PV generation features and leaves `installed_power_kw`). Generation values are settled `t - 1` measurements (`0.0` at `t = 0`).

| Feature | Bundle | Unit | Meaning |
|---|---|---:|---|
| `generation_power_kw` | `entity_base` | kW | PV generation as power, in the last settled interval (`t - 1`, `0.0` at `t = 0`). |
| `installed_power_kw` | `entity_base` | kW | Installed PV nameplate power. |
| `generation_capacity_factor_ratio` | `entity_base` | ratio | `generation_power_kw / installed_power_kw`. |

### `deferrable_appliance`

Base deferrable features are in `entity_base` and expose the 21 non-redundant scheduling, energy and power columns: `pending`, `running`, `can_start`, `deadline_missed`, `hours_until_earliest_start`, `hours_until_latest_start`, `hours_until_deadline`, `start_window_width_hours`, `slack_steps`, `urgency_ratio`, `cycle_duration_steps`, `remaining_duration_steps`, `cycle_energy_kwh`, `remaining_energy_kwh`, `current_step_power_kw`, `start_power_kw`, `cycle_average_power_kw`, `cycle_peak_power_kw`, `priority` (observational-only; not enforced by the simulator), `must_run` (observational-only; not enforced by the simulator) and `must_start_now`. Pending cycles remain hidden until `current_global >= announced_time_step` (defaulting to `earliest_start_time_step` when `announced_time_step` is omitted), and `can_start` uses only the scheduling window, active outage (checking causal local PV plus prospective BESS/V2B backup supply during an outage) and settled `t - 1` headroom (or declared limits at `t = 0`). With `entity_action_feedback`, deferrables also expose `last_start_requested`, `last_start_applied`, `start_blocked` and `clip_reason_*`.


## Entity edges

| Edge | Shape | Links |
|---|---:|---|
| `district_to_building` | `(n_buildings, 2)` | Row 0 of the `district` table to each building. |
| `building_to_charger` | `(n_chargers, 2)` | Building to charger. |
| `building_to_storage` | `(n_storage, 2)` | Building to BESS. |
| `building_to_pv` | `(n_pv, 2)` | Building to PV. |
| `building_to_deferrable_appliance` | `(n_appliances, 2)` | Building to deferrable appliance. |
| `charger_to_ev_connected` | `(n_chargers, 2)` | Charger to connected EV; `-1` row when absent. |
| `charger_to_ev_connected_mask` | `(n_chargers,)` | Valid connected-edge mask. |
| `charger_to_ev_incoming` | `(n_chargers, 2)` | Charger to incoming EV (emitted only when dataset provides `charger_state == 2` and incoming EV observations are enabled). |
| `charger_to_ev_incoming_mask` | `(n_chargers,)` | Valid incoming-edge mask (emitted only with `charger_to_ev_incoming`). |

## Flat observations

Flat observations are controlled by `schema["observations"]`. With `central_agent=True`, observations marked `shared_in_central_agent=true` appear only once in the central vector.

### Calendar

| Observation | Unit | Meaning |
|---|---:|---|
| `month` | 1-12 | Month. |
| `day_type` | 1-8 | Day of week (`1=Monday` to `7=Sunday`) or holiday (`8`). In cyclic encodings (`flat` periodic normalization and `entity_temporal_derived`), `day_type == 8` maps to Sunday's angle (`7`) with `is_weekend = 1.0`, matching `flat` and `entity` phase conventions identically. |
| `hour` | 1-24 | Hour. |
| `minutes` | 0-59 | Minute, only if present in the dataset. |
| `seconds` | 0-59 | Second, needed for sub-minute datasets. |
| `daylight_savings_status` | binary | Daylight saving status. |

### Weather

| Observation | Unit | Meaning |
|---|---:|---|
| `outdoor_dry_bulb_temperature` | C | Outdoor temperature. |
| `outdoor_relative_humidity` | percent | Outdoor relative humidity. |
| `diffuse_solar_irradiance` | W/m2 | Diffuse irradiance. |
| `direct_solar_irradiance` | W/m2 | Direct irradiance. |
| `*_predicted_1/2/3` | same unit | Forecast horizons as encoded by the dataset. |

The simulator does not assume fixed forecast horizons. They are whatever the dataset provides.

### Pricing and carbon

| Observation | Unit | Meaning |
|---|---:|---|
| `electricity_pricing` | currency/kWh | Current grid import price. |
| `electricity_pricing_predicted_1/2/3` | currency/kWh | Price forecasts. |
| `carbon_intensity` | kgCO2/kWh | Grid carbon intensity. |

### Loads, comfort and HVAC

| Observation | Unit | Meaning |
|---|---:|---|
| `indoor_dry_bulb_temperature` | C | Indoor temperature. |
| `average_unmet_cooling_setpoint_difference` | C | Average cooling setpoint violation. |
| `indoor_relative_humidity` | percent | Indoor relative humidity. |
| `occupant_count` | people | Occupancy. |
| `indoor_dry_bulb_temperature_cooling_set_point` | C | Cooling setpoint. |
| `indoor_dry_bulb_temperature_heating_set_point` | C | Heating setpoint. |
| `indoor_dry_bulb_temperature_cooling_delta` | C | Controlled cooling delta. |
| `indoor_dry_bulb_temperature_heating_delta` | C | Controlled heating delta. |
| `comfort_band` | C | Comfort band. |
| `hvac_mode` | enum | 0 off, 1 cooling, 2 heating, 3 auto. |
| `cooling_demand` | kWh/step | Cooling thermal demand. |
| `heating_demand` | kWh/step | Heating thermal demand. |
| `dhw_demand` | kWh/step | Domestic hot water demand. |
| `non_shiftable_load` | kWh/step | Non-flexible electric load. |
| `cooling_device_efficiency` | COP/ratio | Cooling device efficiency. |
| `heating_device_efficiency` | COP/ratio | Heating device efficiency. |
| `dhw_device_efficiency` | COP/ratio | DHW device efficiency. |

### Storage, PV and net energy

| Observation | Unit | Meaning |
|---|---:|---|
| `cooling_storage_soc` | ratio | Cooling storage SOC. |
| `heating_storage_soc` | ratio | Heating storage SOC. |
| `dhw_storage_soc` | ratio | DHW storage SOC. |
| `electrical_storage_soc` | ratio | BESS SOC. |
| `*_electricity_consumption` | kWh/step | End-use electricity consumption. |
| `electrical_storage_electricity_consumption` | kWh/step | BESS consumption, positive charge and negative discharge. |
| `solar_generation` | kWh/step | PV generation after PV mode conversion in the last settled interval (`t - 1`, `0.0` at `t = 0`), as a positive value. `Building.solar_generation` stores the same series as negative values. |
| `net_electricity_consumption` | kWh/step | Import positive, export negative, in the last settled interval (`t - 1`, `0.0` at `t = 0`). |
| `power_outage` | binary | Power outage state. |
| `power_outage_unserved_energy` | kWh/step | Load left unserved during a power outage, as in the `power_outage_normalized_unserved_energy_total` KPI. Zero without an outage. Flat interface only; the entity `building` table does not include it. |
| `available_grid_power` | kW | Grid import limit for the coming interval: the smaller of the static `import_kw` and the [available grid power](schema_reference.md#available-grid-power) series. Only with a series. Flat interface only; under the entity interface the building headroom features follow the limit. |
| `market_cleared_price` | currency/kWh | Cleared P2P market contract price locked for incoming interval `t` (`0.0` at `t = 0` or when interval `t` did not clear). Auto-activated when `community_market` uses bids. |
| `market_cleared_quantity_kwh` | kWh/step | Building's cleared P2P net purchase (`> 0`) or sale (`< 0`) obligation locked for incoming interval `t` (`0.0` at `t = 0`). Auto-activated when `community_market` uses bids. |
| `market_next_grid_import_price` | currency/kWh | Published public-grid import tariff ceiling for the upcoming bidding slot `t + 1` (used to decode `market_bid_price` in `[0, 1]`). Auto-activated when `community_market` uses bids. |
| `market_next_grid_export_price` | currency/kWh | Published public-grid export tariff floor for the upcoming bidding slot `t + 1` (used to decode `market_bid_price` in `[0, 1]`). Auto-activated when `community_market` uses bids. |
| `market_last_clearing_price` | currency/kWh | Public clearing price of the last settled interval `t - 1` (`0.0` at `t = 0` or when `t - 1` did not clear); shared once in `central_agent=True`. |
| `market_last_clearing_volume_kwh` | kWh/step | Public total P2P volume cleared in the last settled interval `t - 1` (`0.0` at `t = 0`); shared once in `central_agent=True`. |

### Electrical service flat observations

A building's [`electrical_service`](schema_reference.md#electrical-service) (or its legacy
`charging_constraints`) adds these names, switched by its `observations` settings rather than by
`schema["observations"]`. With the entity interface they are columns of the `building` table, except the
one-hot phases (the `charger` table has `phase_connection_*` instead) and, when `entity_core_electrical` is on,
the two building headrooms.

| Observation | Unit | Meaning |
|---|---:|---|
| `charging_building_headroom_kw` | kW | Import headroom of the building connection after the last executed interval (the declared limit at `t = 0`, `0.0` during an outage). Only with a total import limit or an available-grid-power series. |
| `charging_building_export_headroom_kw` | kW | The same for the total export limit. Electrical service only. |
| `charging_phase_<phase>_headroom_kw`, `charging_phase_<phase>_export_headroom_kw` | kW | The same for each phase that has an import or export limit. |
| `charging_constraint_violation_kwh` | kWh/step | Energy above the limits in the last executed interval. |
| `charging_phase_one_hot_<charger>_<phase>` | flag | 1.0 for the phase the charger is on. Only with `observations.phase_encoding: true`; an `unassigned` phase is added when a charger has none. |

### EV and charger flat observations

Schema helper keys are expanded per charger.

| Schema key | Expanded key | Unit | Meaning |
|---|---|---:|---|
| `electric_vehicle_charger_connected_state` | `electric_vehicle_charger_{id}_connected_state` | binary | EV connected and ready. |
| `connected_electric_vehicle_at_charger_departure_time` | `connected_electric_vehicle_at_charger_{id}_departure_time` | steps | Steps until departure. |
| `connected_electric_vehicle_at_charger_required_soc_departure` | `connected_electric_vehicle_at_charger_{id}_required_soc_departure` | ratio | Required SOC at departure. |
| `connected_electric_vehicle_at_charger_soc` | `connected_electric_vehicle_at_charger_{id}_soc` | ratio | Connected EV SOC. |
| `connected_electric_vehicle_at_charger_battery_capacity` | `connected_electric_vehicle_at_charger_{id}_battery_capacity` | kWh | Connected EV battery capacity. |
| `electric_vehicle_charger_incoming_state` | `electric_vehicle_charger_{id}_incoming_state` | binary | Incoming EV exists. |
| `incoming_electric_vehicle_at_charger_estimated_arrival_time` | `incoming_electric_vehicle_at_charger_{id}_estimated_arrival_time` | steps | Steps until estimated arrival. |
| `incoming_electric_vehicle_at_charger_estimated_soc_arrival` | `incoming_electric_vehicle_at_charger_{id}_estimated_soc_arrival` | ratio | Estimated SOC at arrival. |

### Deferrable flat observations

`deferrable_appliance_*` helper keys are expanded per appliance. The entity [`deferrable_appliance`](observations_reference.md#deferrable_appliance) table has its own set of columns.

| Feature | Unit | Meaning |
|---|---:|---|
| `pending`, `running`, `can_start`, `deadline_missed` | binary | Cycle state flags. |
| `earliest_start_time_step`, `latest_start_time_step`, `deadline_time_step` | global timestep | Flexibility window and deadline. |
| `hours_until_latest_start`, `hours_until_deadline` | hours | Time remaining. |
| `slack_steps` | steps | Remaining slack before latest start. |
| `slack_ratio`, `urgency_ratio` | ratio | Normalized slack and urgency. |
| `cycle_duration_steps` | steps | Cycle duration. |
| `cycle_energy_kwh` | kWh | Total cycle energy. |
| `remaining_energy_kwh` | kWh | Energy still to serve. |
| `current_step_energy_kwh` | kWh/step | Cycle energy at current step. |
| `priority` | ratio | External priority (observational-only; not enforced by the simulator). |
| `must_run` | binary | Mandatory service request (observational-only; not enforced by the simulator). |
| `cycle_average_power_kw`, `cycle_peak_power_kw` | kW | Average and peak cycle power. |
| `cycle_load_factor_ratio`, `cycle_peak_step_offset_ratio` | ratio | Cycle profile descriptors. |
| `remaining_duration_steps` | steps | Remaining cycle duration. |
| `remaining_average_power_kw`, `current_step_power_kw` | kW | Remaining average and current step power. |

The `*_kwh` bounds come from the cycle definitions of the building's appliances:
`cycle_energy_kwh` and `remaining_energy_kwh` lie in [0, largest cycle energy],
`current_step_energy_kwh` in [0, largest step energy]. See
[observation bounds](interfaces_flat_entity.md#observation-bounds).

### Escalator flat observations

`escalator_*` helper keys are expanded per escalator in the flat interface. In the entity interface
the same values are columns `escalator_<id>_*` of the `building` table.

| Feature | Unit | Meaning |
|---|---:|---|
| `passengers_from_trains_15min`, `background_pedestrians_15min`, `passengers_expected_15min` | passengers/step | Aggregate demand sources and total demand. |
| `people_detected`, `available`, `service_required`, `service_met` | binary | Demand, availability and simple service indicators. |
| `passing_trains` | count | Passing trains; source arrival/departure duplicates are not double counted. |
| `minutes_to_next_train` | minutes | Time until next relevant train. |
| `state`, `requested_state` | enum `0–2` | Standby, slow or normal state. |
| `power_kw` | kW | Applied operating power. |
| `unserved_passengers_15min` | passengers/step | Demand left unserved in standby. |
