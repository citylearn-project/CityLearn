# Observations Reference

This page is the observation dictionary for the simulator. It is intended as a human-readable and machine-readable contract for wrappers, Offline RL, GraphRL and Transformer policies.

Portuguese version: [pt/observations_reference.md](pt/observations_reference.md).

## Unit Contract

| Name pattern | Unit | Example |
|---|---:|---|
| `_power_kw`, `_kw`, `headroom_kw` | `kw` | `generation_power_kw`, `charging_slack_kw`. |
| `_kwh_step` | `kwh_step` | `net_energy_prev_3_mean_kwh_step`. |
| `_kwh` | `kwh` | `capacity_kwh`, `energy_to_full_kwh`. |
| `soc`, `_soc`, `_ratio` | `ratio` | `soc`, `electrical_storage_soc`, `urgency_ratio`. |
| `_time_step`, `_steps` | `time_step` | `connected_ev_departure_time_step`, `slack_steps` (relative countdown steps). |
| `hours_until_*`, `*_hours` | `h` | `hours_until_departure`, `start_window_width_hours`. |
| `*_count`, `*_count_previous` | `count` | `active_buildings_count`, `robustness_observation_corruption_count_previous`. |
| `electricity_pricing`, `forecast_price_*` | `currency_per_kwh` | Dataset-defined currency. |
| `dr_*_eur_per_kwh` | `eur_per_kwh` | Demand-response settlement prices. |
| `carbon_intensity` | `kgco2_per_kwh` | Grid emissions factor. |
| Temperatures | `deg_c` | `outdoor_dry_bulb_temperature`. |
| Relative humidity | `percent` | `outdoor_relative_humidity`. |
| Irradiance | `w_per_m2` | `direct_solar_irradiance`. |

Unit strings in `entity_specs` come from an explicit canonical feature-unit map (plus narrow parameterized handlers for phases, escalators and forecasts), producing zero `"unknown"` units across bundled schemas.

Common sentinels (also surfaced in `entity_specs["sentinels"]`):

| Value | Meaning |
|---:|---|
| `-1.0` | Unavailable/disconnected quantity (`UNAVAILABLE_SENTINEL`): disconnected EV SOC, missing charger EV fields, unavailable deadlines/countdowns, or absent edge indices (`-1`). |
| `1e6` | Unlimited electrical headroom (`UNLIMITED_HEADROOM_KW`). |
| `-9999.0` | Masked feature under `robustness.agent_observation_contract` `hidden_faults` allowlist (`MASKED_CONTRACT_VALUE`). |
| `0.0` | Physically zero quantity, false binary flag, or inactive/invalid `dr_baseline_power_kw` (paired with `dr_baseline_valid = 0.0`). |

## Flat Observations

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

### Pricing and Carbon

| Observation | Unit | Meaning |
|---|---:|---|
| `electricity_pricing` | currency/kWh | Current grid import price. |
| `electricity_pricing_predicted_1/2/3` | currency/kWh | Price forecasts. |
| `carbon_intensity` | kgCO2/kWh | Grid carbon intensity. |

### Loads, Comfort and HVAC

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

### Storage, PV and Net Energy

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

### EV and Charger Flat Observations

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

### Deferrable Flat Observations

`deferrable_appliance_*` helper keys are expanded per appliance. The same fields appear in the entity `deferrable_appliance` table.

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

### Escalator Flat Observations

`escalator_*` helper keys are expanded per escalator in the flat interface.

| Feature | Unit | Meaning |
|---|---:|---|
| `passengers_from_trains_15min`, `background_pedestrians_15min`, `passengers_expected_15min` | passengers/step | Aggregate demand sources and total demand. |
| `people_detected`, `available`, `service_required`, `service_met` | binary | Demand, availability and simple service indicators. |
| `passing_trains` | count | Passing trains; source arrival/departure duplicates are not double counted. |
| `minutes_to_next_train` | minutes | Time until next relevant train. |
| `state`, `requested_state` | enum `0–2` | Standby, slow or normal state. |
| `power_kw` | kW | Applied operating power. |
| `unserved_passengers_15min` | passengers/step | Demand left unserved in standby. |

## Entity Tables

Entity mode returns `tables`, `edges` and `meta`. Feature availability depends on the schema, active assets and enabled bundles.

### `district`

| Feature group | Bundle | Unit | Meaning |
|---|---|---:|---|
| Shared flat observations | legacy | varies | Shared observations from the first building. |
| Forecasts `*_predicted_*` | `entity_forecasts_existing` | varies | Dataset forecasts. |
| `community_*_power_kw` | `entity_community_operational` | kW | District/community power aggregates (`net`, `import`, `export`, `pv`, `bess`, `ev`); `community_import_power_kw` and `community_export_power_kw` report feeder net import (`max(community_net, 0)`) and export (`max(-community_net, 0)`). |
| `community_*_headroom_kw` | `entity_community_operational` | kW | Import/export headroom aggregates (`1e6` when any active member or phase is unlimited, matching building headroom). |
| `community_flexible_*_power_capacity_kw`, `community_flexible_energy_*_kwh` | `entity_community_operational` | mixed | Aggregate flexible charge/discharge power capacity and stored energy slack. |
| `active_buildings_count`, `active_chargers_count`, `active_evs_count` | `entity_community_operational` | count | Active topology counts. |
| `topology_version` | `entity_community_operational` | index | Current topology version. |
| `dr_active` | `entity_demand_response` | binary | Whether a demand-response request is active at this timestep. |
| `dr_issuer_code` | `entity_demand_response` | enum | Request issuer code: `1=dso`, `2=tso`, `0=none/unknown`. |
| `dr_direction` | `entity_demand_response` | enum | Load-perspective direction: `1=up`, `-1=down`, `0=none`. |
| `dr_target_power_kw` | `entity_demand_response` | kW | Active district target power. |
| `dr_baseline_power_kw` | `entity_demand_response` | kW | Frozen signed baseline net power for the active request when `dr_baseline_valid == 1.0` (`0.0` when inactive or invalid). |
| `dr_baseline_valid` | `entity_demand_response` | binary | Explicit validity flag for `dr_baseline_power_kw` (`1.0` when active with a valid baseline, `0.0` when inactive or invalid), avoiding sentinel collisions with negative net-export baselines. |
| `dr_time_remaining_hours` | `entity_demand_response` | hours | Time remaining in the inclusive activation window. |
| `dr_activation_price_eur_per_kwh` | `entity_demand_response` | EUR/kWh | Credited price for delivered energy. |
| `dr_shortfall_penalty_eur_per_kwh` | `entity_demand_response` | EUR/kWh | Penalty price for shortfall energy. |
| `dr_previous_delivered_power_kw` | `entity_demand_response` | kW | Delivered power settled at the previous active DR step (including at `t_end + 1`, then `0.0`). |
| `dr_previous_shortfall_power_kw` | `entity_demand_response` | kW | Shortfall power settled at the previous active DR step (including at `t_end + 1`, then `0.0`). |
| `community_net_prev_3_mean_kwh_step` | `entity_temporal_derived` | kWh/step | District 3-step rolling mean net energy. |
| `hour_sin/cos`, `day_type_sin/cos`, `month_sin/cos`, `is_weekend` | `entity_temporal_derived` | unitless/flag | Cyclical calendar features (emitted on `district` only; `hour_sin/cos` use fractional time of day including minutes and seconds; `day_type == 8` maps to Sunday with `is_weekend = 1.0`). Raw `time_step` remains only in payload `meta`. |
| `forecast_price_next_*`, `forecast_community_{load,pv,net}_next_*` | `entity_forecasts_derived` | mixed | Point forecasts at horizons `>= seconds_per_time_step` (e.g. 15m/1h/3h/6h/24h on 15-minute data, 1h/3h/6h/24h on hourly data); their source is declared in `meta.forecast_config`. |
| `market_cleared_price`, `market_cleared_volume_kwh`, `market_last_clearing_price`, `market_last_clearing_volume_kwh` | `entity_market` | currency/kWh, kWh | District P2P clearing price and volume locked for incoming interval `t` plus settled `t - 1` clearing summary (`observations["meta"]["community_market"]` also exposes `enabled`, `type`, `uses_bids`, `cleared_price`, `cleared_volume_kwh`). |

Demand-response `request_id` and structured request metadata are exposed in `observations["meta"]["demand_response"]` only when `demand_response` is enabled, while numeric baseline validity is emitted directly as `dr_baseline_valid` on `district`. Similarly, `observations["meta"]["robustness"]` and `observations["meta"]["runtime_status"]` are included only when robustness or `entity_robustness` is enabled (and withheld under `hidden_faults`). Explicit `active: false` toggles in `schema["observations"]` are respected across all flat, legacy, base, deferrable and bundle tables (except for `market_*` channels, which auto-activate when an enabled bid-based `community_market` is configured unless suppressed via `inactive_observations` or `"observation_bundles": {"entity_market": false}`).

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
| `phase_connection_L1/L2/L3` | `entity_base` | flag | Phase connection; `all_phases` marks all phases. |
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
| `phase_connection_L1/L2/L3` | `entity_base` | flag | Storage phase connection. |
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

Derived load and PV forecasts default to causal daily persistence
(`load_pv_method = "daily_persistence"`), stepping back by whole persistence
periods until the source index is strictly in the past (`<= t - 1`, so a `24h`
horizon reads `t - steps_per_day`), with a causal Day 0 cold start (`t - 1` for
`t > 0` and `0.0` at `t = 0`). A schema can explicitly set
`derived_forecasts.load_pv_method = "actual_future"` for oracle benchmarks.
`derived_forecasts.price_source` defaults to `"known_future_market_input"`
(future dataset prices) unless configured otherwise; when configured with
`publication_aware_day_ahead_market_input`, price respects the declared
day-ahead publication boundary: realised OMIE values are exposed
only after publication and otherwise use the schema's causal fallback (daily
persistence in the annual REC suite). The exact sources are exposed in
`meta.forecast_config`; real-world adapters should populate equivalent fields
from operational forecasts.

## Entity Edges

| Edge | Shape | Links |
|---|---:|---|
| `district_to_building` | `(n_buildings, 2)` | District row 0 to each building. |
| `building_to_charger` | `(n_chargers, 2)` | Building to charger. |
| `building_to_storage` | `(n_storage, 2)` | Building to BESS. |
| `building_to_pv` | `(n_pv, 2)` | Building to PV. |
| `building_to_deferrable_appliance` | `(n_appliances, 2)` | Building to deferrable appliance. |
| `charger_to_ev_connected` | `(n_chargers, 2)` | Charger to connected EV; `-1` row when absent. |
| `charger_to_ev_connected_mask` | `(n_chargers,)` | Valid connected-edge mask. |
| `charger_to_ev_incoming` | `(n_chargers, 2)` | Charger to incoming EV (emitted only when dataset provides `charger_state == 2` and incoming EV observations are enabled). |
| `charger_to_ev_incoming_mask` | `(n_chargers,)` | Valid incoming-edge mask (emitted only with `charger_to_ev_incoming`). |
