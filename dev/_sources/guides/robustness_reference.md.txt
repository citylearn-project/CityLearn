# Robustness reference

This page lists the faults that CityLearn can apply during a run: the columns of the events file, the modes
of each module, what each fault changes and what the controller sees of it. [Faults and missing data](feature_faults.md)
explains the idea, and the [schema reference](schema_reference.md#robustness) gives the `robustness` keys that
turn faults on. If `robustness.enabled` is missing or `false`, no fault is applied.

## Observation contract

`robustness.agent_observation_contract.mode` decides what the controller is told about faults.

| Mode | What the controller sees |
|---|---|
| `known_faults` (default) | Every observation, with the faults applied. With the entity interface, also `observations["meta"]["robustness"]` and `observations["meta"]["runtime_status"]`, whose active events give their start but not their `end_time_step`. |
| `hidden_faults` | Entity interface only. `agent_observation_contract.features` maps each entity table to the columns the controller may read; every other column is set to `-9999.0`. `meta` keeps only the time, specification and topology-version keys and an `agent_observation_contract` entry that names the mode, and `step()` adds no `entity_action_execution` or `topology_events_applied` to `info`. `features` must name at least one column, no `robustness_*` or `fault_*` column, and no two columns that report the same measurement. |

## Events file

`events_file` is a CSV or Parquet file, resolved from the dataset's `root_directory`, with one row per event.

| Column | Type | Meaning |
|---|---|---|
| `event_id` | string | Unique event id, used in metadata and audits. |
| `module` | `observation`, `forecast`, `action`, `asset` | What the event perturbs. |
| `target_type` | `district`, `building`, `storage`, `charger`, `ev`, `pv`, `deferrable_appliance` | Kind of entity targeted. |
| `target_id` | id or `*` | Entity id or name, or `*` (also an empty cell) for every compatible target. |
| `target_feature` | name or `*` | Feature or action name (empty means `*`). For assets: `telemetry`, `control` or `both`. |
| `start_time_step`, `end_time_step` | global time step | Inclusive window, at least 0. |
| `mode` | see [Modes](robustness_reference.md#modes) | Perturbation of the module. |
| `value`, `std`, `min_value`, `max_value` | number | Optional mode parameters (`std` at least 0, `min_value <= max_value`). |
| `replacement_value` | number | Value written by `missing` events and for unavailable telemetry; defaults to `missing_replacement_value`. |
| `delay_steps` | count | Delay of `delay` action events; defaults to `1`. |
| `event_domain` | `ASSET_AVAILABILITY`, `SENSOR_CHANNEL`, `ACTUATOR_CHANNEL`, `COMMUNICATION_LINK`, `VALUE_QUALITY` | Optional; the runtime-status domain of the event, derived from the module and mode when empty. |

## Modes

| Module | Modes |
|---|---|
| observation/forecast | `missing`, `noise`, `bias`, `stuck`, `clip` |
| action | `dropout`, `noise`, `bias`, `stuck`, `delay`, `clip` |
| asset | `unavailable` |

An `observation` or `forecast` event with mode `noise` has no largest value, so the observation space of its target is unbounded. `SAC`, `MARLISA` and `DiscreteObservationWrapper` scale that observation by the bounds it has without any event. For `SAC` and `MARLISA`, this also holds behind a wrapper of your own whose property `observation_space` reads the space of the environment that it wraps. If such a wrapper reports a finite range, for example because it clips the values, this range stays in use. A wrapper that stores a copy of the space when it is created keeps the infinite bounds. A wrapper that chooses its observations by their bounds can have other observations without the event. If it keeps one whose lower and upper bounds are infinite, `SAC` and `MARLISA` raise a `ValueError`. `SAC` and `MARLISA` encode `day_type` and `daylight_savings_status` by category, so they raise a `ValueError` when an event gives one of these a value that is not a category. `NormalizedObservationWrapper` avoids this for `day_type`, because it replaces the day by its cosine and sine.

Observation and forecast corruption is agent-facing only. Rewards, physical KPIs and demand-response settlement still use the real simulator state. Action and asset-control events change the action effectively applied, so they can change physics and normal KPIs.

For `observation` events in `noise`, `bias` and `clip` modes, sentinel-bearing channels currently reporting `UNAVAILABLE_SENTINEL` (`-1.0`) keep `-1.0` untouched so unavailable telemetry such as disconnected EV states or idle deferrable countdowns is never perturbed or clipped into valid physical readings. Signed channels without a `-1.0` sentinel (including `dr_baseline_power_kw`, whose validity is reported separately via `dr_baseline_valid`) are perturbed normally even when their physical value equals `-1.0`. Explicit `missing` observation events and `asset` `unavailable` events still overwrite sentinel-bearing channels with `replacement_value`, while `stuck` mode latches the active value cleanly.

For `action` events, `dropout` and `stuck` hold the last applied setpoint received before the fault started (defaulting to `0.0` only when no prior command was applied in the episode), so an affected charger or storage asset keeps operating at its pre-fault setpoint and continues to occupy the site's shared electrical limits until communication recovers or local protection intervenes. In contrast, `asset` events in `unavailable` mode take the physical asset offline and force its applied control action to `0.0`, taking precedence over any concurrent action-channel event.

The baselines in `citylearn.agents.baseline` read entity observations under both interfaces. Under the flat interface, `predict(observations)` applies the step's observation events to those entity observations as the entity interface does, so a baseline run as a controller takes the same actions under both interfaces. This draws from no random stream (noise is a function of `random_seed`, the event, the step and the target), records nothing in the robustness history or KPIs and leaves the flat observations unchanged. When robustness is enabled, the native business-as-usual sidecar of `evaluate_v2()` also receives the environment's robustness observation view at every step (as well as its action and asset faults), matching an external `BusinessAsUsualAgent(env)` rollout on the same scenario.

An escalator action is a `building` target whose `target_feature` is the action name, `escalator_<id>`; an `action` event on it changes the state requested from that escalator.

A PV array has no action. An `asset` event on a `pv` target with `target_feature` `control` or `both` takes the array out of service: it generates nothing during the event, so net consumption, cost, emissions, energy provenance and PV KPIs all use zero generation for those steps. The business-as-usual reference sees the same outage. With `telemetry` only the PV keeps generating and only its observations are hidden.

## Entity diagnostics

Enable the diagnostic bundle when using entity observations:

```json
"observation_bundles": {
  "entity_robustness": {"active": true}
}
```

This adds features to the `district` table for active state, previous-step corruption counts and active asset outages. Lightweight metadata is also exposed in `observations["meta"]["robustness"]` and `observations["meta"]["runtime_status"]`. Under `known_faults`, agent-facing `runtime_status["active_events"]` records expose `start_time_step` and `active_duration_steps` but withhold `end_time_step` so future fault recovery times are never leaked to controllers; internal event tracking retains `end_time_step` for execution, history and audits.

## KPIs

When robustness is enabled, `evaluate_v2()` adds counters, for each building and for the community, of events, active steps,
corrupted observations, forecasts and actions, asset outages, missing observations and action dropouts. The
[KPIs reference](kpis_reference.md#robustness) defines them.

In `MultiCommunityEnv`, each community applies its own faults, and the portfolio sums the robustness `_count` KPIs like any other count.
