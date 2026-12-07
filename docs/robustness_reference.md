# Robustness Reference

Robustness is optional and dataset-driven. If `schema["robustness"]["enabled"]` is missing or `false`, `CityLearnEnv` behaves as before.

Portuguese version: [pt/robustness_reference.md](pt/robustness_reference.md).

## Schema

```json
"robustness": {
  "enabled": true,
  "events_file": "robustness_events.csv",
  "random_seed": 0,
  "missing_replacement_value": -9999.0,
  "modules": {
    "observations": {"enabled": true},
    "forecasts": {"enabled": true},
    "actions": {"enabled": true},
    "assets": {"enabled": true}
  },
  "agent_observation_contract": {
    "mode": "known_faults",
    "features": {}
  }
}
```

`events_file` may be CSV or Parquet and is resolved relative to the dataset root. `agent_observation_contract.mode` defaults to `"known_faults"` (the agent receives `observations["meta"]["robustness"]` and `observations["meta"]["runtime_status"]` when enabled). Under `"hidden_faults"` (entity interface only), `robustness` and `runtime_status` metadata are withheld and every entity feature not listed in `agent_observation_contract.features` is masked to `-9999.0` (see [Schema Reference: Robustness](schema_reference.md#robustness)).

## Events File

| Column | Meaning |
|---|---|
| `event_id` | Stable event identifier used in metadata and audits. |
| `module` | `observation`, `forecast`, `action` or `asset`. |
| `target_type` | `district`, `building`, `storage`, `charger`, `ev`, `pv` or `deferrable_appliance`. |
| `target_id` | Entity id/name, or `*` for compatible targets. |
| `target_feature` | Feature/action name. For assets use `telemetry`, `control` or `both`. |
| `start_time_step`, `end_time_step` | Inclusive global timestep window. |
| `mode` | Module-specific perturbation mode. |
| `value`, `std`, `min_value`, `max_value` | Optional mode parameters. |
| `replacement_value` | Missing/telemetry sentinel; defaults to `missing_replacement_value`. |
| `delay_steps` | Action delay horizon; defaults to `1`. |

## Modes

| Module | Modes |
|---|---|
| observation/forecast | `missing`, `noise`, `bias`, `stuck`, `clip` |
| action | `dropout`, `noise`, `bias`, `stuck`, `delay`, `clip` |
| asset | `unavailable` |

Observation and forecast corruption is agent-facing only. Rewards, physical KPIs and demand-response settlement still use the real simulator state. Action and asset-control events change the action effectively applied, so they can change physics and normal KPIs.

For `observation` events in `noise`, `bias` and `clip` modes, sentinel-bearing channels currently reporting `UNAVAILABLE_SENTINEL` (`-1.0`) keep `-1.0` untouched so unavailable telemetry such as disconnected EV states or idle deferrable countdowns is never perturbed or clipped into valid physical readings. Signed channels without a `-1.0` sentinel (including `dr_baseline_power_kw`, whose validity is reported separately via `dr_baseline_valid`) are perturbed normally even when their physical value equals `-1.0`. Explicit `missing` observation events and `asset` `unavailable` events still overwrite sentinel-bearing channels with `replacement_value`, while `stuck` mode latches the active value cleanly.

For `action` events, `dropout` and `stuck` hold the last applied setpoint received before the fault started (defaulting to `0.0` only when no prior command was applied in the episode), so an affected charger or storage asset keeps operating at its pre-fault setpoint and continues to occupy the site's shared electrical limits until communication recovers or local protection intervenes. In contrast, `asset` events in `unavailable` mode take the physical asset offline and force its applied control action to `0.0`, taking precedence over any concurrent action-channel event.

The baselines in `citylearn.agents.baseline` read entity observations under both interfaces. Under the flat interface, `predict(observations)` applies the step's observation events to those entity observations as the entity interface does, so a baseline run as a controller takes the same actions under both interfaces. This draws from no random stream (noise is a function of `random_seed`, the event, the step and the target), records nothing in the robustness history or KPIs and leaves the flat observations unchanged. When robustness is enabled, the native business-as-usual sidecar of `evaluate_v2()` also receives the environment's robustness observation view at every step (as well as its action and asset faults), matching an external `BusinessAsUsualAgent(env)` rollout on the same scenario.

An escalator action (flat interface only) is a `building` target whose `target_feature` is the action name, `escalator_<id>`; an `action` event on it changes the state requested from that escalator.

A PV array has no action. An `asset` event on a `pv` target with `target_feature` `control` or `both` takes the array out of service: it generates nothing during the event, so net consumption, cost, emissions, energy provenance and PV KPIs all use zero generation for those steps. The business-as-usual reference sees the same outage. With `telemetry` only the PV keeps generating and only its observations are hidden.

## Entity Diagnostics

Enable the diagnostic bundle when using entity observations:

```json
"observation_bundles": {
  "entity_robustness": {"active": true}
}
```

This adds district features for active state, previous-step corruption counts and active asset outages. Lightweight metadata is also exposed in `observations["meta"]["robustness"]` and `observations["meta"]["runtime_status"]`. Under `known_faults`, agent-facing `runtime_status["active_events"]` records expose `start_time_step` and `active_duration_steps` but withhold `end_time_step` so future fault recovery times are never leaked to controllers; internal event tracking retains `end_time_step` for execution, history and audits.

## KPIs

When robustness is enabled, `evaluate_v2()` adds district/building counters for event count, active timesteps, observation/forecast/action corruptions, asset unavailable applications, missing observations and action dropouts.

In `MultiCommunityEnv`, robustness stays independent per child community. Portfolio rows aggregate robustness `_count` KPIs in the same way as other count KPIs.
