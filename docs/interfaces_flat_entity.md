# Flat and entity interfaces

CityLearn exchanges observations and actions with a controller in one of two forms. The entity interface uses
tables of buildings, chargers, EVs and other devices, linked by edges; the flat interface uses one vector per
building, or one for the whole community. This page sets the two side by side and gives the rules they share.
[Observations](https://www.citylearn.net/overview/observations.html) explains the idea. The
[observations reference](observations_reference.md) and the [actions reference](actions_reference.md) list
every name, and the [entity interface contract](https://www.citylearn.net/overview/entity_v1_contract.html)
gives the exact form of the entity payload.

## Quick comparison

| Topic | Entity | Flat |
|---|---|---|
| Observation | Dict with entity tables and relational edges. | List of vectors per building or one central vector. |
| Action | Dict with action tables or an ID-keyed map. | List/array ordered by `env.action_names`. |
| Best for | Graph neural networks, transformers and other networks whose input size can change. | Rule-based controllers, multi-agent reinforcement learning, wrappers and Stable Baselines3. |
| Stable IDs | Explicit in `env.entity_specs`. | Implicit through vector order. |
| EV/charger relation | Separate tables plus `charger_to_ev_*` edges. | Expanded flat names. |
| Dynamic topology, demand response, `hidden_faults` | Supported. | Not supported. |
| `citylearn.wrappers` | Not supported. | Supported. |

## Entity interface

```python
env = CityLearnEnv(schema, interface="entity")
```

Dynamic topology requires the entity interface:

```python
env = CityLearnEnv(schema, interface="entity", topology_mode="dynamic")
```

An entity observation has three parts:

```python
{
    "tables": {"district": ..., "building": ..., "charger": ..., "ev": ..., "storage": ..., "pv": ..., "deferrable_appliance": ...},
    "edges": {"district_to_building": ..., "building_to_charger": ..., "charger_to_ev_connected": ..., ...},
    "meta": {"time_step": int, "endogenous_time_step": int, "seconds_per_time_step": float, "spec_version": "entity_v1", ...},
}
```

Each table is an array with one row per entity and one column per feature; each edge is an array of row-index
pairs. The [entity interface contract](https://www.citylearn.net/overview/entity_v1_contract.html) gives the shape
of every array and every key of `meta`.

`env.observation_space` declares all three keys. `meta` is an `EntityMetaSpace`: it accepts any
mapping with `time_step`, `endogenous_time_step`, `seconds_per_time_step` and `spec_version`, so
`observation_space.contains(observations)` holds. It carries context, not features, and is not
flattenable; feed only `tables` and `edges` to a network.

## Flat interface

```python
env = CityLearnEnv(schema, interface="flat")
```

The wrappers in `citylearn.wrappers` (normalisation, discretisation, Stable
Baselines3 and RLlib) read and return these flat vectors, so they need
`interface="flat"` and raise a `ValueError` on an entity environment. The
`pt_rec_*`, three-phase, demand-response and robustness datasets default to the
entity interface: pass `interface="flat"` to use them with the wrappers. Dynamic
topology and demand response need the entity interface, so the wrappers cannot
be used with them.

With `central_agent=False`, observations are one vector per building:

```python
observations = [
    [building_1_feature_1, building_1_feature_2],
    [building_2_feature_1, building_2_feature_2],
]
```

With `central_agent=True`, observations are concatenated into a single vector:

```python
observations = [[all_active_features_for_all_buildings]]
```

`shared_observations` are included once in the central vector to avoid repeated weather, pricing and calendar features.

Flat actions follow the same convention:

```python
actions = [
    [building_1_action_1, building_1_action_2],
    [building_2_action_1, building_2_action_2],
]
```

The exact order is available through:

```python
env.observation_names
env.action_names
```

`env.observation_space` follows `env.observation_names` position by position. Each building lists
its building-level observations first, in `active_observations` order, and then the observations of
its EV chargers, deferrable appliances and escalators, grouped by device
(`Building.flat_observation_order`). Normalise by position with `observation_space.low` and `high`,
or by name with `observation_names`; both give the same bounds.

## Causal observation timing (`flat` and `entity`)

Both `flat` and `entity` enforce the same strict `t - 1` causality boundary at every decision step `t`:

- **Settled interval `t - 1` (emitting `0.0` at `t = 0` before any interval executes, with `meta["endogenous_time_step"] == -1` at `t = 0`):** realized `non_shiftable_load`, `solar_generation`, `load_power_kw` (total settled building electrical load: HVAC + DHW + non-shiftable + deferrables + escalators + positive per-charger EV charging, excluding BESS and V2G discharge), `pv_power_kw`, `pv.generation_*`, `net_power_kw`, device consumptions, `cooling_demand`, `heating_demand`, `dhw_demand`, realized weather (`outdoor_dry_bulb_temperature`, `outdoor_relative_humidity`, `diffuse_solar_irradiance`, `direct_solar_irradiance`), realized `carbon_intensity`, heat-pump COP efficiencies, `entity_action_feedback` and electrical-service headroom (at `t = 0`, headroom starts from declared site and phase limits without reading step `0` load or PV). Counterfactual `*_without_control` series are excluded from observation sources and never exposed to agents.
- **Known at decision time `t`:** calendar and clock (with holiday `day_type == 8` mapped to Sunday's cyclic angle and `is_weekend = 1.0`, matching `flat` and `entity` cyclic phases without a 1-hour shift; in `entity_temporal_derived`, `hour_sin`/`hour_cos` use fractional time of day `hour + minutes / 60 + seconds / 3600`, whereas the flat periodic normalization wrapper encodes integer `hour`), current battery and EV SOC, currently connected EV and declared session request, published electricity prices (`electricity_pricing` and `electricity_pricing_predicted_*`), published weather forecasts (`*_predicted_*`), `indoor_dry_bulb_temperature` and set-points, `comfort_band`, `occupant_count`, active `power_outage`, active demand-response request, active robustness faults (without future `end_time_step`) and announced deferrable cycles (`t >= announced_time_step`, defaulting to `earliest_start_time_step`).
- **`deferrable_appliance.can_start`:** checks the scheduling window, active outage (during an outage, checking causal local PV plus prospective BESS/V2B backup supply) and settled `t - 1` headroom (or declared limits at `t = 0`) without reading step `t` load or PV.
- **Native BAU and RBC policies:** `BusinessAsUsualAgent`, `RBCBasicPolicy`, `RBCSmartPolicy` and `RBCCommunityPolicy` (as well as the `evaluate_v2()` BAU sidecar) operate on the same causal `t - 1` observations.
- **Terminal observation:** the same rule at the final `t`: decision-time and calendar features from the last data row, realized and endogenous ones from the last executed interval. Building series still hold only executed intervals. `DeferrableAppliance` and `Escalator` evaluate read-only lifecycle/exogenous terminal views at `obs_T` (`include_all=False`) without mutating episode state or KPIs, while charger states stay at the last executed interval.
- **Topology events:** events at `k` are applied after interval `k-1` and before EV association and observation at `k`.
- **Grid-connected PV export and curtailment:** automatic inverter PV curtailment (`pv_curtailment > 0`) occurs only during islanded power outages (`power_outage == 1`), whereas grid-connected PV export above `export_kw` is recorded as an electrical-service export exceedance without automatic inverter curtailment.

## Observation bounds

`observation_space` declares a `low` and a `high` for every observation, in both
interfaces. The environment does not clip observations to these bounds, so an
observation can fall outside `observation_space`, and `observation_space.contains()`
and checks such as Stable Baselines3's `check_env` can then report it
([#357](https://github.com/citylearn-project/CityLearn/issues/357)).
`NormalizedObservationWrapper` does not clip either: it applies
`(x - low) / (high - low)`, so its outputs can leave [0, 1]. To keep observations
inside the space, add `ClippedObservationWrapper` (flat interface):

```python
from citylearn.wrappers import ClippedObservationWrapper, NormalizedObservationWrapper

env = NormalizedObservationWrapper(ClippedObservationWrapper(env))
```

Note on Gymnasium's `PassiveEnvChecker` and Stable Baselines3's `check_env`: a raw `CityLearnEnv(interface="flat")` exposes `observation_space: List[gymnasium.spaces.Box]` (one `Box` per agent, a Python list rather than a single `gymnasium.Space`), so running `PassiveEnvChecker` or SB3 `check_env` on a `central_agent=True` flat environment requires wrapping it with `StableBaselines3Wrapper` (combined with `ClippedObservationWrapper` when thermal observations can leave the estimated bounds). By contrast, `CityLearnEnv(interface="entity")` exposes a single `gymnasium.spaces.Dict` and passes `PassiveEnvChecker` directly.

Where the model has no hard limit, the bounds are estimates that
`Building.estimate_observation_space_limits` computes from the dataset series of
the simulation window. For the thermal observations:

| Observation | Bound |
|---|---|
| `indoor_dry_bulb_temperature` | Range of the dataset's `indoor_dry_bulb_temperature` column, widened by `maximum_temperature_delta` (20 °C by default) on each side. |
| `indoor_dry_bulb_temperature_heating_delta`, `indoor_dry_bulb_temperature_cooling_delta` | The indoor temperature bounds above minus the bounds of the matching set point: from the lower of −`maximum_temperature_delta` and (lowest indoor temperature bound − highest set point) to the higher of `maximum_temperature_delta` and (highest indoor temperature bound − lowest set point). Never narrower than [−20, 20] by default. |
| Heating and cooling set points | Range of the dataset schedule. For occupant-interaction buildings under physics version 2, widened to `set_point_limits` (15–30 °C by default); the occupants never move the set point past those limits, so these bounds are exact. |

The deferrable appliance energies are bounded by the appliances' cycle
definitions: `cycle_energy_kwh` and `remaining_energy_kwh` by [0, the largest
cycle energy of the building's appliances], and `current_step_energy_kwh` by
[0, the largest step energy of their cycle profiles]. No cycle can report more,
so these bounds hold under any controller. The entity `deferrable_appliance`
table has no step energy column; it bounds `cycle_energy_kwh` and
`remaining_energy_kwh` by [0, the largest cycle energy in the community, at
least 1 kWh].

Every bound is then widened by `observation_space_limit_delta` (0 by default).

The indoor temperature of the LSTM buildings depends on how the HVAC is run, so
whether it stays inside these estimates depends on the controller. On the two
Quebec neighbourhoods:

| Controller | Indoor temperature and heating delta | Set point |
|---|---|---|
| HVAC at the dataset demand: `BusinessAsUsualAgent` (the default), `RBCBasicPolicy`, `RBCSmartPolicy`, `RBCCommunityPolicy` | inside | inside |
| HVAC not run: the BAU and the rule-based baselines with `hvac='off'`, `ZeroActionAgent` | below `low` | inside |
| Random actions | above `high` | inside |

Without heating the indoor temperature falls towards the outdoor temperature,
which in a Quebec winter is far below zero, so the excess is on the cold side.
Random actions can heat a building well beyond any dataset value, so their
excess is on the hot side. After normalisation these values fall below 0 or
above 1.

The KPIs, the rewards, `evaluate()` and `evaluate_v2()` read the building state,
not the observation vector, so they do not depend on these bounds. Datasets
without HVAC actions are not affected: over a full episode on
`citylearn_challenge_2022_phase_all_plus_evs` and `pt_rec_4`, under the BAU,
`RBCSmartPolicy` and random actions, no observation leaves the space by more than
float32 rounding.

## `entity_specs`

`env.entity_specs` describes the entity payload for tools and model builders: the ids, features and units
of every table, the action tables, the edges, the bundles, the topology and the sentinel values. The
[entity interface contract](https://www.citylearn.net/overview/entity_v1_contract.html#entity-specs) lists
its keys.

```python
specs = env.entity_specs
building_features = specs["tables"]["building"]["features"]
charger_ids = specs["tables"]["charger"]["ids"]
charger_units = specs["tables"]["charger"]["units"]
```

## Entity bundles

Bundles add columns to the entity tables. `entity_base` is always on; the others are off by default and are
turned on with [`observation_bundles`](schema_reference.md#observation_bundles), which also says what each adds.
The [observations reference](observations_reference.md#entity-tables) gives the bundle of every column.

| Bundle | Adds columns to |
|---|---|
| `entity_base` | `charger`, `storage`, `pv`, `deferrable_appliance` |
| `entity_core_electrical` | `building`, `charger`, `ev`, `storage` |
| `entity_community_operational` | `district` |
| `entity_forecasts_existing` | `district` |
| `entity_forecasts_derived` | `district`, `building` |
| `entity_temporal_derived` | `district`, `building` |
| `entity_action_feedback` | `charger`, `storage`, `deferrable_appliance` |
| `entity_demand_response` | `district` |
| `entity_robustness` | `district` |
| `entity_market` | `district`, `building`; on by default when the community market clears bids |

## Entity actions

The entity interface takes action tables, an ID-keyed map, or both. The
[actions reference](actions_reference.md#entity-actions) gives the columns of each table and the form of
the keys. A map that sets three devices of `Building_1` in `citylearn_challenge_2022_phase_all_plus_evs`:

```python
actions = {
    "map": {
        "building:Building_1": {"electrical_storage": 0.2},
        "charger:Building_1/charger_1_1": {"electric_vehicle_storage": 0.5},
        "deferrable_appliance:Building_1/deferrable_appliance_1": {"start": 1.0}
    }
}
```

Use these prefixed ids for GraphRL and Transformer controllers: they stay the same when the topology
changes.

## Dynamic topology guidance

With `topology_mode="dynamic"`, members and devices join and leave during the episode, so the tables grow
and shrink. The ids of the entities that stay active do not change, and the simulator returns raw values:
normalise them outside, with running statistics per feature.

For every dynamic-topology `reset()`, the environment first restores the member pool and structural
asset composition loaded from the schema, then applies any events scheduled at time step `0`.
Added or removed chargers, deferrable appliances, PV systems, electrical storage and runtime-cloned
members therefore do not leak into the next episode. Reusing one environment across training episodes
has the same topology event timeline as recreating the environment for each episode.

When a stationary battery is added or recommissioned, its configured initial
SOC defines the opening stock. An initial SOC below the discharge reserve stays
at that value. The battery can charge immediately and can discharge once its
SOC exceeds the reserve.

| Element | Agent guidance |
|---|---|
| `topology_version` | Re-read `entity_specs` when it changes. |
| EV masks | Use `charger_to_ev_connected_mask` and `charger_to_ev_incoming_mask`. |
| Running statistics | Maintain stats per feature, not per fixed row. |
| Removed assets | Ignore IDs that disappear from `active_ids`. |
| Added assets | Initialize model memory/hidden state for new IDs. |

EV IDs identify vehicles independently of their chargers. Removing the last
charger that references an EV suspends its participation in the community.
The same EV continues to experience standby loss and the seeded away-mobility
model while suspended, with no charging from the community. Reinstalling a
charger brings back that EV and its evolved SOC. A valid arrival SOC from the
dataset is an external adjustment. A catalogue EV first activated mid-episode
opens at its configured initial SOC, and its opening stock enters the energy
accounting when it connects. The EV can connect to one charger at a time.
Departure metrics start a topology-induced connection at its observed opening
SOC and count charging opportunities from that connection onwards; EV departure
feasibility replays evaluate each charger session independently (single-charger
replay, not joint multi-EV feasibility, and two-sided for `within_tolerance`;
see [EV departure audit](kpis_reference.md#ev-departure-audit)).
Charger exports show the connection that actually took place. An incoming
vehicle appears as incoming until it connects.
