# Flat and Entity Interfaces

CityLearn supports two I/O contracts: `flat` for classic Gymnasium-style RL workflows and `entity` for ORL, GraphRL, Transformers and dynamic topology.

Portuguese version: [pt/interfaces_flat_entity.md](pt/interfaces_flat_entity.md).

## Quick Comparison

| Topic | Flat | Entity |
|---|---|---|
| Observation | List of vectors per building or one central vector. | Dict with entity tables and relational edges. |
| Action | List/array ordered by `env.action_names`. | Dict with action tables or an ID-keyed map. |
| Best for | RBC, MARL, wrappers, SB3-style workflows. | GNNs, transformers, dynamic input/output networks. |
| Dynamic topology | Not supported. | Supported. |
| One agent per member | `CityLearnParallelEnv`: one vector per building. | `CityLearnParallelEnv`: each member's own rows. |
| Stable IDs | Implicit through vector order. | Explicit in `env.entity_specs`. |
| EV/charger relation | Expanded flat names. | Separate tables plus `charger_to_ev_*` edges. |

## Flat Mode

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

`CityLearnEnv` has one central agent: observations are concatenated into a single vector:

```python
observations = [[all_active_features_for_all_buildings]]
```

`shared_observations` are included once in the central vector to avoid repeated weather, pricing and calendar features.

`CityLearnParallelEnv`, the multi-agent environment, keeps one vector per building
in its simulation, `env.simulation`, and returns them keyed by building name:

```python
observations = [
    [building_1_feature_1, building_1_feature_2],
    [building_2_feature_1, building_2_feature_2],
]  # env.simulation.observations
observations = {
    "Building_1": array([building_1_feature_1, building_1_feature_2]),
    "Building_2": array([building_2_feature_1, building_2_feature_2]),
}  # returned by CityLearnParallelEnv.reset() and step()
```

Flat actions of the per-building simulation follow the same convention:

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

## Causal Observation Timing (`flat` and `entity`)

Both `flat` and `entity` enforce the same strict `t - 1` causality boundary at every decision step `t`:

- **Settled interval `t - 1` (emitting `0.0` at `t = 0` before any interval executes, with `meta["endogenous_time_step"] == -1` at `t = 0`):** realized `non_shiftable_load`, `solar_generation`, `load_power_kw` (total settled building electrical load: HVAC + DHW + non-shiftable + deferrables + escalators + positive per-charger EV charging, excluding BESS and V2G discharge), `pv_power_kw`, `pv.generation_*`, `net_power_kw`, device consumptions, `cooling_demand`, `heating_demand`, `dhw_demand`, realized weather (`outdoor_dry_bulb_temperature`, `outdoor_relative_humidity`, `diffuse_solar_irradiance`, `direct_solar_irradiance`), realized `carbon_intensity`, heat-pump COP efficiencies, `entity_action_feedback` and electrical-service headroom (at `t = 0`, headroom starts from declared site and phase limits without reading step `0` load or PV). Counterfactual `*_without_control` series are excluded from observation sources and never exposed to agents.
- **Known at decision time `t`:** calendar and clock (with holiday `day_type == 8` mapped to Sunday's cyclic angle and `is_weekend = 1.0`, matching `flat` and `entity` cyclic phases without a 1-hour shift; in `entity_temporal_derived`, `hour_sin`/`hour_cos` use fractional time of day `hour + minutes / 60 + seconds / 3600`, whereas the flat periodic normalization wrapper encodes integer `hour`), current battery and EV SOC, currently connected EV and declared session request, published electricity prices (`electricity_pricing` and `electricity_pricing_predicted_*`), published weather forecasts (`*_predicted_*`), `indoor_dry_bulb_temperature` and set-points, `comfort_band`, `occupant_count`, active `power_outage`, active demand-response request, active robustness faults (without future `end_time_step`) and announced deferrable cycles (`t >= announced_time_step`, defaulting to `earliest_start_time_step`).
- **`deferrable_appliance.can_start`:** checks the scheduling window, active outage (during an outage, checking causal local PV plus prospective BESS/V2B backup supply) and settled `t - 1` headroom (or declared limits at `t = 0`) without reading step `t` load or PV.
- **Native BAU and RBC policies:** `BusinessAsUsualAgent`, `RBCBasicPolicy`, `RBCSmartPolicy` and `RBCCommunityPolicy` (as well as the `evaluate_v2()` BAU sidecar) operate on the same causal `t - 1` observations.
- **Grid-connected PV export and curtailment:** automatic inverter PV curtailment (`pv_curtailment > 0`) occurs only during islanded power outages (`power_outage == 1`), whereas grid-connected PV export above `export_kw` is recorded as an electrical-service export exceedance without automatic inverter curtailment.

## Entity Mode

```python
env = CityLearnEnv(schema, interface="entity")
```

Dynamic topology requires entity mode:

```python
env = CityLearnEnv(schema, interface="entity", topology_mode="dynamic")
```

Entity observations have this structure:

```python
{
  "tables": {
    "district": np.ndarray,
    "building": np.ndarray,
    "charger": np.ndarray,
    "ev": np.ndarray,
    "storage": np.ndarray,
    "pv": np.ndarray,
    "deferrable_appliance": np.ndarray
  },
  "edges": {
    "district_to_building": np.ndarray,
    "building_to_charger": np.ndarray,
    "building_to_storage": np.ndarray,
    "building_to_pv": np.ndarray,
    "building_to_deferrable_appliance": np.ndarray,
    "charger_to_ev_connected": np.ndarray,
    "charger_to_ev_connected_mask": np.ndarray,
    "charger_to_ev_incoming": np.ndarray,          # only when dataset has state == 2 and incoming EV obs are enabled
    "charger_to_ev_incoming_mask": np.ndarray      # only when dataset has state == 2 and incoming EV obs are enabled
  },
  "meta": {
    "time_step": int,
    "endogenous_time_step": int,
    "seconds_per_time_step": float,
    "spec_version": "entity_v1",
    "temporal_semantics": {
      "decision_time_inputs": "t",
      "realized_measurements": "t_minus_1_settled",
      "initial_realized_value": 0.0,
      "exogenous": "t_decision_inputs_and_t_minus_1_realized",
      "endogenous": "t_minus_1_settled",
      "event_boundary": "events_at_k_apply_after_transition_k_minus_1_to_k_before_observation_k"
    },
    "forecast_config": { ... },                    # active derived-forecast method, cold start and price source
    "topology_version": int,
    "demand_response": { ... },                    # only when demand_response is enabled
    "robustness": { ... },                         # only when robustness or entity_robustness is enabled (omitted under hidden_faults)
    "runtime_status": {                            # only when robustness or entity_robustness is enabled (omitted under hidden_faults)
      "version": "runtime_status_v1",
      "emits_health_state": false,
      "active_events": [],
      "asset_connections": [],
      "asset_availability": [],
      "sensor_channels": [],
      "actuator_channels": [],
      "communication_links": [],
      "value_quality": []
    }
  }
}
```

`env.observation_space` declares all three keys. `meta` is an `EntityMetaSpace`: it accepts any
mapping with `time_step`, `endogenous_time_step`, `seconds_per_time_step` and `spec_version`, so
`observation_space.contains(observations)` holds. It carries context, not features, and is not
flattenable; feed only `tables` and `edges` to a network.

`runtime_status_v1` reports simulator facts, not an RL-policy health
classification. `fault_mode` is preserved as the original cause. In
particular, a `stuck` event is not automatically labelled stale: a consumer
must derive that state from freshness, duration, semantic type and criticality.

Asset connection, asset availability, sensor-channel state,
actuator-channel state and community/cloud communication state are independent
parts of the contract. A normally disconnected EV is not a failed charger.

## Observation Bounds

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

Note on Gymnasium's `PassiveEnvChecker` and Stable Baselines3's `check_env`: a raw `CityLearnEnv(interface="flat")` exposes `observation_space: List[gymnasium.spaces.Box]` (one `Box` per agent, a Python list rather than a single `gymnasium.Space`), so running `PassiveEnvChecker` or SB3 `check_env` on a flat environment requires wrapping it with `StableBaselines3Wrapper` (combined with `ClippedObservationWrapper` when thermal observations can leave the estimated bounds). By contrast, `CityLearnEnv(interface="entity")` exposes a single `gymnasium.spaces.Dict` and passes `PassiveEnvChecker` directly.

Where the model has no hard limit, the bounds are estimates that
`Building.estimate_observation_space_limits` computes from the dataset series of
the simulation window. For the thermal observations:

| Observation | Bound |
|---|---|
| `indoor_dry_bulb_temperature` | Range of the dataset's `indoor_dry_bulb_temperature` column, widened by `maximum_temperature_delta` (20 °C by default) on each side. |
| `indoor_dry_bulb_temperature_heating_delta`, `indoor_dry_bulb_temperature_cooling_delta` | Fixed at ±`maximum_temperature_delta`, [−20, 20] by default. |
| Heating and cooling set points | Range of the dataset schedule. For occupant-interaction buildings under physics version 2, widened to `set_point_limits` (15–30 °C by default); the occupants never move the set point past those limits, so these bounds are exact. |

The deferrable appliance energies are bounded by the appliances' cycle
definitions: `cycle_energy_kwh` and `remaining_energy_kwh` by [0, the largest
cycle energy of the building's appliances], and `current_step_energy_kwh` by
[0, the largest step energy of their cycle profiles]. No cycle can report more,
so these bounds hold under any controller (CityLearn 3.6.0 used the
placeholder [-1, 1e6]). The entity `deferrable_appliance`
table bounds the three by [0, the largest cycle energy in the district, at least
1 kWh].

Every bound is then widened by `observation_space_limit_delta` (0 by default).

The indoor temperature of the LSTM buildings depends on how the HVAC is run, so
whether it stays inside these estimates depends on the controller. On the two
Quebec neighbourhoods (20 buildings, steps 0–2159):

| Controller | Indoor temperature | Heating delta | Set point |
|---|---|---|---|
| HVAC at the dataset demand: `BusinessAsUsualAgent` (the default), `RBCBasicPolicy`, `RBCSmartPolicy`, `RBCCommunityPolicy` | inside, 17.0–26.5 °C against [−1.1, 42.4] | inside | inside |
| HVAC not run: the BAU and the rule-based baselines with `hvac='off'`, `ZeroActionAgent` | below `low` in 38% of building-steps, by up to 22.6 °C | below `low` in 89% of building-steps, by up to 31.6 °C | inside |
| Random actions | above `high` in 7% of building-steps, by up to 20.7 °C | above `high` in 19% of building-steps, by up to 27.3 °C | inside |

Without heating the indoor temperature falls towards the outdoor temperature,
which in this period goes down to −32.5 °C, so the excess is on the cold side.
Random actions can heat a building well beyond any dataset value, so their
excess is on the hot side. After normalisation, the indoor temperature of an
unheated Quebec building reaches about −0.47, and its heating delta about −0.79.

The KPIs, the rewards, `evaluate()` and `evaluate_v2()` read the building state,
not the observation vector, so they do not depend on these bounds. Datasets
without HVAC actions are not affected: over a full episode on
`citylearn_challenge_2022_phase_all_plus_evs` and `pt_rec_4`, under the BAU,
`RBCSmartPolicy` and random actions, no observation leaves the space by more than
float32 rounding.

## `entity_specs`

`env.entity_specs` is the machine-readable schema for tables, columns, IDs, units, bundles and edges:

```python
specs = env.entity_specs
building_features = specs["tables"]["building"]["features"]
charger_ids = specs["tables"]["charger"]["ids"]
charger_units = specs["tables"]["charger"]["units"]
```

| Field | Contents |
|---|---|
| `ids` | Stable canonical row IDs. |
| `features` | Column names. |
| `units` | Explicit physical units from the canonical unit map. |
| `feature_metadata` | Unit, bundle and legacy flag per feature. |
| `sentinels` | Explicit sentinel conventions (`unavailable: -1.0`, `unlimited_headroom_kw: 1e6`, `masked_contract_value: -9999.0`, `zero_physical: 0.0`). |
| `actions` | Action table IDs, columns and units. |
| `edges` | Source/target table metadata. |
| `topology` | Active IDs, lifecycle and topology version. |
| `temporal_semantics` | Decision-time (`t`), settled (`t - 1`), and `event_boundary` contract. |
| `runtime_status_contract` | Status vocabulary, sparse defaults and explicit no-health-state boundary. |
| `action_execution_contract` | Requested/post-channel/limited/applied action stages. |

## Temporal Semantics

| Field | Meaning |
|---|---|
| Decision-time inputs | Read at timestep `t`. Examples: calendar, current SOC, published prices, weather forecasts, active outages and announced deferrable cycles. |
| Realized and endogenous observations | Read at settled `t - 1` (`0.0` at `t = 0`, with `meta["endogenous_time_step"] == -1` at `t = 0`). Examples: previous load, PV, weather, carbon, consumption and action feedback. |
| Terminal observation | Same rule at the final `t`: decision-time and calendar features from the last data row, realized and endogenous ones from the last executed interval. Building series still hold only executed intervals. `DeferrableAppliance` and `Escalator` evaluate read-only lifecycle/exogenous terminal views at `obs_T` (`include_all=False`) without mutating episode state or KPIs, while charger states stay at the last executed interval. |
| Topology events | Events at `k` are applied after interval `k-1` and before EV association and observation at `k`. |

## Entity Bundles

| Bundle | Default | Tables | Purpose |
|---|---:|---|---|
| `entity_base` | always on | charger, storage, pv, deferrable_appliance | Essential static, PV and service features. |
| `entity_core_electrical` | off | building, charger, ev, storage | Canonical kW powers, efficiency, headroom and flexibility descriptors. |
| `entity_community_operational` | off | district | Community kW aggregates, headroom, counts and topology version. |
| `entity_forecasts_existing` | off | district | Forecasts already present in the dataset. |
| `entity_forecasts_derived` | off | district, building | Compact point forecasts for price, load, PV and net demand at horizons `>= seconds_per_time_step` (configured by `derived_forecasts`: `load_pv_method` defaults to causal `"daily_persistence"`, while `price_source` defaults to `"known_future_market_input"` unless set to `publication_aware_day_ahead_market_input` or `daily_persistence`). |
| `entity_temporal_derived` | off | district, building | 3-step rolling net-energy means (`district` and `building`) and cyclical calendar features (`district` only; `hour_sin`/`hour_cos` use fractional time of day `hour + minutes / 60 + seconds / 3600`, and `day_type == 8` maps to Sunday with `is_weekend = 1.0`). |
| `entity_action_feedback` | off | charger, storage, deferrable_appliance | Requested, limited and applied action feedback with clipping-reason flags. |
| `entity_demand_response` | off | district | Active demand-response request fields, frozen baseline (`dr_baseline_power_kw`, `0.0` when inactive or invalid) with explicit `dr_baseline_valid` flag, and previous-step delivery/shortfall. |
| `entity_robustness` | off | district | Active robustness state and previous-step corruption counters. |

## Entity Actions

Recommended table payload:

```python
actions = {
    "tables": {
        "building": building_action_array,
        "charger": charger_action_array,
        "deferrable_appliance": deferrable_action_array
    }
}
```

ID-keyed overrides are also supported:

```python
actions = {
    "map": {
        "building:Building_1": {"electrical_storage": 0.2},
        "charger:Building_1/charger_1_1": {"electric_vehicle_storage": 0.5},
        "deferrable_appliance:Building_1/deferrable_appliance_1": {"start": 1.0}
    }
}
```

Each key is `<kind>:<id>`. `<kind>` is `building`, `charger` or `deferrable_appliance`, and
`<id>` is one of the ids listed in `env.entity_specs["actions"][<kind>]["ids"]`: the building name
for buildings, and `<building>/<device>` for chargers and deferrable appliances (note the `/`). The
example uses the ids of `Building_1` in `citylearn_challenge_2022_phase_all_plus_evs`. Use these
prefixed ids for robust GraphRL and Transformer integrations.

After an entity-mode step, `info["entity_action_execution"]` contains stable-ID
entries for building, charger, deferrable-appliance and escalator actions
(`escalator_actions`), recording the requested command, the value after channel
perturbations, the equipment-limited value, the physically applied power where
observable, and device-layer `limitation_reasons` (including
`actuator_channel_modified` when robustness channel faults alter the command).
Unavailable quantities are `None`. `info["topology_events_applied"]` identifies
events applied before the returned observation.

## One Agent per Member (`CityLearnParallelEnv`)

`CityLearnEnv` has one central agent that reads the district's entity tables and acts on all of
them. `CityLearnParallelEnv` has one agent per community member (building or household), whose
ID is the building name. Equipment such as chargers, EVs, batteries and deferrable appliances is
not an agent: it is rows in its member's tables.

```python
from citylearn import CityLearnParallelEnv

env = CityLearnParallelEnv("pt_rec_4", interface="entity")
observations, infos = env.reset()
observations["Member_001"]
# {"district": (1, F) array, "building": (1, F) array, "active": (1,) array,
#  "charger": (1, F) array, "charger_mask": (1,) array,
#  "connected_ev": (1, F) array, "connected_ev_mask": (1,) array,
#  "incoming_ev": (1, F) array, "incoming_ev_mask": (1,) array,
#  "storage": ..., "storage_mask": ..., "pv": ..., "pv_mask": ...}
env.entity_slots("Member_001")
# {"charger": ["Member_001/CHG-M001-01"], "storage": ["Member_001/electrical_storage"], "pv": ["Member_001/pv"]}
```

An agent's observation is a `gymnasium.spaces.Dict` of `float32` arrays with the columns of the
entity table of the same name in `env.simulation.entity_specs["tables"]`:

| Key | Rows |
|---|---|
| `district` | The district row, the same for every agent: weather, prices, calendar and community totals. |
| `building` | The member's own building row. |
| `active` | 1 while the member is in the community, 0 otherwise. |
| `charger`, `storage`, `pv`, `deferrable_appliance` | One row per slot of the member's assets of that type. |
| `connected_ev`, `incoming_ev` | One row per charger slot: the EV plugged into, or arriving at, that charger (`incoming_ev` only when the dataset has arrival data). |
| `<table>_mask` | One value per slot: 1 if the slot holds an entity at this step, 0 otherwise. A masked row is zeros. |

A member has as many slots as assets it can hold during the episode: the assets it has under a
static topology, and under a dynamic one every charger and deferrable appliance it starts with or
receives from a topology event, plus one battery and one PV slot. An asset keeps its slot for the
episode, so the spaces never change. `env.entity_slots(agent)` gives the ID of the asset in each
slot. A table without slots is left out, so a member without assets observes `district`,
`building` and `active` only. Observation bounds are the simulation's for each entity under a static topology,
and unbounded under a dynamic one, since future assets are not known; the entity interface does
not normalise, so keep running statistics per feature.

An agent's action is a `Dict` with a `building` row and one row per `charger` and
`deferrable_appliance` slot, with the columns of `env.simulation.entity_specs["actions"]`; rows of
empty slots are ignored. An agent can also give its flat action vector, in the order of
`env.action_names[agent]`. Both reach only the member's own equipment, at full precision.

With `topology_mode="dynamic"`, members join and leave the community during the episode. Assets
that come and go only change their member's masks, and KPIs and district series keep the history of
members that have left. While a member is not in the community, because it has not joined yet or
has left, its observation holds only the district row, with `active` and every mask 0. The
`departed_members` argument sets what else the agents see; it does not change the simulation or the
KPIs:

| | `departed_members="mask"` (default) | `departed_members="terminate"` |
|---|---|---|
| `env.agents` | Every member that can take part in the episode, for the whole episode, as `env.possible_agents`. | The members in the community. |
| A member that leaves | Stays an agent with `active` 0, a reward of 0 and its action ignored (it can be left out). | Gets `terminations[agent] = True` in the step that removes it and leaves `env.agents`. |
| A member that joins | Its `active` flag becomes 1. | Is in `env.agents` from the step that adds it, with its first observation and a reward of 0. |
| A member that comes back | Same agent ID, `active` 1 again. | A new agent per stint: `Building_3`, then `Building_3#2`, `Building_3#3`... |
| `terminations`, `truncations` | False until the episode ends. | As above; `truncations` True for every agent at the end. |
| Suits | Libraries with a fixed set of agents, such as EPyMARL or BenchMARL. | Libraries whose agents can end and appear during an episode, such as RLlib. |

Under `"terminate"`, stints are counted over the simulation period (`simulation_start_time_step`
to `simulation_end_time_step`), so a stint has the same ID in every episode, and
`env.possible_agents` holds every stint the topology events allow. Every info has the member's
name, `infos[agent]["member_id"]`, and its stint, `infos[agent]["stint"]`, to share one policy
across stints. A stint has its member's spaces.

The flat-vector wrappers of `citylearn.wrappers` need the flat interface; `RLlibMultiAgentEnv` and
the agents of `citylearn.agents.baseline` work with both. `RLlibMultiAgentEnv` uses
`departed_members="terminate"` unless its `env_kwargs` say otherwise. With the same actions, a rollout gives
the same simulation, rewards and KPIs as the decentralised entity mode of CityLearn 3.x.

## Dynamic Topology Guidance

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
