# Actions reference

This page lists every action a controller can set: its name, its range and how CityLearn turns it into
power or energy. [Actions](https://www.citylearn.net/overview/actions.html) explains what an action is, and
[Flat and entity interfaces](interfaces_flat_entity.md) compares the two ways to send them.

Actions are normalised for the controller. The simulator converts them to power or energy with the
capacity, nominal power and limits of each device and with `seconds_per_time_step`.

## General rules

| Rule | Contract |
|---|---|
| Bounds | Read from `env.action_space` and `env.action_names`. An action outside its bounds is clipped to them; see [Out-of-range actions](#out-of-range-actions). |
| Storage actions | Positive charges, negative discharges. |
| EV charger actions | Positive charges the EV, negative discharges/V2G if enabled. |
| Deferrable actions | Binary start command. `action > trigger_threshold` attempts to start the next pending cycle (`trigger_threshold` default: `0.5`). |
| Escalator actions | Three states: standby (`[0, 1/3)`), slow (`[1/3, 2/3)`) and normal (`[2/3, 1]`). |
| Internal energy | Applied step energy is `kWh/step`. |
| Power limits | Device ratings and service limits are `kW`. |
| Constraints | Charging/electrical service constraints may clip actions before application. |

## Action names

The entity interface sends the building actions as columns of its `building` action table, and the
charger and appliance actions as rows of the `charger` and `deferrable_appliance` tables
([Entity actions](#entity-actions)). The flat interface sends every action as one position of a vector, in
the order of `env.action_names`. Escalator actions exist in both interfaces.

| Name | Range | Applies to | Effect |
|---|---:|---|---|
| `cooling_or_heating_device` | `[-1, 1]` | building | Negative controls cooling, positive controls heating. Mutually exclusive with separate cooling/heating actions. |
| `cooling_device` | `[0, 1]` | building | Controls cooling demand/setpoint in dynamic buildings. |
| `heating_device` | `[0, 1]` | building | Controls heating demand/setpoint in dynamic buildings. |
| `cooling_storage` | `[-discharge_limit, charge_limit]` | building | Charge/discharge cooling thermal storage (fraction of tank capacity per hour: the charge bound is the device's maximum thermal output and the discharge bound the peak thermal demand, over the tank `capacity`, each capped at `1.0` unless `max_input_power` or `max_output_power` exceeds the `capacity`). |
| `heating_storage` | `[-discharge_limit, charge_limit]` | building | Charge/discharge heating thermal storage (fraction of tank capacity per hour: the charge bound is the device's maximum thermal output and the discharge bound the peak thermal demand, over the tank `capacity`, each capped at `1.0` unless `max_input_power` or `max_output_power` exceeds the `capacity`). |
| `dhw_storage` | `[-discharge_limit, charge_limit]` | building | Charge/discharge domestic hot water storage (fraction of tank capacity per hour: the charge bound is the device's maximum thermal output and the discharge bound the peak thermal demand, over the tank `capacity`, each capped at `1.0` unless `max_input_power` or `max_output_power` exceeds the `capacity`). |
| `electrical_storage` | `[-1, 1]` | building | Controls the building BESS. |
| `electric_vehicle_storage_{charger_id}` | `[-1, 1]` or `[0, 1]` | charger | Controls the EV connected to a charger. Negative bound depends on `max_discharging_power`. |
| `deferrable_appliance_{appliance_id}` | `[0, 1]` | appliance | Binary start command (`0` off, `1` on) for the next feasible cycle. |
| `escalator_{escalator_id}` | `[0, 1]` | escalator | Selects standby, slow or normal operation. |
| `market_bid_quantity` (`market_bid_quantity_{level}` when `bid_levels > 1`) | `[-1, 1]` | building | Step-ahead P2P market buy (`> 0`) or sell (`< 0`) quantity for interval `t + 1`, scaled by `max_bid_quantity_kwh` (or the building's physical single-step exchange bound). Auto-activated when `community_market` uses a bid-clearing mechanism. |
| `market_bid_price` (`market_bid_price_{level}` when `bid_levels > 1`) | `[0, 1]` | building | Step-ahead P2P market limit price for interval `t + 1`, mapped linearly into `[grid_export_price, grid_import_price]` at `t + 1`. The price of a buy bid is never above `grid_import_price`, also when that is below `grid_export_price`. Auto-activated when `community_market` uses a bid-clearing mechanism. |

## Out-of-range actions

Both interfaces apply one rule to an action outside `env.action_space`: it is
clipped to the nearest bound before it reaches the device. This holds for flat
action vectors, flat vectors sent to an entity environment, and entity `tables`
and `map` payloads. An action inside the bounds is applied as sent, bit for bit.
`NaN` and infinite actions are not clipped: `step()` rejects them with a
`ValueError`.

For example, with `cooling_storage` bounded by `[-0.25, 0.25]`, an action of
`0.75` charges the tank as `0.25` does. The device limits (power, capacity, SOC)
then apply as usual.

## Physical conversion

BESS action:

```text
energy_kwh_step = action * nominal_power_kw * seconds_per_time_step / 3600
```

EV charger action:

```text
charge_energy_kwh_step = positive_action * max_charging_power_kw * seconds_per_time_step / 3600
discharge_energy_kwh_step = negative_action * max_discharging_power_kw * seconds_per_time_step / 3600
```

After conversion, the asset applies SOC, capacity, efficiency, power curves and service constraints.

## Deferrable appliance start logic

A cycle starts only when all conditions hold:

| Condition | Rule |
|---|---|
| Pending cycle | A cycle with state `pending` exists. |
| Action threshold | `action > trigger_threshold` (default `0.5`). |
| Start window | `earliest_start_time_step <= current_global_time_step <= latest_start_time_step`. |
| Deadline | `current + duration_steps - 1 <= deadline_time_step`. |
| Episode window | The full cycle fits inside the current episode. |
| Headroom and outage | No active power outage blocks the start (or local islanded supply covers it) and the building's electrical-service headroom admits the cycle's starting step power (checked causally for `can_start`). |

If the agent tries too late, the start is rejected. If `latest_start_time_step` passes with no valid start, the cycle is marked as missed. The `must_run` and `priority` schedule attributes are observational-only: the simulator never auto-starts a `must_run` cycle or enforces priority ordering.

Use `deferrable_appliance_can_start` (`can_start` in the entity table) as the readiness signal, and send `1.0` only when a start is intended.

## Escalator control

An escalator action is continuous only for agent compatibility; it is discretized
into three operating states. `standby` consumes standby power and leaves any
passenger demand above `service_threshold_passengers` unserved. Both `slow` and
`normal` serve aggregate demand. `available=0` forces standby. This model does
not simulate passenger queues or capacity limits.

## Entity actions

The entity interface takes a dictionary with `tables`, `map` or both. A `map` entry replaces the table value
of its action, and an action given in neither is `0.0`. A flat action vector is accepted too. The columns
and row ids of each table are in `env.entity_specs["actions"]`.

| Table | Columns | Rows |
|---|---|---|
| `building` | The building actions above, such as `cooling_storage`, `dhw_storage`, `electrical_storage`, `market_bid_quantity` and `market_bid_price`. | One row per active building. |
| `charger` | `electric_vehicle_storage` | One row per active charger. |
| `deferrable_appliance` | `start` | One row per active appliance. |

Table payload, one array per table:

```python
actions = {
    "tables": {
        "building": [[0.0, 0.2, -0.1]],
        "charger": [[1.0], [0.0]],
        "deferrable_appliance": [[1.0]]
    }
}
```

Map payload, keyed by entity id. Each key is `<kind>:<id>`: `<kind>` is `building`, `charger` or
`deferrable_appliance`, and `<id>` is one of the ids in `env.entity_specs["actions"][<kind>]["ids"]`, the
building name for buildings and `<building>/<device>` for chargers and appliances (note the `/`). The ids
below are those of `Building_1` in `citylearn_challenge_2022_phase_all_plus_evs`:

```python
actions = {
    "map": {
        "building:Building_1": {"electrical_storage": 0.1},
        "charger:Building_1/charger_1_1": {"electric_vehicle_storage": 0.7},
        "deferrable_appliance:Building_1/deferrable_appliance_1": {"start": 1.0}
    }
}
```

After each step, `info["entity_action_execution"]` records what happened to every action, from the request
to the power applied; see the [entity interface contract](https://www.citylearn.net/overview/entity_v1_contract.html#action-execution-record).

## Step ordering

Within a time step, each building applies its actions in this order (simplified):

1. Resolve active/inactive actions and apply any robustness action/asset channel faults.
2. Update dynamic demands (when applicable), HVAC devices and thermal storage.
3. Update non-shiftable load.
4. Allocate electrical-service headroom across the feasible powers of controllable electrical assets (BESS, EV chargers, deferrable appliances and escalators).
5. Update BESS (when `electrical_storage_action < 0`, BESS discharge is prioritized before other controllable electrical consumption).
6. Update EV chargers.
7. Update deferrable appliances.
8. Update escalators.
9. Update net balance, rewards, KPIs and observations.

During a power outage, grid connection limits do not apply and islanded local supply governs dispatch: thermal storage discharges run first, followed by BESS discharge and (when `power_outage.vehicle_to_building` is `true`) EV V2B discharge capped at the building load left after PV and battery output (so nothing is exported to the failed grid). Next, HVAC loads and non-shiftable load are served, followed by `deferrable` appliances and `escalator` loads ahead of charging storage: charging thermal storage (a positive `cooling_storage`, `heating_storage` or `dhw_storage` action), BESS charging and EV charging run last, taking only the local solar surplus remaining after those loads. An escalator ignores `minimum_state_steps` when the remaining islanded supply cannot sustain its state, uses no more than that supply and counts the passengers it cannot serve as unserved.
