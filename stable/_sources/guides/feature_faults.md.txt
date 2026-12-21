# Faults and missing data

A controller that works with perfect data can fail when a sensor stops, a
forecast is wrong or a command does not arrive. CityLearn can apply such faults
during a simulation, from a file that says what fails, where and when. This is
called *robustness* in the schema and in the KPIs.

| | |
|---|---|
| Part of the schema | `robustness`, with `enabled: true` |
| What the controller decides | Nothing new |
| How it is measured | The number of faults of each kind; the other KPIs show their effect |
| Public dataset to try | `citylearn_challenge_2022_phase_all_robustness` |

## How it works

Each row of the events file is one fault, with its target, its period and its
kind. There are four kinds of target:

| Target | What the fault does | Does the physics change? |
|---|---|---|
| An observation | The controller receives a value that is missing, noisy, shifted, frozen or cut. | No |
| A forecast | The same, for a forecast. | No |
| An action | The command is lost, delayed, noisy, shifted, frozen or cut before it reaches the device. | Yes |
| A device | The device cannot be read, cannot be controlled, or both. | Yes |

A fault in an observation changes only what the controller is told. The
community itself, the rewards and the KPIs keep the real values. A fault in an
action or in a device changes what the device does.

## In the schema

This excerpt is from `citylearn_challenge_2022_phase_all_robustness`:

```json
{
  "interface": "entity",
  "robustness": {
    "enabled": true,
    "events_file": "robustness_events.csv",
    "random_seed": 2022,
    "missing_replacement_value": -9999.0
  }
}
```

The events file of that dataset starts like this:

```text
event_id,module,target_type,target_id,target_feature,start_time_step,end_time_step,mode,value,std,min_value,max_value,replacement_value,delay_steps
obs_missing_building_1,observation,building,Building_1,non_shiftable_load,24,27,missing,,,,,-9999.0,
forecast_bias_price,forecast,district,*,electricity_pricing_predicted_1,48,55,bias,0.05,,,,,
storage_action_dropout,action,storage,*,electrical_storage,72,75,dropout,,,,,,
storage_asset_outage,asset,storage,*,both,96,99,unavailable,,,,,-9999.0,
```

The first row hides the load of `Building_1` from the controller for four time
steps. The third drops the commands to every battery for four time steps.

## What the controller sees and does

A missing value arrives as `-9999.0`, which is not a real measurement and must
not be read as zero. With the entity interface and the observation bundle
`entity_robustness` turned on, as in this dataset, the controller is also told
which faults are active. With `agent_observation_contract.mode` set to
`hidden_faults`, which needs the entity interface, it is not told, and it sees
only the values that you list.

## What it is not

- **Not a random failure model.** Faults happen where and when the file says.
  Only the noise of a noisy fault is drawn at random, from a seed.
- **Not a blackout.** A fault affects data, commands or one device. For the
  loss of the grid, see [power outages](feature_power_outages.md).
- **Not a cyber-security test.** The faults are honest errors, not attacks.

## How it is measured

The [robustness](kpis_reference.md#robustness) family counts what was applied,
for example `district_robustness_events_count` and
`district_robustness_missing_observation_count`. To see the effect of the
faults, run the same controller on the same community with and without them,
and compare the cost and the service.

## All the options

- [Robustness](schema_reference.md#robustness) in the schema reference.
- The [robustness reference](robustness_reference.md), with every kind of fault
  and its parameters.

## Next

[Power outages](feature_power_outages.md)
