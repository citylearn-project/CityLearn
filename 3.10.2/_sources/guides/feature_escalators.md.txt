# Escalators

An escalator in a station uses energy all day, even when nobody is on it.
CityLearn models an escalator with three states: standby, slow and normal. The
controller chooses the state, and passengers who arrive when the escalator is
in standby or unavailable count as not served.

| | |
|---|---|
| Part of the schema | `escalators` of each building |
| What the controller decides | The state of each escalator: standby, slow or normal |
| How it is measured | The passengers served and the energy used |
| Public dataset to try | None: you provide the file of the escalator |

## How it works

A file gives, for each time step, the passengers that are expected, whether
trains arrive or leave, and whether the escalator is available. The controller
sends one number, and CityLearn turns it into one of the three states. Each
state has its own power, and a state must be kept for a minimum number of time
steps.

## In the schema

The escalator is a key of a building. No public dataset has one, so this
excerpt shows the form:

```json
{
  "escalators": {
    "Escalator_1": {
      "type": "citylearn.energy_model.Escalator",
      "simulation": "Escalator_1.csv",
      "attributes": {
        "standby_power": 0.08,
        "slow_power": 0.42,
        "normal_power": 2.10,
        "minimum_state_steps": 1,
        "service_threshold_passengers": 0.5
      }
    }
  }
}
```

| Key | What it means |
|---|---|
| `simulation` | The file with the passengers and the trains at each time step. |
| `standby_power`, `slow_power`, `normal_power` | Power of each state, in kW. |
| `minimum_state_steps` | Time steps that a state is kept before it can change. |
| `service_threshold_passengers` | Number of passengers above which the escalator must serve. |

The action and the observations of the escalators stay off until the
`actions` and `observations` sections of the schema turn them on:

```json
{
  "actions": {"escalator": {"active": true}},
  "observations": {
    "escalator_passengers_expected_15min": {"active": true},
    "escalator_passing_trains": {"active": true},
    "escalator_minutes_to_next_train": {"active": true},
    "escalator_available": {"active": true},
    "escalator_state": {"active": true},
    "escalator_power_kw": {"active": true}
  }
}
```

## What the controller sees and does

The action of an escalator, `escalator_<name>`, goes from 0 to 1. A value below
1/3 asks for standby, a value below 2/3 asks for slow, and a higher value asks
for normal. In the entity interface it is a column of the `building` action
table; in the flat interface, a position of the building's vector. The
controller observes, for each escalator, the passengers expected, the trains
that pass, the minutes to the next train, whether the escalator is available,
and its state and power, as `escalator_<name>_<observation>`.

## What it is not

- **Not a simulation of people.** There are no individual passengers and no
  queues. The model uses the number of passengers expected in each time step.
- **Not a model of the station.** The trains and the passengers come from the
  file; what the controller does changes neither.

## How it is measured

The [escalators](kpis_reference.md#escalators) family reports the share of
passengers served, `district_escalator_service_service_level_ratio`, the
changes of state and the energy used,
`district_escalator_energy_electricity_consumption_total_kwh`.

## All the options

- [Escalators](schema_reference.md#escalators) in the schema reference, with
  the columns of the file.
- [Escalator control](actions_reference.md#escalator-control) in the actions
  reference, for the value that selects each state.

## Next

[Prices, carbon and weather](feature_prices_weather.md)
