# Flexible appliances

A flexible appliance is a load that must run, but not at a fixed time: a
washing machine, a dishwasher, a dryer. Each cycle has a window in which it may
start and a deadline by which it must end. The controller chooses when it
starts.

| | |
|---|---|
| Part of the schema | `deferrable_appliances` of each building |
| What the controller decides | When each cycle starts |
| How it is measured | The cycles that were completed and the ones that were missed |
| Public dataset to try | `citylearn_challenge_2022_phase_all_plus_evs` |

In the code and in the names of the KPIs these appliances are called
*deferrable appliances*.

## How it works

Two files describe an appliance. The first holds its cycle profiles: the energy
that a cycle uses at each time step, from its start to its end. The second
lists the cycles that the household wants, each with its profile, its earliest
start, its latest start and its deadline.

When the controller asks for a start, CityLearn checks that the cycle can start
now: inside its window, with time to end before its deadline and before the end
of the episode, and with enough room on the connection of the building. Then it
runs it. A cycle that has started runs to its end with its profile. A cycle
that never starts in its window is recorded as missed.

## In the schema

This excerpt is from the building `Building_1` of
`citylearn_challenge_2022_phase_all_plus_evs`:

```json
{
  "deferrable_appliances": {
    "deferrable_appliance_1": {
      "type": "citylearn.energy_model.DeferrableAppliance",
      "cycle_profiles_file": "deferrable_appliance_1_cycle_profiles.csv",
      "flexibility_schedule_file": "deferrable_appliance_1_flexibility_schedule.csv"
    }
  }
}
```

| Key | What it means |
|---|---|
| `cycle_profiles_file` | The energy of a cycle at each time step. |
| `flexibility_schedule_file` | The cycles that are wanted, with their windows and deadlines. |

## What the controller sees and does

The action of an appliance, `start` (`deferrable_appliance_<name>` with the flat
interface), is a switch: a value above 0.5 starts the next waiting cycle, if it
can start now. The controller observes whether a cycle is waiting, whether it
can start now, the time left until its latest start and its deadline, and the
energy that the cycle will use.

## What it is not

- **The controller does not shape the cycle.** It cannot pause a cycle, slow it
  down or lower its power. It chooses only the start.
- **Cycles are not invented.** The cycles that are wanted come from the
  schedule file. A controller cannot cancel one; it can only miss it.
- **Not a continuous load.** A load that can be reduced at any time, such as
  heating, is controlled through its own device.

## How it is measured

The [flexible-appliance audit](kpis_reference.md#flexible-appliance-audit)
counts the cycles by how they ended, for example
`district_deferrable_appliance_audit_completed_count` and
`district_deferrable_appliance_audit_missed_count`, and says which share of the
cycles was completed, `district_deferrable_appliance_audit_resolved_completion_ratio`.
The [flexible appliances](kpis_reference.md#flexible-appliances) family adds how
long a completed cycle waited after its earliest start, on average,
`district_deferrable_appliance_service_average_start_delay_hours`.

## All the options

- [Deferrable appliances](schema_reference.md#deferrable-appliances) in the
  schema reference.
- [How a start is decided](actions_reference.md#deferrable-appliance-start-logic)
  in the actions reference.
- The columns of the two files, in the
  [dataset reference](dataset_reference.md#deferrable-appliances).

## Next

[Escalators](feature_escalators.md)
