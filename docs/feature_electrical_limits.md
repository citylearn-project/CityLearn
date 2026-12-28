# Electrical limits

The connection of a building to the grid has a maximum power. With three
phases, each phase has its own. CityLearn can enforce these limits, so that a
study shows what happens when many cars charge at once, or when the grid
operator lowers the power that a building may draw.

| | |
|---|---|
| Part of the schema | `electrical_service` of each building |
| What the controller decides | Nothing new: its requests are cut when they pass the limit |
| How it is measured | The energy above the limits and the load on each phase |
| Public dataset to try | `citylearn_three_phase_electrical_service_demo` |

## How it works

A building has a limit for the power that it imports and a limit for the power
that it exports, in total and for each phase. Chargers and batteries are placed
on a phase.

At each time step CityLearn first serves the loads that cannot wait. If the
requests of the controller for chargers and batteries would pass a limit, it
reduces them, and it shares the power that is left between the devices. The
controller is told how much room is left, and CityLearn records the request,
the reduced value and what was applied.

A load that cannot be reduced is still served. When it passes the limit on its
own, the excess is counted as a violation.

**A limit that changes in time.** A file can give a lower import limit for each
time step, for example when the grid operator dims controllable devices during
grid stress.

**A limit for the whole community.** `district_electrical_service` sets limits
for the shared line of the community. These are only watched: CityLearn counts
the time and the power above them, and it does not reduce any device.

## In the schema

This excerpt is from the building `Building_15` of
`citylearn_three_phase_electrical_service_demo`:

```json
{
  "electrical_service": {
    "mode": "three_phase",
    "limits": {
      "total": {"import_kw": 12.0, "export_kw": 12.0},
      "per_phase": {
        "L1": {"import_kw": 7.0, "export_kw": 7.0},
        "L2": {"import_kw": 5.0, "export_kw": 5.0},
        "L3": {"import_kw": 4.0, "export_kw": 4.0}
      }
    }
  }
}
```

| Key | What it means |
|---|---|
| `mode` | `single_phase` or `three_phase`. |
| `limits.total` | Limits of the whole connection, in kW: `import_kw` and `export_kw`. A limit that is left out does not exist. |
| `limits.per_phase` | Limits of each phase, in kW, with the same two names. The entries are `L1`, `L2` and `L3` for `three_phase`, and only `L1` for `single_phase`. A phase that is left out has no limit. |

A misspelt name in `limits`, or two names for the same phase, such as `L1` and
`phase_1`, raise a `ValueError` when the environment is created. Unknown names
directly in `electrical_service` are ignored, so a misspelt `limits` leaves the
building without limits.

A charger or a battery chooses its phase with `phase_connection` in its
attributes: `L1`, `L2`, `L3` or `all_phases`.

## What the controller sees and does

There is no new action. The controller can observe the room that is left on the
connection and on each phase, the energy that passed a limit in the last time
step and, when a file gives it, the limit for the coming time step
(`available_grid_power`).

## What it is not

- **Not a model of the electrical network.** CityLearn does not compute
  voltages, currents or power flows in the lines. The limits apply to the
  active power at the connection of each building.
- **A limit of zero is not a blackout.** The building stays connected and its
  loads are served. For a blackout, see [power outages](feature_power_outages.md).
- **The community limit reduces nothing.** It is a measurement, not a
  constraint.

## How it is measured

The [electrical service and phases](kpis_reference.md#electrical-service-and-phases)
family reports the energy above the limits,
`district_electrical_service_phase_violations_energy_total_kwh`, the difference
between the phases, `district_electrical_service_phase_imbalance_phase_average_ratio`,
and the peak of each phase. Zero energy above the limits means that the
community stayed inside them.

## All the options

- [Electrical service](schema_reference.md#electrical-service) and
  [available grid power](schema_reference.md#available-grid-power) in the schema
  reference.
- [`district_electrical_service`](schema_reference.md#district-electrical-service)
  in the schema reference, for the limit of the whole community.

## Next

[Energy sharing](feature_energy_sharing.md)
