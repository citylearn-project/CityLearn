# Members and equipment that change

A real community changes: a household joins, another leaves, somebody installs
a charger or a battery. CityLearn can apply such changes during a simulation,
at the time steps that you choose, so that a controller is tested on a
community that does not stay the same.

| | |
|---|---|
| Part of the schema | `topology_mode: "dynamic"` and a list of `topology_events` |
| What the controller decides | Nothing new, but the list of devices it controls changes |
| How it is measured | The usual KPIs, each member for the time that it was part of the community |
| Public dataset to try | `citylearn_three_phase_dynamic_topology_demo` |
| Interface | Entity only |

## How it works

The schema lists the changes as events. Each event has a time step and one of
four operations: add a member, remove a member, add a piece of equipment or
remove one. The equipment can be a charger, a flexible appliance, a PV system
or a battery.

When an event happens, the tables of observations and the list of actions
change with it. Every member and every device keeps the same name for the whole
simulation, so a controller can follow each one. A reset puts the community
back in its first state.

## In the schema

This excerpt is from `citylearn_three_phase_dynamic_topology_demo`, which has
eight events. The first adds a member, and the second copies a charger of that
member to another building:

```json
{
  "interface": "entity",
  "topology_mode": "dynamic",
  "topology_events": [
    {
      "id": "evt_add_member_18",
      "time_step": 1000,
      "operation": "add_member",
      "target_member_id": "Building_18"
    },
    {
      "id": "evt_add_charger_to_b2",
      "time_step": 1300,
      "operation": "add_asset",
      "target_member_id": "Building_2",
      "target_asset_type": "charger",
      "target_asset_id": "charger_2_dyn_1",
      "source_member_id": "Building_18",
      "source_asset_id": "charger_18_1"
    }
  ]
}
```

A member that joins later is a building of the schema with `include: false`. A
new piece of equipment is a copy of an existing one, which `overrides` can
change.

## What the controller sees and does

The controller reads the names of the rows of each table from
`env.entity_specs`, which CityLearn updates after each event. A controller that
keeps a fixed list of devices stops working when the community changes; one
that reads the names at each time step keeps working. The action tables change
too, so build them from `env.action_space` at each time step.

## What it is not

- **The controller does not decide the changes.** They are written in the
  schema before the simulation starts.
- **One PV system and one battery for each building.** Adding one replaces the
  one that was there.
- **Not available with the flat interface,** whose vectors have a fixed size.

## How it is measured

There is no KPI for the changes themselves. A member counts in the KPIs only
for the time steps when it was part of the community, and a member that left
still counts in the totals of the community. The building rows of a member that
joins or leaves carry three more columns, `topology_born_at`,
`topology_removed_at` and `topology_active`. The
[dynamic topology](kpis_reference.md#dynamic-topology) section of the KPI
reference gives the rules.

## All the options

- [Dynamic topology](schema_reference.md#dynamic-topology) in the schema
  reference, with every field of an event and the rules that are checked.
- [Flat and entity interfaces](interfaces_flat_entity.md#dynamic-topology-guidance),
  for a controller that follows the changes.
- [`examples/changing_members.py`](https://github.com/citylearn-project/CityLearn/blob/master/examples/changing_members.py),
  a complete script in which a building joins the community during an episode.

## Next

[Faults and missing data](feature_faults.md)
