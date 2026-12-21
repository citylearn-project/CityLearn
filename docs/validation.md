# Validation and performance

This page is for contributors who change the simulator, and for researchers who
want to know how CityLearn is checked. It describes the simulation audits, the
physics checks that you can turn on in your own runs, and where the measured
results of each release are. To read the results of an ordinary simulation,
start with the [scorecard](scorecard.md) and the [KPIs reference](kpis_reference.md).

## Run the simulation audits

The audits run short simulations and compare them with physical rules and with
saved references. They are slower than the tests, and they are in the
repository, not in the installed package. Set up a clone with the test
requirements as the [developer guide](developer_guide.md) describes, then run:

```console
python scripts/audit/run_full_audit.py --strict --output-dir audit-output
```

The command runs the four audits below. It writes the report of each audit, and
a summary in `full_audit_summary.json`, to `audit-output`. It fails when an
audit fails or cannot run, for example because a dependency is missing. An
ordinary run never rewrites the saved references.

| Audit | What it checks |
|---|---|
| `physics` | The units, power, state of charge and energy of the devices, at several step lengths and when members join or leave. |
| `entity_contract` | The IDs, features and relations of the entity tables, against saved snapshots. |
| `datasets` | Every bundled dataset: its schema and data load, and a short run works in each interface that it supports. |
| `refactor_parity` | Runs with fixed commands give the same trajectories, service, cash flows, KPIs, interface payloads and exports as a frozen reference. |

To run some of them only, name them after `--audits`, for example
`--audits physics datasets`. The automatic checks run all four on every pull
request that changes more than the documentation.

## Investigate a problem

These audits are run by hand. They do not change the public datasets, and the
`--help` of each script gives its inputs and its output options.

| To investigate | Run |
|---|---|
| Energy, provenance, cash and KPIs, reconciled independently of the simulator | `scripts/audit/audit_balances.py` |
| The time axes of the inputs, and whether a seeded run replays the same | `scripts/audit/audit_temporal.py` |
| A long run: the meters and the memory use (Linux only, because it reads `/proc`) | `scripts/audit/audit_long_run.py` |
| The step time, and the cost of the physics checks | `scripts/audit/run_full_audit.py --audits performance_results` |
| Where the time of a step goes | The profiling commands in [Measure performance](developer_guide.md#measure-performance) |

## Check the physics of your own run

Any simulation can check its own physics at each step. Pass
`physics_invariant_checks=True` to `CityLearnEnv`, or set
`"physics_invariant_checks": true` in the schema. At each step, CityLearn then
rebuilds the net consumption of each building from its devices, and compares
the series of each device with its own model: the electricity of a heat pump
with its heat output and its efficiency, the energy served with the demand, and
the stored energy of a battery with its charge, its discharge and its losses.
When a check fails, the step stops with an error that names the device, the
time step and the values. The checks are off by default, and they make each
step slower.

## Measured results

Each release in the [release notes](releases.md) has a section on its
validation: the checks that passed, the runs compared with the previous release
and, when the speed changed, the measured times. Older releases are in the
[release archive](releases_archive.md).

These checks do not show that every dataset was validated over a whole year,
that a controller performs well, or that the models are calibrated against real
equipment. To reproduce a published result, use the same inputs, parameters and
version of CityLearn. Before you compare two versions, read the
[upgrade notes](migration.md).

## Next

[Publishing a release](publishing.md), for the committers.
