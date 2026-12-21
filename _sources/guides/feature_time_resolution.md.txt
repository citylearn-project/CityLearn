# Time steps from one hour to one second

A simulation advances in time steps of a fixed length. Most public datasets use
one hour. CityLearn also runs with 15 minutes, 1 minute, 15 seconds and down
to 1 second, which matters when you study fast events such as the start of a
charging session or a peak on one phase.

| | |
|---|---|
| Part of the schema | `seconds_per_time_step` |
| What the controller decides | Nothing new, but it decides more often |
| How it is measured | The same KPIs at every length of time step |
| Public datasets to try | `pt_rec_4` (15 minutes) and `citylearn_three_phase_electrical_service_demo_15s_parquet` (15 seconds) |
| Shortest time step | 1 second |

## How it works

The length of the time step is a key of the schema, in seconds. The data files
have one row for each time step. Energy is always given for one time step, in
kWh per step, and power in kW, so the same schema reads correctly at any
length.

The shortest time step is 1 second. No public dataset is that fine: the finest
one has 15 seconds, and a 1-second study uses your own data.

A year at 15 seconds has more than two million rows for each building, and a
year at 1 second has more than 31 million. For data of this size, CityLearn
reads Parquet files, which are smaller and faster to load than CSV files and
use the same columns.

## In the schema

This excerpt is from
`citylearn_three_phase_electrical_service_demo_15s_parquet`:

```json
{
  "seconds_per_time_step": 15,
  "simulation_start_time_step": 0,
  "simulation_end_time_step": 2102399
}
```

To run a part of it, set `simulation_end_time_step` and `episode_time_steps`
when you create the environment. A Parquet dataset needs the `parquet` extra:
`python -m pip install "citylearn[parquet]"`.

## What the controller sees and does

The actions and the observations have the same form at every length. The
controller decides at every time step, so a shorter time step gives it more
decisions, each for a shorter time. A battery or charger action is a share of
the power of the device, so it means the same at every length. An observation
of energy, such as `net_electricity_consumption`, is given for one time step,
so its values are smaller when the time step is shorter.

## What it is not

- **A shorter time step does not create detail.** If the data were measured
  each hour, setting the time step to one minute does not show what happened
  inside the hour. The time step of the schema must match the data.
- **Not free.** A year at 15 seconds or at 1 second takes much longer and uses
  much more memory than a year at one hour. Start with a short window.
- **Not below one second.** CityLearn does not model what happens inside a
  second, such as the transients of the electrical network.

## How it is measured

The KPIs are the same at every time step. A KPI of energy is a sum over the
time steps, and a KPI of power, such as a peak, is the highest value of one
time step. A peak over 15 seconds is therefore higher than the peak of the same
day averaged over an hour, and the two should not be compared.

## All the options

- [Time window and control step](schema_reference.md#time-window-and-control-step)
  in the schema reference.
- The [dataset reference](dataset_reference.md) and the
  [data and unit contract](data_unit_contract.md), for the files and their
  units.
- The [Portugal REC datasets](portugal_rec_datasets.md), at 15 minutes.

## Next

You have reached the end of this section. Continue with
[Datasets and benchmarks](https://www.citylearn.net/datasets.html) to choose a
community, or go back to
[What you can simulate](https://www.citylearn.net/features.html).
