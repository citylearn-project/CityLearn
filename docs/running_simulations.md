# Run simulations

This page shows how to run a simulation from Python and from the command line,
how to choose the days that an episode covers, how to save the results to
files and how to repeat a run exactly. You need CityLearn installed: see
[Install CityLearn](https://www.citylearn.net/installation.html).
[Run your first simulation](https://www.citylearn.net/quickstart.html) explains
each line of the loop that this page uses.

## Run from Python

Every run has the same four parts: create the environment, call `reset()`, call
`step()` until the episode ends, and read the results. This script runs three
one-day episodes in a row, as a training loop does, with the business-as-usual
controller:

```python
from citylearn.agents.baseline import BusinessAsUsualAgent
from citylearn.citylearn import CityLearnEnv

env = CityLearnEnv(
    "citylearn_challenge_2022_phase_all_plus_evs",
    interface="entity",
    episode_time_steps=24,
)
agent = BusinessAsUsualAgent(env)

for episode in range(3):
    observations, info = env.reset()
    terminated = truncated = False

    while not (terminated or truncated):
        actions = agent.predict(observations)
        observations, rewards, terminated, truncated, info = env.step(actions)

    kpis = env.evaluate_v2(include_business_as_usual=False).set_index("cost_function")["value"]
    print(
        f"Episode {episode}: time steps {env.episode_tracker.episode_start_time_step} to "
        f"{env.episode_tracker.episode_end_time_step}, "
        f"cost {kpis['district_cost_total_control_eur']:.2f} EUR"
    )

env.close()
```

It prints:

```text
Episode 0: time steps 0 to 23, cost 127.66 EUR
Episode 1: time steps 23 to 46, cost 120.86 EUR
Episode 2: time steps 46 to 69, cost 115.92 EUR
```

Each `reset()` starts the next episode, and the first one gives the cost of the
first simulation. `include_business_as_usual=False` skips the run of the
business-as-usual controller that `evaluate_v2()` makes to compare with: here
the controller is that reference already. To use your own controller, replace
`BusinessAsUsualAgent`, as in
[Write your own controller](https://www.citylearn.net/usage/custom_controller.html).
To use your own community, give the path of its schema file instead of the name
of a public dataset; [Load a community](https://www.citylearn.net/usage/load_environment.html)
shows the three ways.

### When an episode ends

An episode ends only when its window of time ends. That is a time limit, not a
natural end: the batteries and the EVs would carry on, and the energy stored at
the end still has value. So the last `step()` returns `terminated=False` and
`truncated=True`, as the Gymnasium API defines a time limit.

- Stop the loop on `terminated or truncated`, as above. `env.done`, and its
  alias `env.terminated`, also say whether the episode is over.
- A learning controller should stop looking ahead only on `terminated`:

  ```text
  target = reward + gamma * (1 - terminated) * next_value  # not (1 - (terminated or truncated))
  ```

  If it treats the end of the window as the end of everything, it learns that
  stored energy is worth nothing at the end. It then empties the batteries and
  leaves the EVs uncharged in the last steps of every episode.

The bundled SAC, MARLISA and Q-learning controllers, Stable Baselines3 and
RLlib already read the two flags this way. The KPIs do not depend on them.

## Choose the episode window

Two settings choose the data that a run uses:

- `simulation_start_time_step` and `simulation_end_time_step` are the first
  and the last rows of the data that CityLearn loads, both included. The rows
  outside them are not loaded. The
  [arrival state of charge (SOC)](dataset_reference.md#arrival-soc) of an EV
  that connects at the start can come from an earlier row. The
  [exported timestamps](#exported-timestamps) can need the calendar columns of
  the first 400 days.
- `episode_time_steps` splits those rows into episodes. A number `N` gives
  episodes of `N` rows each. A list gives the `[start, end]` rows of each
  episode. Without it, one episode covers all the rows.

This example defines a training week and an evaluation week, and starts the
second one:

```python
from citylearn.citylearn import CityLearnEnv

env = CityLearnEnv(
    "citylearn_challenge_2022_phase_all_plus_evs",
    interface="entity",
    episode_time_steps=[[0, 167], [168, 335]],
)
observations, info = env.reset(options={"episode_index": 1})
print("Time steps", env.episode_tracker.episode_start_time_step, "to", env.episode_tracker.episode_end_time_step)
print("Control steps:", env.time_steps - 1)
env.close()
```

It prints:

```text
Time steps 168 to 335
Control steps: 167
```

An episode of 168 rows has 167 control steps: the last row is what the
controller observes after its last action. Without `episode_index`, each
`reset()` takes the next episode, and after the last one CityLearn starts again
from the first. With a number, two episodes in a row share their boundary row,
as the first example on this page shows. For training, `random_episode_split=True`
draws an episode at random at each reset.
[Episodes](schema_reference.md#episodes) in the schema reference lists every
rule.

The [Stable Baselines3 example](https://www.citylearn.net/usage/rl_training.html)
trains on one week and evaluates on the next, which it has not seen.

### Smoke-test a large dataset

Before a long run on a large dataset, such as one with 15-second time steps,
run a short window to check that everything works: pass
`simulation_start_time_step=0` and `simulation_end_time_step=120` to load only
the first 121 rows, then call `evaluate_v2()`. A mistake in the data or in the
controller then shows in seconds, not after the whole year.

## Save the results to files

`render_mode="end"` writes the time series of the episode and its KPIs when the
episode ends:

```python
from pathlib import Path

from citylearn.agents.baseline import BusinessAsUsualAgent
from citylearn.citylearn import CityLearnEnv

env = CityLearnEnv(
    "citylearn_challenge_2022_phase_all_plus_evs",
    interface="entity",
    episode_time_steps=24,
    render_mode="end",
    render_directory="outputs",
    render_session_name="bau_day",
)
agent = BusinessAsUsualAgent(env)
observations, info = env.reset()
terminated = truncated = False

while not (terminated or truncated):
    actions = agent.predict(observations)
    observations, rewards, terminated, truncated, info = env.step(actions)

env.close()
folder = Path(env.new_folder_path)
names = sorted(path.name for path in folder.iterdir())
print(len(names), "files in", folder.relative_to(Path.cwd()), "among them:")
for name in names:
    if "building_" not in name and "electric_vehicle_" not in name:
        print(" ", name)
```

It prints:

```text
56 files in outputs/bau_day among them:
  exported_data_business_as_usual_ep0.csv
  exported_data_community_ep0.csv
  exported_data_pricing_ep0.csv
  exported_kpis.csv
  exported_kpis.deferrable_service.json
  exported_kpis.manifest.json
```

| File | What it holds |
|---|---|
| `exported_data_community_ep0.csv` | One row per time step for the whole community: net consumption, solar generation, emissions and cost. |
| `exported_data_building_1_ep0.csv`, `exported_data_building_1_battery_ep0.csv`, ... | The same for each building, battery and charger. |
| `exported_data_electric_vehicle_1_ep0.csv`, ... | The state of each EV. |
| `exported_data_pricing_ep0.csv` | The electricity prices. |
| `exported_data_business_as_usual_ep0.csv` | The business-as-usual run on the same days. |
| `exported_kpis.csv` | The KPIs: one row per KPI, one column per building and a `District` column for the community. |
| `exported_kpis.manifest.json` | What produced the run: the version, the schema, the data files, the seeds and the window. [Comparing two exported runs](#comparing-two-exported-runs) reads it. |
| `exported_kpis.deferrable_service.json` | The service of each flexible appliance. |

`ep0` is the number of the episode. The folder is
`render_directory/render_session_name`. Without `render_directory`, it is
`render_logs` in the working directory; without `render_session_name`, it is
named after the date and time. Give each run its own session name: a name used
again writes into the same folder. An episode that you run again with
`reset(options={"episode_index": 0})` replaces its files. If you stop the new run
early, the files that it did not reach yet, such as those of a building that
joins later, still hold the earlier run. On Windows, close the Parquet files of
the earlier run before you replace them. The CSV files are in UTF-8. Set
`render_file_format="parquet"` to write Parquet files instead of CSV; it needs
the `parquet` extra.
[CityLearn UI](https://www.citylearn.net/ui.html) opens these folders in a
browser.

### Choose when the files are written

| `render_mode` | Writes | Use it for |
|---|---|---|
| `"none"`, the default | Nothing | Training. |
| `"end"` | The time series and the KPIs when the episode ends | Most runs. |
| `"during"` | The time series at every step, the KPIs when the episode ends | Following a run while it is still going. Each step is slower. |

[Output, rendering and exports](schema_reference.md#output-rendering-and-exports)
lists every setting.

### Export only the last episode

A training run has many episodes, and only the last one is worth saving. Turn
the export off for the others:

```python
from citylearn.agents.baseline import BusinessAsUsualAgent
from citylearn.citylearn import CityLearnEnv

env = CityLearnEnv(
    "citylearn_challenge_2022_phase_all_plus_evs",
    interface="entity",
    episode_time_steps=24,
    render_mode="end",
    render_directory="outputs",
    render_session_name="training",
)
agent = BusinessAsUsualAgent(env)
episodes = 3

for episode in range(episodes):
    last_episode = episode == episodes - 1
    env.render_enabled = last_episode
    env.export_kpis_on_episode_end = last_episode
    observations, info = env.reset()
    terminated = truncated = False

    while not (terminated or truncated):
        actions = agent.predict(observations)
        observations, rewards, terminated, truncated, info = env.step(actions)

env.close()
```

The folder `outputs/training` then holds the files of episode 2 only, such as
`exported_data_community_ep2.csv`. The `learn()` method of the bundled
controllers and the command line do this for you.

### Export the KPIs only

With `render_mode="none"`, call `export_final_kpis()` after the episode. It
writes `exported_kpis.csv` and its manifest without the time series:

| Call | Writes |
|---|---|
| `env.export_final_kpis()` | The KPIs with the business-as-usual rows, and the business-as-usual time series. |
| `env.export_final_kpis(export_business_as_usual_timeseries=False)` | The KPIs with the business-as-usual rows. |
| `env.export_final_kpis(include_business_as_usual=False)` | The KPIs of your controller only. This is the fastest. |

To choose these options for the last episode yourself, create the environment
with `export_kpis_on_episode_end=False` and call `export_final_kpis()` after
that episode.

### Exported timestamps

Every exported time series has a `timestamp` column, except the business-as-usual file, which has `time_step`. With a
calendar file (`time_axis.calendar_file`) it is the calendar instant converted to `timezone`, unless `start_date` is
passed to `CityLearnEnv`. Otherwise it is built from the calendar columns of one building file, read as the calendar
observations read them. This is the file of the first building of the simulation. With
[dynamic topology](feature_changing_members.md), it is the first building file in the schema that has a row for every
time step of the dataset. A time step has the same timestamp in every episode and in every simulation window.
`Building` objects are the only exception, as described below. The timestamps follow these rules:

- The time of day of row 0 of the data is `hour − 1` hours (hour 1 starts at 00:00), plus `minutes` and `seconds`.
  Data with several steps per hour need the `minutes` column if row 0 lies within an hour, and also the `seconds`
  column if it lies within a minute. Without them, the export takes the row as the start of its hour or minute, while
  the evaluation window counts back from the start of the next one.
- Its date is `start_date` (argument or schema key). Without one, the date comes from the `month` and `day_type`
  columns: if the month changes within 32 days, the first row of the new month is on its first day, otherwise
  the first row is on the first day of its month; the year is the latest up to 2024 in which that date falls on
  the weekday of `day_type` (1 Monday to 7 Sunday) and the months of the first 400 days agree with the dates. If
  row 0 is a holiday (`day_type` 8), the first row that is not a holiday gives the weekday. The year can differ from
  the real one and is never after 2024, so pass `start_date` if you know the date.
- Each later row is one `seconds_per_time_step` later, so missing or repeated rows shift the timestamps of all rows
  after them. With `timezone`, steps are elapsed time and timestamps are written in that zone with their UTC offset
  (`2023-06-27T03:00:00+01:00`), so they follow daylight-saving changes. Without it they have no offset and do not
  follow these changes. So set `timezone` for data with such a change. For data with the same number of rows on every
  day, leave it out or use a zone without such changes.

CityLearn takes the time of day of row 0 from this row itself. Without `start_date`, it takes the date from the
calendar columns of the first 400 days and of the row after them. If the simulation did not load all of these rows,
CityLearn reads them from the file of the building. A simulation of all rows of the file does not need this read, unless
CityLearn does not know the exact number of rows. Examples are a URL, a compressed file and a CSV file with a blank
line. The row that `terminal_observation_padding` adds is not used.

An environment that exports (`render_mode="during"` or `"end"`, or `render=True`) does this read when it is created.
Every other environment does it at the first export if you switch the export on later. Without `start_date`, the first
use of `env.render_start_date` does it too. The read raises an error if the file is gone by then, has changed or lacks a
needed column, and if one of the cells that give the time is blank or not a number. These cells are `hour`, `minutes`
and `seconds` of row 0. Without `start_date`, they are also `month` and `hour` of all rows that give the date, and
`day_type` up to the first row that is not a holiday. The columns `minutes` and `seconds` are optional. The read does
not notice a change of a URL or a compressed file. Without this read, CityLearn does not check the cells.

`Building` objects that you pass to `CityLearnEnv` have no file. Their timestamps come from the rows with which the
first of them was loaded. If the objects were loaded with a part of the rows, pass `start_date`. Data with several steps
per hour then also need the `minutes` column, and the `seconds` column if a step is shorter than a minute. Data with a
daylight-saving change also need `timezone`.

The public datasets start at:

| Datasets | First timestamp | Notes |
|---|---|---|
| `citylearn_challenge_2022_*`, `citylearn_three_phase_*` | `2022-07-31T23:00:00` | Row 0 is 23:00 on a Sunday in July (`month=7`, `hour=24`, `day_type=7`). |
| `citylearn_challenge_2020_climate_zone_*`, `ca_alameda_county_neighborhood`, `tx_travis_county_neighborhood`, `vt_chittenden_county_neighborhood` | `2018-01-01T00:00:00` | A 365-day year that starts on a Monday. |
| `citylearn_challenge_2021` | `2015-01-01T00:00:00` | Its four years have no 29 February, so the dates run one day behind `month` from 29 February 2016 on. They also run one day behind the `day_type` of the first building from 2018 on, because its column skips a Monday. |
| `citylearn_challenge_2023_phase_1`, `citylearn_challenge_2023_phase_2_local_evaluation` | `2018-06-01T00:00:00` | |
| `citylearn_challenge_2023_phase_2_online_evaluation_*`, `citylearn_challenge_2023_phase_3_*` | `2021-06-01T00:00:00` | |
| `baeda_3dem` | `2020-06-01T00:00:00` | |
| `quebec_neighborhood_*` | `2018-01-01T00:00:00` | The data repeat one January to March period three times; only the first period matches `month` and `day_type`. |
| `pt_rec_*` | `2023-01-01T00:00:00+00:00` | Lisbon civil time with its offset. Their `day_type` is the Lisbon weekday, with 8 on holidays from Monday to Friday. |

To read the local time of day, keep the first 19 characters, which are the same with and without an offset:
`pd.to_datetime(frame["timestamp"].str[:19])`.

## Run from the command line

The `citylearn` command runs a simulation without any Python of your own. This
command runs the same day as the first simulation:

```console
citylearn simulate citylearn_challenge_2022_phase_all_plus_evs -ke '{"interface": "entity", "episode_time_steps": 24}' -d outputs/bau -sid bau evaluate
```

It prints:

```text
Wrote the evaluation to outputs/bau/bau-evaluation.json
Wrote the evaluate_v2() KPIs to outputs/bau/bau-evaluation_v2.csv
```

`-ke` gives the arguments of `CityLearnEnv` as JSON, `-d` the output folder and
`-sid` the start of the file names. Without `-a`, the controller is the
business-as-usual controller. The two files are:

- `bau-evaluation_v2.csv`: the table of `evaluate_v2()`, with the columns
  `cost_function`, `value`, `name`, `level`, `unit`, `description`, `status`
  and `replacement`. Its `district_cost_total_control_eur` is 127.655568, as in
  the first simulation. Read it with `pandas.read_csv`, and use it to compare
  controllers.
- `bau-evaluation.json`: the window and the start and end times of the
  evaluation, the rewards, the actions, the time series, and the KPIs of
  `evaluate()` under `evaluation`. Its format stays the same for the programs
  that already read it.

The KPI table holds the business-as-usual rows, so the command runs that
controller a second time on the same days. `--no_business_as_usual` skips it
and writes the table without those rows.

`simulate` empties its output folder before it writes; `-p` keeps what is
there. The training summary records the name of the computer and of the user
only with `--record_host`, so that results can be shared without them.
[Command line interface](https://www.citylearn.net/cli.html) lists every option.

### Train and evaluate

`train` trains a controller for a number of episodes. `--evaluate` then
evaluates it, and `--save_agent` saves it. The bundled SAC controller needs the
`rl` extra; it uses the flat interface, which is the default of this dataset:

```console
citylearn simulate citylearn_challenge_2022_phase_all_plus_evs -a citylearn.agents.sac.SAC -ke '{"episode_time_steps": 24}' -rs 0 -d outputs/sac -sid sac train -e 3 --evaluate --save_agent
```

It logs the rewards of each training episode, then the files it writes:

```text
Wrote the training summary to outputs/sac/sac-train.json
Wrote the agent to outputs/sac/sac-agent.pkl
Wrote the evaluation to outputs/sac/sac-evaluation.json
Wrote the evaluate_v2() KPIs to outputs/sac/sac-evaluation_v2.csv
```

To evaluate the saved controller again, pass it with `-fa` and write to another
folder, because `simulate` would empty the one that holds it:

```console
citylearn simulate citylearn_challenge_2022_phase_all_plus_evs -fa outputs/sac/sac-agent.pkl -ke '{"episode_time_steps": 24}' -te 168 191 -d outputs/sac_day8 -sid sac evaluate
```

### Choose the days to evaluate

`evaluate` runs one episode: the first episode of the environment, or the
window that `-te start end` gives. The command above evaluates on day 8, time
steps 168 to 191, which the controller did not see in training. `-te` takes one
window: a second `-te` stops the command with an error before it runs, so run the
command once for each window. `train --evaluate` evaluates on the first training
episode unless `-te` is given: with `"episode_time_steps": 24` that is one day,
not the whole dataset.

### Stable Baselines3 agent

A Stable Baselines3 agent needs its policy in the agent arguments, and the
environment wrapped into one flat observation and action vector, which
requires a central agent. It also needs `stable-baselines3>=2.4`. This command
trains SAC for five daily episodes on the first week and evaluates it on the
first training episode:

```bash
citylearn simulate citylearn_challenge_2022_phase_all_plus_evs \
  -a stable_baselines3.SAC -ka '{"policy": "MlpPolicy"}' \
  -w citylearn.wrappers.NormalizedObservationWrapper citylearn.wrappers.StableBaselines3Wrapper \
  -ke '{"central_agent": true, "episode_time_steps": 24, "simulation_end_time_step": 167}' \
  -rs 0 -d outputs/sb3_sac -sid sb3_sac train -e 5 --evaluate --save_agent
```

Without `"policy"`, the command raises a `TypeError` that shows the argument to
add. To evaluate the saved model, pass it with `-fa` and name the algorithm
that saved it with `-a`, for example
`-a stable_baselines3.SAC -fa outputs/sb3_sac/sb3_sac-agent.zip`.

What the Stable Baselines3 wrapper supports:

- **A central agent with the flat interface only.** `StableBaselines3Wrapper`
  turns the central agent's observation and action vectors into one `Box` each,
  and raises an error with `central_agent=False`. For one policy per building,
  use `RLlibMultiAgentEnv`.
- **No entity interface.** The entity observations are tables whose size can
  change, which the Stable Baselines3 policies cannot take. The `pt_rec_*`,
  three-phase, demand-response and robustness datasets use the entity
  interface by default, so pass `"interface": "flat"` in `-ke`. Dynamic
  topology and demand response need the entity interface, so they cannot be
  used with Stable Baselines3.
- **Action bounds.** Each action keeps the bounds of its device, for example
  [-1, 1] for batteries and EV chargers and [0, 1] for others, so `check_env`
  warns that the action space is not symmetric. SAC rescales its actions to the
  bounds and PPO clips them, so both work.
- **Faults.** A missing sensor reading is replaced by
  `missing_replacement_value` (-9999 in
  `citylearn_challenge_2022_phase_all_robustness`), which falls far outside
  [0, 1] after normalisation. The policy sees that value as it is.

### Run many simulations in parallel

Write one `citylearn simulate` command per line in a text file, then run them
all:

```console
citylearn run_work_order work_order.txt -w 4
```

Each line runs in its own process, up to `-w` at a time (by default, as many
as the computer has CPUs). Lines that start with `#` are skipped. The command
fails when any of the lines fails.

## Repeat a run

A run gives the same results when it uses the same code, the same version of
CityLearn and the same seed:

- **The seed.** The public datasets set `random_seed` in their schema. Pass
  `random_seed` to `CityLearnEnv` to choose another one. It decides the values
  that CityLearn draws, such as device parameters, the first state of charge of
  the EVs and the order of random episodes; see
  [Seeds and random streams](schema_reference.md#seeds-and-random-streams).
  `reset(seed=...)` restarts the draws of the episodes only, so pass the seed
  when you create the environment.
- **The version.** Pin the version of CityLearn in the dependencies of your
  project. The manifest of each export records it.

### Comparing two exported runs

`export_final_kpis()` writes `exported_kpis.manifest.json` next to the KPI file.
`compare_exports(left, right)` reads two KPI files and their manifests and says
whether the difference between the two runs can be read as a difference between
controllers. `compare_manifests(left, right)` does the same with manifests
already loaded as dictionaries. Both are in `citylearn.comparison`, and in the
`citylearn` package itself.

| `status` | Meaning |
|---|---|
| `'paired'` | Only the controller differs. `permitted_claim` is `'controller_difference'`. |
| `'incompatible'` | A setting that changes the results differs; it is listed in `mismatches`. |
| `'unknown'` | Evidence is missing from a manifest; it is listed in `missing_evidence`. |

Constructor arguments such as `buildings`, `solar_generation` or
`simulate_power_outage` change a run without changing its schema. The manifest
therefore records what they led to at the start of the episode:

- `members` lists the buildings by name, each with its outage switch.
- `equipment_sha256` identifies the devices, including their autosized and
  randomly drawn parameters.
- `active_observations`, a part of `observation`, lists the active observations
  of each building and, with `interface='entity'`, the features of each table.
- `episode_split` names the `episode_split_boundary` and records which EV
  departures the KPIs count at the first and the last step of the episode. With
  `'disjoint'` or `ev_soc_carryover`, this depends on the episodes before and
  after it.

Load the same rows of the dataset in both runs. The features of the entity
tables, the limits of the actions and the EV departures at the first step can
depend on the loaded rows, and the comparison notices only the features.

With a dynamic topology, these entries cover every loaded building, including a
building that does not join during the episode. Two manifests that both lack one
of them compare as `'unknown'`, for example two exports of an earlier release.
So do runs that received `Building` objects through the `buildings` argument,
because no input file shows the data of these objects, and runs with a device
class of your own whose `get_metadata()` returns an object that JSON cannot
hold. The manifest does not show data that a script changes in memory after
loading.

Two runs that differ in `active_actions` or `inactive_actions` pair, because
these arguments limit what the controller may do. Without its action, a heating
or cooling device follows the demand of the dataset, so its energy use is a part
of the difference between such runs. If only one of the runs has any heating or
cooling action, they compare as `'incompatible'`, because the business-as-usual
reference then has another definition. The reference runs of `evaluate_v2()`
apply the same arguments, so they differ as well: compare only the `control`
KPIs of such a pair, and leave out the `baseline` and `business_as_usual` KPIs
and the differences to them.

CityLearn cannot tell which controller chose the actions, so each run declares
it with `env.set_experiment_identity(implementation, version, parameters)`.
**Without it, two otherwise identical runs compare as `status='unknown'` with
`missing_evidence=['controller_identity']`.**

| Argument | What it records |
|---|---|
| `implementation` | The controller's name, for example its import path. Required. |
| `version` | The version of the controller code or of its trained weights. Required. |
| `parameters` | A dictionary with the settings that define this controller. It must be JSON-serializable with finite numbers; use `{}` when there are none. |
| `observation_access` | What the controller observes. The default `'agent_payload'` is the observations returned by `reset()` and `step()`. Two runs with different values are `incompatible` (`controller_observation_access`). |

The identity is written to the manifest as `controller_identity`. It stays on
the environment across `reset()`, so call it once after creating the
environment, before `export_final_kpis()` runs, including the automatic export
at the end of the episode when `export_kpis_on_episode_end=True`. The
rule-based baselines declare their own identity: pass the agent to
`env.export_final_kpis(model=agent)` and it is recorded for you, with
`observation_access='entity_observations'`. With `MultiCommunityEnv`, call
`mc.set_experiment_identity(...)`, which sets it on every community;
`compare_exports()` then pairs two portfolio exports community by community
([multi-community export](multi_community_reference.md#export)).
`compare_exports(left, right, mode='sharing')` compares one controller with
energy sharing on and off, and also requires the two identities to be equal.

This example runs one simple controller with two values of its parameter,
exports both runs and compares them:

```python
from pathlib import Path

from citylearn.citylearn import CityLearnEnv
from citylearn.comparison import compare_exports


def run(name, battery_action):
    env = CityLearnEnv(
        "citylearn_challenge_2022_phase_all_plus_evs", interface="entity", episode_time_steps=24,
        render_directory="runs", render_session_name=name, export_kpis_on_episode_end=False,
    )
    env.set_experiment_identity(
        implementation="my_project.ConstantBattery", version="1.0",
        parameters={"battery_action": battery_action},
    )
    env.reset()
    actions = {"map": {f"building:{b.name}": {"electrical_storage": battery_action} for b in env.buildings}}
    while not env.done:
        env.step(actions)
    env.export_final_kpis(export_business_as_usual_timeseries=False)
    path = Path(env.new_folder_path) / "exported_kpis.csv"
    env.close()
    return path


report = compare_exports(run("idle", 0.0), run("charge", 0.2))
print(report["status"], report["missing_evidence"], report["mismatches"])
```

It prints:

```text
paired [] []
```

## Speed up long runs

- **Write no files while training.** Keep `render_mode="none"` and
  [export only the last episode](#export-only-the-last-episode).
- **Read the reward that `step()` returns.** `env.rewards`,
  `env.net_electricity_consumption`, `env.net_electricity_consumption_cost` and
  `env.net_electricity_consumption_emission` hold the whole episode. Read them
  at the end of the episode, not at every step.
- **Turn off what you do not report.** `energy_provenance=False` skips the
  record of where each kWh comes from. It changes no simulated value, but the
  provenance KPIs are then missing; see
  [Diagnostics and accounting](schema_reference.md#diagnostics-and-accounting).
  The opposite, `physics_invariant_checks=True`, checks the energy balances at
  every step and is slower; use it to
  [check the physics of your own run](validation.md#check-the-physics-of-your-own-run).

### Repeat one action over several time steps

`step_many()` applies the same action for several time steps and returns one
transition, for controllers that decide less often than the data changes:

```python
observations, rewards, terminated, truncated, info = env.step_many(actions, repeat_steps=4)
gamma_macro = gamma ** info["executed_steps"]
```

CityLearn still simulates every time step, so the physics, the KPIs and the
exported files are the same as with four calls to `step()`. The observations
are those after the last step, and `rewards` holds the sum of the rewards of
each agent. `info["executed_steps"]` gives the number of steps taken, fewer at
the end of the episode, to discount the transition. `return_substeps=True` adds
`substep_rewards`, `substep_infos` and `substep_actions_applied` to `info`, for
debugging.

## See also

- [Schema reference](schema_reference.md): every setting of the environment,
  with the
  [constructor arguments](schema_reference.md#constructor-arguments-that-override-schema-keys).
- [Command line interface](https://www.citylearn.net/cli.html): every option of
  the `citylearn` command.
- [Examples and tutorials](https://www.citylearn.net/usage/index.html): complete
  runs, including training with Stable Baselines3 and RLlib.
- [Several communities](feature_several_communities.md): run several
  communities in one loop.
- [Validation and performance](validation.md#run-the-simulation-audits): the
  tests and audits of the simulator, run from a clone of the repository.
