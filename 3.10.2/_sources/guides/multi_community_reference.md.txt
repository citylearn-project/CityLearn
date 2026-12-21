# Multi-community reference

This page lists every setting and rule of `MultiCommunityEnv`, which runs several communities in step, each
in its own `CityLearnEnv`, and reports their KPIs together as a portfolio: the constructor, `reset()` and
`step()`, the settings the communities must share, the portfolio KPIs and the exports.
[Several communities](feature_several_communities.md) explains the idea.

The communities only run in step and report together. There is no shared physics, no market between
communities, no coordination of grid-operator requests across them and no exchange of buildings.

## Example

```python
import numpy as np
from citylearn.multi_community import MultiCommunityEnv

env = MultiCommunityEnv(
    communities=[
        {
            "community_id": "community_a",
            "schema": "citylearn_challenge_2022_phase_all_plus_evs",
            "env_kwargs": {"interface": "entity", "episode_time_steps": 48},
            "weight": 1.0,
        },
        {
            "community_id": "community_b",
            "schema": "citylearn_challenge_2022_phase_all",
            "env_kwargs": {"interface": "entity", "episode_time_steps": 48},
            "weight": 2.0,
        },
    ],
    render_directory="outputs/runs",
    render_session_name="portfolio_001",
)

observations, info = env.reset(seed=0)
terminated = truncated = False

while not (terminated or truncated):
    actions = {
        community_id: {
            "tables": {
                table: np.zeros(space.shape, dtype="float32")
                for table, space in child.action_space["tables"].items()
            }
        }
        for community_id, child in env.envs.items()
    }
    observations, rewards, terminated, truncated, info = env.step(actions)

kpis = env.evaluate_v2(include_business_as_usual=False)
print(kpis.loc[kpis["level"] == "portfolio"].head())
env.close()
```

## Constructor

```python
MultiCommunityEnv(
    communities=[
        {
            "community_id": "community_a",
            "schema": "path/or/dataset/name/schema.json",
            "env_kwargs": {"interface": "entity", "episode_time_steps": 48},
            "weight": 1.0,
        }
    ],
    render_directory=None,
    render_session_name=None,
    evaluation_window=None,
)
```

The arguments are keyword-only. Without `render_directory`, exports go to `render_logs` in the working directory; without `render_session_name`, the session folder is named `multi_community_<date>_<time>`. `evaluation_window`, when given, is passed to every community whose `env_kwargs` do not set their own.

`community_id` must be unique, non-empty and safe as a relative path component. It may contain only letters, numbers, `_`, `-` and `.`. `weight` defaults to `1.0`, must be finite and non-negative, and at least one community must have a positive weight. `community_id` and `schema` are required. Only `community_id`, `schema`, `env_kwargs` and `weight` are accepted in an entry: any other key raises a `ValueError` that names it, and `weight` must be a number: a boolean or a string such as `'2'` raises a `ValueError`.

`env_kwargs` are passed to the child `CityLearnEnv`. The wrapper sets each child's `render_directory` to its own and the child's export session to `<render_session_name>/<community_id>`, so render and KPI files are separated by community.

## Reset and step

`reset()` returns child observations by community plus wrapper info:

```python
observations = {"community_a": child_observations, "community_b": child_observations}
info = {"communities": {...}, "time_step": 0}
```

`reset(seed=..., options=...)` passes `seed` to every child. `options` can hold one
mapping per community, keyed by `community_id`; a community without its own entry
receives the whole `options` mapping:

```python
# community_a replays episode 2. community_b has no entry, so it receives the
# whole mapping and replays episode 0.
env.reset(options={"community_a": {"episode_index": 2}, "episode_index": 0})

# The same options for every child.
env.reset(options={"episode_index": 2})
```

`step(actions)` expects one child action payload per community:

```python
actions = {"community_a": child_actions, "community_b": child_actions}
```

It returns:

```python
observations_by_community,
rewards_by_community,
terminated,
truncated,
info
```

`info` includes:

| Key | Meaning |
|---|---|
| `community_rewards_scalar` | Finite sum of each child reward payload. |
| `reward_total` | `sum(weight * community_reward_scalar)`. |
| `reward_mean_weighted` | `reward_total / sum(weights)`. |
| `terminated_by_community` | Child termination flags. |
| `truncated_by_community` | Child truncation flags. |

If any child terminates or truncates, the wrapper terminates or truncates too. This prevents the communities from drifting into different episode positions.

## Synchronization contract

All child environments must use:

| Requirement | Reason |
|---|---|
| Same `seconds_per_time_step` | Keeps step time aligned. |
| Same effective episode length | Keeps training batches rectangular. |
| Same `interface` | Keeps observation/action payload contracts stable. |
| Same `central_agent` mode | Avoids mixing centralized and decentralized reward/action semantics. |
| Same `physics_version` | Portfolio totals add up the `district` rows of the communities, so every community must simulate the same physics. |
| Same `random_stream_version` | Randomly drawn defaults (battery curves, efficiencies, noise) must come from the same stream definition for the totals to be comparable. |
| Same `baseline_version` | Portfolio baseline KPIs add up the baselines of the communities, so the baseline definition must match. |
| Same `business_as_usual_ev_charge_target` | Portfolio BAU totals and ratios to the BAU add up the BAU runs of the communities, so every community must charge its EVs in the BAU to the same target (`full` or `requested`). |
| Same `ev_soc_carryover` | It changes the EV state at the start of each episode in the controlled and BAU runs, so portfolio totals would otherwise mix two EV definitions. |
| Same `ev_departure_service_tolerance` and `ev_departure_within_tolerance` | They set the min-acceptable and within-tolerance thresholds of the EV departure counts that the portfolio adds up. |
| Same `energy_provenance` | A community with the provenance ledger off has no provenance rows, so the portfolio provenance totals would cover only the other communities. |
| Same `evaluation_window` when enabled | Keeps recurring window KPIs aligned across communities. |
| Same `community_market.kpis` switches, among the communities with a community market | The switches decide whether the `local_traded` and `import_share` rows exist, so the portfolio would otherwise add up only some of the communities. |

The wrapper validates these conditions at construction and again after reset, and
raises a `ValueError` that names the setting, for example:

```text
ValueError: MultiCommunityEnv requires all communities to share business_as_usual_ev_charge_target, got {'A': 'full', 'B': 'requested'}.
```

Each community draws its own random values. The wrapper passes its `community_id` to the child as
`random_stream_namespace`, which is added to the key of every random stream (drawn device parameters, EV
drift and initial SOC, occupant interactions, stochastic outages, data and robustness noise). Two communities
with the same seed and the same building or EV names, such as `pt_rec_4` and `pt_rec_15`, therefore draw
independent values, while the shared seed still selects the same episode windows. A community's draws differ
from those of the same dataset run alone as a `CityLearnEnv`; pass the same `random_stream_namespace` in
`env_kwargs` to the standalone environment to reproduce them. `compare_manifests()` reports two runs with
different namespaces as incompatible (`random_stream_namespace`)
([#462](https://github.com/citylearn-project/CityLearn/issues/462)).

Calendar windows are not part of the contract. Each child selects its episode
split from its own simulation window, `random_episode_split` setting and
`random_seed`, so communities can simulate different dates at the same step.
To share windows, give the children the same window settings and the same
`random_seed`, or pass a seed to `reset(seed=...)`, which reaches every child.

## Demand response

Demand response remains local to each community. If a community's schema has `demand_response.enabled=true`, that community loads its own `requests_file`, exposes its own request metadata in entity observations, and computes its own settlement and KPIs. `MultiCommunityEnv` does not coordinate grid-operator (DSO or TSO) requests across communities.

## KPI aggregation

`evaluate_v2()` concatenates the child KPI tables and adds a `community_id` column. It also adds portfolio rows:

```text
level = "portfolio"
name = "Portfolio"
community_id = "__portfolio__"
```

Only the `district` rows of the communities are aggregated. The [Levels](kpis_reference.md#levels) section of
the KPIs reference gives the aggregation rules, and the section of each KPI family gives the portfolio rule of
its rows, including the weight of every pooled rate. Each portfolio row has its own `description`, which states
its rule and then the definition of the `district` row, and the export manifest lists the rule of every row under
`portfolio_aggregation`.

Portfolio KPI names replace a leading `district_` prefix with `portfolio_`, for example `district_demand_response_revenue_total_eur` becomes `portfolio_demand_response_revenue_total_eur`.

## Scorecard

`scorecard(kpis=None, level=None, **evaluate_kwargs)` returns the rows of
`CityLearnEnv.SCORECARD_DEFAULT_KPIS` for every community and, with `portfolio_`
in place of `district_`, for the portfolio. Rows follow that list, then the
communities in order, with the portfolio last. `level` keeps only `'portfolio'`,
`'district'` or `'building'` rows.

## Export

`export_final_kpis()` writes each child export in its own subfolder and writes the portfolio table and its manifest in the wrapper session folder:

```text
<render_directory>/<render_session_name>/
  exported_kpis_multi_community.csv
  exported_kpis_multi_community.manifest.json
  community_a/exported_kpis.csv
  community_a/exported_kpis.manifest.json
  community_b/exported_kpis.csv
  community_b/exported_kpis.manifest.json
```

The portfolio table keeps the long `evaluate_v2()` format with local and portfolio
rows and the `unit`, `description`, `status` and `replacement` columns. It is
written as `exported_kpis_multi_community.parquet` when every community uses
`render_file_format="parquet"`. Each child keeps its wide numeric table and stores
its KPI definitions in `exported_kpis.manifest.json`.
`include_battery_health_audit=True` adds the opt-in EV battery-health rows to every
table, as in `evaluate_v2()`.

The portfolio manifest records:

| Key | Content |
|---|---|
| `kind`, `definition_version`, `simulator_version` | `"multi_community"`, the manifest version (`"multi-community-export-v1"`) and the CityLearn version. |
| `community_ids`, `weights` | The communities in order and their weights. |
| `shared_settings` | The settings every community shares (interface, central-agent mode, step, episode length, evaluation window, physics, random-stream and baseline versions, BAU EV target, EV tolerances, SOC carry-over, energy provenance). |
| `kpi_export` | `include_business_as_usual`, `include_battery_health_audit`, `kpi_round_decimals`, whether the community tables were written, and the file format. |
| `controller_identity` | The identity set with `set_experiment_identity()`. |
| `portfolio_aggregation` | The rule of each portfolio row and the rows it is built from. |
| `kpi_definitions` | Unit, description, status and replacement of every KPI in the table, portfolio rows included. |
| `communities` | For each community: its weight, random-stream namespace, the path of its manifest relative to the session folder, and the evidence that `compare_manifests()` reads. |

`set_experiment_identity(implementation, version, parameters, observation_access)`
declares the controller of every community at once. `compare_exports()` on two
portfolio tables reads their manifests: the portfolios pair when they have the
same communities, weights and portfolio rules and each community pairs with its
namesake; a community's mismatches and missing evidence are listed as
`<community_id>:<item>`, for example `community_a:controller_identity`
([#429](https://github.com/citylearn-project/CityLearn/issues/429)).
