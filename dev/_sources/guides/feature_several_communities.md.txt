# Several communities

A study can run several communities at the same time, for example to compare a
residential community with a mixed one, or to report the result of a portfolio.
`MultiCommunityEnv` advances them together, one time step at a time, and adds
the results up.

| | |
|---|---|
| Part of the schema | None: the list of communities is given in Python, and each community keeps its own schema |
| What the controller decides | The same as in one community, for each of them |
| How it is measured | The KPIs of each community, and `portfolio` rows for all of them |
| Public dataset to try | Any: the [multi-community reference](multi_community_reference.md) combines `citylearn_challenge_2022_phase_all_plus_evs` and `citylearn_challenge_2022_phase_all` |

## How it works

You give `MultiCommunityEnv` a list of communities, each with its own schema.
Every community keeps its own buildings, its own prices, its own sharing rule
and its own demand-response requests. At each time step every community
advances once, and the observations and the rewards come back for all of them.

The communities must agree on the time step, the length of the episode, the
interface, the central-agent mode and the settings that change how results are
counted, so that their results can be added.

## In the schema

There is no key for this in the schema. Each community is an entry of the list
that `MultiCommunityEnv` receives, with this form:

```python
{"community_id": "north", "schema": "citylearn_challenge_2022_phase_all_plus_evs", "env_kwargs": {}, "weight": 1.0}
```

| Key | What it means |
|---|---|
| `community_id` | The name of the community in the observations, the actions and the KPIs. |
| `schema` | The schema of the community: the name of a dataset or the path of a file. |
| `env_kwargs` | Settings passed to the `CityLearnEnv` of this community. |
| `weight` | The weight of the community in the total reward and in some portfolio averages. The default is 1. |

## What the controller sees and does

The observations, the actions and the rewards are dictionaries with one entry
for each community, under its `community_id`. Each entry has the form that it
has in one community. A controller can therefore be written for one community
and used for each of them.

## What it is not

- **No energy flows between communities.** Each community trades with the grid
  and inside itself. A surplus in one cannot supply another.
- **No controller above them.** CityLearn does not coordinate the communities.
  A controller that does so is yours to write.
- **Not a way to run faster.** The communities advance one after the other.

## How it is measured

`evaluate_v2()` returns the KPIs of every community, with a `community_id`
column, and adds rows with the level `portfolio` that combine the communities.
The [levels](kpis_reference.md#levels) section of the KPIs reference gives the
rules that combine them.

## All the options

- The [multi-community reference](multi_community_reference.md), with a
  complete example that uses public datasets.

## Next

[Members and equipment that change](feature_changing_members.md)
