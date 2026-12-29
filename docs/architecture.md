# Architecture

This page describes how CityLearn is built. It follows the 4+1 view model: the
use cases, the logical view (the parts and the classes), the process view (what
happens when a simulation runs), the development view (how the code is
organised) and the physical view (where it runs). The diagrams of classes and
sequences use UML. Each part has its own guide, and this page links to it.

## What CityLearn simulates

CityLearn simulates one or more energy communities. Each community has members
with loads, PV, storage, heat pumps, electric vehicles and flexible appliances,
and controllers that act on them at each time step.

![One or more renewable energy communities, each with dwellings, their equipment and their controllers, connected to the grid.](../assets/images/citylearn-v3-overview.png)

## Use-case view

Three kinds of people use CityLearn. A researcher runs simulations, trains and
evaluates controllers, and compares runs. A dataset author describes a community
in a schema and its data files. A contributor adds a controller, a reward
function or a device model. Two kinds of external software connect to CityLearn:
reinforcement learning libraries, through wrappers, and CityLearn UI, which
reads the exports of a run.

![Use cases of CityLearn for a researcher, a dataset author and a contributor.](../assets/images/architecture-use-cases.svg)

| Use case | Start here |
|---|---|
| Run a simulation | [Run your first simulation](https://www.citylearn.net/quickstart.html), [Run simulations](running_simulations.md) |
| Train and evaluate a controller | [Baselines reference](baselines.md), [KPIs reference](kpis_reference.md) |
| Export a run and compare runs | [How to read the scorecard](scorecard.md), [CityLearn UI](https://www.citylearn.net/ui.html) |
| Describe a community | [Schema reference](schema_reference.md), [dataset reference](dataset_reference.md) |
| Add a controller, a reward or a device model | [Contributing guide](https://github.com/citylearn-project/CityLearn/blob/master/CONTRIBUTING.md), [developer guide](developer_guide.md) |

## Logical view

### Main parts

A schema and its data files are loaded into one environment. The environment
holds the buildings, the electric vehicles, the reward function and the clock. A
controller receives observations and a reward, and returns actions. At the end
of an episode the environment produces the KPI table and the exports.

![The main parts of CityLearn: inputs, the environment with its buildings, vehicles and services, the controller and the outputs.](../assets/images/architecture-main-parts.svg)

| Part | Role | Code | Guide |
|---|---|---|---|
| Schema and dataset | Describe the community: its members, their equipment, the data files and the settings of the simulation. | `citylearn/data.py`, `citylearn/internal/loading.py` | [Schema reference](schema_reference.md), [dataset reference](dataset_reference.md) |
| Environment | `CityLearnEnv` is the Gymnasium environment. It owns the buildings, the electric vehicles and the clock, and runs the time steps. | `citylearn/citylearn.py`, `citylearn/internal/runtime.py` | [Run simulations](running_simulations.md) |
| Buildings | A building is a member of the community. It holds its loads, its data series and its devices, and it turns the actions that it receives into energy flows. | `citylearn/building.py` | [What you can simulate](https://www.citylearn.net/features.html) |
| Devices | Heat pumps, heaters, thermal storage, PV, batteries and flexible appliances. Each device computes its own energy and state. | `citylearn/energy_model.py` | [Heating, cooling and hot water](feature_heating_cooling.md), [batteries](feature_batteries.md) |
| Electric vehicles and chargers | A vehicle connects to a charger of a building according to its schedule, and its battery follows the trips. | `citylearn/electric_vehicle.py`, `citylearn/electric_vehicle_charger.py` | [Electric vehicles and chargers](feature_electric_vehicles.md) |
| Interfaces | The same simulation is seen as flat vectors or as entity tables. | `citylearn/internal/entity_interface.py` | [Flat and entity interfaces](interfaces_flat_entity.md), [observations](observations_reference.md), [actions](actions_reference.md) |
| Controllers and rewards | A controller reads observations and returns actions. A reward function turns observations into a reward. Both can be replaced by your own. | `citylearn/agents/`, `citylearn/reward_function.py` | [Baselines reference](baselines.md) |
| KPIs and exports | At the end of an episode the environment computes the KPI table and can export the time series. | `citylearn/internal/kpi.py`, `citylearn/exporter.py` | [KPIs reference](kpis_reference.md), [How to read the scorecard](scorecard.md) |

The environment delegates each optional feature to a service. A service does
nothing when its feature is off.

| Service | Feature | Guide |
|---|---|---|
| Topology | Members and assets that join or leave during an episode | [Members and equipment that change](feature_changing_members.md) |
| Robustness | Faults on observations, forecasts, commands and equipment | [Faults and missing data](feature_faults.md) |
| Community market | Local energy sharing and its settlement | [Energy sharing](feature_energy_sharing.md), [peer-to-peer market](community_market_modes.md) |
| Demand response | Requests to reduce or shift load | [Demand response](feature_demand_response.md) |
| Mobility | Electric vehicles whose arrivals, departures and driving come from another simulator during the run | [EV trips from a traffic simulator](mobility_modes.md#live-sumo-coupling), [mobility providers](mobility_provider.md) |
| Provenance | The origin of each kWh of electricity: own PV, the PV of a neighbour or the grid | [KPIs reference](kpis_reference.md) |
| Physics invariants | Optional checks of the energy balance at each step | [Validation and performance](validation.md#check-the-physics-of-your-own-run) |

### Main classes

`CityLearnEnv` owns the buildings and the electric vehicles. A `Building` owns
its devices and its chargers, and a `Charger` connects to one `ElectricVehicle`
at a time. A `Battery` is both an electric device and a storage device, and each
electric vehicle owns one. An `Agent` is a controller; the rule-based and the
learning controllers of the package extend it.

![UML class diagram of the main classes of CityLearn.](../assets/images/architecture-classes.svg)

## Process view

### One time step

`env.step(actions)` runs these stages in order. The numbers in the diagram are
the numbers of the stages.

![UML sequence diagram of one time step.](../assets/images/architecture-time-step.svg)

1. **Read the actions.** The environment converts the actions of the controller
   to one set for each building, rejects values that are not finite and clips
   the others to their limits.
2. **Apply faults to the commands.** When robustness is on, an action can be
   dropped, delayed, held at its last value or distorted, as the events of the
   scenario define.
3. **Apply the actions.** Each building passes its actions to its devices. The
   devices compute the energy that they charge, discharge, produce or consume in
   the step, within their physical limits.
4. **Update the community.** Each building updates its net electricity, then the
   environment updates the totals of the community, records where the limits of
   the electrical service were exceeded and settles the energy that the members
   shared.
5. **Settle demand response and check the physics.** Open requests are settled,
   and the optional invariant checks compare the energy balance of the step.
6. **Compute the reward** from the observations of the step.
7. **Advance the clock.** The environment moves to the next step, applies the
   changes of members and assets that start at that step, and connects the
   electric vehicles to their chargers.
8. **Return** the next observations, the reward, the end-of-episode flags and
   the information dictionary.

The observations that a controller receives describe the step that has ended.
[Flat and entity interfaces](interfaces_flat_entity.md#causal-observation-timing-flat-and-entity)
gives the exact timing of each observation.

### One run, from the schema to the KPIs

1. **Loading.** The schema names the dataset, the members and their equipment.
   The loader reads the data files, builds the buildings and their devices, and
   resolves the versioned settings. A dataset that is not on the machine is
   downloaded and kept in a cache.
2. **Episode.** At each step the controller receives observations and returns
   actions, and the environment stores the series of every building.
3. **Evaluation.** `env.evaluate_v2()` computes the KPI table from the stored
   series. It compares the controlled run with a baseline and with a
   business-as-usual run of the same scenario.
4. **Export.** The exporter writes the time series, the KPIs and a manifest that
   records how the run was made, so that two runs can be compared.

## Development view

The modules at the top level of the `citylearn` package are the public API; the
[Python API page](https://www.citylearn.net/python_api.html) lists them. The
modules under `citylearn/internal/` hold the services and helpers above. They
are private and can change between releases.

Two rules shape the design. A newer release reproduces the results of an older
one on the bundled datasets, and a change that would alter them is kept behind a
versioned setting. The core installation has few dependencies, and optional
features import their libraries only when they are used. The
[developer guide](developer_guide.md#development-rules) gives the rules in full.

## Physical view

CityLearn is a Python library. A simulation runs in one Python process on one
machine, and it needs no server and no database. The inputs are local files, or
a dataset that CityLearn downloads and keeps in a cache. The outputs are files
in a local folder. CityLearn UI is a separate application that runs in the
browser and reads those files.

## Next

[Validation and performance](validation.md): the simulation audits, the physics
checks and the measured results of each release.
