# EV mobility modes

Portuguese version: [pt/mobility_modes.md](pt/mobility_modes.md).

| Mode | Choose it when | Data flow |
|---|---|---|
| Standard charger CSV | You use a CityLearn dataset or want a benchmark with its existing arrivals and departures. | Charger CSV → CityLearn |
| Pre-generated SUMO trace | You want to compare charging policies over fixed routes and parking visits. | SUMO run → charger CSV with trip energy → CityLearn |
| Live SUMO coupling | Charging or discharging decisions can change a route, a parking duration, or a charger choice. | SUMO ⇄ mobility provider ⇄ CityLearn |

## Standard charger CSV

1. Point each charger's `charger_simulation` entry in the schema to its schedule file.
2. Create the environment with `CityLearnEnv("schema.json")` and run a policy through the normal reset and step methods.

The schedule supplies charger states, vehicle IDs, departure times and arrival SOC references. See the [charger schedule columns](dataset_reference.md#charger-simulation-columns).

## Pre-generated SUMO trace

1. Run SUMO once with battery devices on the EVs and zero charging power at the recorded stations. Save the stop and battery outputs. The [SUMO electric model guide](https://sumo.dlr.de/docs/Models/Electric.html) describes the recording.
2. Map EV and charger IDs to the CityLearn schema. Translate each visit into connected rows on the CityLearn time grid. On the first row of each session, enter the net trip energy in `electric_vehicle_trip_energy_kwh`. Calculate it in kWh as departure battery charge minus arrival battery charge. The first trip starts from the configured initial charge.
3. Put the recorded arrival SOC in the regular SOC reference fields to support independent training windows. Set `charger_simulation` to the resulting CSV and run `CityLearnEnv("schema.json")` with each policy.

CityLearn applies the signed trip energy to the policy's battery stock at arrival. The recorded mobility stays fixed across policies. Report the share of all departures that meet their SOC target alongside any ratio restricted to departures feasible from their arrival SOC. An earlier decision can leave a subsequent target infeasible.

## Live SUMO coupling

Live coupling requires the separate mobility provider interface. At reset, the provider starts SUMO and reports the initial parked vehicles. At each CityLearn step, the provider reads the settled charging energy and battery SOC, advances SUMO, and reports the next arrivals and departures before CityLearn returns observations.

1. Give each SUMO vehicle and station a stable mapping to a CityLearn EV or charger. Assign charging energy to CityLearn and set native SUMO charging power to zero for those stations.
2. Synchronize the control interval. Use the result of a settled CityLearn interval to inform the next SUMO parking or routing decision.
3. Run each policy with its own SUMO episode when its charging decisions affect mobility.

The [SUMO TraCI Python guide](https://sumo.dlr.de/docs/TraCI/Interfacing_TraCI_from_Python.html) describes controlling a running simulation.
