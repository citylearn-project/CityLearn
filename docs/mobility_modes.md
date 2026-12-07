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

1. Run SUMO once with battery devices on the EVs and zero charging power at the recorded stations, saving the stop and battery outputs as described in the [SUMO electric model guide](https://sumo.dlr.de/docs/Models/Electric.html).
2. Map EV and charger IDs to the CityLearn schema, translate each visit into connected rows on the CityLearn time grid, and record the net trip energy in `electric_vehicle_trip_energy_kwh` on the first connected row of each session as departure battery charge minus arrival battery charge in `kWh` (starting the first trip at dataset step zero from the configured initial charge).
3. Record the reference arrival SOC in the standard SOC fields so independent mid-year episodes start each vehicle's first visit from a neutral reference, then point `charger_simulation` to the resulting CSV and run `CityLearnEnv("schema.json")` across policies.

CityLearn applies the signed trip energy to each policy's simulated battery stock at arrival while holding the recorded mobility schedule fixed across policies. When a policy leaves an EV with less stored energy than the next recorded trip requires, arrival SOC clamps at `0.0` while `district_ev_energy_accounting_unserved_trip_energy_kwh` and `district_ev_energy_accounting_depleted_trips_count` quantify the unserved trip energy and depleted arrivals. Because an earlier dispatch decision can render a later target unreachable from its realized arrival SOC, report `ev_departure_audit_*_service_observed_ratio` across all departures alongside `ev_departure_audit_*_service_feasible_ratio` ([KPI reference](kpis_reference.md#electric-vehicles)).

## Live SUMO coupling

Live coupling pairs CityLearn with a running traffic simulator when charging or V2G dispatch decisions alter routing, parking duration, or station choice during the episode. In an external co-simulation loop, the coupling layer initializes SUMO at `reset()` to report the initial parked vehicles, and at each CityLearn `step()` it reads settled charging energy and battery SOC, advances SUMO over the interval, and updates the next arrivals and departures before observations are returned.

1. Assign each SUMO vehicle and charging station a stable mapping to a CityLearn EV and charger, delegating charging energy accounting to CityLearn while setting native SUMO station power to zero.
2. Synchronize whole control intervals between both simulators so each settled CityLearn step informs the next SUMO parking or routing decision.
3. Run each policy against its own SUMO episode whenever charging decisions alter traffic or station selection, using the [SUMO TraCI Python guide](https://sumo.dlr.de/docs/TraCI/Interfacing_TraCI_from_Python.html) to drive the running traffic simulation.
