# EV mobility modes

Portuguese version: [pt/mobility_modes.md](pt/mobility_modes.md).

| Mode | Choose it when | Data flow |
|---|---|---|
| Standard charger CSV | You use a CityLearn dataset or want a benchmark with its existing arrivals and departures. | Charger CSV → CityLearn |
| Pre-generated SUMO trace | You want to compare charging policies over fixed routes and parking visits. | SUMO run → `citylearn convert_sumo_trace` → charger CSV with trip energy → CityLearn |
| Live SUMO coupling | Charging or discharging decisions can change a route, a parking duration, or a charger choice. | SUMO ⇄ mobility provider ⇄ CityLearn |

## Standard charger CSV

1. Point each charger's `charger_simulation` entry in the schema to its schedule file.
2. Create the environment with `CityLearnEnv("schema.json")` and run a policy through the normal reset and step methods.

The schedule supplies charger states, vehicle IDs, departure times and arrival SOC references. See the [charger schedule columns](dataset_reference.md#charger-simulation-columns).

## Pre-generated SUMO trace

SUMO records the trips once, and `citylearn convert_sumo_trace` converts the recorded stops and battery levels into charger schedules. Every policy then replays the same trips.

1. Prepare the SUMO scenario. Equip each participating EV with a battery device and an electric emission class. The reference run does not charge, so the initial charge of each EV must cover all its trips, also over a multi-day trace. The converter rejects a run in which the battery of an EV empties before its last arrival at a mapped stop, because SUMO then holds the battery at 0 Wh and understates the later trips. Set the charging power of every SUMO charging station to zero. Map each CityLearn charger to one SUMO parking area or charging station.
2. Run SUMO until the mapped stops have ended, and record the stop and battery outputs:

   ```console
   sumo -c scenario.sumocfg --precision 6 --stop-output stops.xml --stop-output.write-unfinished true --battery-output battery.xml --battery-output.precision 6
   ```

   `--stop-output.write-unfinished true` records the stops that are still open when SUMO ends. The converter rejects such a stop inside the schedule, because its departure time is unknown. `--precision 6` writes the stop and battery times to the millisecond, so the converter finds the battery samples for any SUMO step length.

3. Write the initial stored charge in Wh of each EV to `initial-charge.json`. Take each value from the EV's SUMO battery configuration, because the first battery output row can already include driving.

   ```json
   {"ev_1": 20000}
   ```

4. Convert the outputs. Repeat `--charger SUMO_STOP_ID CSV` for each charger. Set `--step-seconds` to the dataset's `seconds_per_time_step` and `--steps` to its number of rows. Add `--sumo-step-seconds` when the SUMO step length differs from 1 second.

   ```console
   citylearn convert_sumo_trace stops.xml battery.xml --initial-charge-wh initial-charge.json --charger depot charger_depot.csv --step-seconds 60 --steps 1440 --required-soc-departure 0.8
   ```

5. Point each charger's `charger_simulation` entry to its CSV. Define the EVs with their SUMO vehicle IDs, and match their battery capacity and initial SOC to the reference run. Then run `CityLearnEnv("schema.json")` with each policy.

Row zero of each schedule starts at SUMO time zero. A visit occupies the CityLearn intervals that lie entirely within its stop. The converter omits visits without such an interval, so a finer dataset step retains more of the parking time. Each mapped stop serves at most one EV per interval. The converter ignores waypoints and skipped on-demand stops, reads `.xml.gz` inputs and rejects any nonzero `energyCharged` reading of a participating EV, including charging while driving. It rejects vehicle IDs with surrounding spaces and IDs that pandas reads as missing values, such as `NA`. It warns about each `--charger` stop ID that matches no stop in the stop output. `--required-soc-departure` writes a departure target on every connected row. It takes one ratio for all EVs or a JSON file that maps each EV ID to a ratio or to `null` for no target. Without a target, the departure KPIs skip the session. The target-driven baselines `RBCBasicPolicy`, `RBCSmartPolicy`, `RBCCommunityPolicy` and `BusinessAsUsualAgent(ev_charge_target='requested')` also leave the EV uncharged. `--incoming-steps N` marks up to N rows before each arrival as incoming (state `2`) with the estimated arrival time and SOC. These rows start after the previous visit of the EV and after the previous session at the charger.

The first connected row of each visit holds the SUMO arrival SOC in `electric_vehicle_estimated_soc_arrival` and the trip energy in `electric_vehicle_trip_energy_kwh`. Every connected row holds the arrival SOC in `electric_vehicle_current_soc`. An episode that starts after dataset step zero, including one that starts during a visit, takes the first SOC of each EV from these columns. The trip energy is the stored charge at departure minus the stored charge at arrival in kWh, as defined in the [SUMO guide for external energy simulators](https://sumo.dlr.de/docs/Models/Electric.html#recording_fixed_trips_and_charging_stops). The departure reading is `actualBatteryCapacity` on the last SUMO step of the previous mapped stop. The first trip starts from the initial charge. The arrival reading is `actualBatteryCapacity` on the step in which the EV reaches the stop. Regenerated energy can make the trip energy negative. The battery in the reference run stores regenerated energy only up to its capacity, so start the reference run below full charge.

CityLearn applies the signed trip energy to each policy's simulated battery stock at arrival while holding the recorded mobility schedule fixed across policies. When a policy leaves an EV with less stored energy than the next recorded trip requires, arrival SOC clamps at `0.0` while `district_ev_energy_accounting_unserved_trip_energy_kwh` and `district_ev_energy_accounting_depleted_trips_count` quantify the unserved trip energy and depleted arrivals. Because an earlier dispatch decision can render a later target unreachable from its realized arrival SOC, report `ev_departure_audit_*_service_observed_ratio` across all departures alongside `ev_departure_audit_*_service_feasible_ratio` ([KPI reference](kpis_reference.md#electric-vehicles)).

## Live SUMO coupling

Live coupling pairs CityLearn with a running traffic simulator when charging or V2G dispatch decisions alter routing, parking duration, or station choice during the episode. In an external co-simulation loop, the coupling layer initializes SUMO at `reset()` to report the initial parked vehicles, and at each CityLearn `step()` it reads settled charging energy and battery SOC, advances SUMO over the interval, and updates the next arrivals and departures before observations are returned.

1. Assign each SUMO vehicle and charging station a stable mapping to a CityLearn EV and charger, delegating charging energy accounting to CityLearn while setting native SUMO station power to zero.
2. Synchronize whole control intervals between both simulators so each settled CityLearn step informs the next SUMO parking or routing decision.
3. Run each policy against its own SUMO episode whenever charging decisions alter traffic or station selection, using the [SUMO TraCI Python guide](https://sumo.dlr.de/docs/TraCI/Interfacing_TraCI_from_Python.html) to drive the running traffic simulation.
