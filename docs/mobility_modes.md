# EV mobility modes

Portuguese version: [pt/mobility_modes.md](pt/mobility_modes.md).

| Mode | Choose it when | Data flow |
|---|---|---|
| Standard charger CSV | You use a CityLearn dataset or want a benchmark with its existing arrivals and departures. | Charger CSV → CityLearn |
| Pre-generated SUMO trace | You want to compare charging policies over fixed routes and parking visits. | SUMO run → `citylearn convert_sumo_trace` → charger CSV with trip energy → CityLearn |
| Live SUMO coupling | Charging or discharging decisions can change a route, a parking duration, or a charger choice. | SUMO ⇄ TraCI adapter (`MobilityProvider`) ⇄ CityLearn, once per control interval |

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

A mobility provider couples a running SUMO simulation to CityLearn. CityLearn calls the provider once per control interval. The provider reads the settled charging energy and SOC, advances SUMO and writes the next charger connections. Each policy therefore runs against its own traffic simulation, and its charging decisions can change later routes, parking durations or charger choices. CityLearn itself does not depend on SUMO or TraCI.

1. Mark each charger that SUMO controls with `"charger_simulation": {"source": "external"}` and each EV whose driving SOC SUMO reports with `"external": true`. Use the SUMO vehicle IDs as EV names and map each external charger to one SUMO parking area or charging station. Set the charging power of the mapped SUMO stations to zero, so that only CityLearn charges.
2. Implement a provider with `reset(env)` and `update(env, time_step)`. `reset` starts SUMO and writes the connections of time step 0. `update` reads the finished interval with `env.mobility.charger_energy_kwh()` and `env.mobility.vehicle_soc()`, advances SUMO to `time_step` and writes the new state with `env.mobility.connect()`, `incoming()`, `away()` and `set_vehicle_soc()`.
3. Assign the provider to `env.mobility_provider` and run each policy with the normal reset and step methods. Start a new SUMO run for every policy and episode.

```python
from citylearn.citylearn import CityLearnEnv


class SumoProvider:
    def reset(self, env):
        ...  # Start SUMO and connect the EVs that are parked at time step 0.

    def update(self, env, time_step):
        settled_kwh = env.mobility.charger_energy_kwh("charger_1_1")
        ...  # Pass settled_kwh or env.mobility.vehicle_soc("EV_1") to SUMO and advance SUMO to time_step.
        ...  # Write the new state with connect(), incoming(), away() or set_vehicle_soc().


env = CityLearnEnv("schema.json")
env.mobility_provider = SumoProvider()
observations, info = env.reset()
```

The observations that `step()` returns already include the connections written in `update`. A connection holds for whole control intervals, so use a dataset step that is a multiple of the SUMO step. A stop shorter than one interval can fall between two samples. The business-as-usual reference replays the observed connections and SOC changes, so it holds the realized mobility fixed. To measure how another policy changes routes or parking, run that policy in its own SUMO run. A vehicle whose charger schedule replays fixed trip energy follows that schedule, so the provider cannot connect it, announce it or set its SOC. Implement `comparison_identity()` on the provider, because `compare_manifests` pairs live runs only when both report the same mobility inputs. [External mobility providers](mobility_provider.md) specifies the callbacks and the write rules and gives a complete example with the [SUMO TraCI Python interface](https://sumo.dlr.de/docs/TraCI/Interfacing_TraCI_from_Python.html).
