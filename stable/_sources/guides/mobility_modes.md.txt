# EV trips from a traffic simulator

In a dataset, the charger files fix when each electric vehicle arrives, when
it leaves and how much charge it has. This page shows how to take those trips
from the [SUMO](https://sumo.dlr.de/) traffic simulator instead: you record
the trips once, convert them into charger files with
`citylearn convert_sumo_trace`, and every controller then replays the same
trips. You need SUMO and a SUMO scenario with electric vehicles; CityLearn
needs no extra.

## Choose how the trips reach CityLearn

| Way | Choose it when | Data flow |
|---|---|---|
| Charger files of a dataset | You use a public dataset, or compare with results that used its trips. | Charger CSV → CityLearn |
| Recorded SUMO trips | You want realistic routes and parking times, the same for every controller. | SUMO run → `citylearn convert_sumo_trace` → charger CSV → CityLearn |
| SUMO running beside CityLearn | A charging decision can change a route, a parking time or the choice of a charger. | SUMO ⇄ your code ⇄ CityLearn |

**Charger files of a dataset.** Each charger of the schema names its file
under `charger_simulation`. The file gives, for each time step, the state of
the charger, the EV that is connected, its departure time and the charge it
needs ([Charger simulation columns](dataset_reference.md#charger-simulation-columns)).
Nothing else is needed.

## Pre-generated SUMO trace

SUMO records the trips once, and the converter turns the recorded stops and
battery levels into one charger file for each charger. Every controller then
replays the same trips.

1. **Prepare the SUMO scenario.** Give each EV a battery device and an electric
   emission class. Set the charging power of every SUMO charging station to
   zero: the reference run must not charge, so the initial charge of each EV
   must cover all its trips, over several days if the trace has several. Map
   each CityLearn charger to one SUMO parking area or charging station.
2. **Run SUMO** until the mapped stops have ended, and record the stops and
   the battery levels:

   ```console
   sumo -c scenario.sumocfg --precision 6 --stop-output stops.xml --stop-output.write-unfinished true --battery-output battery.xml --battery-output.precision 6
   ```

   `--stop-output.write-unfinished true` also records the stops that are still
   open when SUMO ends; the converter rejects such a stop inside the schedule,
   because its departure time is unknown. `--precision 6` writes the times to
   the millisecond, so that the converter finds the battery readings for any
   SUMO step length.
3. **Write the initial charge** of each EV, in Wh, to `initial-charge.json`.
   Take each value from the battery configuration of the EV in SUMO, because
   the first battery reading can already include some driving:

   ```json
   {"ev_1": 20000}
   ```

4. **Convert the outputs.** Repeat `--charger SUMO_STOP_ID CSV` for each
   charger. Set `--step-seconds` to the `seconds_per_time_step` of the dataset
   and `--steps` to its number of rows. Add `--sumo-step-seconds` when the SUMO
   step is not 1 second.

   ```console
   citylearn convert_sumo_trace stops.xml battery.xml --initial-charge-wh initial-charge.json --charger depot charger_depot.csv --step-seconds 60 --steps 1440 --required-soc-departure 0.8
   ```

   The command prints nothing when it succeeds. It checks every input before
   it writes any file.
5. **Point the schema to the files.** Set the `charger_simulation` of each
   charger to its CSV. Define the EVs with their SUMO vehicle IDs, with the
   battery capacity and the initial state of charge of the reference run. Then
   run each controller on the schema, as
   [Run simulations](running_simulations.md) shows.

### What the converter writes

These two files are cut down to one EV, one charger and the battery readings
that the converter reads. `ev_1` parks at `depot` from 0 s to 7,200 s, drives,
and parks again from 18,000 s:

```xml
<stops>
<stopinfo id="ev_1" parkingArea="depot" started="0" ended="7200"/>
<stopinfo id="ev_1" parkingArea="depot" started="18000" ended="86400"/>
</stops>
```

```xml
<battery-export>
<timestep time="0"><vehicle id="ev_1" totalEnergyConsumed="0" totalEnergyRegenerated="0" actualBatteryCapacity="20000" energyCharged="0" maximumBatteryCapacity="40000"/></timestep>
<timestep time="7199"><vehicle id="ev_1" totalEnergyConsumed="0" totalEnergyRegenerated="0" actualBatteryCapacity="20000" energyCharged="0" maximumBatteryCapacity="40000"/></timestep>
<timestep time="18000"><vehicle id="ev_1" totalEnergyConsumed="6000" totalEnergyRegenerated="500" actualBatteryCapacity="14500" energyCharged="0" maximumBatteryCapacity="40000"/></timestep>
</battery-export>
```

With `{"ev_1": 20000}` as the initial charge, this command writes one day of
hourly rows:

```console
citylearn convert_sumo_trace stops.xml battery.xml --initial-charge-wh initial-charge.json --charger depot charger_depot.csv --step-seconds 3600 --steps 24 --required-soc-departure 0.8
```

The first rows of `charger_depot.csv` are:

```text
electric_vehicle_charger_state,electric_vehicle_id,electric_vehicle_departure_time,electric_vehicle_required_soc_departure,electric_vehicle_estimated_arrival_time,electric_vehicle_estimated_soc_arrival,electric_vehicle_current_soc,electric_vehicle_session_id,electric_vehicle_trip_energy_kwh
1,ev_1,2,0.8,,0.5,0.5,1,0
1,ev_1,1,0.8,,,0.5,1,
3,,,,,,,,
3,,,,,,,,
3,,,,,,,,
1,ev_1,19,0.8,,0.3625,0.3625,2,5.5
1,ev_1,18,0.8,,,0.3625,2,
```

State `1` means connected and `3` means no EV. The second visit starts at row
5, the first hour that lies entirely within the stop. The EV arrives with
14,500 Wh of its 40,000 Wh, a state of charge of 0.3625, after a trip of
5.5 kWh: the 20,000 Wh it left with minus the 14,500 Wh it arrived with. The
first visit has a trip energy of 0, because the EV starts there.

### How the converter reads the run

- Row zero of each file starts at SUMO time zero.
- A visit occupies the CityLearn time steps that lie entirely within its stop.
  A visit without such a time step is left out, so a shorter time step keeps
  more of the parking time. Each mapped stop serves at most one EV per time
  step.
- The trip energy is the stored charge when the EV left its previous mapped
  stop minus the stored charge when it arrives, as in the
  [SUMO guide for external energy simulators](https://sumo.dlr.de/docs/Models/Electric.html#recording_fixed_trips_and_charging_stops).
  The first trip starts from the initial charge. Regenerated energy can make it
  negative. The battery in the reference run stores regenerated energy only up
  to its capacity, so start that run below full charge.
- The first connected row of each visit holds the arrival state of charge in
  `electric_vehicle_estimated_soc_arrival` and the trip energy in
  `electric_vehicle_trip_energy_kwh`. Every connected row holds the arrival
  state of charge in `electric_vehicle_current_soc`, so an episode that starts
  during a visit takes the state of charge of the EV from there.
- `--required-soc-departure` writes a departure target on every connected
  row: one ratio for all EVs, or a JSON file that maps each EV ID to a ratio or
  to `null` for no target. Without a target, the departure KPIs skip the
  session, and the baselines that charge to the target (`RBCBasicPolicy`,
  `RBCSmartPolicy`, `RBCCommunityPolicy` and
  `BusinessAsUsualAgent(ev_charge_target='requested')`) leave the EV
  uncharged.
- `--incoming-steps N` marks up to N rows before each arrival as incoming
  (state `2`), with the estimated arrival time and state of charge. These rows
  start after the previous visit of the EV and after the previous session at
  the charger.
- The converter ignores waypoints and skipped on-demand stops, and reads
  `.xml.gz` files as well.
- It rejects a run in which an EV charges in SUMO, including while driving, or
  in which the battery of an EV is empty before its last arrival at a mapped
  stop: SUMO then holds the battery at 0 Wh, so the later trips would look
  shorter than they are. It also rejects vehicle IDs with spaces around them,
  and IDs that pandas reads as missing values, such as `NA`.
- It warns about each `--charger` stop ID that matches no stop in the stop
  output.

### When a controller leaves an EV short

Every controller replays the same trips, whatever it did. At each arrival,
CityLearn takes the trip energy from the battery that the controller left. When
that battery holds less than the trip needs, the EV arrives with a state of
charge of 0, and two KPIs count the shortfall:
`district_ev_energy_accounting_unserved_trip_energy_kwh` and
`district_ev_energy_accounting_depleted_trips_count`.

An early decision can make a later target impossible to reach from the
state of charge at arrival. So report
`ev_departure_audit_*_service_observed_ratio`, over all departures, next to
`ev_departure_audit_*_service_feasible_ratio`
([KPIs reference](kpis_reference.md#electric-vehicles)).

## Live SUMO coupling

CityLearn has no built-in live link to SUMO. When charging decisions change the
traffic, for example a route, a parking time or the choice of a station, you
write the loop that runs the two side by side. At `reset()`, start SUMO and
read the EVs that are parked. At each CityLearn `step()`, read the charging
energy and the state of charge of each EV, advance SUMO over the same interval
with its [TraCI Python interface](https://sumo.dlr.de/docs/TraCI/Interfacing_TraCI_from_Python.html),
and update the next arrivals and departures before the controller sees the next
observations.

1. Map each SUMO vehicle and charging station to one CityLearn EV and charger,
   and set the power of the SUMO stations to zero, so that only CityLearn
   counts the charging energy.
2. Advance both simulators by whole CityLearn time steps, so that each settled
   step informs the next SUMO decision.
3. Give each controller its own SUMO run, because its charging decisions
   change the traffic.

## See also

- [Electric vehicles and chargers](feature_electric_vehicles.md): how
  CityLearn simulates EVs and what a controller decides.
- [Charger simulation columns](dataset_reference.md#charger-simulation-columns):
  every column of a charger file.
- [Command line interface](https://www.citylearn.net/cli.html): every option
  of `citylearn convert_sumo_trace`.
