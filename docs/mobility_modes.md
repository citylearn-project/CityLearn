# EV trips from a traffic simulator

In a dataset, the charger files fix when each electric vehicle (EV) arrives,
when it leaves and how much charge it has. This page shows how to take those
trips from the traffic simulator [SUMO](https://eclipse.dev/sumo/) (Simulation
of Urban MObility). You can record the trips once and replay them, or run SUMO
beside CityLearn. An example at the end runs both on a small scenario.

## Choose how the trips reach CityLearn

![Three ways to give CityLearn the trips of electric vehicles: the charger files of a dataset, SUMO trips that are recorded and converted into charger files, and SUMO running beside CityLearn through a mobility provider.](../assets/images/mobility-modes-architecture.svg)

| Way | Use it for | Choose another way when | You need |
|---|---|---|---|
| [Charger files of a dataset](#charger-files-of-a-dataset) | Comparing controllers on a public dataset, or with published results. | The routes or the energy of the trips matter. | CityLearn |
| [Recorded SUMO trips](#pre-generated-sumo-trace) | Comparing controllers on realistic routes and parking times. | A charging decision should change a trip. | SUMO, to record the trips |
| [SUMO beside CityLearn](#live-sumo-coupling) | Questions in which charging changes the traffic, such as when a vehicle leaves, which route it takes or which charger it uses. | Every controller must face the same trips. | SUMO and the `sumo` extra |

With the first two ways, every controller faces the same trips. A difference
between two runs then comes from the controllers alone. With the third way,
each controller has its own traffic, so a difference also contains the changed
trips.

## Install SUMO

The first way needs no SUMO. For the other two, install SUMO. The examples of
this page are tested with SUMO 1.29.0.

| System | Installation |
|---|---|
| Linux (x86-64 or 64-bit ARM, glibc 2.28 or newer) | `python -m pip install eclipse-sumo` |
| Windows (64-bit) | `python -m pip install eclipse-sumo`, or the installer from the [SUMO downloads](https://eclipse.dev/sumo/docs/Downloads.html) |
| macOS (Apple silicon) | The package file from the [SUMO downloads](https://eclipse.dev/sumo/docs/Downloads.html), and the two settings below |

On Linux, `ldd --version` prints the version of glibc, the C library of the
system. The `sumo` program also needs a few system libraries that a server or a
container often lacks. On Debian and Ubuntu, this command installs them:

```console
sudo apt-get install libgl1 libx11-6 libxext6 libxrender1 libatomic1 libexpat1
```

The macOS package leaves two settings to you. Add these lines to `~/.zshrc` and
open a new terminal:

```console
export SUMO_HOME="/Library/Frameworks/EclipseSUMO.framework/Versions/Current/EclipseSUMO/share/sumo"
export PATH="/Library/Frameworks/EclipseSUMO.framework/Versions/Current/EclipseSUMO/bin:$PATH"
```

For any other system, follow the
[SUMO installation page](https://eclipse.dev/sumo/docs/Installing/index.html).
`sumo --version` prints the installed version. The live coupling also needs the
Python package `traci`, which the `sumo` extra installs:

```console
python -m pip install "citylearn[sumo]"
```

The extra leaves out the simulator itself. `sumolib`, which comes with `traci`,
looks for the `sumo` program in the folder that the environment variable
`SUMO_HOME` names, then in the `eclipse-sumo` package, and then on `PATH`. When
`SUMO_HOME` names an older SUMO, the example below runs that one.

## Charger files of a dataset

Each charger of the schema names its file under `charger_simulation`. The file
gives, for each time step, the state of the charger, the EV that is connected,
its departure time and the charge it needs
([Charger simulation columns](dataset_reference.md#charger-simulation-columns)).

This example runs one week of a public dataset and prints how long each charger
had an EV and how much electricity it used:

```python
from citylearn.agents.baseline import BusinessAsUsualAgent
from citylearn.citylearn import CityLearnEnv

env = CityLearnEnv(
    "citylearn_challenge_2022_phase_all_plus_evs",
    central_agent=True,
    interface="flat",
    episode_time_steps=168,
)
BusinessAsUsualAgent(env).learn(episodes=1)

for building in env.buildings:
    for charger in building.electric_vehicle_chargers or []:
        connected = charger.charger_simulation.electric_vehicle_charger_state[: env.time_step] == 1
        energy_kwh = sum(charger.electricity_consumption[: env.time_step])
        print(charger.charger_id, f"{connected.sum()} h", f"{energy_kwh:.1f} kWh")

env.close()
```

Two points to know:

- **The arrival charge can be fixed.** When the file gives a state of charge
  (SOC) on arrival, every EV arrives with it, whatever the controller charged
  before ([Arrival SOC](dataset_reference.md#arrival-soc)).
- **The times are whole time steps.** A file with hourly rows cannot hold a stop
  of 20 minutes.

## Pre-generated SUMO trace

SUMO records the trips once, and the converter turns the recorded stops and
battery levels into one charger file for each charger. Every controller then
replays the same trips.

1. **Prepare the SUMO scenario.** Give each EV a battery device and an electric
   [emission class](https://eclipse.dev/sumo/docs/Models/Emissions.html), which
   is the model of its energy use. Set the charging power of every SUMO charging
   station to zero: the reference run must not charge, so the initial charge of
   each EV must cover all its trips, over several days if the trace has several.
   Map each CityLearn charger to one SUMO parking area or charging station.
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
   it writes any file. [What the converter writes](#what-the-converter-writes)
   shows the same conversion from Python.
5. **Point the schema to the files.** Set the `charger_simulation` of each
   charger to its CSV. Define the EVs with their SUMO vehicle IDs, with the
   battery capacity and the initial state of charge of the reference run. Then
   run each controller on the schema, as
   [Run simulations](running_simulations.md) shows.

### What the converter writes

These two files, `stops.xml` and `battery.xml`, are cut down to one EV, one
charger and the battery readings that the converter reads. `ev_1` parks at
`depot` from 0 s to 7,200 s, drives, and parks again from 18,000 s:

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

The same conversion from Python, followed by a run that replays the file at
`charger_1_1` of a public dataset:

```python
from pathlib import Path

from citylearn.agents.baseline import BusinessAsUsualAgent
from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet
from citylearn.mobility.sumo_trace import convert

convert(
    "stops.xml",
    "battery.xml",
    {"depot": "charger_depot.csv"},
    initial_charge_wh={"ev_1": 20000},
    step_seconds=3600,
    steps=24,
    required_soc_departure=0.8,
)

schema = DataSet().get_schema("citylearn_challenge_2022_phase_all_plus_evs")
charger = schema["buildings"]["Building_1"]["chargers"]["charger_1_1"]
charger["charger_simulation"] = str(Path("charger_depot.csv").resolve())
schema["electric_vehicles_def"]["ev_1"] = {
    "battery": {
        "type": "citylearn.energy_model.Battery",
        # The capacity and the initial charge of the SUMO run.
        "attributes": {"capacity": 40, "nominal_power": 50, "initial_soc": 0.5},
    }
}

env = CityLearnEnv(schema, central_agent=True, interface="flat", simulation_end_time_step=23)
BusinessAsUsualAgent(env).learn(episodes=1)
kpis = env.evaluate_v2()
env.close()

names = ["district_ev_total_charge_kwh", "district_ev_energy_accounting_unserved_trip_energy_kwh"]
rows = kpis[kpis["cost_function"].isin(names) & (kpis["name"] == "District")]
print(rows[["cost_function", "value"]].to_string(index=False))
```

### How the converter reads the run

- Row zero of each file starts at SUMO time zero.
- A visit occupies the CityLearn time steps that lie entirely within its stop.
  A visit without such a time step is left out, so a shorter time step keeps
  more of the parking time. Each mapped stop serves at most one EV per time
  step.
- The trip energy is the stored charge when the EV left its previous mapped
  stop minus the stored charge when it arrives, as in the
  [SUMO guide for external energy simulators](https://eclipse.dev/sumo/docs/Models/Electric.html#recording_fixed_trips_and_charging_stops).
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
  to `null` for no target. Without a target, the key performance indicators
  (KPIs) of departures skip the session, and the baselines that charge to the
  target (`RBCBasicPolicy`, `RBCSmartPolicy`, `RBCCommunityPolicy` and
  `BusinessAsUsualAgent(ev_charge_target='requested')`) leave the EV
  uncharged.
- `--incoming-steps N` marks up to N rows before each arrival as incoming
  (state `2`), with the estimated arrival time and state of charge. The default
  is 0. These rows start after the previous visit of the EV and after the
  previous session at the charger.
- The converter ignores waypoints and skipped on-demand stops, and reads
  `.xml.gz` files as well.
- It rejects a run in which an EV charges in SUMO, including while driving, or
  in which the battery of an EV is empty before its last arrival at a mapped
  stop: SUMO then holds the battery at 0 Wh, so the later trips would look
  shorter than they are. It also rejects vehicle IDs with spaces around them,
  and IDs that pandas reads as missing values, such as `NA`.
- It warns about each `--charger` stop ID that matches no stop in the stop
  output.

### Common mistakes with recorded trips

- **A charging station of SUMO has power.** SUMO then charges the EV as well,
  and the converter rejects the run. Set the power of every station to zero, or
  use parking areas.
- **An EV runs empty in the reference run.** SUMO holds the battery at 0 Wh, so
  the converter rejects the run. Start with enough charge for all the trips.
- **The first visit starts one row late.** SUMO inserts a vehicle in its first
  step, so a stop at the start of the run can begin after time zero. The first
  row then does not lie entirely within the stop and stays empty.
- **Short stops disappear.** A visit without a whole time step is left out. At
  hourly steps, that can be a stop of almost two hours. Compare the number of
  sessions in the charger files with the stops of SUMO.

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

A [`MobilityProvider`](mobility_provider.md) is an object of yours that
CityLearn calls at every time step. On reset, it starts SUMO and reports the
parked EVs. After each time step, it reads the state of charge (SOC), advances
SUMO and reports the connections for the next time step. It controls SUMO through
[TraCI](https://eclipse.dev/sumo/docs/TraCI/Interfacing_TraCI_from_Python.html)
(Traffic Control Interface), the interface of SUMO for other programs.
[External mobility providers](mobility_provider.md) lists every method, when
each call is allowed and how the EV looks in the observations.

1. **Prepare the SUMO scenario.** Give each EV a
   [battery device](https://eclipse.dev/sumo/docs/Models/Electric.html) and an
   electric emission class. Let it stop at parking areas without a charging
   station, so that only CityLearn charges it. This EV stands at `home`, drives
   and stands at `work`:

   ```xml
   <routes>
       <vType id="car" vClass="passenger" emissionClass="Energy/unknown" sigma="0">
           <param key="has.battery.device" value="true"/>
           <param key="device.battery.capacity" value="65000"/>
           <param key="device.battery.chargeLevel" value="39000"/>
           <param key="constantPowerIntake" value="0"/>
       </vType>
       <vehicle id="Electric_Vehicle_1" type="car" depart="0" departPos="stop">
           <route edges="road"/>
           <stop parkingArea="home" until="150"/>
           <stop parkingArea="work" until="600"/>
       </vehicle>
   </routes>
   ```

   `until` is the latest departure, in seconds. The example
   [below](#run-both-on-a-small-scenario) contains the road, the two parking
   areas and the configuration that belong to this EV.
2. **Prepare the schema.** Set `"charger_simulation": {"source": "external"}`
   on each charger that the provider controls, and `"external": true` on each EV
   in `electric_vehicles_def`. Name the EVs as in SUMO, and give them the same
   battery capacity and initial SOC.
3. **Write the provider.** This one connects one EV at two chargers. The EV
   leaves home as soon as its battery holds enough, so the controller decides
   when the trip starts. The code runs on two buildings of a public dataset and
   reads the SUMO scenario from `scenario.sumocfg`. To try it, install
   `"citylearn[sumo,parquet]"`, save
   [`sumo_mobility.py`](https://github.com/citylearn-project/CityLearn/blob/master/examples/sumo_mobility.py)
   and write its scenario to the same folder:

   ```console
   python -c "import sumo_mobility; sumo_mobility.write_scenario('.')"
   ```

```python
from sumolib import checkBinary
import traci

from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet

EV = "Electric_Vehicle_1"
CAPACITY_WH = 65000
# SUMO parking area: the building and the charger that stand there in CityLearn.
CHARGERS = {"home": ("Building_1", "charger_1_1"), "work": ("Building_4", "charger_4_1")}


class SumoParking:
    """Connect the vehicle where SUMO parks it, and let it leave home when it is charged."""

    def __init__(self, sumocfg, leave_soc):
        self.sumocfg = sumocfg
        self.leave_soc = leave_soc
        self.sumo = None

    def reset(self, env):
        self.close()
        # A label of its own, so that several environments can each run their SUMO.
        label = f"citylearn-{id(self)}"
        traci.start([checkBinary("sumo"), "-c", str(self.sumocfg)], label=label)
        self.sumo = traci.getConnection(label)
        # SUMO inserts the vehicle in its first step and parks it in the second.
        self.start_s = self.sumo.simulation.getTime() + 2 * self.sumo.simulation.getDeltaT()
        self.sumo.simulationStep(self.start_s)
        self.area = None
        self._publish(env)

    def update(self, env, time_step):
        self._advance(env, time_step)
        self._publish(env)

    def finalize(self, env):
        self._advance(env, env.time_step)
        self.driving_wh = self._battery("totalEnergyConsumed") - self._battery("totalEnergyRegenerated")

    def _advance(self, env, time_step):
        """Send the settled state of charge to SUMO and run SUMO to the start of the new time step."""
        soc = env.mobility.vehicle_soc(EV)
        self.sumo.vehicle.setParameter(EV, "device.battery.chargeLevel", str(soc * CAPACITY_WH))
        self.sumo.simulationStep(self.start_s + time_step * env.seconds_per_time_step)
        # SUMO has now reached the time at which the battery holds this charge, so the vehicle can leave.
        if soc >= self.leave_soc and EV in self.sumo.parkingarea.getVehicleIDs("home"):
            self.sumo.vehicle.resume(EV)

    def _publish(self, env):
        """Tell CityLearn where the vehicle is now, with the charge that SUMO gives after driving."""
        area = next((area for area in CHARGERS if EV in self.sumo.parkingarea.getVehicleIDs(area)), None)
        if area != self.area and self.area is not None:
            env.mobility.away(CHARGERS[self.area][1])
        if area is None:
            env.mobility.set_vehicle_soc(EV, self._battery("chargeLevel") / CAPACITY_WH)
        elif area != self.area:
            env.mobility.connect(CHARGERS[area][1], EV, soc=self._battery("chargeLevel") / CAPACITY_WH)
        self.area = area

    def _battery(self, name):
        return float(self.sumo.vehicle.getParameter(EV, f"device.battery.{name}"))

    def close(self):
        if self.sumo is not None:
            self.sumo.close()
            self.sumo = None


schema = DataSet().get_schema("citylearn_three_phase_electrical_service_demo_15s_parquet")
schema["buildings"] = {building: schema["buildings"][building] for building, _ in CHARGERS.values()}
for building, charger in CHARGERS.values():
    schema["buildings"][building]["chargers"][charger]["charger_simulation"] = {"source": "external"}
schema["electric_vehicles_def"] = {
    EV: {
        "external": True,
        "battery": {
            "type": "citylearn.energy_model.Battery",
            # The capacity and the initial charge of the SUMO scenario.
            "attributes": {"capacity": 65, "nominal_power": 50, "initial_soc": 0.6},
        },
    }
}

env = CityLearnEnv(schema, central_agent=True, interface="flat", simulation_end_time_step=21)
env.mobility_provider = provider = SumoParking("scenario.sumocfg", leave_soc=0.6025)
try:
    env.reset()
    actions = [[float(name.startswith("electric_vehicle_storage")) for name in env.action_names[0]]]
    while not env.terminated:
        env.step(actions)
    chargers = [building.electric_vehicle_chargers[0] for building in env.buildings]
    charged_wh = 1000 * sum(sum(charger.electricity_consumption[: env.time_step]) for charger in chargers)
    print(f"The chargers used {charged_wh:.1f} Wh, and the EV used {provider.driving_wh:.1f} Wh for driving.")
finally:
    env.close()
    provider.close()
```

With the scenario of the example, it prints:

```text
The chargers used 1283.3 Wh, and the EV used 77.4 Wh for driving.
```

TraCI may print `Retrying in 1 seconds` or `Could not connect to TraCI server`
before this line. It then waits for SUMO to start.

The order inside a time step matters. CityLearn first settles the time step. The
provider then writes the new SOC to SUMO and runs SUMO through the same time
step. Only then does it let the EV leave, because CityLearn has charged the EV
until this moment. When the EV drives or arrives, the provider reads the SOC
back, because SUMO simulated the driving.

### Common mistakes with the live coupling

- **Both simulators charge.** Use parking areas without a charging station, or
  set the power of the charging stations to zero. If the EVs stop at a charging
  station itself (`<stop chargingStation="...">`), read the parked EVs with
  `chargingstation` in place of `parkingarea`.
- **The SUMO step does not divide the CityLearn step.** With steps of 10 s in
  SUMO and 15 s in CityLearn, SUMO runs ahead of CityLearn. Choose a SUMO step
  that divides `seconds_per_time_step`, such as 1 s.
- **The planned stop ends too early.** SUMO ends a stop at its `until` time,
  even when the EV still charges. Set it to the latest departure that you accept.
- **The EV disappears.** SUMO removes a vehicle at the end of its route, and
  TraCI then raises an error for its name. End the route with a stop that lasts
  longer than the episode.
- **The energy at the charger is used as the energy in the battery.**
  `env.mobility.charger_energy_kwh()` is the energy on the alternating current
  (AC) side of the charger, before the losses. Set the battery of SUMO from
  `env.mobility.vehicle_soc()`, and keep the AC energy for reports about the
  station.
- **A short trip is lost.** The provider looks at SUMO once per time step. An EV
  that leaves a parking area and returns to it between two looks seems to have
  parked all the time. CityLearn keeps charging it, and its SOC then replaces the
  one of SUMO, so the energy of that trip disappears. Choose a time step that is
  shorter than the shortest round trip.
- **The time step is long.** The provider reports one state for a whole time
  step, so the charging time of a stop can be wrong by up to one step
  ([Sampling connections](mobility_provider.md#sampling-connections)).
- **Two controllers share one SUMO run.** The charging of the first changes the
  traffic of the second. Start SUMO again in `reset`, with the same seed.
- **The business-as-usual reference is read as a new traffic run.** It replays
  the connections of the controlled run
  ([Evaluation](mobility_provider.md#evaluation)). To see how another policy
  changes the traffic, run SUMO with that policy.

## Run both on a small scenario

[`examples/sumo_mobility.py`](https://github.com/citylearn-project/CityLearn/blob/master/examples/sumo_mobility.py)
writes a complete SUMO scenario to a temporary folder. It records the trips and
replays them, and then runs SUMO beside CityLearn. It needs SUMO and two extras,
because its 15-second dataset is stored as Parquet files:

```console
python -m pip install "citylearn[sumo,parquet]"
python sumo_mobility.py
```

In a clone of the repository, run `python examples/sumo_mobility.py` instead.

One EV with a 65 kWh battery stands at home, drives 890 m to work and stands
there. Each place has a charger of 11 kW without losses. SUMO runs at 1-second
steps, and CityLearn runs 21 control steps of 15 seconds. Two controllers
charge with all or half of the power. With SUMO 1.29.0, the example prints:

```text
Recorded trips
             leaves home, s    charged, Wh    driving, Wh    battery, Wh      error, Wh
full power              150          687.5           77.4        39610.1            0.0
half power              150          343.8           77.4        39266.3            0.0

SUMO beside CityLearn
             leaves home, s    charged, Wh    driving, Wh    battery, Wh      error, Wh
full power               60          733.3           77.4        39655.9            0.0
half power              120          366.7           77.4        39289.2            0.0
```

TraCI may print `Retrying in 1 seconds` inside the second table while it waits
for SUMO to start.

- **Recorded trips:** the EV leaves home at 150 s with both controllers.
- **SUMO beside CityLearn:** the EV leaves when its SOC reaches 0.6025. With the
  full power it leaves after 60 s, and with half the power after 120 s.
- **The error column** checks the energy. It is the difference between the
  battery at the end and the initial 39,000 Wh plus the charging in CityLearn
  minus the driving that SUMO reports.

The two ways count the parking time differently, as
[Sampling connections](mobility_provider.md#sampling-connections) explains.

## See also

- [External mobility providers](mobility_provider.md): every method of the live
  coupling and the rules for each.
- [Electric vehicles and chargers](feature_electric_vehicles.md): how
  CityLearn simulates EVs and what a controller decides.
- [Charger simulation columns](dataset_reference.md#charger-simulation-columns):
  every column of a charger file.
- [Command line interface](https://www.citylearn.net/cli.html): every option
  of `citylearn convert_sumo_trace`.
