# External mobility providers

This page explains how to connect an outside traffic simulator to CityLearn, so that the simulator decides when and where electric vehicles (EVs) park and charge. You need it when charging decisions should change where vehicles drive or park while the simulation runs. If the vehicle trips are already fixed, a charger schedule file is enough, and you do not need this page. You also need a traffic simulator such as Simulation of Urban MObility (SUMO), and the example at the end of the page uses the Python package `traci`. [EV trips from a traffic simulator](mobility_modes.md) compares this live coupling with charger schedules and pre-generated SUMO traces.

CityLearn settles each time step's charging and discharging energy. The provider can use the resulting energy and state of charge (SOC) to inform the next routing or parking decision.

## Configuration

By default, each charger reads its connections from a schedule file in `charger_simulation`. To hand chargers and vehicles to an external mobility provider:

- Keep the community in a static topology (`topology_mode="static"`, the default), because `topology_mode="dynamic"` rejects external chargers, external vehicles and a mobility provider.
- Set `"charger_simulation": {"source": "external"}` on each charger that the provider controls.
- Give each charger a unique ID and declare each vehicle by name in `electric_vehicles_def`.
- Set `"external": true` on vehicles whose SOC the provider tracks while driving (the default is `false`). CityLearn still applies charging and standby loss to these vehicles, and skips random driving SOC drift.
- Leave any vehicle whose charger schedule replays fixed trip energy (`electric_vehicle_trip_energy_kwh`) on its schedule file; the provider cannot connect it, announce it or set its SOC.

Implement `citylearn.mobility.MobilityProvider` and assign the integration object to `env.mobility_provider` before `env.reset()`. Passing `mobility_provider` to the `CityLearnEnv` constructor also calls the provider during the constructor's reset.

## Control step

| Callback | When it runs |
|---|---|
| `reset(env)` | After CityLearn resets buildings and EVs and before it associates chargers for step 0. |
| `update(env, time_step)` | After CityLearn settles the previous time step and before it associates chargers and builds observations for the new time step. |
| `finalize(env)` | Optional. Reads the final time step's settled energy and SOC after the terminal transition. |

The first two callbacks can write through `env.mobility`. The terminal callback has read access. `step_many()` follows the same lifecycle as individual steps.

## Charger state and feedback

| Method | Meaning |
|---|---|
| `connect(charger_id, ev_id, ...)` | Connects a vehicle to a charger. |
| `incoming(charger_id, ev_id, arrival_steps=..., soc_on_arrival=...)` | Reports an expected arrival, with `arrival_steps` in non-negative whole time steps and `soc_on_arrival` as a fraction between 0 and 1 (both default to `None`). If this EV was connected to the charger, its session ends. |
| `away(charger_id)` | Clears the charger. Use this before assigning its connected EV to a different charger. |
| `set_vehicle_soc(ev_id, soc)` | Sets a vehicle's SOC between charging sessions, as a fraction between 0 and 1. |
| `vehicle_soc(ev_id)` | Reads the battery SOC at the callback boundary as a fraction between 0 and 1. |
| `charger_energy_kwh(charger_id)` | Reads signed AC energy settled in the last finished time step, in kWh. Positive values are charging. |
| `charger_power_kw(charger_id)` | Reads the average AC power over the last finished CityLearn time step, in kW. |

Call `away()` on an external charger that already holds the vehicle before announcing it at a different charger. If a schedule file shows the vehicle connected, wait until that schedule releases it.

The provider owns each connection:

- After a reset, all connection states written by the provider are cleared.
- After the provider connects a vehicle to a charger, it stays connected until the provider disconnects it or connects a different vehicle.
- The "time until arrival" and "time until departure" counters count down to 0. Only the provider decides when the vehicle actually unplugs.
- At the end of the simulation, the provider does not write anything else. If a vehicle is still plugged in at the last step, the key performance indicators (KPIs) count it as leaving if its departure counter is 1 or less. This is true for every way of splitting episodes, with or without `ev_soc_carryover`.
- The `external_charger_ids`, `external_vehicle_ids` and `vehicle_ids` properties list all the known charger and vehicle IDs.

Each charging session works as follows:

- When a session starts, the provider can give the SOC on the vehicle's arrival as a fraction between 0 and 1 with `connect(..., soc=...)` (default `None`, which keeps the vehicle's current SOC).
- `departure_steps` sets the expected time until departure in non-negative whole time steps, and `required_soc` sets the target departure SOC as a fraction between 0 and 1 (both default to `None`).
- The vehicle's `Battery` sets the lowest and highest possible SOC.
- A `session_id` tells two sessions apart when the same vehicle uses the same charger two times in a row. If the provider does not give one, CityLearn generates a `session_id` automatically, unique to that episode.
- If the provider reconnects the same vehicle to the same charger with the previous time step's session ID, it counts as the same session continuing, not as a new one. This holds even if the current row was cleared first.
- Omitted step countdowns and omitted SOC forecasts or targets are stored as `-1` and `-1.0`.

The controller and the provider see the SOC as follows:

- When a vehicle is plugged in, the controller sees the usual charger information, and the entity interface shows the SOC of the vehicle.
- The provider can read a vehicle's SOC even when it is away.
- In `update`, `vehicle_soc()` gives the SOC after the charging and standby loss of the last time step.
- After the callback, CityLearn adds random driving drift only to vehicles that are not external and that the provider did not set in the callback.

## Evaluation

CityLearn compares each run with a business-as-usual reference. The reference replays the same connections as the run, so every vehicle arrives, parks and leaves at the same times. It also applies the provider's recorded SOC changes to its own charging history. The comparison therefore keeps the mobility fixed, and only the charging differs.

This comparison does not show whether a different charging policy would change routing or parking. Running a separate live SUMO episode with that policy can test this counterfactual.

Export comparison evidence records the provider class and the identifiers of the external chargers and vehicles. It records that the business-as-usual reference replays observed mobility. A provider can define `comparison_identity()`, which returns JSON data that identifies its mobility inputs, for example a hash of the SUMO configuration and the seed. The evidence records this value, and `compare_manifests` does not pair runs whose providers report different identities. Without it, `compare_manifests` lists `mobility_provider_identity` as missing evidence and reports the comparison as `unknown`.

## Sampling connections

The provider supplies one connection state for each CityLearn time step. Use a step that matches the building input data. CityLearn supports datasets at 15-second time steps. With fixed power, sampling an isolated parking stop at the start of each 15-second time step can shift its total energy by less than one time step of energy. At 11 kW, that is about 0.046 kWh for 15-second time steps and up to 11 kWh for hourly time steps. A stop can fall entirely between two samples.

Recorded mobility counts time steps that lie entirely within a parking stop. The live example samples the start of each time step. The two methods can give different charging times for the same stop.

## Optional TraCI example

Before you run the example:

1. Install SUMO.
2. Put its executable on `PATH` and install the Python package `traci`.
3. Configure CityLearn with an external charger named `charger_1_1`.
4. In `electric_vehicles_def`, declare `EV_1` with `"external": true`.
5. Give the SUMO scenario a parking area named `home` and a vehicle named `EV_1` with a battery device and a planned stop there.
6. Use the same battery capacity and initial SOC in both simulators.
7. Disable native SUMO charging at that stop.
8. Use a SUMO step that divides the CityLearn time step.

CityLearn models charging at `home`, and SUMO supplies the SOC while the vehicle is away. At each boundary between time steps, the provider:

1. Copies the settled CityLearn SOC to SUMO.
2. Advances SUMO to this boundary.
3. Reports the energy of the finished time step.

CityLearn has charged the vehicle until this boundary, so SUMO must reach it before a callback lets the vehicle leave. Called before `simulationStep`, the callback would release the vehicle one time step too early.

The provider reads the new SUMO SOC while the vehicle is away or when it first parks. See the [SUMO battery device parameters](https://eclipse.dev/sumo/docs/Models/Electric.html#traci).

A study can replace `report` with a callback that uses those settled values to update a SUMO vehicle's routing or parking plan.

A trip during the final time step can change SUMO's SOC after the last CityLearn observation. To compare the final SOC of both simulators, use a time step in which the vehicle stays parked.

```python
import traci

from citylearn.citylearn import CityLearnEnv


class SumoParking:
    def __init__(self, sumocfg, on_settled):
        self.sumocfg = sumocfg
        self.on_settled = on_settled
        self.connection = None

    def reset(self, env):
        self.close()
        traci.start(["sumo", "-c", self.sumocfg], label="citylearn")
        self.connection = traci.getConnection("citylearn")
        self.start_s = self.connection.simulation.getTime()
        self.parked = False
        self._publish(env)

    def update(self, env, time_step):
        self._settle_and_advance(env, time_step)
        self._publish(env)

    def finalize(self, env):
        self._settle_and_advance(env, env.time_step)

    def _settle_and_advance(self, env, time_step):
        vehicle = self.connection.vehicle
        soc = env.mobility.vehicle_soc("EV_1")
        if "EV_1" in vehicle.getIDList():
            capacity_wh = float(vehicle.getParameter("EV_1", "device.battery.capacity"))
            vehicle.setParameter("EV_1", "device.battery.chargeLevel", str(soc * capacity_wh))

        self.connection.simulationStep(self.start_s + time_step * env.seconds_per_time_step)
        self.on_settled(self.connection, soc, env.mobility.charger_energy_kwh("charger_1_1"))

    def _publish(self, env):
        vehicle = self.connection.vehicle
        parked = "EV_1" in self.connection.parkingarea.getVehicleIDs("home")
        soc = None
        if (not self.parked or not parked) and "EV_1" in vehicle.getIDList():
            capacity_wh = float(vehicle.getParameter("EV_1", "device.battery.capacity"))
            charge_wh = float(vehicle.getParameter("EV_1", "device.battery.chargeLevel"))
            soc = charge_wh / capacity_wh

        if parked:
            env.mobility.connect("charger_1_1", "EV_1", soc=soc)
        else:
            env.mobility.away("charger_1_1")
            if soc is not None:
                env.mobility.set_vehicle_soc("EV_1", soc)
        self.parked = parked

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None


def report(connection, soc, ac_kwh):
    print(connection.simulation.getTime(), soc, ac_kwh)


env = CityLearnEnv("schema.json", central_agent=True, interface="flat")
provider = SumoParking("scenario.sumocfg", report)
env.mobility_provider = provider
try:
    env.reset()
    actions = [[float(name == "electric_vehicle_storage_charger_1_1") for name in env.action_names[0]]]
    while not env.terminated:
        env.step(actions)
finally:
    env.close()
    provider.close()
```

## See also

- [Electric vehicles and chargers](feature_electric_vehicles.md): how CityLearn models EVs and chargers.
- [EV trips from a traffic simulator](mobility_modes.md): compares charger schedules, pre-generated SUMO traces and live coupling.
- [Schema reference](schema_reference.md): every schema option, with its unit and default.
