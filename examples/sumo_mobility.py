"""Take the trips of an electric vehicle from SUMO: recorded once, or live beside CityLearn.

A car stands at home, drives 890 m to work and stands there. It charges with full or half power at both places. In
the recorded trips it leaves home at 150 s with every controller. In the live run it leaves as soon as it is charged.

Needs SUMO (tested with 1.29.0) and ``python -m pip install "citylearn[sumo,parquet]"``.
"""

from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from sumolib import checkBinary
import traci

from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet
from citylearn.mobility.sumo_trace import convert

DATASET = "citylearn_three_phase_electrical_service_demo_15s_parquet"
STEP_SECONDS = 15
STEPS = 21
EV = "Electric_Vehicle_1"
CAPACITY_WH = 65000
START_WH = 39000
# In the live run, the vehicle leaves home at this state of charge, and at 150 s at the latest.
LEAVE_SOC = 0.6025
# SUMO parking area: the building and the charger that stand there in CityLearn.
CHARGERS = {"home": ("Building_1", "charger_1_1"), "work": ("Building_4", "charger_4_1")}
POLICIES = {"full power": 1.0, "half power": 0.5}

SCENARIO = {
    "town.nod.xml": """<nodes>
    <node id="west" x="0" y="0"/>
    <node id="east" x="1000" y="0"/>
</nodes>""",
    "town.edg.xml": """<edges>
    <edge id="road" from="west" to="east" numLanes="1" speed="13.89"/>
</edges>""",
    # Parking areas, and no SUMO charging station: only CityLearn charges the vehicle.
    "parking.add.xml": """<additional>
    <parkingArea id="home" lane="road_0" startPos="10" endPos="30" roadsideCapacity="1"/>
    <parkingArea id="work" lane="road_0" startPos="900" endPos="920" roadsideCapacity="1"/>
</additional>""",
    "trips.rou.xml": f"""<routes>
    <vType id="car" vClass="passenger" emissionClass="Energy/unknown" sigma="0">
        <param key="has.battery.device" value="true"/>
        <param key="device.battery.capacity" value="{CAPACITY_WH}"/>
        <param key="device.battery.chargeLevel" value="{START_WH}"/>
        <param key="constantPowerIntake" value="0"/>
    </vType>
    <vehicle id="{EV}" type="car" depart="0" departPos="stop">
        <route edges="road"/>
        <stop parkingArea="home" until="150"/>
        <stop parkingArea="work" until="600"/>
    </vehicle>
</routes>""",
    "scenario.sumocfg": """<configuration>
    <input>
        <net-file value="town.net.xml"/>
        <route-files value="trips.rou.xml"/>
        <additional-files value="parking.add.xml"/>
    </input>
    <time><begin value="0"/><end value="700"/><step-length value="1"/></time>
    <report><no-step-log value="true"/></report>
</configuration>""",
}


def write_scenario(folder):
    """Write the SUMO files and return the path of the SUMO configuration."""
    folder = Path(folder)
    for name, text in SCENARIO.items():
        (folder / name).write_text(text, encoding="utf-8")
    subprocess.run(
        [checkBinary("netconvert"), "-n", "town.nod.xml", "-e", "town.edg.xml", "-o", "town.net.xml"],
        cwd=folder, check=True, capture_output=True,
    )
    return folder / "scenario.sumocfg"


def make_env(charger_files, **vehicle):
    """Two buildings of a public 15-second dataset with one 11 kW charger each and one vehicle."""
    schema = DataSet().get_schema(DATASET)
    schema["buildings"] = {building: schema["buildings"][building] for building, _ in CHARGERS.values()}
    for area, (building, charger) in CHARGERS.items():
        schema["buildings"][building]["chargers"][charger].update(
            charger_simulation=charger_files[area],
            # No losses, so that the charged energy can be checked by hand.
            attributes={"max_charging_power": 11, "max_discharging_power": 0, "efficiency": 1.0},
        )
    battery = {
        "capacity": CAPACITY_WH / 1000, "nominal_power": 50, "initial_soc": START_WH / CAPACITY_WH,
        "power_efficiency_curve": [[0, 1], [1, 1]], "loss_coefficient": 0.0, "capacity_loss_coefficient": 0.0,
    }
    schema["electric_vehicles_def"] = {
        EV: {"include": True, "battery": {"type": "citylearn.energy_model.Battery", "attributes": battery}, **vehicle}
    }
    return CityLearnEnv(schema, central_agent=True, interface="flat", simulation_end_time_step=STEPS)


def run_episode(env, power):
    """Charge with a fixed share of the charger power whenever the vehicle is connected."""
    env.reset()
    actions = [[power if name.startswith("electric_vehicle_storage") else 0.0 for name in env.action_names[0]]]
    while not env.terminated:
        env.step(actions)


def record_trips(sumocfg):
    """Run SUMO once and convert its trips into one charger file for each parking area."""
    folder = sumocfg.parent
    subprocess.run(
        [checkBinary("sumo"), "-c", sumocfg.name, "--precision", "6", "--stop-output", "stops.xml",
         "--battery-output", "battery.xml", "--battery-output.precision", "6"],
        cwd=folder, check=True, capture_output=True,
    )
    files = {area: str(folder / f"{area}.csv") for area in CHARGERS}
    convert(
        folder / "stops.xml", folder / "battery.xml", files,
        initial_charge_wh={EV: START_WH}, step_seconds=STEP_SECONDS, steps=STEPS + 1,
    )
    return files


def recorded_driving_wh(folder):
    """Energy that the vehicle used until the end of the episode, from the battery output of SUMO."""
    steps = ET.parse(folder / "battery.xml").getroot()
    vehicle = next(step for step in steps if float(step.get("time")) == STEPS * STEP_SECONDS).find("vehicle")
    return float(vehicle.get("totalEnergyConsumed")) - float(vehicle.get("totalEnergyRegenerated"))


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


def print_result(policy, env, driving_wh):
    """Print one episode, and how far the battery is from start + charging - driving."""
    home, work = (building.electric_vehicle_chargers[0] for building in env.buildings)
    at_home = home.charger_simulation.electric_vehicle_charger_state[:STEPS] == 1
    leaves_s = (np.flatnonzero(at_home)[-1] + 1) * STEP_SECONDS
    charged_wh = 1000 * sum(sum(charger.electricity_consumption[:STEPS]) for charger in (home, work))
    battery_wh = CAPACITY_WH * env.electric_vehicles[0].battery.soc[STEPS - 1]
    error_wh = abs(START_WH + charged_wh - driving_wh - battery_wh)
    print(f"{policy:<12}{leaves_s:>15}{charged_wh:>15.1f}{driving_wh:>15.1f}{battery_wh:>15.1f}{error_wh:>15.1f}")


def run():
    header = f"{'':<12}{'leaves home, s':>15}{'charged, Wh':>15}{'driving, Wh':>15}{'battery, Wh':>15}{'error, Wh':>15}"
    with tempfile.TemporaryDirectory() as folder:
        sumocfg = write_scenario(Path(folder))

        print("Recorded trips")
        print(header)
        files = record_trips(sumocfg)
        driving_wh = recorded_driving_wh(sumocfg.parent)
        env = make_env(files)
        try:
            for policy, power in POLICIES.items():
                run_episode(env, power)
                print_result(policy, env, driving_wh)
        finally:
            env.close()

        print("\nSUMO beside CityLearn")
        print(header)
        env = make_env({area: {"source": "external"} for area in CHARGERS}, external=True)
        env.mobility_provider = provider = SumoParking(sumocfg, LEAVE_SOC)
        try:
            for policy, power in POLICIES.items():
                run_episode(env, power)
                print_result(policy, env, provider.driving_wh)
        finally:
            env.close()
            provider.close()


if __name__ == "__main__":
    run()
