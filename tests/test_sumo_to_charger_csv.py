import csv
from decimal import Decimal
import gzip
import json
from pathlib import Path

import pytest

from examples.sumo_to_charger_csv import convert


def write_stops(path, stops):
    xml = "".join(
        f'<stopinfo id="{vehicle}" {kind}="{location}" started="{start}" ended="{end}"/>'
        for vehicle, kind, location, start, end in stops
    )
    path.write_text(f"<stops>{xml}</stops>", encoding="utf-8")


def write_battery(path, samples):
    xml = "".join(
        f'<timestep time="{time}"><vehicle id="{vehicle}" totalEnergyConsumed="{consumed}" '
        f'totalEnergyRegenerated="{regenerated}" actualBatteryCapacity="{charge}" '
        'maximumBatteryCapacity="20000"/></timestep>'
        for time, vehicle, consumed, regenerated, charge in samples
    )
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(f"<battery-export>{xml}</battery-export>")


def read_schedule(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_convert_whole_steps_and_net_trip_energy_across_chargers(tmp_path):
    stops, battery = tmp_path / "stops.xml", tmp_path / "battery.xml.gz"
    home, work = tmp_path / "home.csv", tmp_path / "work.csv"
    write_stops(
        stops,
        [
            ("01", "parkingArea", "home", "0.5", "51.5"),
            ("01", "chargingStation", "work", 70, 90),
            ("01", "parkingArea", "home", 93, 96),
        ],
    )
    write_battery(
        battery,
        [
            ("0.5", "01", 2200, 200, 8000),
            (51, "01", 3000, 300, 8000),
            (70, "01", 3050, 500, 8150),
        ],
    )

    convert(
        stops,
        battery,
        {"home": home, "work": work},
        step_seconds=10,
        steps=10,
        sumo_step_seconds=Decimal("0.5"),
    )

    home_rows, work_rows = read_schedule(home), read_schedule(work)
    state = "electric_vehicle_charger_state"
    trip = "electric_vehicle_trip_energy_kwh"
    assert [row[state] for row in home_rows] == list("3111133333")
    assert [row[state] for row in work_rows] == list("3333333113")
    assert [row["electric_vehicle_departure_time"] for row in home_rows[1:5]] == [
        "4",
        "3",
        "2",
        "1",
    ]
    assert (
        home_rows[1]["electric_vehicle_id"]
        == work_rows[7]["electric_vehicle_id"]
        == "01"
    )
    assert (
        home_rows[1]["electric_vehicle_session_id"]
        != work_rows[7]["electric_vehicle_session_id"]
    )
    assert float(home_rows[1][trip]) == pytest.approx(2.0)
    assert float(work_rows[7][trip]) == pytest.approx(-0.15)
    assert [row[trip] for row in home_rows[2:]] == [""] * 8
    assert work_rows[8][trip] == ""


def test_rejects_overlapping_assignments_before_writing(tmp_path):
    stops, battery, output = (
        tmp_path / name for name in ("stops.xml", "battery.xml.gz", "schedule.csv")
    )
    write_stops(
        stops,
        [("1", "parkingArea", "home", 0, 30), ("2", "parkingArea", "home", 10, 40)],
    )

    with pytest.raises(ValueError, match="Overlapping charger intervals"):
        convert(stops, battery, {"home": output}, step_seconds=10, steps=10)
    assert not output.exists()


def test_missing_battery_sample_names_vehicle_and_stop_time(tmp_path):
    stops, battery, output = (
        tmp_path / name for name in ("stops.xml", "battery.xml.gz", "schedule.csv")
    )
    write_stops(stops, [("1", "parkingArea", "home", 10, 30)])
    write_battery(battery, [(11, "1", 3000, 300, 8000)])

    with pytest.raises(ValueError, match="Missing battery sample for '1' at 10 s"):
        convert(stops, battery, {"home": output}, step_seconds=10, steps=10)
    assert not output.exists()


def test_citylearn_loads_generated_charger_file(tmp_path):
    from citylearn.citylearn import CityLearnEnv

    fixture = Path(__file__).resolve().parent / "data" / "minute_ev_demo"
    schema = json.loads((fixture / "schema.json").read_text(encoding="utf-8"))
    schema["root_directory"] = str(fixture)
    charger_schema = schema["buildings"]["Building_1"]["chargers"]["charger_1_1"]
    stops, battery, output = (
        tmp_path / name for name in ("stops.xml", "battery.xml.gz", "schedule.csv")
    )
    write_stops(stops, [("Electric_Vehicle_1", "parkingArea", "home", 0, 1800)])
    write_battery(battery, [(0, "Electric_Vehicle_1", 1000, 0, 11000)])
    convert(stops, battery, {"home": output}, step_seconds=900, steps=8)
    charger_schema["charger_simulation"] = str(output)

    env = CityLearnEnv(schema)
    env.reset()
    charger = env.buildings[0].electric_vehicle_chargers[0]
    assert charger.connected_electric_vehicle.name == "Electric_Vehicle_1"
    assert list(charger.charger_simulation.electric_vehicle_charger_state) == [
        1,
        1,
        3,
        3,
        3,
        3,
        3,
        3,
    ]
    assert list(charger.charger_simulation.electric_vehicle_departure_time[:2]) == [
        2,
        1,
    ]
