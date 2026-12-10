import argparse
import csv
from decimal import Decimal
import gzip
import json
from pathlib import Path

import pytest

from citylearn.mobility.sumo_trace import configure_parser, convert


def write_stops(path, stops):
    xml = ""
    for vehicle, kind, location, start, end, *state in stops:
        extra = f' state="{state[0]}"' if state else ""
        xml += f'<stopinfo id="{vehicle}" {kind}="{location}" started="{start}" ended="{end}"{extra}/>'
    path.write_text(f"<stops>{xml}</stops>", encoding="utf-8")


def write_battery(path, samples):
    xml = "".join(
        f'<timestep time="{time}"><vehicle id="{vehicle}" totalEnergyConsumed="{consumed}" '
        f'totalEnergyRegenerated="{regenerated}" actualBatteryCapacity="{charge}" '
        f'energyCharged="{charged}" maximumBatteryCapacity="20000"/></timestep>'
        for time, vehicle, consumed, regenerated, charge, charged in samples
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
            ("0.5", "01", 3200, 400, 17000, 0),
            (51, "01", 3200, 400, 17000, 0),
            # Regeneration hits the battery capacity. Stored energy rises by less than the counter delta.
            (70, "01", 3250, 4000, 20000, 0),
        ],
    )

    convert(
        stops,
        battery,
        {"home": home, "work": work},
        initial_charge_wh={"01": 20000},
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
    assert float(home_rows[1][trip]) == pytest.approx(3.0)
    assert float(work_rows[7][trip]) == pytest.approx(-3.0)
    assert float(work_rows[7]["electric_vehicle_estimated_soc_arrival"]) == 1.0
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
        convert(
            stops,
            battery,
            {"home": output},
            initial_charge_wh={},
            step_seconds=10,
            steps=10,
        )
    assert not output.exists()


def test_missing_battery_sample_names_vehicle_and_stop_time(tmp_path):
    stops, battery, output = (
        tmp_path / name for name in ("stops.xml", "battery.xml.gz", "schedule.csv")
    )
    write_stops(stops, [("1", "parkingArea", "home", 10, 30)])
    write_battery(battery, [(11, "1", 3000, 300, 8000, 0)])

    with pytest.raises(ValueError, match="Missing battery sample for '1' at 10 s"):
        convert(
            stops,
            battery,
            {"home": output},
            initial_charge_wh={"1": 9000},
            step_seconds=10,
            steps=10,
        )
    assert not output.exists()


def test_rejects_native_charging_in_a_non_boundary_sample(tmp_path):
    stops, battery, output = (
        tmp_path / name for name in ("stops.xml", "battery.xml.gz", "schedule.csv")
    )
    write_stops(stops, [("1", "parkingArea", "home", 10, 30)])
    write_battery(battery, [(10, "1", 1000, 0, 8000, 0), (11, "1", 1000, 0, 8100, 100)])

    with pytest.raises(ValueError, match="Expected zero SUMO charging for '1' at 11 s"):
        convert(
            stops,
            battery,
            {"home": output},
            initial_charge_wh={"1": 9000},
            step_seconds=10,
            steps=10,
        )
    assert not output.exists()


@pytest.mark.parametrize(
    "initial_charge_wh", [{}, {"1": -1}, {"1": 20_001}, {"1": True}]
)
def test_requires_valid_initial_charge_from_configuration(tmp_path, initial_charge_wh):
    stops, battery, output = (
        tmp_path / name for name in ("stops.xml", "battery.xml.gz", "schedule.csv")
    )
    write_stops(stops, [("1", "parkingArea", "home", 10, 30)])
    write_battery(battery, [(10, "1", 1000, 0, 8000, 0)])

    with pytest.raises(ValueError, match="initial charge|Initial charge"):
        convert(
            stops,
            battery,
            {"home": output},
            initial_charge_wh=initial_charge_wh,
            step_seconds=10,
            steps=10,
        )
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
    write_battery(battery, [(0, "Electric_Vehicle_1", 1000, 0, 11000, 0)])
    convert(
        stops,
        battery,
        {"home": output},
        initial_charge_wh={"Electric_Vehicle_1": 12000},
        step_seconds=900,
        steps=8,
    )
    charger_schema["charger_simulation"] = str(output)

    env = CityLearnEnv(schema)
    env.reset()
    charger = env.buildings[0].electric_vehicle_chargers[0]
    assert charger.connected_electric_vehicle.name == "Electric_Vehicle_1"
    assert charger.charger_simulation.electric_vehicle_estimated_soc_arrival[
        0
    ] == pytest.approx(0.55)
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


def test_ignores_waypoints_and_skipped_stops(tmp_path):
    stops, battery, output = (
        tmp_path / name for name in ("stops.xml", "battery.xml.gz", "schedule.csv")
    )
    write_stops(
        stops,
        [
            # A vehicle that halts at a waypoint does not park, so it does not connect.
            ("1", "chargingStation", "home", 0, 30, "waypointStopped"),
            ("1", "parkingArea", "home", 40, 70),
            ("1", "chargingStation", "home", 80, 80, "skippedOnDemand"),
            ("1", "chargingStation", "home", 90, 95, "waypoint"),
        ],
    )
    write_battery(battery, [(40, "1", 1000, 0, 8000, 0)])

    convert(
        stops,
        battery,
        {"home": output},
        initial_charge_wh={"1": 9000},
        step_seconds=10,
        steps=10,
    )

    rows = read_schedule(output)
    assert [row["electric_vehicle_charger_state"] for row in rows] == list("3333111333")
    assert float(rows[4]["electric_vehicle_trip_energy_kwh"]) == pytest.approx(1.0)


def test_rejects_unfinished_stop_inside_the_schedule(tmp_path):
    stops, battery, output = (
        tmp_path / name for name in ("stops.xml", "battery.xml.gz", "schedule.csv")
    )
    # SUMO writes ended="-1" for stops still active when the simulation ends.
    write_stops(stops, [("1", "parkingArea", "home", 10, -1)])
    write_battery(battery, [(10, "1", 1000, 0, 8000, 0)])

    with pytest.raises(ValueError, match="unfinished"):
        convert(
            stops,
            battery,
            {"home": output},
            initial_charge_wh={"1": 9000},
            step_seconds=10,
            steps=10,
        )
    assert not output.exists()


def test_writes_required_soc_departure_on_connected_rows(tmp_path):
    stops, battery, output = (
        tmp_path / name for name in ("stops.xml", "battery.xml.gz", "schedule.csv")
    )
    write_stops(stops, [("1", "parkingArea", "home", 10, 30)])
    write_battery(battery, [(10, "1", 1000, 0, 8000, 0)])

    convert(
        stops,
        battery,
        {"home": output},
        initial_charge_wh={"1": 9000},
        step_seconds=10,
        steps=4,
        required_soc_departure=0.8,
    )

    rows = read_schedule(output)
    assert [row["electric_vehicle_required_soc_departure"] for row in rows] == [
        "",
        "0.8",
        "0.8",
        "",
    ]


@pytest.mark.parametrize("required_soc_departure", [-0.1, 1.5, float("nan")])
def test_rejects_required_soc_departure_outside_unit_interval(
    tmp_path, required_soc_departure
):
    stops, battery, output = (
        tmp_path / name for name in ("stops.xml", "battery.xml.gz", "schedule.csv")
    )
    write_stops(stops, [("1", "parkingArea", "home", 10, 30)])
    write_battery(battery, [(10, "1", 1000, 0, 8000, 0)])

    with pytest.raises(ValueError, match="required_soc_departure"):
        convert(
            stops,
            battery,
            {"home": output},
            initial_charge_wh={"1": 9000},
            step_seconds=10,
            steps=4,
            required_soc_departure=required_soc_departure,
        )
    assert not output.exists()


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("stops.xml", b"<stops><stopinfo"),
        ("stops.xml.gz", gzip.compress(b"<stops></stops>")[:-8]),
    ],
)
def test_rejects_truncated_or_malformed_xml(tmp_path, name, content):
    stops, battery, output = (
        tmp_path / item for item in (name, "battery.xml.gz", "schedule.csv")
    )
    stops.write_bytes(content)
    write_battery(battery, [])

    with pytest.raises(ValueError, match="Cannot read"):
        convert(
            stops,
            battery,
            {"home": output},
            initial_charge_wh={},
            step_seconds=10,
            steps=4,
        )
    assert not output.exists()


def run_cli(*arguments):
    parser = argparse.ArgumentParser()
    configure_parser(parser)
    options = vars(parser.parse_args([str(argument) for argument in arguments]))
    options.pop("func")(**options)


def test_cli_converts_with_sub_second_sumo_steps(tmp_path):
    stops, battery, charge, home, work = (
        tmp_path / name
        for name in ("stops.xml", "battery.xml.gz", "charge.json", "home.csv", "work.csv")
    )
    write_stops(
        stops,
        [("1", "parkingArea", "home", 10, 20.5), ("1", "parkingArea", "work", 30, 50)],
    )
    write_battery(
        battery, [(10, "1", 1000, 0, 8000, 0), (20, "1", 1000, 0, 8000, 0), (30, "1", 1100, 0, 7900, 0)]
    )
    charge.write_text('{"1": 9000}', encoding="utf-8")

    run_cli(
        stops, battery, "--initial-charge-wh", charge, "--charger", "home", home,
        "--charger", "work", work, "--step-seconds", 10, "--steps", 5,
        "--sumo-step-seconds", "0.5", "--required-soc-departure", "0.9",
    )

    assert float(read_schedule(home)[1]["electric_vehicle_trip_energy_kwh"]) == pytest.approx(1.0)
    rows = read_schedule(work)
    assert [row["electric_vehicle_charger_state"] for row in rows] == list("33311")
    # The departure reading is the last SUMO step before the stop at home ends at 20.5 s.
    assert float(rows[3]["electric_vehicle_trip_energy_kwh"]) == pytest.approx(0.1)
    assert rows[3]["electric_vehicle_required_soc_departure"] == "0.9"


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (("--charger", "home", "other.csv"), "Each SUMO stop ID may be mapped once."),
        (("--sumo-step-seconds", "fast"), "sumo_step_seconds must be a positive number"),
    ],
)
def test_cli_reports_invalid_input_without_traceback(tmp_path, extra, message):
    stops, battery, charge = (
        tmp_path / name for name in ("stops.xml", "battery.xml.gz", "charge.json")
    )
    write_stops(stops, [("1", "parkingArea", "home", 10, 30)])
    write_battery(battery, [(10, "1", 1000, 0, 8000, 0)])
    charge.write_text('{"1": 9000}', encoding="utf-8")

    with pytest.raises(SystemExit, match="citylearn convert_sumo_trace: ") as error:
        run_cli(
            stops, battery, "--initial-charge-wh", charge, "--charger", "home",
            tmp_path / "schedule.csv", "--step-seconds", 10, "--steps", 4, *extra,
        )
    assert message in str(error.value)
