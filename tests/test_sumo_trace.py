# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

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


# A fixed mtime keeps the test IDs equal in every pytest-xdist process.
_GZIP = gzip.compress(b"<stops>" + b'<stopinfo id="1"/>' * 50 + b"</stops>", mtime=0)
# Inverted deflate bytes after the gzip header: zlib rejects the stream.
CORRUPT_GZIP = _GZIP[:10] + bytes(byte ^ 0xFF for byte in _GZIP[10:30]) + _GZIP[30:]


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


def citylearn_env(tmp_path, schedules, start=0):
    """Build the 8-step, 900 s fixture with EV "01" and one charger per schedule."""
    from citylearn.citylearn import CityLearnEnv

    fixture = Path(__file__).resolve().parent / "data" / "minute_ev_demo"
    schema = json.loads((fixture / "schema.json").read_text(encoding="utf-8"))
    schema["root_directory"] = str(fixture)
    ev = schema["electric_vehicles_def"]["Electric_Vehicle_1"]
    # Matches the 12,000 Wh initial charge of a 20,000 Wh battery in the SUMO samples.
    ev["battery"]["attributes"]["initial_soc"] = 0.6
    # SUMO trip generators number their vehicles, so the ID looks like a number.
    schema["electric_vehicles_def"] = {"01": ev}
    chargers = schema["buildings"]["Building_1"]["chargers"]
    template = chargers.pop("charger_1_1")
    for index, path in enumerate(schedules, start=1):
        chargers[f"charger_1_{index}"] = dict(template, charger_simulation=str(path))
    schema["simulation_start_time_step"] = start
    schema["episode_time_steps"] = 8 - start
    return CityLearnEnv(schema)


def two_visit_trace(tmp_path, incoming_steps=0):
    stops, battery, home, work = (
        tmp_path / name
        for name in ("stops.xml", "battery.xml.gz", "home.csv", "work.csv")
    )
    write_stops(
        stops,
        [
            ("01", "parkingArea", "home", 0, 3600),
            ("01", "parkingArea", "work", 4500, 6300),
        ],
    )
    write_battery(
        battery,
        [
            (0, "01", 1000, 0, 11000, 0),
            (3599, "01", 1000, 0, 11000, 0),
            (4500, "01", 2000, 0, 10000, 0),
        ],
    )
    convert(
        stops,
        battery,
        {"home": home, "work": work},
        initial_charge_wh={"01": 12000},
        step_seconds=900,
        steps=8,
        incoming_steps=incoming_steps,
    )
    return home, work


def run_zero_actions(env):
    env.reset()
    zero = [[0.0] * env.action_space[0].shape[0]]
    while not env.terminated:
        env.step(zero)
    return [float(soc) for soc in env.electric_vehicles[0].battery.soc]


@pytest.mark.parametrize("incoming_steps", [0, 1])
def test_citylearn_replays_numeric_vehicle_ids(tmp_path, incoming_steps):
    home, work = two_visit_trace(tmp_path, incoming_steps)
    env = citylearn_env(tmp_path, [home, work])

    soc = run_zero_actions(env)

    charger = env.buildings[0].electric_vehicle_chargers[0]
    assert list(charger.charger_simulation.electric_vehicle_charger_state) == [
        1,
        1,
        1,
        1,
        3,
        3,
        3,
        3,
    ]
    assert list(charger.charger_simulation.electric_vehicle_departure_time[:4]) == [
        4,
        3,
        2,
        1,
    ]
    # 12 kWh minus the 1 kWh first trip, then minus the 1 kWh second trip without charging.
    assert soc[0] == pytest.approx(0.55)
    assert soc[5] == pytest.approx(0.5)


def test_independent_episode_starting_mid_visit_uses_recorded_soc(tmp_path):
    home, work = two_visit_trace(tmp_path)
    rows = read_schedule(home)
    assert [row["electric_vehicle_current_soc"] for row in rows[:4]] == ["0.55"] * 4
    assert rows[4]["electric_vehicle_current_soc"] == ""

    soc = run_zero_actions(citylearn_env(tmp_path, [home, work], start=2))

    # Without the current SOC, the EV would start from initial_soc (0.6) and arrive at 0.55.
    assert soc[0] == pytest.approx(0.55)
    assert soc[3] == pytest.approx(0.5)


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
        ("stops.xml.gz", gzip.compress(b"<stops></stops>", mtime=0)[:-8]),
        ("stops.xml.gz", CORRUPT_GZIP),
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


def test_cli_sumo_step_default_is_decimal():
    parser = argparse.ArgumentParser()
    configure_parser(parser)
    options = parser.parse_args(
        [
            "stops.xml",
            "battery.xml.gz",
            "--initial-charge-wh",
            "charge.json",
            "--charger",
            "home",
            "schedule.csv",
            "--step-seconds",
            "10",
            "--steps",
            "1",
        ]
    )

    assert options.sumo_step_seconds == Decimal(1)
    assert isinstance(options.sumo_step_seconds, Decimal)


def test_cli_converts_with_sub_second_sumo_steps(tmp_path):
    stops, battery, charge, home, work = (
        tmp_path / name
        for name in (
            "stops.xml",
            "battery.xml.gz",
            "charge.json",
            "home.csv",
            "work.csv",
        )
    )
    write_stops(
        stops,
        [("1", "parkingArea", "home", 10, 20.5), ("1", "parkingArea", "work", 30, 50)],
    )
    write_battery(
        battery,
        [
            (10, "1", 1000, 0, 8000, 0),
            (20, "1", 1000, 0, 8000, 0),
            (30, "1", 1100, 0, 7900, 0),
        ],
    )
    charge.write_text('{"1": 9000}', encoding="utf-8")

    run_cli(
        stops,
        battery,
        "--initial-charge-wh",
        charge,
        "--charger",
        "home",
        home,
        "--charger",
        "work",
        work,
        "--step-seconds",
        10,
        "--steps",
        5,
        "--sumo-step-seconds",
        "0.5",
        "--required-soc-departure",
        "0.9",
    )

    assert float(
        read_schedule(home)[1]["electric_vehicle_trip_energy_kwh"]
    ) == pytest.approx(1.0)
    rows = read_schedule(work)
    assert [row["electric_vehicle_charger_state"] for row in rows] == list("33311")
    # The departure reading is the last SUMO step before the stop at home ends at 20.5 s.
    assert float(rows[3]["electric_vehicle_trip_energy_kwh"]) == pytest.approx(0.1)
    assert rows[3]["electric_vehicle_required_soc_departure"] == "0.9"


def test_cli_reports_invalid_input_without_traceback(tmp_path):
    stops, battery, charge = (
        tmp_path / name for name in ("stops.xml", "battery.xml.gz", "charge.json")
    )
    write_stops(stops, [("1", "parkingArea", "home", 10, 30)])
    write_battery(battery, [(10, "1", 1000, 0, 8000, 0)])
    charge.write_text('{"1": 9000}', encoding="utf-8")

    with pytest.raises(SystemExit, match="citylearn convert_sumo_trace: ") as error:
        run_cli(
            stops,
            battery,
            "--initial-charge-wh",
            charge,
            "--charger",
            "home",
            tmp_path / "schedule.csv",
            "--step-seconds",
            10,
            "--steps",
            4,
            "--charger",
            "home",
            "other.csv",
        )
    assert "Each SUMO stop ID may be mapped once." in str(error.value)


def test_cli_rejects_invalid_sumo_step_without_traceback(capsys):
    with pytest.raises(SystemExit) as error:
        run_cli(
            "stops.xml",
            "battery.xml.gz",
            "--initial-charge-wh",
            "charge.json",
            "--charger",
            "home",
            "schedule.csv",
            "--step-seconds",
            10,
            "--steps",
            4,
            "--sumo-step-seconds",
            "fast",
        )

    assert error.value.code == 2
    assert "sumo_step_seconds must be a positive number" in capsys.readouterr().err


@pytest.mark.parametrize("vehicle_id", ["", " 1", "NA", "nan", "None"])
def test_rejects_vehicle_ids_that_citylearn_reads_as_missing(tmp_path, vehicle_id):
    stops, battery, output = (
        tmp_path / name for name in ("stops.xml", "battery.xml.gz", "schedule.csv")
    )
    write_stops(stops, [(vehicle_id, "parkingArea", "home", 10, 30)])
    write_battery(battery, [])

    with pytest.raises(ValueError, match="cannot read the SUMO vehicle ID"):
        convert(
            stops,
            battery,
            {"home": output},
            initial_charge_wh={},
            step_seconds=10,
            steps=4,
        )
    assert not output.exists()


def test_rejects_a_battery_depleted_before_a_needed_sample(tmp_path):
    stops, battery, home, work = (
        tmp_path / name
        for name in ("stops.xml", "battery.xml.gz", "home.csv", "work.csv")
    )
    write_stops(
        stops,
        [("1", "parkingArea", "home", 10, 30), ("1", "parkingArea", "work", 50, 70)],
    )
    # SUMO holds an empty battery at 0 Wh while the vehicle drives on, so the next trip would read 0 kWh.
    samples = [
        (10, "1", 0, 0, 8000, 0),
        (29, "1", 0, 0, 8000, 0),
        (40, "1", 8000, 0, 0, 0),
        (50, "1", 9000, 0, 0, 0),
    ]
    write_battery(battery, samples)
    kwargs = dict(initial_charge_wh={"1": 9000}, step_seconds=10, steps=10)

    with pytest.raises(ValueError, match="battery of '1' is empty at 40 s"):
        convert(stops, battery, {"home": home, "work": work}, **kwargs)
    assert not home.exists()

    # A battery that empties after the last arrival does not affect the schedule.
    write_battery(
        battery,
        [samples[0], samples[1], (50, "1", 1000, 0, 7000, 0), (80, "1", 8000, 0, 0, 0)],
    )
    convert(stops, battery, {"home": home, "work": work}, **kwargs)
    assert float(
        read_schedule(work)[5]["electric_vehicle_trip_energy_kwh"]
    ) == pytest.approx(1.0)


def test_incoming_rows_respect_previous_departure_and_previous_session(tmp_path):
    stops, battery, home, work = (
        tmp_path / name
        for name in ("stops.xml", "battery.xml.gz", "home.csv", "work.csv")
    )
    write_stops(
        stops,
        [
            ("a", "parkingArea", "home", 0, 30),
            ("a", "parkingArea", "work", 60, 80),
            ("b", "parkingArea", "work", 100, 110),
        ],
    )
    write_battery(
        battery,
        [
            (0, "a", 0, 0, 9000, 0),
            (29, "a", 0, 0, 9000, 0),
            (60, "a", 0, 0, 8000, 0),
            (100, "b", 0, 0, 5000, 0),
        ],
    )

    convert(
        stops,
        battery,
        {"home": home, "work": work},
        initial_charge_wh={"a": 10000, "b": 6000},
        step_seconds=10,
        steps=12,
        incoming_steps=5,
    )

    rows = read_schedule(work)
    # Vehicle a leaves home in row 3; vehicle b waits for the end of a's session in row 8.
    assert (
        "".join(row["electric_vehicle_charger_state"] for row in rows) == "333222112213"
    )
    assert [row["electric_vehicle_estimated_arrival_time"] for row in rows[3:6]] == [
        "3",
        "2",
        "1",
    ]
    assert [row["electric_vehicle_id"] for row in rows[3:10]] == ["a"] * 5 + ["b"] * 2
    assert (
        rows[3]["electric_vehicle_session_id"] == rows[6]["electric_vehicle_session_id"]
    )
    assert float(rows[3]["electric_vehicle_estimated_soc_arrival"]) == pytest.approx(
        0.4
    )
    assert float(rows[8]["electric_vehicle_estimated_soc_arrival"]) == pytest.approx(
        0.25
    )
    assert (
        rows[3]["electric_vehicle_trip_energy_kwh"]
        == rows[3]["electric_vehicle_current_soc"]
        == ""
    )
    assert (
        "".join(row["electric_vehicle_charger_state"] for row in read_schedule(home))
        == "111333333333"
    )


def test_writes_per_vehicle_departure_targets(tmp_path):
    stops, battery, output = (
        tmp_path / name for name in ("stops.xml", "battery.XML.GZ", "schedule.csv")
    )
    write_stops(
        stops,
        [("1", "parkingArea", "home", 10, 30), ("2", "parkingArea", "home", 30, 50)],
    )
    write_battery(battery, [(10, "1", 0, 0, 8000, 0), (30, "2", 0, 0, 8000, 0)])
    arguments = (str(stops), str(battery), {"home": str(output)})
    kwargs = dict(initial_charge_wh={"1": 9000, "2": 9000}, step_seconds=10, steps=6)

    convert(*arguments, required_soc_departure={"1": 0.7, "2": None, "3": 1}, **kwargs)

    targets = [
        row["electric_vehicle_required_soc_departure"] for row in read_schedule(output)
    ]
    assert targets == ["", "0.7", "0.7", "", "", ""]
    with pytest.raises(ValueError, match="no entry for '2'"):
        convert(*arguments, required_soc_departure={"1": 0.7}, **kwargs)
    with pytest.raises(ValueError, match="required_soc_departure"):
        convert(*arguments, required_soc_departure=True, **kwargs)


def test_skips_open_stop_after_the_last_whole_interval(tmp_path):
    stops, battery, output = (
        tmp_path / name for name in ("stops.xml", "battery.xml.gz", "schedule.csv")
    )
    write_stops(stops, [("1", "parkingArea", "home", 95, -1)])
    write_battery(battery, [])

    convert(
        stops,
        battery,
        {"home": output},
        initial_charge_wh={},
        step_seconds=10,
        steps=10,
    )

    assert {row["electric_vehicle_charger_state"] for row in read_schedule(output)} == {
        "3"
    }


@pytest.mark.parametrize(
    ("stop_rows", "kwargs", "message"),
    [
        # A stop too short for a whole interval still cannot overlap another stop of the vehicle.
        (
            [
                ("1", "parkingArea", "home", 10, 30),
                ("1", "parkingArea", "work", 25, 28),
            ],
            {},
            "Overlapping stops for '1'",
        ),
        (
            [("1", "parkingArea", "home", 10, 30)],
            {"sumo_step_seconds": Decimal(20)},
            "must not exceed step_seconds",
        ),
        (
            [("1", "parkingArea", "home", 10, 30)],
            {"incoming_steps": -1},
            "incoming_steps",
        ),
    ],
)
def test_rejects_inconsistent_stops_and_steps(tmp_path, stop_rows, kwargs, message):
    stops, battery, home, work = (
        tmp_path / name
        for name in ("stops.xml", "battery.xml.gz", "home.csv", "work.csv")
    )
    write_stops(stops, stop_rows)
    write_battery(battery, [(10, "1", 0, 0, 8000, 0)])

    with pytest.raises(ValueError, match=message):
        convert(
            stops,
            battery,
            {"home": home, "work": work},
            initial_charge_wh={"1": 9000},
            step_seconds=10,
            steps=10,
            **kwargs,
        )
    assert not home.exists()


def test_rejects_empty_mapping_and_warns_about_unmatched_stop_ids(tmp_path):
    stops, battery, home, typo = (
        tmp_path / name
        for name in ("stops.xml", "battery.xml.gz", "home.csv", "typo.csv")
    )
    write_stops(stops, [("1", "parkingArea", "home", 10, 30)])
    write_battery(battery, [(10, "1", 0, 0, 8000, 0)])
    kwargs = dict(initial_charge_wh={"1": 9000}, step_seconds=10, steps=4)

    with pytest.raises(ValueError, match="at least one SUMO stop ID"):
        convert(stops, battery, {}, **kwargs)
    with pytest.warns(UserWarning, match="'hmoe' matches no stop"):
        convert(stops, battery, {"home": home, "hmoe": typo}, **kwargs)
    assert {row["electric_vehicle_charger_state"] for row in read_schedule(typo)} == {
        "3"
    }


def test_cli_reads_per_vehicle_targets_and_incoming_steps(tmp_path):
    stops, battery, charge, targets, output = (
        tmp_path / name
        for name in (
            "stops.xml",
            "battery.xml.gz",
            "charge.json",
            "targets.json",
            "schedule.csv",
        )
    )
    write_stops(stops, [("1", "parkingArea", "home", 20, 40)])
    write_battery(battery, [(20, "1", 0, 0, 8000, 0)])
    charge.write_text('{"1": 9000}', encoding="utf-8")
    targets.write_text('{"1": 0.85}', encoding="utf-8")

    run_cli(
        stops,
        battery,
        "--initial-charge-wh",
        charge,
        "--charger",
        "home",
        output,
        "--step-seconds",
        10,
        "--steps",
        5,
        "--required-soc-departure",
        targets,
        "--incoming-steps",
        1,
    )

    rows = read_schedule(output)
    assert "".join(row["electric_vehicle_charger_state"] for row in rows) == "32113"
    assert rows[2]["electric_vehicle_required_soc_departure"] == "0.85"
