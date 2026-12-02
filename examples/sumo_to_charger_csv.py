"""Convert a SUMO run's stop and battery XML to CityLearn charger schedules."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import gzip
import math
from pathlib import Path
from xml.etree import ElementTree as ET


COLUMNS = (
    "electric_vehicle_charger_state",
    "electric_vehicle_id",
    "electric_vehicle_departure_time",
    "electric_vehicle_required_soc_departure",
    "electric_vehicle_estimated_arrival_time",
    "electric_vehicle_estimated_soc_arrival",
    "electric_vehicle_session_id",
    "electric_vehicle_trip_energy_kwh",
)


@dataclass(frozen=True)
class Visit:
    stop_id: str
    vehicle_id: str
    start: Decimal
    end: Decimal
    first_step: int
    next_step: int


def elements(path, root_tag, item_tag):
    """Stream top-level XML elements with their children and release processed data."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        events = ET.iterparse(stream, events=("start", "end"))
        _, root = next(events)
        if root.tag != root_tag:
            raise ValueError(f"{path} must have a <{root_tag}> root element.")
        for event, element in events:
            if event == "end" and element.tag == item_tag:
                yield element
                root.clear()


def read_visits(path, stop_ids, step_seconds, steps):
    visits = []
    for item in elements(path, "stops", "stopinfo"):
        matches = stop_ids.intersection(
            (item.get("parkingArea"), item.get("chargingStation"))
        )
        if not matches or item.get("state") in ("waypoint", "skippedOnDemand"):
            continue
        if len(matches) > 1:
            raise ValueError(
                f"One SUMO stop matches multiple chargers: {sorted(matches)}."
            )
        stop_id = matches.pop()
        vehicle_id = item.attrib["id"]
        start, end = Decimal(item.attrib["started"]), Decimal(item.attrib["ended"])
        if not start.is_finite() or not end.is_finite() or start < 0:
            raise ValueError(f"Invalid stop times for {vehicle_id!r} at {stop_id!r}.")
        if start >= steps * step_seconds:
            continue
        if end < start:
            raise ValueError(
                f"Stop for {vehicle_id!r} at {stop_id!r} is unfinished or has invalid times."
            )
        first_step = math.ceil(start / step_seconds)
        next_step = math.floor(end / step_seconds)
        if first_step < min(next_step, steps):
            visits.append(Visit(stop_id, vehicle_id, start, end, first_step, next_step))
    return sorted(
        visits,
        key=lambda visit: (visit.start, visit.end, visit.stop_id, visit.vehicle_id),
    )


def read_battery(path, targets):
    samples = {}
    for timestep in elements(path, "battery-export", "timestep"):
        time = Decimal(timestep.attrib["time"])
        if time not in targets:
            continue
        for item in timestep.findall("vehicle"):
            vehicle_id = item.attrib["id"]
            if vehicle_id not in targets[time]:
                continue
            consumed, regenerated, charge, capacity = (
                float(item.attrib[key])
                for key in (
                    "totalEnergyConsumed",
                    "totalEnergyRegenerated",
                    "actualBatteryCapacity",
                    "maximumBatteryCapacity",
                )
            )
            if (
                not all(map(math.isfinite, (consumed, regenerated, charge, capacity)))
                or not 0 <= charge <= capacity
                or capacity == 0
            ):
                raise ValueError(
                    f"Invalid battery readings for {vehicle_id!r} at {time} s."
                )
            key = (time, vehicle_id)
            if key in samples:
                raise ValueError(
                    f"Duplicate battery sample for {vehicle_id!r} at {time} s."
                )
            samples[key] = (consumed - regenerated, charge / capacity)
    return samples


def convert(
    stops, battery, destinations, *, step_seconds, steps, sumo_step_seconds=Decimal(1)
):
    """Write one CSV per mapped SUMO stop; use seconds from SUMO time zero."""
    if (
        step_seconds <= 0
        or steps <= 0
        or not sumo_step_seconds.is_finite()
        or sumo_step_seconds <= 0
    ):
        raise ValueError("Step lengths and row count must be positive.")
    paths = {path.resolve() for path in destinations.values()}
    if len(paths) != len(destinations) or paths.intersection(
        (stops.resolve(), battery.resolve())
    ):
        raise ValueError(
            "Output files must be distinct from one another and from both input files."
        )

    visits = read_visits(stops, set(destinations), step_seconds, steps)
    targets = defaultdict(set)
    previous_by_vehicle = {}
    previous_by_stop = {}
    departures = {}
    for visit in visits:
        previous = previous_by_vehicle.get(visit.vehicle_id)
        other = previous_by_stop.get(visit.stop_id)
        if previous is not None:
            if previous.end > visit.start:
                raise ValueError(f"Overlapping stops for {visit.vehicle_id!r}.")
            departure = previous.end - sumo_step_seconds
            departures[visit] = departure
            targets[departure].add(visit.vehicle_id)
        if other is not None and other.next_step > visit.first_step:
            raise ValueError(
                f"Overlapping charger intervals at SUMO stop {visit.stop_id!r}."
            )
        targets[visit.start].add(visit.vehicle_id)
        previous_by_vehicle[visit.vehicle_id] = visit
        previous_by_stop[visit.stop_id] = visit

    samples = read_battery(battery, targets)
    missing = {
        (time, vehicle_id) for time in targets for vehicle_id in targets[time]
    } - samples.keys()
    if missing:
        time, vehicle_id = min(missing)
        raise ValueError(
            f"Missing battery sample for {vehicle_id!r} at {time} s. Check the battery device and SUMO step length."
        )

    by_stop = defaultdict(list)
    for session, visit in enumerate(visits, start=1):
        net_wh, arrival_soc = samples[visit.start, visit.vehicle_id]
        if visit in departures:
            net_wh -= samples[departures[visit], visit.vehicle_id][0]
        by_stop[visit.stop_id].append((visit, session, net_wh / 1000, arrival_soc))

    away = (3, "", "", "", "", "", "", "")
    for stop_id, path in destinations.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(COLUMNS)
            row = 0
            for visit, session, trip_kwh, arrival_soc in by_stop[stop_id]:
                writer.writerows(away for _ in range(row, visit.first_step))
                row = min(steps, visit.next_step)
                for step in range(visit.first_step, row):
                    first = step == visit.first_step
                    writer.writerow(
                        (
                            1,
                            visit.vehicle_id,
                            visit.next_step - step,
                            "",
                            "",
                            arrival_soc if first else "",
                            session,
                            trip_kwh if first else "",
                        )
                    )
            writer.writerows(away for _ in range(row, steps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stops", type=Path, help="SUMO --stop-output XML or XML.gz")
    parser.add_argument(
        "battery", type=Path, help="SUMO --battery-output XML or XML.gz"
    )
    parser.add_argument(
        "--charger",
        nargs=2,
        action="append",
        required=True,
        metavar=("SUMO_STOP_ID", "CSV"),
    )
    parser.add_argument(
        "--step-seconds",
        required=True,
        type=int,
        help="CityLearn seconds per dataset row",
    )
    parser.add_argument(
        "--steps", required=True, type=int, help="Number of CSV data rows"
    )
    parser.add_argument(
        "--sumo-step-seconds",
        default=Decimal(1),
        type=Decimal,
        help="SUMO step length (default: 1 second)",
    )
    args = parser.parse_args()
    destinations = {stop_id: Path(path) for stop_id, path in args.charger}
    if len(destinations) != len(args.charger):
        parser.error("Each SUMO stop ID may be mapped once.")
    try:
        convert(
            args.stops,
            args.battery,
            destinations,
            step_seconds=args.step_seconds,
            steps=args.steps,
            sumo_step_seconds=args.sumo_step_seconds,
        )
    except (ET.ParseError, InvalidOperation, KeyError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
