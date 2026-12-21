# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Convert a zero-power SUMO run's stop and battery output to charger schedules.

The schedules replay fixed trips through ``electric_vehicle_trip_energy_kwh``. Run the
conversion with ``citylearn convert_sumo_trace`` or call :func:`convert`.
"""

from collections import defaultdict
from collections.abc import Mapping
import argparse
import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import gzip
import json
import math
from pathlib import Path
import warnings
from xml.etree import ElementTree as ET
import zlib

__all__ = ["convert"]

COLUMNS = (
    "electric_vehicle_charger_state",
    "electric_vehicle_id",
    "electric_vehicle_departure_time",
    "electric_vehicle_required_soc_departure",
    "electric_vehicle_estimated_arrival_time",
    "electric_vehicle_estimated_soc_arrival",
    "electric_vehicle_current_soc",
    "electric_vehicle_session_id",
    "electric_vehicle_trip_energy_kwh",
)

# SUMO marks waypoints, which vehicles pass without parking, and skipped on-demand stops.
IGNORED_STOP_STATES = frozenset({"waypoint", "waypointStopped", "skippedOnDemand"})

# pandas.read_csv reads these cells as missing values, so CityLearn would lose such vehicle IDs.
MISSING_ID_TEXTS = frozenset(
    {
        "",
        "#N/A",
        "#N/A N/A",
        "#NA",
        "-1.#IND",
        "-1.#QNAN",
        "-NaN",
        "-nan",
        "1.#IND",
        "1.#QNAN",
        "<NA>",
        "N/A",
        "NA",
        "NULL",
        "NaN",
        "None",
        "n/a",
        "nan",
        "null",
    }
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
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rb") as stream:
        try:
            events = ET.iterparse(stream, events=("start", "end"))
            _, root = next(events)
            if root.tag != root_tag:
                raise ValueError(f"{path} must have a <{root_tag}> root element.")
            for event, element in events:
                if event == "end" and element.tag == item_tag:
                    yield element
                    root.clear()
        except (EOFError, zlib.error, gzip.BadGzipFile, ET.ParseError) as error:
            # Truncated or corrupt gzip streams raise EOFError or zlib.error, outside OSError and ValueError.
            raise ValueError(f"Cannot read {path}: {error}") from error


def _attribute(element, name):
    try:
        return element.attrib[name]
    except KeyError:
        raise ValueError(
            f"A <{element.tag}> element has no {name!r} attribute."
        ) from None


def _number(element, name):
    text = _attribute(element, name)
    try:
        value = Decimal(text)
    except InvalidOperation:
        value = Decimal("NaN")
    if not value.is_finite():
        raise ValueError(
            f"A <{element.tag}> element has an invalid {name!r} value: {text!r}."
        )
    return value


def _vehicle_id(element):
    vehicle_id = _attribute(element, "id")
    if vehicle_id != vehicle_id.strip() or vehicle_id in MISSING_ID_TEXTS:
        raise ValueError(
            f"CityLearn cannot read the SUMO vehicle ID {vehicle_id!r}. Use IDs without "
            "surrounding whitespace that pandas does not read as missing values."
        )
    return vehicle_id


def _positive(value, name):
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        number = Decimal("NaN")
    if not number.is_finite() or number <= 0:
        raise ValueError(f"{name} must be a positive number, got {value!r}.")
    return number


def _count(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(
            f"{name} must be an integer of at least {minimum}, got {value!r}."
        )
    return value


def _decimal(value):
    try:
        return Decimal(value)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("sumo_step_seconds must be a positive number") from exc


def _ratio(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{name} must be a ratio within [0, 1], got {value!r}.")
    ratio = float(value)
    if not 0 <= ratio <= 1:
        raise ValueError(f"{name} must be a ratio within [0, 1], got {value!r}.")
    return ratio


def _departure_targets(required_soc_departure):
    """Return a function giving the CSV cell of each vehicle's departure target."""
    if required_soc_departure is None:
        return lambda vehicle_id: ""
    if not isinstance(required_soc_departure, Mapping):
        target = _ratio(required_soc_departure, "required_soc_departure")
        return lambda vehicle_id: target
    targets = {
        vehicle_id: ""
        if value is None
        else _ratio(value, f"required_soc_departure[{vehicle_id!r}]")
        for vehicle_id, value in required_soc_departure.items()
    }

    def target(vehicle_id):
        if vehicle_id not in targets:
            raise ValueError(f"required_soc_departure has no entry for {vehicle_id!r}.")
        return targets[vehicle_id]

    return target


def read_visits(path, stop_ids, step_seconds, steps):
    """Return the mapped stops with a whole CityLearn interval, and the stop IDs that matched any stop."""
    candidates = []
    matched = set()
    for item in elements(path, "stops", "stopinfo"):
        matches = stop_ids.intersection(
            (item.get("parkingArea"), item.get("chargingStation"))
        )
        matched.update(matches)
        if not matches or item.get("state") in IGNORED_STOP_STATES:
            continue
        if len(matches) > 1:
            raise ValueError(
                f"One SUMO stop matches multiple chargers: {sorted(matches)}."
            )
        stop_id = matches.pop()
        vehicle_id = _vehicle_id(item)
        start, end = _number(item, "started"), _number(item, "ended")
        if start < 0:
            raise ValueError(f"Invalid stop times for {vehicle_id!r} at {stop_id!r}.")
        first_step = math.ceil(start / step_seconds)
        if first_step >= steps:
            continue
        if end < start:
            raise ValueError(
                f"Stop for {vehicle_id!r} at {stop_id!r} is unfinished or has invalid times."
            )
        candidates.append(
            Visit(
                stop_id,
                vehicle_id,
                start,
                end,
                first_step,
                math.floor(end / step_seconds),
            )
        )
    candidates.sort(
        key=lambda visit: (visit.start, visit.end, visit.stop_id, visit.vehicle_id)
    )
    last_by_vehicle = {}
    for visit in candidates:
        previous = last_by_vehicle.get(visit.vehicle_id)
        if previous is not None and previous.end > visit.start:
            raise ValueError(f"Overlapping stops for {visit.vehicle_id!r}.")
        last_by_vehicle[visit.vehicle_id] = visit
    visits = [
        visit for visit in candidates if visit.first_step < min(visit.next_step, steps)
    ]
    return visits, matched


def read_battery(path, sample_times, last_time):
    """Return (stored charge, capacity) in Wh per (time, vehicle ID) in ``sample_times``.

    ``last_time`` maps each participating vehicle to its last needed sample time. A vehicle
    that charges at any time, or whose battery is empty before its last needed sample, fails.
    """
    samples = {}
    for timestep in elements(path, "battery-export", "timestep"):
        time = _number(timestep, "time")
        selected = sample_times.get(time, ())
        for item in timestep.findall("vehicle"):
            vehicle_id = _attribute(item, "id")
            if vehicle_id not in last_time:
                continue
            charged = _number(item, "energyCharged")
            if charged != 0:
                raise ValueError(
                    f"Expected zero SUMO charging for {vehicle_id!r} at {time} s, got {charged} Wh."
                )
            if time > last_time[vehicle_id]:
                continue
            charge = _number(item, "actualBatteryCapacity")
            if charge == 0:
                # SUMO holds an empty battery at zero while the vehicle keeps driving.
                raise ValueError(
                    f"The battery of {vehicle_id!r} is empty at {time} s in the SUMO run, so its "
                    "later trip energy is unknown. Raise its initial charge."
                )
            if vehicle_id not in selected:
                continue
            capacity = _number(item, "maximumBatteryCapacity")
            if not 0 <= charge <= capacity or capacity == 0:
                raise ValueError(
                    f"Invalid battery readings for {vehicle_id!r} at {time} s."
                )
            key = (time, vehicle_id)
            if key in samples:
                raise ValueError(
                    f"Duplicate battery sample for {vehicle_id!r} at {time} s."
                )
            samples[key] = (charge, capacity)
    return samples


def convert(
    stops,
    battery,
    destinations,
    *,
    initial_charge_wh,
    step_seconds,
    steps,
    sumo_step_seconds=Decimal(1),
    required_soc_departure=None,
    incoming_steps=0,
):
    """Write one charger schedule per mapped SUMO parking area or charging station.

    Parameters
    ----------
    stops : str or Path
        SUMO ``--stop-output`` file, as XML or gzip-compressed XML.
    battery : str or Path
        SUMO ``--battery-output`` file of the same run, as XML or gzip-compressed XML.
    destinations : Mapping[str, str or Path]
        Output CSV path for each SUMO parking area or charging station ID.
    initial_charge_wh : Mapping[str, float]
        Stored charge in Wh of each participating vehicle at SUMO time zero.
    step_seconds : int
        CityLearn seconds per dataset row.
    steps : int
        Number of CSV data rows. Row zero starts at SUMO time zero.
    sumo_step_seconds : Decimal, default: 1
        SUMO step length in seconds. It must not exceed ``step_seconds``.
    required_soc_departure : float or Mapping[str, float], optional
        Departure SOC target as a ratio in [0, 1] on every connected row, either one value
        for all vehicles or one value per vehicle ID (``None`` leaves that vehicle blank).
        Without a target, the departure KPIs skip the sessions, and the target-driven
        baselines do not charge the EV.
    incoming_steps : int, default: 0
        Number of free rows before each arrival to mark as incoming (state 2) with the
        arrival time and SOC. The rows start no earlier than the vehicle's departure row
        from its previous visit and the end of the previous session at the same charger.

    Raises
    ------
    ValueError
        If the inputs are invalid or inconsistent. The check runs before any file is written.
    """
    stops, battery = Path(stops), Path(battery)
    destinations = {stop_id: Path(path) for stop_id, path in destinations.items()}
    if not destinations:
        raise ValueError("Map at least one SUMO stop ID to an output file.")
    step_seconds = _positive(step_seconds, "step_seconds")
    sumo_step_seconds = _positive(sumo_step_seconds, "sumo_step_seconds")
    if sumo_step_seconds > step_seconds:
        raise ValueError("sumo_step_seconds must not exceed step_seconds.")
    steps = _count(steps, "steps", 1)
    incoming_steps = _count(incoming_steps, "incoming_steps", 0)
    departure_target = _departure_targets(required_soc_departure)
    paths = {path.resolve() for path in destinations.values()}
    if len(paths) != len(destinations) or paths.intersection(
        (stops.resolve(), battery.resolve())
    ):
        raise ValueError(
            "Output files must be distinct from one another and from both input files."
        )

    visits, matched = read_visits(stops, set(destinations), step_seconds, steps)
    sample_times = defaultdict(set)
    last_time = {}
    previous_by_vehicle = {}
    previous_by_stop = {}
    departures = {}
    first_incoming = {}
    for visit in visits:
        previous = previous_by_vehicle.get(visit.vehicle_id)
        other = previous_by_stop.get(visit.stop_id)
        if other is not None and other.next_step > visit.first_step:
            raise ValueError(
                f"Overlapping charger intervals at SUMO stop {visit.stop_id!r}."
            )
        lower = 0
        if previous is not None:
            departure = previous.end - sumo_step_seconds
            departures[visit] = departure
            sample_times[departure].add(visit.vehicle_id)
            lower = previous.next_step
        if other is not None:
            lower = max(lower, other.next_step)
        first_incoming[visit] = max(lower, visit.first_step - incoming_steps)
        sample_times[visit.start].add(visit.vehicle_id)
        last_time[visit.vehicle_id] = visit.start
        previous_by_vehicle[visit.vehicle_id] = visit
        previous_by_stop[visit.stop_id] = visit

    samples = read_battery(battery, sample_times, last_time)
    missing = {
        (time, vehicle_id) for time in sample_times for vehicle_id in sample_times[time]
    } - samples.keys()
    if missing:
        time, vehicle_id = min(missing)
        raise ValueError(
            f"Missing battery sample for {vehicle_id!r} at {time} s. Check the battery device and SUMO step length."
        )

    by_stop = defaultdict(list)
    for session, visit in enumerate(visits, start=1):
        arrival, capacity = samples[visit.start, visit.vehicle_id]
        if visit in departures:
            departure = samples[departures[visit], visit.vehicle_id][0]
        else:
            departure = initial_charge_wh.get(visit.vehicle_id)
            if not isinstance(departure, (Decimal, float, int)) or isinstance(
                departure, bool
            ):
                raise ValueError(
                    f"Missing or invalid initial charge in Wh for {visit.vehicle_id!r}."
                )
            departure = Decimal(str(departure))
            if not departure.is_finite() or not 0 <= departure <= capacity:
                raise ValueError(
                    f"Initial charge for {visit.vehicle_id!r} must be within [0, {capacity}] Wh."
                )
        trip_kwh = (departure - arrival) / 1000
        by_stop[visit.stop_id].append(
            (
                visit,
                session,
                trip_kwh,
                float(arrival / capacity),
                departure_target(visit.vehicle_id),
            )
        )

    for stop_id in sorted(set(destinations) - matched):
        warnings.warn(
            f"SUMO stop ID {stop_id!r} matches no stop in {stops}, so its schedule has no visits.",
            stacklevel=2,
        )

    away = (3,) + ("",) * (len(COLUMNS) - 1)
    for stop_id, path in destinations.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(COLUMNS)
            row = 0
            for visit, session, trip_kwh, arrival_soc, target in by_stop[stop_id]:
                writer.writerows(away for _ in range(row, first_incoming[visit]))
                for step in range(first_incoming[visit], visit.first_step):
                    writer.writerow(
                        (
                            2,
                            visit.vehicle_id,
                            "",
                            "",
                            visit.first_step - step,
                            arrival_soc,
                            "",
                            session,
                            "",
                        )
                    )
                row = min(steps, visit.next_step)
                for step in range(visit.first_step, row):
                    first = step == visit.first_step
                    writer.writerow(
                        (
                            1,
                            visit.vehicle_id,
                            visit.next_step - step,
                            target,
                            "",
                            arrival_soc if first else "",
                            # Episodes that start during the visit begin from the recorded arrival SOC.
                            arrival_soc,
                            session,
                            trip_kwh if first else "",
                        )
                    )
            writer.writerows(away for _ in range(row, steps))


def configure_parser(parser):
    """Add the converter arguments to the CityLearn command parser."""
    parser.add_argument("stops", type=Path, help="SUMO --stop-output XML or XML.gz")
    parser.add_argument(
        "battery", type=Path, help="SUMO --battery-output XML or XML.gz"
    )
    parser.add_argument(
        "--initial-charge-wh",
        type=Path,
        required=True,
        metavar="JSON",
        help="JSON object mapping SUMO vehicle IDs to initial stored charge in Wh",
    )
    parser.add_argument(
        "--charger",
        nargs=2,
        action="append",
        required=True,
        metavar=("SUMO_STOP_ID", "CSV"),
        help="Write the schedule of a SUMO parking area or charging station to CSV; repeat for each charger",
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
        type=_decimal,
        default=Decimal(1),
        help="SUMO step length (default: 1 second)",
    )
    parser.add_argument(
        "--required-soc-departure",
        metavar="RATIO_OR_JSON",
        help=(
            "Departure SOC target on every connected row: a ratio in [0, 1], or a JSON "
            "file that maps SUMO vehicle IDs to ratios or null (default: no target). "
            "Without a target, the departure KPIs skip the sessions, and RBCBasicPolicy, "
            "RBCSmartPolicy, RBCCommunityPolicy and "
            "BusinessAsUsualAgent(ev_charge_target='requested') do not charge the EVs"
        ),
    )
    parser.add_argument(
        "--incoming-steps",
        type=int,
        default=0,
        metavar="N",
        help="Mark up to N free rows before each arrival as incoming (default: 0)",
    )
    parser.set_defaults(func=convert_from_cli)


def _json_object(path, description):
    value = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    if not isinstance(value, dict):
        raise ValueError(f"The {description} file must contain a JSON object.")
    return value


def convert_from_cli(
    stops,
    battery,
    initial_charge_wh,
    charger,
    step_seconds,
    steps,
    sumo_step_seconds,
    required_soc_departure,
    incoming_steps,
):
    """Read the JSON inputs and run the converter from the CLI."""
    try:
        destinations = {stop_id: Path(path) for stop_id, path in charger}
        if len(destinations) != len(charger):
            raise ValueError("Each SUMO stop ID may be mapped once.")
        manifests = [initial_charge_wh]
        if required_soc_departure is not None:
            try:
                required_soc_departure = Decimal(required_soc_departure)
            except InvalidOperation:
                required_soc_departure = Path(required_soc_departure)
                manifests.append(required_soc_departure)
        outputs = {path.resolve() for path in destinations.values()}
        if outputs.intersection(path.resolve() for path in manifests):
            raise ValueError(
                "The JSON input files must be distinct from every output file."
            )
        if isinstance(required_soc_departure, Path):
            required_soc_departure = _json_object(
                required_soc_departure, "departure target"
            )
        convert(
            stops,
            battery,
            destinations,
            initial_charge_wh=_json_object(initial_charge_wh, "initial charge"),
            step_seconds=step_seconds,
            steps=steps,
            sumo_step_seconds=sumo_step_seconds,
            required_soc_departure=required_soc_departure,
            incoming_steps=incoming_steps,
        )
    except (OSError, ValueError) as error:
        raise SystemExit(f"citylearn convert_sumo_trace: {error}") from None
