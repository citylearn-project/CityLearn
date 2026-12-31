# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Exported timestamps agree with the calendar columns of the data (#460)."""

import datetime
import gzip
import json
import shutil
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from citylearn.citylearn import CityLearnEnv
from citylearn.data import EnergySimulation
from citylearn.internal.loading import CityLearnLoadingService
from citylearn.internal.temporal import calendar_export_origin, shift_clock
from private_access import exported_timestamp

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "data" / "datasets"
COLUMNS = ("month", "hour", "minutes", "seconds", "day_type")
# The Quebec datasets repeat one January-March period three times, so only the first period is one calendar.
REPEATED_PERIODS = {
    "quebec_neighborhood_with_demand_response_set_points": 90,
    "quebec_neighborhood_without_demand_response_set_points": 90,
}


def _calendar(name):
    schema = json.loads((DATASETS / name / "schema.json").read_text(encoding="utf-8"))
    path = DATASETS / name / next(iter(schema["buildings"].values()))["energy_simulation"]
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        names = set(pq.ParquetFile(path).schema.names)
        frame = pd.read_parquet(path, columns=[c for c in COLUMNS if c in names])
    else:
        frame = pd.read_csv(path, usecols=lambda column: column in COLUMNS)
    return schema, frame


@pytest.mark.parametrize("name", sorted(path.name for path in DATASETS.iterdir() if (path / "schema.json").is_file()))
def test_export_clock_of_every_bundled_dataset_agrees_with_its_calendar_columns(name):
    schema, frame = _calendar(name)
    step = float(schema["seconds_per_time_step"])
    simulation = SimpleNamespace(
        **{column: frame[column].to_numpy() if column in frame else None for column in COLUMNS}, time_step_offset=0,
    )
    start_date = schema.get("start_date")
    origin = calendar_export_origin(
        simulation, step, start_date=None if start_date is None else datetime.date.fromisoformat(start_date),
        timezone=schema.get("timezone"),
    )
    # The first year (the first period of the repeated ones): the 2021 dataset has no 29 February in 2016.
    rows = min(len(frame), int(REPEATED_PERIODS.get(name, 365) * 86400 / step))
    for index in np.unique(np.linspace(0, rows - 1, 500).astype(int)):
        stamp = shift_clock(origin, float(index) * step)
        row = frame.iloc[index]
        assert stamp.month == row["month"], (index, stamp)
        assert stamp.hour == (int(row["hour"]) - 1) % 24, (index, stamp)  # hour 1 is 00:00
        if "minutes" in frame:
            assert stamp.minute == row["minutes"], (index, stamp)
        if 1 <= row["day_type"] <= 7:
            assert stamp.isoweekday() == row["day_type"], (index, stamp)


def test_plus_evs_first_row_is_the_same_hour_as_the_other_2022_datasets():
    for path in sorted((DATASETS / "citylearn_challenge_2022_phase_all_plus_evs").glob("Building_*.csv")):
        reference = DATASETS / "citylearn_challenge_2022_phase_all" / path.name
        assert pd.read_csv(path, nrows=2)[["month", "hour", "day_type"]].equals(
            pd.read_csv(reference, nrows=2)[["month", "hour", "day_type"]]
        ), path.name


def _idle_actions(env):
    if env.interface == "entity":
        return {"tables": {k: np.zeros(s.shape, dtype="float32") for k, s in env.action_space["tables"].items()}}
    return [np.zeros(space.shape, dtype="float32") for space in env.action_space]


def _exported_timestamps(tmp_path, dataset, **kwargs):
    env = CityLearnEnv(
        str(DATASETS / dataset / "schema.json"), central_agent=True, render_mode="end",
        render_directory=tmp_path, render_session_name="clock", random_seed=0, **kwargs,
    )
    try:
        env.reset(seed=0)
        while not env.terminated:
            env.step(_idle_actions(env))
        community = next(Path(env.new_folder_path).glob("exported_data_community_ep*.*"))
        frame = pd.read_parquet(community) if community.suffix == ".parquet" else pd.read_csv(community)
        return frame["timestamp"].astype(str).tolist(), env.buildings[0].energy_simulation
    finally:
        env.close()


def test_2022_exports_start_at_the_hour_of_their_first_row(tmp_path):
    stamps, simulation = _exported_timestamps(tmp_path, "citylearn_challenge_2022_phase_all", episode_time_steps=3)
    # Row 0 is month 7, hour 24, day_type 7: 23:00 on a Sunday in July, then midnight on Monday 1 August.
    assert stamps[:2] == ["2022-07-31T23:00:00", "2022-08-01T00:00:00"]
    assert (int(simulation.month[1]), int(simulation.hour[1]), int(simulation.day_type[1])) == (8, 1, 1)


def test_start_date_sets_the_date_but_not_the_time_of_day(tmp_path):
    stamps, _ = _exported_timestamps(
        tmp_path, "citylearn_challenge_2022_phase_all", episode_time_steps=3, start_date="2030-01-01",
    )
    assert stamps[0] == "2030-01-01T23:00:00"


def test_portugal_exports_are_lisbon_civil_time(tmp_path):
    # Global row 17000 is 2023-06-27 02:00 UTC, 03:00 in Lisbon summer time (hour 4).
    stamps, simulation = _exported_timestamps(
        tmp_path, "pt_rec_4", simulation_start_time_step=17000, simulation_end_time_step=17004,
        episode_time_steps=4,
    )
    assert stamps[0] == "2023-06-27T03:00:00+01:00"
    for stamp, hour, minute in zip(stamps, simulation.hour, simulation.minutes):
        local = datetime.datetime.fromisoformat(stamp)
        assert (local.hour, local.minute) == ((int(hour) - 1) % 24, int(minute))


@pytest.mark.parametrize("start_date", [None, "2022-07-31"])
@pytest.mark.parametrize(
    "window",
    [{"episode_time_steps": [[100, 103]]}, {"simulation_start_time_step": 100, "simulation_end_time_step": 103}],
    ids=["episode", "simulation window"],
)
def test_a_row_has_the_same_timestamp_in_every_window(tmp_path, window, start_date):
    stamps, _ = _exported_timestamps(tmp_path, "citylearn_challenge_2022_phase_all", start_date=start_date, **window)
    # Row 0 is 23:00 on 31 July 2022, and row 100 is month 8, hour 4, day_type 5: 03:00 on a Friday (#616).
    assert stamps[:2] == ["2022-08-05T03:00:00", "2022-08-05T04:00:00"]


def _schema(name):
    root = DATASETS / name
    return {**json.loads((root / "schema.json").read_text(encoding="utf-8")), "root_directory": str(root)}


@pytest.fixture
def make_env():
    """Create environments from the name of a bundled dataset or a schema, and close them after the test."""
    environments = []

    def make(source, **options):
        schema = str(DATASETS / source / "schema.json") if isinstance(source, str) else source
        environments.append(CityLearnEnv(schema, central_agent=True, random_seed=0, **options))
        return environments[-1]

    yield make

    for env in environments:
        env.close()


@pytest.mark.parametrize("steps, expected", [
    (0, ["2022-08-05T03:00:00", "2022-07-31T23:00:00"]),
    # `env.render()` after `env.step()` asks for the first timestamp of an episode at its second time step.
    (1, ["2022-08-05T04:00:00", "2022-08-01T00:00:00"]),
])
def test_the_first_episode_does_not_set_the_clock_of_later_ones(make_env, steps, expected):
    env = make_env("citylearn_challenge_2022_phase_all", episode_time_steps=[[100, 103], [0, 3]])
    stamps = []
    for _ in range(2):
        env.reset()
        for _ in range(steps):
            env.step(_idle_actions(env))
        stamps.append(exported_timestamp(env))
    assert stamps == expected
    assert env.render_start_date == datetime.date(2022, 7, 31)


def test_a_short_simulation_window_has_the_date_of_the_whole_data(make_env):
    env = make_env("citylearn_challenge_2020_climate_zone_1", simulation_end_time_step=23)
    env.reset()
    # Row 0 is a Monday in January, as in 2018 and 2024. The first row of month 3 shows that the year has no
    # 29 February, so it is 2018.
    assert exported_timestamp(env) == "2018-01-01T00:00:00"


def _reset_without_the_files(make_env, tmp_path, dataset, changes=None, **options):
    """Load the second building of a copy of a dataset, delete the copy and reset the environment."""
    root = tmp_path / "dataset"
    shutil.copytree(DATASETS / dataset, root)
    schema = {**_schema(dataset), "root_directory": str(root), **(changes or {})}
    schema["buildings"] = dict(list(schema["buildings"].items())[:2])
    env = make_env(schema, buildings=[1], **options)
    shutil.rmtree(root)
    env.reset()
    return env


@pytest.mark.parametrize("dataset, options, expected", [
    ("citylearn_challenge_2021", {"simulation_end_time_step": 9600}, "2015-01-01T00:00:00"),
    ("citylearn_challenge_2022_phase_all", {"simulation_end_time_step": 0, "start_date": "2022-07-31"},
     "2022-07-31T23:00:00"),
    ("citylearn_challenge_2022_phase_all", {}, "2022-07-31T23:00:00"),
    ("citylearn_challenge_2022_phase_all",
     {"simulation_end_time_step": 8760, "changes": {"terminal_observation_padding": True}}, "2022-07-31T23:00:00"),
], ids=["400 days and one row", "start date", "all rows of one year", "all rows and the padded one"])
def test_the_clock_reads_no_file_if_the_loaded_rows_are_enough(make_env, tmp_path, dataset, options, expected):
    env = _reset_without_the_files(make_env, tmp_path, dataset, **options)
    assert env.render_start_date.isoformat() == expected[:10]
    assert exported_timestamp(env) == expected


@pytest.mark.parametrize("options", [
    {"simulation_end_time_step": 9599},
    {"simulation_start_time_step": 1, "simulation_end_time_step": 9700},
    {"simulation_start_time_step": 1, "start_date": "2015-01-01"},
], ids=["exactly 400 days", "without row 0", "start date without row 0"])
def test_the_clock_names_the_file_that_it_cannot_read(make_env, tmp_path, options):
    env = _reset_without_the_files(make_env, tmp_path, "citylearn_challenge_2021", **options)
    with pytest.raises(FileNotFoundError, match="Building_2.csv"):
        exported_timestamp(env)


def _link(path, target):
    try:
        path.symlink_to(target, target_is_directory=target.is_dir())
    except OSError:
        pytest.skip("this account cannot create symbolic links")


def test_the_clock_refuses_a_file_that_changed_since_loading(make_env, tmp_path):
    root = tmp_path / "dataset"
    shutil.copytree(DATASETS / "citylearn_challenge_2022_phase_all", root)
    schema = {**_schema("citylearn_challenge_2022_phase_all"), "root_directory": str(root)}
    env = make_env(schema, buildings=[0], simulation_end_time_step=100)
    env.reset()
    path = root / "Building_1.csv"
    pd.read_csv(path).iloc[1000:].to_csv(path, index=False)
    with pytest.raises(ValueError, match="Building_1.csv changed since loading"):
        exported_timestamp(env)


def test_the_clock_refuses_a_link_that_leads_to_another_file(make_env, tmp_path):
    root = tmp_path / "link"
    _link(root, DATASETS / "citylearn_challenge_2022_phase_all")
    schema = {**_schema("citylearn_challenge_2022_phase_all"), "root_directory": str(root)}
    env = make_env(schema, buildings=[0], simulation_end_time_step=100)
    env.reset()
    root.unlink()
    _link(root, DATASETS / "citylearn_challenge_2020_climate_zone_1")
    with pytest.raises(ValueError, match="Building_1.csv changed since loading"):
        exported_timestamp(env)


@pytest.fixture
def reads(monkeypatch):
    """Record the name and the number of rows of each file that the clock reads."""
    read = []
    read_columns = CityLearnLoadingService.read_columns

    def record(service, filepath, columns, rows=None):
        frame = read_columns(service, filepath, columns, rows)
        read.append((Path(filepath).name, len(frame)))
        return frame

    monkeypatch.setattr(CityLearnLoadingService, "read_columns", record)
    return read


@pytest.mark.parametrize("start_date, rows", [(None, 400 * 24 + 1), ("2015-01-01", 1)])
def test_the_clock_reads_the_rows_that_it_needs_once(make_env, reads, start_date, rows):
    env = make_env(
        "citylearn_challenge_2021", start_date=start_date, simulation_start_time_step=100,
        episode_time_steps=[[100, 103], [200, 203]],
    )
    assert reads == []
    for expected in ("2015-01-05T04:00:00", "2015-01-09T08:00:00"):
        env.reset()
        assert exported_timestamp(env) == expected
    assert reads == [("Building_1.csv", rows)]


@pytest.mark.parametrize("changes", [
    {},
    {"topology_mode": "dynamic", "interface": "entity", "terminal_observation_padding": True,
     "simulation_end_time_step": 8760},
], ids=["static topology", "dynamic topology and the padded row"])
@pytest.mark.parametrize("suffix", [".csv", ".CSV", ".parquet"])
def test_an_export_of_all_rows_does_not_read_the_file_again(make_env, tmp_path, reads, suffix, changes):
    if suffix == ".parquet":
        pytest.importorskip("pyarrow")
    schema = {**_schema("citylearn_challenge_2022_phase_all"), **changes}
    building = next(iter(schema["buildings"].values()))
    frame = pd.read_csv(Path(schema["root_directory"]) / building["energy_simulation"])
    building["energy_simulation"] = str(tmp_path / f"building{suffix}")
    (frame.to_parquet if suffix == ".parquet" else frame.to_csv)(building["energy_simulation"], index=False)
    env = make_env(schema, buildings=[0], render_mode="end", render_directory=tmp_path / "exports")
    env.reset()
    assert (exported_timestamp(env), reads) == ("2022-07-31T23:00:00", [])


def _with_edited_file(path, edit):
    """Schema of a dataset of 2018 whose first building reads an edited copy of its file."""
    schema = _schema("citylearn_challenge_2020_climate_zone_1")
    building = next(iter(schema["buildings"].values()))
    frame = pd.read_csv(Path(schema["root_directory"]) / building["energy_simulation"])
    path.write_bytes(edit(frame.to_csv(index=False, lineterminator="\n").encode()))
    building["energy_simulation"] = str(path)
    return schema


@pytest.mark.parametrize("name, edit", [
    ("building.csv.gz", gzip.compress),
    ("building.csv", lambda data: data.replace(b"\n", b"\r")),
    ("building.csv", lambda data: data.replace(b"\n", b"\r").replace(b"\r", b"\n", 1)),
    ("building.csv", lambda data: data + b"\n"),
], ids=["compressed", "old Mac line ends", "old Mac line ends after the header", "blank line"])
def test_a_wrong_number_of_lines_does_not_change_the_date(make_env, tmp_path, reads, name, edit):
    env = make_env(_with_edited_file(tmp_path / name, edit), buildings=[0], simulation_end_time_step=1000)
    # The loaded rows end before March, so they do not show that the year has no 29 February.
    assert (exported_timestamp(env), reads) == ("2018-01-01T00:00:00", [(name, 8760)])


def test_the_line_breaks_of_a_compressed_file_are_not_its_rows(make_env, tmp_path):
    path = tmp_path / "building.csv.gz"
    schema = _with_edited_file(path, gzip.compress)
    line_breaks = path.read_bytes().count(b"\n")
    for rows in (line_breaks - 1, line_breaks):
        env = make_env(schema, buildings=[0], simulation_end_time_step=rows - 1)
        assert exported_timestamp(env) == "2018-01-01T00:00:00"


@pytest.mark.parametrize("first, last, options", [
    # The padded row is in March, although 29 February 2024 follows the data.
    ("2023-12-01", "2024-02-28", {}),
    ("2023-12-01", "2024-02-28", {"blank_line": b"\n"}),
    # Only the last day shows whether the data are of a leap year.
    ("2019-12-01", "2020-02-29", {}),
    # Hour 0 is read as hour 24, which starts at 23:00.
    ("2022-11-30 23:00", "2023-02-28", {"hour_24": 0}),
    # The first 400 days give the date, in a complete run, too.
    ("2017-01-01", "2020-12-31", {"step": 86400, "date": "2023-01-01"}),
    # A holiday has no weekday, so a later day gives it.
    ("2022-01-01", "2022-12-31", {"holidays": 2}),
    ("2021-01-15", "2021-12-31", {"holidays": 1, "step": 43200}),
    ("2021-01-15", "2021-12-31", {"holidays": 1, "step": 86400}),
    # Without a weekday, the latest year with the same months is taken.
    ("2021-01-01", "2021-12-31", {"holidays": 365, "step": 86400, "date": "2023-01-01"}),
], ids=[
    "28 February", "28 February and a blank line", "29 February", "hour 24 written as 0", "four years",
    "holidays on the first two days", "12-hour steps", "daily steps", "only holidays",
])
def test_every_window_has_the_date_of_the_data(make_env, tmp_path, first, last, options):
    schema = _schema("citylearn_challenge_2022_phase_all")
    root = Path(schema["root_directory"])
    name, building = next(iter(schema["buildings"].items()))
    step = options.get("step", 3600)
    dates = pd.date_range(first, f"{last} 23:00", freq=f"{step}s")
    hour = np.where(dates.hour == 23, options.get("hour_24", 24), dates.hour + 1)
    day_type = np.where(np.arange(len(dates)) * step < 86400 * options.get("holidays", 0), 8, dates.day_of_week + 1)
    for key in ("energy_simulation", "weather", "carbon_intensity", "pricing"):
        frame = pd.read_csv(root / building[key], nrows=len(dates))
        if key == "energy_simulation":
            frame = frame.assign(month=dates.month, hour=hour, day_type=day_type)
        text = frame.to_csv(index=False, lineterminator="\n").encode()
        (tmp_path / building[key]).write_bytes(text + options.get("blank_line", b""))
    schema.update(
        root_directory=str(tmp_path), buildings={name: building}, seconds_per_time_step=step,
        terminal_observation_padding=True,
    )
    # The first window has the padded row.
    windows = [(0, len(dates)), (0, len(dates) - 1), (0, 100), (200, 300)]
    envs = [make_env(schema, simulation_start_time_step=a, simulation_end_time_step=b) for a, b in windows]
    envs.append(make_env(schema, buildings=envs[0].buildings, simulation_end_time_step=len(dates)))
    assert [str(env.render_start_date) for env in envs] == [options.get("date", first[:10])] * 5


def test_an_energy_simulation_of_the_user_gives_the_clock(make_env, reads):
    env = make_env("citylearn_challenge_2022_phase_all")
    loaded = env.buildings[0].energy_simulation
    names = [
        "month", "hour", "day_type", "indoor_dry_bulb_temperature", "non_shiftable_load", "dhw_demand",
        "cooling_demand", "heating_demand", "solar_generation",
    ]
    env.buildings[0].energy_simulation = EnergySimulation(**{name: getattr(loaded, name) for name in names})
    assert (exported_timestamp(env), reads) == ("2022-07-31T23:00:00", [])


def test_the_clock_reads_the_file_if_the_building_has_no_hours(make_env):
    env = make_env("citylearn_challenge_2022_phase_all")
    env.buildings[0].energy_simulation.hour = None
    assert exported_timestamp(env) == "2022-07-31T23:00:00"


def test_a_blank_hour_in_a_complete_run_does_not_change_the_date(make_env):
    env = make_env("citylearn_challenge_2022_phase_all")
    # CityLearn does not check the cells of a complete run. It loads a blank one as the lowest integer.
    hour = env.buildings[0].energy_simulation.hour.copy()
    hour[-1] = np.iinfo(hour.dtype).min
    env.buildings[0].energy_simulation.hour = hour
    assert exported_timestamp(env) == "2022-07-31T23:00:00"


@pytest.mark.parametrize("hour", [None, np.array([], dtype="int32")], ids=["no column", "no rows"])
def test_building_objects_without_hours_start_at_the_default_date(make_env, hour):
    name = "citylearn_challenge_2022_phase_all"
    env = make_env(name, buildings=make_env(name).buildings)
    env.buildings[0].energy_simulation.hour = hour
    assert env.render_start_date == datetime.date(2024, 1, 1)
    assert exported_timestamp(env) == "2024-01-01T00:00:00"


def test_an_environment_that_exports_needs_no_file_after_its_creation(make_env, tmp_path):
    env = _reset_without_the_files(
        make_env, tmp_path, "citylearn_challenge_2021", simulation_start_time_step=100, simulation_end_time_step=103,
        render_mode="end", render_directory=tmp_path / "exports",
    )
    assert exported_timestamp(env) == "2015-01-05T04:00:00"


def _env_after_row_100(make_env, path, write, edit=lambda frame: frame, **options):
    """Environment that loads rows 100 to 103 of a dataset, with an edited copy of its first building file."""
    schema = _schema("citylearn_challenge_2022_phase_all")
    building = next(iter(schema["buildings"].values()))
    write(edit(pd.read_csv(Path(schema["root_directory"]) / building["energy_simulation"])), path)
    building["energy_simulation"] = str(path)
    env = make_env(schema, buildings=[0], simulation_start_time_step=100, simulation_end_time_step=103, **options)
    env.reset()
    return env


def _with_cell(frame, row, column, value):
    frame[column] = pd.Series(frame.get(column, 0), index=frame.index, dtype=object)
    frame.loc[row, column] = value
    return frame


@pytest.mark.parametrize("start_date, row, column, value, message", [
    (None, 500, "month", "July", "building.csv: month is 'July' in row 500"),
    (None, 500, "hour", "inf", "building.csv: hour is 'inf' in row 500"),
    (None, 500, "month", None, "building.csv: month is 'nan' in row 500"),
    (None, 0, "day_type", None, "building.csv: day_type is 'nan' in row 0"),
    # A holiday has no weekday, so the clock needs the next row, too.
    (None, slice(0, 1), "day_type", [8, None], "building.csv: day_type is 'nan' in row 1"),
    ("2022-07-31", 0, "hour", None, "building.csv: hour is 'nan' in row 0"),
    (None, 0, "minutes", None, "building.csv: minutes is 'nan' in row 0"),
])
def test_the_clock_names_a_cell_that_is_not_a_number(make_env, tmp_path, start_date, row, column, value, message):
    edit = partial(_with_cell, row=row, column=column, value=value)
    write = partial(pd.DataFrame.to_csv, index=False)
    env = _env_after_row_100(make_env, tmp_path / "building.csv", write, edit, start_date=start_date)
    with pytest.raises(ValueError, match=message):
        exported_timestamp(env)


def test_the_clock_counts_the_rows_of_a_parquet_file_from_its_start(make_env, tmp_path):
    pytest.importorskip("pyarrow")

    def write(frame, path):
        frame.set_index(frame.index + 9000).to_parquet(path)

    edit = partial(_with_cell, row=500, column="month", value=np.nan)
    env = _env_after_row_100(make_env, tmp_path / "building.parquet", write, edit)
    with pytest.raises(ValueError, match="building.parquet: month is 'nan' in row 500"):
        exported_timestamp(env)


@pytest.mark.parametrize("start_date, column", [
    (None, "month"), (None, "hour"), (None, "day_type"), ("2022-07-31", "hour"),
])
def test_the_clock_names_a_missing_column(make_env, tmp_path, start_date, column):
    schema = _schema("citylearn_three_phase_dynamic_topology_demo")
    # The first building has a row for every time step, so its file gives the calendar. The simulation does not load it.
    building = next(iter(schema["buildings"].values()))
    frame = pd.read_csv(Path(schema["root_directory"]) / building["energy_simulation"])
    building["energy_simulation"] = str(tmp_path / "building.csv")
    frame.drop(columns=column).to_csv(building["energy_simulation"], index=False)
    env = make_env(schema, buildings=[1], simulation_end_time_step=10, start_date=start_date)
    with pytest.raises(ValueError, match=f"building.csv has no column '{column}'"):
        exported_timestamp(env)


@pytest.mark.parametrize("start_date, row, column", [
    (None, 1, "day_type"), (None, 1, "minutes"), ("2022-07-31", 0, "day_type"), ("2022-07-31", 0, "month"),
    ("2022-07-31", 1, "hour"),
])
def test_the_clock_ignores_the_cells_that_it_does_not_need(make_env, tmp_path, start_date, row, column):
    edit = partial(_with_cell, row=row, column=column, value="unknown")
    write = partial(pd.DataFrame.to_csv, index=False)
    env = _env_after_row_100(make_env, tmp_path / "building.csv", write, edit, start_date=start_date)
    assert exported_timestamp(env) == "2022-08-05T03:00:00"


@pytest.mark.parametrize("length, expected", [
    (3, {"month": [1, 2], "hour": [4, 5]}), (0, {"month": [], "hour": []}),
], ids=["three rows", "no rows"])
@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_read_columns_reads_the_named_columns_of_the_first_rows(tmp_path, suffix, length, expected):
    if suffix == ".parquet":
        pytest.importorskip("pyarrow")
    path = tmp_path / f"building{suffix}"
    frame = pd.DataFrame({"month": [1, 2, 3], "non_shiftable_load": [0.1, 0.2, 0.3], "hour": [4, 5, 6]})[:length]
    (frame.to_csv if suffix == ".csv" else frame.to_parquet)(path, index=False)
    read = CityLearnLoadingService(None).read_columns(path, ("month", "hour", "minutes"), rows=2)
    assert read.to_dict("list") == expected


@pytest.mark.parametrize("linked", [False, True], ids=["file", "link to a file without a suffix"])
def test_the_clock_reads_the_start_of_a_parquet_file(make_env, tmp_path, linked):
    pytest.importorskip("pyarrow")

    def write(frame, path):
        target = tmp_path / "0123abcd" if linked else path
        frame.to_parquet(target, index=False)
        if linked:
            _link(path, target)

    env = _env_after_row_100(make_env, tmp_path / "building.parquet", write)
    assert exported_timestamp(env) == "2022-08-05T03:00:00"


@pytest.mark.parametrize("start_date", [None, "2022-07-31"])
@pytest.mark.parametrize("rows_per_hour, calendar, expected", [
    # The files have no `minutes` column, so row 0 is taken as the start of its hour.
    (4, {}, ["2022-07-31T23:00:00", "2022-08-01T00:15:00"]),
    (1, {"minutes": 30, "seconds": 15}, ["2022-07-31T23:30:15", "2022-08-01T04:30:15"]),
    # CityLearn uses whole hours.
    (1, {"hour": lambda frame: frame["hour"] + 0.75}, ["2022-07-31T23:00:00", "2022-08-01T04:00:00"]),
    # The `hour` column skips one hour at row 4. Without `timezone`, a timestamp counts the elapsed time.
    (1, {"hour": lambda frame: (frame["hour"] - 1 + (frame.index >= 4)) % 24 + 1},
     ["2022-07-31T23:00:00", "2022-08-01T04:00:00"]),
], ids=["15-minute steps without minutes", "row 0 within an hour", "hours with a fraction", "daylight-saving change"])
def test_the_time_of_day_is_the_same_for_every_window(
    make_env, tmp_path, rows_per_hour, calendar, expected, start_date,
):
    schema = _schema("citylearn_challenge_2022_phase_all")
    root = Path(schema["root_directory"])
    name, building = next(iter(schema["buildings"].items()))
    for key in ("energy_simulation", "weather", "carbon_intensity", "pricing"):
        frame = pd.read_csv(root / building[key], nrows=48).assign(**calendar if key == "energy_simulation" else {})
        frame.loc[frame.index.repeat(rows_per_hour)].to_csv(tmp_path / building[key], index=False)
    schema.update(
        root_directory=str(tmp_path), seconds_per_time_step=3600 // rows_per_hour, buildings={name: building},
    )
    stamps = []
    for start in (0, 5):
        env = make_env(
            schema, start_date=start_date, simulation_start_time_step=start, simulation_end_time_step=start + 3,
        )
        env.reset()
        stamps.append(exported_timestamp(env))
    assert stamps == expected


@pytest.mark.parametrize("location", ["relative path", "URL"])
def test_the_clock_finds_the_file_of_the_building(make_env, tmp_path, monkeypatch, location):
    name = "citylearn_challenge_2022_phase_all"
    root = name if location == "relative path" else (DATASETS / name).as_uri()
    monkeypatch.chdir(DATASETS)
    env = make_env(
        {**_schema(name), "root_directory": root}, buildings=[0], simulation_start_time_step=100,
        simulation_end_time_step=103,
    )
    monkeypatch.chdir(tmp_path)
    env.reset()
    assert exported_timestamp(env) == "2022-08-05T03:00:00"


@pytest.mark.parametrize("window, start_date", [
    ({}, None),
    # The rows of a part of the data may not fix the date.
    ({"simulation_start_time_step": 90, "simulation_end_time_step": 200}, "2022-07-31"),
], ids=["all rows", "a part of the rows"])
def test_building_objects_have_one_clock_for_all_episodes(make_env, window, start_date):
    name = "citylearn_challenge_2022_phase_all"
    env = make_env(
        name, buildings=make_env(name, **window).buildings, start_date=start_date,
        episode_time_steps=[[124, 127], [100, 103]], **window,
    )
    stamps = []
    for _ in range(2):
        env.reset()
        stamps.append(exported_timestamp(env))
    assert stamps == ["2022-08-06T03:00:00", "2022-08-05T03:00:00"]


@pytest.mark.parametrize("start_date", [None, "2022-07-31"])
@pytest.mark.parametrize("buildings", [None, ["Building_18"]], ids=["all buildings", "only the later member"])
@pytest.mark.parametrize("start, expected", [
    # Row 990 is 41 days and 6 hours after row 0.
    (0, "2022-07-31T23:00:00"), (990, "2022-09-11T05:00:00"), (1005, "2022-09-11T20:00:00"),
])
def test_the_clock_does_not_come_from_a_member_that_joins_later(make_env, start, expected, buildings, start_date):
    schema = _schema("citylearn_three_phase_dynamic_topology_demo")
    # Building_18 joins at step 1000 and its file starts there. It is the first building of this schema.
    schema["topology_events"] = [
        {"id": "join", "time_step": 1000, "operation": "add_member", "target_member_id": "Building_18"},
    ]
    schema["buildings"] = {"Building_18": schema["buildings"].pop("Building_18"), **schema["buildings"]}
    env = make_env(
        schema, buildings=buildings, simulation_start_time_step=start, simulation_end_time_step=start + 10,
        start_date=start_date,
    )
    env.reset()
    assert exported_timestamp(env) == expected


def test_the_clock_skips_a_building_without_a_file(make_env):
    schema = _schema("citylearn_three_phase_dynamic_topology_demo")
    next(iter(schema["buildings"].values()))["energy_simulation"] = "missing.csv"
    env = make_env(schema, buildings=[1], simulation_start_time_step=100, simulation_end_time_step=103)
    env.reset()
    assert exported_timestamp(env) == "2022-08-05T03:00:00"


def test_the_clock_stays_after_all_members_have_left(make_env):
    schema = _schema("citylearn_three_phase_dynamic_topology_demo")
    schema["buildings"] = {"Building_1": schema["buildings"]["Building_1"]}
    schema["topology_events"] = [
        {"id": "leave", "time_step": 2, "operation": "remove_member", "target_member_id": "Building_1"},
    ]
    env = make_env(schema, simulation_end_time_step=3)
    env.reset()
    for _ in range(2):
        env.step(_idle_actions(env))
    assert env.buildings == []
    assert (exported_timestamp(env), env.render_start_date) == ("2022-08-01T01:00:00", datetime.date(2022, 7, 31))


@pytest.mark.parametrize("buildings", [None, ["Building_18"], [17, 0]])
def test_every_selection_of_buildings_has_the_same_clock(make_env, buildings):
    pytest.importorskip("pyarrow")
    # The file of Building_18 has a row for every time step, and its calendar starts on another date.
    env = make_env(
        "citylearn_three_phase_dynamic_assets_only_demo_15s_parquet", buildings=buildings, simulation_end_time_step=3,
    )
    env.reset()
    assert exported_timestamp(env) == "2022-07-31T23:00:00"


@pytest.mark.parametrize("options, expected", [
    ({"simulation_start_time_step": 100, "simulation_end_time_step": 103}, "2022-08-05T03:00:00+00:00"),
    ({"simulation_end_time_step": 3, "start_date": "2021-07-31"}, "2021-07-31T23:00:00"),
], ids=["calendar file", "start date"])
def test_a_calendar_file_gives_the_timestamps_unless_a_start_date_is_passed(make_env, tmp_path, options, expected):
    path = tmp_path / "calendar.csv"
    stamps = pd.date_range("2022-07-31T23:00", periods=8760, freq="h").strftime("%Y-%m-%dT%H:%M:%SZ")
    pd.DataFrame({"time_step": range(8760), "timestamp_utc": stamps}).to_csv(path, index=False)
    env = _reset_without_the_files(
        make_env, tmp_path, "citylearn_challenge_2022_phase_all", {"time_axis": {"calendar_file": str(path)}},
        **options,
    )
    assert exported_timestamp(env) == expected
