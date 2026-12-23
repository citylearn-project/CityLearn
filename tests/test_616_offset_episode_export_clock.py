# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Exported timestamps of an episode that does not start at row 0 (#616)."""

import json
import shutil

import pandas as pd
import pytest

from citylearn.internal.loading import CityLearnLoadingService
from test_export_clock import DATASETS, _exported_timestamps

DATASET = "citylearn_challenge_2022_phase_all_plus_evs"


@pytest.mark.parametrize("window", [
    {},
    {"simulation_start_time_step": 168, "simulation_end_time_step": 191},
], ids=["offset-episode", "offset-simulation-window"])
def test_offset_episode_timestamp_matches_the_full_window_row(tmp_path, window):
    """Row 168 has the same exported timestamp even if the loaded data starts there."""
    stamps, _ = _exported_timestamps(
        tmp_path, DATASET, episode_time_steps=[[168, 191]], **window,
    )
    # The dataset starts at 2022-07-31T23:00:00; row 168 is seven days later.
    assert stamps[0] == "2022-08-07T23:00:00"
    assert stamps[1] == "2022-08-08T00:00:00"


def test_unwindowed_calendar_read_failure_is_not_silenced(tmp_path, monkeypatch):
    """A failed calendar read must not quietly restore window-derived timestamps."""
    read = CityLearnLoadingService._read_timeseries_dataframe

    def read_with_failure(self, filepath, **kwargs):
        if str(filepath).endswith("Building_1.csv") and kwargs.get("end_time_step") is None:
            raise OSError("calendar read failed")
        return read(self, filepath, **kwargs)

    monkeypatch.setattr(CityLearnLoadingService, "_read_timeseries_dataframe", read_with_failure)
    with pytest.raises(OSError, match="calendar read failed"):
        _exported_timestamps(
            tmp_path, DATASET, simulation_start_time_step=168, simulation_end_time_step=191,
            episode_time_steps=[[168, 191]],
        )


def test_offset_simulation_window_reads_full_parquet_calendar(tmp_path):
    """The unwindowed calendar read also works for Parquet building inputs."""
    dataset = tmp_path / DATASET
    shutil.copytree(DATASETS / DATASET, dataset)
    schema_path = dataset / "schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    building = next(iter(schema["buildings"].values()))
    csv_path = dataset / building["energy_simulation"]
    parquet_path = csv_path.with_suffix(".parquet")
    pd.read_csv(csv_path).to_parquet(parquet_path, index=False)
    building["energy_simulation"] = parquet_path.name
    schema_path.write_text(json.dumps(schema), encoding="utf-8")

    stamps, _ = _exported_timestamps(
        tmp_path, dataset, simulation_start_time_step=168, simulation_end_time_step=191,
        episode_time_steps=[[168, 191]],
    )
    assert stamps[:2] == ["2022-08-07T23:00:00", "2022-08-08T00:00:00"]
