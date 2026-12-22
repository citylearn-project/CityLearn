# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Exported timestamps of an episode that does not start at row 0 (#616)."""

import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from citylearn.citylearn import CityLearnEnv

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "data" / "datasets"
DATASET = "citylearn_challenge_2022_phase_all_plus_evs"
COLUMNS = ("month", "hour", "minutes", "seconds", "day_type")


def _full_calendar():
    schema = json.loads((DATASETS / DATASET / "schema.json").read_text(encoding="utf-8"))
    path = DATASETS / DATASET / next(iter(schema["buildings"].values()))["energy_simulation"]
    frame = pd.read_csv(path, usecols=lambda column: column in COLUMNS)
    return schema, frame


def test_offset_episode_timestamp_matches_the_full_window_row():
    """Row 168 of an episode that starts there shows the full window's row 168 timestamp."""
    schema, frame = _full_calendar()
    env_full = CityLearnEnv(str(DATASETS / DATASET / "schema.json"), central_agent=True)
    env_full.reset()
    full_first = env_full._get_iso_timestamp()
    env_offset = CityLearnEnv(
        str(DATASETS / DATASET / "schema.json"), central_agent=True, episode_time_steps=[[168, 191]],
    )
    env_offset.reset()
    # The whole dataset's calendar columns are cached for the export clock, not the window's.
    assert getattr(env_offset, "_export_calendar", None) is not None
    assert len(env_offset._export_calendar) > len(env_offset.buildings[0].energy_simulation.month)
    offset_first = env_offset._get_iso_timestamp()
    # The full window starts at 2022-07-31T23:00:00; 168 steps of one hour later is 2022-08-07.
    assert full_first == "2022-07-31T23:00:00"
    assert offset_first == "2022-08-07T23:00:00"
