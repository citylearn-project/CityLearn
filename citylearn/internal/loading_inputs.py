# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Prepare building time-series inputs using the loader's cache and windows."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from citylearn.data import CarbonIntensity, EnergySimulation, Pricing, Weather
from citylearn.internal.shared_series import share_identical_series

if TYPE_CHECKING:
    from citylearn.internal.loading import CityLearnLoadingService


@dataclass(frozen=True)
class BuildingInputs:
    energy_simulation: EnergySimulation
    weather: Weather
    carbon_intensity: CarbonIntensity
    pricing: Pricing
    time_step_ratio: float


def check_time_step_ratio(mode, time_step_ratio, *, source, dataset_seconds_per_time_step, seconds_per_time_step):
    """Refuse a control step that differs from the dataset step unless `mode` is `'compress'`.

    CityLearn reads one data row per control step and does not resample, so a ratio other than 1 would
    run the calendar, prices and schedules at the wrong rate.
    """

    if mode == 'compress' or time_step_ratio is None:
        return

    ratio = float(time_step_ratio)

    if np.isfinite(ratio) and abs(ratio - 1.0) <= 1.0e-9:
        return

    dataset_seconds = 'unknown' if dataset_seconds_per_time_step is None else f'{float(dataset_seconds_per_time_step):g}'
    raise ValueError(
        f'seconds_per_time_step={float(seconds_per_time_step):g} differs from the dataset step of '
        f'{dataset_seconds} s inferred for {source} (time_step_ratio={ratio:g}). '
        'CityLearn reads one data row per control step and does not resample, so this run would advance the '
        'calendar, prices and EV schedules one row per control step while scaling energies by the ratio. Set '
        'seconds_per_time_step to the dataset step, resample the dataset, or pass time_step_ratio_mode='
        "'compress' to keep the CityLearn 3.6.0 behaviour."
    )


def load_building_inputs(loader: "CityLearnLoadingService", building_name, schema,
                         expected_rows, member_window) -> BuildingInputs:
    building_schema = schema['buildings'][building_name]
    seconds_per_time_step = schema['seconds_per_time_step']
    noise_std = building_schema.get('noise_std', 0.0)
    energy_simulation_filepath = os.path.join(schema['root_directory'], building_schema['energy_simulation'])
    energy_simulation = loader._read_member_timeseries(
        schema,
        energy_simulation_filepath,
        expected_rows=expected_rows,
        window=member_window,
        source_label=f'buildings.{building_name}.energy_simulation',
    )
    # The export clock derives global row 0's date from the calendar columns of the whole
    # dataset, not of the loaded window (#616): a window that does not start at row 0 gives
    # too little calendar information, so cache the full file's columns once. A dynamic member
    # file that starts at its activation is not a source for global row 0.
    if (
        getattr(loader.env, '_export_calendar', None) is None
        and not loader._is_member_window_file(schema, energy_simulation_filepath, member_window)
    ):
        full = loader._read_timeseries_dataframe(energy_simulation_filepath)
        columns = [c for c in ('month', 'hour', 'minutes', 'seconds', 'day_type') if c in full.columns]
        if columns:
            loader.env._export_calendar = full[columns]
    energy_simulation = EnergySimulation(
        **loader._dataframe_to_constructor_kwargs(energy_simulation),
        seconds_per_time_step=seconds_per_time_step,
        noise_std=noise_std,
        dataset_seconds_per_time_step=loader.env._time_axis.seconds,
        noise_seed=loader._noise_seed(schema, 'energy:'+building_name),
        noise_start_index=schema['simulation_start_time_step'],
    )
    loader._set_time_step_offset(energy_simulation, schema['simulation_start_time_step'])
    share_identical_series(loader._shared_timeseries_cache, energy_simulation)
    ratios = getattr(energy_simulation, 'time_step_ratios', None) or []
    time_step_ratio = ratios[-1] if len(ratios) > 0 else 1.0
    check_time_step_ratio(
        getattr(loader.env, 'time_step_ratio_mode', 'reject'),
        time_step_ratio,
        source=energy_simulation_filepath,
        dataset_seconds_per_time_step=getattr(energy_simulation, 'dataset_seconds_per_time_step', None),
        seconds_per_time_step=seconds_per_time_step,
    )
    loader._print_time_step_conversion_notice(
        building_name=building_name,
        source=energy_simulation_filepath,
        dataset_seconds_per_time_step=getattr(energy_simulation, 'dataset_seconds_per_time_step', None),
        seconds_per_time_step=seconds_per_time_step,
        time_step_ratio=time_step_ratio,
    )
    weather_filepath = os.path.join(schema['root_directory'], building_schema['weather'])
    weather = loader._load_shared_timeseries(
        Weather,
        schema=schema,
        filepath=weather_filepath,
        expected_rows=expected_rows,
        window=member_window,
        source_label=f'buildings.{building_name}.weather',
        noise_std=noise_std,
    )

    if building_schema.get('carbon_intensity', None) is not None:
        carbon_intensity_filepath = os.path.join(schema['root_directory'], building_schema['carbon_intensity'])
        carbon_intensity = loader._load_shared_timeseries(
            CarbonIntensity,
            schema=schema,
            filepath=carbon_intensity_filepath,
            expected_rows=expected_rows,
            window=member_window,
            source_label=f'buildings.{building_name}.carbon_intensity',
            noise_std=noise_std,
        )
    else:
        carbon_intensity = CarbonIntensity(np.zeros(energy_simulation.hour.shape[0], dtype='float32'), noise_std=noise_std, noise_seed=loader._noise_seed(schema,'carbon:'+building_name), noise_start_index=schema['simulation_start_time_step'])
        loader._set_time_step_offset(carbon_intensity, schema['simulation_start_time_step'])

    if building_schema.get('pricing', None) is not None:
        pricing_filepath = os.path.join(schema['root_directory'], building_schema['pricing'])
        pricing = loader._load_shared_timeseries(
            Pricing,
            schema=schema,
            filepath=pricing_filepath,
            expected_rows=expected_rows,
            window=member_window,
            source_label=f'buildings.{building_name}.pricing',
            noise_std=noise_std,
        )
    else:
        pricing = Pricing(
            np.zeros(energy_simulation.hour.shape[0], dtype='float32'),
            np.zeros(energy_simulation.hour.shape[0], dtype='float32'),
            np.zeros(energy_simulation.hour.shape[0], dtype='float32'),
            np.zeros(energy_simulation.hour.shape[0], dtype='float32'),
            noise_std=noise_std,
            noise_seed=loader._noise_seed(schema,'pricing:'+building_name),
            noise_start_index=schema['simulation_start_time_step'],
        )
        loader._set_time_step_offset(pricing, schema['simulation_start_time_step'])
    return BuildingInputs(energy_simulation, weather, carbon_intensity, pricing,
                          time_step_ratio)
