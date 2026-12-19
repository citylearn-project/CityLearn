# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""The dataset part of the derived forecasts is computed once per episode and equals the per-step code bit for bit (#494)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from citylearn.citylearn import CityLearnEnv
from citylearn.energy_model import ElectricHeater, HeatPump, PV
from citylearn.internal.entity_interface import CityLearnEntityInterfaceService

DATASETS = Path(__file__).resolve().parents[1] / "data/datasets"


def _schema(name: str, **overrides):
    schema = json.loads((DATASETS / name / "schema.json").read_text())
    schema["root_directory"] = str(DATASETS / name)
    schema["interface"] = "entity"
    schema.setdefault("observation_bundles", {})["entity_forecasts_derived"] = True
    schema.update(overrides)
    return schema


def _env(name: str, start: int, steps: int, **overrides) -> CityLearnEnv:
    return CityLearnEnv(
        _schema(name, **overrides), simulation_start_time_step=start, simulation_end_time_step=start + steps - 1,
        episode_time_steps=steps, random_episode_split=False, rolling_episode_split=False, render_mode="none",
    )


def _bits(values):
    return [struct.pack("<d", value) for value in values]


def _reference_metrics(service: CityLearnEntityInterfaceService, building, time_step: int):
    """The building forecasts as the per-step code computes them."""

    length = len(building.energy_simulation.non_shiftable_load)
    metrics = {}
    for label, steps_ahead in service._forecast_step_offsets:
        index = service._derived_forecast_point_index_from_steps(time_step, steps_ahead, length)
        values = service._building_forecast_components_at_step(building, index) if index >= 0 else (0.0, 0.0, 0.0)
        for signal, value in zip(("load", "pv", "net"), values):
            metrics[f"forecast_{signal}_next_{label}_kw"] = value
    return metrics


def _assert_same_metrics(service, building, time_step):
    actual = service._build_derived_forecast_building_metrics(building=building, time_step=time_step)
    expected = _reference_metrics(service, building, time_step)
    assert list(actual) == list(expected)
    assert _bits(actual.values()) == _bits(expected.values())
    assert all(type(value) is float for value in actual.values())


def _assert_dataset_matches_per_step_code(service, building):
    step_hours = service._step_hours()
    dataset = service._forecast_dataset(building, step_hours)
    assert dataset is not None
    for step in range(len(building.energy_simulation.non_shiftable_load)):
        cached = service._forecast_components(building, step, dataset, step_hours, {})
        expected = service._building_forecast_components_at_step(building, step)
        assert _bits(cached) == _bits(expected), (building.name, step, cached, expected)


@pytest.mark.parametrize("name", ["pt_rec_4", "citylearn_challenge_2022_phase_all_plus_evs"])
def test_dataset_part_is_identical_to_the_per_step_code_bit_for_bit(name):
    env = _env(name, 0, 96)
    try:
        env.reset(seed=0)
        service = env._entity_service
        for building in env.buildings:
            _assert_dataset_matches_per_step_code(service, building)
    finally:
        env.close()


def test_dataset_part_is_identical_on_edge_values():
    env = _env("pt_rec_4", 0, 96)
    try:
        env.reset(seed=0)
        service = env._entity_service
        building = env.buildings[0]
        weather, simulation = building.weather, building.energy_simulation
        cooling = building.cooling_device

        # A zero COP denominator, COPs below 0 and above 20, and non-finite inputs.
        temperature = np.array(weather.outdoor_dry_bulb_temperature, dtype="float32")
        temperature[:8] = [cooling.target_cooling_temperature, cooling.target_cooling_temperature + 1.0e-3, -400.0,
                           np.nan, np.inf, -np.inf, 400.0, 0.0]
        weather.outdoor_dry_bulb_temperature = temperature
        for name in ("non_shiftable_load", "cooling_demand", "heating_demand", "dhw_demand", "solar_generation"):
            values = np.array(getattr(simulation, name), dtype="float32")
            values[8:14] = [np.nan, np.inf, -np.inf, -1.0, 1.0e30, 3.0]
            values[:8] = 2.5
            setattr(simulation, name, values)
        _assert_dataset_matches_per_step_code(service, building)

        # An exact heating target, an electric heater for DHW, absolute PV and a time step ratio.
        heater = ElectricHeater(efficiency=0.93, seconds_per_time_step=building.seconds_per_time_step,
                                episode_tracker=building.episode_tracker)
        heater.reset()
        building.dhw_device = heater
        if isinstance(building.heating_device, HeatPump):
            temperature = temperature.copy()
            temperature[20] = building.heating_device.target_heating_temperature
            weather.outdoor_dry_bulb_temperature = temperature
        building.pv.generation_mode = "absolute"
        building.time_step_ratio = 0.5
        _assert_dataset_matches_per_step_code(service, building)
    finally:
        env.close()


def test_dataset_part_is_converted_once_per_episode(monkeypatch):
    calls = {"inside": False, "conversions": 0}
    build = CityLearnEntityInterfaceService._build_derived_forecast_building_metrics

    def counted_build(self, **kwargs):
        calls["inside"] = True
        try:
            return build(self, **kwargs)
        finally:
            calls["inside"] = False

    def counting(method):
        def wrapper(*args, **kwargs):
            if calls["inside"]:
                calls["conversions"] += 1
            return method(*args, **kwargs)
        return wrapper

    monkeypatch.setattr(CityLearnEntityInterfaceService, "_build_derived_forecast_building_metrics", counted_build)
    for cls in (HeatPump, ElectricHeater):
        monkeypatch.setattr(cls, "get_input_power", counting(cls.get_input_power))
    monkeypatch.setattr(PV, "get_generation", counting(PV.get_generation))

    env = _env("pt_rec_4", 0, 48)
    try:
        before_reset = calls["conversions"]
        env.reset(seed=0)
        after_reset = calls["conversions"]
        per_episode = after_reset - before_reset
        assert per_episode > 0
        actions = {"tables": {name: np.zeros(space.shape, dtype="float32")
                              for name, space in env.action_space["tables"].items()}}
        for _ in range(24):
            env.step(actions)
        # The devices convert the whole episode at the first observation; later steps only index the arrays.
        assert calls["conversions"] == after_reset

        env.reset(seed=0)
        assert calls["conversions"] == after_reset + per_episode
    finally:
        env.close()


def test_dataset_part_follows_device_parameters_and_series():
    env = _env("pt_rec_4", 0, 96)
    try:
        env.reset(seed=0)
        actions = {"tables": {name: np.zeros(space.shape, dtype="float32")
                              for name, space in env.action_space["tables"].items()}}
        for _ in range(4):
            env.step(actions)
        service = env._entity_service
        building = max(env.buildings, key=lambda b: float(np.sum(b.energy_simulation.solar_generation)))
        t = env.time_step
        _assert_same_metrics(service, building, t)
        before = service._build_derived_forecast_building_metrics(building=building, time_step=t)
        pv_before = service._forecast_dataset(building, service._step_hours())[1].copy()

        changes = [
            lambda: setattr(building.cooling_device, "efficiency", building.cooling_device.efficiency*1.5),
            lambda: setattr(building.cooling_device, "target_cooling_temperature", 3.0),
            lambda: setattr(building.pv, "nominal_power", building.pv.nominal_power + 2.0),
            lambda: setattr(building.energy_simulation, "solar_generation",
                            np.array(building.energy_simulation.solar_generation)*2.0),
            lambda: setattr(building.energy_simulation, "non_shiftable_load",
                            np.array(building.energy_simulation.non_shiftable_load)*2.0),
            lambda: setattr(building.weather, "outdoor_dry_bulb_temperature",
                            np.array(building.weather.outdoor_dry_bulb_temperature) + 5.0),
        ]
        for change in changes:
            change()
            _assert_same_metrics(service, building, t)

        after = service._build_derived_forecast_building_metrics(building=building, time_step=t)
        assert after["forecast_load_next_1h_kw"] != before["forecast_load_next_1h_kw"]
        assert not np.array_equal(service._forecast_dataset(building, service._step_hours())[1], pv_before)
    finally:
        env.close()


def test_dataset_part_is_recomputed_after_topology_events():
    # The demo removes the PV of a member at step 1600.
    env = _env("citylearn_three_phase_dynamic_topology_demo", 1595, 12)
    try:
        env.reset(seed=0)
        service = env._entity_service
        actions = {"tables": {name: np.zeros(space.shape, dtype="float32")
                              for name, space in env.action_space["tables"].items()}}
        versions = set()
        while not env.terminated:
            env.step(actions)
            versions.add(env.topology_version)
            for building in env.buildings:
                _assert_same_metrics(service, building, env.time_step)
        assert len(versions) > 1
    finally:
        env.close()


def test_dynamics_buildings_keep_the_per_step_computation():
    env = _env("citylearn_challenge_2023_phase_2_local_evaluation", 0, 24)
    try:
        env.reset(seed=0)
        service = env._entity_service
        for building in env.buildings:
            assert service._forecast_dataset(building, service._step_hours()) is None
            _assert_same_metrics(service, building, env.time_step)
    finally:
        env.close()


def test_copies_do_not_share_the_dataset_cache():
    env = _env("pt_rec_4", 0, 24)
    try:
        env.reset(seed=0)
        service = env._entity_service
        assert len(service._forecast_dataset_cache) == len(env.buildings)
        assert service.__getstate__()["_forecast_dataset_cache"] == {}
        service.invalidate()
        assert service._forecast_dataset_cache == {}
    finally:
        env.close()
