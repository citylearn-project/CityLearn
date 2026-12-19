# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Dataset part of the derived load and PV forecasts, computed once per episode (#494).

The derived forecasts of a building at a future step add the scheduled deferrable-appliance consumption, which
depends on the actions, to a part that depends only on the dataset and on the device definitions: the
non-shiftable load, the electric power of the cooling, heating and DHW demand (through the device COP or
efficiency at the outdoor temperature of that step) and the PV generation. This module computes that second part
for every step of the episode in one pass, with the same operations, in the same order and in the same dtype as
the per-step code in :py:meth:`CityLearnEntityInterfaceService._building_forecast_components_at_step`, so that
each value is identical to it bit for bit.

The arrays are only valid while what they were computed from is unchanged. :py:func:`dataset_key` returns that
state: the identity of the building, of its time series and of its devices, the device parameters that the
conversion reads, the PV size and mode and the step duration. A topology event, a reset, a new episode, an
autosizing or a change of any of those parameters gives a different key, and the arrays are computed again.
A building whose dataset part is not provably constant gets no key and keeps the per-step computation: a
:py:class:`DynamicsBuilding`, whose controlled cooling and heating demand are written into the series during the
episode, and any device, PV or building class other than the base ones, whose conversion may read mutable state.
"""

from typing import Any, Optional, Tuple

import numpy as np

from citylearn.building import Building, DynamicsBuilding
from citylearn.energy_model import ElectricHeater, HeatPump, PV

# Device parameters of these types give double-precision arithmetic in the scalar and in the array code alike.
_PLAIN_NUMBERS = (float, int, np.float64)
_SERIES = (
    ('weather', 'outdoor_dry_bulb_temperature'),
    ('energy_simulation', 'non_shiftable_load'),
    ('energy_simulation', 'cooling_demand'),
    ('energy_simulation', 'heating_demand'),
    ('energy_simulation', 'dhw_demand'),
    ('energy_simulation', 'solar_generation'),
)


def _is_numeric_series(values: Any) -> bool:
    return (
        type(values) is np.ndarray and values.ndim == 1
        and (values.dtype.kind in 'iub' or (values.dtype.kind == 'f' and values.dtype.itemsize <= 8))
    )


def dataset_key(building, step_hours: float) -> Optional[Tuple[tuple, tuple]]:
    """Return ``(key, references)`` of the state the dataset part depends on, or None if it cannot be cached.

    The key holds object identities; `references` holds the objects themselves, so that none of those
    identities can be reused by another object while the key is kept.
    """

    if not isinstance(building, Building) or isinstance(building, DynamicsBuilding) or (
        type(building)._pv_generation_to_control_step is not Building._pv_generation_to_control_step
    ):
        return None

    owners = {'weather': building.weather, 'energy_simulation': building.energy_simulation}
    series = tuple(getattr(owners[owner], name, None) for owner, name in _SERIES)
    if not all(_is_numeric_series(values) for values in series):
        return None

    cooling, heating, dhw, pv = building.cooling_device, building.heating_device, building.dhw_device, building.pv
    if type(cooling) is not HeatPump or type(pv) is not PV:
        return None

    parameters = [cooling.efficiency, cooling.target_cooling_temperature]
    for device in (heating, dhw):
        if type(device) is HeatPump:
            parameters += [device.efficiency, device.target_heating_temperature]
        elif type(device) is ElectricHeater:
            parameters.append(device.efficiency)
        else:
            return None

    if not all(type(value) in _PLAIN_NUMBERS for value in parameters):
        return None

    references = (building, *owners.values(), *series, cooling, heating, dhw, pv)
    key = (
        tuple(id(reference) for reference in references),
        tuple(parameters),
        building.time_step_ratio,
        pv.nominal_power,
        pv.generation_mode,
        pv.seconds_per_time_step,
        step_hours,
    )
    return key, references


def _column(values: np.ndarray, length: int) -> np.ndarray:
    """`values` as float64 over `length` steps; missing and non-finite values are 0.0, as `_safe_index` reads them."""

    column = np.zeros(length, dtype=np.float64)
    count = min(len(values), length)
    column[:count] = values[:count]
    column[~np.isfinite(column)] = 0.0
    return column


def _finite(values: Any, length: int) -> Optional[np.ndarray]:
    values = np.asarray(values)
    if values.shape != (length,) or values.dtype != np.float64:
        return None
    return np.where(np.isfinite(values), values, 0.0)


def _heat_pump_cop_numerator(device: HeatPump, heating: bool) -> float:
    target = device.target_heating_temperature if heating else device.target_cooling_temperature
    return device.efficiency*(target + 273.15)


def dataset_arrays(building, step_hours: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Return the dataset part of the forecasts at every step, or None if it cannot be computed in one pass.

    Returns ``(base_load_kwh, pv_kw)``: the non-shiftable load plus the cooling, heating and DHW electric energy
    in [kWh] per control step, summed in that order, and the absolute PV generation in [kW].

    The array branches of :py:meth:`HeatPump.get_input_power` and :py:meth:`ElectricHeater.get_input_power`
    perform the same operations as their scalar branches, element by element. They differ only when the
    numerator of the COP is zero, at a target temperature of -273.15 C, which is left to the per-step code.
    """

    length = len(building.energy_simulation.non_shiftable_load)
    weather, energy_simulation = building.weather, building.energy_simulation
    cooling_device, heating_device, dhw_device = building.cooling_device, building.heating_device, building.dhw_device

    for device, heating in ((cooling_device, False), (heating_device, True), (dhw_device, True)):
        if type(device) is HeatPump and _heat_pump_cop_numerator(device, heating) == 0.0:
            return None

    ratio = getattr(building, 'time_step_ratio', None)
    ratio = 1.0 if ratio in (None, 0) else float(ratio)
    temperature = _column(weather.outdoor_dry_bulb_temperature, length)
    non_shiftable = _column(energy_simulation.non_shiftable_load, length)*ratio
    cooling_demand = _column(energy_simulation.cooling_demand, length)*ratio
    heating_demand = _column(energy_simulation.heating_demand, length)*ratio
    dhw_demand = _column(energy_simulation.dhw_demand, length)*ratio

    try:
        with np.errstate(all='ignore'):
            cooling = cooling_device.get_input_power(cooling_demand, temperature, heating=False)
            heating = (
                heating_device.get_input_power(heating_demand, temperature, heating=True)
                if type(heating_device) is HeatPump else heating_device.get_input_power(heating_demand)
            )
            dhw = (
                dhw_device.get_input_power(dhw_demand, temperature, heating=True)
                if type(dhw_device) is HeatPump else dhw_device.get_input_power(dhw_demand)
            )
            generation = np.asarray(
                building._pv_generation_to_control_step(_column(energy_simulation.solar_generation, length))
            )
    except Exception:
        return None

    cooling, heating, dhw = (_finite(values, length) for values in (cooling, heating, dhw))
    if cooling is None or heating is None or dhw is None or generation.shape != (length,):
        return None

    base_load = ((non_shiftable + cooling) + heating) + dhw
    generation = generation.astype(np.float64)
    generation[~np.isfinite(generation)] = 0.0
    pv_kw = np.abs(generation)/step_hours
    return base_load, pv_kw
