from array import array
import logging
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
import numpy as np
from citylearn.internal.scalars import as_float, clip_scalar
import pandas as pd
try:
    from PySAM import Pvwattsv8
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    Pvwattsv8 = None
from citylearn.base import Environment, EpisodeTracker as EpisodeTracker
from citylearn.data import (
    DataSet,
    ZERO_DIVISION_PLACEHOLDER,
    DeferrableApplianceSimulation,
    EnergySimulation as EnergySimulation,
    EscalatorSimulation,
    WashingMachineSimulation,
)
from citylearn.internal.units import (
    power_kw_to_energy_kwh,
    seconds_to_hours,
    to_dataset_resolution_energy,
)
from citylearn.internal.deferrable_cycles import CycleIndex

LOGGER = logging.getLogger(__name__)

# Zero-size devices stand in for absent equipment. Without a seed, each would draw one from Python's
# global `random`, so its (unused) random parameters changed between constructions and building an
# env advanced the caller's random stream.
PLACEHOLDER_DEVICE_RANDOM_SEED = 0

_NP_FLOAT32 = np.float32
_NP_FLOAT64 = np.float64
_FAST_SCALAR_TYPES = (float, int, _NP_FLOAT32, _NP_FLOAT64)


def _require_finite_energy(energy: float, device) -> None:
    """Reject a NaN or infinite charge request: ``min``/``max`` limits would pass it through."""

    if type(energy) is float:
        if math.isfinite(energy):
            return
        raise ValueError(f'{type(device).__name__}.charge() received non-finite energy {energy!r}.')

    try:
        finite = math.isfinite(float(energy))
    except (TypeError, ValueError):
        return

    if not finite:
        raise ValueError(f'{type(device).__name__}.charge() received non-finite energy {energy!r}.')


class CurveValueError(ValueError):
    """An invalid battery or charger curve. The schema loaders prefix the message with the attribute path."""


def validate_curve(curve: Any, name: str, *, efficiency: bool) -> np.ndarray:
    """Check a ``[[x, y], ...]`` curve and return it as a 2 x N float array.

    The x points must be strictly increasing within [0, 1]. Efficiency values must be in (0, 1] and power
    fractions must be >= 0. Outside its first and last x points a curve keeps its end values.

    Raises
    ------
    CurveValueError
        If the curve does not satisfy these rules. The message starts with `name`.
    """

    try:
        points = np.array(curve, dtype=float)
    except (TypeError, ValueError):
        raise CurveValueError(f'{name} must be a list of [x, y] points, got {curve!r}.') from None

    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < 2:
        raise CurveValueError(f'{name} must be a list of at least two [x, y] points, got {curve!r}.')

    if not np.all(np.isfinite(points)):
        raise CurveValueError(f'{name} must contain finite numbers, got {curve!r}.')

    x, y = points[:, 0], points[:, 1]

    if np.any(np.diff(x) <= 0.0):
        raise CurveValueError(f'{name} x points must be strictly increasing, got {x.tolist()}.')

    if x[0] < 0.0 or x[-1] > 1.0:
        raise CurveValueError(f'{name} x points must be within [0, 1], got {x.tolist()}.')

    if efficiency and (np.any(y <= 0.0) or np.any(y > 1.0)):
        raise CurveValueError(f'{name} efficiencies must be in (0, 1], got {y.tolist()}.')

    if not efficiency and np.any(y < 0.0):
        raise CurveValueError(f'{name} power fractions must be >= 0, got {y.tolist()}.')

    return points.T


def _interpolate_clamped(curve: np.ndarray, x: float) -> float:
    """Linear interpolation of a 2 x N curve, held at its end values outside its x range, as `np.interp` does."""

    if type(curve) is np.ndarray and curve.ndim == 2 and curve.shape[0] == 2 and curve.dtype == _NP_FLOAT64:
        n = curve.shape[1]
        if n >= 2:
            x_first = curve.item(0, 0)
            x_last = curve.item(0, n - 1)
            x_clamped = x if type(x) is float else float(x)
            if x_clamped < x_first:
                x_clamped = x_first
            if x_clamped > x_last:
                x_clamped = x_last
            monotonic = True
            if n == 2:
                idx = 0
                monotonic = x_first <= x_last
            elif n <= 16:
                idx = 0
                last = n - 2
                prev_x = x_first
                for i in range(1, n):
                    cur_x = curve.item(0, i)
                    if cur_x < prev_x:
                        monotonic = False
                        break
                    prev_x = cur_x
                if monotonic:
                    while idx < last and x_clamped > curve.item(0, idx + 1):
                        idx += 1
            else:
                idx = min(n - 2, max(0, int(np.searchsorted(curve[0], x_clamped, side='left')) - 1))
            if monotonic:
                x0 = curve.item(0, idx)
                x1 = curve.item(0, idx + 1)
                if x1 != x0:
                    y0 = curve.item(1, idx)
                    y1 = curve.item(1, idx + 1)
                    return np.float64(y0 + (y1 - y0) * (x_clamped - x0) / (x1 - x0))

    curve_x = curve[0]
    curve_y = curve[1]
    x = min(max(x, float(curve_x[0])), float(curve_x[-1]))
    idx = min(len(curve_x) - 2, max(0, int(np.searchsorted(curve_x, x, side='left')) - 1))

    return curve_y[idx] + (curve_y[idx + 1] - curve_y[idx])*(x - curve_x[idx])/(curve_x[idx + 1] - curve_x[idx])


def _remaining_step_budget(budget: float, used: float, other_budget: Optional[float], other_used: float) -> float:
    """Terminal energy a storage device can still move in one direction in the current control step.

    `budget` and `other_budget` are the energies the device moves at its power limit over the whole step
    in this and in the opposite direction (`None`: no limit), and `used` and `other_used` the terminal
    energy already moved in each direction this step. A transfer in one direction takes the share of the
    step its energy is of that direction's budget, so the shares of both directions add up to at most
    one step: ``|E_in|/P_in + |E_out|/P_out <= step duration``. Without transfers in the other direction, this
    is `budget - used`.
    """

    if other_used > 0.0 and other_budget is not None:
        share = min(other_used/other_budget, 1.0) if other_budget > 0.0 else 1.0
        budget = budget*(1.0 - share)

    return max(budget - used, 0.0)


def _available_over_step(available_nominal_power: float, step_hours: float = None) -> float:
    """`available_nominal_power` in [kW], or the energy in [kWh] it delivers over `step_hours` when given."""

    if step_hours is None or available_nominal_power is None:
        return available_nominal_power

    return available_nominal_power*float(step_hours)


class Device(Environment):
    r"""Base device class.

    Parameters
    ----------
    efficiency : Union[float, Tuple[float, float]], default: (0.8, 1.0)
        Technical efficiency. Must be set to > 0.

    Other Parameters
    ----------------
    **kwargs : dict
        Other keyword arguments used to initialize super class.
    """
    
    def __init__(self, efficiency: Union[float, Tuple[float, float]] = None, **kwargs):
        kwargs.pop("dynamics",None)
        kwargs.pop("occupant",None)
        super().__init__(**kwargs)
        self.efficiency = efficiency
        self._autosize_config = None
        self.time_step_ratio = self.time_step_ratio if self.time_step_ratio is not None else 1
       
    @property
    def efficiency(self) -> float:
        """Technical efficiency."""

        return self.__efficiency

    @property
    def autosize_config(self) -> Mapping[str, Union[str, float]]:
        """Reference for configuration parameters used during autosizing."""

        return self._autosize_config

    @efficiency.setter
    def efficiency(self, efficiency: Union[float, Tuple[float, float]]):
        efficiency = self._get_property_value(efficiency, (0.8, 1.0))
        assert efficiency > 0, 'efficiency must be > 0.'
        self.__efficiency = efficiency

    def get_metadata(self) -> Mapping[str, Any]:
        return {
            **super().get_metadata(),
            'efficiency': self.efficiency,
            'autosize_config': self.autosize_config,
        }
    
    def _get_property_value(self, value: Union[float, None, Tuple[float, float]], default_value: Union[float, Tuple[float, float]]):
        """Returns `value` if it is a float or a number in the uniform distribution whose limits are defined by `value`. If `value`
        is `None`, the defalut value is used. Ideal and primarily used for stochastically setting device parameters."""

        if type(value) is float:
            if value == value:
                return value
            return self.numpy_random_state.uniform(*default_value) if isinstance(default_value, tuple) else default_value

        if value is None or math.isnan(value):
            if isinstance(default_value, tuple):
                value = self.numpy_random_state.uniform(*default_value)

            else:
                value = default_value

        else:
            if isinstance(value, tuple):
                value = self.numpy_random_state.uniform(*value)
            
            else:
                pass

        return value

class ElectricDevice(Device):
    r"""Base electric device class.

    Parameters
    ----------
    nominal_power : float, default: 0.0
        Electric device nominal power >= 0.

    Other Parameters
    ----------------
    **kwargs : Any
        Other keyword arguments used to initialize super class.
    """
    
    def __init__(self, nominal_power: float = None, **kwargs: Any):
        super().__init__(**kwargs)
        self.nominal_power = nominal_power

    @property
    def nominal_power(self) -> float:
        r"""Nominal power."""

        return self.__nominal_power
    
    @nominal_power.setter
    def nominal_power(self, nominal_power: float):
        nominal_power = 0.0 if nominal_power is None else nominal_power
        assert nominal_power >= 0, 'nominal_power must be >= 0.'
        self.__nominal_power = nominal_power

    def _electricity_consumption_ratio(self) -> float:
        ratio = self.time_step_ratio
        if ratio is None:
            return 1.0
        return ratio if type(ratio) is float else float(ratio)

    def _scale_electricity_consumption(self, values: np.ndarray) -> np.ndarray:
        ratio = self._electricity_consumption_ratio()

        if ratio == 1.0:
            return values

        return values * ratio

    @property
    def electricity_consumption(self) -> np.ndarray:
        r"""Electricity consumption time series [kWh]."""

        return self._scale_electricity_consumption(self.__electricity_consumption)

    def electricity_consumption_at(self, time_step: int = None):
        r"""`electricity_consumption` at a non-negative `time_step` (default: current) [kWh].

        Scales only that element instead of the whole time series, with the same result.
        """

        time_step = self.time_step if time_step is None else time_step
        if (
            type(time_step) is int
            and time_step >= 0
            and type(self)._scale_electricity_consumption is _BASE_SCALE_ELECTRICITY_CONSUMPTION
            and '_scale_electricity_consumption' not in getattr(self, '__dict__', ())
            and self._electricity_consumption_ratio() == 1.0
        ):
            return self.__electricity_consumption[time_step]
        return self._scale_electricity_consumption(self.__electricity_consumption[time_step:time_step + 1])[0]

    @property
    def available_nominal_power(self) -> float:
        r"""Difference between `nominal_power` and the average power drawn so far at current `time_step`, in [kW].

        `electricity_consumption` is control-step energy in [kWh]; it is converted to average power over the
        control step before it is subtracted from `nominal_power` in [kW]. The two only coincide at 3600 s steps.
        """

        nominal_power = self.nominal_power
        if nominal_power is None:
            return None

        consumption = float(self.__electricity_consumption[self.time_step]) * self._electricity_consumption_ratio()
        seconds = float(self.seconds_per_time_step)
        hours = (0.0 if seconds < 0.0 else seconds) / 3600.0
        hours = 1.0e-12 if hours < 1.0e-12 else hours
        npow = nominal_power if type(nominal_power) is float or type(nominal_power) is int else as_float(nominal_power)
        avail = npow - consumption / hours
        return avail if avail >= 0.0 or avail != avail else 0.0


    def get_metadata(self) -> Mapping[str, Any]:
        return {
            **super().get_metadata(),
            'nominal_power': self.nominal_power,
        }

    def update_electricity_consumption(self, electricity_consumption: float, enforce_polarity: bool = None):
        r"""Updates `electricity_consumption` at current `time_step`.
        
        Parameters
        ----------
        electricity_consumption: float
            Value to add to current `time_step` `electricity_consumption`. Must be >= 0.
        enforce_polarity: bool, default: True
            Whether to allow only positive `electricity_consumption` values. Some electric
            devices like :py:class:`citylearn.energy_model.Battery` may be bi-directional and
            allow electricity discharge thus, cause negative electricity consumption.
        """

        if enforce_polarity is None or enforce_polarity:
            assert electricity_consumption >= 0.0, \
                f'electricity_consumption must be >= 0 but value: {electricity_consumption} was provided.'
        # Add in float64 before storing: NumPy 2 (NEP 50) would otherwise add a Python float in float32.
        t = self.time_step
        ec = self.__electricity_consumption
        val = (
            electricity_consumption
            if type(electricity_consumption) is float or type(electricity_consumption) is int
            else as_float(electricity_consumption)
        )
        ec[t] = float(ec[t]) + val

    def set_electricity_consumption(
        self,
        electricity_consumption: float,
        time_step: int = None,
        enforce_polarity: bool = None,
    ):
        r"""Set `electricity_consumption` at a specific `time_step`.

        Parameters
        ----------
        electricity_consumption: float
            Absolute `electricity_consumption` value to store in [kWh] for `time_step`.
        time_step: int, default: current `time_step`
            Time step index to overwrite.
        enforce_polarity: bool, default: True
            Whether to allow only positive values.
        """

        enforce_polarity = True if enforce_polarity is None else enforce_polarity
        assert not enforce_polarity or electricity_consumption >= 0.0, \
            f'electricity_consumption must be >= 0 but value: {electricity_consumption} was provided.'

        step = self.time_step if time_step is None else int(time_step)
        ratio = self.time_step_ratio if self.time_step_ratio not in (None, 0) else 1.0
        self.__electricity_consumption[step] = float(electricity_consumption) / ratio
        # An explicit replacement of the terminal reading also replaces its
        # gross trace. Ordered physical operations use the transfer journal;
        # a manually supplied net reading cannot reconstruct those operations.
        charge = getattr(self, 'gross_energy_charge', None)
        discharge = getattr(self, 'gross_energy_discharge', None)
        if charge is not None and discharge is not None:
            charge[step] = max(float(electricity_consumption), 0.0)
            discharge[step] = max(-float(electricity_consumption), 0.0)

    def reset(self):
        r"""Reset `ElectricDevice` to initial state and set `electricity_consumption` at `time_step` 0 to = 0.0."""

        super().reset()
        self.__electricity_consumption = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')

class HeatPump(ElectricDevice):
    r"""Base heat pump class.

    Parameters
    ----------
    nominal_power: float, default: 0.0
        Maximum amount of electric power that the heat pump can consume from the power grid (given by the nominal power of the compressor).
    efficiency : Union[float, Tuple[float, float]], default: (0.2, 0.3)
        Technical efficiency.
    target_heating_temperature : Union[float, Tuple[float, float]], default: (45.0, 50.0)
        Target heating supply dry bulb temperature in [C].
    target_cooling_temperature : Union[float, Tuple[float, float]], default: (7.0, 10.0)
        Target cooling supply dry bulb temperature in [C].

    Other Parameters
    ----------------
    **kwargs : Any
        Other keyword arguments used to initialize super class.
    """
    
    def __init__(self, nominal_power: float = None, efficiency: float = None, target_heating_temperature: Union[float, Tuple[float, float]] = None, target_cooling_temperature: Union[float, Tuple[float, float]] = None, **kwargs: Any):
        super().__init__(nominal_power = nominal_power, efficiency = efficiency, **kwargs)
        self.target_heating_temperature = target_heating_temperature
        self.target_cooling_temperature = target_cooling_temperature

    @property
    def target_heating_temperature(self) -> float:
        r"""Target heating supply dry bulb temperature in [C]."""

        return self.__target_heating_temperature

    @property
    def target_cooling_temperature(self) -> float:
        r"""Target cooling supply dry bulb temperature in [C]."""

        return self.__target_cooling_temperature

    @target_heating_temperature.setter
    def target_heating_temperature(self, target_heating_temperature: Union[float, Tuple[float, float]]):
        target_heating_temperature = self._get_property_value(target_heating_temperature, (45.0, 50.0))
        self.__target_heating_temperature = target_heating_temperature

    @target_cooling_temperature.setter
    def target_cooling_temperature(self, target_cooling_temperature: Union[float, Tuple[float, float]]):
        target_cooling_temperature = self._get_property_value(target_cooling_temperature, (7.0, 10.0))
        self.__target_cooling_temperature = target_cooling_temperature

    @ElectricDevice.efficiency.setter
    def efficiency(self, efficiency: Union[float, Tuple[float, float]]):
        efficiency = self._get_property_value(efficiency, (0.2, 0.3))
        ElectricDevice.efficiency.fset(self, efficiency)

    def get_metadata(self) -> Mapping[str, Any]:
        return {
            **super().get_metadata(),
            'target_heating_temperature': self.target_heating_temperature,
            'target_cooling_temperature': self.target_cooling_temperature,
        }

    def get_cop(self, outdoor_dry_bulb_temperature: Union[float, Iterable[float]], heating: bool) -> Union[float, Iterable[float]]:
        r"""Return coefficient of performance.

        Calculate the Carnot cycle COP for heating or cooling mode. COP is set to 20 if < 0 or > 20.

        Parameters
        ----------
        outdoor_dry_bulb_temperature : Union[float, Iterable[float]]
            Outdoor dry bulb temperature in [C].
        heating : bool
            If `True` return the heating COP else return cooling COP.

        Returns
        -------
        cop : Union[float, Iterable[float]]
            COP as single value or time series depending on input parameter types.

        Notes
        -----
        heating_cop = (`t_target_heating` + 273.15)*`efficiency`/(`t_target_heating` - outdoor_dry_bulb_temperature)
        cooling_cop = (`t_target_cooling` + 273.15)*`efficiency`/(outdoor_dry_bulb_temperature - `t_target_cooling`)
        """

        t_type = type(outdoor_dry_bulb_temperature)
        if t_type in _FAST_SCALAR_TYPES or np.isscalar(outdoor_dry_bulb_temperature):
            outdoor_temperature = outdoor_dry_bulb_temperature if t_type is float else float(outdoor_dry_bulb_temperature)

            if heating:
                target = self.target_heating_temperature
                denominator = target - outdoor_temperature
            else:
                target = self.target_cooling_temperature
                denominator = outdoor_temperature - target

            if denominator != denominator:
                return np.nan
            if denominator == 0.0:
                return 20
            cop = self.efficiency * (target + 273.15) / denominator
            if cop < 0 or cop > 20:
                cop = 20
            return cop

        c_to_k = lambda x: x + 273.15
        outdoor_dry_bulb_temperature = np.array(outdoor_dry_bulb_temperature)

        # A zero temperature difference gives an infinite COP, capped at 20 below (was hidden by a global np.seterr).
        with np.errstate(divide='ignore', invalid='ignore'):
            if heating:
                cop = self.efficiency*c_to_k(self.target_heating_temperature)/(self.target_heating_temperature - outdoor_dry_bulb_temperature)
            else:
                cop = self.efficiency*c_to_k(self.target_cooling_temperature)/(outdoor_dry_bulb_temperature - self.target_cooling_temperature)

        cop = np.array(cop)
        cop[cop < 0] = 20
        cop[cop > 20] = 20
        return cop

    def get_max_output_power(self, outdoor_dry_bulb_temperature: Union[float, Iterable[float]], heating: bool, max_electric_power: Union[float, Iterable[float]] = None, step_hours: float = None) -> Union[float, Iterable[float]]:
        r"""Return maximum output power.

        Calculate maximum output power from heat pump given `cop`, `available_nominal_power` and `max_electric_power` limitations.

        Parameters
        ----------
        outdoor_dry_bulb_temperature : Union[float, Iterable[float]]
            Outdoor dry bulb temperature in [C].
        heating : bool
            If `True` use heating COP else use cooling COP.
        max_electric_power : Union[float, Iterable[float]], optional
            Maximum amount of electric power that the heat pump can consume from the power grid.
        step_hours : float, optional
            Duration in [h] over which `max_electric_power` is an energy in [kWh]. When given, the
            available power is converted to energy over the same duration before the comparison,
            and the result is an output energy in [kWh] rather than a power.

        Returns
        -------
        max_output_power : Union[float, Iterable[float]]
            Maximum output power as single value or time series depending on input parameter types.

        Notes
        -----
        max_output_power = min(max_electric_power, `available_nominal_power`)*cop
        """

        cop = self.get_cop(outdoor_dry_bulb_temperature, heating)
        available_nominal_power = _available_over_step(self.available_nominal_power, step_hours)

        if max_electric_power is None:
            return available_nominal_power*cop
        if (
            (type(max_electric_power) in _FAST_SCALAR_TYPES or np.isscalar(max_electric_power))
            and (type(available_nominal_power) in _FAST_SCALAR_TYPES or np.isscalar(available_nominal_power))
        ):
            m = min(max_electric_power, available_nominal_power)
            return (m if type(m) is float or type(m) is int else as_float(m))*cop

        return np.minimum(max_electric_power, available_nominal_power)*cop

    def get_input_power(self, output_power: Union[float, Iterable[float]], outdoor_dry_bulb_temperature: Union[float, Iterable[float]], heating: bool) -> Union[float, Iterable[float]]:
        r"""Return input power.

        Calculate power needed to meet `output_power` given `cop` limitations.

        Parameters
        ----------
        output_power : Union[float, Iterable[float]]
            Output power from heat pump
        outdoor_dry_bulb_temperature : Union[float, Iterable[float]]
            Outdoor dry bulb temperature in [C].
        heating : bool
            If `True` use heating COP else use cooling COP.

        Returns
        -------
        input_power : Union[float, Iterable[float]]
            Input power as single value or time series depending on input parameter types.

        Notes
        -----
        input_power = output_power/cop
        """

        op = output_power if type(output_power) is float or type(output_power) is int else as_float(output_power)
        return op/self.get_cop(outdoor_dry_bulb_temperature, heating)

    def autosize(self, outdoor_dry_bulb_temperature: Iterable[float], cooling_demand: Iterable[float] = None, heating_demand: Iterable[float] = None, safety_factor: Union[float, Tuple[float, float]] = None) -> float:
        r"""Autosize `nominal_power`.

        Set `nominal_power` to the minimum power needed to always meet `cooling_demand` + `heating_demand`.

        Parameters
        ----------
        outdoor_dry_bulb_temperature : Union[float, Iterable[float]]
            Outdoor dry bulb temperature in [C].
        cooling_demand : Union[float, Iterable[float]], optional
            Cooling energy in [kWh] at dataset resolution, converted to average
            control-step power in [kW] for sizing.
        heating_demand : Union[float, Iterable[float]], optional
            Heating energy in [kWh] at dataset resolution.
        safety_factor : Union[float, Tuple[float, float]], default: 1.0
            `nominal_power` is oversized by factor of `safety_factor`.

        Returns
        -------
        nominal_power : float
            Autosized nominal power

        Notes
        -----
        `nominal_power` = max((cooling_demand/cooling_cop) + (heating_demand/heating_cop))*safety_factor
        """
        
        safety_factor = self._get_property_value(safety_factor, 1.0)


        if cooling_demand is not None:
            cooling_demand = np.asarray(cooling_demand) * float(self.time_step_ratio) / seconds_to_hours(self.seconds_per_time_step)
            cooling_nominal_power = np.array(cooling_demand)/self.get_cop(outdoor_dry_bulb_temperature, False)
        else:
            cooling_nominal_power = 0
        
        if heating_demand is not None:
            heating_demand = np.asarray(heating_demand) * float(self.time_step_ratio) / seconds_to_hours(self.seconds_per_time_step)
            heating_nominal_power = np.array(heating_demand)/self.get_cop(outdoor_dry_bulb_temperature, True)
        else:
            heating_nominal_power = 0

        nominal_power = as_float(np.nanmax(cooling_nominal_power + heating_nominal_power))*safety_factor

        return nominal_power

class ElectricHeater(ElectricDevice):
    r"""Base electric heater class.

    Parameters
    ----------
    nominal_power : float, default: 0.0
        Maximum amount of electric power that the electric heater can consume from the power grid.
    efficiency : Union[float, Tuple[float, float]], default: (0.9, 0.99)
        Technical efficiency; a tuple draws it uniformly in that range.

    Other Parameters
    ----------------
    **kwargs : Any
        Other keyword arguments used to initialize super class.
    """
    
    def __init__(self, nominal_power: float = None, efficiency: Union[float, Tuple[float, float]] = None, **kwargs: Any):
        super().__init__(nominal_power = nominal_power, efficiency = efficiency, **kwargs)

    @ElectricDevice.efficiency.setter
    def efficiency(self, efficiency: float):
        efficiency = self._get_property_value(efficiency, (0.9, 0.99))
        ElectricDevice.efficiency.fset(self, efficiency)

    def get_max_output_power(self, max_electric_power: Union[float, Iterable[float]] = None, step_hours: float = None) -> Union[float, Iterable[float]]:
        r"""Return maximum output power.

        Calculate maximum output power from electric heater given `max_electric_power` limitations.

        Parameters
        ----------
        max_electric_power : Union[float, Iterable[float]], optional
            Maximum amount of electric power that the electric heater can consume from the power grid.
        step_hours : float, optional
            Duration in [h] over which `max_electric_power` is an energy in [kWh]. When given, the
            available power is converted to energy over the same duration before the comparison,
            and the result is an output energy in [kWh] rather than a power.

        Returns
        -------
        max_output_power : Union[float, Iterable[float]]
            Maximum output power as single value or time series depending on input parameter types.

        Notes
        -----
        max_output_power = min(max_electric_power, `available_nominal_power`)*`efficiency`
        """

        available_nominal_power = _available_over_step(self.available_nominal_power, step_hours)

        if max_electric_power is None:
            return available_nominal_power*self.efficiency
        if type(max_electric_power) is float and type(available_nominal_power) is float:
            if max_electric_power != max_electric_power or available_nominal_power != available_nominal_power:
                m = math.nan
            elif max_electric_power < available_nominal_power:
                m = max_electric_power
            else:
                m = available_nominal_power
            return np.float64(m)*self.efficiency
        return np.min([max_electric_power, available_nominal_power], axis=0)*self.efficiency

    def get_input_power(self, output_power: Union[float, Iterable[float]]) -> Union[float, Iterable[float]]:
        r"""Return input power.

        Calculate power demand to meet `output_power`.

        Parameters
        ----------
        output_power : Union[float, Iterable[float]] 
            Output power from electric heater.

        Returns
        -------
        input_power : Union[float, Iterable[float]]
            Input power as single value or time series depending on input parameter types.

        Notes
        -----
        input_power = output_power/`efficiency`
        """

        # A scalar stays a float64 scalar, as under NumPy 1; NEP 50 would keep a float32 input in float32.
        op_type = type(output_power)
        if op_type is float or op_type is int:
            return output_power/self.efficiency
        if op_type is _NP_FLOAT32 or op_type is _NP_FLOAT64:
            return float(output_power)/self.efficiency
        return as_float(output_power)/self.efficiency if np.ndim(output_power) == 0 else np.array(output_power)/self.efficiency

    def autosize(self, demand: Iterable[float], safety_factor: Union[float, Tuple[float, float]] = None) -> float:
        r"""Autosize `nominal_power`.

        Set `nominal_power` to the minimum power needed to always meet `demand`.

        Parameters
        ----------
        demand : Union[float, Iterable[float]], optional
            Heating energy in [kWh] at dataset resolution, converted to average
            control-step power in [kW] for sizing.
        safety_factor : Union[float, Tuple[float, float]], default: 1.0
            `nominal_power` is oversized by factor of `safety_factor`.

        Returns
        -------
        nominal_power : float
            Autosized nominal power

        Notes
        -----
        `nominal_power` = max(demand/`efficiency`)*safety_factor
        """
        demand = np.asarray(demand) * float(self.time_step_ratio) / seconds_to_hours(self.seconds_per_time_step)
        safety_factor = self._get_property_value(safety_factor, 1.0)
        nominal_power = as_float(np.nanmax(np.array(demand)/self.efficiency))*safety_factor

        return nominal_power

class PV(ElectricDevice):
    r"""Base photovoltaic array class.

    Parameters
    ----------
    nominal_power : float, default: 0.0
        PV array output power in [kW]. Must be >= 0.
    generation_mode : str, default: 'per_kw'
        How to interpret the `solar_generation` input passed to
        :meth:`get_generation`. In ``'per_kw'`` mode, the input is inverter AC
        output per kW of installed PV capacity in [W/kW]. In ``'absolute'``
        mode, the input is already absolute PV generation in [kWh/step].

    Other Parameters
    ----------------
    **kwargs : Any
        Other keyword arguments used to initialize super class.
    """

    def __init__(self, nominal_power: float = None, generation_mode: str = None, **kwargs: Any):
        super().__init__(nominal_power=nominal_power, **kwargs)
        self.generation_mode = generation_mode

    @property
    def generation_mode(self) -> str:
        """Mode used to interpret the PV generation input series."""

        return self.__generation_mode

    @generation_mode.setter
    def generation_mode(self, generation_mode: str):
        generation_mode = 'per_kw' if generation_mode is None else str(generation_mode).strip().lower()
        generation_mode = generation_mode.replace('-', '_')
        aliases = {
            'profile': 'per_kw',
            'per_kw': 'per_kw',
            'w_per_kw': 'per_kw',
            'absolute': 'absolute',
            'absolute_kwh': 'absolute',
            'kwh': 'absolute',
            'kwh_step': 'absolute',
            'energy': 'absolute',
        }
        assert generation_mode in aliases, (
            "generation_mode must be one of {'per_kw', 'w_per_kw', 'profile', "
            "'absolute', 'absolute_kwh', 'kwh', 'kwh_step', 'energy'}."
        )
        self.__generation_mode = aliases[generation_mode]

    def get_generation(self, inverter_ac_power_per_kw: Union[float, Iterable[float]]) -> Union[float, Iterable[float]]:
        r"""Get solar generation output in kWh per active time step.

        Parameters
        ----------
        inverter_ac_power_per_kw : Union[float, Iterable[float]]
            Inverter AC power output per kW of PV capacity in [W/kW] when
            ``generation_mode='per_kw'``. Absolute PV generation in [kWh/step]
            when ``generation_mode='absolute'``.

        Returns
        -------
        generation : Union[float, Iterable[float]]
            Solar generation in [kWh/step] as single value or time series depending on input parameter types.

        Notes
        -----
        .. math::
            \textrm{generation} = \frac{\textrm{nominal_power} \times \textrm{inverter_ac_power_per_kw}}{1000} \times \frac{\textrm{seconds_per_time_step}}{3600}
        """

        if self.generation_mode == 'absolute':
            return np.array(inverter_ac_power_per_kw)

        return self.nominal_power*np.array(inverter_ac_power_per_kw)/1000.0*seconds_to_hours(self.seconds_per_time_step)

    def get_metadata(self) -> Mapping[str, Any]:
        return {
            **super().get_metadata(),
            'generation_mode': self.generation_mode,
        }

    def autosize(self, demand: float, epw_filepath: Union[Path, str], use_sample_target: bool = None, zero_net_energy_proportion: Union[float, Tuple[float, float]] = None, roof_area: float = None, safety_factor: Union[float, Tuple[float, float]] = None, sizing_data: pd.DataFrame = None) -> Tuple[float, np.ndarray]:
        r"""Autosize `nominal_power` and `inverter_ac_power_per_kw`.

        Samples PV data from Tracking the Sun dataset to set PV system design parameters in System Adivosry Model's `PVWattsNone` model.
        The PV is sized to generate `zero_net_energy_proportion` of `annual_demand` limited by the `roof_area`. It is assumed that
        the building's roof is suitable for the installation tilt and azimuth in the sampled data.

        Parameters
        ----------
        demand : float
            Building annual demand in [kWh].
        epw_filepath : Union[Path, str]
            EnergyPlus weather file path used as input to :code:`PVWattsNone` model.
        use_sample_target : bool, default: False
            Whether to directly use the sizing in the sampled instance instead of sizing for `zero_net_energy_proportion`.
            Will still limit the size to the `roof_area`.
        zero_net_energy_proportion : Union[float, Tuple[float, float]], default: (0.7, 1.0)
            Proportion
        roof_area : float, optional
            Roof area where the PV is mounted in m^2. The default is to assume an infinite roof area.
        safety_factor : Union[float, Tuple[float, float]], default: 1.0
            The `nominal_power` is oversized by factor of `safety_factor`.
            It is only applied to the `zero_net_energy_proportion` estimate.
        sizing_data: pd.DataFrame, optional
            The sizing dataframe from which PV systems are sampled from. If initialized from
            py:class:`citylearn.citylearn.CityLearnEnv`, the data is parsed in when autosizing
            a building's PV. If the dataframe is not provided it is read in using
            :py:meth:`citylearn.data.DataSet.get_pv_sizing_data`.

        Returns
        -------
        nominal_power : float
            Autosized nominal power.
        inverter_ac_power_per_kw : np.ndarray
            SAM :code:`ac` output for :code:`PVWattsNone` model.

        Notes
        -----
        Data source: https://github.com/intelligent-environments-lab/CityLearn/tree/master/citylearn/data/misc/lbl-tracking_the_sun_res-pv.csv.
        """

        zero_net_energy_proportion = self._get_property_value(zero_net_energy_proportion, (0.7, 1.0))
        safety_factor = self._get_property_value(safety_factor, 1.0)
        roof_area = np.inf if roof_area is None else roof_area
        use_sample_target = False if use_sample_target is None else use_sample_target

        sizing_data = DataSet().get_pv_sizing_data() if sizing_data is None else sizing_data
        tries = 3

        for i in range(tries):
            # Every device of an environment holds the environment seed; draw from this PV's own stream.
            sample_random_state = int(self.numpy_random_state.integers(2**32))

            self._autosize_config = sizing_data.sample(1, random_state=sample_random_state).iloc[0].to_dict()
            if Pvwattsv8 is None:
                raise ModuleNotFoundError('PySAM is required for PV sizing but is not installed.')
            model = Pvwattsv8.default('PVWattsNone')
            pv_nominal_power = self.autosize_config['nameplate_capacity_module_1']/1000.0
            model.SystemDesign.system_capacity = pv_nominal_power
            model.SystemDesign.dc_ac_ratio = self.autosize_config['inverter_loading_ratio']
            model.SystemDesign.tilt = self.autosize_config['tilt_1']
            model.SystemDesign.azimuth = self.autosize_config['azimuth_1']
            model.SystemDesign.bifaciality = self.autosize_config['bifacial_module_1']*0.65
            model.SolarResource.solar_resource_file = epw_filepath
        
            try:
                model.execute()
                break

            except Exception as e:
                LOGGER.debug(f'Failed to simulate PVWatts using config: {self._autosize_config}')

                if i == tries - 1:
                    raise e
                
                else:
                    pass
        
        inverter_ac_power_per_kw = np.array(model.Outputs.ac, dtype='float32')/pv_nominal_power

        if use_sample_target:
            target_nominal_power = self.autosize_config['PV_system_size_DC']
        
        else:
            zne_nominal_power = demand/sum(inverter_ac_power_per_kw/1000.0)
            limited_zne_nominal_power = zne_nominal_power*zero_net_energy_proportion
            target_nominal_power = math.floor(limited_zne_nominal_power*safety_factor/pv_nominal_power)*pv_nominal_power

        module_area = self.autosize_config['module_area']
        pv_area = pv_nominal_power*5.263 if module_area is None or math.isnan(module_area) else module_area
        # Fix bug: roof_area OverflowError: cannot convert float infinity to integer
        if np.isinf(roof_area):
            roof_limit_nominal_power = np.inf
        else:
            roof_limit_nominal_power = math.floor(roof_area / pv_area) * pv_nominal_power

        nominal_power = min(max(target_nominal_power, pv_nominal_power), roof_limit_nominal_power)
        self._autosize_config = {
            **self.autosize_config,
            'demand': demand,
            'epw_filepath': epw_filepath,
            'use_sample_target': use_sample_target,
            'zero_net_energy_proportion': zero_net_energy_proportion,
            'roof_area': roof_area,
            'safety_factor': safety_factor,
            'pv_area': pv_area,
            'nameplate_capacity_module_1': model.SystemDesign.system_capacity,
            'bifacial_module_1': model.SystemDesign.bifaciality,
            'target_nominal_power': target_nominal_power,
            'roof_limit_nominal_power': roof_limit_nominal_power,
            'nominal_power': nominal_power
        }
        
        return nominal_power, inverter_ac_power_per_kw

class StorageDevice(Device):
    r"""Base storage device class.

    Parameters
    ----------
    capacity : float, default: 0.0
        Maximum amount of energy the storage device can store in [kWh]. Must be >= 0.
    efficiency : Union[float, Tuple[float, float]], default: (0.90, 0.98)
        Round-trip efficiency. Each charge or discharge conversion uses its square root,
        `one_way_efficiency`.
    loss_coefficient : Union[float, Tuple[float, float]], default: (0.001, 0.009)
        Standby losses as a fraction of the stored energy per hour. Must be between 0 and 1 (this value is often 0
        or really close to 0). The loss per step is compounded: ``1 - (1 - loss_coefficient)**(seconds_per_time_step/3600)``.
    initial_soc : Union[float, Tuple[float, float]], default: 0.0
        State of charge when `time_step` = 0, as a fraction of `capacity` in [0, 1]. :py:class:`Battery` overrides
        the default with ``1 - depth_of_discharge``.
    time_step_ratio : float, default: 1.0
        Ratio of the control step to the dataset step.

    Other Parameters
    ----------------
    **kwargs : Any
        Other keyword arguments used to initialize super class.
    """
    
    def __init__(self, capacity: float = None, efficiency: Union[float, Tuple[float, float]] = None, loss_coefficient: Union[float, Tuple[float, float]] = None, initial_soc: Union[float, Tuple[float, float]] = None, time_step_ratio:float = None, **kwargs: Any):
        # These parameters are drawn before `Environment.__init__` runs, so set the stream first.
        self._set_random_stream(kwargs.get('random_stream_version'), kwargs.get('random_stream_key'))
        self.random_seed = kwargs.get('random_seed', None)
        self.capacity = capacity
        self.loss_coefficient = loss_coefficient
        self.initial_soc = initial_soc
        super().__init__(efficiency=efficiency, time_step_ratio=time_step_ratio, **kwargs)

    @property
    def capacity(self) -> float:
        r"""Maximum amount of energy the storage device can store in [kWh]."""

        return self.__capacity
    
    @property
    def time_step_ratio(self) -> float:
        r"""Ratio of the control step to the dataset step."""

        return self.__time_step_ratio

    @property
    def loss_coefficient(self) -> float:
        r"""Standby loss as a fraction of the stored energy per hour, as configured in the schema."""

        return self.__loss_coefficient

    @property
    def step_loss_fraction(self) -> float:
        r"""Standby loss as a fraction of the stored energy per control step, compounded from `loss_coefficient`.

        ``1 - (1 - loss_coefficient)**(seconds_per_time_step/3600)``.
        """

        step_hours = max(float(self.seconds_per_time_step) / 3600.0, 0.0)
        return 1.0 - (1.0 - self.__loss_coefficient)**step_hours
    
    @property
    def initial_soc(self) -> float:
        r"""State of charge when `time_step` = 0, as a fraction of `capacity` in [0, 1]."""

        return self.__initial_soc

    @property
    def soc(self) -> np.ndarray:
        r"""State of charge time series between [0, 1] in [:math:`\frac{\textrm{capacity}_{\textrm{charged}}}{\textrm{capacity}}`]."""

        return self.__soc

    @property
    def energy_init(self) -> float:
        r"""Physical stored energy in [kWh], including states below the reserve."""
        t = self.time_step
        try:
            initialized = self.__soc_initialized
        except AttributeError:
            initialized = None
        if initialized is not None and 0 < t < len(initialized) and not initialized[t]:
            soc_val = float(self.__soc[t - 1])
        else:
            soc_val = float(self.__soc[t])
        cap = self.capacity
        if type(cap) is not float and type(cap) is not int:
            cap = as_float(cap)
        val = soc_val * cap
        return val if val > 0.0 else 0.0

    @property
    def stored_energy_transfer(self) -> float:
        """Cumulative terminal-flow contribution to stored kWh in this step.

        Includes every charge/discharge call at its own efficiency. Excludes
        standby losses and exogenous SOC assignments such as vehicle arrivals.
        """
        try:
            transfer_step = self.__transfer_time_step
        except AttributeError:
            return 0.0
        if transfer_step != self.time_step:
            return 0.0
        return self.__stored_energy_transfer

    @property
    def gross_energy_charge(self):
        """Actual positive terminal movements, in control-step kWh."""
        return getattr(self, '_StorageDevice__gross_energy_charge', None)

    @property
    def gross_energy_discharge(self):
        return getattr(self, '_StorageDevice__gross_energy_discharge', None)

    @property
    def energy_provenance_events(self):
        """Actual operations in the current step, with AC/storage boundaries.

        This bounded journal is passive: it never feeds the physical model.
        """
        try:
            event_step = self._energy_event_step
        except AttributeError:
            return []
        if event_step != self.time_step:
            return []
        return self._energy_events

    def _record_energy_event(self, kind, before, after, terminal=0.0):
        t = self.time_step
        try:
            event_step = self._energy_event_step
        except AttributeError:
            event_step = None
        if event_step != t:
            self._energy_events = []
            self._energy_event_step = t
        t_f = terminal if type(terminal) is float else float(terminal)
        b_f = before if type(before) is float else float(before)
        a_f = after if type(after) is float else float(after)
        self._energy_events.append({'kind': kind, 'before': b_f, 'after': a_f, 'terminal': t_f, 'bus': t_f})
        if kind == 'transfer':
            gc = self.__gross_energy_charge
            if gc is not None:
                if t_f > 0.0:
                    gc[t] = float(gc[t]) + t_f
                elif t_f < 0.0:
                    gd = self.__gross_energy_discharge
                    gd[t] = float(gd[t]) + (-t_f)
                elif t_f != t_f:
                    gc[t] = float(gc[t]) + t_f
                    gd = self.__gross_energy_discharge
                    gd[t] = float(gd[t]) + (-t_f)

    @property
    def energy_balance(self) -> np.ndarray:
        r"""Charged/discharged energy time series in [kWh]."""

        return self.__energy_balance
        
    @property
    def one_way_efficiency(self) -> float:
        """Efficiency of a single charge or discharge, the square root of `efficiency`.

        `efficiency` is the round-trip efficiency: energy charged and then discharged keeps `efficiency`
        of its value, and each of the two conversions keeps `one_way_efficiency` of it.
        """

        return self.efficiency**0.5

    @capacity.setter
    def capacity(self, capacity: float):
        capacity = 0.0 if capacity is None else capacity
        assert capacity >= 0, 'capacity must be >= 0.'
        self.__capacity = capacity

    @Device.efficiency.setter
    def efficiency(self, efficiency: float):
        efficiency = self._get_property_value(efficiency, (0.9, 0.98))
        assert efficiency <= 1.0, 'efficiency must be <= 1.0 for storage devices.'
        Device.efficiency.fset(self, efficiency)

    @loss_coefficient.setter
    def loss_coefficient(self, loss_coefficient: Union[float, Tuple[float, float]]):
        loss_coefficient = self._get_property_value(loss_coefficient, (0.001, 0.009))
        assert 0 <= loss_coefficient <= 1, 'loss_coefficient must be >= 0 and <= 1.'
        self.__loss_coefficient = loss_coefficient

    @initial_soc.setter
    def initial_soc(self, initial_soc: Union[float, Tuple[float, float]]):
        initial_soc = self._get_property_value(initial_soc, 0.0)
        assert 0.0 <= initial_soc <= 1.0, 'initial_soc must be >= 0.0 and <= 1.0.'
        self.__initial_soc = initial_soc

    @time_step_ratio.setter
    def time_step_ratio(self, time_step_ratio: float):
        time_step_ratio = self._get_property_value(time_step_ratio, 1.0)

        self.__time_step_ratio = time_step_ratio

    def next_time_step(self):
        try:
            previous_soc = float(self.__soc[self.time_step]) if self.time_step < len(self.__soc) else np.nan
        except AttributeError:
            previous_soc = np.nan

        super().next_time_step()

        if np.isfinite(previous_soc) and self.time_step < len(self.__soc):
            next_soc = clip_scalar(previous_soc * (1.0 - self.step_loss_fraction), 0.0, 1.0)
            self.__soc[self.time_step] = next_soc
            self.__soc_initialized[self.time_step] = True
            self._record_energy_event('standby', previous_soc*as_float(self.capacity),
                                      float(self.__soc[self.time_step])*as_float(self.capacity))

    def get_metadata(self) -> Mapping[str, Any]:
        return {
            **super().get_metadata(),
            'capacity': self.capacity,
            'loss_coefficient': self.loss_coefficient,
            'step_loss_fraction': self.step_loss_fraction,
            'initial_soc': self.initial_soc,
            'one_way_efficiency': self.one_way_efficiency,
        }

    def charge(self, energy: float):
        _require_finite_energy(energy, self)

        self._charge(energy)

    def _charge(self, energy: float, energy_init: float = None):
        """Charges or discharges storage with respect to specified energy while considering `capacity` and `soc_init` limitations and, energy losses to the environment quantified by `one_way_efficiency`.

        Parameters
        ----------
        energy : float
            Energy to charge if (+) or discharge if (-) in [kWh].

        Notes
        -----
        If charging, ``energy_final = min(energy_init + energy * one_way_efficiency, capacity)``.
        If discharging, ``energy_final = max(min(minimum_energy, energy_init), energy_init + energy / one_way_efficiency)``.
        The resulting state of charge is ``soc = energy_final / capacity``.
        """
        t = self.time_step
        energy = (energy if type(energy) is float else float(energy)) * self.time_step_ratio
        energy_init = self.energy_init if energy_init is None else (energy_init if type(energy_init) is float else float(energy_init))
        one_way_efficiency = self.one_way_efficiency
        cap = self.capacity
        if type(cap) is not float and type(cap) is not int:
            cap = as_float(cap)
        # A reserve limits discharge; it must never raise the measured stored energy.
        if energy >= 0:
            energy_final = min(energy_init + energy*one_way_efficiency, cap)
        else:
            energy_final = max(min(self._minimum_energy(), energy_init), energy_init + energy/one_way_efficiency)

        soc = self.__soc
        soc[t] = energy_final / (cap if cap >= ZERO_DIVISION_PLACEHOLDER or cap != cap else ZERO_DIVISION_PLACEHOLDER)
        self.__soc_initialized[t] = True
        delta_energy = energy_final - energy_init
        call_balance = (
            delta_energy / one_way_efficiency if delta_energy >= 0 else delta_energy * one_way_efficiency
        )
        eb = self.__energy_balance
        try:
            balance_step = self._balance_time_step
        except AttributeError:
            balance_step = -1
        if balance_step == t:
            terminal_energy = float(_NP_FLOAT32(call_balance))
            eb[t] = float(eb[t]) + terminal_energy
        else:
            eb[t] = call_balance
            terminal_energy = float(eb[t])
            self._balance_time_step = t
        self._last_transfer_energy = terminal_energy
        stored_change = (
            terminal_energy * one_way_efficiency if terminal_energy >= 0.0
            else terminal_energy / one_way_efficiency
        )
        cls = type(self)
        obj_dict = self.__dict__ if (cls is StorageTank or cls is Battery or cls is StorageDevice) else getattr(self, '__dict__', None)
        if (
            cls.__getattribute__ is object.__getattribute__
            and cls.stored_energy_transfer is _BASE_STORAGE_TRANSFER
            and (obj_dict is None or 'stored_energy_transfer' not in obj_dict)
        ):
            try:
                prev_transfer = self.__stored_energy_transfer if self.__transfer_time_step == t else 0.0
            except AttributeError:
                prev_transfer = 0.0
        else:
            prev_transfer = self.stored_energy_transfer
        self.__stored_energy_transfer = prev_transfer + stored_change
        self.__transfer_time_step = t

        if (
            cls.__getattribute__ is object.__getattribute__
            and cls.energy_init is _BASE_STORAGE_ENERGY_INIT
            and (obj_dict is None or 'energy_init' not in obj_dict)
        ):
            after_val = float(soc[t]) * cap
            after_energy = after_val if after_val > 0.0 else 0.0
        else:
            after_energy = self.energy_init
        self._record_energy_event('transfer', energy_init, after_energy, terminal_energy)

    def force_set_soc(self, soc: float):
        """Assign an external SOC in [0, 1], independently of the discharge reserve."""
        if not np.isfinite(soc) or not 0.0 <= soc <= 1.0:
            raise AttributeError("Soc must be between 0 and 1. Check your dataset")
        before = self.energy_init
        self.__soc[self.time_step] = soc
        self.__soc_initialized[self.time_step] = True
        self._record_energy_event('external', before, self.energy_init)

    def initialize_at_activation(self):
        """Record the opening stock of a device entering the simulation mid-episode."""
        self.__soc[self.time_step] = self.initial_soc
        self.__soc_initialized[self.time_step] = True
        self._record_energy_event('external', 0.0, self.energy_init)

    def set_energy_balance(self, energy: float, energy_init:float) -> float:
        r"""Calculate energy balance.

        Parameters
        ----------
        energy: float
            Energy equivalent of state-of-charge in [kWh].
        energy_init: float
            Latest energy level after accounting for standby hourly lossses in [kWh]

        Returns
        -------
        energy: float
            Charged/discharged energy since last time step in [kWh]

        The energy balance is a derived quantity and is the product or quotient of the difference between consecutive SOCs and `one_way_efficiency`
        for discharge or charge events respectively thus, thus accounts for energy losses to environment during charging and discharge. It is the
        actual energy charged/discharged irrespective of what is determined in the step function after taking into account storage design limits 
        e.g. maximum power input/output, capacity.
        """
        delta_energy = energy - energy_init
        if delta_energy >= 0:
            return delta_energy / self.one_way_efficiency

        return delta_energy * self.one_way_efficiency

    def _minimum_soc(self) -> float:
        return 0.0

    def _minimum_energy(self) -> float:
        return self._minimum_soc() * as_float(self.capacity)

    def autosize(
        self, demand: Iterable[float], safety_factor: Union[float, Tuple[float, float]] = None,
        duration: Union[float, Tuple[float, float]] = None,
    ) -> float:
        r"""Autosize `capacity`.

        Set `capacity` to hold `duration` hours of the peak `demand` power.

        Parameters
        ----------
        demand : Union[float, Iterable[float]], optional
            Thermal energy in [kWh] at dataset resolution. It is converted to
            average control-step power in [kW] before `duration` is applied.
        safety_factor : Union[float, Tuple[float, float]], default: (1.0, 2.0)
            The `capacity` is oversized by factor of `safety_factor`.
        duration : Union[float, Tuple[float, float]], default: 1.0
            Hours of peak demand power the tank holds.

        Returns
        -------
        capacity : float
            Autosized capacity in [kWh].

        Notes
        -----
        `capacity` = max(demand power)*duration*safety_factor
        """
        demand = np.asarray(demand) * float(self.time_step_ratio)
        safety_factor = self._get_property_value(safety_factor, (1.0, 2.0))
        duration = self._get_property_value(duration, 1.0)
        power = demand / seconds_to_hours(self.seconds_per_time_step)
        capacity = as_float(np.nanmax(power))*duration*safety_factor

        return capacity

    def reset(self):
        r"""Reset `StorageDevice` to initial state."""

        super().reset()
        self.__soc = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.__soc[0] = self.initial_soc
        self.__soc_initialized = np.zeros(self.episode_tracker.episode_time_steps, dtype=bool)
        self.__soc_initialized[0] = True
        self.__energy_balance = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.__gross_energy_charge = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32') if isinstance(self, ElectricDevice) and self.capacity > 0 else None
        self.__gross_energy_discharge = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32') if self.__gross_energy_charge is not None else None
        self.__stored_energy_transfer = 0.0
        self.__transfer_time_step = self.time_step
        self._balance_time_step = -1
        self._last_transfer_energy = 0.0
        self._terminal_observation_soc = None
        self._energy_events = []
        self._energy_event_step = self.time_step

class StorageTank(StorageDevice):
    r"""Base thermal energy storage class.

    Parameters
    ----------
    capacity : float, default: 0.0
        Maximum amount of energy the storage device can store in [kWh]. Must be >= 0.
    max_output_power : float, optional
        Maximum amount of power that the storage unit can output [kW].
    max_input_power : float, optional
        Maximum amount of power that the storage unit can use to charge [kW].
    
    Other Parameters
    ----------------
    **kwargs : Any
        Other keyword arguments used to initialize super class.
    """
    
    def __init__(self, capacity: float = None, max_output_power: float = None, max_input_power: float = None, **kwargs: Any):
        super().__init__(capacity = capacity, **kwargs)
        self.max_output_power = max_output_power
        self.max_input_power = max_input_power

    @property
    def max_output_power(self) -> float:
        r"""Maximum amount of power that the storage unit can output [kW]."""

        return self.__max_output_power

    @property
    def max_input_power(self) -> float:
        r"""Maximum amount of power that the storage unit can use to charge [kW]."""

        return self.__max_input_power

    @max_output_power.setter
    def max_output_power(self, max_output_power: float):
        assert max_output_power is None or max_output_power >= 0, '`max_output_power` must be >= 0.'
        self.__max_output_power = max_output_power

    @max_input_power.setter
    def max_input_power(self, max_input_power: float):
        assert max_input_power is None or max_input_power >= 0, '`max_input_power` must be >= 0.'
        self.__max_input_power = max_input_power

    def charge(self, energy: float):
        """Charges or discharges storage with respect to specified energy while considering `capacity` and `soc_init` limitations and, energy losses to the environment quantified by `efficiency`.

        Parameters
        ----------
        energy : float
            Energy to charge if (+) or discharge if (-) in [kWh].

        Notes
        -----
        `max_input_power` and `max_output_power` limit the terminal energy of a control step to power times
        step duration. The first call in a step can use all of it; a later call in the same step gets only
        what the earlier calls left: a transfer in one direction uses up its share of the step, so charging
        and discharging in the same step share it (``|E_in|/max_input_power + |E_out|/max_output_power <= step duration``).

        If charging, ``energy_final = min(energy_init + energy * one_way_efficiency, capacity)``, with
        ``one_way_efficiency = sqrt(efficiency)`` and energy limited by the remaining charge budget.
        If discharging, ``energy_final = max(min(minimum_energy, energy_init), energy_init + energy / one_way_efficiency)``,
        with energy limited by the remaining discharge budget.
        The resulting state of charge is ``soc = energy_final / capacity``.
        """
        _require_finite_energy(energy, self)
        # The power limits give one control step of transfer time: a later transfer in the same step gets
        # only what the earlier transfers, in either direction, left of it.
        t = self.time_step
        try:
            same_step_transfer = self._balance_time_step == t
        except AttributeError:
            same_step_transfer = False
        mip = self.max_input_power
        mop = self.max_output_power
        if mip is not None or mop is not None:
            seconds = self.seconds_per_time_step
            max_input_energy = None if mip is None else power_kw_to_energy_kwh(mip, seconds)
            max_output_energy = None if mop is None else power_kw_to_energy_kwh(mop, seconds)
            if energy >= 0:
                if max_input_energy is not None:
                    if same_step_transfer:
                        max_input_energy = _remaining_step_budget(
                            max_input_energy, getattr(self, '_step_transfer_input_energy', 0.0),
                            max_output_energy, getattr(self, '_step_transfer_output_energy', 0.0),
                        )
                    limit = to_dataset_resolution_energy(max_input_energy, self.time_step_ratio)
                    if type(energy) is float and type(limit) is float:
                        if limit == limit and limit < energy:
                            energy = limit
                    else:
                        energy = np.nanmin([energy, limit])
            else:
                if max_output_energy is not None:
                    if same_step_transfer:
                        max_output_energy = _remaining_step_budget(
                            max_output_energy, getattr(self, '_step_transfer_output_energy', 0.0),
                            max_input_energy, getattr(self, '_step_transfer_input_energy', 0.0),
                        )
                    limit = -to_dataset_resolution_energy(max_output_energy, self.time_step_ratio)
                    if type(energy) is float and type(limit) is float:
                        if limit == limit and limit > energy:
                            energy = limit
                    else:
                        energy = np.nanmax([limit, energy])

        if not same_step_transfer:
            self._step_transfer_input_energy = 0.0
            self._step_transfer_output_energy = 0.0

        if mip is None and mop is None and type(self) is StorageTank and StorageDevice.charge is _BASE_STORAGE_CHARGE:
            self._charge(energy)
        else:
            super().charge(energy)
        last = self._last_transfer_energy
        if last >= 0.0:
            self._step_transfer_input_energy = getattr(self, '_step_transfer_input_energy', 0.0) + last
        else:
            self._step_transfer_output_energy = getattr(self, '_step_transfer_output_energy', 0.0) - last

    def reset(self):
        r"""Reset `StorageTank` to initial state."""

        super().reset()
        self._step_transfer_input_energy = 0.0
        self._step_transfer_output_energy = 0.0

class Battery(StorageDevice, ElectricDevice):
    r"""Base electricity storage class.

    Parameters
    ----------
    capacity : float, default: 0.0
        Maximum amount of energy the storage device can store in [kWh]. Must be >= 0.
    nominal_power: float
        Maximum amount of electric power that the battery can use to charge or discharge.
    capacity_loss_coefficient : Union[float, Tuple[float, float]], default: (1e-5, 1e-4)
        Battery degradation: fraction of `capacity` lost per equivalent full cycle. The loss in a step is
        ``capacity_loss_coefficient * capacity * |terminal energy| / (2 * degraded_capacity)``.
    power_efficiency_curve: list, optional
        Round-trip efficiency as a function of the terminal power divided by `nominal_power`, as ``[[x, y], ...]``
        points. Each conversion uses the square root of the interpolated value. When omitted, a five-point curve is
        drawn from the random stream around `efficiency` (x points near 0, 0.3, 0.7, 0.8 and 1, values between
        0.85 and 1.0 times `efficiency`), so it depends on the seed.
    capacity_power_curve: list, optional
        Maximum charging power of the battery, as a fraction of `nominal_power`, as a function of the state of charge
        at the start of the step. When omitted, a three-point curve is drawn from the random stream (0.95 to 1.0 at an
        empty battery, 0.9 to 0.95 near 0.8 state of charge and 0.2 to 0.3 when full), so it depends on the seed.
    depth_of_discharge: Union[float, Tuple[float, float]], default: 1.0
        Maximum fraction of `capacity` that can be discharged. Discharging stops at a state of charge of
        ``1 - depth_of_discharge``. It also sets the default `initial_soc`.
    discharge_power_curve: list, default: [[0.0, 1.0], [1.0, 1.0]]
        Maximum discharging power of the battery, as a fraction of `nominal_power`, as a function of the state of
        charge at the start of the step. The default discharges at `nominal_power` at any state of charge.
    time_step_ratio : float, default: 1.0
        Ratio of the control step to the dataset step.

    Notes
    -----
    Energies here are per control step, at the battery terminals (the building side). `efficiency` is a
    round-trip value and each conversion keeps its square root, so charging :math:`E` stores
    :math:`E\sqrt{\eta}` and discharging :math:`E` takes :math:`E/\sqrt{\eta}` from storage, where
    :math:`\eta` is read from `power_efficiency_curve` at the applied power. Charging is limited by
    `capacity_power_curve` and by the degraded capacity; discharging by `discharge_power_curve` and by the
    floor ``(1 - depth_of_discharge) * capacity``. If `initial_soc` is omitted, the battery starts at that floor.

    Other Parameters
    ----------------
    **kwargs : Any
        Other keyword arguments used to initialize super classes.
    """
    
    def __init__(self, capacity: float = None, nominal_power: float = None, capacity_loss_coefficient: Union[float, Tuple[float, float]] = None, power_efficiency_curve: List[List[float]] = None, capacity_power_curve: List[List[float]] = None, depth_of_discharge: Union[float, Tuple[float, float]] = None, time_step_ratio: float = None, discharge_power_curve: List[List[float]] = None, **kwargs: Any):
        self.discharge_power_curve = discharge_power_curve
        self._efficiency_history = array('d')
        self._capacity_history = array('d')
        self._set_random_stream(kwargs.get('random_stream_version'), kwargs.get('random_stream_key'))
        self.random_seed = kwargs.get('random_seed', None)
        self.depth_of_discharge = depth_of_discharge
        super().__init__(capacity=capacity, nominal_power=nominal_power, time_step_ratio = time_step_ratio, **kwargs)
        self._capacity_history = array('d', [self.capacity])
        self.capacity_loss_coefficient = capacity_loss_coefficient
        self.power_efficiency_curve = power_efficiency_curve
        self.capacity_power_curve = capacity_power_curve
        self.time_step_ratio=time_step_ratio

    @StorageDevice.efficiency.getter
    def efficiency(self) -> float:
        """Current time step technical efficiency."""

        return self.efficiency_history[-1]
    
    @property
    def degraded_capacity(self) -> float:
        r"""Maximum amount of energy the storage device can store after degradation in [kWh]."""

        return self.capacity_history[-1]

    @property
    def current_state_of_health(self) -> float:
        r"""Current state-of-health (SOH) ratio ``clip(degraded_capacity / capacity, 0.0, 1.0)`` [dimensionless].

        Returns ``1.0`` when ``capacity <= 0`` and ``1.0`` before the first step (before :py:meth:`reset` or at
        ``time_step == 0`` prior to any charge or discharge transfer).
        """

        cap = float(self.capacity)
        if not np.isfinite(cap) or cap <= 0.0:
            return 1.0

        return float(clip_scalar(float(self.degraded_capacity) / cap, 0.0, 1.0))

    @property
    def state_of_health(self) -> np.ndarray:
        r"""State-of-health (SOH) ratio time series ``clip(degraded_capacity_t / capacity, 0.0, 1.0)`` up to ``time_step + 1`` [dimensionless].

        Returns an array of ones when ``capacity <= 0``, and ``np.array([1.0], dtype='float64')`` before the first
        step (before :py:meth:`reset` or at ``time_step == 0`` prior to any charge or discharge transfer).
        """

        t = getattr(self, 'time_step', None)
        n = 1 if t is None else max(int(t) + 1, 1)
        cap = float(self.capacity)
        if not np.isfinite(cap) or cap <= 0.0:
            return np.ones(n, dtype='float64')

        before = getattr(self, 'capacity_before_step', None)
        if before is None or t is None or int(t) <= 0:
            return np.full(n, self.current_state_of_health, dtype='float64')

        caps = np.full(n, np.nan, dtype='float64')
        upper = min(n - 1, max(len(before) - 1, 0))
        if upper > 0:
            caps[:upper] = before[1:upper + 1]
        caps[n - 1] = float(self.degraded_capacity)

        if np.isnan(caps).any():
            next_valid = float(self.degraded_capacity)
            if not np.isfinite(next_valid):
                next_valid = cap
            for idx in range(n - 1, -1, -1):
                if np.isfinite(caps[idx]):
                    next_valid = caps[idx]
                else:
                    caps[idx] = next_valid

        return np.clip(caps / cap, 0.0, 1.0)

    @property
    def equivalent_full_cycles(self) -> float:
        r"""Cumulative equivalent full cycles from accepted gross battery-terminal throughput over ``2 * capacity`` [cycles, dimensionless].

        Returns ``0.0`` before the first step (before :py:meth:`reset` or at ``time_step == 0`` prior to any transfer)
        and ``0.0`` when ``capacity <= 0``; the corresponding KPIs
        (``*_battery_health_equivalent_full_cycles_count``, ``*_ev_battery_health_equivalent_full_cycles_count``) are
        undefined (``NaN``) when nominal capacity is zero.
        """

        cap = float(self.capacity)
        if not np.isfinite(cap) or cap <= 0.0:
            return 0.0

        t = getattr(self, 'time_step', None)
        charge = getattr(self, 'gross_energy_charge', None)
        discharge = getattr(self, 'gross_energy_discharge', None)
        if charge is not None and discharge is not None:
            end_c = len(charge) if t is None else min(max(int(t) + 1, 0), len(charge))
            end_d = len(discharge) if t is None else min(max(int(t) + 1, 0), len(discharge))
            charge_series = np.asarray(charge[:end_c], dtype='float64')
            discharge_series = np.asarray(discharge[:end_d], dtype='float64')
            gross_kwh = (
                float(charge_series[np.isfinite(charge_series)].sum())
                + float(discharge_series[np.isfinite(discharge_series)].sum())
            )
            return float(max(0.0, gross_kwh) / (2.0 * cap))

        try:
            balances = self.energy_balance
        except AttributeError:
            return 0.0

        end = len(balances) if t is None else min(max(int(t) + 1, 0), len(balances))
        if end <= 0:
            return 0.0

        series = np.asarray(balances[:end], dtype='float64')
        finite = series[np.isfinite(series)]
        if finite.size == 0:
            return 0.0

        return float(np.abs(finite).sum() / (2.0 * cap))

    @property
    def capacity_fade_kwh(self) -> float:
        r"""Cumulative storage capacity lost to degradation ``max(0.0, capacity - degraded_capacity)`` in [kWh].

        Returns ``0.0`` when ``capacity <= 0`` and ``0.0`` before the first step (before :py:meth:`reset` or at
        ``time_step == 0`` prior to any charge or discharge transfer).
        """

        cap = float(self.capacity)
        degraded = float(self.degraded_capacity)
        if not np.isfinite(cap) or not np.isfinite(degraded) or cap <= 0.0:
            return 0.0

        return float(max(0.0, cap - degraded))

    @property
    def capacity_loss_coefficient(self) -> float:
        """Battery degradation: fraction of `capacity` lost per equivalent full cycle."""

        return self.__capacity_loss_coefficient

    @property
    def power_efficiency_curve(self) -> np.ndarray:
        """Round-trip efficiency curve as a 2 x N array: terminal power divided by `nominal_power` in row 0, efficiency in row 1."""

        return self.__power_efficiency_curve

    @property
    def capacity_power_curve(self) -> np.ndarray:
        """Charging power curve as a 2 x N array: state of charge in row 0, maximum power as a fraction of `nominal_power` in row 1."""

        return self.__capacity_power_curve
    
    @property
    def discharge_power_curve(self) -> np.ndarray:
        """Maximum discharge power of the battery as a fraction of `nominal_power`, as a function of its state of charge.

        Defaults to a flat curve at `nominal_power`. `capacity_power_curve` limits charging only.
        """

        return self.__discharge_power_curve

    @discharge_power_curve.setter
    def discharge_power_curve(self, discharge_power_curve: List[List[float]]):
        if discharge_power_curve is None:
            discharge_power_curve = [[0.0, 1.0], [1.0, 1.0]]

        self.__discharge_power_curve = validate_curve(discharge_power_curve, 'discharge_power_curve', efficiency=False)

    @property
    def time_step_ratio(self) -> float:
        """Ratio of the control step to the dataset step."""

        return self.__time_step_ratio
    
    @property
    def depth_of_discharge(self) -> float:
        """Maximum fraction of `capacity` that can be discharged; the state of charge stays at or above ``1 - depth_of_discharge``."""

        return self.__depth_of_discharge

    @property
    def efficiency_history(self) -> Sequence[float]:
        """Time series of technical efficiency."""

        return self._efficiency_history

    @property
    def capacity_history(self) -> Sequence[float]:
        """Time series of maximum amount of energy the storage device can store in [kWh]."""

        return self._capacity_history
    
    @StorageDevice.capacity.setter
    def capacity(self, capacity: Union[float, Tuple[float, float]]):
        StorageDevice.capacity.fset(self, capacity)
        self._capacity_history = array('d', [super().capacity])

    @efficiency.setter
    def efficiency(self, efficiency: Union[float, Tuple[float, float]]):
        if (
            type(self) is Battery
            and type(efficiency) is float
            and 0.0 < efficiency <= 1.0
            and StorageDevice.efficiency is _BASE_STORAGE_EFFICIENCY
            and Device.efficiency is _BASE_DEVICE_EFFICIENCY
        ):
            self._Device__efficiency = efficiency
            self._efficiency_history.append(efficiency)
            return
        StorageDevice.efficiency.fset(self, efficiency)
        self._efficiency_history.append(super().efficiency)

    def set_rated_efficiency(self, efficiency: Union[float, Tuple[float, float]]):
        r"""Replace the rated efficiency outside a simulation, e.g. with a datasheet value after autosizing.

        During simulation `efficiency` is read from `power_efficiency_curve` at every charge or discharge,
        and :py:meth:`reset` restores the first recorded value. Assigning `efficiency` directly therefore
        neither changes the simulated efficiency nor survives a reset. This method makes `efficiency`
        the reset value and rescales a generated `power_efficiency_curve` so that its rated point equals
        it. A user-supplied curve is left unchanged.

        Parameters
        ----------
        efficiency : Union[float, Tuple[float, float]]
            Rated efficiency. `None` or NaN draws the default, as the `efficiency` setter does.
        """

        StorageDevice.efficiency.fset(self, efficiency)
        rated = float(super().efficiency)
        self._efficiency_history = array('d', [rated])
        reference = getattr(self, '_curve_reference_efficiency', None)

        if reference is not None and reference > 0.0 and rated != reference:
            curve = np.array(self.__power_efficiency_curve, dtype=float)
            curve[1] = curve[1]*(rated/reference)
            self.__power_efficiency_curve = curve
            self._curve_reference_efficiency = rated

    @capacity_loss_coefficient.setter
    def capacity_loss_coefficient(self, capacity_loss_coefficient: Union[float, Tuple[float, float]]):
        capacity_loss_coefficient = self._get_property_value(capacity_loss_coefficient, (1e-5, 1e-4))
        assert 0.0 <= capacity_loss_coefficient <= 1.0, 'capacity_loss_coefficient must be >= 0.0 and <= 1.0.'
        self.__capacity_loss_coefficient = capacity_loss_coefficient

    @power_efficiency_curve.setter
    def power_efficiency_curve(self, power_efficiency_curve: List[List[float]]):
        # A generated curve is expressed relative to the rated efficiency it was drawn from,
        # so `set_rated_efficiency` can rescale it; a user-supplied curve is kept as given.
        self._curve_reference_efficiency = float(self.efficiency) if power_efficiency_curve is None else None

        if power_efficiency_curve is None:
            power_efficiency_curve = [
                [0, self.numpy_random_state.uniform(self.efficiency*0.85, self.efficiency*0.90)],
                [self.numpy_random_state.uniform(0.25, 0.35), self.numpy_random_state.uniform(self.efficiency*0.90, self.efficiency*0.95)],
                [self.numpy_random_state.uniform(0.65, 0.75), self.numpy_random_state.uniform(self.efficiency*0.98, self.efficiency*1.0)],
                [self.numpy_random_state.uniform(0.75, 0.85), self.efficiency],
                [1, self.numpy_random_state.uniform(self.efficiency*0.95, self.efficiency*0.98)]
            ]
        else:
            pass

        self.__power_efficiency_curve = validate_curve(power_efficiency_curve, 'power_efficiency_curve', efficiency=True)

    @capacity_power_curve.setter
    def capacity_power_curve(self, capacity_power_curve: List[List[float]]):
        if capacity_power_curve is None:
            capacity_power_curve = [
                [0.0, self.numpy_random_state.uniform(0.95, 1.0)],
                [self.numpy_random_state.uniform(0.75, 0.85), self.numpy_random_state.uniform(0.90, 0.95)],
                [1.0, self.numpy_random_state.uniform(0.20, 0.30)]
            ]
        else:
            pass

        self.__capacity_power_curve = validate_curve(capacity_power_curve, 'capacity_power_curve', efficiency=False)

    @StorageDevice.initial_soc.setter
    def initial_soc(self, initial_soc: float):
        initial_soc = 1.0 - self.depth_of_discharge if initial_soc is None else initial_soc
        StorageDevice.initial_soc.fset(self, initial_soc)

    @depth_of_discharge.setter
    def depth_of_discharge(self, depth_of_discharge: float):
        depth_of_discharge = self._get_property_value(depth_of_discharge, 1.0)
        assert 0.0 <= depth_of_discharge <= 1.0, 'depth_of_discharge must be >= 0.0 and <= 1.0.'
        self.__depth_of_discharge = depth_of_discharge

    @time_step_ratio.setter
    def time_step_ratio(self, time_step_ratio: float):
        self.__time_step_ratio = self._get_property_value(time_step_ratio, 1.0)     

    def get_metadata(self) -> Mapping[str, Any]:
        return {
            **super().get_metadata(),
            'depth_of_discharge': self.depth_of_discharge,
            'capacity_loss_coefficient': self.capacity_loss_coefficient,
            'power_efficiency_curve': self.power_efficiency_curve,
            'capacity_power_curve': self.capacity_power_curve,
            'discharge_power_curve': self.discharge_power_curve,
        }

    def charge(
        self,
        energy: float,
        *,
        duration_seconds: float = None,
        soc_floor: float = None,
        soc_ceiling: float = None,
    ):
        """Charges or discharges storage with respect to specified energy while considering `capacity` degradation and `soc_init` 
        limitations, losses to the environment quantified by `efficiency`, `power_efficiency_curve` and `capacity_power_curve`.

        Parameters
        ----------
        energy : float
            Energy to charge if (+) or discharge if (-) in [kWh].
        duration_seconds : float, optional
            Time within the step during which the energy is transferred, e.g. an electric vehicle
            plugged in for part of the step. Power limits and the power-dependent efficiency refer to
            this time. Defaults to the whole step.
        soc_floor : float, optional
            Discharging stops at this SOC if it is above the depth-of-discharge limit.
        soc_ceiling : float, optional
            Charging stops at this SOC if it is below the degraded-capacity limit.

        Notes
        -----
        The power curves limit the terminal energy of a control step, read at the stored energy before the
        step's first transfer. The first call in a step can use all of it; a later call in the same step gets
        only what the earlier calls left: a transfer in one direction uses up its share of the step, so
        charging and discharging in the same step share it (``|E_in|/P_in + |E_out|/P_out <= step duration``).
        Capacity and depth-of-discharge limits use the current stored energy.
        """
        _require_finite_energy(energy, self)

        t = self.time_step
        degraded_capacity = self.degraded_capacity
        cbs = self.capacity_before_step
        cbs_val = cbs[t]
        if cbs_val != cbs_val:
            cbs[t] = degraded_capacity
        energy_init = self.energy_init
        try:
            same_step_transfer = self._balance_time_step == t
        except AttributeError:
            same_step_transfer = False
        # Read by subclasses whose power limits depend on the transfer time.
        self._transfer_seconds = duration_seconds
        try:
            energy, efficiency = self._limit_charge_energy(
                energy, energy_init, degraded_capacity,
                duration_seconds=duration_seconds, soc_floor=soc_floor, soc_ceiling=soc_ceiling,
            )
        finally:
            self._transfer_seconds = None
        # One efficiency entry per operation: the efficiency at the power finally applied.
        self.efficiency = efficiency
        if not same_step_transfer:
            # The first transfer of a step fixes the energy its power budget is read at.
            self._step_transfer_start_energy = energy_init
            self._step_transfer_input_energy = 0.0
            self._step_transfer_output_energy = 0.0
        super()._charge(energy, energy_init=energy_init)
        last = self._last_transfer_energy
        if last >= 0.0:
            self._step_transfer_input_energy = getattr(self, '_step_transfer_input_energy', 0.0) + last
        else:
            self._step_transfer_output_energy = getattr(self, '_step_transfer_output_energy', 0.0) - last
        ratio = self.time_step_ratio
        ratio = 1.0 if ratio in (None, 0) else ratio
        cap = as_float(self.capacity)
        stored_after = max(float(self.soc[t]) * cap, 0.0) if cap > 0.0 else 0.0
        if same_step_transfer and len(self._capacity_history) > 1:
            deg = degraded_capacity - self.degrade(last)
            if last < 0.0 and deg < stored_after:
                deg = stored_after
            self._capacity_history[-1] = deg if deg >= 0.0 or deg != deg else 0.0
            dataset_resolution_balance = last / ratio
        else:
            deg = degraded_capacity - self.degrade()
            if last < 0.0 and deg < stored_after:
                deg = stored_after
            self._capacity_history.append(deg if deg >= 0.0 or deg != deg else 0.0)
            dataset_resolution_balance = self.energy_balance[t] / ratio
        self.update_electricity_consumption(dataset_resolution_balance, enforce_polarity=False)

    def preview_charge(self, energy: float) -> float:
        """Energy that :py:meth:`charge` would apply for `energy`, without changing the battery.

        Parameters
        ----------
        energy : float
            Energy to charge if (+) or discharge if (-) in [kWh], in the units :py:meth:`charge` takes.

        Returns
        -------
        energy : float
            The requested energy limited by the power curves, the capacity and the depth of discharge,
            in the same units.
        """

        energy, _ = self._limit_charge_energy(energy, self.energy_init, self.degraded_capacity)
        return energy

    def force_set_soc(self, soc: float):
        """Assign an external SOC in [0, 1] of `capacity`, storing at most the degraded capacity.

        An EV arrival SOC is a fraction of the nominal capacity. After degradation, the stored energy is
        limited to `degraded_capacity`, as charging is (#487).
        """
        capacity = as_float(self.capacity)
        if np.isfinite(soc) and 0.0 <= soc <= 1.0 and capacity > 0.0:
            degraded_capacity = max(float(self.degraded_capacity), 0.0)
            if float(soc)*capacity > degraded_capacity:
                # The SOC series is float32: keep the stored value at or below the degraded capacity.
                limit = np.float32(degraded_capacity/capacity)
                if float(limit)*capacity > degraded_capacity:
                    limit = np.nextafter(limit, np.float32(0.0))
                soc = float(limit)
        super().force_set_soc(soc)

    def _limit_charge_energy(
        self, energy: float, energy_init: float, degraded_capacity: float, *,
        duration_seconds: float = None, soc_floor: float = None, soc_ceiling: float = None,
    ) -> Tuple[float, float]:
        """Limit a requested charge (+) or discharge (-) and return it with the efficiency at that power.

        `energy` and the returned energy are dataset-resolution kWh, as :py:meth:`charge` takes them. The
        efficiency is evaluated twice, at the requested and then at the limited power, as the battery
        model always has; only the last value is returned.

        The power curves limit the energy of a control step, read at the energy before the step's first
        transfer. A later transfer in the same step gets only what the earlier transfers left of it, in
        either direction (see :py:func:`_remaining_step_budget`).
        """

        # Public control paths pass dataset-resolution kWh; physical limits are per control step.
        ratio = self.time_step_ratio
        ratio = 1.0 if ratio in (None, 0) else ratio
        requested_energy = (energy if type(energy) is float else float(energy)) * ratio
        seconds = float(self.seconds_per_time_step if duration_seconds is None else duration_seconds)
        raw_hours = (0.0 if seconds < 0.0 else seconds) / 3600.0
        step_hours = 1.0e-12 if raw_hours < 1.0e-12 else raw_hours
        efficiency = self.efficiency
        t = self.time_step
        try:
            same_step_transfer = self._balance_time_step == t
        except AttributeError:
            same_step_transfer = False
        budget_energy = getattr(self, '_step_transfer_start_energy', energy_init) if same_step_transfer else energy_init
        standard_eff = (
            type(self) is Battery
            and type(self).get_current_efficiency is _BASE_BATTERY_GET_CURRENT_EFFICIENCY
            and type(self)._validated_efficiency is _BASE_BATTERY_VALIDATED_EFFICIENCY
            and 'get_current_efficiency' not in self.__dict__
            and '_validated_efficiency' not in self.__dict__
        )

        if requested_energy >= 0:
            raw_in = float(self.get_max_input_power(energy_init=budget_energy))
            max_input_power = raw_in if raw_in >= 0.0 or raw_in != raw_in else 0.0
            max_input_energy = max_input_power * raw_hours
            if same_step_transfer:
                output_used = getattr(self, '_step_transfer_output_energy', 0.0)
                if output_used > 0.0:
                    raw_out = float(self._step_share_power(False, budget_energy))
                    max_output_energy = (raw_out if raw_out >= 0.0 or raw_out != raw_out else 0.0) * raw_hours
                else:
                    max_output_energy = None
                max_input_energy = _remaining_step_budget(
                    max_input_energy, getattr(self, '_step_transfer_input_energy', 0.0), max_output_energy, output_used,
                )
            limited_energy = min(requested_energy, max_input_energy)
            cap = self.capacity
            cap_denom = cap if cap >= ZERO_DIVISION_PLACEHOLDER or cap != cap else ZERO_DIVISION_PLACEHOLDER
            if float(_NP_FLOAT32(degraded_capacity / cap_denom)) <= float(_NP_FLOAT32(energy_init / cap_denom)):
                energy_wrt_degrade = 0.0
            else:
                energy_wrt_degrade = max(degraded_capacity - energy_init, 0.0)
            clc = self.capacity_loss_coefficient
            if clc > 0.0:
                deg_denom = (
                    degraded_capacity
                    if degraded_capacity >= ZERO_DIVISION_PLACEHOLDER or degraded_capacity != degraded_capacity
                    else ZERO_DIVISION_PLACEHOLDER
                )
                degrade_rate = clc * cap / (2.0 * deg_denom)
            else:
                degrade_rate = 0.0
            ceiling_headroom = (
                max(float(soc_ceiling) * cap - energy_init, 0.0) if soc_ceiling is not None else None
            )

            for i in range(2):
                efficiency = self._validated_efficiency(self.get_current_efficiency(abs(limited_energy) / step_hours))
                one_way = efficiency**0.5
                denom = one_way + degrade_rate
                capacity_limited_energy = energy_wrt_degrade / (
                    denom if denom >= ZERO_DIVISION_PLACEHOLDER or denom != denom else ZERO_DIVISION_PLACEHOLDER
                )
                if ceiling_headroom is not None:
                    one_way_denom = (
                        one_way if one_way >= ZERO_DIVISION_PLACEHOLDER or one_way != one_way else ZERO_DIVISION_PLACEHOLDER
                    )
                    capacity_limited_energy = min(capacity_limited_energy, ceiling_headroom / one_way_denom)
                new_limited = min(requested_energy, max_input_energy, capacity_limited_energy)
                if i == 0 and standard_eff and new_limited == limited_energy:
                    limited_energy = new_limited
                    break
                limited_energy = new_limited

            return limited_energy / ratio, efficiency

        raw_out = float(self.get_max_output_power(energy_init=budget_energy))
        max_output_power = raw_out if raw_out >= 0.0 or raw_out != raw_out else 0.0
        max_output_energy = max_output_power * raw_hours
        if same_step_transfer:
            input_used = getattr(self, '_step_transfer_input_energy', 0.0)
            if input_used > 0.0:
                raw_in = float(self._step_share_power(True, budget_energy))
                max_input_energy = (raw_in if raw_in >= 0.0 or raw_in != raw_in else 0.0) * raw_hours
            else:
                max_input_energy = None
            max_output_energy = _remaining_step_budget(
                max_output_energy, getattr(self, '_step_transfer_output_energy', 0.0), max_input_energy, input_used,
            )
        requested_output = abs(requested_energy)
        limited_output = min(requested_output, max_output_energy)
        soc_limit_wrt_dod = 1.0 - self.depth_of_discharge
        minimum_energy = soc_limit_wrt_dod * self.capacity
        available_dod_energy = max(energy_init - minimum_energy, 0.0)

        for i in range(2):
            efficiency = self._validated_efficiency(self.get_current_efficiency(limited_output / step_hours))
            if soc_floor is not None:
                eff_minimum_energy = max(minimum_energy, float(soc_floor) * self.capacity)
                eff_available_dod = max(energy_init - eff_minimum_energy, 0.0)
            else:
                eff_available_dod = available_dod_energy
            dod_limited_output = eff_available_dod * efficiency**0.5
            new_limited = min(requested_output, max_output_energy, dod_limited_output)
            if i == 0 and standard_eff and new_limited == limited_output:
                limited_output = new_limited
                break
            limited_output = new_limited

        return -limited_output / ratio, efficiency

    def _step_share_power(self, charging: bool, energy_init: float) -> float:
        """Power limit, in [kW], that sets the share of a control step a transfer in one direction takes."""

        return self.get_max_input_power(energy_init=energy_init) if charging \
            else self.get_max_output_power(energy_init=energy_init)

    def _validated_efficiency(self, efficiency: float) -> float:
        """`efficiency` as the `efficiency` setter would store it, without storing it."""

        if efficiency is None or math.isnan(efficiency):
            # The setter draws a random default for a missing value; keep the last value instead of
            # consuming the random stream for an intermediate evaluation.
            return self.efficiency

        assert efficiency <= 1.0, 'efficiency must be <= 1.0 for storage devices.'
        assert efficiency > 0, 'efficiency must be > 0.'
        # The setter stores the history as C doubles, which `efficiency` reads back as a Python float.
        return float(efficiency)

    def _minimum_soc(self) -> float:
        return clip_scalar(1.0 - self.depth_of_discharge, 0.0, 1.0)

    def next_time_step(self):
        super().next_time_step()
        if self.time_step < len(self.capacity_before_step):
            self.capacity_before_step[self.time_step] = self.degraded_capacity

    def get_max_output_power(self, energy_init: float = None) -> float:
        r"""Get maximum output power while considering `discharge_power_curve` limitations.

        Returns
        -------
        max_output_power : float
            Maximum amount of power that the storage unit can output [kW].
        """

        energy_init = self.energy_init if energy_init is None else energy_init
        return self._curve_power_kw(self.discharge_power_curve, energy_init)

    def get_max_input_power(self, energy_init: float = None) -> float:
        r"""Get maximum input power while considering `capacity_power_curve` limitations.

        Returns
        -------
        max_input_power : float
            Maximum amount of power that the storage unit can use to charge [kW].
        """

        #The initial SOC is the previous SOC minus the energy losses
        energy_init = self.energy_init if energy_init is None else energy_init
        return self._curve_power_kw(self.capacity_power_curve, energy_init)

    def _curve_power_kw(self, curve: np.ndarray, energy_init: float) -> float:
        """`nominal_power` times `curve` interpolated at the state of charge of `energy_init`, in [kW].

        Outside its x range the curve keeps its end values.
        """

        cap = self.capacity
        soc = energy_init / (cap if cap >= ZERO_DIVISION_PLACEHOLDER or cap != cap else ZERO_DIVISION_PLACEHOLDER)
        if not math.isfinite(soc):
            return np.nan

        return self.nominal_power*_interpolate_clamped(curve, soc)

    def get_current_efficiency(self, power: float) -> float:
        r"""Get technical efficiency while considering `power_efficiency_curve` limitations.

        Returns
        -------
        efficiency : float
            Technical efficiency.
        """

        # Efficiency curves are defined on normalized average power, not kWh per step.
        # Outside its x range the curve keeps its end values.
        npow = self.nominal_power
        p_f = power if type(power) is float else float(power)
        denom = npow if npow >= ZERO_DIVISION_PLACEHOLDER or npow != npow else ZERO_DIVISION_PLACEHOLDER
        ratio = abs(p_f) / denom
        if ratio < 0.0:
            power_normalized = 0.0
        elif ratio > 1.0:
            power_normalized = 1.0
        else:
            power_normalized = ratio
        if not math.isfinite(power_normalized):
            return np.nan

        return _interpolate_clamped(self.power_efficiency_curve, power_normalized)

    def degrade(self, energy_balance: float = None) -> float:
        r"""Get amount of capacity degradation.

        Parameters
        ----------
        energy_balance : float, optional
            Terminal energy in control-step [kWh] to evaluate degradation for. Defaults to
            ``self.energy_balance[self.time_step]``.

        Returns
        -------
        capacity : float
            Capacity lost in [kWh].
        """

        # Calculating the degradation of the battery: new max. capacity of the battery after charge/discharge
        balance = float(self.energy_balance[self.time_step]) if energy_balance is None else float(energy_balance)
        capacity_degrade = self.capacity_loss_coefficient*self.capacity*abs(balance)/(2*max(self.degraded_capacity, ZERO_DIVISION_PLACEHOLDER))
        return capacity_degrade
    
    def autosize(
        self, demand: float, duration: Union[float, Tuple[float, float]] = None, parallel: bool = None, safety_factor: Union[float, Tuple[float, float]] = None,
        sizing_data: pd.DataFrame = None
    ) -> Tuple[float, float, float, float, float, float]:
        r"""Randomly selects a battery from the internally defined real world manufacturer model and autosizes its parameters.

        The total capacity and nominal power are autosized using average demand power for a specified duration. It is assumed that
        there is no limit on the number of batteries that can be connected in series or parallel for any of the battery models.

        Parameters
        ----------
        demand : float
            Building energy demand in [kWh] at dataset resolution. Converted
            to average control-step power in [kW] before applying duration.
        duration : Union[float, Tuple[float, float]], default : (1.5, 3.5)
            Number of hours the sized battery should be able to meet demand.
        parallel : bool, default : False
            Whether to assume multiple batteries are connected in parallel so
            that the maximum nominal power is the product of the unit count and
            the nominal_power of one battery i.e., increasing number of battery
            units also increases nominal power.
        safety_factor : Union[float, Tuple[float, float]], default: 1.0
            The `target capacity is oversized by factor of `safety_factor`.

        Returns
        -------
        capacity : float
            Selected battery's autosized capacity to meet demand for duration.
        nominal_power : float
            Selected battery's autosized nominal power to meet demand for duration.
        depth_of_discharge : float
            Selected battery depth-of-discharge.
        efficiency : float
            Selected battery efficiency.
        loss_coefficient : float
            Selected battery loss coefficient.
        capacity_loss_coefficient : float
            Selected battery capacity loss coefficient.
        sizing_data: pd.DataFrame, optional
            The sizing dataframe from which batteries systems are sampled from. If initialized from
            py:class:`citylearn.citylearn.CityLearnEnv`, the data is parsed in when autosizing
            a building's battery. If the dataframe is not provided it is read in using
            :py:meth:`citylearn.data.DataSet.get_battery_sizing_data`.

        Notes
        -----
        Data source: https://github.com/intelligent-environments-lab/CityLearn/tree/master/citylearn/data/misc/battery_choices.yaml.
        """

        demand = float(demand) * self.time_step_ratio / seconds_to_hours(self.seconds_per_time_step)
        duration = self._get_property_value(duration, (1.5, 3.5))
        safety_factor = self._get_property_value(safety_factor, 1.0)
        parallel = False if parallel is None else parallel

        sizing_data = DataSet().get_battery_sizing_data() if sizing_data is None else sizing_data
        choices = sizing_data[sizing_data['nominal_power']<=demand].copy()

        if choices.shape[0] == 0:
            choices = sizing_data.sort_values('nominal_power').iloc[0:1].copy()
        
        else:
            pass
        
        choices = choices.to_dict('index')
        choice = self.numpy_random_state.choice(list(choices.keys()))
        target_capacity = demand*duration*safety_factor
        unit_count = max(1, math.floor(target_capacity/choices[choice]['capacity']))
        
        capacity = choices[choice]['capacity']*unit_count
        nominal_power = choices[choice]['nominal_power']*max(1.0, unit_count*int(parallel))
        depth_of_discharge = choices[choice]['depth_of_discharge']
        efficiency = choices[choice]['efficiency']
        loss_coefficient = choices[choice]['loss_coefficient']
        capacity_loss_coefficient = choices[choice]['capacity_loss_coefficient']
        
        self._autosize_config = {
            'model': choice,
            'demand': demand,
            'duration': duration,
            'safety_factor': safety_factor,
            'unit_count': unit_count,
            **choices[choice],
        }

        return capacity, nominal_power, depth_of_discharge, efficiency, loss_coefficient, capacity_loss_coefficient

    def as_dict(self) -> dict:
        """
        Return a dictionary representation of the current state for use in rendering or logging.
        """
        return {
            'Battery Soc-%': self.soc[self.time_step],
            'Battery (Dis)Charge-kWh': self.energy_balance[self.time_step]
        }

    def reset(self):
        r"""Reset `Battery` to initial state."""

        super().reset()
        for attr in ('_rejoined_storage_lineage_id', '_deactivated_at_step', '_activated_at_step', '_activation_capacity'):
            self.__dict__.pop(attr, None)
        self._efficiency_history = self._efficiency_history[0:1]
        self._capacity_history = self._capacity_history[0:1]
        self.capacity_before_step = np.full(self.episode_tracker.episode_time_steps, np.nan)
        self.capacity_before_step[0] = self.degraded_capacity
        self._step_transfer_start_energy = self.energy_init
        self._step_transfer_input_energy = 0.0
        self._step_transfer_output_energy = 0.0


_BASE_DEVICE_EFFICIENCY = Device.efficiency
_BASE_SCALE_ELECTRICITY_CONSUMPTION = ElectricDevice._scale_electricity_consumption
_BASE_STORAGE_EFFICIENCY = StorageDevice.efficiency
_BASE_STORAGE_CHARGE = StorageDevice.charge
_BASE_STORAGE_ENERGY_INIT = StorageDevice.energy_init
_BASE_STORAGE_TRANSFER = StorageDevice.stored_energy_transfer
_BASE_BATTERY_GET_CURRENT_EFFICIENCY = Battery.get_current_efficiency
_BASE_BATTERY_VALIDATED_EFFICIENCY = Battery._validated_efficiency


class DeferrableAppliance(ElectricDevice):
    """Generic deferrable appliance with sparse cycle requests and fixed kWh/step profiles."""

    SENTINEL_TIME_STEP = -1.0
    _cycle_index = None  # Older serialized appliances rebuild this lazily.
    _horizon_deadline_cache = None

    def __init__(
        self,
        deferrable_appliance_simulation: DeferrableApplianceSimulation,
        name: str = None,
        trigger_threshold: float = 0.5,
        **kwargs,
    ):
        self.deferrable_appliance_simulation = deferrable_appliance_simulation
        self.name = name
        default_trigger_threshold = 0.5
        if trigger_threshold is None:
            threshold = default_trigger_threshold
        else:
            try:
                threshold = float(trigger_threshold)
            except (TypeError, ValueError):
                threshold = default_trigger_threshold
        if not np.isfinite(threshold):
            threshold = default_trigger_threshold
        self.trigger_threshold = float(np.clip(threshold, 0.0, 1.0))
        self.__past_action_values = None
        self.__cycle_state: Dict[str, str] = {}
        self.__cycle_start_time_steps: Dict[str, int] = {}
        self.__cycle_completion_time_steps: Dict[str, int] = {}
        self.__cycle_missed_time_steps: Dict[str, int] = {}
        self.__cycle_missed_observation_steps: Dict[str, int] = {}
        self.__cycle_missed_by_observation_step: Dict[int, List[str]] = {}
        self.__cycle_cancelled_time_steps: Dict[str, int] = {}
        super().__init__(**kwargs)

    @property
    def deferrable_appliance_simulation(self) -> DeferrableApplianceSimulation:
        return self.__deferrable_appliance_simulation

    @deferrable_appliance_simulation.setter
    def deferrable_appliance_simulation(self, value: DeferrableApplianceSimulation):
        self.__deferrable_appliance_simulation = value
        self._cycle_index = None
        self._horizon_deadline_cache = None

    @property
    def name(self) -> str:
        return self.__name

    @name.setter
    def name(self, value: str):
        self.__name = value

    @property
    def past_action_values(self) -> np.ndarray:
        return self.__past_action_values

    @property
    def cycle_state(self) -> Mapping[str, str]:
        return dict(self.__cycle_state)

    def reset(self):
        super().reset()
        self._cycle_index = None
        self._horizon_deadline_cache = None
        self._last_started_local_time_step = -1
        self._validate_cycle_profiles_against_nominal_power()
        self.__past_action_values = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.__cycle_state = {}
        self.__cycle_start_time_steps = {}
        self.__cycle_completion_time_steps = {}
        self.__cycle_missed_time_steps = {}
        self.__cycle_missed_observation_steps = {}
        self.__cycle_missed_by_observation_step = {}
        self.__cycle_cancelled_time_steps = {}
        from citylearn.internal.deferrable_service_audit import ServiceLedger
        episode_start = int(self.episode_tracker.episode_start_time_step or 0)
        self._service_ledger = ServiceLedger(
            episode_start, episode_start + int(self.episode_tracker.episode_time_steps) - 1,
        )
        self.action_feedback_last_start_requested = np.zeros(self.episode_tracker.episode_time_steps, dtype=bool)
        self.action_feedback_last_start_applied = np.zeros(self.episode_tracker.episode_time_steps, dtype=bool)
        self.action_feedback_start_blocked = np.zeros(self.episode_tracker.episode_time_steps, dtype=bool)
        for reason in (
            'availability',
            'power_limit',
            'soc_limit',
            'building_headroom',
            'phase_headroom',
            'export_headroom',
            'outage',
            'deferrable_window',
        ):
            setattr(
                self,
                f'action_feedback_clip_reason_{reason}',
                np.zeros(self.episode_tracker.episode_time_steps, dtype=bool),
            )

        episode_start = int(getattr(self.episode_tracker, 'episode_start_time_step', 0) or 0)
        for cycle in self.deferrable_appliance_simulation.flexibility_schedule:
            cycle_id = cycle['cycle_id']
            if int(cycle['latest_start_time_step']) < episode_start:
                self._set_cycle_state(cycle_id, 'expired_before_episode')
            else:
                self._set_cycle_state(cycle_id, 'pending')

    def skip_cycles_before(self, global_time_step: int):
        """Exclude requests that expired before an asset/member became active.

        Dynamic topology may introduce a member or reinstall an appliance after
        the episode has started.  Requests whose admissible start window has
        already closed were never offered to the controller and must therefore
        not be reported as missed service, even when their completion deadline
        lies after activation.
        """

        activation = int(global_time_step)
        self._service_ledger.activation = activation
        for cycle in self.deferrable_appliance_simulation.flexibility_schedule:
            cycle_id = cycle['cycle_id']
            if (
                self.__cycle_state.get(cycle_id) == 'pending'
                and int(cycle['latest_start_time_step']) < activation
            ):
                self._set_cycle_state(cycle_id, 'expired_before_activation')

    def next_time_step(self):
        super().next_time_step()
        self._update_cycle_states()

    def start_cycle(self, action_value: float):
        """Start next pending cycle when the ON command is active and the request is feasible."""

        if self.__past_action_values is None:
            self.__past_action_values = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')

        try:
            action_scalar = float(action_value)
        except (TypeError, ValueError):
            action_scalar = 0.0
        if not np.isfinite(action_scalar):
            action_scalar = 0.0
        self.__past_action_values[self.time_step] = action_scalar
        self._update_cycle_states()

        if not self._is_start_command(action_scalar):
            return

        cycle = self._next_pending_cycle()
        if cycle is None:
            return

        current_global = self._current_global_time_step()
        if not self._can_start_cycle(cycle, current_global):
            if self._cycle_in_episode_horizon(cycle) and current_global > self._effective_latest_start_time_step(cycle):
                self._mark_missed(cycle, current_global)
            return
        if not self._cycle_respects_nominal_power(cycle):
            return

        cycle_id = cycle['cycle_id']
        self._set_cycle_state(cycle_id, 'running')
        self.__cycle_start_time_steps[cycle_id] = current_global
        self._last_started_local_time_step = int(self.time_step)
        self._service_ledger.start(cycle, current_global)

        for offset, energy_kwh in enumerate(cycle['load_profile']):
            step = self.time_step + offset
            if 0 <= step < self.episode_tracker.episode_time_steps:
                ratio = self.time_step_ratio if self.time_step_ratio not in (None, 0) else 1.0
                self._ElectricDevice__electricity_consumption[step] = (
                    float(self._ElectricDevice__electricity_consumption[step]) + float(energy_kwh) / ratio
                )

    def preview_start_energy_kwh(self, action_value: float) -> float:
        """Return current-step energy that would be added if ``action_value`` starts a cycle."""

        profile = self.preview_start_profile_kwh(action_value)
        return float(profile[0]) if profile.size > 0 else 0.0

    def preview_start_profile_kwh(self, action_value: float) -> np.ndarray:
        """Return the full profile that would be added if ``action_value`` starts a cycle."""

        self._update_cycle_states()
        if not self._is_start_command(action_value):
            return np.zeros(0, dtype='float32')

        cycle = self._next_pending_cycle()
        if cycle is None:
            return np.zeros(0, dtype='float32')

        if not self._can_start_cycle(cycle, self._current_global_time_step()):
            return np.zeros(0, dtype='float32')
        if not self._cycle_respects_nominal_power(cycle):
            return np.zeros(0, dtype='float32')

        return np.array(cycle['load_profile'], dtype='float32')

    def cancel_pending_and_running(self, global_time_step: Optional[int] = None, reason: str = 'asset_removed'):
        """Cancel future service after a dynamic topology removal."""

        current_global = self._current_global_time_step() if global_time_step is None else int(global_time_step)
        self._service_ledger.cancel(current_global, reason)
        for cycle in self.deferrable_appliance_simulation.flexibility_schedule:
            cycle_id = cycle['cycle_id']
            if (self.__cycle_state.get(cycle_id) in {'pending', 'running'}
                    or (cycle_id in self._service_ledger.starts and cycle_id not in self._service_ledger.finished)):
                self._set_cycle_state(cycle_id, 'cancelled')
                self.__cycle_cancelled_time_steps[cycle_id] = current_global

        local_step = int(self.time_step)
        if self._ElectricDevice__electricity_consumption is not None and local_step < len(self._ElectricDevice__electricity_consumption):
            self._ElectricDevice__electricity_consumption[local_step:] = 0.0

    def interrupt_running_cycles(self) -> int:
        """Stop the running cycles after the current step, e.g. when an outage cuts their supply.

        The energy the cycles booked for later steps is removed and they become missed, so the service KPIs count
        them as not delivered. Energy already consumed, including at the current step, is kept. Returns the number
        of cycles interrupted.
        """

        current_global = self._current_global_time_step()
        local_step = int(self.time_step)
        ratio = self.time_step_ratio if self.time_step_ratio not in (None, 0) else 1.0
        consumption = self._ElectricDevice__electricity_consumption
        interrupted = 0

        for cycle in list(self._get_cycle_index().running()):
            cycle_id = cycle['cycle_id']
            start = self.__cycle_start_time_steps.get(cycle_id)
            if start is None:
                continue
            offset = current_global - int(start)
            for later, energy_kwh in enumerate(cycle['load_profile'][offset + 1:], start=1):
                step = local_step + later
                if 0 <= step < len(consumption):
                    consumption[step] = max(float(consumption[step]) - float(energy_kwh) / ratio, 0.0)
            self._set_cycle_state(cycle_id, 'missed')
            self.__cycle_missed_time_steps[cycle_id] = current_global
            self._record_missed_observation_step(cycle_id, current_global + 1)
            self._service_ledger.interrupt(cycle_id, step=current_global)
            interrupted += 1

        return interrupted

    def observations(self, time_step: Optional[int] = None) -> Mapping[str, float]:
        readonly_override = time_step is not None and int(time_step) != int(self.time_step)
        if not readonly_override:
            self._update_cycle_states()
            obs_local = int(self.time_step)
            current_global = self._current_global_time_step()
            cycle = self._current_or_next_cycle()
            cycle_state = self.__cycle_state.get(cycle['cycle_id'], 'pending') if cycle is not None else None
            just_missed = self._just_missed_cycle(current_global) is not None if cycle is not None else False
        else:
            obs_local = int(time_step)
            current_global = self._global_time_step_for(obs_local)
            cycle, cycle_state, just_missed = self._readonly_cycle_view_at(current_global)

        step_hours = max(float(self.seconds_per_time_step) / 3600.0, 1.0e-6)

        if cycle is None:
            return {
                'pending': 0.0,
                'running': 0.0,
                'can_start': 0.0,
                'deadline_missed': 0.0,
                'earliest_start_time_step': self.SENTINEL_TIME_STEP,
                'latest_start_time_step': self.SENTINEL_TIME_STEP,
                'deadline_time_step': self.SENTINEL_TIME_STEP,
                'hours_until_latest_start': -1.0,
                'hours_until_deadline': -1.0,
                'slack_steps': -1.0,
                'slack_ratio': -1.0,
                'urgency_ratio': -1.0,
                'cycle_duration_steps': 0.0,
                'cycle_energy_kwh': 0.0,
                'remaining_energy_kwh': 0.0,
                'current_step_energy_kwh': 0.0,
                'priority': 0.0,
                'must_run': 0.0,
                'cycle_average_power_kw': 0.0,
                'cycle_peak_power_kw': 0.0,
                'cycle_load_factor_ratio': 0.0,
                'cycle_peak_step_offset_ratio': -1.0,
                'remaining_duration_steps': 0.0,
                'remaining_average_power_kw': 0.0,
                'current_step_power_kw': 0.0,
            }

        state = cycle_state
        running = state == 'running'
        pending = state == 'pending'
        missed = (state == 'missed') or just_missed
        earliest = int(cycle['earliest_start_time_step'])
        raw_latest = int(cycle['latest_start_time_step'])
        effective_latest = self._effective_latest_start_time_step(cycle)
        latest = effective_latest if effective_latest >= earliest else raw_latest
        deadline = int(cycle['deadline_time_step'])
        if pending:
            slack_steps = max(float(latest - current_global), 0.0)
            window_steps = max(float(latest - earliest), 1.0)
            slack_ratio = float(np.clip(slack_steps / window_steps, 0.0, 1.0))
            urgency_ratio = float(1.0 - slack_ratio)
            hours_until_latest = max(float(latest - current_global), 0.0) * step_hours
        elif running:
            slack_steps = 0.0
            slack_ratio = 0.0
            urgency_ratio = 0.0
            hours_until_latest = 0.0
        else:
            slack_steps = -1.0
            slack_ratio = -1.0
            urgency_ratio = -1.0
            hours_until_latest = -1.0
        if not readonly_override:
            current_energy = self._current_cycle_energy(cycle)
            remaining_energy = self._remaining_cycle_energy(cycle)
            remaining_duration_steps = self._remaining_cycle_duration_steps(cycle)
            can_start = self._can_start_cycle(cycle, current_global)
        else:
            current_energy = self._current_cycle_energy_at(cycle, state, current_global)
            remaining_energy = self._remaining_cycle_energy_at(cycle, state, current_global)
            remaining_duration_steps = self._remaining_cycle_duration_steps_at(cycle, state, current_global)
            can_start = self._can_start_cycle_at(cycle, state, current_global, obs_local)
        profile = np.array(cycle['load_profile'], dtype='float64')
        duration_steps = max(int(cycle['duration_steps']), 0)
        cycle_duration_hours = max(float(duration_steps) * step_hours, 1.0e-6)
        cycle_average_power = float(cycle['total_energy_kwh']) / cycle_duration_hours if duration_steps > 0 else 0.0
        peak_energy = float(np.nanmax(profile)) if profile.size > 0 else 0.0
        cycle_peak_power = peak_energy / step_hours
        cycle_load_factor = cycle_average_power / cycle_peak_power if cycle_peak_power > 0.0 else 0.0
        peak_offset_ratio = (
            float(int(np.nanargmax(profile))) / max(float(duration_steps - 1), 1.0)
            if profile.size > 0 and duration_steps > 1
            else 0.0
        )
        remaining_duration_hours = max(float(remaining_duration_steps) * step_hours, 1.0e-6)
        remaining_average_power = remaining_energy / remaining_duration_hours if remaining_duration_steps > 0 else 0.0

        return {
            'pending': 1.0 if pending else 0.0,
            'running': 1.0 if running else 0.0,
            'can_start': 1.0 if can_start else 0.0,
            'deadline_missed': 1.0 if missed else 0.0,
            'earliest_start_time_step': float(earliest),
            'latest_start_time_step': float(latest),
            'deadline_time_step': float(deadline),
            'hours_until_latest_start': hours_until_latest,
            'hours_until_deadline': max(float(deadline - current_global), 0.0) * step_hours if pending or running else -1.0,
            'slack_steps': slack_steps,
            'slack_ratio': slack_ratio,
            'urgency_ratio': urgency_ratio,
            'cycle_duration_steps': float(cycle['duration_steps']),
            'cycle_energy_kwh': float(cycle['total_energy_kwh']),
            'remaining_energy_kwh': remaining_energy,
            'current_step_energy_kwh': current_energy,
            'priority': float(cycle['priority']),
            'must_run': 1.0 if bool(cycle.get('must_run', False)) else 0.0,
            'cycle_average_power_kw': cycle_average_power,
            'cycle_peak_power_kw': cycle_peak_power,
            'cycle_load_factor_ratio': float(np.clip(cycle_load_factor, 0.0, 1.0)),
            'cycle_peak_step_offset_ratio': float(np.clip(peak_offset_ratio, 0.0, 1.0)),
            'remaining_duration_steps': float(remaining_duration_steps),
            'remaining_average_power_kw': remaining_average_power,
            'current_step_power_kw': current_energy / step_hours,
        }

    def record_service_interval(self):
        """Record the executed interval, never the prebooked future profile."""
        energy = (float(self._ElectricDevice__electricity_consumption[self.time_step])
                  * self._electricity_consumption_ratio())
        self._service_ledger.record(self._current_global_time_step(), energy)

    def exclude_previously_offered_cycles(self, cycle_ids):
        """A reinstall must not offer the same logical request twice."""
        self._service_ledger.excluded.update(cycle_ids)
        for cycle_id in cycle_ids:
            if self.__cycle_state.get(cycle_id) == 'pending':
                self._set_cycle_state(cycle_id, 'already_accounted_previous_instance')

    def service_audit(self):
        """Pure snapshot of actual service with exclusive states and reasons."""
        from citylearn.internal.deferrable_service_audit import DEFINITION_VERSION
        return dict(definition_version=DEFINITION_VERSION,
                    records=self._service_ledger.records(self.deferrable_appliance_simulation.flexibility_schedule),
                    physical_energy_kwh=self._service_ledger.physical_energy)

    def service_summary(self) -> Mapping[str, float]:
        completed = 0
        missed = 0
        served = 0.0
        unserved = 0.0
        delays = []
        last_executed = self._service_ledger.last_step

        for cycle in self.deferrable_appliance_simulation.flexibility_schedule:
            cycle_id = cycle['cycle_id']
            state = self.__cycle_state.get(cycle_id)
            start = self.__cycle_start_time_steps.get(cycle_id)
            if (
                state == 'running'
                and last_executed is not None
                and start is not None
                and last_executed >= int(start) + int(cycle['duration_steps']) - 1
            ):
                state = 'completed'
            elif (
                state == 'pending'
                and last_executed is not None
                and self._cycle_in_episode_horizon(cycle)
                and last_executed >= self._effective_latest_start_time_step(cycle)
            ):
                state = 'missed'
            if state == 'completed':
                completed += 1
                served += float(cycle['total_energy_kwh'])
                if start is not None:
                    delays.append(max(int(start) - int(cycle['earliest_start_time_step']), 0))
            elif state == 'missed':
                missed += 1
                unserved += float(cycle['total_energy_kwh'])

        requested = completed + missed
        step_hours = max(float(self.seconds_per_time_step) / 3600.0, 1.0e-6)
        return {
            'completed_cycles': float(completed),
            'missed_cycles': float(missed),
            'service_level_ratio': float(completed / requested) if requested > 0 else 1.0,
            'served_energy_kwh': float(served),
            'unserved_energy_kwh': float(unserved),
            'average_start_delay_hours': float(np.mean(delays) * step_hours) if delays else 0.0,
        }

    def as_dict(self) -> dict:
        return {
            'name': self.name,
            **self.observations(),
            **self.service_summary(),
        }

    def _global_time_step_for(self, local_time_step: int) -> int:
        episode_start_time_step = getattr(self.episode_tracker, 'episode_start_time_step', 0)
        if not isinstance(episode_start_time_step, (int, float, np.integer, np.floating)):
            episode_start_time_step = 0
        return int(episode_start_time_step) + int(local_time_step)

    def _current_global_time_step(self) -> int:
        return self._global_time_step_for(int(self.time_step))

    def _episode_terminal_global_time_step(self) -> Optional[int]:
        episode_steps = getattr(self.episode_tracker, 'episode_time_steps', 0)
        if not isinstance(episode_steps, (int, float, np.integer, np.floating)) or int(episode_steps) <= 0:
            return None
        return self._global_time_step_for(int(episode_steps) - 1)

    def _effective_latest_start_time_step(self, cycle: Mapping[str, Any]) -> int:
        latest = int(cycle['latest_start_time_step'])
        duration = int(cycle['duration_steps'])
        deadline = int(cycle['deadline_time_step'])
        valid_last = min(latest, deadline - duration + 1)
        terminal_step = self._episode_terminal_global_time_step()
        if terminal_step is not None:
            valid_last = min(valid_last, terminal_step - duration)
        return int(valid_last)

    def _cycle_in_episode_horizon(self, cycle: Mapping[str, Any]) -> bool:
        earliest = int(cycle['earliest_start_time_step'])
        ledger = getattr(self, '_service_ledger', None)
        if ledger is not None:
            activation = int(ledger.activation)
        else:
            activation = self._global_time_step_for(0)
        valid_first = max(earliest, activation)
        return valid_first <= self._effective_latest_start_time_step(cycle)

    def _can_start_cycle_at(self, cycle: Mapping[str, Any], state: str, global_step: int, local_step: int) -> bool:
        if state != 'pending':
            return False
        if not int(cycle['earliest_start_time_step']) <= global_step <= int(cycle['latest_start_time_step']):
            return False
        if global_step + int(cycle['duration_steps']) - 1 > int(cycle['deadline_time_step']):
            return False
        if local_step + int(cycle['duration_steps']) >= int(self.episode_tracker.episode_time_steps):
            return False
        return True

    def _readonly_cycle_view_at(self, obs_global: int) -> Tuple[Optional[Mapping[str, Any]], Optional[str], bool]:
        running_cycle = None
        pending_cycle = None
        missed_cycle = None
        missed_obs_steps = getattr(self, '_DeferrableAppliance__cycle_missed_observation_steps', None) or {}
        for cycle in self.deferrable_appliance_simulation.flexibility_schedule:
            cid = cycle['cycle_id']
            raw_state = self.__cycle_state.get(cid, 'pending')
            just_missed = False
            if raw_state == 'running':
                start = self.__cycle_start_time_steps.get(cid)
                if start is not None and obs_global > int(start) + int(cycle['duration_steps']) - 1:
                    eff_state = 'completed'
                else:
                    eff_state = 'running'
            elif raw_state == 'pending':
                if self._cycle_in_episode_horizon(cycle) and obs_global > self._effective_latest_start_time_step(cycle):
                    eff_state = 'missed'
                    just_missed = True
                else:
                    eff_state = 'pending'
            elif raw_state == 'missed':
                eff_state = 'missed'
                just_missed = missed_obs_steps.get(cid) == obs_global
            else:
                eff_state = raw_state

            if eff_state == 'running' and running_cycle is None:
                running_cycle = cycle
            elif (
                eff_state == 'pending'
                and pending_cycle is None
                and self._cycle_announced_time_step(cycle) <= obs_global
            ):
                pending_cycle = cycle
            elif just_missed and missed_cycle is None:
                missed_cycle = cycle

        if running_cycle is not None:
            return running_cycle, 'running', missed_cycle is not None
        if pending_cycle is not None:
            return pending_cycle, 'pending', missed_cycle is not None
        if missed_cycle is not None:
            return missed_cycle, 'missed', True
        return None, None, False

    def _current_cycle_energy_at(self, cycle: Mapping[str, Any], state: str, global_step: int) -> float:
        if state != 'running':
            return 0.0
        start = self.__cycle_start_time_steps.get(cycle['cycle_id'])
        if start is None:
            return 0.0
        offset = global_step - int(start)
        profile = cycle['load_profile']
        if 0 <= offset < len(profile):
            return float(profile[offset])
        return 0.0

    def _remaining_cycle_energy_at(self, cycle: Mapping[str, Any], state: str, global_step: int) -> float:
        profile = cycle['load_profile']
        if state == 'pending':
            return float(cycle['total_energy_kwh'])
        if state == 'running':
            start = self.__cycle_start_time_steps.get(cycle['cycle_id'])
            if start is None:
                return 0.0
            offset = max(global_step - int(start), 0)
            if offset < len(profile):
                return float(np.sum(profile[offset:]))
        return 0.0

    def _remaining_cycle_duration_steps_at(self, cycle: Mapping[str, Any], state: str, global_step: int) -> int:
        profile = cycle['load_profile']
        if state == 'pending':
            return int(cycle['duration_steps'])
        if state == 'running':
            start = self.__cycle_start_time_steps.get(cycle['cycle_id'])
            if start is None:
                return 0
            offset = max(global_step - int(start), 0)
            return max(len(profile) - int(offset), 0)
        return 0

    def _cycle_peak_power_kw(self, cycle: Mapping[str, Any]) -> float:
        profile = np.array(cycle.get('load_profile', []), dtype='float64')
        if profile.size == 0:
            return 0.0
        step_hours = max(seconds_to_hours(self.seconds_per_time_step), 1.0e-12)
        return float(np.nanmax(profile) / step_hours)

    def _cycle_respects_nominal_power(self, cycle: Mapping[str, Any]) -> bool:
        nominal_power = float(getattr(self, 'nominal_power', 0.0) or 0.0)
        if nominal_power <= 0.0:
            return True
        return self._cycle_peak_power_kw(cycle) <= nominal_power + 1.0e-9

    def _validate_cycle_profiles_against_nominal_power(self):
        nominal_power = float(getattr(self, 'nominal_power', 0.0) or 0.0)
        if nominal_power <= 0.0:
            return

        for cycle in self.deferrable_appliance_simulation.flexibility_schedule:
            peak_power = self._cycle_peak_power_kw(cycle)
            if peak_power > nominal_power + 1.0e-9:
                raise ValueError(
                    f"Deferrable appliance '{self.name}' cycle '{cycle['cycle_id']}' peak power "
                    f"{peak_power:.6g} kW exceeds nominal_power {nominal_power:.6g} kW."
                )

    def _get_cycle_index(self):
        schedule = self.deferrable_appliance_simulation.flexibility_schedule
        index = self._cycle_index
        if index is None or index.schedule is not schedule or index.size != len(schedule):
            index = self._cycle_index = CycleIndex(schedule, self.__cycle_state)
        return index

    def _set_cycle_state(self, cycle_id, state):
        self.__cycle_state[cycle_id] = state
        if state == 'pending':
            self._horizon_deadline_cache = None
        if self._cycle_index is not None:
            self._cycle_index.changed(cycle_id, state)

    def _next_pending_cycle(self) -> Optional[Mapping[str, Any]]:
        return self._get_cycle_index().first('pending')

    @staticmethod
    def _cycle_announced_time_step(cycle: Mapping[str, Any]) -> int:
        announced = cycle.get('announced_time_step')
        if announced is None:
            return int(cycle['earliest_start_time_step'])
        return int(announced)

    def _record_missed_observation_step(self, cycle_id: str, obs_step: int) -> None:
        obs_step = int(obs_step)
        self.__cycle_missed_observation_steps[cycle_id] = obs_step
        by_step = getattr(self, '_DeferrableAppliance__cycle_missed_by_observation_step', None)
        if by_step is None:
            by_step = {}
            self.__cycle_missed_by_observation_step = by_step
        bucket = by_step.setdefault(obs_step, [])
        if cycle_id not in bucket:
            bucket.append(cycle_id)

    def _just_missed_cycle(self, current_global: int) -> Optional[Mapping[str, Any]]:
        by_step = getattr(self, '_DeferrableAppliance__cycle_missed_by_observation_step', None)
        if by_step is not None:
            candidates = by_step.get(current_global)
            if not candidates:
                return None
            index = self._get_cycle_index()
            best_pos = None
            best_cycle = None
            for cycle_id in candidates:
                if self.__cycle_state.get(cycle_id) != 'missed':
                    continue
                pos = index.positions.get(cycle_id)
                if pos is not None and (best_pos is None or pos < best_pos):
                    best_pos = pos
                    best_cycle = index.schedule[pos]
            return best_cycle

        obs_steps = getattr(self, '_DeferrableAppliance__cycle_missed_observation_steps', None)
        if not obs_steps:
            return None
        index = self._get_cycle_index()
        best_pos = None
        best_cycle = None
        for cycle_id, obs_step in obs_steps.items():
            if obs_step == current_global and self.__cycle_state.get(cycle_id) == 'missed':
                pos = index.positions.get(cycle_id)
                if pos is not None and (best_pos is None or pos < best_pos):
                    best_pos = pos
                    best_cycle = index.schedule[pos]
        return best_cycle

    def _current_or_next_cycle(self) -> Optional[Mapping[str, Any]]:
        index = self._get_cycle_index()
        current_global = self._current_global_time_step()
        cycle = index.first('running')
        if cycle is not None:
            return cycle
        cycle = index.first_announced_pending(current_global, self._cycle_announced_time_step)
        if cycle is not None:
            return cycle
        return self._just_missed_cycle(current_global)

    def _can_start_cycle(self, cycle: Mapping[str, Any], current_global: int) -> bool:
        if self.__cycle_state.get(cycle['cycle_id']) != 'pending':
            return False
        if not int(cycle['earliest_start_time_step']) <= current_global <= int(cycle['latest_start_time_step']):
            return False
        if current_global + int(cycle['duration_steps']) - 1 > int(cycle['deadline_time_step']):
            return False
        # The terminal environment index is not aggregated by Building.step, so a cycle must finish
        # before it to avoid writing energy that can never appear in building or district totals.
        if self.time_step + int(cycle['duration_steps']) >= int(self.episode_tracker.episode_time_steps):
            return False
        return True

    def _is_start_command(self, action_value: float) -> bool:
        try:
            action_scalar = float(action_value)
        except (TypeError, ValueError):
            return False
        if not np.isfinite(action_scalar):
            return False
        return action_scalar > self.trigger_threshold

    def _is_standard_horizon_bounds(self) -> bool:
        return (
            type(self) is DeferrableAppliance
            and '_effective_latest_start_time_step' not in self.__dict__
            and '_cycle_in_episode_horizon' not in self.__dict__
            and '_episode_terminal_global_time_step' not in self.__dict__
        )

    def _horizon_deadline_queue_state(self, index):
        schedule = index.schedule
        tracker = self.episode_tracker
        ep_start = getattr(tracker, 'episode_start_time_step', 0)
        ep_start = int(ep_start) if isinstance(ep_start, (int, float, np.integer, np.floating)) else 0
        ep_steps = getattr(tracker, 'episode_time_steps', 0)
        ep_steps = (
            int(ep_steps)
            if isinstance(ep_steps, (int, float, np.integer, np.floating)) and int(ep_steps) > 0
            else None
        )
        ledger = getattr(self, '_service_ledger', None)
        activation = int(ledger.activation) if ledger is not None else ep_start
        standard = self._is_standard_horizon_bounds()
        meta_key = (len(schedule), ep_start, ep_steps, activation, standard)
        cache = self._horizon_deadline_cache
        if cache is not None and cache[0] is schedule and cache[1] == meta_key:
            return cache

        # Build a single-pass queue of in-horizon pending cycles ordered by effective latest start.
        # Amortizes _update_cycle_states() to O(1) across short, mid, tail, and full-year slices
        # while preserving exact variable-duration and straddling-horizon semantics.
        queue = []
        states = self.__cycle_state
        terminal_step = None if ep_steps is None else (ep_start + ep_steps - 1)
        for pos, cycle in enumerate(schedule):
            cycle_id = cycle['cycle_id']
            if states.get(cycle_id) != 'pending':
                continue
            if standard:
                duration = int(cycle['duration_steps'])
                eff_latest = min(int(cycle['latest_start_time_step']), int(cycle['deadline_time_step']) - duration + 1)
                if terminal_step is not None:
                    eff_latest = min(eff_latest, terminal_step - duration)
                if max(int(cycle['earliest_start_time_step']), activation) <= eff_latest:
                    queue.append((eff_latest, pos, cycle_id))
            else:
                if self._cycle_in_episode_horizon(cycle):
                    queue.append((self._effective_latest_start_time_step(cycle), pos, cycle_id))
        queue.sort()
        cache = [schedule, meta_key, queue, 0, None]
        self._horizon_deadline_cache = cache
        return cache

    def _update_cycle_states(self):
        current_global = self._current_global_time_step()
        index = self._get_cycle_index()
        for cycle in index.running():
            cycle_id = cycle['cycle_id']
            start = self.__cycle_start_time_steps.get(cycle_id)
            if start is not None and current_global > start + int(cycle['duration_steps']) - 1:
                self._set_cycle_state(cycle_id, 'completed')
                self.__cycle_completion_time_steps[cycle_id] = current_global - 1
        cache = self._horizon_deadline_queue_state(index)
        _, (_, ep_start, ep_steps, activation, standard), queue, cursor, last_global = cache
        if last_global is not None and current_global < last_global:
            cursor = 0
        schedule = index.schedule
        states = self.__cycle_state
        terminal_step = None if ep_steps is None else (ep_start + ep_steps - 1)
        n_queue = len(queue)
        rebuilt = False
        while cursor < n_queue:
            cached_eff, pos, cycle_id = queue[cursor]
            if states.get(cycle_id) != 'pending':
                cursor += 1
                continue
            cycle = schedule[pos]
            if standard:
                duration = int(cycle['duration_steps'])
                live_eff = min(int(cycle['latest_start_time_step']), int(cycle['deadline_time_step']) - duration + 1)
                if terminal_step is not None:
                    live_eff = min(live_eff, terminal_step - duration)
                in_horizon = max(int(cycle['earliest_start_time_step']), activation) <= live_eff
            else:
                live_eff = self._effective_latest_start_time_step(cycle)
                in_horizon = self._cycle_in_episode_horizon(cycle)
            if live_eff > cached_eff and not rebuilt:
                # In-place mutation pushed this cycle later; rebuild order once so earlier cycles are not skipped.
                self._horizon_deadline_cache = None
                cache = self._horizon_deadline_queue_state(index)
                queue = cache[2]
                cursor = 0
                n_queue = len(queue)
                rebuilt = True
                continue
            if not in_horizon:
                cursor += 1
                continue
            if current_global <= live_eff:
                break
            self._mark_missed(cycle, current_global)
            cursor += 1
        cache[3] = cursor
        cache[4] = current_global

    def _mark_missed(self, cycle: Mapping[str, Any], current_global: int):
        cycle_id = cycle['cycle_id']
        if self.__cycle_state.get(cycle_id) == 'pending':
            self._set_cycle_state(cycle_id, 'missed')
            self.__cycle_missed_time_steps[cycle_id] = int(current_global)
            self._record_missed_observation_step(cycle_id, current_global)

    def _current_cycle_energy(self, cycle: Mapping[str, Any]) -> float:
        cycle_id = cycle['cycle_id']
        if self.__cycle_state.get(cycle_id) != 'running':
            return 0.0
        start = self.__cycle_start_time_steps.get(cycle_id)
        if start is None:
            return 0.0
        offset = self._current_global_time_step() - int(start)
        profile = cycle['load_profile']
        if 0 <= offset < len(profile):
            return float(profile[offset])
        return 0.0

    def _remaining_cycle_energy(self, cycle: Mapping[str, Any]) -> float:
        cycle_id = cycle['cycle_id']
        state = self.__cycle_state.get(cycle_id)
        profile = cycle['load_profile']
        if state == 'pending':
            return float(cycle['total_energy_kwh'])
        if state == 'running':
            start = self.__cycle_start_time_steps.get(cycle_id)
            if start is None:
                return 0.0
            offset = max(self._current_global_time_step() - int(start), 0)
            if offset < len(profile):
                return float(np.sum(profile[offset:]))
        return 0.0

    def _remaining_cycle_duration_steps(self, cycle: Mapping[str, Any]) -> int:
        cycle_id = cycle['cycle_id']
        state = self.__cycle_state.get(cycle_id)
        profile = cycle['load_profile']
        if state == 'pending':
            return int(cycle['duration_steps'])
        if state == 'running':
            start = self.__cycle_start_time_steps.get(cycle_id)
            if start is None:
                return 0
            offset = max(self._current_global_time_step() - int(start), 0)
            return max(len(profile) - int(offset), 0)
        return 0


class Escalator(ElectricDevice):
    """Aggregate escalator with three directly controllable operating states.

    Actions in ``[0, 1]`` map to standby, slow and normal operation.  Passenger
    values are not used to force a state: they only determine whether the chosen
    state meets the simple aggregate service requirement.  This deliberately
    avoids an unsupported queueing model while making the energy/service tradeoff
    explicit to an agent.
    """

    STATE_STANDBY = 0
    STATE_SLOW = 1
    STATE_NORMAL = 2
    STATE_NAMES = ('standby', 'slow', 'normal')

    def __init__(
        self,
        escalator_simulation: EscalatorSimulation,
        name: str = None,
        standby_power: float = 0.0,
        slow_power: float = 0.0,
        normal_power: float = 0.0,
        minimum_state_steps: int = 1,
        service_threshold_passengers: float = 0.5,
        **kwargs,
    ):
        self.escalator_simulation = escalator_simulation
        self.name = str(name) if name is not None else 'escalator'
        self.standby_power = self._as_non_negative_power(standby_power, 'standby_power')
        self.slow_power = self._as_non_negative_power(slow_power, 'slow_power')
        self.normal_power = self._as_non_negative_power(normal_power, 'normal_power')
        if not self.standby_power <= self.slow_power <= self.normal_power:
            raise ValueError('Escalator powers must satisfy standby_power <= slow_power <= normal_power.')
        try:
            minimum_state_steps = int(minimum_state_steps)
        except (TypeError, ValueError) as exc:
            raise ValueError('minimum_state_steps must be an integer >= 1.') from exc
        if minimum_state_steps < 1:
            raise ValueError('minimum_state_steps must be >= 1.')
        self.minimum_state_steps = minimum_state_steps
        self.service_threshold_passengers = self._as_non_negative_power(
            service_threshold_passengers, 'service_threshold_passengers'
        )
        self.__state = self.STATE_STANDBY
        self.__requested_state = self.STATE_STANDBY
        self.__state_start_time_step = -int(minimum_state_steps)
        super().__init__(nominal_power=self.normal_power, **kwargs)

    @staticmethod
    def _as_non_negative_power(value, name: str) -> float:
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{name} must be a finite number >= 0.') from exc
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f'{name} must be a finite number >= 0.')
        return value

    @property
    def state(self) -> int:
        return int(self.__state)

    @property
    def requested_state(self) -> int:
        return int(self.__requested_state)

    @property
    def state_name(self) -> str:
        return self.STATE_NAMES[self.state]

    def reset(self):
        super().reset()
        steps = self.episode_tracker.episode_time_steps
        self.__state = self.STATE_STANDBY
        self.__requested_state = self.STATE_STANDBY
        # The initial standby state is not an operator command. Allow the first
        # agent action to select an operating state at timestep zero.
        self.__state_start_time_step = -self.minimum_state_steps
        self.state_history = np.zeros(steps, dtype='int8')
        self.requested_state_history = np.zeros(steps, dtype='int8')
        self.service_required = np.zeros(steps, dtype=bool)
        self.service_met = np.ones(steps, dtype=bool)
        self.unserved_passengers = np.zeros(steps, dtype='float32')
        self.state_changes = np.zeros(steps, dtype=bool)
        self.action_applied = np.zeros(steps, dtype=bool)

    def _value(self, name: str, default: float = 0.0, time_step: Optional[int] = None) -> float:
        values = getattr(self.escalator_simulation, name, None)
        idx = int(self.time_step) if time_step is None else int(time_step)
        if values is None or idx < 0 or idx >= len(values):
            return float(default)
        try:
            value = float(values[idx])
        except (TypeError, ValueError, IndexError):
            return float(default)
        return value if np.isfinite(value) else float(default)

    def _available(self, time_step: Optional[int] = None) -> bool:
        return self._value('available', 1.0, time_step=time_step) >= 0.5

    @classmethod
    def action_to_state(cls, action_value: float) -> int:
        try:
            action = float(action_value)
        except (TypeError, ValueError):
            action = 0.0
        if not np.isfinite(action):
            action = 0.0
        action = float(np.clip(action, 0.0, 1.0))
        if action < 1.0 / 3.0:
            return cls.STATE_STANDBY
        if action < 2.0 / 3.0:
            return cls.STATE_SLOW
        return cls.STATE_NORMAL

    def _power_for_state(self, state: int) -> float:
        return (self.standby_power, self.slow_power, self.normal_power)[int(state)]

    def preview_state(
        self,
        action_value: float,
        *,
        available_energy_kwh: Optional[float] = None,
        power_outage: bool = False,
    ) -> int:
        """Return the operating state that :py:meth:`set_state` would select for `action_value` at the current step.

        The state is not changed. This applies the same availability rule, minimum dwell time and islanded supply
        limit during power outages as :py:meth:`set_state`, which uses it.
        """

        desired = self.action_to_state(action_value) if self._available() else self.STATE_STANDBY
        if desired == self.__state:
            state = self.state
        else:
            elapsed = int(self.time_step) - int(self.__state_start_time_step)
            if elapsed >= self.minimum_state_steps or (not self._available() and desired == self.STATE_STANDBY):
                state = int(desired)
            else:
                state = self.state

        if power_outage and available_energy_kwh is not None:
            available = max(float(available_energy_kwh), 0.0)
            dt_hours = max(float(self.seconds_per_time_step), 0.0) / 3600.0
            if self._power_for_state(state) * dt_hours > available + 1.0e-9:
                # Bypass minimum_state_steps when islanded supply cannot sustain the held state.
                candidate = min(int(desired), state)
                while candidate > self.STATE_STANDBY and self._power_for_state(candidate) * dt_hours > available + 1.0e-9:
                    candidate -= 1
                state = candidate

        return state

    def preview_power_kw(
        self,
        action_value: float,
        *,
        available_energy_kwh: Optional[float] = None,
        power_outage: bool = False,
    ) -> float:
        """Return the power in [kW] the escalator would draw at the current step if `action_value` were applied."""

        state = self.preview_state(
            action_value,
            available_energy_kwh=available_energy_kwh,
            power_outage=power_outage,
        )
        power_kw = 0.0 if not self._available() else self._power_for_state(state)
        if power_outage and available_energy_kwh is not None:
            dt_hours = max(float(self.seconds_per_time_step), 0.0) / 3600.0
            if dt_hours > 0.0:
                power_kw = min(power_kw, max(float(available_energy_kwh), 0.0) / dt_hours)
            else:
                power_kw = 0.0
        return power_kw

    def set_state(
        self,
        action_value: float,
        *,
        available_energy_kwh: Optional[float] = None,
        power_outage: bool = False,
    ):
        """Apply the normalized action and record current-step power/service."""

        requested = self.action_to_state(action_value)
        state = self.preview_state(
            action_value,
            available_energy_kwh=available_energy_kwh,
            power_outage=power_outage,
        )
        changed = False
        if state != self.__state:
            self.__state = state
            self.__state_start_time_step = int(self.time_step)
            changed = True

        self.__requested_state = requested
        self.state_history[self.time_step] = self.__state
        self.requested_state_history[self.time_step] = requested
        self.state_changes[self.time_step] = changed
        self.action_applied[self.time_step] = True
        power_kw = 0.0 if not self._available() else self._power_for_state(self.__state)
        dt_hours = max(float(self.seconds_per_time_step), 0.0) / 3600.0
        required_energy_kwh = power_kw * dt_hours
        if power_outage and available_energy_kwh is not None:
            available = max(float(available_energy_kwh), 0.0)
            energy_kwh = min(required_energy_kwh, available)
            powered = required_energy_kwh <= available + 1.0e-9
        else:
            energy_kwh = required_energy_kwh
            powered = True
        self.set_electricity_consumption(energy_kwh)

        passengers = max(self._value('passengers_expected_15min'), 0.0)
        required = passengers > self.service_threshold_passengers
        met = (not required) or (self.__state >= self.STATE_SLOW and self._available() and powered)
        self.service_required[self.time_step] = required
        self.service_met[self.time_step] = met
        self.unserved_passengers[self.time_step] = 0.0 if met else passengers

    def observations(self, time_step: Optional[int] = None) -> Mapping[str, float]:
        """Return current aggregate operating and demand observations."""

        obs_t = int(self.time_step) if time_step is None else int(time_step)
        passengers = max(self._value('passengers_expected_15min', time_step=obs_t), 0.0)
        arriving = max(self._value('arriving_trains', time_step=obs_t), 0.0)
        departing = max(self._value('departing_trains', time_step=obs_t), 0.0)
        current = min(int(self.time_step), len(self.state_history) - 1)
        if self.action_applied[current]:
            settled_idx = current
        elif current > 0 and self.action_applied[current - 1]:
            settled_idx = current - 1
        else:
            settled_idx = None
        step_hours = max(float(self.seconds_per_time_step), 0.0) / 3600.0
        if settled_idx is not None and step_hours > 0.0:
            power_kw = float(self.electricity_consumption_at(settled_idx)) / step_hours
        else:
            power_kw = 0.0
        if settled_idx is not None:
            service_req_val = float(self.service_required[settled_idx])
            service_met_val = float(self.service_met[settled_idx])
            unserved_val = float(self.unserved_passengers[settled_idx])
        elif current > 0:
            prev_passengers = max(self._value('passengers_expected_15min', time_step=current - 1), 0.0)
            prev_req = prev_passengers > self.service_threshold_passengers
            service_req_val = float(prev_req)
            service_met_val = float(not prev_req)
            unserved_val = float(prev_passengers if prev_req else 0.0)
        else:
            service_req_val = 0.0
            service_met_val = 1.0
            unserved_val = 0.0
        return {
            'passengers_from_trains_15min': max(self._value('passengers_from_trains_15min', time_step=obs_t), 0.0),
            'background_pedestrians_15min': max(self._value('background_pedestrians_15min', time_step=obs_t), 0.0),
            'passengers_expected_15min': passengers,
            'people_detected': float(self._value('people_detected', time_step=obs_t) >= 0.5),
            # Existing source files carry both arrival and departure flags for a
            # passing train.  Avoid double counting in the control signal.
            'passing_trains': max(arriving, departing),
            'minutes_to_next_train': max(self._value('minutes_to_next_train', time_step=obs_t), 0.0),
            'available': float(self._available(time_step=obs_t)),
            'state': float(self.state),
            'requested_state': float(self.requested_state),
            'power_kw': power_kw,
            'service_required': service_req_val,
            'service_met': service_met_val,
            'unserved_passengers_15min': unserved_val,
        }

    def service_summary(self, end_time_step: int = None) -> Mapping[str, float]:
        """Return cumulative service and energy indicators for reporting."""

        end = self.time_step if end_time_step is None else int(end_time_step)
        end = min(max(end, 0), len(self.state_history) - 1)
        applied = np.asarray(self.action_applied[:end + 1], dtype=bool)
        requested = np.asarray(self.escalator_simulation.passengers_expected_15min[:end + 1], dtype='float64')
        requested = np.clip(requested, 0.0, None) * applied
        unserved = np.asarray(self.unserved_passengers[:end + 1], dtype='float64') * applied
        total_requested = float(np.sum(requested))
        total_unserved = float(np.sum(unserved))
        total_served = max(total_requested - total_unserved, 0.0)
        return {
            'requested_passengers': total_requested,
            'served_passengers': total_served,
            'unserved_passengers': total_unserved,
            'service_level_ratio': 1.0 if total_requested <= 1.0e-9 else total_served / total_requested,
            'state_changes_count': float(np.sum(self.state_changes[:end + 1] * applied)),
            'standby_state_steps': float(np.sum((self.state_history[:end + 1] == self.STATE_STANDBY) * applied)),
            'slow_state_steps': float(np.sum((self.state_history[:end + 1] == self.STATE_SLOW) * applied)),
            'normal_state_steps': float(np.sum((self.state_history[:end + 1] == self.STATE_NORMAL) * applied)),
            'electricity_consumption_kwh': float(np.sum(self.electricity_consumption[:end + 1] * applied)),
        }

    def get_metadata(self) -> Mapping[str, Any]:
        return {
            **super().get_metadata(),
            'name': self.name,
            'standby_power_kw': self.standby_power,
            'slow_power_kw': self.slow_power,
            'normal_power_kw': self.normal_power,
            'minimum_state_steps': self.minimum_state_steps,
            'service_threshold_passengers': self.service_threshold_passengers,
        }


class WashingMachine(ElectricDevice):
    """Represents a smart washing machine controlled via time-varying load profiles (kWh over time) instead of predefined fixed cycles."""

    def __init__(
        self,
        washing_machine_simulation: WashingMachineSimulation = None,
        name: str = None,
        **kwargs
    ):  
        """Initialize the washing machine with optional simulation data and a unique name."""
        self.washing_machine_simulation = washing_machine_simulation
        self.name = name
        self.__initiated = False
        super().__init__(**kwargs)

    @property
    def washing_machine_simulation(self) -> WashingMachineSimulation:
        """Returns the associated washing machine simulation containing time-based load profiles."""
        return self.__washing_machine_simulation

    @washing_machine_simulation.setter
    def washing_machine_simulation(self, washing_machine_simulation: WashingMachineSimulation):
        """Sets the simulation object for this washing machine."""
        self.__washing_machine_simulation = washing_machine_simulation    

    @property
    def name(self) -> str:
        """Returns the unique identifier or name of the washing machine."""
        return self.__name

    @name.setter
    def name(self, name: str):
        """Sets the unique name of the washing machine."""
        self.__name = name        

    @property
    def initiated(self) -> bool:
        """Indicates whether a washing cycle has been initiated in the current time step."""
        return self.__initiated

    @property
    def past_action_values(self) -> np.ndarray:
        """Returns the history of control actions issued to this washing machine."""
        return self.__past_action_values

    def next_time_step(self):
        """Advance the simulation by one time step and update internal state and buffers accordingly."""
        super().next_time_step()

        if self.__past_action_values is None:
            self.__past_action_values = np.zeros(
                self.episode_tracker.episode_time_steps, dtype='float32'
            )
        if self._ElectricDevice__electricity_consumption is None:
            self._ElectricDevice__electricity_consumption = np.zeros(
                self.episode_tracker.episode_time_steps, dtype='float32'
            )

        # Reset cycle initiation if the configured cycle boundaries change between steps
        if self.time_step > 0:
            prev_start = self.washing_machine_simulation.wm_start_time_step[self.time_step - 1]
            curr_start = self.washing_machine_simulation.wm_start_time_step[self.time_step]
            prev_end = self.washing_machine_simulation.wm_end_time_step[self.time_step - 1]
            curr_end = self.washing_machine_simulation.wm_end_time_step[self.time_step]
            if (prev_start != curr_start or prev_end != curr_end) and self.initiated:
                self.__initiated = False

    def start_cycle(self, action_value: float):
        """Trigger a washing cycle if conditions are met and apply the associated load profile to power consumption."""
        self.__past_action_values[self.time_step] = action_value

        start_time_step = self.washing_machine_simulation.wm_start_time_step[self.time_step]
        end__time_step = self.washing_machine_simulation.wm_end_time_step[self.time_step]
        episode_start_time_step = getattr(self.episode_tracker, 'episode_start_time_step', 0)
        if not isinstance(episode_start_time_step, (int, float, np.integer, np.floating)):
            episode_start_time_step = 0
        current_global_time_step = int(episode_start_time_step) + int(self.time_step)

        last_active_step = max(int(self.episode_tracker.episode_time_steps) - 1, 0)
        if self.time_step >= last_active_step:
            return

        if not self.initiated and action_value > 0 and start_time_step != -1 and end__time_step != -1 and start_time_step <= current_global_time_step <= end__time_step:
            load_profile = self.washing_machine_simulation.load_profile[self.time_step]
            if len(load_profile) == 0:
                print("No load profile available at this step.")
                return

            self.__initiated = True
            ratio = self.time_step_ratio if self.time_step_ratio not in (None, 0) else 1.0

            # Apply load profile across future active control timesteps (excluding the terminal step).
            for offset, load in enumerate(load_profile):
                step = self.time_step + offset
                if 0 <= step < last_active_step:
                    self._ElectricDevice__electricity_consumption[step] = (
                        float(self._ElectricDevice__electricity_consumption[step]) + float(load) / ratio
                    )

    def observations(self) -> Mapping[str, float]:
        """Return the current observation dictionary including simulation inputs and machine state."""
        unwanted_keys = []  # Add any keys you want to exclude

        observations = {
            **{
                k.lstrip('_'): v[self.time_step]
                for k, v in vars(self.washing_machine_simulation).items()
                if k.startswith('_') and isinstance(v, np.ndarray) and k.lstrip('_') not in unwanted_keys
            },
            'washing_machine_initiated': float(self.initiated),
            'washing_machine_action': self.past_action_values[self.time_step] if self.past_action_values is not None else 0.0
        }

        return observations    

    def reset(self):
        """Reset the internal state of the washing machine at the beginning of a new episode."""
        super().reset()
        self.__initiated = False
        self.__past_action_values = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32') 
        self._ElectricDevice__electricity_consumption = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')

    def __str__(self) -> str:
        """Return a human-readable string representation of the washing machine's current state."""
        return str(self.as_dict())

    def as_dict(self) -> dict:
        """Return the current state of the washing machine as a dictionary."""
        return {
            'name': self.name,
            'initiated': self.initiated,
            **self.observations()
        }

    def render_simulation_end_data(self) -> dict:
        """Generate structured simulation output data for all time steps."""
        num_steps = self.episode_tracker.episode_time_steps
        simulation_attrs = {
            key: value
            for key, value in vars(self.washing_machine_simulation).items()
            if key.startswith('_') and isinstance(value, np.ndarray)
        }

        time_steps = []
        for i in range(num_steps):
            step_data = {
                "time_step": i,
                "simulation": {},
                "status": {
                    "initiated": self.initiated if i == self.time_step else None,
                    "action_value": self.past_action_values[i] if self.past_action_values is not None else None
                }
            }

            for key, array in simulation_attrs.items():
                value = array[i]
                if isinstance(value, np.generic):
                    value = value.item()
                step_data["simulation"][key] = value

            time_steps.append(step_data)

        return {
            "simulation_name": self.name if self.name else "WashingMachineSimulation",
            "data": time_steps
        }
