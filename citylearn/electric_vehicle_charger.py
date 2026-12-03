import difflib
import inspect
from typing import Any, Iterable, List, Mapping, Optional, Tuple
import numpy as np
from citylearn.base import Environment, EpisodeTracker
from citylearn.electric_vehicle import ElectricVehicle
from citylearn.data import ChargerSimulation
from citylearn.data import ZERO_DIVISION_PLACEHOLDER
from citylearn.energy_model import validate_curve
from citylearn.internal.charger_dynamics import (
    SessionDynamics, SessionState, connected_until, integrate_step, known_departure_seconds,
)
from citylearn.internal.units import (
    energy_kwh_to_power_kw,
    normalized_power_action_to_energy_kwh,
    power_kw_to_energy_kwh,
    to_dataset_resolution_energy,
)

class Charger(Environment):
    """Bidirectional or unidirectional electric vehicle charger connected to a building."""

    #: Charging power in kW assumed when neither `max_charging_power` nor `nominal_power` is given.
    _DEFAULT_MAX_CHARGING_POWER = 50.0

    def __init__(
            self, episode_tracker: EpisodeTracker, charger_simulation: ChargerSimulation, charger_id: str = None, efficiency: float = None, max_charging_power: float = None,
            min_charging_power: float = None, max_discharging_power: float = None, min_discharging_power: float = None, charge_efficiency_curve: Optional[List[List[float]]] = None,
            discharge_efficiency_curve: Optional[List[List[float]]] = None, connected_electric_vehicle: ElectricVehicle = None, incoming_electric_vehicle: ElectricVehicle = None,
            phase_connection: str = None, time_step_ratio: float = None, nominal_power: float = None, charger_type: Any = None,
            start_delay_seconds: float = None, setpoint_delay_seconds: float = None,
            ramp_up_kw_per_second: float = None, ramp_down_kw_per_second: float = None,
            stop_delay_seconds: float = None,
            **kwargs
    ):
        r"""Initializes the `Charger` class with the given attributes.

        Parameters
        ----------
        episode_tracker : EpisodeTracker
            Simulation time step and episode tracker shared with the environment.
        charger_simulation : ChargerSimulation
            Time-series schedule of EV arrivals, departures, states and requested departure SOC.
        charger_id: str, optional
            Id through which the charger is uniquely identified in the system.
        efficiency : float, default 1.0
            Charger efficiency, in (0, 1].
        max_charging_power : float, optional
            Maximum charging power in kW. Defaults to `nominal_power`, or to 50 kW when that is not
            given either.
        min_charging_power : float, default 0
            Minimum charging power in kW.
        max_discharging_power : float, default 0
            Maximum discharging (V2G) power in kW. The default 0 means the charger cannot
            discharge; set it to allow V2G.
        min_discharging_power : float, default 0
            Minimum discharging power in kW.
        charge_efficiency_curve : list of [power_fraction, efficiency] pairs, optional
            Efficiency curve for charging as power-level and efficiency pairs. Defaults to ``None``
            (uses scalar `efficiency`).
        discharge_efficiency_curve : list of [power_fraction, efficiency] pairs, optional
            Efficiency curve for discharging as power-level and efficiency pairs. Defaults to ``None``
            (uses scalar `efficiency`).
        connected_electric_vehicle : ElectricVehicle, optional
            Electric vehicle initially connected to the charger.
        incoming_electric_vehicle : ElectricVehicle, optional
            Electric vehicle scheduled to arrive at the charger.
        phase_connection : str, optional
            Phase assignment (for example ``'L1'``, ``'L2'``, ``'L3'`` or ``'all_phases'``).
        time_step_ratio : float, optional
            Sub-step resolution multiplier relative to dataset steps.
        nominal_power : float, optional
            Rated power of the charger in kW. It is the default of `max_charging_power`.
        charger_type : optional
            Descriptive label kept on the charger (for example 0 for AC, 1 for DC). It has no
            effect on the simulation.
        start_delay_seconds : float, optional
            Seconds after a vehicle connects before energy flows (coupling and communication start-up).
        setpoint_delay_seconds : float, optional
            Seconds after the start of a step before that step's command takes effect; the previous
            set-point holds meanwhile.
        ramp_up_kw_per_second : float, optional
            Largest rate at which the magnitude of the power rises. Unlimited when omitted.
        ramp_down_kw_per_second : float, optional
            Largest rate at which the magnitude of the power falls. Unlimited when omitted.
        stop_delay_seconds : float, optional
            Seconds before a known departure at which the charger stops the transfer.

            Without these parameters the commanded power applies for the whole connected time. See
            :mod:`citylearn.internal.charger_dynamics` for the model.

        Other Parameters
        ----------------
        **kwargs : dict
            Other keyword arguments used to initialize super classes. Any other name raises
            `TypeError`, so that a misspelt attribute such as `max_discharge_power` does not fall
            back to a default without notice.
        """

        unknown = [key for key in kwargs if key not in self._environment_arguments()]

        if unknown:
            raise TypeError(self._unknown_attributes_message(unknown, f'Charger {charger_id!r}'))

        self.nominal_power = nominal_power
        self.charger_type = charger_type
        self.efficiency = efficiency
        self.charger_id = charger_id
        self.max_charging_power = max_charging_power
        self.min_charging_power = min_charging_power
        self.max_discharging_power = max_discharging_power
        self.min_discharging_power = min_discharging_power
        self.charge_efficiency_curve = charge_efficiency_curve
        self.discharge_efficiency_curve = discharge_efficiency_curve
        self.connected_electric_vehicle = connected_electric_vehicle
        self.incoming_electric_vehicle = incoming_electric_vehicle
        self.phase_connection = phase_connection
        self.charger_simulation = charger_simulation
        self.session_dynamics = SessionDynamics.from_attributes(
            start_delay_seconds=start_delay_seconds,
            setpoint_delay_seconds=setpoint_delay_seconds,
            ramp_up_kw_per_second=ramp_up_kw_per_second,
            ramp_down_kw_per_second=ramp_down_kw_per_second,
            stop_delay_seconds=stop_delay_seconds,
        )

        self.time_step_ratio = time_step_ratio
        seconds_per_time_step = kwargs.get('seconds_per_time_step', 3600)
        self.algorithm_action_based_time_step_hours_ratio = seconds_per_time_step / 3600
        super().__init__(episode_tracker=episode_tracker,time_step_ratio=time_step_ratio
                        ,**kwargs)

    @staticmethod
    def _environment_arguments() -> List[str]:
        spec = inspect.getfullargspec(Environment.__init__)
        return [a for a in spec.args + spec.kwonlyargs if a != 'self']

    @classmethod
    def _attribute_names(cls) -> List[str]:
        """Names a charger schema's `attributes` may use: the constructor arguments of `cls` and its
        parent charger classes, and the :py:class:`citylearn.base.Environment` arguments."""

        names = []

        for klass in cls.__mro__:
            if not (isinstance(klass, type) and issubclass(klass, Charger)) or '__init__' not in vars(klass):
                continue

            spec = inspect.getfullargspec(klass.__init__)
            names += [a for a in spec.args + spec.kwonlyargs if a != 'self']

        names += cls._environment_arguments()
        excluded = {'charger_simulation', 'charger_id', 'connected_electric_vehicle', 'incoming_electric_vehicle'}
        return list(dict.fromkeys(n for n in names if n not in excluded))

    @staticmethod
    def _unknown_attributes_message(unknown: Iterable[str], owner: str, known: Iterable[str] = None) -> str:
        known = list(Charger._attribute_names() if known is None else known)
        details = []

        for name in sorted(unknown):
            match = difflib.get_close_matches(name, known, n=1)
            details.append(f"'{name}'" + (f" (did you mean '{match[0]}'?)" if match else ''))

        return f"{owner} has unknown attributes: {', '.join(details)}."

    @classmethod
    def _validate_attributes(cls, attributes: Mapping[str, Any], path: str = 'attributes'):
        """Raise `ValueError` if `attributes` holds a name the charger does not accept."""

        known = cls._attribute_names()
        unknown = [key for key in (attributes or {}) if key not in known]

        if unknown:
            raise ValueError(cls._unknown_attributes_message(unknown, path, known=known))

    @property
    def nominal_power(self) -> float:
        """Rated power of the charger in kW, the default of `max_charging_power`."""

        return self.__nominal_power

    @nominal_power.setter
    def nominal_power(self, nominal_power: float):
        self.__nominal_power = None if nominal_power is None else float(nominal_power)

    @property
    def charger_type(self) -> Any:
        """Descriptive charger label from the schema; it has no effect on the simulation."""

        return self.__charger_type

    @charger_type.setter
    def charger_type(self, charger_type: Any):
        self.__charger_type = charger_type

    @property
    def charger_simulation(self) -> ChargerSimulation:

        return self.__charger_simulation
    
    @property
    def charger_id(self) -> str:
        """ID of the charger."""

        return self.__charger_id

    @property
    def max_charging_power(self) -> float:
        """Maximum charging power in kW."""

        return self.__max_charging_power

    @property
    def min_charging_power(self) -> float:
        """Minimum charging power in kW."""

        return self.__min_charging_power

    @property
    def max_discharging_power(self) -> float:
        """Maximum discharging power in kW."""

        return self.__max_discharging_power

    @property
    def min_discharging_power(self) -> float:
        """Minimum discharging power in kW."""

        return self.__min_discharging_power

    @property
    def charge_efficiency_curve(self) -> Optional[np.ndarray]:
        """Efficiency curve for charging containing power levels and corresponding efficiency values."""

        return self.__charge_efficiency_curve

    @property
    def discharge_efficiency_curve(self) -> Optional[np.ndarray]:
        """Efficiency curve for discharging containing power levels and corresponding efficiency values."""

        return self.__discharge_efficiency_curve

    @property
    def connected_electric_vehicle(self) -> ElectricVehicle:
        """Electric_Vehicle currently connected to charger"""

        return self.__connected_ev

    @property
    def incoming_electric_vehicle(self) -> ElectricVehicle:
        """Electric_Vehicle incoming to charger"""

        return self.__incoming_ev

    @property
    def efficiency(self) -> float:
        """Technical efficiency."""

        return self.__efficiency

    @property
    def phase_connection(self) -> str:
        """Electrical phase connection assignment."""

        return self.__phase_connection


    @property
    def past_connected_evs(self) -> List[ElectricVehicle]:
        r"""Each timestep with the list of Past connected Evs or None in the case no electric_vehicle was connected """

        return self.__past_connected_evs

    @property
    def past_charging_action_values_kwh(self) -> List[float]:
        r"""Actions given to charge/discharge in [kWh]. Different from the electricity consumption as in this an action can be given but no electric_vehicle being connect it will not consume such energy"""

        return self.__past_charging_action_values_kwh

    @property
    def gross_energy_charge(self):
        """Actual AC import before netting opposing calls in an interval."""
        return self.__gross_energy_charge

    @property
    def gross_energy_discharge(self):
        return self.__gross_energy_discharge

    @property
    def electricity_consumption(self) -> List[float]:
        r"""Electricity consumption time series."""

        return self.__electricity_consumption
    
    @property
    def time_step_ratio(self) -> float:
        r"""Ratio of the control step to the dataset step."""

        return self.__time_step_ratio

    @charger_simulation.setter
    def charger_simulation(self, charger_simulation: ChargerSimulation):
        self.__charger_simulation = charger_simulation

    @charger_id.setter
    def charger_id(self, charger_id: str):
        self.__charger_id = charger_id

    @max_charging_power.setter
    def max_charging_power(self, max_charging_power: float):
            if max_charging_power is None:
                self.__max_charging_power = (
                    self._DEFAULT_MAX_CHARGING_POWER if self.nominal_power is None else self.nominal_power
                )
            else:
                self.__max_charging_power = max_charging_power

    @min_charging_power.setter
    def min_charging_power(self, min_charging_power: float):
            if min_charging_power is None:
                self.__min_charging_power = 0.0
            else:
                self.__min_charging_power = min_charging_power

    @max_discharging_power.setter
    def max_discharging_power(self, max_discharging_power: float):
            if max_discharging_power is None:
                # V2G is off unless configured (#369).
                self.__max_discharging_power = 0.0
            else:
                self.__max_discharging_power = max_discharging_power

    @min_discharging_power.setter
    def min_discharging_power(self, min_discharging_power: float):
            if min_discharging_power is None:
                self.__min_discharging_power = 0.0
            else:
                self.__min_discharging_power = min_discharging_power

    @charge_efficiency_curve.setter
    def charge_efficiency_curve(self, charge_efficiency_curve: List[List[float]]):
        if charge_efficiency_curve is not None:
            self.__charge_efficiency_curve = validate_curve(charge_efficiency_curve, 'charge_efficiency_curve', efficiency=True)
        else:
            self.__charge_efficiency_curve = None

    @discharge_efficiency_curve.setter
    def discharge_efficiency_curve(self, discharge_efficiency_curve: List[List[float]]):
        if discharge_efficiency_curve is not None:
            self.__discharge_efficiency_curve = validate_curve(
                discharge_efficiency_curve, 'discharge_efficiency_curve', efficiency=True
            )
        else:
            self.__discharge_efficiency_curve = None

    @connected_electric_vehicle.setter
    def connected_electric_vehicle(self, electric_vehicle: ElectricVehicle):
        self.__connected_ev = electric_vehicle

    @incoming_electric_vehicle.setter
    def incoming_electric_vehicle(self, electric_vehicle: ElectricVehicle):
        self.__incoming_ev = electric_vehicle

    @phase_connection.setter
    def phase_connection(self, phase_connection: str):
        self.__phase_connection = None if phase_connection is None else str(phase_connection)

    @time_step_ratio.setter
    def time_step_ratio(self, time_step_ratio: float):
        self.__time_step_ratio = time_step_ratio    

    @efficiency.setter
    def efficiency(self, efficiency: float):
        if efficiency is None:
            self.__efficiency = 1.0
        else:
            assert 0 < efficiency <= 1, 'efficiency must be > 0.'
            self.__efficiency = efficiency

    def plug_car(self, electric_vehicle: ElectricVehicle):
        """
        Connects a electric_vehicle to the charger.

        Parameters
        ----------
        electric_vehicle : object
            electric_vehicle instance to be connected to the charger.
        """

        if self.connected_electric_vehicle is not None:
            raise ValueError("Charger is already in use.")
        self.connected_electric_vehicle = electric_vehicle
        self.__past_connected_evs[self.time_step] = self.connected_electric_vehicle

    def associate_incoming_car(self, electric_vehicle: ElectricVehicle):
        """
        Associates incoming electric_vehicle to the charger.

        Parameters
        ----------
        electric_vehicle : object
            electric_vehicle instance to be connected to the charger.
        """

        self.incoming_electric_vehicle = electric_vehicle

    def get_efficiency(self, power: float, charging: bool) -> float:
        """
        Returns the efficiency corresponding to a given power level.

        If no efficiency curve is set, returns self.efficiency.
        If a curve is set, interpolates efficiency from the appropriate curve.

        Parameters
        ----------
        power : float
            The charging or discharging power level (normalized between 0 and 1).
        charging : bool
            Whether the power level corresponds to charging (True) or discharging (False).

        Returns
        -------
        float
            The interpolated efficiency at the given power level.
        """
        # Select the correct efficiency curve
        efficiency_curve = self.__charge_efficiency_curve if charging else self.__discharge_efficiency_curve
        # If no curve is set, return default efficiency
        if efficiency_curve is None:
            return self.efficiency  # Default efficiency

        # Ensure efficiency_curve is properly shaped
        assert efficiency_curve.shape[0] == 2, "Efficiency curve must have shape (2, N)."

        power_levels, efficiencies = efficiency_curve  # Unpack rows
        return np.interp(power, power_levels, efficiencies)  # Interpolated efficiency

    @staticmethod
    def _deadband_power_kw(action_value: float, max_power_kw: float, min_power_kw: float) -> float:
        """Return requested power after enforcing charger minimum-power deadband."""

        max_power_kw = max(float(max_power_kw), 0.0)
        min_power_kw = max(min(float(min_power_kw), max_power_kw), 0.0)

        if max_power_kw <= 0.0:
            return 0.0

        requested_power_kw = abs(float(action_value)) * max_power_kw
        # Entity actions are float32. A command exactly at the minimum can
        # round a fraction below it; preserve that valid command without
        # admitting materially sub-minimum requests.
        tolerance_kw = float(np.finfo(np.float32).eps) * max_power_kw
        if requested_power_kw + tolerance_kw < min_power_kw:
            return 0.0

        return min(max(requested_power_kw, min_power_kw), max_power_kw)

    def _signed_power_from_action(self, action_value: float) -> Tuple[float, bool]:
        try:
            action_value = float(np.clip(float(action_value), -1.0, 1.0))
        except (TypeError, ValueError):
            return 0.0, True

        if not np.isfinite(action_value):
            return 0.0, True

        if action_value > 0.0:
            return self._deadband_power_kw(
                action_value,
                self.max_charging_power,
                self.min_charging_power,
            ), True

        if action_value < 0.0:
            return -self._deadband_power_kw(
                action_value,
                self.max_discharging_power,
                self.min_discharging_power,
            ), False

        return 0.0, True

    def _battery_command(
        self, signed_power_kw: float, charging: bool, transfer_seconds: float = None
    ) -> Tuple[float, float, float]:
        """Charger efficiency, commanded AC energy and battery-side energy, in control-step kWh, for a power request.

        ``transfer_seconds`` is the time the power is applied for, the time step by default.
        """

        transfer_seconds = self.seconds_per_time_step if transfer_seconds is None else transfer_seconds

        if charging:
            applied_power_kw = abs(signed_power_kw)
            normalized_power = applied_power_kw / max(self.max_charging_power, ZERO_DIVISION_PLACEHOLDER)
            efficiency = self.get_efficiency(normalized_power, charging)
            commanded_energy_kwh = normalized_power_action_to_energy_kwh(
                normalized_power,
                self.max_charging_power,
                transfer_seconds,
            )
            battery_energy_kwh = commanded_energy_kwh * efficiency
        else:
            applied_power_kw = abs(signed_power_kw)
            normalized_power = applied_power_kw / max(self.max_discharging_power, ZERO_DIVISION_PLACEHOLDER)
            efficiency = self.get_efficiency(normalized_power, charging)
            commanded_energy_kwh = -normalized_power_action_to_energy_kwh(
                normalized_power,
                self.max_discharging_power,
                transfer_seconds,
            )
            battery_energy_kwh = commanded_energy_kwh / max(efficiency, ZERO_DIVISION_PLACEHOLDER)

        return efficiency, commanded_energy_kwh, battery_energy_kwh

    def _applied_ac_energy(self, battery_energy_kwh: float, commanded_battery_energy_kwh: float, charging: bool,
                           efficiency: float, transfer_seconds: float = None) -> Tuple[float, float]:
        """Charger efficiency and AC energy, in control-step kWh, for the energy the EV battery accepted.

        When the battery limits the transfer, the efficiency curve is evaluated at the applied AC power instead
        of at the commanded power, by bracketed root-finding clamped to the charger's rated power until the AC
        energy and efficiency at its power match the accepted battery energy (#424, #511). A constant efficiency,
        or a transfer the battery does not limit, is unchanged.
        """

        def to_ac(eff: float) -> float:
            return (
                battery_energy_kwh / max(eff, ZERO_DIVISION_PLACEHOLDER)
                if battery_energy_kwh >= 0 else battery_energy_kwh * eff
            )

        ac_energy = to_ac(efficiency)
        curve = self.__charge_efficiency_curve if charging else self.__discharge_efficiency_curve
        # StorageDevice._charge stores transfers in float32 (~1.19e-7 relative precision);
        # 1-ULP upward/downward rounding is not battery clipping and must not trigger root-finding.
        f32_tol = 5.0e-7 * max(1.0, abs(commanded_battery_energy_kwh))
        limited = (
            battery_energy_kwh * commanded_battery_energy_kwh < 0.0
            or abs(battery_energy_kwh) < abs(commanded_battery_energy_kwh) - f32_tol
        )
        if curve is None or not limited:
            return efficiency, ac_energy

        if battery_energy_kwh == 0.0:
            return float(self.get_efficiency(0.0, charging)), 0.0

        dur_seconds = self.seconds_per_time_step if transfer_seconds is None else transfer_seconds
        max_power_kw = float(self.max_charging_power if charging else self.max_discharging_power)
        max_ac_energy = power_kw_to_energy_kwh(max(max_power_kw, 0.0), dur_seconds)
        if max_ac_energy <= 0.0:
            return float(self.get_efficiency(0.0, charging)), 0.0

        sign = 1.0 if battery_energy_kwh >= 0.0 else -1.0
        target_dc = abs(float(battery_energy_kwh))
        power_denom = max(max_power_kw, ZERO_DIVISION_PLACEHOLDER)

        def eff_at(ac_mag: float) -> float:
            normalized_power = abs(energy_kwh_to_power_kw(ac_mag, dur_seconds)) / power_denom
            return float(self.get_efficiency(normalized_power, charging))

        def residual(ac_mag: float) -> Tuple[float, float]:
            eff_val = eff_at(ac_mag)
            if charging:
                return ac_mag * eff_val - target_dc, eff_val
            return ac_mag - target_dc * eff_val, eff_val

        # Bracket within [0, commanded_ac_mag] <= [0, max_ac_energy]: residual(0) <= 0 and
        # residual(upper) >= 0 whenever target_dc <= abs(commanded_battery_energy_kwh).
        commanded_ac_mag = (
            abs(commanded_battery_energy_kwh) / max(efficiency, ZERO_DIVISION_PLACEHOLDER)
            if charging else abs(commanded_battery_energy_kwh) * efficiency
        )
        hi = min(max(commanded_ac_mag, 0.0), max_ac_energy)
        res_hi, eff_hi = residual(hi)
        if res_hi < 0.0:
            res_max, eff_max = residual(max_ac_energy)
            if res_max > res_hi:
                hi = max_ac_energy
                res_hi, eff_hi = res_max, eff_max
            if res_hi < 0.0:
                return eff_hi, sign * hi

        lo = 0.0
        mid = hi
        eff_mid = eff_hi
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            res_mid, eff_mid = residual(mid)
            if abs(res_mid) <= 1.0e-12 * max(1.0, target_dc) or (hi - lo) <= 1.0e-12 * max(1.0, hi):
                break
            if res_mid < 0.0:
                lo = mid
            else:
                hi = mid

        return eff_mid, sign * mid

    def preview_power_kw(self, action_value: float) -> float:
        """Signed AC power in [kW] that :py:meth:`update_connected_electric_vehicle_soc` would draw, without applying it.

        It is the requested power limited by what the connected EV battery can take or give at this step: zero
        without a connected EV, and the energy to full or the energy available otherwise.
        """

        signed_power_kw, charging = self._signed_power_from_action(action_value)
        electric_vehicle = self.connected_electric_vehicle
        if signed_power_kw == 0.0 or electric_vehicle is None:
            return 0.0

        efficiency, _, battery_energy_kwh = self._battery_command(signed_power_kw, charging)
        battery = electric_vehicle.battery
        ratio = getattr(battery, 'time_step_ratio', None)
        battery_command = to_dataset_resolution_energy(battery_energy_kwh, ratio)
        battery_energy = battery.preview_charge(battery_command)
        ratio = 1.0 if ratio in (None, 0) else float(ratio)
        battery_energy *= ratio
        _, ac_energy = self._applied_ac_energy(battery_energy, battery_energy_kwh, charging, efficiency)
        return energy_kwh_to_power_kw(ac_energy, self.seconds_per_time_step)

    def get_requested_power_kw(self, action_value: float) -> float:
        """Return the signed charger power request in kW after min-power deadband."""

        signed_power_kw, _ = self._signed_power_from_action(action_value)
        return signed_power_kw

    def _schedule_value(self, name: str) -> float:
        """Finite value of a schedule row at the current step, else ``None``.

        The optional rows exist only in schedules written by a mobility provider
        (:mod:`citylearn.mobility`).
        """

        values = getattr(self.charger_simulation, name, None)
        if values is None or not 0 <= self.time_step < len(values):
            return None

        value = float(values[self.time_step])
        return value if np.isfinite(value) else None

    def _session_limits(self) -> Tuple[float, float, float]:
        """Connected seconds, discharge SOC floor and charge SOC ceiling of the current row, ``None`` when not set.

        An exact departure within the step (``electric_vehicle_departure_seconds``) also ends the
        connection.
        """

        connected_seconds = self._schedule_value('electric_vehicle_connected_seconds')
        departure_seconds = self._schedule_value('electric_vehicle_departure_seconds')
        if departure_seconds is not None:
            connected_seconds = connected_until(connected_seconds, departure_seconds, self.seconds_per_time_step)

        return (
            connected_seconds,
            self._schedule_value('electric_vehicle_discharge_soc_floor'),
            self._schedule_value('electric_vehicle_charge_soc_ceiling'),
        )

    def _known_departure_seconds(self, connected_seconds: float) -> float:
        return known_departure_seconds(
            self._schedule_value('electric_vehicle_departure_time'), connected_seconds, self.seconds_per_time_step,
            departure_seconds=self._schedule_value('electric_vehicle_departure_seconds'),
        )

    def _session_starts_now(self) -> bool:
        return getattr(self, '_session_started_at', None) == self.time_step

    def _uses_session_profile(self) -> bool:
        """Whether this step's energy comes from the session power profile."""

        if self.session_dynamics.enabled:
            return True

        # A vehicle that plugs in during the step delivers no energy before it is connected.
        since = self._schedule_value('electric_vehicle_connected_since_seconds')
        return since is not None and since < 0.0 and self._session_starts_now()

    def update_connected_electric_vehicle_soc(self, action_value: float):
        """
        Updates the SOC of the connected electric vehicle based on the charging/discharging action.

        Parameters
        ----------
        action_value : float
            The normalized charging or discharging action (range [-1, 1]).

        Notes
        -----
        When a mobility provider limits the connection to part of the time step
        (``connected_seconds``), the commanded power is applied for that time only. A session's
        ``discharge_soc_floor`` caps discharging so that the battery SOC stays at or above it;
        ``charge_soc_ceiling`` caps charging so that the battery SOC stays at or below it.
        """
        signed_power_kw, charging = self._signed_power_from_action(action_value)
        connected_seconds, soc_floor, soc_ceiling = self._session_limits()

        if self._uses_session_profile():
            self._update_from_session_profile(signed_power_kw, connected_seconds, soc_floor, soc_ceiling)
            return

        if connected_seconds is not None and connected_seconds <= 0.0:
            signed_power_kw = 0.0

        if signed_power_kw == 0.0:
            # Keep EV SOC state consistent at the current timestep even when no power is requested.
            # Without this, SOC at `time_step` can remain the zero-initialized default.
            if self.connected_electric_vehicle is not None:
                self.connected_electric_vehicle.battery.charge(0.0)
            self.__past_charging_action_values_kwh[self.time_step] = 0
            return

        transfer_seconds = self.seconds_per_time_step if connected_seconds is None else connected_seconds
        efficiency, commanded_energy_kwh, battery_energy_kwh = self._battery_command(
            signed_power_kw, charging, transfer_seconds
        )
        self.__past_charging_action_values_kwh[self.time_step] = commanded_energy_kwh

        if self.connected_electric_vehicle:
            electric_vehicle = self.connected_electric_vehicle

            # Battery model expects dataset-resolution energy. Convert from control-step kWh when needed.
            ratio = getattr(electric_vehicle.battery, 'time_step_ratio', None)
            battery_command = to_dataset_resolution_energy(battery_energy_kwh, ratio)
            if connected_seconds is None and (soc_floor is None or charging) and (soc_ceiling is None or not charging):
                electric_vehicle.battery.charge(battery_command)
            else:
                # Battery power limits and efficiency refer to the time the vehicle is plugged in.
                electric_vehicle.battery.charge(
                    battery_command,
                    duration_seconds=connected_seconds,
                    soc_floor=None if charging else soc_floor,
                    soc_ceiling=soc_ceiling if charging else None,
                )

            self._record_battery_transfer(electric_vehicle, battery_energy_kwh, charging, efficiency, transfer_seconds)

    def _record_battery_transfer(
        self, electric_vehicle: ElectricVehicle, commanded_battery_energy_kwh: float,
        charging: bool, efficiency: float, transfer_seconds: float = None,
    ):
        """Add the AC energy of the battery's last charge call to this step's charger series."""

        if getattr(electric_vehicle.battery, '_balance_time_step', -1) == self.time_step:
            battery_energy_balance = float(electric_vehicle.battery._last_transfer_energy)
        else:
            battery_energy_balance = float(electric_vehicle.battery.energy_balance[self.time_step])
        _, ac_energy = self._applied_ac_energy(
            battery_energy_balance, commanded_battery_energy_kwh, charging, efficiency,
            transfer_seconds=transfer_seconds,
        )
        # Add in float64 before storing, as NumPy 1 did; NEP 50 would add a Python float in float32.
        self.__electricity_consumption[self.time_step] = float(self.__electricity_consumption[self.time_step]) + ac_energy
        self.__gross_energy_charge[self.time_step] = float(self.__gross_energy_charge[self.time_step]) + max(float(ac_energy), 0.0)
        self.__gross_energy_discharge[self.time_step] = float(self.__gross_energy_discharge[self.time_step]) + max(-float(ac_energy), 0.0)
        # Preserve charger losses at the AC boundary for passive provenance.
        events = electric_vehicle.battery.energy_provenance_events
        if events:
            events[-1]['bus'] = float(ac_energy)

    def _update_from_session_profile(
        self,
        command_kw: float,
        connected_seconds: float,
        soc_floor: float,
        soc_ceiling: float = None,
    ):
        """Charge or discharge the connected vehicle with the exact energy of the session power profile.

        The profile (:func:`citylearn.internal.charger_dynamics.integrate_step`) is integrated in
        closed form. Its charging and discharging parts are applied in time order; the efficiency
        of each part is read from the efficiency curve at the part's average power, and the
        battery's power limits refer to the time the part lasts.
        """

        t = self.time_step
        electric_vehicle = self.connected_electric_vehicle
        if electric_vehicle is None:
            self._session_state = None
            self.__past_charging_action_values_kwh[t] = 0.0
            return

        state = getattr(self, '_session_state', None)
        if state is None or self._session_starts_now() or getattr(self, '_session_state_time_step', None) != t - 1:
            since = self._schedule_value('electric_vehicle_connected_since_seconds')
            state = SessionState(age_seconds=0.0 if since is None else since)

        profile = integrate_step(
            self.session_dynamics,
            state,
            command_kw=command_kw,
            step_seconds=self.seconds_per_time_step,
            connected_seconds=connected_seconds,
            departure_seconds=self._known_departure_seconds(connected_seconds),
        )
        self._session_state = profile.state
        self._session_state_time_step = t
        parts = profile.parts()
        commanded_energy_kwh = 0.0
        battery = electric_vehicle.battery
        ratio = getattr(battery, 'time_step_ratio', None)

        if len(parts) == 0:
            # Keep EV SOC state consistent at the current timestep when no energy flows.
            battery.charge(0.0)

        for sign, energy_kwh, seconds in parts:
            charging = sign > 0
            max_power = self.max_charging_power if charging else self.max_discharging_power
            average_power_kw = abs(energy_kwh) / max(seconds / 3600.0, ZERO_DIVISION_PLACEHOLDER)
            efficiency = self.get_efficiency(average_power_kw / max(max_power, ZERO_DIVISION_PLACEHOLDER), charging)
            battery_energy_kwh = (
                energy_kwh * efficiency if charging else energy_kwh / max(efficiency, ZERO_DIVISION_PLACEHOLDER)
            )
            battery.charge(
                to_dataset_resolution_energy(battery_energy_kwh, ratio),
                duration_seconds=seconds,
                soc_floor=None if charging else soc_floor,
                soc_ceiling=soc_ceiling if charging else None,
            )
            self._record_battery_transfer(electric_vehicle, battery_energy_kwh, charging, efficiency, seconds)
            commanded_energy_kwh += energy_kwh

        self.__past_charging_action_values_kwh[t] = commanded_energy_kwh


    def next_time_step(self):
        r"""Advance to next `time_step`"""

        self.connected_electric_vehicle = None
        self.incoming_electric_vehicle = None
        super().next_time_step()

    def reset(self):
        """
        Resets the Charger to its initial state by disconnecting all electric_vehicles.
        """
        super().reset()
        self.connected_electric_vehicle = None
        self.incoming_electric_vehicle = None
        self.__electricity_consumption = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.__gross_energy_charge = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.__gross_energy_discharge = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.__past_charging_action_values_kwh = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.__past_connected_evs = [None] * self.episode_tracker.episode_time_steps
        self._topology_connection_soc = {}
        self._double_booked_steps = set()
        self._session_state = None
        self._session_state_time_step = None
        self._session_started_at = None
        self.action_feedback_requested_action_normalized = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.action_feedback_limited_action_normalized = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.action_feedback_requested_power_kw = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.action_feedback_limited_power_kw = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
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

    def __str__(self):
        return str(self.as_dict())

    
    def as_dict(self) -> dict:
        """
        Return a dictionary representation of the charger and connected EV data.
        """
        net_consumption = self.electricity_consumption[self.time_step]

        if net_consumption > 0:
            consumption = f"{net_consumption}"
            production = "0.0"
        elif net_consumption < 0:
            consumption = "0.0"
            production = f"{abs(net_consumption)}"
        else:
            consumption = "0.0"
            production = "0.0"

        charger_data = {
            "Charger Consumption-kWh": consumption,
            "Charger Production-kWh": production,
            "Incoming EV Name": f"{self.incoming_electric_vehicle.name}" if self.incoming_electric_vehicle else "",
            "Charging Action-kWh": f"{self.past_charging_action_values_kwh[self.time_step]}"
        }

        # Check if EV is connected
        connected_ev = self.connected_electric_vehicle
        incoming_electric_vehicle = self.incoming_electric_vehicle
        if connected_ev:
            ev_data = {
                "EV SOC-%": f"{connected_ev.battery.soc[self.time_step]:.2f}",
                "EV Charger State": self.charger_simulation.electric_vehicle_charger_state[self.time_step],
                "EV Required SOC Departure-%": f"{self.charger_simulation.electric_vehicle_required_soc_departure[self.time_step]}",
                "EV Estimated SOC Arrival-%": f"{self.charger_simulation.electric_vehicle_estimated_soc_arrival[self.time_step]}",
                "EV Arrival Time": f"{self.charger_simulation.electric_vehicle_estimated_arrival_time[self.time_step]}",
                "EV Departure Time": f"{self.charger_simulation.electric_vehicle_departure_time[self.time_step]}",
                "Is EV Connected": True,
                "EV Name": connected_ev.name
            }
        elif incoming_electric_vehicle:
            ev_data = {
                "EV SOC-%": f"{incoming_electric_vehicle.battery.soc[self.time_step]:.2f}",
                "EV Charger State": self.charger_simulation.electric_vehicle_charger_state[self.time_step],
                "EV Required SOC Departure-%": f"{self.charger_simulation.electric_vehicle_required_soc_departure[self.time_step]}",
                "EV Estimated SOC Arrival-%": f"{self.charger_simulation.electric_vehicle_estimated_soc_arrival[self.time_step]}",
                "EV Arrival Time": f"{self.charger_simulation.electric_vehicle_estimated_arrival_time[self.time_step]}",
                "EV Departure Time": f"{self.charger_simulation.electric_vehicle_departure_time[self.time_step]}",
                "Is EV Connected": False,
                "EV Name": incoming_electric_vehicle.name
            }
        else:
            ev_data = {
                "EV SOC-%": "-1.00",
                "EV Charger State": "-1.00",
                "EV Required SOC Departure-%": "-1.00",
                "EV Estimated SOC Arrival-%": "-1.00",
                "EV Arrival Time": "-1.00",
                "EV Departure Time": "-1.00",
                "Is EV Connected": False,
                "EV Name": ""
            }

        # Merge charger and EV data
        charger_data.update(ev_data)
        return charger_data
    
    def render_simulation_end_data(self) -> dict:
        """
        Return a dictionary containing all simulation data across all time steps.
        The returned dictionary is structured with a general charger name and, for each time step,
        a dictionary with the charger data, EV data (if connected), and electricity consumption.

        Returns
        -------
        result : dict
            A JSON-like dictionary with the charger name and per-time-step data.
        """
        def _scalar(value):
            return value.item() if isinstance(value, np.generic) else value

        num_steps = self.episode_tracker.episode_time_steps - 1
        has_recorded_steps = self.time_step > 0 or any(ev is not None for ev in self.past_connected_evs[:num_steps])

        result = {
            'name': self.charger_id,
            'charger_data': []
        }

        for t in range(num_steps):
            time_step_data = {
                'time_step': int(t),
                'charger_id': self.charger_id,
                'electricity_consumption': float(self.electricity_consumption[t]),
                "Charging Action-kWh": f"{self.past_charging_action_values_kwh[t]}",
                'connected_ev': None,
                'incoming_ev': None
            }

            ev = self.past_connected_evs[t] if t < len(self.past_connected_evs) else None
            if ev is None and not has_recorded_steps and self.connected_electric_vehicle is not None:
                sim_check = self.charger_simulation
                if sim_check is None or (
                    t < len(sim_check.electric_vehicle_charger_state)
                    and sim_check.electric_vehicle_charger_state[t] == 1
                ):
                    ev = self.connected_electric_vehicle

            if ev is not None:
                sim = self.charger_simulation if self.charger_simulation is not None else getattr(ev, 'electric_vehicle_simulation', None)
                soc_series = ev.battery.soc
                soc_init = getattr(ev.battery, '_StorageDevice__soc_initialized', None)
                if t < len(soc_series):
                    if soc_init is not None and t < len(soc_init) and not bool(soc_init[t]):
                        soc_val = float(ev.battery.initial_soc if t == 0 else soc_series[t - 1])
                    else:
                        soc_val = float(soc_series[t])
                else:
                    soc_val = float(ev.battery.initial_soc)
                time_step_data['connected_ev'] = {
                    'name': ev.name,
                    'soc': soc_val,
                    'capacity': float(ev.battery.capacity),
                    'charger_state': _scalar(sim.electric_vehicle_charger_state[t]) if sim is not None and t < len(sim.electric_vehicle_charger_state) else None,
                    'required_soc_departure': _scalar(sim.electric_vehicle_required_soc_departure[t]) if sim is not None and t < len(sim.electric_vehicle_required_soc_departure) else None,
                    'estimated_soc_arrival': _scalar(sim.electric_vehicle_estimated_soc_arrival[t]) if sim is not None and t < len(sim.electric_vehicle_estimated_soc_arrival) else None,
                    'arrival_time': _scalar(sim.electric_vehicle_estimated_arrival_time[t]) if sim is not None and t < len(sim.electric_vehicle_estimated_arrival_time) else None,
                    'departure_time': _scalar(sim.electric_vehicle_departure_time[t]) if sim is not None and t < len(sim.electric_vehicle_departure_time) else None,
                }

            if not has_recorded_steps and self.incoming_electric_vehicle is not None:
                time_step_data['incoming_ev'] = {
                    'name': self.incoming_electric_vehicle.name
                }
            elif has_recorded_steps and self.charger_simulation is not None and t < len(self.charger_simulation.electric_vehicle_charger_state):
                if self.charger_simulation.electric_vehicle_charger_state[t] == 2:
                    ev_id = str(self.charger_simulation.electric_vehicle_id[t]).strip()
                    if ev_id and ev_id.lower() not in {'nan', 'none', 'null'}:
                        time_step_data['incoming_ev'] = {'name': ev_id}

            result['charger_data'].append(time_step_data)

        return result
