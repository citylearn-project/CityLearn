# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

from functools import lru_cache
import logging
import math
import warnings
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple, Union
from gymnasium import spaces
import numpy as np
from citylearn.internal.scalars import as_float, clip_scalar
import pandas as pd
from citylearn.base import Environment, EpisodeTracker
from citylearn.data import CarbonIntensity, EnergySimulation, Pricing, TOLERANCE, Weather, ZERO_DIVISION_PLACEHOLDER
if TYPE_CHECKING:
    # citylearn.dynamics imports torch, which only the LSTM dynamics need: import it when a schema uses them.
    from citylearn.dynamics import Dynamics, LSTMDynamics
from citylearn.electric_vehicle_charger import Charger
from citylearn.energy_model import (
    Battery, DeferrableAppliance, ElectricDevice, ElectricHeater, Escalator, HeatPump, PLACEHOLDER_DEVICE_RANDOM_SEED, PV,
    StorageDevice, StorageTank, WashingMachine,
)
from citylearn.internal import grid_availability
from citylearn.internal.building_ops import (
    BuildingOpsService,
    _REALIZED_ADDITIONAL_OBSERVATIONS,
    _REALIZED_ENERGY_SIMULATION_OBSERVATIONS,
    _REALIZED_WEATHER_OBSERVATIONS,
)
from citylearn.internal.service_energy import SERVICE_ENERGY_COMPONENTS
from citylearn.internal.units import (
    energy_kwh_to_power_kw,
    power_kw_to_energy_kwh,
    to_dataset_resolution_energy,
)
from citylearn.internal.service_energy import (
    is_power_outage_value,
    power_outage_mask,
    validate_power_outage_signal,
)
from citylearn.occupant import LogisticRegressionOccupant, Occupant
from citylearn.power_outage import PowerOutage
from citylearn.preprocessing import Normalize as Normalize, PeriodicNormalization
from citylearn import random_streams
from citylearn.utilities import parse_bool

LOGGER = logging.getLogger(__name__)
_NP_FLOAT32 = np.float32
_NP_FLOAT64 = np.float64
_NUMERIC_KINDS = frozenset(('f', 'i', 'u'))


@lru_cache(maxsize=256)
def _is_standard_building_cls(cls: type) -> bool:
    return (
        issubclass(cls, Building)
        and cls.__getattribute__ is object.__getattribute__
        and not hasattr(cls, '__getattr__')
    )


def __getattr__(name: str):
    # Names this module imported eagerly before torch became lazy, for code that still reads them from here.
    if name in ('Dynamics', 'LSTMDynamics'):
        from citylearn import dynamics

        return getattr(dynamics, name)

    if name == 'torch':
        try:
            import torch
        except ImportError:  # pragma: no cover - optional dependency for LSTM dynamics only
            return None

        return torch

    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')

class Building(Environment):
    r"""Base class for building.

    Parameters
    ----------
    energy_simulation : EnergySimulation
        Temporal features, cooling, heating, dhw and plug loads, solar generation and indoor environment time series.
    weather : Weather
        Outdoor weather conditions and forecasts time sereis.
    observation_metadata : dict
        Mapping of active and inactive observations.
    action_metadata : dict
        Mapping od active and inactive actions.
    episode_tracker: EpisodeTracker, optional
        :py:class:`citylearn.base.EpisodeTracker` object used to keep track of current episode time steps 
        for reading observations from data files.
    carbon_intensity : CarbonIntensity, optional
        Carbon dioxide emission rate time series.
    pricing : Pricing, optional
        Energy pricing and forecasts time series.
    dhw_storage : StorageTank, optional
        Hot water storage object for domestic hot water.
    cooling_storage : StorageTank, optional
        Cold water storage object for space cooling.
    heating_storage : StorageTank, optional
        Hot water storage object for space heating.
    electrical_storage : Battery, optional
        Electric storage object for meeting electric loads.
    dhw_device : Union[HeatPump, ElectricHeater], optional
        Electric device for meeting hot domestic hot water demand and charging `dhw_storage`.
    cooling_device : HeatPump, optional
        Electric device for meeting space cooling demand and charging `cooling_storage`.
    heating_device : Union[HeatPump, ElectricHeater], optional
        Electric device for meeting space heating demand and charging `heating_storage`.
    pv : PV, optional
        PV object for offsetting electricity demand from grid.
    name : str, optional
        Unique building name.
    observation_space_limit_delta: float, default: 0.0
        +/- buffer for observation space limits after they have been dynamically calculated.
    maximum_temperature_delta: float, default: 20.0
        Expected maximum absolute temperature delta above and below indoor dry-bulb temperature in [C].
    demand_observation_limit_factor: float, default: 1.15
        Multiplier for maximum cooling/heating/dhw demand observations when setting observation limits.
    simulate_power_outage: bool, default: False
        Whether to allow time steps when the grid is unavailable and loads must be met using only the 
        building's downward flexibility resources.
    stochastic_power_outage: bool, default: False
        Whether to use a stochastic function to determine outage time steps otherwise, 
        :py:class:`citylearn.building.Building.energy_simulation.power_outage` time series is used.
    stochastic_power_outage_model: PowerOutage, optional
        Power outage model class used to generate stochastic power outage signals.
    outage_vehicle_to_building: bool, default: False
        Whether a connected electric vehicle may discharge to the building during a power outage
        (vehicle-to-building backup). The discharge is limited to the islanded electric load that local supply
        does not cover. By default, electric vehicles cannot discharge during an outage.
    carbon_intensity : CarbonIntensity, optional
        Carbon dioxide emission rate time series.
    electric_vehicle_chargers : Charger, optional
        Electric Vehicle Chargers associated with the building.

    Other Parameters
    ----------------
    **kwargs : Any
        Other keyword arguments used to initialize super class.
    """

    #: Physics version of the building, see :py:mod:`citylearn.internal.physics_version`. Set by the
    #: environment and recorded in its metadata; 2 is the only version.
    physics_version: Optional[int] = None

    #: KPI baseline version of the building, see :py:mod:`citylearn.internal.baseline_version`. Set by the
    #: environment and recorded in its metadata; 2 is the only version.
    baseline_version: Optional[int] = None

    #: Supplies the EV charging that the KPI baseline keeps: a callable that takes the building and
    #: returns its charger consumption in the native BAU with the ``'full'`` target. Set by the environment.
    _baseline_ev_charging_source: Optional[Callable[['Building'], np.ndarray]] = None

    def __init__(
        self, energy_simulation: EnergySimulation, weather: Weather, observation_metadata: Mapping[str, bool],
        action_metadata: Mapping[str, bool], episode_tracker: EpisodeTracker,
        carbon_intensity: CarbonIntensity = None,
        pricing: Pricing = None, dhw_storage: StorageTank = None, cooling_storage: StorageTank = None,
        heating_storage: StorageTank = None, electrical_storage: Battery = None,
        dhw_device: Union[HeatPump, ElectricHeater] = None, cooling_device: HeatPump = None,
        heating_device: Union[HeatPump, ElectricHeater] = None, pv: PV = None, name: str = None,
        maximum_temperature_delta: float = None, observation_space_limit_delta: float = None,
        demand_observation_limit_factor: float = None, simulate_power_outage: bool = None,
        stochastic_power_outage: bool = None, stochastic_power_outage_model: PowerOutage = None,
        outage_vehicle_to_building: bool = None,
        electric_vehicle_chargers: List[Charger] = None, time_step_ratio: int = None,
        deferrable_appliances: List[DeferrableAppliance] = None, washing_machines: List[WashingMachine] = None,
        escalators: List[Escalator] = None,
        **kwargs: Any
    ):
        charging_constraints = kwargs.pop('charging_constraints', None)
        electrical_service = kwargs.pop('electrical_service', None)
        electrical_storage_phase_connection = kwargs.pop('electrical_storage_phase_connection', None)
        self._available_grid_power: Optional[grid_availability.AvailableGridPower] = kwargs.pop('available_grid_power', None)
        self.equity_group = kwargs.pop('equity_group', None)
        # Placeholder devices are created below, before `Environment.__init__`, and follow this version.
        self._set_random_stream(kwargs.pop('random_stream_version', None), kwargs.pop('random_stream_key', None))
        self.name = name
        self.dhw_storage = dhw_storage
        self.cooling_storage = cooling_storage
        self.heating_storage = heating_storage
        self.electrical_storage = electrical_storage
        self.dhw_device = dhw_device
        self.cooling_device = cooling_device
        self.heating_device = heating_device
        self.__non_shiftable_load_device = ElectricDevice(
            nominal_power=0.0, random_stream_version=self.random_stream_version,
            random_stream_key=(*self.random_stream_key, 'non_shiftable_load_device'), **kwargs,
        )
        self.pv = pv
        self.time_step_ratio=time_step_ratio
        super().__init__(
            seconds_per_time_step=kwargs.get('seconds_per_time_step'),
            random_seed=kwargs.get('random_seed'),
            episode_tracker=episode_tracker,
            time_step_ratio=self.time_step_ratio,
        )
        self.algorithm_action_based_time_step_hours_ratio = self.seconds_per_time_step / 3600
        self.stochastic_power_outage_model = stochastic_power_outage_model
        self.deferrable_appliances = deferrable_appliances if deferrable_appliances is not None else washing_machines
        self.escalators = escalators
        self.electric_vehicle_chargers = electric_vehicle_chargers
        for devices in (self.electric_vehicle_chargers, self.deferrable_appliances, self.escalators):
            for device in devices or ():
                device.time_step_ratio = self.time_step_ratio
        self.energy_simulation = energy_simulation
        self.weather = weather
        self.carbon_intensity = carbon_intensity
        self.pricing = pricing
        self.observation_metadata = observation_metadata
        self.action_metadata = action_metadata
        self.observation_space_limit_delta = observation_space_limit_delta
        self.maximum_temperature_delta = maximum_temperature_delta
        self.demand_observation_limit_factor = demand_observation_limit_factor
        self.simulate_power_outage = simulate_power_outage
        self.stochastic_power_outage = stochastic_power_outage
        self.outage_vehicle_to_building = outage_vehicle_to_building
        self.non_periodic_normalized_observation_space_limits = None
        self.periodic_normalized_observation_space_limits = None
        self._energy_simulation_observation_sources: List[Tuple[str, np.ndarray]] = []
        self._weather_observation_sources: List[Tuple[str, np.ndarray]] = []
        self._pricing_observation_sources: List[Tuple[str, np.ndarray]] = []
        self._carbon_observation_sources: List[Tuple[str, np.ndarray]] = []
        self._additional_observation_sources: List[Tuple[str, np.ndarray]] = []
        self._decision_observation_sources: Tuple[Tuple[str, np.ndarray], ...] = ()
        self._realized_observation_sources: Tuple[Tuple[str, np.ndarray], ...] = ()
        self._ops_service = BuildingOpsService(self)
        self.observation_space = self.estimate_observation_space(include_all=False, normalize=False)
        self.action_space = self.estimate_action_space()
        self._initialize_charging_constraints(
            charging_constraints,
            electrical_service=electrical_service,
            electrical_storage_phase_connection=electrical_storage_phase_connection,
        )

    @property
    def energy_simulation(self) -> EnergySimulation:
        """Temporal features, cooling, heating, dhw and plug loads, solar generation and indoor environment time series."""

        return self.__energy_simulation

    @property
    def weather(self) -> Weather:
        """Outdoor weather conditions and forecasts time series."""

        return self.__weather

    @property
    def observation_metadata(self) -> Mapping[str, bool]:
        """Mapping of active and inactive observations."""

        return self.__observation_metadata

    @property
    def action_metadata(self) -> Mapping[str, bool]:
        """Mapping od active and inactive actions."""

        return self.__action_metadata

    @property
    def carbon_intensity(self) -> CarbonIntensity:
        """Carbon dioxide emission rate time series."""

        return self.__carbon_intensity

    @property
    def pricing(self) -> Pricing:
        """Energy pricing and forecasts time series."""

        return self.__pricing

    @property
    def dhw_storage(self) -> StorageTank:
        """Hot water storage object for domestic hot water."""

        return self.__dhw_storage

    @property
    def cooling_storage(self) -> StorageTank:
        """Cold water storage object for space cooling."""

        return self.__cooling_storage

    @property
    def heating_storage(self) -> StorageTank:
        """Hot water storage object for space heating."""

        return self.__heating_storage

    @property
    def electrical_storage(self) -> Battery:
        """Electric storage object for meeting electric loads."""

        return self.__electrical_storage

    @property
    def dhw_device(self) -> Union[HeatPump, ElectricHeater]:
        """Electric device for meeting hot domestic hot water demand and charging `dhw_storage`."""

        return self.__dhw_device

    @property
    def cooling_device(self) -> HeatPump:
        """Electric device for meeting space cooling demand and charging `cooling_storage`."""

        return self.__cooling_device

    @property
    def heating_device(self) -> Union[HeatPump, ElectricHeater]:
        """Electric device for meeting space heating demand and charging `heating_storage`."""

        return self.__heating_device

    @property
    def non_shiftable_load_device(self) -> ElectricDevice:
        """Generic electric device for meeting non_shiftable_load."""

        return self.__non_shiftable_load_device

    @property
    def pv(self) -> PV:
        """PV object for offsetting electricity demand from grid."""

        return self.__pv

    @property
    def electric_vehicle_chargers(self) -> List[Charger]:
        """Electric Vehicle Chargers associated with the building for charging connected eletric vehicles."""

        return self.__electric_vehicle_chargers

    @property
    def charger_phase_map(self) -> Mapping[str, str]:
        return getattr(self, '_charger_phase_map', {})

    @property
    def charging_building_limit_kw(self) -> float:
        return getattr(self, '_building_charger_limit_kw', None)

    @property
    def available_grid_power(self) -> Optional[float]:
        """Grid import power available at the current time step in [kW], or None without a series.

        It is the smaller of `electrical_service.limits.total.import_kw` and the
        `electrical_service.available_grid_power` series value at the current time step.
        """

        if getattr(self, '_available_grid_power', None) is None:
            return None

        return grid_availability.import_limit_kw(self, self.time_step)

    def electrical_service_import_limit_kw(self, time_step: int = None) -> float:
        """Total grid import limit in force at an episode time step in [kW]; NaN when unlimited."""

        return grid_availability.import_limit_kw(self, time_step)

    @property
    def electrical_service_enabled(self) -> bool:
        return bool(getattr(self, '_electrical_service_enabled', False))

    @property
    def electrical_service_mode(self) -> str:
        return getattr(self, '_electrical_service_mode', 'single_phase')

    @property
    def electrical_storage_phase_connection(self) -> str:
        return getattr(self, '_electrical_storage_phase_connection', 'L1')
    
    @property
    def deferrable_appliances(self) -> List[DeferrableAppliance]:
        """Deferrable appliances associated with the building."""

        return self.__deferrable_appliances

    @property
    def washing_machines(self) -> List[DeferrableAppliance]:
        """Backward-compatible alias for deferrable appliances."""

        return self.deferrable_appliances

    @property
    def escalators(self) -> List[Escalator]:
        """Aggregate escalators associated with the building."""

        return self.__escalators

    @property
    def name(self) -> str:
        """Unique building name."""

        return self.__name

    @property
    def observation_space_limit_delta(self) -> float:
        """+/- buffer for observation space limits after they have been dynamically calculated."""

        return self.__observation_space_limit_delta

    @property
    def maximum_temperature_delta(self) -> float:
        """Expected maximum absolute temperature delta above and below indoor dry-bulb temperature in [C]."""

        return self.__maximum_temperature_delta

    @property
    def demand_observation_limit_factor(self) -> float:
        """Multiplier for maximum cooling/heating/dhw demand observations when setting observation limits."""

        return self.__demand_observation_limit_factor

    @property
    def simulate_power_outage(self) -> bool:
        """Whether to allow time steps when the grid is unavailable and loads must be met using only the 
        building's downward flexibility resources."""

        return self.__simulate_power_outage

    @property
    def stochastic_power_outage(self) -> bool:
        """Whether to use a stochastic function to determine outage time steps otherwise, 
        :py:class:`citylearn.building.Building.energy_simulation.power_outage` time series is used."""

        return self.__stochastic_power_outage

    @property
    def outage_vehicle_to_building(self) -> bool:
        """Whether a connected electric vehicle may discharge to the building during a power outage."""

        return self.__outage_vehicle_to_building

    @property
    def observation_space(self) -> spaces.Box:
        """Agent observation space."""

        return self.__observation_space

    @property
    def action_space(self) -> spaces.Box:
        """Agent action spaces."""

        return self.__action_space

    @property
    def active_observations(self) -> List[str]:
        """Observations in `observation_metadata` with True value i.e. obeservable."""

        return [k for k, v in self.observation_metadata.items() if v]

    @property
    def flat_observation_order(self) -> List[str]:
        """Active observations in the order of the flat observation vector and `observation_space`.

        Building-level observations keep `active_observations` order; per-device observations (EV
        chargers, deferrable appliances, escalators) follow, grouped by device.
        """

        return self._ops_service.flat_observation_order()

    @property
    def active_actions(self) -> List[str]:
        """Actions in `action_metadata` with True value i.e. 
        indicates which storage systems are to be controlled during simulation."""

        return [k for k, v in self.action_metadata.items() if v]

    @property
    def net_electricity_consumption_emission_without_storage_and_pv(self) -> np.ndarray:
        """Carbon dioxide emmission from `net_electricity_consumption_without_storage_pv` time series, in [kg_co2]."""

        return (self.carbon_intensity.carbon_intensity[0:self.time_step + 1] * self.net_electricity_consumption_without_storage_and_pv).clip(min=0)

    @property
    def net_electricity_consumption_cost_without_storage_and_pv(self) -> np.ndarray:
        """net_electricity_consumption_without_storage_and_pv` cost time series, in [$]."""

        return (
            self.pricing.electricity_pricing[0:self.time_step + 1]
            * np.clip(self.net_electricity_consumption_without_storage_and_pv, 0.0, None)
        )

    @property
    def net_electricity_consumption_without_storage_and_pv(self) -> np.ndarray:
        """Net electricity consumption in the absence of flexibility provided by storage devices, 
        and self generation time series, in [kWh]. 
        
        Notes
        -----
        net_electricity_consumption_without_storage_and_pv = 
        `net_electricity_consumption_without_storage` - `solar_generation`
        """

        return self._without_grid_during_outage(self.net_electricity_consumption_without_storage - self.solar_generation)

    def _without_grid_during_outage(self, values: np.ndarray) -> np.ndarray:
        """Set a counterfactual net electricity consumption series to zero at power outage time steps.

        The controlled building exchanges no energy with the grid while it is down (see
        `update_variables`), so counterfactual series follow the same rule to stay comparable.
        """

        if not self.simulate_power_outage:
            return values

        outage = power_outage_mask(self.power_outage_signal)

        if not outage.any():
            return values

        values = np.array(values, copy=True)
        values[outage] = 0.0

        return values

    @property
    def net_electricity_consumption_emission_without_storage(self) -> np.ndarray:
        """Carbon dioxide emmission from `net_electricity_consumption_without_storage` time series, in [kg_co2]."""

        return (self.carbon_intensity.carbon_intensity[0:self.time_step + 1] * self.net_electricity_consumption_without_storage).clip(min=0)

    @property
    def net_electricity_consumption_cost_without_storage(self) -> np.ndarray:
        """`net_electricity_consumption_without_storage` cost time series, in [$]."""

        return (
            self.pricing.electricity_pricing[0:self.time_step + 1]
            * np.clip(self.net_electricity_consumption_without_storage, 0.0, None)
        )

    @property
    def net_electricity_consumption_without_storage(self) -> np.ndarray:
        """Net electricity consumption in the absence of flexibility provided by storage devices time series, in [kWh].

        Notes
        -----
        The default KPI baseline. It removes the storage devices from the controlled run and replaces the EV
        charging of the controlled run with the EV charging of the native business-as-usual (BAU) run:

        net_electricity_consumption_without_storage = `net_electricity_consumption` - (`cooling_storage_electricity_consumption`
        + `heating_storage_electricity_consumption` + `dhw_storage_electricity_consumption`
        + `electrical_storage_electricity_consumption` + `chargers_electricity_consumption`)
        + BAU `chargers_electricity_consumption`

        The BAU charges each car on arrival at maximum power until it is full, and never discharges it, so the
        cars get the energy they need, without V2G, and the baseline is the same whatever the controller does with
        the cars. The BAU charging comes from the native BAU sidecar of the same scenario
        (:py:meth:`citylearn.citylearn.CityLearnEnv.run_business_as_usual_baseline` with the ``'full'`` target,
        whatever `business_as_usual_ev_charge_target` is), so it is run when a building has EV chargers.
        Buildings without chargers need no sidecar. The deferrable appliances and the HVAC stay as the
        controller ran them in this series. The default KPI condition adds, for buildings with temperature
        dynamics (LSTM), the difference to the dataset's ideal-load heating and cooling demand
        (:py:attr:`net_electricity_consumption_without_storage_and_partial_load`).

        See :py:mod:`citylearn.internal.baseline_version`.

        Like the controlled series, it is zero at power outage time steps: there is no grid exchange while the grid is down.
        """

        values = self.net_electricity_consumption - np.sum([
            self.cooling_storage_electricity_consumption,
            self.heating_storage_electricity_consumption,
            self.dhw_storage_electricity_consumption,
            self.electrical_storage_electricity_consumption,
            self.chargers_electricity_consumption,
        ], axis=0)

        if self.electric_vehicle_chargers or getattr(self, '_had_electric_vehicle_chargers', False):
            values = values + self._baseline_ev_charging(len(values))

        return self._without_grid_during_outage(values)

    def _baseline_ev_charging(self, length: int) -> np.ndarray:
        """EV charging that the baseline keeps: the building's BAU charger consumption, `length` steps."""

        source = self._baseline_ev_charging_source

        if source is None:
            raise ValueError(
                f'Building {self.name!r} has EV chargers, and the KPI baseline adds back their charging in '
                'the native BAU run, which only an environment can supply. Evaluate the building through its '
                'CityLearnEnv.'
            )

        charging = np.asarray(source(self))

        if charging.shape[0] < length:
            raise ValueError(
                f'The native BAU run supplies {charging.shape[0]} EV charging time steps for building {self.name!r}, '
                f'fewer than the {length} the baseline needs.'
            )

        return charging[:length]

    @property
    def net_electricity_consumption_emission(self) -> np.ndarray:
        """Carbon dioxide emmission from `net_electricity_consumption` time series, in [kg_co2]."""

        return self.__net_electricity_consumption_emission[:self.time_step + 1]

    @property
    def net_electricity_consumption_cost(self) -> np.ndarray:
        """`net_electricity_consumption` cost time series, in [$]."""

        return self.__net_electricity_consumption_cost[:self.time_step + 1]

    @property
    def net_electricity_consumption(self) -> np.ndarray:
        """Net electricity consumption time series, in [kWh]."""

        return self.__net_electricity_consumption[:self.time_step + 1]

    @property
    def cooling_electricity_consumption(self) -> np.ndarray:
        """`cooling_device` net electricity consumption in meeting cooling demand and `cooling_storage` energy demand time series, in [kWh]. 
        """

        return self.cooling_device.electricity_consumption[:self.time_step + 1]

    @property
    def heating_electricity_consumption(self) -> np.ndarray:
        """`heating_device` net electricity consumption in meeting heating demand and `heating_storage` energy demand time series, in [kWh]. 
        """

        return self.heating_device.electricity_consumption[:self.time_step + 1]

    @property
    def dhw_electricity_consumption(self) -> np.ndarray:
        """`dhw_device` net electricity consumption in meeting domestic hot water and `dhw_storage` energy demand time series, in [kWh]. 
        """

        return self.dhw_device.electricity_consumption[:self.time_step + 1]

    @property
    def non_shiftable_load_electricity_consumption(self) -> np.ndarray:
        """`non_shiftable_load_device` net electricity consumption in meeting `non_shiftable_load` energy demand time series, in [kWh]. 
        """

        return self.non_shiftable_load_device.electricity_consumption[:self.time_step + 1]

    @property
    def cooling_storage_electricity_consumption(self) -> np.ndarray:
        """`cooling_storage` net electricity consumption time series, in [kWh]. 
        
        Positive values indicate `cooling_device` electricity consumption to charge `cooling_storage` while negative values indicate avoided `cooling_device` 
        electricity consumption by discharging `cooling_storage` to meet `cooling_demand`.
        """

        return self._storage_electricity_consumption('cooling', slice(None, self.time_step + 1))

    @property
    def heating_storage_electricity_consumption(self) -> np.ndarray:
        """`heating_storage` net electricity consumption time series, in [kWh]. 
        
        Positive values indicate `heating_device` electricity consumption to charge `heating_storage` while negative values indicate avoided `heating_device` 
        electricity consumption by discharging `heating_storage` to meet `heating_demand`.
        """

        return self._storage_electricity_consumption('heating', slice(None, self.time_step + 1))

    @property
    def dhw_storage_electricity_consumption(self) -> np.ndarray:
        """`dhw_storage` net electricity consumption time series, in [kWh]. 
        
        Positive values indicate `dhw_device` electricity consumption to charge `dhw_storage` while negative values indicate avoided `dhw_device` 
        electricity consumption by discharging `dhw_storage` to meet `dhw_demand`.
        """

        return self._storage_electricity_consumption('dhw', slice(None, self.time_step + 1))

    def _storage_electricity_consumption(self, storage: str, time_steps: slice) -> np.ndarray:
        """Electricity consumption for the energy balance of the `cooling`, `heating` or `dhw` storage over `time_steps`, in [kWh]."""

        energy_balance = getattr(self, f'{storage}_storage').energy_balance[time_steps]

        if storage == 'cooling':
            return self.cooling_device.get_input_power(energy_balance, self.weather.outdoor_dry_bulb_temperature[time_steps], False)

        device = getattr(self, f'{storage}_device')

        if isinstance(device, HeatPump):
            return device.get_input_power(energy_balance, self.weather.outdoor_dry_bulb_temperature[time_steps], True)

        return device.get_input_power(energy_balance)

    def storage_electricity_consumption_at(self, storage: str, time_step: int) -> float:
        """`<storage>_storage_electricity_consumption[time_step]` for `storage` in `cooling`, `heating`, `dhw` or
        `electrical` and a non-negative `time_step`, in [kWh].

        Evaluates only that time step instead of the whole series, with the same result.
        """

        if storage == 'electrical':
            values = np.array([self.electrical_storage.electricity_consumption_at(time_step)])
            return self._with_archived_storage_electricity(values, time_step)[0]

        return self._storage_electricity_consumption(storage, slice(time_step, time_step + 1))[0]

    @property
    def electrical_storage_electricity_consumption(self) -> np.ndarray:
        """Energy supply from grid and/or `PV` to `electrical_storage` time series, in [kWh]."""

        return self._with_archived_storage_electricity(self.electrical_storage.electricity_consumption[:self.time_step + 1], 0)

    def _with_archived_storage_electricity(self, values: np.ndarray, start: int) -> np.ndarray:
        """Overlay on `values`, which begin at time step `start`, the storage consumption archived when the
        `electrical_storage` instance was replaced (asset removal or installation, or a member rejoining)."""

        return self._overlay_archived_storage(getattr(self, '_archived_storage_electricity', None), values, start)

    def _with_archived_storage_energy_balance(self, values: np.ndarray, start: int) -> np.ndarray:
        """Overlay on `values`, which begin at time step `start`, the storage energy balance archived when the
        `electrical_storage` instance was replaced."""

        return self._overlay_archived_storage(getattr(self, '_archived_storage_energy_balance', None), values, start)

    @staticmethod
    def _overlay_archived_storage(prefix: Optional[np.ndarray], values: np.ndarray, start: int) -> np.ndarray:
        if prefix is not None:
            values = values.copy()
            size = max(min(len(prefix) - start, len(values)), 0)
            values[:size] = prefix[start:start + size]
        return values

    def _electrical_storage_history_prefix(self, time_step: int) -> Tuple[np.ndarray, np.ndarray]:
        """The building's `electrical_storage` electricity consumption and energy balance before `time_step`.

        Both include what earlier instances archived, so they can be archived again when the current
        instance is replaced. Steps the series do not cover are zero.
        """

        time_step = max(int(time_step), 0)
        prefixes = []
        for values in (
            self.electrical_storage_electricity_consumption,
            self._with_archived_storage_energy_balance(self.electrical_storage.energy_balance[:self.time_step + 1], 0),
        ):
            prefix = np.zeros(time_step, dtype=float)
            size = min(time_step, len(values))
            prefix[:size] = values[:size]
            prefixes.append(prefix)

        return prefixes[0], prefixes[1]

    def _archive_electrical_storage_history(self, time_step: int) -> None:
        """Keep the `electrical_storage` history before `time_step` in the building's series.

        Called before the instance is replaced at `time_step`, so the building's battery series, the
        baselines without storage and the district sums keep the energy the replaced battery moved
        while it was installed.
        """

        self._archived_storage_electricity, self._archived_storage_energy_balance = (
            self._electrical_storage_history_prefix(time_step)
        )
    
    @property
    def pv_curtailment(self) -> np.ndarray:
        """Available PV not admitted to the islanded AC bus, in kWh/interval."""
        return self.__pv_curtailment[:self.time_step + 1]

    @property
    def chargers_electricity_consumption(self) -> np.ndarray:
        """Electricity consumption of chargers time series, in [kWh]."""

        return self.__chargers_electricity_consumption[:self.time_step + 1]
    
    @property
    def deferrable_appliances_electricity_consumption(self) -> np.ndarray:
        """Electricity consumption of deferrable appliances time series, in [kWh]."""

        return self.__deferrable_appliances_electricity_consumption[:self.time_step + 1]

    @property
    def washing_machines_electricity_consumption(self) -> np.ndarray:
        """Backward-compatible alias for deferrable appliance electricity consumption."""

        return self.deferrable_appliances_electricity_consumption

    @property
    def escalators_electricity_consumption(self) -> np.ndarray:
        """Electricity consumption of escalators in [kWh]."""

        return self.__escalators_electricity_consumption[:self.time_step + 1]

    @property
    def energy_from_cooling_device_to_cooling_storage(self) -> np.ndarray:
        """Energy supply from `cooling_device` to `cooling_storage` time series, in [kWh]."""

        return self.cooling_storage.energy_balance[:self.time_step + 1].clip(min=0)

    @property
    def energy_from_heating_device_to_heating_storage(self) -> np.ndarray:
        """Energy supply from `heating_device` to `heating_storage` time series, in [kWh]."""

        return self.heating_storage.energy_balance[:self.time_step + 1].clip(min=0)

    @property
    def energy_from_dhw_device_to_dhw_storage(self) -> np.ndarray:
        """Energy supply from `dhw_device` to `dhw_storage` time series, in [kWh]."""

        return self.dhw_storage.energy_balance[:self.time_step + 1].clip(min=0)

    @property
    def energy_to_electrical_storage(self) -> np.ndarray:
        """Energy supply from `electrical_device` to building time series, in [kWh]."""

        return self._with_archived_storage_energy_balance(
            self.electrical_storage.energy_balance[:self.time_step + 1], 0
        ).clip(min=0)

    @property
    def energy_from_cooling_device(self) -> np.ndarray:
        """Energy supply from `cooling_device` to building time series, in [kWh]."""

        return self.__energy_from_cooling_device[:self.time_step + 1]

    @property
    def energy_from_heating_device(self) -> np.ndarray:
        """Energy supply from `heating_device` to building time series, in [kWh]."""

        return self.__energy_from_heating_device[:self.time_step + 1]

    @property
    def energy_from_dhw_device(self) -> np.ndarray:
        """Energy supply from `dhw_device` to building time series, in [kWh]."""

        return self.__energy_from_dhw_device[:self.time_step + 1]

    @property
    def energy_to_non_shiftable_load(self) -> np.ndarray:
        """Energy supply from grid, PV and battery to non shiftable loads, in [kWh]."""

        return self.__energy_to_non_shiftable_load[:self.time_step + 1]

    @property
    def energy_from_cooling_storage(self) -> np.ndarray:
        """Energy supply from `cooling_storage` to building time series, in [kWh]."""

        return self._energy_from_storage(self.cooling_storage, slice(None, self.time_step + 1))

    @property
    def energy_from_heating_storage(self) -> np.ndarray:
        """Energy supply from `heating_storage` to building time series, in [kWh]."""

        return self._energy_from_storage(self.heating_storage, slice(None, self.time_step + 1))

    @property
    def energy_from_dhw_storage(self) -> np.ndarray:
        """Energy supply from `dhw_storage` to building time series, in [kWh]."""

        return self._energy_from_storage(self.dhw_storage, slice(None, self.time_step + 1))

    @property
    def energy_from_electrical_storage(self) -> np.ndarray:
        """Energy supply from `electrical_storage` to building time series, in [kWh]."""

        return self._with_archived_storage_energy_balance(
            self.electrical_storage.energy_balance[:self.time_step + 1], 0
        ).clip(max=0) * -1

    @staticmethod
    def _energy_from_storage(storage: StorageDevice, time_steps: slice) -> np.ndarray:
        """Energy supplied by `storage` (its discharge) over `time_steps`, in [kWh]."""

        return storage.energy_balance[time_steps].clip(max=0) * -1

    @staticmethod
    def _energy_from_storage_at(storage: StorageDevice, time_step: int) -> float:
        """Single-step equivalent of ``_energy_from_storage(storage, slice(time_step, time_step + 1))[0]``."""

        eb = storage.energy_balance
        if (
            type(eb) is np.ndarray
            and eb.ndim == 1
            and eb.dtype.kind == 'f'
            and type(time_step) is int
            and 0 <= time_step < len(eb)
        ):
            val = float(eb[time_step])
            if val < 0.0:
                return -val
            return -0.0 if val == val else val

        return float(Building._energy_from_storage(storage, slice(time_step, time_step + 1))[0])

    @property
    def indoor_dry_bulb_temperature(self) -> np.ndarray:
        """dry bulb temperature time series, in [C].
        
        This is the temperature when cooling_device and heating_device are controlled.
        """

        return self.energy_simulation.indoor_dry_bulb_temperature[0:self.time_step + 1]

    @property
    def indoor_dry_bulb_temperature_cooling_set_point(self) -> np.ndarray:
        """Dry bulb temperature cooling set point time series, in [C]."""

        return self.energy_simulation.indoor_dry_bulb_temperature_cooling_set_point[0:self.time_step + 1]

    @property
    def indoor_dry_bulb_temperature_heating_set_point(self) -> np.ndarray:
        """Dry bulb temperature heating set point time series, in [C]."""

        return self.energy_simulation.indoor_dry_bulb_temperature_heating_set_point[0:self.time_step + 1]

    @property
    def comfort_band(self) -> np.ndarray:
        """Occupant comfort band above the `indoor_dry_bulb_temperature_cooling_set_point` and below the `indoor_dry_bulb_temperature_heating_set_point`, in [C]."""

        return self.energy_simulation.comfort_band[0:self.time_step + 1]

    @property
    def occupant_count(self) -> np.ndarray:
        """Building occupant count time series, in [people]."""

        return self.energy_simulation.occupant_count[0:self.time_step + 1]

    @property
    def cooling_demand(self) -> np.ndarray:
        """Space cooling demand to be met by `cooling_device` and/or `cooling_storage` time series, in [kWh]."""

        return self.energy_simulation.cooling_demand[0:self.time_step + 1]

    @property
    def heating_demand(self) -> np.ndarray:
        """Space heating demand to be met by `heating_device` and/or `heating_storage` time series, in [kWh]."""

        return self.energy_simulation.heating_demand[0:self.time_step + 1]

    @property
    def dhw_demand(self) -> np.ndarray:
        """Domestic hot water demand to be met by `dhw_device` and/or `dhw_storage` time series, in [kWh]."""

        return self.energy_simulation.dhw_demand[0:self.time_step + 1]

    @property
    def non_shiftable_load(self) -> np.ndarray:
        """Electricity load that must be met by the grid, or `PV` and/or `electrical_storage` if available time series, in [kWh]."""

        return self.energy_simulation.non_shiftable_load[0:self.time_step + 1]

    @property
    def cooling_device_cop(self) -> np.ndarray:
        """Heat pump `cooling_device` coefficient of performance time series."""

        return self.cooling_device.get_cop(self.weather.outdoor_dry_bulb_temperature, heating=False)[0:self.time_step + 1]

    @property
    def heating_device_cop(self) -> np.ndarray:
        """Heat pump `heating_device` coefficient of performance or electric heater `heating_device` static technical efficiency time series."""

        return self.heating_device.get_cop(self.weather.outdoor_dry_bulb_temperature, heating=True)[0:self.time_step + 1] \
            if isinstance(self.heating_device, HeatPump) else np.zeros(self.time_step + 1, dtype='float32')

    @property
    def dhw_device_cop(self) -> np.ndarray:
        """Heat pump `dhw_device` coefficient of performance or electric heater `dhw_device` static technical efficiency time series."""

        return self.dhw_device.get_cop(self.weather.outdoor_dry_bulb_temperature, heating=True)[0:self.time_step + 1] \
            if isinstance(self.dhw_device, HeatPump) else np.zeros(self.time_step + 1, dtype='float32')

    @property
    def solar_generation(self) -> np.ndarray:
        """`PV` solar generation (negative value) time series, in [kWh]."""

        return self.__solar_generation[:self.time_step + 1]

    @property
    def power_outage_signal(self) -> np.ndarray:
        """Power outage signal time series, in [Yes/No]."""

        return self.__power_outage_signal[:self.time_step + 1]

    @property
    def downward_electrical_flexibility(self) -> float:
        """Available distributed energy resource capacity to satisfy electric loads while considering power outage at current time step.
        
        It is the sum of solar generation and any discharge from electrical storage, less electricity consumption by cooling, heating, 
        dhw and non-shiftable load devices, electrical storage and already served
        controllable devices. When there is no power outage, the returned value
        is `np.inf`.
        """

        if not self.power_outage:
            return np.inf

        t = self.time_step
        cd = self.cooling_device
        hd = self.heating_device
        dd = self.dhw_device
        thermal_elec = cd.electricity_consumption_at(t)
        if hd is not cd:
            thermal_elec = thermal_elec + hd.electricity_consumption_at(t)
        if dd is not cd and dd is not hd:
            thermal_elec = thermal_elec + dd.electricity_consumption_at(t)
        capacity = abs(self.solar_generation[t]) - (
            thermal_elec
            + self.non_shiftable_load_device.electricity_consumption_at(t)
            + self.electrical_storage.electricity_consumption_at(t)
        )

        # Read live device values: building-level aggregates are only refreshed
        # after all actions. Each subsequent load must see the remaining supply.
        capacity -= sum(charger.electricity_consumption[self.time_step] for charger in self.electric_vehicle_chargers or [])

        for devices in (self.deferrable_appliances, self.escalators):
            capacity -= sum(device.electricity_consumption_at(self.time_step) for device in devices or [])

        return max(0.0, capacity)

    @property
    def power_outage(self) -> bool:
        """Whether there is power outage at current time step."""

        terminal_step = self.__dict__.get('_terminal_observation_time_step')
        return self._power_outage_at(self.time_step if terminal_step is None else terminal_step)

    def _power_outage_at(self, time_step: Optional[int] = None) -> bool:
        """Whether there is a power outage at ``time_step`` (defaults to ``self.time_step``)."""

        if not self.simulate_power_outage:
            return False
        signal = self.__power_outage_signal
        if signal is None or len(signal) == 0:
            return False
        idx = self.time_step if time_step is None else min(max(int(time_step), 0), len(signal) - 1)
        return bool(is_power_outage_value(signal[idx]))

    @property
    def stochastic_power_outage_model(self) -> PowerOutage:
        """Power outage model class used to generate stochastic power outage signals."""

        return self.__stochastic_power_outage_model

    @energy_simulation.setter
    def energy_simulation(self, energy_simulation: EnergySimulation):
        self.__energy_simulation = energy_simulation

    @weather.setter
    def weather(self, weather: Weather):
        self.__weather = weather

    @observation_metadata.setter
    def observation_metadata(self, observation_metadata: Mapping[str, bool]):
        self.__observation_metadata = {
            k: v for k, v in observation_metadata.items()
            if not str(k).endswith('_without_control')
        }

    @action_metadata.setter
    def action_metadata(self, action_metadata: Mapping[str, bool]):
        self.__action_metadata = dict(action_metadata)

    @carbon_intensity.setter
    def carbon_intensity(self, carbon_intensity: CarbonIntensity):
        if carbon_intensity is None:
            self.__carbon_intensity = CarbonIntensity(np.zeros(self.episode_tracker.simulation_time_steps, dtype='float32'))
        else:
            self.__carbon_intensity = carbon_intensity

    @pricing.setter
    def pricing(self, pricing: Pricing):
        if pricing is None:
            self.__pricing = Pricing(
                np.zeros(self.episode_tracker.simulation_time_steps, dtype='float32'),
                np.zeros(self.episode_tracker.simulation_time_steps, dtype='float32'),
                np.zeros(self.episode_tracker.simulation_time_steps, dtype='float32'),
                np.zeros(self.episode_tracker.simulation_time_steps, dtype='float32'),
            )
        else:
            self.__pricing = pricing

    @dhw_storage.setter
    def dhw_storage(self, dhw_storage: StorageTank):
        self.__dhw_storage = StorageTank(0.0, random_seed=PLACEHOLDER_DEVICE_RANDOM_SEED, random_stream_version=self.random_stream_version) if dhw_storage is None else dhw_storage

    @cooling_storage.setter
    def cooling_storage(self, cooling_storage: StorageTank):
        self.__cooling_storage = StorageTank(0.0, random_seed=PLACEHOLDER_DEVICE_RANDOM_SEED, random_stream_version=self.random_stream_version) if cooling_storage is None else cooling_storage

    @heating_storage.setter
    def heating_storage(self, heating_storage: StorageTank):
        self.__heating_storage = StorageTank(0.0, random_seed=PLACEHOLDER_DEVICE_RANDOM_SEED, random_stream_version=self.random_stream_version) if heating_storage is None else heating_storage

    @electrical_storage.setter
    def electrical_storage(self, electrical_storage: Battery):
        self.__electrical_storage = Battery(0.0, 0.0, random_seed=PLACEHOLDER_DEVICE_RANDOM_SEED, random_stream_version=self.random_stream_version) if electrical_storage is None else electrical_storage

    @dhw_device.setter
    def dhw_device(self, dhw_device: Union[HeatPump, ElectricHeater]):
        self.__dhw_device = ElectricHeater(0.0, random_seed=PLACEHOLDER_DEVICE_RANDOM_SEED, random_stream_version=self.random_stream_version) if dhw_device is None else dhw_device

    @cooling_device.setter
    def cooling_device(self, cooling_device: HeatPump):
        self.__cooling_device = HeatPump(0.0, random_seed=PLACEHOLDER_DEVICE_RANDOM_SEED, random_stream_version=self.random_stream_version) if cooling_device is None else cooling_device

    @heating_device.setter
    def heating_device(self, heating_device: Union[HeatPump, ElectricHeater]):
        self.__heating_device = HeatPump(0.0, random_seed=PLACEHOLDER_DEVICE_RANDOM_SEED, random_stream_version=self.random_stream_version) if heating_device is None else heating_device

    @pv.setter
    def pv(self, pv: PV):
        self.__pv = PV(0.0, random_seed=PLACEHOLDER_DEVICE_RANDOM_SEED, random_stream_version=self.random_stream_version) if pv is None else pv

    @electric_vehicle_chargers.setter
    def electric_vehicle_chargers(self, electric_vehicle_chargers: List[Charger]):
        self.__electric_vehicle_chargers = electric_vehicle_chargers if electric_vehicle_chargers is not None else []
        if self.__electric_vehicle_chargers:
            self._had_electric_vehicle_chargers = True
        self._update_charger_lookup()

    @deferrable_appliances.setter
    def deferrable_appliances(self, deferrable_appliances: List[DeferrableAppliance]):
        self.__deferrable_appliances = deferrable_appliances if deferrable_appliances is not None else []

    @escalators.setter
    def escalators(self, escalators: List[Escalator]):
        self.__escalators = escalators if escalators is not None else []

    @washing_machines.setter
    def washing_machines(self, washing_machines: List[WashingMachine]):
        self.deferrable_appliances = washing_machines

    def _update_charger_lookup(self):
        chargers = self.__electric_vehicle_chargers if hasattr(self, '_Building__electric_vehicle_chargers') else []
        self._charger_lookup = {charger.charger_id: charger for charger in chargers} if chargers else {}
        if hasattr(self, '_include_phase_encoding'):
            self._update_phase_encoding_observations()

    def _validate_available_grid_power(self):
        availability = getattr(self, '_available_grid_power', None)

        if availability is None:
            return

        if self._electrical_service_limits['total']['import_kw'] is None and availability.has_missing_values():
            raise ValueError(
                f"Building '{self.name}': the available grid power series '{availability.source}' "
                f"(column '{availability.column}') has missing values and "
                'electrical_service.limits.total.import_kw is not set, so those time steps have no import limit. '
                'Fill the gaps or set the static import_kw connection capacity that applies when no value is given.'
            )

    @staticmethod
    def _parse_non_negative_limit(value: Any, path: str) -> Optional[float]:
        if value is None:
            return None

        # `float()` would read `true` as a limit of 1 kW and `false` as one of 0 kW.
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{path} must be a finite non-negative number or null, got {value!r}.')

        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{path} must be a finite non-negative number or null, got {value!r}.') from exc

        if np.isnan(parsed):
            raise ValueError(f'{path} cannot be NaN.')

        if np.isposinf(parsed):
            return None

        if np.isneginf(parsed) or parsed < 0.0:
            raise ValueError(f'{path} must be >= 0.0 when provided.')

        return parsed

    @staticmethod
    def _parse_limit_mapping(value: Any, path: str, known: Optional[Tuple[str, ...]] = None) -> Mapping[str, Any]:
        """Return the mapping of limits at `path`, empty for None. `known` lists the keys that it may have."""

        if value is None:
            return {}

        if not isinstance(value, Mapping):
            raise ValueError(f'{path} must be a mapping, got {value!r}.')

        # A misspelt key would otherwise leave the connection without that limit.
        unknown = [] if known is None else sorted(str(key) for key in value if key not in known)

        if unknown:
            raise ValueError(f"{path} has unknown keys {unknown}; use {' and '.join(known)}.")

        return value

    @staticmethod
    def _normalize_phase_label(value: Any) -> Optional[str]:
        if value is None:
            return None

        text = str(value).strip()
        if text == '':
            return None

        lowered = text.lower()
        mapping = {
            'l1': 'L1',
            'l2': 'L2',
            'l3': 'L3',
            'phase_1': 'L1',
            'phase_2': 'L2',
            'phase_3': 'L3',
            'all_phases': 'all_phases',
            'all-phases': 'all_phases',
            'three_phase': 'all_phases',
            'three-phase': 'all_phases',
        }

        return mapping.get(lowered, text)

    def _resolve_phase_connection(self, phase_connection: Any, owner: str) -> str:
        mode = getattr(self, '_electrical_service_mode', 'single_phase')
        normalized = self._normalize_phase_label(phase_connection)

        if normalized is None:
            return 'L1' if mode == 'single_phase' else 'all_phases'

        if mode == 'single_phase':
            if normalized != 'L1':
                raise ValueError(f'{owner} phase_connection={normalized} is invalid for single_phase service. Use L1.')
            return normalized

        if normalized not in {'L1', 'L2', 'L3', 'all_phases'}:
            raise ValueError(f'{owner} phase_connection={normalized} is invalid. Use one of L1/L2/L3/all_phases.')

        return normalized

    def _initialize_charging_constraints(
        self,
        config: Mapping[str, Any],
        electrical_service: Mapping[str, Any] = None,
        electrical_storage_phase_connection: str = None,
    ):
        self._charging_constraints_config = config or {}
        self._electrical_service_config = electrical_service or {}
        self._electrical_service_enabled = bool(self._electrical_service_config)
        self._electrical_service_mode = 'single_phase'
        self._electrical_service_default_split = 'balanced'
        self._electrical_service_limits = {
            'total': {'import_kw': None, 'export_kw': None},
            'per_phase': {},
        }
        self._electrical_storage_phase_connection = 'L1'

        observations_config = {}
        expose_flag = None

        if self._electrical_service_enabled:
            observations_config = self._electrical_service_config.get('observations', {}) or {}
            expose_flag = self._electrical_service_config.get('expose_observations')
        else:
            observations_config = self._charging_constraints_config.get('observations', {}) or {}
            expose_flag = self._charging_constraints_config.get('expose_observations')

        self._charging_constraints_enabled = bool(self._charging_constraints_config) or self._electrical_service_enabled

        if 'headroom' in observations_config:
            self._expose_charging_constraints = parse_bool(
                observations_config.get('headroom', False),
                default=False,
                path='charging_constraints.observations.headroom',
            )
        elif expose_flag is not None:
            self._expose_charging_constraints = parse_bool(
                expose_flag,
                default=False,
                path='charging_constraints.expose_observations',
            )
        else:
            self._expose_charging_constraints = True

        self._expose_charging_export_headroom = parse_bool(
            observations_config.get('headroom_export', self._electrical_service_enabled),
            default=self._electrical_service_enabled,
            path='charging_constraints.observations.headroom_export',
        )
        self._expose_charging_violation = parse_bool(
            observations_config.get('violation', True),
            default=True,
            path='charging_constraints.observations.violation',
        )
        self._include_phase_encoding = parse_bool(
            observations_config.get('phase_encoding', False),
            default=False,
            path='charging_constraints.observations.phase_encoding',
        )
        self._expose_available_grid_power = getattr(self, '_available_grid_power', None) is not None and parse_bool(
            observations_config.get(grid_availability.OBSERVATION_NAME, True),
            default=True,
            path=f'electrical_service.observations.{grid_availability.OBSERVATION_NAME}',
        )
        self._building_charger_limit_kw = None
        self._phase_limits = []
        self._charger_phase_map: Mapping[str, str] = {}
        self._charging_constraints_state = None
        self._charging_constraint_penalty_kwh = 0.0
        self._charging_constraint_last_penalty_kwh = 0.0
        self._charging_constraint_violation_history = np.zeros(1, dtype='float32')
        self._charging_total_power_history_kw = np.zeros(1, dtype='float32')
        self._charging_phase_power_history_kw: Mapping[str, np.ndarray] = {}
        self._phase_encoding_observations: Mapping[str, float] = {}
        self._phase_encoding_phase_names: List[str] = []

        if not self._charging_constraints_enabled:
            self._charging_constraints_state = None
            return

        if self._electrical_service_enabled:
            mode = str(self._electrical_service_config.get('mode', 'single_phase')).strip().lower()
            if mode not in {'single_phase', 'three_phase'}:
                raise ValueError("electrical_service.mode must be one of {'single_phase', 'three_phase'}.")
            self._electrical_service_mode = mode

            split = str(self._electrical_service_config.get('default_split', 'balanced')).strip().lower()
            if split not in {'balanced', 'l1', 'l2', 'l3'}:
                raise ValueError("electrical_service.default_split must be one of {'balanced', 'L1', 'L2', 'L3'}.")
            if mode == 'single_phase' and split not in {'balanced', 'l1'}:
                raise ValueError("single_phase electrical service only accepts default_split as 'balanced' or 'L1'.")
            self._electrical_service_default_split = split

            limits_path = f'buildings.{self.name}.electrical_service.limits'
            limit_names = ('import_kw', 'export_kw')
            limits = self._parse_limit_mapping(
                self._electrical_service_config.get('limits'), limits_path, ('total', 'per_phase'),
            )
            total_limits = self._parse_limit_mapping(limits.get('total'), f'{limits_path}.total', limit_names)
            self._electrical_service_limits['total']['import_kw'] = self._parse_non_negative_limit(
                total_limits.get('import_kw'), f'{limits_path}.total.import_kw'
            )
            self._electrical_service_limits['total']['export_kw'] = self._parse_non_negative_limit(
                total_limits.get('export_kw'), f'{limits_path}.total.export_kw'
            )
            self._validate_available_grid_power()

            per_phase_limits = self._parse_limit_mapping(limits.get('per_phase'), f'{limits_path}.per_phase')
            phase_names = ['L1'] if mode == 'single_phase' else ['L1', 'L2', 'L3']

            unknown = [name for name in per_phase_limits if self._normalize_phase_label(name) not in phase_names]

            if unknown:
                raise ValueError(
                    f"{limits_path}.per_phase has unknown keys {unknown}; {mode} accepts {'/'.join(phase_names)}."
                )

            normalized_phase_limits: Dict[str, Mapping[str, Optional[float]]] = {}
            for phase_name, values in per_phase_limits.items():
                phase_path = f'{limits_path}.per_phase.{phase_name}'
                normalized_name = self._normalize_phase_label(phase_name)

                if normalized_name in normalized_phase_limits:
                    raise ValueError(f'{phase_path} is a second entry for phase {normalized_name}; use one entry.')

                values = self._parse_limit_mapping(values, phase_path, limit_names)
                normalized_phase_limits[normalized_name] = {
                    name: self._parse_non_negative_limit(values.get(name), f'{phase_path}.{name}')
                    for name in limit_names
                }

            for phase_name in phase_names:
                phase_limits = normalized_phase_limits.get(phase_name, {})
                import_limit, export_limit = phase_limits.get('import_kw'), phase_limits.get('export_kw')
                self._electrical_service_limits['per_phase'][phase_name] = {
                    'import_kw': import_limit,
                    'export_kw': export_limit,
                }
                self._phase_limits.append(
                    {
                        'name': phase_name,
                        'limit_kw': import_limit,
                        'import_kw': import_limit,
                        'export_kw': export_limit,
                        'chargers': [],
                    }
                )

            self._building_charger_limit_kw = self._electrical_service_limits['total']['import_kw']

            for charger in self.electric_vehicle_chargers or []:
                charger_connection = self._resolve_phase_connection(
                    getattr(charger, 'phase_connection', None),
                    f'charger:{charger.charger_id}',
                )
                self._charger_phase_map[charger.charger_id] = charger_connection
                if charger_connection in {'L1', 'L2', 'L3'}:
                    for phase in self._phase_limits:
                        if phase['name'] == charger_connection:
                            phase['chargers'].append(charger.charger_id)
                            break

            self._electrical_storage_phase_connection = self._resolve_phase_connection(
                electrical_storage_phase_connection,
                'electrical_storage',
            )

        else:
            self._building_charger_limit_kw = self._parse_non_negative_limit(
                self._charging_constraints_config.get('building_limit_kw'),
                'charging_constraints.building_limit_kw',
            )
            phases = self._charging_constraints_config.get('phases', []) or []

            for idx, phase in enumerate(phases):
                name = phase.get('name')
                if not name:
                    name = f"phase_{len(self._phase_limits) + 1}"
                limit = self._parse_non_negative_limit(
                    phase.get('limit_kw'),
                    f'charging_constraints.phases[{idx}].limit_kw',
                )
                chargers = phase.get('chargers', []) or []
                self._phase_limits.append({'name': name, 'limit_kw': limit, 'import_kw': limit, 'export_kw': None, 'chargers': chargers})
                for charger_id in chargers:
                    self._charger_phase_map[charger_id] = name

        if self._include_phase_encoding and not self._phase_limits:
            self._include_phase_encoding = False

        self._update_phase_encoding_observations()

        inactive_obs = (
            set(getattr(self, 'inactive_observations', None) or ())
            | set(getattr(self, '_declared_inactive_observations', None) or ())
        )

        if self._expose_charging_constraints:
            observation_keys = []
            if self._building_charger_limit_kw is not None or getattr(self, '_available_grid_power', None) is not None:
                observation_keys.append('charging_building_headroom_kw')
            for phase in self._phase_limits:
                if phase.get('import_kw') is not None:
                    observation_keys.append(f"charging_phase_{phase['name']}_headroom_kw")

            if self._electrical_service_enabled and self._expose_charging_export_headroom:
                if self._electrical_service_limits['total'].get('export_kw') is not None:
                    observation_keys.append('charging_building_export_headroom_kw')
                for phase in self._phase_limits:
                    if phase.get('export_kw') is not None:
                        observation_keys.append(f"charging_phase_{phase['name']}_export_headroom_kw")

            for key in observation_keys:
                if key in inactive_obs:
                    self.observation_metadata[key] = False
                elif key not in self.observation_metadata:
                    self.observation_metadata[key] = True

            self.observation_space = self.estimate_observation_space(include_all=False, normalize=False)

        if self._expose_available_grid_power and hasattr(self, 'observation_metadata'):
            if grid_availability.OBSERVATION_NAME in inactive_obs:
                self.observation_metadata[grid_availability.OBSERVATION_NAME] = False
            elif grid_availability.OBSERVATION_NAME not in self.observation_metadata:
                self.observation_metadata[grid_availability.OBSERVATION_NAME] = True

        violation_key = 'charging_constraint_violation_kwh'
        if hasattr(self, 'observation_metadata'):
            if violation_key in inactive_obs or not self._expose_charging_violation:
                self.observation_metadata[violation_key] = False
            elif violation_key not in self.observation_metadata:
                self.observation_metadata[violation_key] = self._expose_charging_violation

        if self._include_phase_encoding:
            for key in self._phase_encoding_observations.keys():
                if key in inactive_obs:
                    self.observation_metadata[key] = False
                elif key not in self.observation_metadata:
                    self.observation_metadata[key] = True

        self._set_default_charging_headroom()
        self._reset_charging_constraint_histories()

        if hasattr(self, 'observation_metadata'):
            self.observation_space = self.estimate_observation_space(include_all=False, normalize=False)

    def _reset_charging_constraint_histories(self):
        steps = 1

        if getattr(self, 'episode_tracker', None) is not None:
            try:
                steps = int(self.episode_tracker.episode_time_steps)
            except Exception:
                steps = 1

        if steps <= 0:
            try:
                steps = int(len(self.energy_simulation.month))
            except Exception:
                steps = 1

        # The violation observation reads the last penalty; it must not leak into the next episode.
        self._charging_constraint_penalty_kwh = 0.0
        self._charging_constraint_last_penalty_kwh = 0.0
        self._charging_constraint_violation_history = np.zeros(steps, dtype='float32')
        self._charging_total_power_history_kw = np.zeros(steps, dtype='float32')
        self._charging_phase_power_history_kw = {
            phase.get('name'): np.zeros(steps, dtype='float32')
            for phase in self._phase_limits
            if phase.get('name') is not None
        }

    def _record_charging_constraint_state(
        self,
        violation_kwh: float,
        total_power_kw: float,
        phase_power_kw: Optional[Mapping[str, float]] = None,
    ):
        t = int(self.time_step)
        if t < 0:
            return

        if t >= len(self._charging_constraint_violation_history):
            return

        self._charging_constraint_violation_history[t] = float(violation_kwh)
        self._charging_total_power_history_kw[t] = float(total_power_kw)
        phase_power_kw = phase_power_kw or {}

        for phase_name, history in self._charging_phase_power_history_kw.items():
            history[t] = float(phase_power_kw.get(phase_name, 0.0))

    def _update_phase_encoding_observations(self):
        previous_keys = list(getattr(self, '_phase_encoding_observation_keys', []))
        self._phase_encoding_observation_keys = []

        if not getattr(self, '_include_phase_encoding', False):
            self._phase_encoding_observations = {}
            self._phase_encoding_phase_names = []
            self._phase_encoding_observation_keys = previous_keys
            if hasattr(self, 'observation_metadata'):
                for key in previous_keys:
                    if key in self.observation_metadata:
                        self.observation_metadata[key] = False
            if hasattr(self, 'observation_metadata'):
                self.observation_space = self.estimate_observation_space(include_all=False, normalize=False)
            return

        if not getattr(self, '_charger_lookup', None):
            self._phase_encoding_observations = {}
            return

        chargers = list(self._charger_lookup.keys())
        if not chargers:
            self._phase_encoding_observations = {}
            return

        phase_names = sorted(
            {
                phase.get('name')
                for phase in self._phase_limits
                if phase.get('name')
            }
            | {
                value
                for value in self._charger_phase_map.values()
                if value is not None
            }
        )
        has_unassigned = any(charger_id not in self._charger_phase_map for charger_id in chargers)
        if has_unassigned:
            phase_names = phase_names + ['unassigned']

        observations = {}
        for charger_id in chargers:
            assigned_phase = self._charger_phase_map.get(charger_id, 'unassigned' if has_unassigned else None)
            for phase_name in phase_names:
                key = f'charging_phase_one_hot_{charger_id}_{phase_name}'
                observations[key] = 1.0 if assigned_phase == phase_name else 0.0

        self._phase_encoding_observations = observations
        self._phase_encoding_phase_names = phase_names
        self._phase_encoding_observation_keys = list(observations.keys())

        if hasattr(self, 'observation_metadata'):
            for key in observations:
                self.observation_metadata[key] = True

        if hasattr(self, 'observation_metadata'):
            self.observation_space = self.estimate_observation_space(include_all=False, normalize=False)

    def _set_default_charging_headroom(self):
        if not self._charging_constraints_enabled or not getattr(self, '_expose_charging_constraints', False):
            self._charging_constraints_state = None
            return

        # At reset / t = 0 no prior interval has executed, so initialize headroom from declared
        # electrical limits without peeking at step 0 load or PV (#523).
        base_total_kw = 0.0
        base_phase_kw = {phase['name']: 0.0 for phase in self._phase_limits}

        building_headroom = None if self._building_charger_limit_kw is None else float(self._building_charger_limit_kw)
        if getattr(self, '_available_grid_power', None) is not None:
            import_limit = grid_availability.import_limit_kw(self, self.time_step)
            building_headroom = None if np.isnan(import_limit) else float(import_limit)
        building_export_headroom = None
        if getattr(self, '_electrical_service_enabled', False):
            export_limit = self._electrical_service_limits.get('total', {}).get('export_kw')
            building_export_headroom = None if export_limit is None else float(export_limit)

        phase_headroom = {
            phase['name']: None if phase.get('import_kw') is None else float(phase.get('import_kw'))
            for phase in self._phase_limits
        }
        phase_export_headroom = {
            phase['name']: None if phase.get('export_kw') is None else float(phase.get('export_kw'))
            for phase in self._phase_limits
        }
        self._charging_constraints_state = {
            'building_headroom_kw': building_headroom,
            'building_export_headroom_kw': building_export_headroom,
            'phase_headroom_kw': phase_headroom,
            'phase_export_headroom_kw': phase_export_headroom,
            'total_power_kw': base_total_kw,
            'phase_power_kw': base_phase_kw,
        }

    def _apply_charging_constraints_to_actions(
        self,
        actions: Optional[Mapping[str, float]],
        electrical_storage_action: Optional[float] = None,
    ) -> Tuple[Optional[Mapping[str, float]], Optional[float]]:
        """Compatibility wrapper for charging-constraints action limiter service."""

        return self._ops_service.apply_charging_constraints_to_actions(actions, electrical_storage_action)

    def consume_charging_constraint_penalty(self) -> float:
        penalty = self._charging_constraint_penalty_kwh
        self._charging_constraint_penalty_kwh = 0.0
        return penalty

    @observation_space.setter
    def observation_space(self, observation_space: spaces.Box):
        self.__observation_space = observation_space
        limits = self.estimate_observation_space_limits(include_all=True, periodic_normalization=False)
        self.non_periodic_normalized_observation_space_limits = limits

        if type(self).estimate_observation_space_limits is Building.estimate_observation_space_limits:
            # The two sets of limits differ in the cyclic observations only, so the series are read once for both.
            periodic_limits = self._periodic_observation_space_limits(*limits)
        else:
            # A subclass may set its own limits for the encoded observations.
            periodic_limits = self.estimate_observation_space_limits(include_all=True, periodic_normalization=True)

        self.periodic_normalized_observation_space_limits = periodic_limits

    @action_space.setter
    def action_space(self, action_space: spaces.Box):
        self.__action_space = action_space

    @name.setter
    def name(self, name: str):
        self.__name = self.uid if name is None else name

    @observation_space_limit_delta.setter
    def observation_space_limit_delta(self, observation_space_limit_delta: float):
        self.__observation_space_limit_delta = 0.0 if observation_space_limit_delta is None else observation_space_limit_delta

        if hasattr(self, 'observation_space') and self.observation_space is not None:
            self.observation_space = self.estimate_observation_space(include_all=False, normalize=False)

        else:
            pass

    @maximum_temperature_delta.setter
    def maximum_temperature_delta(self, maximum_temperature_delta: float):
        self.__maximum_temperature_delta = 20.0 if maximum_temperature_delta is None else maximum_temperature_delta

        if hasattr(self, 'observation_space') and self.observation_space is not None:
            self.observation_space = self.estimate_observation_space(include_all=False, normalize=False)

        else:
            pass

    @demand_observation_limit_factor.setter
    def demand_observation_limit_factor(self, demand_observation_limit_factor: float):
        self.__demand_observation_limit_factor = 2.0 if demand_observation_limit_factor is None else demand_observation_limit_factor

        if hasattr(self, 'observation_space') and self.observation_space is not None:
            self.observation_space = self.estimate_observation_space(include_all=False, normalize=False)

        else:
            pass

    @stochastic_power_outage_model.setter
    def stochastic_power_outage_model(self, stochastic_power_outage_model: PowerOutage):
        self.__stochastic_power_outage_model = PowerOutage() if stochastic_power_outage_model is None else stochastic_power_outage_model

    @simulate_power_outage.setter
    def simulate_power_outage(self, simulate_power_outage: bool):
        self.__simulate_power_outage = False if simulate_power_outage is None else simulate_power_outage

    @stochastic_power_outage.setter
    def stochastic_power_outage(self, stochastic_power_outage: bool):
        self.__stochastic_power_outage = False if stochastic_power_outage is None else stochastic_power_outage

    @outage_vehicle_to_building.setter
    def outage_vehicle_to_building(self, outage_vehicle_to_building: bool):
        self.__outage_vehicle_to_building = bool(outage_vehicle_to_building)

    @Environment.random_seed.setter
    def random_seed(self, seed: int):
        Environment.random_seed.fset(self, seed)
        self.cooling_device.random_seed = self.random_seed
        self.heating_device.random_seed = self.random_seed
        self.dhw_device.random_seed = self.random_seed
        self.cooling_storage.random_seed = self.random_seed
        self.heating_storage.random_seed = self.random_seed
        self.dhw_storage.random_seed = self.random_seed
        self.electrical_storage.random_seed = self.random_seed
        self.non_shiftable_load_device.random_seed = self.random_seed
        self.pv.random_seed = self.random_seed
        for charger in getattr(self, '_Building__electric_vehicle_chargers', None) or ():
            charger.random_seed = self.random_seed
        for appliance in getattr(self, '_Building__deferrable_appliances', None) or ():
            appliance.random_seed = self.random_seed
        for escalator in getattr(self, '_Building__escalators', None) or ():
            escalator.random_seed = self.random_seed

    @Environment.episode_tracker.setter
    def episode_tracker(self, episode_tracker: EpisodeTracker):
        Environment.episode_tracker.fset(self, episode_tracker)
        for dev in {
            id(d): d
            for d in (self.cooling_device, self.heating_device, self.dhw_device)
            if d is not None
        }.values():
            dev.episode_tracker = self.episode_tracker
        self.cooling_storage.episode_tracker = self.episode_tracker
        self.heating_storage.episode_tracker = self.episode_tracker
        self.dhw_storage.episode_tracker = self.episode_tracker
        self.electrical_storage.episode_tracker = self.episode_tracker
        self.non_shiftable_load_device.episode_tracker = self.episode_tracker
        self.pv.episode_tracker = self.episode_tracker
        for devices in (
            getattr(self, '_Building__electric_vehicle_chargers', None),
            getattr(self, '_Building__deferrable_appliances', None),
            getattr(self, '_Building__escalators', None),
        ):
            for device in devices or ():
                device.episode_tracker = self.episode_tracker

    @Environment.time_step_ratio.setter
    def time_step_ratio(self, time_step_ratio: int):
        Environment.time_step_ratio.fset(self, time_step_ratio)
        self.cooling_device.time_step_ratio = self.time_step_ratio
        self.heating_device.time_step_ratio = self.time_step_ratio
        self.dhw_device.time_step_ratio = self.time_step_ratio
        self.cooling_storage.time_step_ratio = self.time_step_ratio
        self.heating_storage.time_step_ratio = self.time_step_ratio
        self.dhw_storage.time_step_ratio = self.time_step_ratio
        self.electrical_storage.time_step_ratio = self.time_step_ratio
        self.non_shiftable_load_device.time_step_ratio = self.time_step_ratio
        self.pv.time_step_ratio = self.time_step_ratio
        for devices in (
            getattr(self, '_Building__electric_vehicle_chargers', None),
            getattr(self, '_Building__deferrable_appliances', None),
            getattr(self, '_Building__escalators', None),
        ):
            for device in devices or ():
                device.time_step_ratio = self.time_step_ratio

    def get_metadata(self) -> Mapping[str, Any]:
        n_years = max(1, (self.episode_tracker.episode_time_steps * self.seconds_per_time_step) / (8760 * 3600))
        return {
            **super().get_metadata(),
            'name': self.name,
            'observation_metadata': self.observation_metadata,
            'action_metadata': self.action_metadata,
            'maximum_temperature_delta': self.maximum_temperature_delta,
            'cooling_device': self.cooling_device.get_metadata(),
            'heating_device': self.heating_device.get_metadata(),
            'dhw_device': self.dhw_device.get_metadata(),
            'non_shiftable_load_device': self.non_shiftable_load_device.get_metadata(),
            'cooling_storage': self.cooling_storage.get_metadata(),
            'heating_storage': self.heating_storage.get_metadata(),
            'dhw_storage': self.dhw_storage.get_metadata(),
            'electrical_storage': self.electrical_storage.get_metadata(),
            'pv': self.pv.get_metadata(),
            'annual_cooling_demand_estimate': as_float(self.energy_simulation.cooling_demand.sum()) / n_years,
            'annual_heating_demand_estimate': as_float(self.energy_simulation.heating_demand.sum()) / n_years,
            'annual_dhw_demand_estimate': as_float(self.energy_simulation.dhw_demand.sum()) / n_years,
            'annual_non_shiftable_load_estimate': as_float(self.energy_simulation.non_shiftable_load.sum()) / n_years,
            'annual_solar_generation_estimate': as_float(self._pv_generation_to_control_step(
                self.energy_simulation.solar_generation
            ).sum()) / n_years,
            'charging_constraints': self._charging_constraints_config,
            'electrical_service': self._electrical_service_config,
            'electrical_storage_phase_connection': self._electrical_storage_phase_connection,
            'charger_phase_map': self._charger_phase_map,
        }

    def observations(
        self,
        include_all: bool = None,
        normalize: bool = None,
        periodic_normalization: bool = None,
        check_limits: bool = None,
        observation_names: Iterable[str] = None,
    ) -> Mapping[str, float]:
        r"""Observations at current time step."""

        return self._ops_service.observations(
            include_all=include_all,
            normalize=normalize,
            periodic_normalization=periodic_normalization,
            check_limits=check_limits,
            observation_names=observation_names,
        )

    def transform_observations(
        self, observations: Mapping[str, float], normalize: bool = False, periodic_normalization: bool = False,
    ) -> Mapping[str, float]:
        r"""Encode periodic and min-max normalize raw observation values, e.g. ones altered by sensor faults."""

        return self._ops_service.transform_observations(
            observations, normalize=normalize, periodic_normalization=periodic_normalization,
        )

    def update_ev_charger_observations(self, observations, valid_observations, ev_chargers, include_all: bool = False):
        """Compatibility wrapper for EV charger observation service."""

        return self._ops_service.update_ev_charger_observations(
            observations,
            valid_observations,
            ev_chargers,
            include_all=include_all,
        )

    def update_deferrable_appliance_observations(self, observations, valid_observations, deferrable_appliances):
        """Compatibility wrapper for deferrable-appliance observation service."""

        return self._ops_service.update_deferrable_appliance_observations(
            observations,
            valid_observations,
            deferrable_appliances,
        )

    def update_washing_machine_observations(self, observations, valid_observations, washing_machines):
        """Backward-compatible wrapper for old washing-machine integrations."""

        return self.update_deferrable_appliance_observations(observations, valid_observations, washing_machines)

    def update_escalator_observations(self, observations, valid_observations, escalators):
        """Compatibility wrapper for escalator observation service."""

        return self._ops_service.update_escalator_observations(
            observations,
            valid_observations,
            escalators,
        )

    def _get_observations_data(self, include_all: bool = False) -> Mapping[str, Union[float, int]]:
        """Compatibility wrapper for base observation data service."""

        return self._ops_service.get_observations_data(include_all=include_all)

    _OBSERVATION_SOURCE_CACHES = (
        '_energy_simulation_observation_sources', '_weather_observation_sources', '_pricing_observation_sources',
        '_carbon_observation_sources', '_additional_observation_sources',
        '_decision_observation_sources', '_realized_observation_sources',
    )

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        # The observation-source caches hold views of the time series arrays. Copied (deepcopy or pickle), they
        # become arrays of their own, frozen at copy time, while the copy keeps writing its series (the LSTM
        # indoor temperature, for example). The copy rebuilds them from its own series before it next reads them.
        if any(state.get(name) for name in self._OBSERVATION_SOURCE_CACHES):
            for name in self._OBSERVATION_SOURCE_CACHES:
                state[name] = []
            state['_observation_source_cache_stale'] = True
        return state

    def _refresh_observation_source_cache(self):
        """Cache episode-sliced observation sources to avoid per-step dynamic lookups."""

        def _collect(source) -> List[Tuple[str, np.ndarray]]:
            collected: List[Tuple[str, np.ndarray]] = []
            for key, value in vars(source).items():
                # Keys without a leading underscore are the windowed views of `_<name>`.
                if not key.startswith('_') or not isinstance(value, np.ndarray):
                    continue
                observation_name = key.lstrip('_')
                if observation_name.endswith('_without_control'):
                    continue
                try:
                    series = source.__getattr__(observation_name)
                except AttributeError:
                    continue
                collected.append((observation_name, series))

            return collected

        self._energy_simulation_observation_sources = _collect(self.energy_simulation)
        self._weather_observation_sources = _collect(self.weather)
        self._pricing_observation_sources = _collect(self.pricing)
        self._carbon_observation_sources = _collect(self.carbon_intensity)
        self._additional_observation_sources = [
            (name, series)
            for source in self._additional_observation_data_sources()
            for name, series in _collect(source)
            if name in self.observation_metadata
        ]
        decision_sources: List[Tuple[str, np.ndarray]] = []
        realized_sources: List[Tuple[str, np.ndarray]] = []
        for name, series in self._energy_simulation_observation_sources:
            if name in _REALIZED_ENERGY_SIMULATION_OBSERVATIONS:
                realized_sources.append((name, series))
            else:
                decision_sources.append((name, series))
        for name, series in self._weather_observation_sources:
            if name in _REALIZED_WEATHER_OBSERVATIONS:
                realized_sources.append((name, series))
            else:
                decision_sources.append((name, series))
        decision_sources.extend(self._pricing_observation_sources)
        realized_sources.extend(self._carbon_observation_sources)
        for name, series in self._additional_observation_sources:
            if name in _REALIZED_ADDITIONAL_OBSERVATIONS:
                realized_sources.append((name, series))
            else:
                decision_sources.append((name, series))
        self._decision_observation_sources = tuple(decision_sources)
        self._realized_observation_sources = tuple(realized_sources)
        self._observation_source_cache_stale = False

    def _additional_observation_data_sources(self) -> List[Any]:
        """Time series data objects, beyond the building's own, whose declared observations subclasses expose."""

        return []
    
    @staticmethod
    def get_periodic_observation_metadata() -> Mapping[str, int]:
        r"""Get periodic observation names and their minimum and maximum values for periodic/cyclic normalization.

        Returns
        -------
        periodic_observation_metadata: Mapping[str, int]
            Observation low and high limits.
        """

        return {
            'hour': range(1, 25),
            'day_type': range(1, 8),
            'month': range(1, 13),
            'minutes': range(0, 60),
            'seconds': range(0, 60),
        }

    @staticmethod
    def periodic_cycle_length(values: Iterable[int]) -> int:
        r"""Cycle length used to encode a periodic observation as sine/cosine.

        One-based cycles (hour 1-24, month 1-12) wrap their last value onto zero, so the cycle is the maximum.
        Zero-based cycles (minutes/seconds 0-59) need one more step, otherwise the last value would encode
        identically to the first.
        """

        values = list(values)
        return max(values) + (1 if min(values) == 0 else 0)

    @staticmethod
    def periodic_observation_value(key: str, value: float) -> float:
        r"""Normalize raw periodic observation value before cyclic encoding.

        Holiday ``day_type == 8`` maps to Sunday (``7.0``) so it is encoded as a non-working day
        rather than wrapping modulo 7 onto Monday (``1``).
        """

        scalar = float(value)
        if key == 'day_type' and np.isfinite(scalar) and int(round(scalar)) == 8:
            return 7.0
        return scalar

    def apply_actions(self,
        cooling_or_heating_device_action: float = None,
        cooling_device_action: float = None, heating_device_action: float = None,
        cooling_storage_action: float = None, heating_storage_action: float = None,
        dhw_storage_action: float = None, electrical_storage_action: float = None,
        deferrable_appliance_actions: dict = None, washing_machine_actions: dict = None,
        escalator_actions: dict = None,
        electric_vehicle_storage_actions: dict = None,
        market_bid_actions: dict = None,
    ):
        r"""Update cooling and heating demand for next timestep and charge/discharge storage devices."""

        return self._ops_service.apply_actions(
            cooling_or_heating_device_action=cooling_or_heating_device_action,
            cooling_device_action=cooling_device_action,
            heating_device_action=heating_device_action,
            cooling_storage_action=cooling_storage_action,
            heating_storage_action=heating_storage_action,
            dhw_storage_action=dhw_storage_action,
            electrical_storage_action=electrical_storage_action,
            deferrable_appliance_actions=deferrable_appliance_actions if deferrable_appliance_actions is not None else washing_machine_actions,
            escalator_actions=escalator_actions,
            electric_vehicle_storage_actions=electric_vehicle_storage_actions,
        )

    def clear_step_electric_loads_for_action(self):
        """Clear reset-populated electric loads before applying control at the current step."""

        for device in (
            self.cooling_device,
            self.heating_device,
            self.dhw_device,
            self.non_shiftable_load_device,
        ):
            device.set_electricity_consumption(0.0, time_step=self.time_step)

    def update_cooling_demand(self, action: float):
        """Update space cooling demand for current time step."""

        raise NotImplementedError

    def _max_outage_electric_power_kw(self) -> float:
        """Electric power in [kW] that local supply can still deliver to a device; `np.inf` without an outage.

        `downward_electrical_flexibility` is control-step energy in [kWh]; device limits take power.
        """

        flex = self.downward_electrical_flexibility
        seconds = self.seconds_per_time_step
        if flex == math.inf and math.isfinite(seconds):
            return math.inf
        return energy_kwh_to_power_kw(flex, seconds)

    def _device_power_to_dataset_energy(self, power_kw: float) -> float:
        """Convert a device power limit in [kW] to energy per dataset step in [kWh], the unit of the demand series."""

        seconds = float(self.seconds_per_time_step)
        hours = (0.0 if seconds < 0.0 else seconds) / 3600.0
        energy = (power_kw if type(power_kw) is float else float(power_kw)) * hours
        ratio = self.time_step_ratio
        if ratio is None or ratio == 1.0 or ratio == 0:
            return energy
        return energy / float(ratio)

    def update_energy_from_cooling_device(self):
        r"""Update cooling device electricity consumption and energy tranfer for current time step's cooling demand."""

        t = self.time_step
        cls = type(self)
        b_dict = self.__dict__ if cls is Building else getattr(self, '__dict__', None)
        std_cls = b_dict is not None and _is_standard_building_cls(cls)
        if (
            std_cls
            and type(t) is int
            and t >= 0
            and cls.cooling_demand is _BASE_COOLING_DEMAND
            and cls.energy_simulation is _BASE_ENERGY_SIMULATION
            and 'cooling_demand' not in b_dict
            and 'energy_simulation' not in b_dict
        ):
            demand = float(self.energy_simulation.cooling_demand[t])
        else:
            demand = float(self.cooling_demand[t])
        temperature = self.weather.outdoor_dry_bulb_temperature[t]
        storage = self.cooling_storage
        # Storage balances are control-step kWh; demand and device output are dataset-resolution kWh.
        if std_cls and cls._energy_from_storage is _BASE_ENERGY_FROM_STORAGE and '_energy_from_storage' not in b_dict:
            storage_discharge = self._energy_from_storage_at(storage, t)
        else:
            storage_discharge = float(self._energy_from_storage(storage, slice(t, t + 1))[0])
        ratio = self.time_step_ratio
        storage_output = (
            storage_discharge if ratio is None or ratio == 1.0 or ratio == 0 else storage_discharge / float(ratio)
        )
        device = self.cooling_device
        max_electric_power = self._max_outage_electric_power_kw()
        max_device_output = max(0.0, self._device_power_to_dataset_energy(
            device.get_max_output_power(temperature, heating=False, max_electric_power=max_electric_power)
        ))
        remaining_demand = demand - storage_output
        self.___demand_limit_check('cooling', remaining_demand, max_device_output)
        device_output = min(remaining_demand, max_device_output)
        self.__energy_from_cooling_device[t] = device_output
        electricity_consumption = device.get_input_power(device_output, temperature, heating=False)
        self.___electricity_consumption_polarity_check('cooling', device_output, electricity_consumption)
        device.update_electricity_consumption(max(0.0, electricity_consumption))

    def update_cooling_storage(self, action: float):
        r"""Charge/discharge `cooling_storage` for current time step.

        Parameters
        ----------
        action: float
            Fraction of `cooling_storage` `capacity` to charge/discharge by.
        """

        t = self.time_step
        storage = self.cooling_storage
        device = self.cooling_device
        seconds = float(self.seconds_per_time_step)
        step_hours = (0.0 if seconds < 0.0 else seconds) / 3600.0
        energy = (float(action) * float(storage.capacity)) * step_hours
        temperature = self.weather.outdoor_dry_bulb_temperature[t]

        if energy > 0.0:
            # `energy` is control-step kWh; the device limit is power in kW.
            max_electric_power = self._max_outage_electric_power_kw()
            max_output = max(0.0, float(
                device.get_max_output_power(temperature, heating=False, max_electric_power=max_electric_power)
            ) * step_hours)
            energy = min(max_output, energy)

        else:
            # `energy` is control-step kWh; the demand series is dataset-resolution kWh.
            cls = type(self)
            b_dict = self.__dict__ if cls is Building else getattr(self, '__dict__', None)
            if (
                b_dict is not None
                and type(t) is int
                and t >= 0
                and _is_standard_building_cls(cls)
                and cls.cooling_demand is _BASE_COOLING_DEMAND
                and cls.energy_simulation is _BASE_ENERGY_SIMULATION
                and 'cooling_demand' not in b_dict
                and 'energy_simulation' not in b_dict
            ):
                raw_demand = self.energy_simulation.cooling_demand[t]
            else:
                raw_demand = self.cooling_demand[t]
            demand = self._dataset_energy_to_control_step(raw_demand)
            energy = max(-demand, energy)

        storage.charge(self._convert_energy_for_storage(storage, energy))
        charged_energy = max(storage.energy_balance[t], 0.0)
        electricity_consumption = device.get_input_power(charged_energy, temperature, heating=False)
        # `charged_energy` is control-step kWh; `update_electricity_consumption` stores dataset-resolution kWh.
        device_ratio = device.time_step_ratio
        ec_f = electricity_consumption if type(electricity_consumption) is float else float(electricity_consumption)
        device.update_electricity_consumption(
            ec_f if device_ratio is None or device_ratio == 1.0 or device_ratio == 0 else ec_f / float(device_ratio)
        )

    def update_heating_demand(self, action: float):
        """Update space heating demand for current time step."""

        raise NotImplementedError

    def update_energy_from_heating_device(self):
        r"""Update heating device electricity consumption and energy tranfer for current time step's heating demand."""

        t = self.time_step
        cls = type(self)
        b_dict = self.__dict__ if cls is Building else getattr(self, '__dict__', None)
        std_cls = b_dict is not None and _is_standard_building_cls(cls)
        if (
            std_cls
            and type(t) is int
            and t >= 0
            and cls.heating_demand is _BASE_HEATING_DEMAND
            and cls.energy_simulation is _BASE_ENERGY_SIMULATION
            and 'heating_demand' not in b_dict
            and 'energy_simulation' not in b_dict
        ):
            demand = float(self.energy_simulation.heating_demand[t])
        else:
            demand = float(self.heating_demand[t])
        temperature = self.weather.outdoor_dry_bulb_temperature[t]
        storage = self.heating_storage
        # Storage balances are control-step kWh; demand and device output are dataset-resolution kWh.
        if std_cls and cls._energy_from_storage is _BASE_ENERGY_FROM_STORAGE and '_energy_from_storage' not in b_dict:
            storage_discharge = self._energy_from_storage_at(storage, t)
        else:
            storage_discharge = float(self._energy_from_storage(storage, slice(t, t + 1))[0])
        ratio = self.time_step_ratio
        storage_output = (
            storage_discharge if ratio is None or ratio == 1.0 or ratio == 0 else storage_discharge / float(ratio)
        )
        device = self.heating_device
        is_hp = isinstance(device, HeatPump)
        max_electric_power = self._max_outage_electric_power_kw()
        max_device_output = max(0.0, self._device_power_to_dataset_energy(
            device.get_max_output_power(temperature, heating=True, max_electric_power=max_electric_power)
            if is_hp else device.get_max_output_power(max_electric_power=max_electric_power)
        ))
        remaining_demand = demand - storage_output
        self.___demand_limit_check('heating', remaining_demand, max_device_output)
        device_output = min(remaining_demand, max_device_output)
        self.__energy_from_heating_device[t] = device_output
        electricity_consumption = (
            device.get_input_power(device_output, temperature, heating=True)
            if is_hp else device.get_input_power(device_output)
        )
        self.___electricity_consumption_polarity_check('heating', device_output, electricity_consumption)
        device.update_electricity_consumption(max(0.0, electricity_consumption))

    def update_heating_storage(self, action: float):
        r"""Charge/discharge `heating_storage` for current time step.

        Parameters
        ----------
        action: float
            Fraction of `heating_storage` `capacity` to charge/discharge by.
        """

        t = self.time_step
        storage = self.heating_storage
        device = self.heating_device
        is_hp = isinstance(device, HeatPump)
        seconds = float(self.seconds_per_time_step)
        step_hours = (0.0 if seconds < 0.0 else seconds) / 3600.0
        energy = (float(action) * float(storage.capacity)) * step_hours
        temperature = self.weather.outdoor_dry_bulb_temperature[t]

        if energy > 0.0:
            # `energy` is control-step kWh; the device limit is power in kW.
            max_electric_power = self._max_outage_electric_power_kw()
            max_output = max(0.0, float(
                device.get_max_output_power(temperature, heating=True, max_electric_power=max_electric_power)
                if is_hp else device.get_max_output_power(max_electric_power=max_electric_power)
            ) * step_hours)
            energy = min(max_output, energy)

        else:
            # `energy` is control-step kWh; the demand series is dataset-resolution kWh.
            cls = type(self)
            b_dict = self.__dict__ if cls is Building else getattr(self, '__dict__', None)
            if (
                b_dict is not None
                and type(t) is int
                and t >= 0
                and _is_standard_building_cls(cls)
                and cls.heating_demand is _BASE_HEATING_DEMAND
                and cls.energy_simulation is _BASE_ENERGY_SIMULATION
                and 'heating_demand' not in b_dict
                and 'energy_simulation' not in b_dict
            ):
                raw_demand = self.energy_simulation.heating_demand[t]
            else:
                raw_demand = self.heating_demand[t]
            demand = self._dataset_energy_to_control_step(raw_demand)
            energy = max(-demand, energy)

        storage.charge(self._convert_energy_for_storage(storage, energy))
        charged_energy = max(storage.energy_balance[t], 0.0)
        electricity_consumption = (
            device.get_input_power(charged_energy, temperature, heating=True)
            if is_hp else device.get_input_power(charged_energy)
        )
        device_ratio = device.time_step_ratio
        ec_f = electricity_consumption if type(electricity_consumption) is float else float(electricity_consumption)
        device.update_electricity_consumption(
            ec_f if device_ratio is None or device_ratio == 1.0 or device_ratio == 0 else ec_f / float(device_ratio)
        )

    def update_energy_from_dhw_device(self):
        r"""Update dhw device electricity consumption and energy tranfer for current time step's dhw demand."""

        t = self.time_step
        cls = type(self)
        b_dict = self.__dict__ if cls is Building else getattr(self, '__dict__', None)
        std_cls = b_dict is not None and _is_standard_building_cls(cls)
        if (
            std_cls
            and type(t) is int
            and t >= 0
            and cls.dhw_demand is _BASE_DHW_DEMAND
            and cls.energy_simulation is _BASE_ENERGY_SIMULATION
            and 'dhw_demand' not in b_dict
            and 'energy_simulation' not in b_dict
        ):
            demand = float(self.energy_simulation.dhw_demand[t])
        else:
            demand = float(self.dhw_demand[t])
        temperature = self.weather.outdoor_dry_bulb_temperature[t]
        storage = self.dhw_storage
        # Storage balances are control-step kWh; demand and device output are dataset-resolution kWh.
        if std_cls and cls._energy_from_storage is _BASE_ENERGY_FROM_STORAGE and '_energy_from_storage' not in b_dict:
            storage_discharge = self._energy_from_storage_at(storage, t)
        else:
            storage_discharge = float(self._energy_from_storage(storage, slice(t, t + 1))[0])
        ratio = self.time_step_ratio
        storage_output = (
            storage_discharge if ratio is None or ratio == 1.0 or ratio == 0 else storage_discharge / float(ratio)
        )
        device = self.dhw_device
        is_hp = isinstance(device, HeatPump)
        max_electric_power = self._max_outage_electric_power_kw()
        max_device_output = max(0.0, self._device_power_to_dataset_energy(
            device.get_max_output_power(temperature, heating=True, max_electric_power=max_electric_power)
            if is_hp else device.get_max_output_power(max_electric_power=max_electric_power)
        ))
        remaining_demand = demand - storage_output
        self.___demand_limit_check('dhw', remaining_demand, max_device_output)
        device_output = min(remaining_demand, max_device_output)
        self.__energy_from_dhw_device[t] = device_output
        electricity_consumption = (
            device.get_input_power(device_output, temperature, heating=True)
            if is_hp else device.get_input_power(device_output)
        )
        self.___electricity_consumption_polarity_check('dhw', device_output, electricity_consumption)
        device.update_electricity_consumption(max(0.0, electricity_consumption))

    def update_dhw_storage(self, action: float):
        r"""Charge/discharge `dhw_storage` for current time step.

        Parameters
        ----------
        action: float
            Fraction of `dhw_storage` `capacity` to charge/discharge by.
        """

        t = self.time_step
        storage = self.dhw_storage
        device = self.dhw_device
        is_hp = isinstance(device, HeatPump)
        seconds = float(self.seconds_per_time_step)
        step_hours = (0.0 if seconds < 0.0 else seconds) / 3600.0
        energy = (float(action) * float(storage.capacity)) * step_hours
        temperature = self.weather.outdoor_dry_bulb_temperature[t]

        if energy > 0.0:
            # `energy` is control-step kWh; the device limit is power in kW.
            max_electric_power = self._max_outage_electric_power_kw()
            max_output = max(0.0, float(
                device.get_max_output_power(temperature, heating=True, max_electric_power=max_electric_power)
                if is_hp else device.get_max_output_power(max_electric_power=max_electric_power)
            ) * step_hours)
            energy = min(max_output, energy)

        else:
            # `energy` is control-step kWh; the demand series is dataset-resolution kWh.
            cls = type(self)
            b_dict = self.__dict__ if cls is Building else getattr(self, '__dict__', None)
            if (
                b_dict is not None
                and type(t) is int
                and t >= 0
                and _is_standard_building_cls(cls)
                and cls.dhw_demand is _BASE_DHW_DEMAND
                and cls.energy_simulation is _BASE_ENERGY_SIMULATION
                and 'dhw_demand' not in b_dict
                and 'energy_simulation' not in b_dict
            ):
                raw_demand = self.energy_simulation.dhw_demand[t]
            else:
                raw_demand = self.dhw_demand[t]
            demand = self._dataset_energy_to_control_step(raw_demand)
            energy = max(-demand, energy)

        storage.charge(self._convert_energy_for_storage(storage, energy))
        charged_energy = max(storage.energy_balance[t], 0.0)
        electricity_consumption = (
            device.get_input_power(charged_energy, temperature, heating=True)
            if is_hp else device.get_input_power(charged_energy)
        )
        device_ratio = device.time_step_ratio
        ec_f = electricity_consumption if type(electricity_consumption) is float else float(electricity_consumption)
        device.update_electricity_consumption(
            ec_f if device_ratio is None or device_ratio == 1.0 or device_ratio == 0 else ec_f / float(device_ratio)
        )

    def update_non_shiftable_load(self):
        r"""Update non shiftable loads electricity consumption for current time step non shiftable load."""

        t = self.time_step
        cls = type(self)
        b_dict = self.__dict__ if cls is Building else getattr(self, '__dict__', None)
        if (
            b_dict is not None
            and type(t) is int
            and t >= 0
            and _is_standard_building_cls(cls)
            and cls.non_shiftable_load is _BASE_NON_SHIFTABLE_LOAD
            and cls.energy_simulation is _BASE_ENERGY_SIMULATION
            and 'non_shiftable_load' not in b_dict
            and 'energy_simulation' not in b_dict
        ):
            load = self.energy_simulation.non_shiftable_load[t]
        else:
            load = self.non_shiftable_load[t]
        # The load series is dataset-resolution kWh; the islanded supply is control-step kWh.
        flex = self.downward_electrical_flexibility
        ratio = self.time_step_ratio
        if flex == math.inf and (ratio is None or ratio == 0 or 0.0 < float(ratio) < math.inf):
            flex_ds = math.inf
        else:
            flex_ds = to_dataset_resolution_energy(flex, ratio)
        demand = min(load, flex_ds)
        self.__energy_to_non_shiftable_load[t] = demand
        self.non_shiftable_load_device.update_electricity_consumption(demand)

    def update_electrical_storage(self, action: float):
        """
        Charge/discharge the electrical storage (BESS) for the current time step.

        Parameters
        ----------
        action : float
            Normalized charging or discharging action (range [-1, 1]).
        """

        action = clip_scalar(action, -1.0, 1.0)
        storage = self.electrical_storage
        seconds = float(self.seconds_per_time_step)
        step_hours = (0.0 if seconds < 0.0 else seconds) / 3600.0
        energy = (action * float(storage.nominal_power)) * step_hours

        # Optionally clamp to flexibility range if needed
        energy = min(energy, self.downward_electrical_flexibility)
        if energy < 0.0 and self.power_outage:
            # The battery discharges after this step's demand and thermal storage discharges, so the
            # islanded load left for the devices is known; PV covers it first (#229).
            base_total_kw = self._ops_service._outage_unserved_load_kw()

            local_load_kwh = max(float(base_total_kw), 0.0) * step_hours
            energy = max(energy, -local_load_kwh)

        storage.charge(self._convert_energy_for_storage(storage, energy))

    @staticmethod
    def _convert_energy_for_storage(storage: StorageDevice, energy: float) -> float:
        """Convert energy for storage models that expect dataset-resolution values."""

        st = type(storage)
        if st is StorageTank or st is Battery or st is StorageDevice:
            ratio = storage.time_step_ratio
        else:
            ratio = getattr(storage, 'time_step_ratio', None)
        energy_f = energy if type(energy) is float else float(energy)
        if ratio is None or ratio == 1.0 or ratio == 0:
            return energy_f
        return energy_f / float(ratio)

    def _hvac_cap_step_hours(self) -> Mapping[str, float]:
        """Keyword argument that makes an HVAC device compare an energy cap with its power over the dataset step.

        `update_cooling_demand` and `update_heating_demand` pass an energy per dataset step as
        `max_electric_power`, and the step duration so the device converts its power to energy before
        comparing them (#235).
        """

        return {'step_hours': self._dataset_step_hours()}

    def _dataset_step_hours(self) -> float:
        """Duration of one dataset step in hours.

        Equals the control step for native-resolution data; for hourly data at a 900 s control step
        (`time_step_ratio` 0.25) it is one hour.
        """

        ratio = 1.0 if self.time_step_ratio in (None, 0) else float(self.time_step_ratio)
        return self.seconds_per_time_step/3600.0/ratio

    def _dataset_energy_to_control_step(self, energy: Union[float, Iterable[float]]) -> Union[float, np.ndarray]:
        """Convert dataset-resolution kWh (a value or a time series) to the active control-step kWh."""

        ratio = self.time_step_ratio
        ratio = 1.0 if ratio is None or ratio == 0 else (ratio if type(ratio) is float else float(ratio))

        et = type(energy)
        if et is float or et is _NP_FLOAT32 or et is _NP_FLOAT64 or et is int or np.ndim(energy) == 0:
            return (energy if et is float else float(energy)) * ratio

        return np.asarray(energy) * ratio

    def _pv_generation_to_control_step(self, solar_generation: Union[float, Iterable[float]]) -> np.ndarray:
        """Convert PV inputs to control-step kWh."""

        generation = np.array(self.pv.get_generation(solar_generation), dtype='float32')

        if getattr(self.pv, 'generation_mode', 'per_kw') == 'absolute':
            ratio = 1.0 if self.time_step_ratio in (None, 0) else float(self.time_step_ratio)
            generation = generation * ratio

        return generation

    def _refresh_pv_generation_from(self, time_step: int) -> None:
        """Commit the current PV asset's production from ``time_step`` onward.

        Dynamic topology events replace the physical :class:`PV` instance at
        runtime.  ``__solar_generation`` is otherwise calculated only during
        reset, so changing ``self.pv`` without refreshing this series would
        alter the topology metadata while leaving the old PV production in the
        electrical balance.  Only the present and future are rewritten: past
        production remains an immutable record for KPI accounting.
        """

        start = int(max(time_step, 0))
        if start >= len(self.__solar_generation):
            return

        generation = (
            self._pv_generation_to_control_step(self.energy_simulation.solar_generation)
            * -1.0
        )
        upper = min(len(self.__solar_generation), len(generation))
        if start < upper:
            self.__solar_generation[start:upper] = generation[start:upper]

        if upper < len(self.__solar_generation):
            self.__solar_generation[max(start, upper):] = 0.0

    def _set_pv_out_of_service(self, time_step: int) -> None:
        """Zero PV production at ``time_step`` because the array is out of service.

        Used by robustness asset-unavailability events. It must run before that
        step's physics so net consumption, energy provenance and KPIs all see
        the same zero production. Other steps are left unchanged and ``reset``
        restores the dataset production.
        """

        time_step = int(time_step)
        if 0 <= time_step < len(self.__solar_generation):
            self.__solar_generation[time_step] = 0.0

    def _clip_outage_electric_loads_to_local_supply(self):
        """Clip initial electric loads to locally available islanded supply."""

        if not self.power_outage:
            return

        t = self.time_step
        available = abs(float(self.solar_generation[t])) + max(-float(self.electrical_storage.electricity_consumption[t]), 0.0)
        # Vehicle-to-building discharge is local supply too; it is zero unless `outage_vehicle_to_building` is set.
        available += sum(max(-float(charger.electricity_consumption[t]), 0.0) for charger in self.electric_vehicle_chargers or [])
        temperature = self.weather.outdoor_dry_bulb_temperature[t]
        ratio = self.time_step_ratio
        device_served_totals = {}
        device_clipped = set()

        ns_device = self.non_shiftable_load_device
        ns_current = max(float(ns_device.electricity_consumption[t]), 0.0)
        ns_served = min(ns_current, available)
        available = max(available - ns_served, 0.0)
        if ns_served < ns_current:
            ns_device.set_electricity_consumption(ns_served, time_step=t)
            self.__energy_to_non_shiftable_load[t] = to_dataset_resolution_energy(ns_served, ratio)

        for end_use, storage, device, is_heating in (
            ('dhw', self.dhw_storage, self.dhw_device, True),
            ('heating', self.heating_storage, self.heating_device, True),
            ('cooling', self.cooling_storage, self.cooling_device, False),
        ):
            is_hp = isinstance(device, HeatPump)
            chg_ctrl = max(float(storage.energy_balance[t]), 0.0)
            chg_elec = max(
                float(device.get_input_power(chg_ctrl, temperature, heating=is_heating) if is_hp else device.get_input_power(chg_ctrl)),
                0.0,
            ) if chg_ctrl > 0.0 else 0.0
            served_chg_elec = min(chg_elec, available)
            available = max(available - served_chg_elec, 0.0)

            series = getattr(self, f'_Building__energy_from_{end_use}_device')
            out_ctrl = max(self._dataset_energy_to_control_step(float(series[t])), 0.0)
            req_elec = max(
                float(device.get_input_power(out_ctrl, temperature, heating=is_heating) if is_hp else device.get_input_power(out_ctrl)),
                0.0,
            ) if out_ctrl > 0.0 else 0.0
            served_elec = min(req_elec, available)
            available = max(available - served_elec, 0.0)

            dev_key = id(device)
            device_served_totals[dev_key] = (
                device,
                device_served_totals.get(dev_key, (device, 0.0))[1] + served_chg_elec + served_elec,
            )
            if served_chg_elec < chg_elec or served_elec < req_elec:
                device_clipped.add(dev_key)
                if served_elec < req_elec:
                    factor = float(device.get_cop(temperature, is_heating)) if is_hp else float(device.efficiency)
                    series[t] = to_dataset_resolution_energy(served_elec * factor, ratio)

        for dev_key in device_clipped:
            dev_obj, served_total = device_served_totals[dev_key]
            dev_obj.set_electricity_consumption(served_total, time_step=t)

    def ___demand_limit_check(self, end_use: str, demand: float, max_device_output: float):
        """Warn once per device and episode when the device cannot meet the demand left after storage.

        The caller clips the device output to `max_device_output`; the shortfall is unserved thermal energy,
        which the thermal service KPIs report. During an outage the islanded supply sets the limit and clipping
        is expected, so it is not reported here.
        """

        if demand <= max_device_output or abs(demand - max_device_output) < TOLERANCE or self.power_outage:
            return

        warned = self.__demand_limit_warnings
        if end_use in warned:
            return

        warned.add(end_use)
        warnings.warn(
            f'Building {self.name}: {end_use}_device cannot meet the {end_use} demand at time step {self.time_step} '
            f'({demand:.6g} kWh requested, {max_device_output:.6g} kWh available per dataset step). Its output is '
            'clipped and the shortfall is reported as unserved thermal service energy. Further shortfalls of this '
            'device are not reported again this episode.',
            RuntimeWarning,
            stacklevel=2,
        )

    def ___electricity_consumption_polarity_check(self, end_use: str, device_output: float, electricity_consumption: float):
        assert electricity_consumption >= 0.0 or abs(electricity_consumption) < TOLERANCE, (
            f'negative electricity consumption for {end_use} demand | '
            f'timestep: {self.time_step}, building: {self.name}, '
            f'device_output: {device_output}, electricity_consumption: {electricity_consumption}'
        )

    def estimate_observation_space(self, include_all: bool = None, normalize: bool = None) -> spaces.Box:
        r"""Get estimate of observation spaces.

        Parameters
        ----------
        include_all: bool, default: False,
            Whether to estimate for all observations as listed in `observation_metadata` or only those that are active.
        normalize : bool, default: False
            Whether to apply min-max normalization bounded between [0, 1].

        Returns
        -------
        observation_space : spaces.Box
            Observation low and high limits.
        """

        normalize = False if normalize is None else normalize

        if normalize:
            low_limit, high_limit = self.estimate_observation_space_limits(include_all=include_all, periodic_normalization=True)
            low_limit = [0.0] * len(low_limit)
            high_limit = [1.0] * len(high_limit)
        else:
            low_limit, high_limit = self.estimate_observation_space_limits(include_all=include_all, periodic_normalization=False)
            low_limit = list(low_limit.values())
            high_limit = list(high_limit.values())

        return spaces.Box(low=np.array(low_limit, dtype='float32'), high=np.array(high_limit, dtype='float32'), dtype='float32')

    def _controlled_demand_observation_high_limit(self, key: str, data: Mapping[str, Any]) -> float:
        """Largest demand an action can set, in [kWh] per dataset step; 0 when actions do not set the demand."""

        return 0.0

    def _set_point_observation_limits(self, key: str, data: Mapping[str, Any]) -> Tuple[float, float]:
        """Set-point limits: the range of the set-point schedule."""

        return self._series_bound(data[key], upper=False), self._series_bound(data[key], upper=True)

    def _ev_time_observation_high_limit(self, key: str) -> float:
        try:
            episode_steps = float(getattr(self.episode_tracker, 'episode_time_steps', 0) or 0)
        except Exception:
            episode_steps = 0.0
        high = max(24.0, episode_steps)
        if self.electric_vehicle_chargers is None:
            return high

        time_attributes = []
        if 'departure_time' in key:
            time_attributes.append('electric_vehicle_departure_time')
        if 'estimated_arrival_time' in key:
            time_attributes.append('electric_vehicle_estimated_arrival_time')

        for charger in self.electric_vehicle_chargers:
            simulation = getattr(charger, 'charger_simulation', None)
            if simulation is None:
                continue
            for attribute in time_attributes:
                raw_values = np.array(getattr(simulation, attribute, []), dtype='float64')
                if raw_values.size > 0:
                    high = max(high, float(raw_values.size))
                values = raw_values[np.isfinite(raw_values) & (raw_values >= 0.0)]
                if values.size > 0:
                    high = max(high, float(np.nanmax(values)))

        return high

    def _deferrable_time_observation_high_limit(self) -> float:
        try:
            high = float(max(getattr(self.episode_tracker, 'simulation_time_steps', 0) or 0, 1))
        except Exception:
            high = 1.0

        for appliance in self.deferrable_appliances or []:
            simulation = getattr(appliance, 'deferrable_appliance_simulation', None)
            for cycle in getattr(simulation, 'flexibility_schedule', []) or []:
                for key in ('earliest_start_time_step', 'latest_start_time_step', 'deadline_time_step'):
                    try:
                        value = float(cycle.get(key, -1.0))
                    except Exception:
                        value = -1.0
                    if np.isfinite(value) and value >= 0.0:
                        high = max(high, value)

        return high

    def _deferrable_step_observation_high_limit(self, time_high: float = None) -> float:
        high = self._deferrable_time_observation_high_limit() if time_high is None else time_high
        for appliance in self.deferrable_appliances or []:
            simulation = getattr(appliance, 'deferrable_appliance_simulation', None)
            for cycle in getattr(simulation, 'flexibility_schedule', []) or []:
                try:
                    high = max(high, float(cycle.get('duration_steps', 0.0)))
                except Exception:
                    pass

        return high

    def _deferrable_power_observation_high_limit(self) -> float:
        step_hours = max(float(self.seconds_per_time_step) / 3600.0, 1.0e-12)
        high = 1.0

        for appliance in self.deferrable_appliances or []:
            simulation = getattr(appliance, 'deferrable_appliance_simulation', None)
            for cycle in getattr(simulation, 'flexibility_schedule', []) or []:
                profile = np.array(cycle.get('load_profile', []), dtype='float64')
                if profile.size > 0:
                    high = max(high, float(np.nanmax(profile)) / step_hours)

        return high + 1.0e-6

    @staticmethod
    def _deferrable_appliance_step_energy_limit(appliance) -> float:
        """Largest per-step energy of an appliance's cycle profiles [kWh]; its cycles never overlap."""

        simulation = getattr(appliance, 'deferrable_appliance_simulation', None)
        profiles = getattr(simulation, 'cycle_profiles', None) or {}
        peak = 0.0

        for profile in profiles.values():
            load_profile = np.asarray(profile.get('load_profile', []), dtype='float64')

            if load_profile.size > 0:
                peak = max(peak, float(np.nanmax(load_profile)))

        return peak

    @staticmethod
    def _deferrable_appliance_observation_energy_limits(appliance) -> Tuple[float, float]:
        """Largest values of an appliance's deferrable `*_kwh` observations [kWh].

        Returns the largest cycle energy, the bound of `cycle_energy_kwh` and `remaining_energy_kwh`, and the
        largest step energy of a cycle profile, the bound of `current_step_energy_kwh`. The cycle energy is
        the larger of `total_energy_kwh` and the energy left in a running cycle's profile, summed as the
        appliance sums it, because the profile sum may differ from `total_energy_kwh` by rounding.
        """

        simulation = getattr(appliance, 'deferrable_appliance_simulation', None)
        cycles = list((getattr(simulation, 'cycle_profiles', None) or {}).values())
        cycles += list(getattr(simulation, 'flexibility_schedule', None) or [])
        seen = set()
        cycle_high, step_high = 0.0, 0.0

        for cycle in cycles:
            try:
                cycle_high = max(cycle_high, float(cycle.get('total_energy_kwh', 0.0)))
            except (TypeError, ValueError):
                pass

            profile = cycle.get('load_profile', None)

            if profile is None or id(profile) in seen or len(profile) == 0:
                continue

            seen.add(id(profile))
            step_high = max(step_high, float(np.nanmax(np.asarray(profile, dtype='float64'))))

            for offset in range(len(profile)):
                cycle_high = max(cycle_high, float(np.sum(profile[offset:])))

        return (
            cycle_high if np.isfinite(cycle_high) else 0.0,
            step_high if np.isfinite(step_high) else 0.0,
        )

    def _deferrable_energy_observation_high_limits(self) -> Tuple[float, float]:
        """Upper bounds of the deferrable `*_kwh` observations: (cycle and remaining energy, current-step energy) [kWh].

        Each is the largest value any of the building's appliances can report, from their cycle definitions, as
        `_deferrable_power_observation_high_limit` does for the `*_kw` observations. A bound with no positive
        cycle energy to derive it from is 1.0, so that the range is not empty.
        """

        limits = [self._deferrable_appliance_observation_energy_limits(a) for a in self.deferrable_appliances or []]
        cycle_high = max((c for c, _ in limits), default=0.0)
        step_high = max((s for _, s in limits), default=0.0)

        return (cycle_high if cycle_high > 0.0 else 1.0), (step_high if step_high > 0.0 else 1.0)

    @staticmethod
    def _series_bound(values: Iterable[float], *, upper: bool, default: float = 0.0) -> float:
        arr = np.asarray(values)
        if arr.size == 0:
            return float(default)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                with np.errstate(all='ignore'):
                    value = np.nanmax(arr) if upper else np.nanmin(arr)
        except (TypeError, ValueError):
            try:
                numeric = arr.astype('float64')
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    with np.errstate(all='ignore'):
                        value = np.nanmax(numeric) if upper else np.nanmin(numeric)
            except (TypeError, ValueError):
                return float(default)

        try:
            value = float(value)
        except (TypeError, ValueError):
            return float(default)

        return value if np.isfinite(value) else float(default)

    def estimate_observation_space_limits(self, include_all: bool = None, periodic_normalization: bool = None) -> Tuple[
        Mapping[str, float], Mapping[str, float]]:
        r"""Get estimate of observation space limits.

        Find minimum and maximum possible values of all the observations, which can then be used by the RL agent to scale the observations 
        and train any function approximators more effectively.

        Parameters
        ----------
        include_all: bool, default: False,
            Whether to estimate for all observations as listed in `observation_metadata` or only those that are active.
        periodic_normalization: bool, default: False
            Whether to apply sine-cosine normalization to cyclic observations including hour, day_type and month.

        Returns
        -------
        observation_space_limits : Tuple[Mapping[str, float], Mapping[str, float]]
            Observation low and high limits.

        Notes
        -----
        Lower and upper bounds of net electricity consumption are rough estimates and may not be completely accurate hence,
        scaling this observation-variable using these bounds may result in normalized values above 1 or below 0. It is also
        assumed that devices and storage systems have been sized.
        """

        include_all = False if include_all is None else include_all
        internal_limit_observations = [
            'net_electricity_consumption_without_storage',
            'net_electricity_consumption_without_storage_and_partial_load',
            'net_electricity_consumption_without_storage_and_partial_load_and_pv'
        ]
        observation_names = list(self.observation_metadata.keys()) + internal_limit_observations if include_all else self.flat_observation_order
        periodic_normalization = False if periodic_normalization is None else periodic_normalization
        low_limit, high_limit = {}, {}
        data = self._get_observation_space_limits_data()
        chargers = self.electric_vehicle_chargers or []
        charger_charging_power_kw = sum(getattr(charger, 'max_charging_power', 0.0) or 0.0 for charger in chargers)
        charger_discharging_power_kw = sum(getattr(charger, 'max_discharging_power', 0.0) or 0.0 for charger in chargers)
        charger_charging_energy_limit = power_kw_to_energy_kwh(charger_charging_power_kw, self.seconds_per_time_step)
        charger_discharging_energy_limit = power_kw_to_energy_kwh(charger_discharging_power_kw, self.seconds_per_time_step)
        total_charger_power_kw = charger_charging_power_kw + charger_discharging_power_kw
        deferrable_appliances_energy_limit = sum(
            self._deferrable_appliance_step_energy_limit(appliance) for appliance in self.deferrable_appliances or []
        )
        total_storage_power_kw = float(getattr(self.electrical_storage, 'nominal_power', 0.0) or 0.0)
        ratio = 1.0 if self.time_step_ratio in (None, 0) else float(self.time_step_ratio)
        non_shiftable_load_control = np.asarray(data['non_shiftable_load'], dtype='float64') * ratio
        solar_generation_control = np.asarray(data['solar_generation'], dtype='float64')
        cooling_device_energy_limit = power_kw_to_energy_kwh(self.cooling_device.nominal_power, self.seconds_per_time_step)
        heating_device_energy_limit = power_kw_to_energy_kwh(self.heating_device.nominal_power, self.seconds_per_time_step)
        dhw_device_energy_limit = power_kw_to_energy_kwh(self.dhw_device.nominal_power, self.seconds_per_time_step)
        electrical_storage_energy_limit = power_kw_to_energy_kwh(self.electrical_storage.nominal_power, self.seconds_per_time_step)
        escalators_energy_limit = sum(
            power_kw_to_energy_kwh(escalator.normal_power, self.seconds_per_time_step)
            for escalator in self.escalators or []
        )
        base_import_energy_max = (
            max(self._series_bound(non_shiftable_load_control, upper=True), 0.0)
            + cooling_device_energy_limit
            + heating_device_energy_limit
            + dhw_device_energy_limit
            + deferrable_appliances_energy_limit
            + escalators_energy_limit
        )
        base_export_energy_max = max(self._series_bound(solar_generation_control, upper=True), 0.0)
        max_violation_energy = (
            power_kw_to_energy_kwh(total_charger_power_kw + total_storage_power_kw, self.seconds_per_time_step)
            + base_import_energy_max
            + base_export_energy_max
        )
        deferrable_energy_high_limits = None
        # The deferrable bounds read every cycle of the appliances' schedules and are the same for every feature of a
        # call, so each is computed once per call (#498).
        deferrable_limits = {}

        def deferrable_limit(name):
            if name not in deferrable_limits:
                if name == 'step':
                    deferrable_limits[name] = self._deferrable_step_observation_high_limit(deferrable_limit('time'))
                else:
                    deferrable_limits[name] = getattr(self, f'_deferrable_{name}_observation_high_limit')()
            return deferrable_limits[name]

        net_low_limits = non_shiftable_load_control - (
            + electrical_storage_energy_limit
            + charger_discharging_energy_limit
            + solar_generation_control
        )
        net_high_limits = (
            non_shiftable_load_control
            + cooling_device_energy_limit
            + heating_device_energy_limit
            + dhw_device_energy_limit
            + electrical_storage_energy_limit
            + charger_charging_energy_limit
            + deferrable_appliances_energy_limit
            + escalators_energy_limit
            - solar_generation_control
        )
        net_low_limit = min(as_float(net_low_limits.min()), 0.0)
        net_high_limit = max(as_float(net_high_limits.max()), 0.0)

        for key in observation_names:
            if key.startswith('charging_phase_one_hot_'):
                low_limit[key] = 0.0
                high_limit[key] = 1.0
                continue

            if key == 'charging_constraint_violation_kwh':
                low_limit[key] = 0.0
                high_limit[key] = max_violation_energy
                continue

            if key == 'net_electricity_consumption':
                # assumes devices and storages have been sized; EV chargers draw (or, with V2G, export)
                # on top of the building loads, so their power widens both limits.
                low_limit[key] = net_low_limit
                high_limit[key] = net_high_limit

            elif key == 'net_electricity_consumption_without_storage':
                low_limit[key] = min(net_low_limit + electrical_storage_energy_limit, 0.0)
                high_limit[key] = net_high_limit - electrical_storage_energy_limit

            elif key == 'net_electricity_consumption_without_storage_and_partial_load':
                low_limit[key] = min(net_low_limit + electrical_storage_energy_limit, 0.0)
                high_limit[key] = net_high_limit - electrical_storage_energy_limit

            elif key == 'net_electricity_consumption_without_storage_and_partial_load_and_pv':
                low_limit[key] = (
                    min(as_float((non_shiftable_load_control - charger_discharging_energy_limit).min()), 0.0)
                    if charger_discharging_energy_limit > 0.0 else 0.0
                )
                high_limits = (
                    non_shiftable_load_control
                    + cooling_device_energy_limit
                    + heating_device_energy_limit
                    + dhw_device_energy_limit
                    + charger_charging_energy_limit
                    + deferrable_appliances_energy_limit
                    + escalators_energy_limit
                )
                high_limit[key] = max(as_float(high_limits.max()), 0.0)

            elif key in ['cooling_storage_soc', 'heating_storage_soc', 'dhw_storage_soc',
                'electrical_storage_soc']:
                low_limit[key] = 0.0
                high_limit[key] = 1.0

            elif key in ['cooling_device_efficiency']:
                cop = self.cooling_device.get_cop(data['outdoor_dry_bulb_temperature'], heating=False)
                low_limit[key] = min(min(cop), 0.0)
                high_limit[key] = max(max(cop), 0.0)

            elif key in ['heating_device_efficiency']:
                if isinstance(self.heating_device, HeatPump):
                    cop = self.heating_device.get_cop(data['outdoor_dry_bulb_temperature'], heating=True)
                    low_limit[key] = min(min(cop), 0.0)
                    high_limit[key] = max(max(cop), 0.0)
                else:
                    low_limit[key] = self.heating_device.efficiency
                    high_limit[key] = self.heating_device.efficiency

            elif 'connected_state' in key or "_incoming_state" in key:
                low_limit[key] = 0
                high_limit[key] = 1

            elif "_departure_time" in key or "_estimated_arrival_time" in key:
                low_limit[key] = -1
                high_limit[key] = self._ev_time_observation_high_limit(key)

            elif "_soc" in key and "_electric_vehicle" in key:
                low_limit[key] = -1.0
                high_limit[key] = 1.0

            elif 'charger' in key:
                if self.electric_vehicle_chargers is not None:
                    for charger in self.electric_vehicle_chargers:
                        if key == f'charger_{charger.charger_id}_connected_state' or key == f'charger_{charger.charger_id}_incoming_state':
                            low_limit[key] = 0
                            high_limit[key] = 1
                        elif 'electric_vehicle_charger_state' in key:
                            low_limit[key] = 0
                            high_limit[key] = 1
                        elif any(value in key for value in
                                 ['electric_vehicle_departure_time', 'electric_vehicle_estimated_arrival_time']):
                            low_limit[key] = -1
                            high_limit[key] = self._ev_time_observation_high_limit(key)
                        elif any(value in key for value in
                                 ['electric_vehicle_required_soc_departure', 'electric_vehicle_estimated_soc_arrival',
                                  'electric_vehicle_soc']):
                            low_limit[key] = -1.0
                            high_limit[key] = 1.0
                        elif any(value in key for value in [f'connected_electric_vehicle_at_charger_{charger.charger_id}_battery_capacity']):
                            ev_capacities = [
                                100.0,
                                float(getattr(self, '_ev_fleet_max_capacity_kwh', 0.0) or 0.0),
                            ]
                            for c in self.electric_vehicle_chargers:
                                for ev_obj in (c.connected_electric_vehicle, c.incoming_electric_vehicle):
                                    if ev_obj is not None and getattr(ev_obj, 'battery', None) is not None:
                                        ev_capacities.append(float(getattr(ev_obj.battery, 'capacity', 0.0) or 0.0))
                            low_limit[key] = -1
                            high_limit[key] = max(ev_capacities)

            elif key.startswith('escalator_'):
                low_limit[key] = 0.0
                if key.endswith(('_state', '_requested_state')):
                    high_limit[key] = 2.0
                elif key.endswith(('people_detected', 'available', 'service_required', 'service_met')):
                    high_limit[key] = 1.0
                elif key.endswith('_power_kw'):
                    high_limit[key] = max((e.normal_power for e in self.escalators or []), default=0.0)
                elif key.endswith('passing_trains'):
                    values = [
                        float(np.max(getattr(e.escalator_simulation, attr)))
                        for e in self.escalators or []
                        for attr in ('arriving_trains', 'departing_trains')
                        if getattr(e.escalator_simulation, attr, None) is not None
                    ]
                    high_limit[key] = max(values or [1.0])
                else:
                    source = 'minutes_to_next_train'
                    if 'passengers_from_trains' in key:
                        source = 'passengers_from_trains_15min'
                    elif 'background_pedestrians' in key:
                        source = 'background_pedestrians_15min'
                    elif 'passengers_expected' in key or 'unserved_passengers' in key:
                        source = 'passengers_expected_15min'
                    values = [
                        np.max(getattr(e.escalator_simulation, source))
                        for e in self.escalators or []
                        if getattr(e.escalator_simulation, source, None) is not None
                    ]
                    high_limit[key] = max([float(v) for v in values] or [1.0])

            elif key in {'deferrable_appliance_electricity_consumption', 'washing_machine_electricity_consumption'}:
                low_limit[key] = 0.0
                high_limit[key] = max(deferrable_appliances_energy_limit, 0.0)

            elif 'deferrable_appliance' in key:
                low_limit[key] = -1.0
                if key.endswith(('pending', 'running', 'can_start', 'deadline_missed', 'priority', 'must_run', 'must_start_now')):
                    low_limit[key] = 0.0
                    high_limit[key] = 1.0
                elif key.endswith('_ratio'):
                    high_limit[key] = 1.0
                elif key.endswith('_kwh'):
                    # Energies are never negative (0 without a cycle); the bound is the largest value the
                    # appliances' cycles can report, so that normalisation keeps the signal.
                    if deferrable_energy_high_limits is None:
                        deferrable_energy_high_limits = self._deferrable_energy_observation_high_limits()
                    low_limit[key] = 0.0
                    cycle_energy_high, step_energy_high = deferrable_energy_high_limits
                    high_limit[key] = step_energy_high if key.endswith('current_step_energy_kwh') else cycle_energy_high
                elif key.endswith('_kw'):
                    high_limit[key] = deferrable_limit('power')
                elif key.endswith('_time_step'):
                    high_limit[key] = deferrable_limit('time')
                elif key.endswith('_steps'):
                    high_limit[key] = deferrable_limit('step')
                elif '_hours_' in key:
                    high_limit[key] = deferrable_limit('time') * max(float(self.seconds_per_time_step) / 3600.0, 0.0)
                else:
                    high_limit[key] = max(self.episode_tracker.simulation_time_steps, 1)
            elif key in ['dhw_device_efficiency']:
                if isinstance(self.dhw_device, HeatPump):
                    cop = self.dhw_device.get_cop(data['outdoor_dry_bulb_temperature'], heating=True)
                    low_limit[key] = min(min(cop), 0.0)
                    high_limit[key] = max(max(cop), 0.0)
                else:
                    low_limit[key] = self.dhw_device.efficiency
                    high_limit[key] = self.dhw_device.efficiency

            elif key == 'indoor_dry_bulb_temperature':
                low_limit[key] = as_float(data['indoor_dry_bulb_temperature'].min()) - self.maximum_temperature_delta
                high_limit[key] = as_float(data['indoor_dry_bulb_temperature'].max()) + self.maximum_temperature_delta

            elif key in ['indoor_dry_bulb_temperature_cooling_delta', 'indoor_dry_bulb_temperature_heating_delta']:
                temp_low = self._series_bound(data['indoor_dry_bulb_temperature'], upper=False) - self.maximum_temperature_delta
                temp_high = self._series_bound(data['indoor_dry_bulb_temperature'], upper=True) + self.maximum_temperature_delta
                sp_key = (
                    'indoor_dry_bulb_temperature_cooling_set_point'
                    if key == 'indoor_dry_bulb_temperature_cooling_delta'
                    else 'indoor_dry_bulb_temperature_heating_set_point'
                )
                sp_low, sp_high = self._set_point_observation_limits(sp_key, data)
                low_limit[key] = min(-self.maximum_temperature_delta, temp_low - sp_high)
                high_limit[key] = max(self.maximum_temperature_delta, temp_high - sp_low)

            elif key in ['indoor_dry_bulb_temperature_cooling_set_point', 'indoor_dry_bulb_temperature_heating_set_point']:
                low_limit[key], high_limit[key] = self._set_point_observation_limits(key, data)

            elif key == 'comfort_band':
                low_limit[key] = 0
                high_limit[key] = self._series_bound(data[key], upper=True)

            elif key in ['cooling_demand', 'heating_demand', 'dhw_demand']:
                low_limit[key] = 0.0
                max_demand = data[key].max()
                high_limit[key] = max(
                    as_float(max_demand) * self.demand_observation_limit_factor,
                    self._controlled_demand_observation_high_limit(key, data),
                )

            elif key == 'cooling_electricity_consumption':
                low_limit[key] = 0.0
                high_limit[key] = cooling_device_energy_limit

            elif key == 'heating_electricity_consumption':
                low_limit[key] = 0.0
                high_limit[key] = heating_device_energy_limit

            elif key == 'dhw_electricity_consumption':
                low_limit[key] = 0.0
                high_limit[key] = dhw_device_energy_limit

            elif key == 'cooling_storage_electricity_consumption':
                demand = np.asarray(self.energy_simulation.__getattr__(
                    f'cooling_demand',
                    start_time_step=self.episode_tracker.simulation_start_time_step,
                    end_time_step=self.episode_tracker.simulation_end_time_step
                ), dtype='float64') * ratio
                electricity_consumption = self.cooling_device.get_input_power(demand, data['outdoor_dry_bulb_temperature'], False)
                low_limit[key] = -self._series_bound(electricity_consumption, upper=True)
                high_limit[key] = cooling_device_energy_limit

            elif key == 'heating_storage_electricity_consumption':
                demand = np.asarray(self.energy_simulation.__getattr__(
                    f'heating_demand',
                    start_time_step=self.episode_tracker.simulation_start_time_step,
                    end_time_step=self.episode_tracker.simulation_end_time_step
                ), dtype='float64') * ratio
                electricity_consumption = self.heating_device.get_input_power(demand, data['outdoor_dry_bulb_temperature'], True) \
                    if isinstance(self.heating_device, HeatPump) else self.heating_device.get_input_power(demand)
                low_limit[key] = -self._series_bound(electricity_consumption, upper=True)
                high_limit[key] = heating_device_energy_limit

            elif key == 'dhw_storage_electricity_consumption':
                demand = np.asarray(self.energy_simulation.__getattr__(
                    f'dhw_demand',
                    start_time_step=self.episode_tracker.simulation_start_time_step,
                    end_time_step=self.episode_tracker.simulation_end_time_step
                ), dtype='float64') * ratio
                electricity_consumption = self.dhw_device.get_input_power(demand, data['outdoor_dry_bulb_temperature'], True) \
                    if isinstance(self.dhw_device, HeatPump) else self.dhw_device.get_input_power(demand)
                low_limit[key] = -self._series_bound(electricity_consumption, upper=True)
                high_limit[key] = dhw_device_energy_limit

            elif key == 'electrical_storage_electricity_consumption':
                low_limit[key] = -electrical_storage_energy_limit
                high_limit[key] = electrical_storage_energy_limit

            elif key == 'power_outage':
                low_limit[key] = 0.0
                high_limit[key] = 1.0

            elif key == 'power_outage_unserved_energy':
                low_limit[key] = 0.0
                demand = sum(np.asarray(data[name], dtype='float64') for name, _, _ in SERVICE_ENERGY_COMPONENTS)
                high_limit[key] = as_float(np.nanmax(demand))*float(self.time_step_ratio or 1.0)*self.demand_observation_limit_factor

            elif key in {
                'market_cleared_price',
                'market_last_clearing_price',
                'market_next_grid_import_price',
                'market_next_grid_export_price',
            }:
                pricing_arr = np.asarray(data.get('electricity_pricing', [0.0]), dtype='float64')
                market_service = getattr(self, '_community_market_service', None)
                exp_p = float(getattr(getattr(market_service, 'mechanism', None), 'grid_export_price', 0.0) or 0.0)
                lo_p = min(0.0, exp_p, self._series_bound(pricing_arr, upper=False))
                hi_p = max(0.0, exp_p, self._series_bound(pricing_arr, upper=True))
                if market_service is not None and hasattr(market_service, 'community_price_bounds'):
                    c_lo, c_hi = market_service.community_price_bounds()
                    lo_p = min(lo_p, float(c_lo))
                    hi_p = max(hi_p, float(c_hi))
                low_limit[key] = lo_p
                high_limit[key] = hi_p

            elif key in {'market_cleared_quantity_kwh', 'market_last_clearing_volume_kwh'}:
                market_service = getattr(self, '_community_market_service', None)
                step_hours = max(float(getattr(self, 'seconds_per_time_step', 3600.0) or 3600.0) / 3600.0, 1.0e-6)
                if market_service is not None and hasattr(market_service, 'max_community_exchange_kwh'):
                    comm_max = float(market_service.max_community_exchange_kwh())
                else:
                    mech = getattr(market_service, 'mechanism', None)
                    fixed_scale = getattr(mech, 'max_bid_quantity_kwh', None)
                    levels = max(int(getattr(mech, 'bid_levels', 1) or 1), 1)
                    scale = float(fixed_scale) if fixed_scale is not None else max(abs(net_low_limit), abs(net_high_limit), 1.0 * step_hours)
                    comm_max = float(scale * levels)
                mech = getattr(market_service, 'mechanism', None)
                fixed_scale = getattr(mech, 'max_bid_quantity_kwh', None)
                levels = max(int(getattr(mech, 'bid_levels', 1) or 1), 1)
                own_scale = float(fixed_scale) if fixed_scale is not None else max(abs(net_low_limit), abs(net_high_limit), 1.0 * step_hours)
                max_qty = float(max(comm_max, own_scale * levels, 1.0 * step_hours))
                low_limit[key] = -max_qty if key == 'market_cleared_quantity_kwh' else 0.0
                high_limit[key] = max_qty

            elif key not in data and (
                key in {
                    'charging_building_headroom_kw',
                    'charging_building_export_headroom_kw',
                    grid_availability.OBSERVATION_NAME,
                }
                or (key.startswith('charging_phase_') and key.endswith('_headroom_kw'))
            ):
                low_limit[key] = 0.0
                high_limit[key] = 0.0

            else:
                low_val = self._series_bound(data[key], upper=False)
                high_val = self._series_bound(data[key], upper=True)
                if key in {
                    'non_shiftable_load',
                    'solar_generation',
                    'average_unmet_cooling_setpoint_difference',
                    'outdoor_dry_bulb_temperature',
                    'outdoor_relative_humidity',
                    'diffuse_solar_irradiance',
                    'direct_solar_irradiance',
                    'carbon_intensity',
                }:
                    low_val = min(low_val, 0.0)
                    high_val = max(high_val, 0.0)
                low_limit[key] = low_val
                high_limit[key] = high_val

        low_limit = {k: as_float(v) - self.observation_space_limit_delta for k, v in low_limit.items()}
        high_limit = {k: as_float(v) + self.observation_space_limit_delta for k, v in high_limit.items()}

        if periodic_normalization:
            return self._periodic_observation_space_limits(low_limit, high_limit)

        return low_limit, high_limit

    def _periodic_observation_space_limits(
        self, low_limit: Mapping[str, float], high_limit: Mapping[str, float],
    ) -> Tuple[Mapping[str, float], Mapping[str, float]]:
        """Return the limits with those of each cyclic observation replaced by the limits of its cosine and sine.

        `low_limit` and `high_limit` are the limits that :py:meth:`estimate_observation_space_limits` returns without
        periodic normalization. The order of the observations is kept.
        """

        periodic_observations = self.get_periodic_observation_metadata()
        periodic_low_limit, periodic_high_limit = {}, {}
        delta = self.observation_space_limit_delta

        for key, low in low_limit.items():
            if key not in periodic_observations:
                periodic_low_limit[key], periodic_high_limit[key] = low, high_limit[key]
                continue

            values = list(periodic_observations[key])
            x_sin, x_cos = PeriodicNormalization(self.periodic_cycle_length(values)) * np.array(values)

            for suffix, x in (('cos', x_cos), ('sin', x_sin)):
                periodic_low_limit[f'{key}_{suffix}'] = self._series_bound(x, upper=False) - delta
                periodic_high_limit[f'{key}_{suffix}'] = self._series_bound(x, upper=True) + delta

        return periodic_low_limit, periodic_high_limit
    
    def _get_observation_space_limits_data(self) -> Mapping[str, List[Union[float, int]]]:
        # The limits come from the simulation window, not from the whole dataset: two environments on different
        # windows of the same data can normalise the same value differently. Share one window to compare them.
        data = {
            **{k.lstrip('_'): self.energy_simulation.__getattr__(
                k.lstrip('_'), 
                start_time_step=self.episode_tracker.simulation_start_time_step, 
                end_time_step=self.episode_tracker.simulation_end_time_step
            ) for k in vars(self.energy_simulation) if k.startswith('_') and not k.endswith('_without_control')},
            'solar_generation':self._pv_generation_to_control_step(self.energy_simulation.__getattr__(
                'solar_generation', 
                start_time_step=self.episode_tracker.simulation_start_time_step, 
                end_time_step=self.episode_tracker.simulation_end_time_step
            )),
            **{k.lstrip('_'): self.weather.__getattr__(
                k.lstrip('_'), 
                start_time_step=self.episode_tracker.simulation_start_time_step, 
                end_time_step=self.episode_tracker.simulation_end_time_step
            ) for k in vars(self.weather) if k.startswith('_')},
            **{k.lstrip('_'): self.carbon_intensity.__getattr__(
                k.lstrip('_'), 
                start_time_step=self.episode_tracker.simulation_start_time_step, 
                end_time_step=self.episode_tracker.simulation_end_time_step
            ) for k in vars(self.carbon_intensity) if k.startswith('_')},
            **{k.lstrip('_'): self.pricing.__getattr__(
                k.lstrip('_'), 
                start_time_step=self.episode_tracker.simulation_start_time_step, 
                end_time_step=self.episode_tracker.simulation_end_time_step
            ) for k in vars(self.pricing) if k.startswith('_')},
        }

        timesteps = self.episode_tracker.simulation_time_steps
        if getattr(self, '_charging_constraints_enabled', False):
            total_charger_power_kw = 0.0
            total_charger_power_kw += sum(getattr(charger, 'max_charging_power', 0.0) or 0.0 for charger in self.electric_vehicle_chargers)
            total_charger_power_kw += sum(getattr(charger, 'max_discharging_power', 0.0) or 0.0 for charger in self.electric_vehicle_chargers)
            total_storage_power_kw = float(getattr(self.electrical_storage, 'nominal_power', 0.0) or 0.0)
            control_margin_kw = total_charger_power_kw + total_storage_power_kw

            step_seconds = max(float(self.seconds_per_time_step), 1.0e-9)
            ratio = 1.0 if self.time_step_ratio in (None, 0) else float(self.time_step_ratio)

            def _energy_series_to_power_kw(values, *, already_control_step: bool = False):
                values = np.asarray(values, dtype='float64')
                if values.size == 0:
                    values = np.asarray([0.0], dtype='float64')
                if not already_control_step:
                    values = values * ratio
                return values * (3600.0 / step_seconds)

            non_shiftable_power_kw = _energy_series_to_power_kw(data.get('non_shiftable_load', np.zeros(timesteps)))
            solar_power_kw = -_energy_series_to_power_kw(
                data.get('solar_generation', np.zeros(timesteps)),
                already_control_step=True,
            )
            fixed_base_power_kw = non_shiftable_power_kw + solar_power_kw
            base_power_min_kw = self._series_bound(fixed_base_power_kw, upper=False)
            base_power_max_kw = self._series_bound(fixed_base_power_kw, upper=True)
            base_power_max_kw += float(getattr(self.cooling_device, 'nominal_power', 0.0) or 0.0)
            base_power_max_kw += float(getattr(self.heating_device, 'nominal_power', 0.0) or 0.0)
            base_power_max_kw += float(getattr(self.dhw_device, 'nominal_power', 0.0) or 0.0)
            try:
                base_power_max_kw += max(float(self._deferrable_power_observation_high_limit()), 0.0)
            except Exception:
                pass
            base_power_max_kw += sum(float(getattr(e, 'normal_power', 0.0) or 0.0) for e in self.escalators or [])

            def _headroom_bounds(limit, *, export: bool = False, limit_low=None, phase: bool = False):
                limit = float(limit)
                limit_low = limit if limit_low is None else float(limit_low)
                if getattr(self, '_electrical_service_enabled', False):
                    # At t = 0 headroom starts at the declared electrical limits (base power = 0),
                    # and phases or outages can also carry zero base power, so include 0.0.
                    min_total_kw = min(base_power_min_kw - control_margin_kw, 0.0)
                    max_total_kw = max(base_power_max_kw + control_margin_kw, 0.0)
                    if export:
                        bounds = [limit_low + min_total_kw, limit + max_total_kw]
                    else:
                        bounds = [limit_low - max_total_kw, limit - min_total_kw]
                    if getattr(self, 'simulate_power_outage', False):
                        bounds.append(0.0)
                    return np.array([min(bounds), max(bounds)], dtype='float64')

                return np.array([0.0, limit], dtype='float64')

            available_limits_kw = grid_availability.simulation_limits_kw(self)

            if available_limits_kw is not None:
                data[grid_availability.OBSERVATION_NAME] = available_limits_kw

            if getattr(self, '_expose_charging_constraints', False):
                if available_limits_kw is not None:
                    data['charging_building_headroom_kw'] = _headroom_bounds(
                        self._series_bound(available_limits_kw, upper=True),
                        limit_low=self._series_bound(available_limits_kw, upper=False),
                    )
                elif self._building_charger_limit_kw is not None:
                    data['charging_building_headroom_kw'] = _headroom_bounds(self._building_charger_limit_kw)
                if getattr(self, '_electrical_service_enabled', False):
                    export_limit = self._electrical_service_limits.get('total', {}).get('export_kw')
                    if export_limit is not None:
                        data['charging_building_export_headroom_kw'] = _headroom_bounds(export_limit, export=True)
                for phase in self._phase_limits:
                    import_limit = phase.get('import_kw')
                    if import_limit is not None:
                        key = f"charging_phase_{phase['name']}_headroom_kw"
                        data[key] = _headroom_bounds(import_limit, phase=True)
                    if getattr(self, '_electrical_service_enabled', False):
                        export_limit = phase.get('export_kw')
                        if export_limit is not None:
                            key = f"charging_phase_{phase['name']}_export_headroom_kw"
                            data[key] = _headroom_bounds(export_limit, export=True, phase=True)

            max_violation_power_kw = (
                total_charger_power_kw
                + total_storage_power_kw
                + max(base_power_max_kw, 0.0)
                + max(-base_power_min_kw, 0.0)
            )
            max_violation_energy = power_kw_to_energy_kwh(max_violation_power_kw, self.seconds_per_time_step)
            data['charging_constraint_violation_kwh'] = np.array([0.0, max_violation_energy], dtype='float32')

            phase_one_hot_keys = getattr(self, '_phase_encoding_observation_keys', []) or []
            if phase_one_hot_keys:
                for key in phase_one_hot_keys:
                    data[key] = np.array([0.0, 1.0], dtype='float32')

        return data
    
    def estimate_action_space(self) -> spaces.Box:
        r"""Get estimate of action spaces.

        Find minimum and maximum possible values of all the actions, which can then be used by the RL agent to scale the selected actions.

        Returns
        -------
        action_space : spaces.Box
            Action low and high limits.

        Notes
        -----
        Thermal storage actions (`cooling_storage`, `heating_storage`, `dhw_storage`) are expressed as a
        fraction of tank thermal capacity per hour. Their upper bound is set from the charging device's
        maximum thermal output power over the simulation window divided by tank capacity (capped at `1.0`
        unless the tank explicitly declares `max_input_power > capacity`, in which case the high-C buffer
        tank cap is lifted to `max_charge_power / capacity`), and their lower bound from the peak thermal
        demand power divided by tank capacity (capped at `1.0` unless the tank explicitly declares
        `max_output_power > capacity`, in which case it is lifted to `max_discharge_power / capacity`).
        For dynamic buildings whose HVAC device action controls space demand, the lower bound also allows
        discharging up to the device's maximum thermal output.
        """

        low_limit, high_limit = [], []
        thermal_storage_specs = {
            'cooling_storage': (
                self.cooling_storage,
                self.cooling_device,
                'cooling_demand',
                False,
                ('cooling_device', 'cooling_or_heating_device'),
            ),
            'heating_storage': (
                self.heating_storage,
                self.heating_device,
                'heating_demand',
                True,
                ('heating_device', 'cooling_or_heating_device'),
            ),
            'dhw_storage': (
                self.dhw_storage,
                self.dhw_device,
                'dhw_demand',
                True,
                (),
            ),
        }
        outdoor_temperature = None
        step_hours = max(max(as_float(self.seconds_per_time_step), 0.0) / 3600.0, ZERO_DIVISION_PLACEHOLDER)

        for key in self.active_actions:
            if key == 'cooling_or_heating_device':
                if self.cooling_device.nominal_power > ZERO_DIVISION_PLACEHOLDER:
                    low_limit.append(-1.0)

                else:
                    low_limit.append(0.0)

                if self.heating_device.nominal_power > ZERO_DIVISION_PLACEHOLDER:
                    high_limit.append(1.0)

                else:
                    high_limit.append(0.0)

            elif key in ['cooling_device', 'heating_device']:
                low_limit.append(0.0)
                high_limit.append(1.0)

            elif 'electric_vehicle_storage' in key:
                if self.electric_vehicle_chargers is not None:
                    for c in self.electric_vehicle_chargers:
                        if key == f'electric_vehicle_storage_{c.charger_id}':
                            discharging_limit = 0 if c.max_discharging_power == 0 else -1
                            high_limit.append(1.0)  # For discharging limit
                            low_limit.append(discharging_limit)  # For charging limit
            
            elif key.startswith('deferrable_appliance_'):
                low_limit.append(0.0)
                high_limit.append(1.0)

            elif key.startswith('escalator_'):
                low_limit.append(0.0)
                high_limit.append(1.0)

            elif key == 'market_bid_quantity' or key.startswith('market_bid_quantity_'):
                low_limit.append(-1.0)
                high_limit.append(1.0)

            elif key == 'market_bid_price' or key.startswith('market_bid_price_'):
                low_limit.append(0.0)
                high_limit.append(1.0)

            elif key == 'electrical_storage':
                low_limit.append(-1.0)
                high_limit.append(1.0)

            elif key in thermal_storage_specs:
                storage, device, demand_key, heating, dynamic_actions = thermal_storage_specs[key]
                raw_capacity = as_float(storage.capacity)
                capacity = raw_capacity if np.isfinite(raw_capacity) else 0.0
                raw_nominal_power = as_float(getattr(device, 'nominal_power', 0.0))
                nominal_power = max(raw_nominal_power, 0.0) if np.isfinite(raw_nominal_power) else 0.0

                if isinstance(device, HeatPump):
                    if outdoor_temperature is None:
                        outdoor_temperature = self.weather.__getattr__(
                            'outdoor_dry_bulb_temperature',
                            start_time_step=self.episode_tracker.simulation_start_time_step,
                            end_time_step=self.episode_tracker.simulation_end_time_step,
                        )
                    cop = np.atleast_1d(np.asarray(device.get_cop(outdoor_temperature, heating), dtype='float64'))
                    max_cop = max(self._series_bound(cop, upper=True), 0.0)
                    device_max_thermal_power = nominal_power * max_cop
                else:
                    efficiency = as_float(getattr(device, 'efficiency', 1.0))
                    device_max_thermal_power = nominal_power * max(efficiency if np.isfinite(efficiency) else 1.0, 0.0)

                max_charge_power = device_max_thermal_power
                raw_max_input = getattr(storage, 'max_input_power', None)
                has_high_c_charge = False
                if raw_max_input is not None:
                    max_input = as_float(raw_max_input)
                    if np.isfinite(max_input):
                        max_charge_power = min(max_charge_power, max(max_input, 0.0))
                        has_high_c_charge = capacity > ZERO_DIVISION_PLACEHOLDER and max_input > capacity

                demand_series = self.energy_simulation.__getattr__(
                    demand_key,
                    start_time_step=self.episode_tracker.simulation_start_time_step,
                    end_time_step=self.episode_tracker.simulation_end_time_step,
                )
                peak_demand_dataset = max(self._series_bound(demand_series, upper=True), 0.0)
                max_discharge_power = as_float(self._dataset_energy_to_control_step(peak_demand_dataset)) / step_hours

                if (
                    dynamic_actions
                    and isinstance(self, DynamicsBuilding)
                    and not getattr(self, 'ignore_dynamics', True)
                    and any(a in self.active_actions for a in dynamic_actions)
                ):
                    max_discharge_power = max(max_discharge_power, device_max_thermal_power)

                raw_max_output = getattr(storage, 'max_output_power', None)
                has_high_c_discharge = False
                if raw_max_output is not None:
                    max_output = as_float(raw_max_output)
                    if np.isfinite(max_output):
                        max_discharge_power = min(max_discharge_power, max(max_output, 0.0))
                        has_high_c_discharge = capacity > ZERO_DIVISION_PLACEHOLDER and max_output > capacity

                denom = max(capacity, ZERO_DIVISION_PLACEHOLDER)
                charge_ratio = max(max_charge_power, 0.0) / denom
                discharge_ratio = max(max_discharge_power, 0.0) / denom
                charge_limit = charge_ratio if has_high_c_charge else min(charge_ratio, 1.0)
                discharge_limit = discharge_ratio if has_high_c_discharge else min(discharge_ratio, 1.0)
                low_limit.append(-discharge_limit)
                high_limit.append(charge_limit)

            else:
                raise Exception(f'Unknown action: {key}')

        return spaces.Box(low=np.array(low_limit, dtype='float32'), high=np.array(high_limit, dtype='float32'),
                          dtype='float32')

    def autosize_cooling_device(self, **kwargs):
        """Autosize `cooling_device` `nominal_power` to minimum power needed to always meet `cooling_demand`.
        
        Other Parameters
        ----------------
        **kwargs : dict
            Other keyword arguments parsed to `cooling_device` `autosize` function.
        """

        demand = self.energy_simulation.__getattr__(
            'cooling_demand',
            start_time_step=self.episode_tracker.simulation_start_time_step,
            end_time_step=self.episode_tracker.simulation_end_time_step
        )
        temperature = self.weather.__getattr__(
            'outdoor_dry_bulb_temperature',
            start_time_step=self.episode_tracker.simulation_start_time_step,
            end_time_step=self.episode_tracker.simulation_end_time_step
        )
        self.cooling_device.nominal_power = self.cooling_device.autosize(temperature, cooling_demand=demand, **kwargs)

    def autosize_heating_device(self, **kwargs):
        """Autosize `heating_device` `nominal_power` to minimum power needed to always meet `heating_demand`.
        
        Other Parameters
        ----------------
        **kwargs : dict
            Other keyword arguments parsed to `heating_device` `autosize` function.
        """

        demand = self.energy_simulation.__getattr__(
            'heating_demand',
            start_time_step=self.episode_tracker.simulation_start_time_step,
            end_time_step=self.episode_tracker.simulation_end_time_step
        )
        temperature = self.weather.__getattr__(
            'outdoor_dry_bulb_temperature',
            start_time_step=self.episode_tracker.simulation_start_time_step,
            end_time_step=self.episode_tracker.simulation_end_time_step
        )

        if isinstance(self.heating_device, HeatPump):
            self.heating_device.nominal_power = self.heating_device.autosize(temperature, heating_demand=demand, **kwargs)

        else:
            self.heating_device.nominal_power = self.heating_device.autosize(demand, **kwargs)

    def autosize_dhw_device(self, **kwargs):
        """Autosize `dhw_device` `nominal_power` to minimum power needed to always meet `dhw_demand`.
        
        Other Parameters
        ----------------
        **kwargs : dict
            Other keyword arguments parsed to `dhw_device` `autosize` function.
        """

        demand = self.energy_simulation.__getattr__(
            'dhw_demand',
            start_time_step=self.episode_tracker.simulation_start_time_step,
            end_time_step=self.episode_tracker.simulation_end_time_step
        )
        temperature = self.weather.__getattr__(
            'outdoor_dry_bulb_temperature',
            start_time_step=self.episode_tracker.simulation_start_time_step,
            end_time_step=self.episode_tracker.simulation_end_time_step
        )

        if isinstance(self.dhw_device, HeatPump):
            self.dhw_device.nominal_power = self.dhw_device.autosize(temperature, heating_demand=demand, **kwargs)

        else:
            self.dhw_device.nominal_power = self.dhw_device.autosize(demand, **kwargs)

    def autosize_cooling_storage(self, **kwargs):
        """Autosize `cooling_storage` `capacity` to minimum capacity needed to always meet `cooling_demand`.
        
        Other Parameters
        ----------------
        **kwargs : dict
            Other keyword arguments parsed to `cooling_storage` `autosize` function.
        """

        demand = self.energy_simulation.__getattr__(
            'cooling_demand',
            start_time_step=self.episode_tracker.simulation_start_time_step,
            end_time_step=self.episode_tracker.simulation_end_time_step
        )
        self.cooling_storage.capacity = self.cooling_storage.autosize(demand, **kwargs)

    def autosize_heating_storage(self, **kwargs):
        """Autosize `heating_storage` `capacity` to minimum capacity needed to always meet `heating_demand`.
        
        Other Parameters
        ----------------
        **kwargs : dict
            Other keyword arguments parsed to `heating_storage` `autosize` function.
        """

        demand = self.energy_simulation.__getattr__(
            'heating_demand',
            start_time_step=self.episode_tracker.simulation_start_time_step,
            end_time_step=self.episode_tracker.simulation_end_time_step
        )
        self.heating_storage.capacity = self.heating_storage.autosize(demand, **kwargs)

    def autosize_dhw_storage(self, **kwargs):
        """Autosize `dhw_storage` `capacity` to minimum capacity needed to always meet `dhw_demand`.
        
        Other Parameters
        ----------------
        **kwargs : dict
            Other keyword arguments parsed to `dhw_storage` `autosize` function.
        """

        demand = self.energy_simulation.__getattr__(
            'dhw_demand',
            start_time_step=self.episode_tracker.simulation_start_time_step,
            end_time_step=self.episode_tracker.simulation_end_time_step
        )
        self.dhw_storage.capacity = self.dhw_storage.autosize(demand, **kwargs)

    def autosize_electrical_storage(self, **kwargs):
        """Autosize `electrical_storage` `capacity`, `nominal_power`, `depth_of_discharge`, `efficiency`, 
        `loss_coefficient`, and `capacity_loss_coefficient` to meet an estimated average peak demand.
        
        Other Parameters
        ----------------
        **kwargs : dict
            Other keyword arguments parsed to `electrical_storage` `autosize` function.
        """

        demand = pd.DataFrame(self._estimate_baseline_electricity_consumption(), columns=['value'])
        demand['day'] = (demand.index * self.seconds_per_time_step // (24 * 3600)).astype(int)
        demand = demand.groupby('day')['value'].max().mean()

        storage = self.electrical_storage
        capacity, nominal_power, depth_of_discharge, efficiency, loss_coefficient, capacity_loss_coefficient = \
            storage.autosize(demand, **kwargs)
        # Same assignment order as before, so random defaults for missing datasheet values are unchanged.
        storage.capacity = capacity
        storage.nominal_power = nominal_power
        storage.depth_of_discharge = depth_of_discharge

        # A plain `efficiency` assignment is lost at reset and ignored by the power-efficiency curve
        # that sets the simulated efficiency, so the datasheet value never took effect.
        if hasattr(storage, 'set_rated_efficiency'):
            storage.set_rated_efficiency(efficiency)
        else:
            storage.efficiency = efficiency

        storage.loss_coefficient = loss_coefficient
        storage.capacity_loss_coefficient = capacity_loss_coefficient

    def autosize_pv(self, **kwargs):
        """Autosize `pv` `nominal_power` and set `energy_simulation.solar_generation` using sampled PV data from
        LBNL's Tracking The Sun dataset.
        
        Other Parameters
        ----------------
        **kwargs : dict
            Other keyword arguments parsed to `electrical_storage` `autosize` function.
        """

        demand = pd.DataFrame(self._estimate_baseline_electricity_consumption(), columns=['value'])

        # The PVWatts yield is for a full year, so the window's demand is scaled to one year.
        # A one-year window is unchanged; a shorter one does not give a smaller array.
        rows_per_year = max(int(round(365.0 * 24.0 / self._dataset_step_hours())), 1)
        demand = float(demand['value'].sum()) * (rows_per_year / len(demand))

        epw_filepath = kwargs.pop('epw_filepath')
        self.pv.nominal_power, solar_generation = self.pv.autosize(demand, epw_filepath, **kwargs)
        self.pv.generation_mode = 'per_kw'

        solar_generation = self._hourly_profile_to_dataset_resolution(
            solar_generation, len(self.energy_simulation.solar_generation))

        self.energy_simulation.__setattr__('solar_generation', np.array(solar_generation, dtype='float32'))

    def _hourly_profile_to_dataset_resolution(self, profile: Iterable[float], rows: int) -> np.ndarray:
        """Resample an hourly power profile, such as the PVWatts output in [W/kW], to the dataset steps.

        Each hourly value is an average power, so a sub-hourly step repeats it and a multi-hour step
        averages the hours it spans. The result is repeated or truncated to `rows` values when the
        dataset does not cover exactly the profile's period. An hourly profile on an hourly dataset of
        the same length is returned unchanged.
        """

        profile = np.asarray(profile)
        step_hours = self._dataset_step_hours()
        steps_per_hour = 1.0 / step_hours

        if abs(steps_per_hour - round(steps_per_hour)) < 1.0e-9 and round(steps_per_hour) > 1:
            profile = np.repeat(profile, int(round(steps_per_hour)))
        elif abs(step_hours - round(step_hours)) < 1.0e-9 and round(step_hours) > 1:
            hours = int(round(step_hours))
            usable = (len(profile) // hours) * hours
            profile = profile[:usable].reshape(-1, hours).mean(axis=1)
        elif abs(step_hours - 1.0) >= 1.0e-9:
            # A step that neither divides nor is a multiple of an hour: sample the hour each step starts in.
            hour_index = (np.arange(int(np.ceil(len(profile) / step_hours))) * step_hours).astype(int)
            profile = profile[hour_index[hour_index < len(profile)]]

        if rows > 0 and len(profile) != rows:
            profile = np.resize(profile, rows)

        return profile

    def _estimate_baseline_electricity_consumption(self) -> np.ndarray:
        """Returns estimated baseline electricity consumption time series for entire simulation period.
        
        The estimate is the sum of estimated cooling, heating, domestic hot water and non-shiftable 
        load consumption without storage and self-generation flexibility.

        Returns
        -------
        baseline_electricity_consumption: np.ndarray
            Estimate time series for simulation period which may be equal to or longer than the current
            episode's number of time steps.
        """

        cooling_demand = self.energy_simulation.__getattr__(
            'cooling_demand',
            start_time_step=self.episode_tracker.simulation_start_time_step,
            end_time_step=self.episode_tracker.simulation_end_time_step
        )
        heating_demand = self.energy_simulation.__getattr__(
            'heating_demand',
            start_time_step=self.episode_tracker.simulation_start_time_step,
            end_time_step=self.episode_tracker.simulation_end_time_step
        )
        dhw_demand = self.energy_simulation.__getattr__(
            'dhw_demand',
            start_time_step=self.episode_tracker.simulation_start_time_step,
            end_time_step=self.episode_tracker.simulation_end_time_step
        )
        non_shiftable_electricity_consumption = self.energy_simulation.__getattr__(
            'non_shiftable_load',
            start_time_step=self.episode_tracker.simulation_start_time_step,
            end_time_step=self.episode_tracker.simulation_end_time_step
        )
        outdoor_dry_bulb_temperature = self.weather.__getattr__(
            'outdoor_dry_bulb_temperature',
            start_time_step=self.episode_tracker.simulation_start_time_step,
            end_time_step=self.episode_tracker.simulation_end_time_step
        )
        cooling_electricity_consumption = self.cooling_device.get_input_power(cooling_demand, outdoor_dry_bulb_temperature, heating=False)

        if isinstance(self.heating_device, HeatPump):
            heating_electricity_consumption = self.heating_device.get_input_power(heating_demand, outdoor_dry_bulb_temperature, heating=True)

        else:
            heating_electricity_consumption = self.heating_device.get_input_power(heating_demand)

        if isinstance(self.dhw_device, HeatPump):
            dhw_electricity_consumption = self.dhw_device.get_input_power(dhw_demand, outdoor_dry_bulb_temperature, heating=True)

        else:
            dhw_electricity_consumption = self.dhw_device.get_input_power(dhw_demand)

        electricity_consumption = cooling_electricity_consumption \
            + heating_electricity_consumption \
                + dhw_electricity_consumption \
                    + non_shiftable_electricity_consumption

        return electricity_consumption

    def next_time_step(self):
        r"""Advance all energy storage and electric devices and, PV to next `time_step`."""

        for dev in {
            id(d): d
            for d in (self.cooling_device, self.heating_device, self.dhw_device)
            if d is not None
        }.values():
            dev.next_time_step()
        self.non_shiftable_load_device.next_time_step()
        self.cooling_storage.next_time_step()
        self.heating_storage.next_time_step()
        self.dhw_storage.next_time_step()
        self.electrical_storage.next_time_step()
        self.pv.next_time_step()


        if self.electric_vehicle_chargers is not None:
            for c in self.electric_vehicle_chargers:
                c.next_time_step()

        for appliance in self.deferrable_appliances or []:
            appliance.next_time_step()

        for escalator in self.escalators or []:
            escalator.next_time_step()

        super().next_time_step()

    def reset(self):
        r"""Reset `Building` to initial state."""

        # object reset
        super().reset()
        self._archived_storage_electricity = None
        self._archived_storage_energy_balance = None
        # Row of the agent-facing terminal observation; set by the runtime after the last transition.
        self._terminal_observation_time_step = None
        # End uses whose device shortfall has been reported this episode.
        self.__demand_limit_warnings = set()
        self.cooling_storage.reset()
        self.heating_storage.reset()
        self.dhw_storage.reset()
        self.electrical_storage.reset()
        for dev in {
            id(d): d
            for d in (self.cooling_device, self.heating_device, self.dhw_device)
            if d is not None
        }.values():
            dev.reset()
        self.non_shiftable_load_device.reset()
        self.pv.reset()

        self._had_electric_vehicle_chargers = bool(self.electric_vehicle_chargers)
        if self.electric_vehicle_chargers is not None:
            for c in self.electric_vehicle_chargers:
                c.reset()
        else:
            pass

        for appliance in self.deferrable_appliances or []:
            appliance.reset()

        for escalator in self.escalators or []:
            escalator.reset()

        # variable reset
        self.reset_dynamic_variables()
        self.reset_data_sets()
        self._refresh_observation_source_cache()
        self.__solar_generation = self._pv_generation_to_control_step(self.energy_simulation.solar_generation) * -1
        self.__energy_from_cooling_device = self.energy_simulation.cooling_demand.copy()
        self.__energy_from_heating_device = self.energy_simulation.heating_demand.copy()
        self.__energy_from_dhw_device = self.energy_simulation.dhw_demand.copy()
        self.__energy_to_non_shiftable_load = self.energy_simulation.non_shiftable_load.copy()
        self.__pv_curtailment = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.__net_electricity_consumption = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.__net_electricity_consumption_emission = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.__net_electricity_consumption_cost = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.__power_outage_signal = self.reset_power_outage_signal()
        self.__chargers_electricity_consumption = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.__deferrable_appliances_electricity_consumption = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.__escalators_electricity_consumption = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.action_feedback_electrical_storage_requested_action_normalized = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.action_feedback_electrical_storage_limited_action_normalized = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.action_feedback_electrical_storage_requested_power_kw = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
        self.action_feedback_electrical_storage_limited_power_kw = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')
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
                f'action_feedback_electrical_storage_clip_reason_{reason}',
                np.zeros(self.episode_tracker.episode_time_steps, dtype=bool),
            )
        self._set_default_charging_headroom()
        self._reset_charging_constraint_histories()

    def reset_power_outage_signal(self) -> np.ndarray:
        """Resets power outage signal time series.
        
        Resets to zeros if `simulate_power_outage` is `False` otherwise, resets to a stochastic time series 
        if `stochastic_power_outage` is `True` or the  time series defined in `energy_simulation.power_outage`.

        Returns
        -------
        power_outage_signal: np.ndarray
            Power outage signal time series.
        """

        power_outage_signal = np.zeros(self.episode_tracker.episode_time_steps, dtype='float32')

        if self.simulate_power_outage:
            if self.stochastic_power_outage:
                model = self.stochastic_power_outage_model
                tracker = self.episode_tracker
                if isinstance(model, PowerOutage):
                    seed = tracker.episode_random_seed
                    namespace = getattr(self, 'random_stream_namespace', None)
                    model._set_episode_seed(
                        self.random_seed if seed is None else seed,
                        # The environment's stream namespace keeps the outages of two communities apart.
                        self.name if namespace is None else [self.name, *random_streams.namespace_parts(namespace)],
                        tracker.episode_start_time_step, tracker.episode_end_time_step,
                        random_stream_version=self.random_stream_version,
                        random_stream_episode=tracker.random_stream_episode,
                        calendar=self.energy_simulation,
                    )

                power_outage_signal = model.get_signals(
                    self.episode_tracker.episode_time_steps,
                    seconds_per_time_step=self.seconds_per_time_step,
                    weather=self.weather
                )

            else:
                power_outage_signal = self.energy_simulation.power_outage.copy()

            power_outage_signal = validate_power_outage_signal(
                power_outage_signal, source=f'{self.name}.power_outage_signal',
            )

        else:
            pass

        return power_outage_signal

    def reset_dynamic_variables(self):
        """Resets data file variables that change during control to their initial values."""

        pass

    def reset_data_sets(self):
        """Resets time series data `start_time_step` and `end_time_step` with respect to current episode's time step settings."""

        start_time_step = self.episode_tracker.episode_start_time_step
        end_time_step = self.episode_tracker.episode_end_time_step

        def set_data_window(data, default_start, default_end):
            offset = int(getattr(data, 'time_step_offset', 0) or 0)
            data.start_time_step = default_start - offset
            data.end_time_step = default_end - offset

        set_data_window(self.energy_simulation, start_time_step, end_time_step)
        set_data_window(self.weather, start_time_step, end_time_step)
        set_data_window(self.pricing, start_time_step, end_time_step)
        set_data_window(self.carbon_intensity, start_time_step, end_time_step)

        for charger in self.electric_vehicle_chargers or []:
            set_data_window(charger.charger_simulation, start_time_step, end_time_step)

        for escalator in self.escalators or []:
            set_data_window(escalator.escalator_simulation, start_time_step, end_time_step)

        if getattr(self, '_available_grid_power', None) is not None:
            set_data_window(self._available_grid_power.data, start_time_step, end_time_step)

        # Deferrable appliance schedules use global time-step indices and are sparse,
        # so no dense data-window adjustment is needed here.

    def update_variables(self):
        """Update cooling, heating, dhw and net electricity consumption as well as net electricity consumption cost and carbon emissions."""

        if self.time_step == 0:
            temperature = self.weather.outdoor_dry_bulb_temperature[self.time_step]

            # cooling electricity consumption
            # `energy_from_*_device` is already net of storage discharge, so only storage charging adds
            # device output here; adding a negative balance would subtract the discharge twice.
            cooling_demand = self._dataset_energy_to_control_step(
                self.__energy_from_cooling_device[self.time_step]
            ) + max(float(self.cooling_storage.energy_balance[self.time_step]), 0.0)
            cooling_electricity_consumption = max(0.0, float(self.cooling_device.get_input_power(cooling_demand, temperature, heating=False)))

            # heating electricity consumption
            heating_demand = self._dataset_energy_to_control_step(
                self.__energy_from_heating_device[self.time_step]
            ) + max(float(self.heating_storage.energy_balance[self.time_step]), 0.0)

            if isinstance(self.heating_device, HeatPump):
                heating_electricity_consumption = max(0.0, float(self.heating_device.get_input_power(heating_demand, temperature, heating=True)))
            else:
                heating_electricity_consumption = max(0.0, float(self.heating_device.get_input_power(heating_demand)))

            # dhw electricity consumption
            dhw_demand = self._dataset_energy_to_control_step(
                self.__energy_from_dhw_device[self.time_step]
            ) + max(float(self.dhw_storage.energy_balance[self.time_step]), 0.0)

            if isinstance(self.dhw_device, HeatPump):
                dhw_electricity_consumption = max(0.0, float(self.dhw_device.get_input_power(dhw_demand, temperature, heating=True)))
            else:
                dhw_electricity_consumption = max(0.0, float(self.dhw_device.get_input_power(dhw_demand)))

            device_loads = {}
            for dev, val in (
                (self.cooling_device, cooling_electricity_consumption),
                (self.heating_device, heating_electricity_consumption),
                (self.dhw_device, dhw_electricity_consumption),
            ):
                dev_id = id(dev)
                device_loads[dev_id] = (dev, device_loads.get(dev_id, (dev, 0.0))[1] + val)
            for dev, total_val in device_loads.values():
                dev.set_electricity_consumption(total_val)

            # non shiftable load electricity consumption
            non_shiftable_load_electricity_consumption = self._dataset_energy_to_control_step(
                self.__energy_to_non_shiftable_load[self.time_step]
            )
            self.non_shiftable_load_device.set_electricity_consumption(non_shiftable_load_electricity_consumption)
            self._clip_outage_electric_loads_to_local_supply()

            # electrical storage
            # NOTE:
            # `Battery.charge(...)` already updates electrical storage electricity consumption
            # at the current control step. Re-applying it here causes double counting at t=0.
            # Keep this branch intentionally no-op for electrical storage to preserve a single
            # source of truth in the storage model update path.

        else:
            pass

        building_chargers_total_electricity_consumption = 0

        if self.electric_vehicle_chargers is not None:

            for c in self.electric_vehicle_chargers:
                # include charger electricity consumption for current timestep
                building_chargers_total_electricity_consumption = (
                    building_chargers_total_electricity_consumption + float(c.electricity_consumption[self.time_step])
                )
        else:
            pass

        self.__chargers_electricity_consumption[self.time_step] = building_chargers_total_electricity_consumption

        building_deferrable_appliances_total_electricity_consumption = 0.0
        for appliance in self.deferrable_appliances or []:
            building_deferrable_appliances_total_electricity_consumption += float(appliance.electricity_consumption_at(self.time_step))

        self.__deferrable_appliances_electricity_consumption[self.time_step] = building_deferrable_appliances_total_electricity_consumption

        building_escalators_total_electricity_consumption = 0.0
        for escalator in self.escalators or []:
            building_escalators_total_electricity_consumption += float(escalator.electricity_consumption_at(self.time_step))

        self.__escalators_electricity_consumption[self.time_step] = building_escalators_total_electricity_consumption

        t = self.time_step
        cd = self.cooling_device
        hd = self.heating_device
        dd = self.dhw_device
        thermal_elec = cd.electricity_consumption_at(t)
        if hd is not cd:
            thermal_elec = thermal_elec + hd.electricity_consumption_at(t)
        if dd is not cd and dd is not hd:
            thermal_elec = thermal_elec + dd.electricity_consumption_at(t)
        devices_electricity_consumption = (
            thermal_elec
            + self.non_shiftable_load_device.electricity_consumption_at(t)
            + self.electrical_storage.electricity_consumption_at(t)
        )

        # A disconnected surplus is curtailed, not useful consumption. Keep
        # available PV unchanged and report the rejected energy explicitly.
        served = (devices_electricity_consumption
                  + self.__chargers_electricity_consumption[self.time_step]
                  + self.__deferrable_appliances_electricity_consumption[self.time_step]
                  + self.__escalators_electricity_consumption[self.time_step])
        self.__pv_curtailment[self.time_step] = max(-self.solar_generation[self.time_step] - served, 0.0) if self.power_outage else 0.0

        # net electricity consumption
        net_electricity_consumption = 0.0

        if not self.power_outage:
            net_electricity_consumption = devices_electricity_consumption \
                                                        + self.solar_generation[self.time_step] \
                                                                + self.__chargers_electricity_consumption[self.time_step] \
                                                                + self.__deferrable_appliances_electricity_consumption[self.time_step] \
                                                                + self.__escalators_electricity_consumption[self.time_step]
        else:
            pass

        self.__net_electricity_consumption[self.time_step] = net_electricity_consumption

        # net electriciy consumption cost
        self.__net_electricity_consumption_cost[self.time_step] = (
            as_float(max(net_electricity_consumption, 0.0))
            * float(self.pricing.electricity_pricing[self.time_step])
        )

        # net electriciy consumption emission
        self.__net_electricity_consumption_emission[self.time_step] = max(0.0, net_electricity_consumption*self.carbon_intensity.carbon_intensity[self.time_step])

        # Record the electrical-service state from the settled import (#230).
        self._ops_service.record_settled_electrical_service_state()

    def set_net_electricity_consumption_cost(self, value: float, time_step: int = None):
        """Override net electricity consumption cost at a given time step."""

        idx = self.time_step if time_step is None else int(time_step)
        self.__net_electricity_consumption_cost[idx] = float(value)

    def __str__(self) -> str:
        """
        Return a text representation of the current state.
        """
        return str(self.as_dict())

    def as_dict(self) -> dict:
        """
        Return a dictionary representation of the current state for use in rendering or logging.
        """
        return {
            "Net Electricity Consumption-kWh": f"{self.net_electricity_consumption[self.time_step]}",
            "Non-shiftable Load-kWh": f"{self.non_shiftable_load[self.time_step]}",
            "Non-shiftable Load Electricity Consumption-kWh": f"{self.non_shiftable_load_electricity_consumption[self.time_step]}",
            "Energy Production from PV-kWh": f"{self.solar_generation[self.time_step]}",
        }

    def render_simulation_end_data(self) -> dict:
        """
        Return a dictionary containing all simulation data across all time steps.
        The returned dictionary is structured with the building name and, for each time step,
        a dictionary with the simulation data, including energy, weather, storage, and device information.

        Returns
        -------
        result : dict
            A JSON-like dictionary with the building name and per-time-step data.
        """
        if not hasattr(self, 'episode_tracker') or self.episode_tracker is None:
            raise AttributeError("Episode tracker is not initialized.")

        num_steps = self.episode_tracker.episode_time_steps  # Total number of time steps in the simulation

        result = {
            'name': self.name,
            'simulation_data': []
        }

        for t in range(num_steps):
            time_step_data = {
                'time_step': t,
                'name': self.name,
                'energy_simulation': {
                    'cooling_demand': self.energy_simulation.cooling_demand[t],
                    'heating_demand': self.energy_simulation.heating_demand[t],
                    'dhw_demand': self.energy_simulation.dhw_demand[t],
                    'solar_generation': self.energy_simulation.solar_generation[t],
                    'indoor_temperature': self.energy_simulation.indoor_dry_bulb_temperature[t],
                    'solar_generation': self.energy_simulation.solar_generation[t]
                },
                'weather': {
                    'outdoor_temperature': self.weather.outdoor_dry_bulb_temperature[t],
                    'direct_solar_irradiance': self.weather.direct_solar_irradiance[t]
                },
                'carbon_intensity': self.carbon_intensity.carbon_intensity[t] if self.carbon_intensity else None,
                'pricing': {
                    'electricity_price': self.pricing.electricity_pricing[t] if self.pricing else None,
                },
                'storage': {
                    'dhw_storage': {
                        'soc': self.dhw_storage.soc[t] if self.dhw_storage else None,
                        'capacity': self.dhw_storage.capacity if self.dhw_storage else None
                    },
                    'cooling_storage': {
                        'soc': self.cooling_storage.soc[t] if self.cooling_storage else None,
                        'capacity': self.cooling_storage.capacity if self.cooling_storage else None
                    },
                    'heating_storage': {
                        'soc': self.heating_storage.soc[t] if self.heating_storage else None,
                        'capacity': self.heating_storage.capacity if self.heating_storage else None
                    },
                    'electrical_storage': {
                        'soc': self.electrical_storage.soc[t] if self.electrical_storage else None,
                        'capacity': self.electrical_storage.capacity if self.electrical_storage else None
                    }
                },
                'devices': {
                    'dhw_device': {
                        'electricity_consumption': self.dhw_device.electricity_consumption[t] if self.dhw_device else None,
                        'nominal_power': self.dhw_device.nominal_power if self.dhw_device else None
                    },
                    'cooling_device': {
                        'electricity_consumption': self.cooling_device.electricity_consumption[t] if self.cooling_device else None,
                        'nominal_power': self.cooling_device.nominal_power if self.cooling_device else None
                    },
                    'heating_device': {
                        'electricity_consumption': self.heating_device.electricity_consumption[t] if self.heating_device else None,
                        'nominal_power': self.heating_device.nominal_power if self.heating_device else None
                    }
                },
                'pv': {
                    'power_generation': self.pv.electricity_consumption[t] if self.pv else None,
                    'nominal_power': self.pv.nominal_power if self.pv else None
                },
                'observations': self.observations(t) if hasattr(self, 'observations') else None
            }

            result['simulation_data'].append(time_step_data)

_BASE_COOLING_DEMAND = Building.cooling_demand
_BASE_HEATING_DEMAND = Building.heating_demand
_BASE_DHW_DEMAND = Building.dhw_demand
_BASE_NON_SHIFTABLE_LOAD = Building.non_shiftable_load
_BASE_ENERGY_SIMULATION = Building.energy_simulation
_BASE_ENERGY_FROM_STORAGE = Building._energy_from_storage
_BASE_UPDATE_COOLING_DEMAND = Building.update_cooling_demand
_BASE_UPDATE_HEATING_DEMAND = Building.update_heating_demand
_BASE_ACTIVE_ACTIONS = Building.active_actions
_BASE_ACTION_METADATA = Building.action_metadata


class DynamicsBuilding(Building):
    r"""Base class for temperature dynamic building.

    Parameters
    ----------
    *args: Any
        Positional arguments in :py:class:`citylearn.building.Building`.
    dynamics: 'Dynamics'
        Indoor dry-bulb temperature dynamics model.
    ignore_dynamics: bool, default: False
        Wether to simulate temperature dynamics at any time step.

    Other Parameters
    ----------------
    **kwargs : Any
        Other keyword arguments used to initialize :py:class:`citylearn.building.Building` super class.
    """

    def __init__(self, *args: Any, dynamics: 'Dynamics', ignore_dynamics: bool = None, **kwargs: Any):
        """Intialize `DynamicsBuilding`"""

        self.dynamics = dynamics
        self.ignore_dynamics = False if ignore_dynamics is None else ignore_dynamics
        super().__init__(*args, **kwargs)

    @property
    def simulate_dynamics(self) -> bool:
        """Whether to predict indoor dry-bulb temperature at current `time_step`."""

        return not self.ignore_dynamics

    @property
    def net_electricity_consumption_emission_without_storage_and_partial_load_and_pv(self) -> np.ndarray:
        """Carbon dioxide emmission from `net_electricity_consumption_without_storage_and_partial_load_pv` time series, in [kg_co2]."""

        return (
            self.carbon_intensity.carbon_intensity[0:self.time_step + 1]*\
                self.net_electricity_consumption_without_storage_and_partial_load_and_pv).clip(min=0)

    @property
    def net_electricity_consumption_cost_without_storage_and_partial_load_and_pv(self) -> np.ndarray:
        """net_electricity_consumption_without_storage_and_partial_load_and_pv` cost time series, in [$]."""

        return (
            self.pricing.electricity_pricing[0:self.time_step + 1]
            * np.clip(self.net_electricity_consumption_without_storage_and_partial_load_and_pv, 0.0, None)
        )

    @property
    def net_electricity_consumption_without_storage_and_partial_load_and_pv(self) -> np.ndarray:
        """Net electricity consumption in the absence of flexibility provided by storage devices, 
        partial load cooling and heating devices and self generation time series, in [kWh]. 
        
        Notes
        -----
        net_electricity_consumption_without_storage_and_partial_load_and_pv = 
        `net_electricity_consumption_without_storage_and_partial_load` - `solar_generation`
        """

        return self._without_grid_during_outage(self.net_electricity_consumption_without_storage_and_partial_load - self.solar_generation)

    @property
    def net_electricity_consumption_emission_without_storage_and_partial_load(self) -> np.ndarray:
        """Carbon dioxide emmission from `net_electricity_consumption_without_storage_and_partial_load` time series, in [kg_co2]."""

        return (
            self.carbon_intensity.carbon_intensity[0:self.time_step + 1]\
                *self.net_electricity_consumption_without_storage_and_partial_load).clip(min=0)

    @property
    def net_electricity_consumption_cost_without_storage_and_partial_load(self) -> np.ndarray:
        """`net_electricity_consumption_without_storage_and_partial_load` cost time series, in [$]."""

        return (
            self.pricing.electricity_pricing[0:self.time_step + 1]
            * np.clip(self.net_electricity_consumption_without_storage_and_partial_load, 0.0, None)
        )

    @property
    def net_electricity_consumption_without_storage_and_partial_load(self):
        """Net electricity consumption in the absence of flexibility provided by 
        storage devices and partial load cooling and heating devices time series, in [kWh]."""

        # cooling electricity consumption
        cooling_demand_difference = self.cooling_demand_without_partial_load - self.cooling_demand
        cooling_electricity_consumption_difference = self.cooling_device.get_input_power(
            cooling_demand_difference,
            self.weather.outdoor_dry_bulb_temperature[0:self.time_step + 1],
            heating=False
        )

        # heating electricity consumption
        heating_demand_difference = self.heating_demand_without_partial_load - self.heating_demand

        # Same per-step temperature series as cooling, and the heating device (not the dhw device).
        if isinstance(self.heating_device, HeatPump):
            heating_electricity_consumption_difference = self.heating_device.get_input_power(
                heating_demand_difference,
                self.weather.outdoor_dry_bulb_temperature[0:self.time_step + 1],
                heating=True
            )
        else:
            heating_electricity_consumption_difference = self.heating_device.get_input_power(heating_demand_difference)

        # The demand series are dataset-resolution kWh, so the device input energy for their difference is too;
        # convert it to control-step kWh like the device electricity in the rest of the baseline.
        partial_load_electricity_consumption = self._dataset_energy_to_control_step(np.sum([
            cooling_electricity_consumption_difference,
            heating_electricity_consumption_difference,
        ], axis=0))

        # net electricity consumption without storage and partial load
        return self._without_grid_during_outage(
            self.net_electricity_consumption_without_storage + partial_load_electricity_consumption
        )

    @property
    def heating_demand_without_partial_load(self) -> np.ndarray:
        """Total building space ideal heating demand time series in [kWh].
        
        This is the demand when heating_device is not controlled and always supplies ideal load.
        """

        return self.energy_simulation.heating_demand_without_control[0:self.time_step + 1]

    @property
    def cooling_demand_without_partial_load(self) -> np.ndarray:
        """Total building space ideal cooling demand time series in [kWh].
        
        This is the demand when cooling_device is not controlled and always supplies ideal load.
        """

        return self.energy_simulation.cooling_demand_without_control[0:self.time_step + 1]

    @property
    def indoor_dry_bulb_temperature_without_partial_load(self) -> np.ndarray:
        """Ideal load dry bulb temperature time series in [C].
        
        This is the temperature when cooling_device and heating_device
        are not controlled and always supply ideal load.
        """

        return self.energy_simulation.indoor_dry_bulb_temperature_without_control[0:self.time_step + 1]

    def apply_actions(self, **kwargs):
        super().apply_actions(**kwargs)
        self._update_dynamics_input()

        if self.simulate_dynamics:
            self.update_indoor_dry_bulb_temperature()
        else:
            pass

    def update_indoor_dry_bulb_temperature(self):
        raise NotImplementedError

    def get_dynamics_input(self):
        raise NotImplementedError

    def _update_dynamics_input(self):
        raise NotImplementedError

    def reset_dynamic_variables(self):
        """Resets data file variables that change during control to their initial values.
        
        Resets cooling demand, heating deamand and indoor temperature time series to their initial value
        at the beginning of an episode.

        Notes
        -----
        Called before the data window moves to the next episode, so it restores the whole window that was
        just simulated. Restoring only the next episode's length would leave controlled values behind when
        episode lengths differ, and they would be read as dataset values when that window is used again.
        """

        energy_simulation = self.energy_simulation
        energy_simulation.cooling_demand[:] = energy_simulation.cooling_demand_without_control
        energy_simulation.heating_demand[:] = energy_simulation.heating_demand_without_control
        energy_simulation.indoor_dry_bulb_temperature[:] = energy_simulation.indoor_dry_bulb_temperature_without_control

    def reset(self):
        """Reset Building to initial state and resets `dynamics`."""

        super().reset()
        self.dynamics.reset()


class LSTMDynamicsBuilding(DynamicsBuilding):
    r"""Class for building with LSTM temperature dynamics model.

    Parameters
    ----------
    *args: Any
        Positional arguments in :py:class:`citylearn.building.Building`.
    dynamics: 'Dynamics'
        Indoor dry-bulb temperature dynamics model.

    Other Parameters
    ----------------
    **kwargs : Any
        Other keyword arguments used to initialize :py:class:`citylearn.building.Building` super class.
    """

    def __init__(self, *args, dynamics: 'LSTMDynamics', **kwargs):
        super().__init__(*args, dynamics=dynamics, **kwargs)
        self.dynamics: 'LSTMDynamics'

    @DynamicsBuilding.simulate_dynamics.getter
    def simulate_dynamics(self) -> bool:
        return super().simulate_dynamics and self.dynamics._model_input[0][0] is not None

    def _dynamics_ready_for_current_step(self) -> bool:
        """Whether ``_update_dynamics_input`` at the current step will yield a complete lookback window."""
        if not super().simulate_dynamics:
            return False
        lookback = int(getattr(self.dynamics, 'lookback', 0) or 0)
        if lookback <= 0:
            return True
        return self.dynamics._model_input[0][-lookback] is not None

    def update_indoor_dry_bulb_temperature(self):
        """Predict and update indoor dry-bulb temperature for current `time_step`.

        This method will first apply min-max normalization to the model input data where the input data
        is made up of building and district level observations including the predicted 
        :py:attr:`citylearn.building.Building.energy_simulation.indoor_dry_bulb_temperature` 
        with all input variables having a length of :py:attr:`citylearn.dynamics.LSTMDynamics.lookback`.
        asides the `indoor_dry_bulb_temperature` whose input includes all values from
        `time_step` - (`lookback` + 1) to `time_step` - 1, other input variables have values from
        `time_step` - `lookback` to `time_step`. The `indoor_dry_bulb_temperature` for the current `time_step`
        is then predicted using the input data and current `hidden_state` and the predicted values replaces the
        current `time_step` value in :py:attr:`citylearn.building.Building.energy_simulation.indoor_dry_bulb_temperature`.

        Notes
        -----
        LSTM model only uses either cooling/heating demand not both as input variable. 
        Use :py:attr:`citylearn.building.Building.energy_simulation.hvac_mode` to specify whether to consider cooling 
        or heating demand at each `time_step`.
        """

        try:
            import torch
        except ImportError as error:  # pragma: no cover - optional dependency for LSTM dynamics only
            from citylearn.internal.optional_dependencies import missing_dependency
            raise missing_dependency('LSTMDynamicsBuilding', 'PyTorch', 'dynamics') from error

        # predict
        model_input_tensor = torch.tensor(self.get_dynamics_input().T)
        model_input_tensor = model_input_tensor[np.newaxis, :, :]
        hidden_state = tuple([h.data for h in self.dynamics._hidden_state])

        indoor_dry_bulb_temperature_norm, hidden_state = self.dynamics(model_input_tensor.float(), hidden_state)
        # Store a detached hidden state: with its grad_fn, copy.deepcopy of the environment fails (CityLearn #307).
        # The forward pass is unchanged; running it under torch.no_grad() changes its outputs in the last bits.
        self.dynamics._hidden_state = tuple(h.detach() for h in hidden_state)

        # update dry bulb temperature for current time step in model input
        ix = self.dynamics.input_observation_names.index('indoor_dry_bulb_temperature')
        self.dynamics._model_input[ix][-1] = indoor_dry_bulb_temperature_norm.item()

        # unnormalize temperature
        low_limit, high_limit = self.dynamics.input_normalization_minimum[ix], self.dynamics.input_normalization_maximum[ix]
        indoor_dry_bulb_temperature = indoor_dry_bulb_temperature_norm*(high_limit - low_limit) + low_limit
        
        # update temperature
        # The prediction belongs to the interval being controlled (`time_step`); reward and KPIs read it there.
        # The agent's next observation is assembled after the clock advances, before the next prediction
        # overwrites slot `time_step + 1`, so hold the latest simulated value there. Otherwise agents observe
        # the uncontrolled dataset temperature and never see the effect of their HVAC action (CityLearn #165).
        # The LSTM ignores that slot as an input (see `get_dynamics_input`), so the dynamics are unchanged.
        indoor_dry_bulb_temperature = indoor_dry_bulb_temperature.item()
        series = self.energy_simulation.indoor_dry_bulb_temperature
        series[self.time_step] = indoor_dry_bulb_temperature

        if self.time_step + 1 < series.shape[0]:
            series[self.time_step + 1] = indoor_dry_bulb_temperature

    def get_dynamics_input(self) -> np.ndarray:
        model_input = []

        for i, k in enumerate(self.dynamics.input_observation_names[:self.dynamics.input_size]):
            if k == 'indoor_dry_bulb_temperature':
                # indoor temperature values are t = (t - lookback - 1) : t = (t - 1)
                #  i.e. use samples from previous time step to current time step
                model_input.append(self.dynamics._model_input[i][:-1])

            else:
                # other values are t = (t - lookback) : t = (t)
                #  i.e. use samples from previous time step to current time step
                model_input.append(self.dynamics._model_input[i][1:])

        model_input = np.array(model_input, dtype='float32')

        return model_input

    def _dynamics_input_source_observation_names(self) -> List[str]:
        """Raw observation names needed to build the model inputs (``hour_sin`` needs ``hour``)."""

        input_names = tuple(self.dynamics.input_observation_names)
        cached = getattr(self, '_dynamics_input_source_names_cache', None)

        if cached is None or cached[0] != input_names:
            periodic = self.get_periodic_observation_metadata()
            names = []

            for name in input_names:
                base, _, suffix = name.rpartition('_')
                source = base if suffix in ('sin', 'cos') and base in periodic else name

                if source not in names:
                    names.append(source)

            cached = (input_names, names)
            self._dynamics_input_source_names_cache = cached

        return cached[1]

    def _normalize_dynamics_input(self, name: str, value: Any, minimum: float, maximum: float) -> float:
        """Normalize one dynamics observation under the model's input contract."""

        value = as_float(value)

        if (
            getattr(self.dynamics, 'input_preprocessing_version', 1) >= 2
            and name in ('direct_solar_irradiance', 'diffuse_solar_irradiance')
            and value == -999.0
        ):
            # The bundled Quebec weather files use -999 for missing irradiance. Solar irradiance is
            # nonnegative, and the LSTM was trained with a minimum of 0, so pass physical zero to
            # this model input without changing the weather series seen by other consumers.
            value = 0.0

        return 0.0 if maximum == minimum else (value - minimum) / (maximum - minimum)

    def _update_dynamics_input(self):
        """Updates and returns the input time series for the dynmaics prediction model.

        Updates the model input with the input variables for the current time step. 
        The variables in the input will have length of lookback + 1.
        """

        # get relevant observations for the current time step (only the model inputs, not every observation)
        observations = self.observations(
            include_all=True, normalize=False, periodic_normalization=True,
            observation_names=self._dynamics_input_source_observation_names(),
        )

        # append current time step observations to model input
        # leave out the oldest set of observations and keep only the previous n
        # where n is the lookback + 1 (to include current time step observations)
        self.dynamics._model_input = [
            l[-self.dynamics.lookback:] + [self._normalize_dynamics_input(k, observations[k], min_, max_)]
            for l, k, min_, max_ in zip(
                self.dynamics._model_input,
                self.dynamics.input_observation_names,
                self.dynamics.input_normalization_minimum,
                self.dynamics.input_normalization_maximum
            )
        ]

    def _controlled_demand_observation_high_limit(self, key: str, data: Mapping[str, Any]) -> float:
        """Largest cooling or heating demand that `update_cooling_demand` or `update_heating_demand` can set.

        With dynamics, the action sets the demand to the device output at up to its nominal power, which
        can exceed the largest demand in the dataset.
        """

        high = super()._controlled_demand_observation_high_limit(key, data)

        # `ignore_dynamics`, not `simulate_dynamics`: the latter is also False during the LSTM warm-up.
        if self.ignore_dynamics or key not in ('cooling_demand', 'heating_demand'):
            return high

        heating = key == 'heating_demand'
        device = self.heating_device if heating else self.cooling_device
        actions = ('heating_device' if heating else 'cooling_device', 'cooling_or_heating_device')

        if device is None or not any(a in self.active_actions for a in actions):
            return high

        # Same cap as the update methods, with the nominal power as the available power (an upper bound).
        hours = self._dataset_step_hours()
        electric_energy = float(getattr(device, 'nominal_power', 0.0) or 0.0) * hours

        if electric_energy <= 0.0:
            return high

        # The action only sets the demand in the steps whose HVAC mode allows that service.
        hvac_mode = np.asarray(data.get('hvac_mode', []), dtype='float64')
        modes = (2, 3) if heating else (1, 3)
        steps = np.isin(hvac_mode, modes) if hvac_mode.size > 0 else None

        if steps is not None and not steps.any():
            return high

        if isinstance(device, HeatPump):
            temperature = np.asarray(data['outdoor_dry_bulb_temperature'], dtype='float64')
            cop = np.atleast_1d(np.asarray(device.get_cop(temperature, heating), dtype='float64'))

            if steps is not None and cop.size == steps.size:
                cop = cop[steps]

            cop = self._series_bound(cop, upper=True)
        else:
            cop = float(getattr(device, 'efficiency', 1.0) or 1.0)

        output = electric_energy * cop

        return max(high, as_float(output))

    def update_cooling_demand(self, action: float):
        """Update space cooling demand for current time step.

        Sets the value of :py:attr:`citylearn.building.Building.energy_simulation.cooling_demand` for the current `time_step` to
        the output energy of the cooling device where the proportion of its nominal power made available is defined by `action`.
        If :py:attr:`citylearn.building.Building.energy_simulation.hvac_mode` at the current time step is = 0, i.e., off, or = 2,
        i.e., heating mode, the demand is set to 0.

        Parameters
        ----------
        action: float
            Proportion of cooling device nominal power that is made available.

        Notes
        -----
        Will only start controlling the heat pump when there are enough observations fo the LSTM lookback until then, maintains
        ideal load. This will imply that the agent does not learn anything in the initial timesteps that are less than the
        lookback. Taking this approach as a 'warm-up' because realistically, there will be no preceding observations to use in 
        lookback.
        """

        # only start controlling the heat pump when there are enough observations fo the LSTM lookback
        # until then, maintain ideal load. This will imply that the agent does not learn anything in the
        # initial timesteps that are less than the lookback. How does this affect learning longterm?
        # Taking this approach as a 'warm-up' because realistically, there will be no preceding observations
        # to use in lookback. Alternatively, one can use the rolled observation values at the end of the time series
        # but it complicates things and is not too realistic.

        if ('cooling_device' in self.active_actions or 'cooling_or_heating_device' in self.active_actions) and self._dynamics_ready_for_current_step():
            if self.energy_simulation.hvac_mode[self.time_step] in [1, 3]:
                # The demand series holds energy per dataset step, which is converted to the control step
                # later. Scale the requested power by the dataset step's duration only, so the conversion
                # is applied once; the control-step duration would scale it a second time.
                action = clip_scalar(as_float(action), 0.0, 1.0)
                electric_power = action * self.cooling_device.nominal_power * self._dataset_step_hours()
                demand = self.cooling_device.get_max_output_power(
                    self.weather.outdoor_dry_bulb_temperature[self.time_step],
                    heating=False,
                    max_electric_power=electric_power,
                    **self._hvac_cap_step_hours(),
                )
            else:
                demand = 0.0

            self.energy_simulation.cooling_demand[self.time_step] = demand
        else:
            pass

    def update_heating_demand(self, action: float):
        """Update space heating demand for current time step.

        Sets the value of :py:attr:`citylearn.building.Building.energy_simulation.heating_demand` for the current `time_step` to
        the ouput energy of the heating device where the proportion of its nominal power made available is defined by `action`.
        If :py:attr:`citylearn.building.Building.energy_simulation.hvac_mode` at the next time step is = 0, i.e., off, or = 1, 
        i.e. cooling mode, the demand is set to 0.

        Parameters
        ----------
        action: float
            Proportion of heating device nominal power that is made available.

        Notes
        -----
        Will only start controlling the heat pump when there are enough observations fo the LSTM lookback until then, maintains
        ideal load. This will imply that the agent does not learn anything in the initial timesteps that are less than the
        lookback. Taking this approach as a 'warm-up' because realistically, there will be no preceding observations to use in 
        lookback.
        """
        
        if ('heating_device' in self.active_actions or 'cooling_or_heating_device' in self.active_actions) and self._dynamics_ready_for_current_step():
            if self.energy_simulation.hvac_mode[self.time_step] in [2, 3]:
                # Same scaling as `update_cooling_demand`: energy per dataset step.
                action = clip_scalar(as_float(action), 0.0, 1.0)
                electric_power = action * self.heating_device.nominal_power * self._dataset_step_hours()
                demand = self.heating_device.get_max_output_power(
                    self.weather.outdoor_dry_bulb_temperature[self.time_step],
                    heating=True,
                    max_electric_power=electric_power,
                    **self._hvac_cap_step_hours(),
                ) if isinstance(self.heating_device, HeatPump) else self.heating_device.get_max_output_power(
                    max_electric_power=electric_power,
                    **self._hvac_cap_step_hours(),
                )
            else:
                demand = 0.0

            self.energy_simulation.heating_demand[self.time_step] = demand

        else:
            pass

class OccupantInteractionBuilding(DynamicsBuilding):
    r"""Base class for temperature dynamic and occupant interaction building.

    Parameters
    ----------
    *args: Any
        Positional arguments in :py:class:`citylearn.building.Building`.
    occupant: Occupant
        Occupant thermostat interaction model.
    ignore_occupant: bool, default: False
        Wether to ignore occupant interaction.

    Other Parameters
    ----------------
    **kwargs : Any
        Other keyword arguments used to initialize :py:class:`citylearn.building.Building` super class.
    """

    def __init__(self, *args: Any, occupant: Occupant = None, ignore_occupant: bool = None, **kwargs: Any):
        """Intialize `OccupantInteractionBuilding`"""

        self.occupant = occupant
        self.ignore_occupant = False if ignore_occupant is None else ignore_occupant
        super().__init__(*args, **kwargs)
    
    def _set_point_observation_limits(self, key: str, data: Mapping[str, Any]) -> Tuple[float, float]:
        """Set-point limits that also cover the occupant's changes.

        Each occupant interaction moves the set point from its current value and holds it, so repeated
        interactions can take it outside the schedule. The limits then cover the indoor temperature
        limits, the range of temperatures the building is expected to reach.
        """

        low, high = super()._set_point_observation_limits(key, data)

        if self.ignore_occupant or 'indoor_dry_bulb_temperature' not in data:
            return low, high

        temperature = data['indoor_dry_bulb_temperature']
        low = min(low, self._series_bound(temperature, upper=False) - self.maximum_temperature_delta)
        high = max(high, self._series_bound(temperature, upper=True) + self.maximum_temperature_delta)

        return low, high

    @DynamicsBuilding.episode_tracker.setter
    def episode_tracker(self, episode_tracker: EpisodeTracker):
        DynamicsBuilding.episode_tracker.fset(self, episode_tracker)
        self.occupant.episode_tracker = episode_tracker

    @DynamicsBuilding.random_seed.setter
    def random_seed(self, seed: int):
        DynamicsBuilding.random_seed.fset(self, seed)
        self.occupant.random_seed = self.random_seed
    
    def apply_actions(self, **kwargs):
        super().apply_actions(**kwargs)
        self._occupant_episode_stepped = True

        if self.simulate_dynamics and not self.ignore_occupant:
            self.update_set_points()

        else:
            pass

    def update_set_points(self):
        """Update building indoor temperature dry-bulb temperature, humidity, etc setpoint using occupant interaction model."""

        raise NotImplementedError
    
    def reset_dynamic_variables(self):
        """Resets data file variables that change during control to their initial values.
        
        Resets cooling demand, heating deamand and indoor temperature time series to their initial value 
        at the beginning of an episode.
        """

        # Occupant buildings are also dynamics buildings: restore the simulated temperature and demands too.
        super().reset_dynamic_variables()
        energy_simulation = self.energy_simulation
        energy_simulation.indoor_dry_bulb_temperature_cooling_set_point[:] = \
            energy_simulation.indoor_dry_bulb_temperature_cooling_set_point_without_control
        energy_simulation.indoor_dry_bulb_temperature_heating_set_point[:] = \
            energy_simulation.indoor_dry_bulb_temperature_heating_set_point_without_control

    def next_time_step(self):
        super().next_time_step()
        self.occupant.next_time_step()
        
    def reset(self):
        """Reset Building to initial state and resets `dynamics` and `occupant`."""

        super().reset()
        self.occupant.reset()

class LogisticRegressionOccupantInteractionBuilding(OccupantInteractionBuilding, LSTMDynamicsBuilding):
    r"""Building whose occupants adjust the HVAC set point with a logistic regression model.

    Parameters
    ----------
    *args : Any
        Positional arguments of :py:class:`citylearn.building.OccupantInteractionBuilding`.
    occupant : LogisticRegressionOccupant
        Occupant interaction model.
    set_point_hold_time_steps : int, optional
        Time steps without interaction after which the set points return to the schedule. Holds for the
        rest of the episode when ``None``.
    set_point_limits : Tuple[float, float], optional
        Range, in [C], an occupant can move a heating or cooling set point to; defaults to
        :py:data:`DEFAULT_OCCUPANT_SET_POINT_LIMITS`. A change never goes past a limit, and a schedule
        value outside the range is not moved into it (CityLearn #352).
    **kwargs : Any
        Other keyword arguments of :py:class:`citylearn.building.OccupantInteractionBuilding`.
    """

    #: Default occupant set-point range in [C]: covers the residential heating and cooling set points of
    #: ResStock (12.8 to 26.7 C) and the bundled Quebec schedules (18.5 to 21.6 C) with margin.
    DEFAULT_OCCUPANT_SET_POINT_LIMITS = (15.0, 30.0)

    def __init__(
        self, *args, occupant: LogisticRegressionOccupant = None, set_point_hold_time_steps: int = None,
        set_point_limits: Tuple[float, float] = None, **kwargs
    ):
        self.set_point_limits = set_point_limits
        super().__init__(*args, occupant=occupant, **kwargs)
        self.occupant: LogisticRegressionOccupant
        self.__set_point_hold_time_step_counter = None
        self.set_point_hold_time_steps = set_point_hold_time_steps
        self.occupant_interaction_indoor_dry_bulb_temperature_set_point_delta_summary = []

    @property
    def set_point_limits(self) -> Tuple[float, float]:
        """Range, in [C], an occupant can move a set point to."""

        return self.__set_point_limits

    @set_point_limits.setter
    def set_point_limits(self, value: Tuple[float, float]):
        value = self.DEFAULT_OCCUPANT_SET_POINT_LIMITS if value is None else value

        try:
            low, high = (float(v) for v in value)
        except (TypeError, ValueError):
            raise ValueError(f'set_point_limits must be a pair of numbers [low, high], got {value!r}.') from None

        if not (np.isfinite(low) and np.isfinite(high) and low < high):
            raise ValueError(f'set_point_limits must be finite with low < high, got {value!r}.')

        self.__set_point_limits = (low, high)

    def _occupant_set_point(self, current_set_point: float, setpoint_delta: float) -> float:
        """Set point after an occupant change, kept within `set_point_limits`."""

        set_point = as_float(current_set_point) + setpoint_delta
        limits = self.set_point_limits

        # Never past a limit, and never pulled into the range when the schedule is already outside it.
        current_set_point = as_float(current_set_point)
        low, high = min(limits[0], current_set_point), max(limits[1], current_set_point)

        return min(max(set_point, low), high)

    def _set_point_observation_limits(self, key: str, data: Mapping[str, Any]) -> Tuple[float, float]:
        """Set-point limits: the schedule range widened to `set_point_limits`.

        Occupants move the set point from the schedule or from an earlier change, and never past
        `set_point_limits`, so these limits are exact.
        """

        limits = self.set_point_limits

        if self.ignore_occupant:
            return super()._set_point_observation_limits(key, data)

        low, high = super(OccupantInteractionBuilding, self)._set_point_observation_limits(key, data)

        return min(low, limits[0]), max(high, limits[1])
        
    @property
    def set_point_hold_time_steps(self) -> int:
        return self.__set_point_hold_time_steps
    
    @set_point_hold_time_steps.setter
    def set_point_hold_time_steps(self, value: int):
        assert value is None or value >= 0, 'set_point_hold_time_steps must be >= 0'
        self.__set_point_hold_time_steps = np.inf if value is None else int(value)

    def update_set_points(self):
        if self.ignore_occupant:
            self.occupant.parameters.occupant_interaction_indoor_dry_bulb_temperature_set_point_delta[self.time_step] = 0.0
            return

        current_cooling_set_point = self.energy_simulation.indoor_dry_bulb_temperature_cooling_set_point[self.time_step]
        previous_cooling_set_point = self.energy_simulation.indoor_dry_bulb_temperature_cooling_set_point[self.time_step - 1]
        current_heating_set_point = self.energy_simulation.indoor_dry_bulb_temperature_heating_set_point[self.time_step]
        previous_heating_set_point = self.energy_simulation.indoor_dry_bulb_temperature_heating_set_point[self.time_step - 1]
        hvac_mode = self.energy_simulation.hvac_mode[self.time_step]

        if hvac_mode == 1:
            current_set_point = current_cooling_set_point
            previous_set_point = previous_cooling_set_point

        elif hvac_mode == 2:
            current_set_point = current_heating_set_point
            previous_set_point = previous_heating_set_point

        elif hvac_mode == 3:
            raise NotImplementedError(
                'Setpoint update not implemented for auto hvac mode.' 
                ' Set hvac_mode in citylearn.Building.energy_simulation to 0 (off), 1 (cooling mode) or 2 (heating mode).'
            )
        
        else:
            # HVAC off: there is no active set point to adjust.
            current_set_point = previous_set_point = None

        if current_set_point is None:
            setpoint_delta = 0.0

        else:
            current_temperature = self.energy_simulation.indoor_dry_bulb_temperature[self.time_step]
            previous_temperature = self.energy_simulation.indoor_dry_bulb_temperature[self.time_step - 1]
            interaction_input = current_temperature
            delta_input = [[current_set_point, previous_set_point, previous_temperature - previous_set_point]]
            model_input = (interaction_input, delta_input)
            setpoint_delta = self.occupant.predict(x=model_input)

        self.occupant.parameters.occupant_interaction_indoor_dry_bulb_temperature_set_point_delta[self.time_step] = setpoint_delta

        if abs(setpoint_delta) > 0.0 and not self.ignore_occupant:
            if hvac_mode == 1:
                new_sp = self._occupant_set_point(current_set_point, setpoint_delta)
                self.energy_simulation.indoor_dry_bulb_temperature_cooling_set_point[self.time_step:] = new_sp
                self.energy_simulation.indoor_dry_bulb_temperature_heating_set_point[self.time_step:] = np.minimum(
                    self.energy_simulation.indoor_dry_bulb_temperature_heating_set_point[self.time_step:],
                    new_sp,
                )

            elif hvac_mode == 2:
                new_sp = self._occupant_set_point(current_set_point, setpoint_delta)
                self.energy_simulation.indoor_dry_bulb_temperature_heating_set_point[self.time_step:] = new_sp
                self.energy_simulation.indoor_dry_bulb_temperature_cooling_set_point[self.time_step:] = np.maximum(
                    self.energy_simulation.indoor_dry_bulb_temperature_cooling_set_point[self.time_step:],
                    new_sp,
                )
            
            else:
                pass

            self.__set_point_hold_time_step_counter = self.set_point_hold_time_steps

        elif self.__set_point_hold_time_step_counter is None:
            pass

        else:
            self.__set_point_hold_time_step_counter -= 1
        
        # revert back to default setpoint schedule if no occupant interaction in defined window
        if self.__set_point_hold_time_step_counter is not None and self.__set_point_hold_time_step_counter == 0:
            self.energy_simulation.indoor_dry_bulb_temperature_cooling_set_point[self.time_step + 1:] \
                = self.energy_simulation.indoor_dry_bulb_temperature_cooling_set_point_without_control[self.time_step + 1:]
            self.energy_simulation.indoor_dry_bulb_temperature_heating_set_point[self.time_step + 1:] \
                = self.energy_simulation.indoor_dry_bulb_temperature_heating_set_point_without_control[self.time_step + 1:]
            self.__set_point_hold_time_step_counter = None

        else:
            pass

    def _additional_observation_data_sources(self) -> List[Any]:
        occupant = getattr(self, 'occupant', None)
        parameters = getattr(occupant, 'parameters', None)
        return [*super()._additional_observation_data_sources(), *([] if parameters is None else [parameters])]

    def _get_observation_space_limits_data(self) -> Mapping[str, List[Union[float, int]]]:
        data = {
            **super()._get_observation_space_limits_data(),
            **{k.lstrip('_'): self.occupant.parameters.__getattr__(
                k.lstrip('_'), 
                start_time_step=self.episode_tracker.simulation_start_time_step, 
                end_time_step=self.episode_tracker.simulation_end_time_step
            ) for k in vars(self.occupant.parameters) if k.startswith('_')},
        }

        # The set-point delta is bounded by the occupant model's largest response in either direction.
        # Use a separate array: the series above are views of the live occupant data.
        delta = max(abs(value) for value in self.occupant.delta_output_map.values())
        data['occupant_interaction_indoor_dry_bulb_temperature_set_point_delta'] = np.array([-delta, delta], dtype='float32')

        return data

    def reset_data_sets(self):
        super().reset_data_sets()
        start_time_step = self.episode_tracker.episode_start_time_step
        end_time_step = self.episode_tracker.episode_end_time_step
        self.occupant.parameters.start_time_step = start_time_step
        self.occupant.parameters.end_time_step = end_time_step

    def reset_dynamic_variables(self):
        super().reset_dynamic_variables()
        # Summarize and restore the whole window of the episode that just ended.
        parameters = self.occupant.parameters
        if getattr(self, '_occupant_episode_stepped', False):
            delta_summary = np.unique(
                parameters.occupant_interaction_indoor_dry_bulb_temperature_set_point_delta,
                return_counts=True,
            )
            self.occupant_interaction_indoor_dry_bulb_temperature_set_point_delta_summary.append(
                [delta_summary[0].tolist(), delta_summary[1].tolist()]
            )
            self._occupant_episode_stepped = False
        parameters.occupant_interaction_indoor_dry_bulb_temperature_set_point_delta[:] = \
            parameters.occupant_interaction_indoor_dry_bulb_temperature_set_point_delta_without_control

    def reset(self):
        super().reset()
        self.__set_point_hold_time_step_counter = None
