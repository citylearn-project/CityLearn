import logging
from typing import Mapping
import numpy as np
from citylearn.base import Environment, EpisodeTracker
from citylearn.energy_model import Battery
from citylearn.preprocessing import (
    Normalize as Normalize,
    PeriodicNormalization as PeriodicNormalization,
)

ZERO_DIVISION_PLACEHOLDER = 0.000001
# A departure SOC within this margin below its target counts as meeting the target in the
# met and target-feasibility KPIs. The rule-based engines stop charging 0.001 below the target,
# well inside it. The SOC deficit and shortfall KPIs stay exact.
EV_SERVICE_SOC_TOLERANCE = 0.005
LOGGER = logging.getLogger(__name__)

class ElectricVehicle(Environment):
    """Represents an electric vehicle with an onboard traction battery."""

    external = False
    """Whether a mobility provider reports this vehicle's SOC (``"external": true`` in the schema).

    CityLearn then adds no random SOC drift while the vehicle is away; see
    :mod:`citylearn.mobility`.
    """

    def __init__(self, episode_tracker: EpisodeTracker,
                 battery: Battery = None, name: str = None, **kwargs):
        """Initialize an :py:class:`ElectricVehicle` instance.

        Parameters
        ----------
        episode_tracker : EpisodeTracker
            Simulation time step tracker shared with the environment.
        battery : Battery, optional
            An instance of the :py:class:`citylearn.energy_model.Battery` class.
        name : str, optional
            Unique electric vehicle name.

        Other Parameters
        ----------------
        **kwargs : dict
            Other keyword arguments used to initialize super class.
        """

        self.name = name

        super().__init__(
            seconds_per_time_step=kwargs.get('seconds_per_time_step'),
            random_seed=kwargs.get('random_seed'),
            episode_tracker=episode_tracker,
            time_step_ratio=battery.time_step_ratio
        )

        self.battery = battery
        self.__observation_epsilon = 0.0  # to avoid out of bound observations


    @property
    def name(self) -> str:
        """Unique electric vehicle name."""

        return self.__name

    @property
    def battery(self) -> Battery:
        """Battery for :py:class:`ElectricVehicle`."""

        return self.__battery

    @name.setter
    def name(self, name: str):
        self.__name = name
    
    @battery.setter
    def battery(self, battery: Battery):
        if battery is None:
            raise AttributeError("Battery set to None")
        else:
            self.__battery = battery

    @Environment.random_seed.setter
    def random_seed(self, seed: int):
        Environment.random_seed.fset(self, seed)
        if hasattr(self, '_ElectricVehicle__battery') and self.__battery is not None:
            self.__battery.random_seed = self.random_seed

    def next_time_step(self) -> Mapping[int, str]:
        self.battery.next_time_step()
        super().next_time_step()

    def reset(self):
        """
        Reset the ElectricVehicle to its initial state.
        """

        super().reset()
        self.battery.reset()
        self._arrival_soc_time_step = None

    def observation_soc_index(self, previous_index):
        """An exogenous arrival SOC is known before this step's control action."""
        return self.time_step if getattr(self, '_arrival_soc_time_step', None) == self.time_step else previous_index

    def observations(self) -> Mapping[str, float]:
        r"""Observations at current time step.

        Parameters
        ----------

        Returns
        -------
        observations
        """
        unwanted_keys = ["electric_vehicle_charger_state", "charger", "electric_vehicle_soc_arrival"]

        observations = {
            **{
                k.lstrip('_'): v[self.time_step]
                for k, v in vars(self).items()
                if isinstance(v, np.ndarray) and k.lstrip('_') not in unwanted_keys
                # Ensure filtering is done after stripping
            },
            'electric_vehicle_soc': self.battery.soc[self.time_step]
        }

        return observations

    # --- String / Object Representation Methods ---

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
            'name': self.name,
            'Battery capacity': self.battery.capacity,  
            **self.observations() 
        }

    def render_simulation_end_data(self) -> dict:
        """
        Return a dictionary containing all simulation data across all time steps.
        The returned dictionary is structured with a general simulation name and, for each time step,
        a dictionary with the simulation data and battery data.

        Returns
        -------
        result : dict
            A JSON-like dictionary with the simulation name and per-time-step data.
        """
        # Determine the number of time steps.
        num_steps = self.episode_tracker.episode_time_steps

        # Gather simulation attributes (only those that are numpy arrays).
        # Build a list of dictionaries for each time step.
        soc_init = getattr(self.battery, "_StorageDevice__soc_initialized", None)
        cap_val = self.battery.capacity
        if isinstance(cap_val, np.generic):
            cap_val = cap_val.item()
        time_steps = []
        last_valid_soc = None
        for i in range(num_steps):
            step_data = {"time_step": int(i), "battery": {}}

            # Add battery data for this time step; carry forward last initialized SOC on terminal unadvanced step.
            if (
                soc_init is not None
                and i < len(soc_init)
                and not bool(soc_init[i])
                and last_valid_soc is not None
            ):
                soc_value = last_valid_soc
            else:
                soc_value = self.battery.soc[i]
                if isinstance(soc_value, np.generic):
                    soc_value = soc_value.item()
                if soc_init is None or (i < len(soc_init) and bool(soc_init[i])):
                    last_valid_soc = soc_value
            step_data["battery"] = {
                "soc": soc_value,
                "capacity": cap_val,
            }

            time_steps.append(step_data)

        result = {
            "simulation_name": self.name if self.name else "ElectricVehicleSimulation",
            "data": time_steps
        }
        return result
