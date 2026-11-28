"""Fast stepping of electric vehicles that no charger visits in an episode.

An EV whose name appears in no charger schedule of the episode is never plugged in, announced or charged:
each step it only loses its standby energy and drifts away from home. Datasets can define many such EVs
(a library with hundreds of EVs, of which a community uses a few), and stepping each one through the
battery model cost more than the rest of the step.

:py:class:`IdleElectricVehicles` steps these EVs with the same operations, in the same order and on the
same values as :py:meth:`citylearn.energy_model.StorageDevice.next_time_step`,
:py:meth:`citylearn.energy_model.Battery.next_time_step` and the away drift of
:py:meth:`citylearn.internal.runtime.CityLearnRuntimeService.simulate_unconnected_ev_soc`, so their SOC,
capacity and energy-event series are bit-identical. The drift draws come from each EV's own stream, drawn
in blocks: a block of ``k`` draws equals ``k`` successive single draws.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import numpy as np

from citylearn import random_streams
from citylearn.base import Environment
from citylearn.electric_vehicle import ElectricVehicle
from citylearn.energy_model import Battery, StorageDevice
from citylearn.internal.scalars import as_float, clip_scalar

if TYPE_CHECKING:
    from citylearn.citylearn import CityLearnEnv

# Drift draws taken per EV at a time (64 kB per EV at most).
DRAW_BLOCK = 256


def _scheduled_ev_names(env: "CityLearnEnv") -> set:
    """Names of every EV that any charger schedule of the env refers to, at any row."""

    names = set()

    for building in env.buildings:
        for charger in building.electric_vehicle_chargers or []:
            sim = getattr(charger, 'charger_simulation', None)
            ids = getattr(sim, 'electric_vehicle_id', None)

            if ids is None:
                continue

            names.update(v for v in set(ids.tolist() if isinstance(ids, np.ndarray) else ids) if isinstance(v, str))

    return names


def _supports_fast_step(ev) -> bool:
    battery = getattr(ev, 'battery', None)

    return (
        type(ev).next_time_step is ElectricVehicle.next_time_step
        and isinstance(battery, Battery)
        and type(battery).next_time_step is Battery.next_time_step
        and type(battery).force_set_soc is Battery.force_set_soc
        and type(battery)._record_energy_event is StorageDevice._record_energy_event
    )


class IdleElectricVehicles:
    """The EVs of an episode that no charger schedule refers to, stepped together.

    Built at reset, after the EVs are reset and any carried SOC is set. Only for the static topology without
    robustness events, which can add chargers during the episode.
    """

    def __init__(self, env: "CityLearnEnv", evs: List[ElectricVehicle], source: list):
        self.env = env
        self.evs = evs
        self.ids = {id(ev) for ev in evs}
        self._source = source
        self.active = [ev for ev in source if id(ev) not in self.ids]
        self.batteries = [ev.battery for ev in evs]
        self._soc = [b._StorageDevice__soc for b in self.batteries]
        self._initialized = [b._StorageDevice__soc_initialized for b in self.batteries]
        self._capacity_before_step = [b.capacity_before_step for b in self.batteries]
        self._capacity = [as_float(b.capacity) for b in self.batteries]
        self._keep = [1.0 - b.step_loss_fraction for b in self.batteries]
        self._degraded_capacity = [b.degraded_capacity for b in self.batteries]
        self._draws = None
        self._draw_index = DRAW_BLOCK
        self._drift_std = None
        self._generators = []
        self._states = []

    @classmethod
    def build(cls, env: "CityLearnEnv") -> Optional["IdleElectricVehicles"]:
        evs = env.electric_vehicles

        if not evs or getattr(env, 'topology_mode', 'static') == 'dynamic':
            return None

        if bool(getattr(getattr(env, '_robustness_service', None), 'enabled', False)):
            return None

        scheduled = _scheduled_ev_names(env)
        t = env.time_step
        idle = []

        for ev in evs:
            if ev.name in scheduled or not _supports_fast_step(ev):
                continue

            battery = ev.battery
            # Without charging the capacity does not degrade, so a drift never reaches the degraded-capacity limit
            # of `Battery.force_set_soc` when the battery starts undegraded.
            if (
                ev.time_step != t or battery.time_step != t
                or not float(battery.degraded_capacity) >= as_float(battery.capacity)
            ):
                continue

            idle.append(ev)

        return cls(env, idle, evs) if idle else None

    def is_valid(self) -> bool:
        """Whether the env still steps the EVs this group was built for."""

        return self.env.electric_vehicles is self._source

    def next_time_step(self):
        """Advance every idle EV as :py:meth:`ElectricVehicle.next_time_step` does."""

        for ev, battery, soc, initialized, before_step, capacity, keep, degraded in zip(
            self.evs, self.batteries, self._soc, self._initialized, self._capacity_before_step,
            self._capacity, self._keep, self._degraded_capacity,
        ):
            # StorageDevice.next_time_step
            t = battery.time_step
            previous_soc = float(soc[t]) if t < len(soc) else np.nan
            Environment.next_time_step(battery)
            t += 1

            if previous_soc == previous_soc and abs(previous_soc) != np.inf and t < len(soc):
                soc[t] = clip_scalar(previous_soc*keep, 0.0, 1.0)
                initialized[t] = True
                # StorageDevice._record_energy_event
                if getattr(battery, '_energy_event_step', None) != t:
                    battery._energy_events = []
                    battery._energy_event_step = t

                battery._energy_events.append(dict(
                    kind='standby', before=float(previous_soc*capacity), after=float(float(soc[t])*capacity),
                    terminal=0.0, bus=0.0,
                ))

            # Battery.next_time_step
            if t < len(before_step):
                before_step[t] = degraded

            Environment.next_time_step(ev)

    def release(self):
        """Leave each EV's drift stream where single draws would have left it, for the regular path to go on."""

        if self._draws is not None:
            for generator, state in zip(self._generators, self._states):
                generator.bit_generator.state = state
                generator.normal(1.0, self._drift_std, self._draw_index)

        self._draws = None
        self._draw_index = DRAW_BLOCK

    def _variabilities(self, drift_std: float) -> np.ndarray:
        if self._draws is None or self._draw_index >= self._draws.shape[1] or drift_std != self._drift_std:
            if self._draws is not None and drift_std != self._drift_std:
                self.release()

            runtime = self.env._runtime_service
            self._generators = [runtime.ev_drift_generator(ev.name, random_streams.EV_AWAY_SOC_DRIFT) for ev in self.evs]
            self._states = [generator.bit_generator.state for generator in self._generators]
            self._drift_std = drift_std
            self._draws = np.clip(np.array([
                generator.normal(1.0, drift_std, DRAW_BLOCK) for generator in self._generators
            ]), 0.6, 1.4)
            self._draw_index = 0

        values = self._draws[:, self._draw_index]
        self._draw_index += 1

        return values

    def drift(self, drift_std: float):
        """Apply this step's away drift, as `simulate_unconnected_ev_soc` does for an EV without a charger event."""

        for battery, soc, initialized, capacity, variability in zip(
            self.batteries, self._soc, self._initialized, self._capacity, self._variabilities(drift_std).tolist(),
        ):
            t = battery.time_step
            # The drift starts from the SOC after this step's standby loss.
            value = clip_scalar(float(soc[t])*variability, 0.0, 1.0)

            # StorageDevice.force_set_soc
            if not 0.0 <= value <= 1.0:
                raise AttributeError("Soc must be between 0 and 1. Check your dataset")

            before = max(0.0, float(soc[t])*capacity) if initialized[t] else max(0.0, float(soc[t - 1])*capacity)
            soc[t] = value
            initialized[t] = True
            after = max(0.0, float(soc[t])*capacity)

            if getattr(battery, '_energy_event_step', None) != t:
                battery._energy_events = []
                battery._energy_event_step = t

            battery._energy_events.append(dict(kind='external', before=float(before), after=float(after), terminal=0.0, bus=0.0))
