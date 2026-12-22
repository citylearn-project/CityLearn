# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Store an external provider's charger rows and replay them for the energy baseline."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from citylearn.data import ChargerSimulation
from citylearn.internal.entity_interface import CityLearnEntityInterfaceService
from citylearn.mobility.provider import MobilityInterface, MobilityProvider, _fraction, _steps

if TYPE_CHECKING:
    from citylearn.citylearn import CityLearnEnv
    from citylearn.electric_vehicle import ElectricVehicle
    from citylearn.electric_vehicle_charger import Charger


EXTERNAL_SOURCE = 'external'
AWAY, CONNECTED, INCOMING = 3, 1, 2
UNKNOWN_STEPS = -1
# Unknown SOC forecasts and targets use the entity interface's sentinel for unavailable values.
UNAVAILABLE_SENTINEL = CityLearnEntityInterfaceService.UNAVAILABLE_SENTINEL


def parse_charger_simulation_source(value: Any, path: str) -> Optional[str]:
    """Return ``'external'`` for an external charger declaration, ``None`` for a schedule file."""

    if not isinstance(value, Mapping):
        return None

    unknown = sorted(set(value) - {'source'})
    if unknown:
        raise ValueError(f'{path}: unknown keys {unknown}; only "source" is supported.')

    source = value.get('source')
    if source != EXTERNAL_SOURCE:
        raise ValueError(f'{path}.source must be "{EXTERNAL_SOURCE}", got {source!r}.')

    return EXTERNAL_SOURCE


def external_charger_simulation(rows: int) -> ChargerSimulation:
    """Schedule of an external charger: ``rows`` time steps, all away until a provider writes them."""

    rows = int(rows)
    simulation = ChargerSimulation(
        electric_vehicle_charger_state=[AWAY] * rows,
        electric_vehicle_id=[''] * rows,
        electric_vehicle_departure_time=[np.nan] * rows,
        electric_vehicle_required_soc_departure=[np.nan] * rows,
        electric_vehicle_estimated_arrival_time=[np.nan] * rows,
        electric_vehicle_estimated_soc_arrival=[np.nan] * rows,
        electric_vehicle_session_id=[''] * rows,
        noise_std=0.0,
    )
    simulation.source = EXTERNAL_SOURCE
    return simulation


def is_external_schedule(simulation: Any) -> bool:
    """Whether a provider writes this charger schedule while the episode runs."""

    return getattr(simulation, 'source', None) == EXTERNAL_SOURCE


def is_external(charger: Any) -> bool:
    return is_external_schedule(getattr(charger, 'charger_simulation', None))


def is_external_connection_boundary(charger: Any, time_step: int) -> bool:
    return is_external(charger) and time_step in getattr(charger, '_topology_connection_soc', {})


_ROW_DEFAULTS = {
    'electric_vehicle_charger_state': AWAY,
    'electric_vehicle_id': '',
    'electric_vehicle_session_id': '',
    'electric_vehicle_departure_time': UNKNOWN_STEPS,
    'electric_vehicle_required_soc_departure': UNAVAILABLE_SENTINEL,
    'electric_vehicle_estimated_arrival_time': UNKNOWN_STEPS,
    'electric_vehicle_estimated_soc_arrival': UNAVAILABLE_SENTINEL,
}


class CityLearnMobilityService:
    """Owns the mobility provider, the external charger rows and the provider's write phase."""

    def __init__(self, env: 'CityLearnEnv'):
        self.env = env
        self._provider: Optional[MobilityProvider] = None
        self._episode_provider: Optional[MobilityProvider] = None
        self._interface: Optional[MobilityInterface] = None
        self._writing = False
        self._external: Dict[str, 'Charger'] = {}
        self._chargers: Dict[str, 'Charger'] = {}
        self._vehicles: Dict[str, 'ElectricVehicle'] = {}
        self._soc_set_this_step = set()
        self._soc_writes: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self.active = False

    # ------------------------------------------------------------- configuration

    @property
    def provider(self) -> Optional[MobilityProvider]:
        return self._provider

    @provider.setter
    def provider(self, provider: Optional[MobilityProvider]):
        if provider is not None and not (
            callable(getattr(provider, 'reset', None)) and callable(getattr(provider, 'update', None))
        ):
            raise TypeError(
                'mobility_provider must implement reset(env) and update(env, time_step); '
                f'got {type(provider).__name__}.'
            )

        if provider is not None and getattr(provider, 'finalize', None) is not None and not callable(provider.finalize):
            raise TypeError('mobility_provider.finalize must be callable.')
        if provider is not None and getattr(self.env, 'topology_mode', 'static') == 'dynamic':
            # The provider indexes vehicles at reset, and suspended vehicles would drift.
            raise ValueError('mobility_provider is not supported with topology_mode="dynamic".')
        self._provider = provider

    @property
    def interface(self) -> MobilityInterface:
        if self._interface is None:
            self._interface = MobilityInterface(self)

        return self._interface

    def refresh(self):
        """Index chargers and vehicles of the current building and vehicle lists."""

        env = self.env
        self._chargers = {}
        self._external = {}

        for building in env.buildings:
            for charger in building.electric_vehicle_chargers or []:
                key = str(charger.charger_id)
                self._chargers[key] = charger

                if is_external(charger):
                    self._external[key] = charger

        self._vehicles = {ev.name: ev for ev in env.electric_vehicles}
        self.active = self._episode_provider is not None or bool(self._external or self.external_vehicle_ids)

    @property
    def external_charger_ids(self) -> List[str]:
        return list(self._external)

    @property
    def external_vehicle_ids(self) -> List[str]:
        return [name for name, ev in self._vehicles.items() if bool(getattr(ev, 'external', False))]

    @property
    def vehicle_ids(self) -> List[str]:
        return list(self._vehicles)

    @property
    def reported_soc(self) -> set[str]:
        return self._soc_set_this_step

    def reset(self):
        """Clear external charger rows before the first interval."""
        self._episode_provider = self._provider
        self.refresh()
        self._soc_set_this_step.clear()
        self._soc_writes.clear()

        for charger in self._external.values():
            simulation = charger.charger_simulation
            # Departure accounting can inspect the row before the current window.
            self._write_away(simulation, slice(None), whole_schedule=True)
            simulation._refresh_windowed_variables()

        self._call_provider(lambda provider: provider.reset(self.env))

    def advance(self, time_step: int, *, terminal: bool):
        """Carry external charger rows into the new interval before association."""
        self._soc_set_this_step.clear()
        for charger in self._external.values():
            self._carry_forward(charger.charger_simulation, time_step)

        if terminal:
            finalize = getattr(self._episode_provider, 'finalize', None)
            if finalize is not None:
                finalize(self.env)
        else:
            self._call_provider(lambda provider: provider.update(self.env, time_step))

    def _call_provider(self, call):
        if self._episode_provider is None:
            return

        self._writing = True
        try:
            call(self._episode_provider)
        finally:
            self._writing = False

    # ---------------------------------------------------------------- row helpers

    @staticmethod
    def _write_away(simulation, t, *, whole_schedule=False):
        prefix = '_' if whole_schedule else ''
        for field, value in _ROW_DEFAULTS.items():
            getattr(simulation, prefix + field)[t] = value

    @staticmethod
    def _count_down(value) -> int:
        value = int(value)
        return UNKNOWN_STEPS if value < 0 else max(value - 1, 0)

    def _carry_forward(self, simulation, t: int):
        if t <= 0 or t >= len(simulation.electric_vehicle_charger_state):
            return

        previous = t - 1
        state = simulation.electric_vehicle_charger_state[previous]
        self._write_away(simulation, t)

        if state == CONNECTED:
            simulation.electric_vehicle_charger_state[t] = CONNECTED
            simulation.electric_vehicle_id[t] = simulation.electric_vehicle_id[previous]
            simulation.electric_vehicle_session_id[t] = simulation.electric_vehicle_session_id[previous]
            simulation.electric_vehicle_departure_time[t] = self._count_down(
                simulation.electric_vehicle_departure_time[previous]
            )
            simulation.electric_vehicle_required_soc_departure[t] = (
                simulation.electric_vehicle_required_soc_departure[previous]
            )

        elif state == INCOMING:
            simulation.electric_vehicle_charger_state[t] = INCOMING
            simulation.electric_vehicle_id[t] = simulation.electric_vehicle_id[previous]
            simulation.electric_vehicle_estimated_arrival_time[t] = self._count_down(
                simulation.electric_vehicle_estimated_arrival_time[previous]
            )
            simulation.electric_vehicle_estimated_soc_arrival[t] = (
                simulation.electric_vehicle_estimated_soc_arrival[previous]
            )

    @staticmethod
    def _continues_session(simulation, t: int, ev_name: str, session_id: str) -> bool:
        return (
            t > 0
            and simulation.electric_vehicle_charger_state[t - 1] == CONNECTED
            and simulation.electric_vehicle_id[t - 1] == ev_name
            and simulation.electric_vehicle_session_id[t - 1] == session_id
        )

    # ------------------------------------------------------------- validation

    def _require_writes(self, operation: str):
        if not self._writing:
            raise RuntimeError(
                f'env.mobility.{operation}() is accepted only while CityLearn calls the mobility provider '
                '(MobilityProvider.reset or MobilityProvider.update).'
            )

    def _resolve_charger(self, charger_id: Any, *, external: bool) -> Tuple[str, 'Charger']:
        key = str(charger_id)
        charger = self._chargers.get(key)
        if charger is None:
            known = sorted(self._external if external else self._chargers)
            raise ValueError(f"Unknown charger '{key}'. Known {'external ' if external else ''}chargers: {known}.")
        if external and key not in self._external:
            raise ValueError(
                f"Charger '{charger_id}' reads its schedule from a file. Only chargers declared with "
                '"charger_simulation": {"source": "external"} accept mobility writes.'
            )

        return key, charger

    def _resolve_vehicle(self, ev_id: Any) -> 'ElectricVehicle':
        ev = self._vehicles.get(str(ev_id))
        if ev is None:
            raise ValueError(f"Unknown electric vehicle '{ev_id}'. Known vehicles: {sorted(self._vehicles)}.")

        return ev

    def _holder(self, ev_name: str, t: int, exclude: Optional[str] = None) -> Optional[str]:
        for key, charger in self._chargers.items():
            if key == exclude:
                continue
            simulation = charger.charger_simulation
            states = getattr(simulation, 'electric_vehicle_charger_state', None)
            ids = getattr(simulation, 'electric_vehicle_id', None)
            if states is None or ids is None or t >= len(states) or t >= len(ids):
                continue
            if states[t] == CONNECTED and ids[t] == ev_name:
                return key

        return None

    def _in_running_session(self, ev_name: str, t: int) -> Optional[str]:
        """Charger at which ``ev_name`` continues a session from the previous time step."""

        if t <= 0:
            return None

        for key, charger in self._chargers.items():
            simulation = charger.charger_simulation
            states = getattr(simulation, 'electric_vehicle_charger_state', None)
            ids = getattr(simulation, 'electric_vehicle_id', None)
            if states is None or ids is None or t >= len(states):
                continue
            if states[t] != CONNECTED or ids[t] != ev_name:
                continue
            sessions = getattr(simulation, 'electric_vehicle_session_id', None)
            same_session = sessions is None or sessions[t - 1] == sessions[t]
            if states[t - 1] == CONNECTED and ids[t - 1] == ev_name and same_session:
                return key

        return None

    def _require_provider_vehicle(self, ev: 'ElectricVehicle'):
        # A fixed-trip schedule deducts the vehicle's driving energy at its recorded arrivals. Provider
        # writes would count driving twice or start sessions that the replayed visits do not know.
        if ev.name in getattr(self.env, '_trip_energy_vehicle_ids', ()):
            raise ValueError(
                f"'{ev.name}' follows a fixed-trip charger schedule (electric_vehicle_trip_energy_kwh). "
                'A mobility provider cannot connect it, announce it or set its SOC.'
            )

    def _countdown(self, value: Any, name: str) -> int:
        steps = _steps(value, name)
        return min(steps, max(int(self.env.time_steps), 1))

    # ------------------------------------------------------------------ writes

    def connect(
        self, charger_id, ev_id, *, soc=None, departure_steps=None, required_soc=None, session_id=None,
    ):
        self._require_writes('connect')
        key, charger = self._resolve_charger(charger_id, external=True)
        ev = self._resolve_vehicle(ev_id)
        self._require_provider_vehicle(ev)
        t = int(self.env.time_step)
        simulation = charger.charger_simulation

        soc = None if soc is None else _fraction(soc, 'soc')
        required_soc = None if required_soc is None else _fraction(required_soc, 'required_soc')
        departure_steps = None if departure_steps is None else self._countdown(departure_steps, 'departure_steps')
        if session_id is not None:
            session_id = str(session_id)
            if session_id.strip() in {'', 'nan'}:
                raise ValueError('session_id must be a non-empty string.')

        state = simulation.electric_vehicle_charger_state[t]
        current_ev = simulation.electric_vehicle_id[t]
        if state == CONNECTED and current_ev != ev.name:
            raise ValueError(
                f"Charger '{charger_id}' is connected to '{current_ev}' at time step {t}; "
                f"call away('{charger_id}') before connecting '{ev.name}'."
            )

        holder = self._holder(ev.name, t, exclude=key)
        if holder is not None:
            raise ValueError(
                f"'{ev.name}' is connected to charger '{holder}' at time step {t}; "
                'call away() for that charger first. A vehicle can be connected to one charger only.'
            )

        same_session = (
            state == CONNECTED
            and current_ev == ev.name
            and (session_id is None or session_id == simulation.electric_vehicle_session_id[t])
        )

        session = (
            simulation.electric_vehicle_session_id[t]
            if same_session
            else session_id or f'{key}:{ev.name}:{self.env.episode}:{t}'
        )
        if (soc is not None or ev.name in self._soc_set_this_step) and self._continues_session(
            simulation, t, ev.name, session,
        ):
            raise ValueError(
                f"soc is accepted only when a session starts; '{ev.name}' continues its session at "
                f"'{charger_id}'. CityLearn computes the SOC of a running session."
            )
        if not same_session:
            self._write_away(simulation, t)
            simulation.electric_vehicle_charger_state[t] = CONNECTED
            simulation.electric_vehicle_id[t] = ev.name
            simulation.electric_vehicle_session_id[t] = session

        if departure_steps is not None:
            simulation.electric_vehicle_departure_time[t] = departure_steps
        if required_soc is not None:
            simulation.electric_vehicle_required_soc_departure[t] = required_soc
        if soc is not None:
            self._set_soc(ev, soc)

    def incoming(self, charger_id, ev_id, *, arrival_steps=None, soc_on_arrival=None):
        self._require_writes('incoming')
        key, charger = self._resolve_charger(charger_id, external=True)
        ev = self._resolve_vehicle(ev_id)
        self._require_provider_vehicle(ev)
        t = int(self.env.time_step)
        simulation = charger.charger_simulation
        arrival_steps = None if arrival_steps is None else self._countdown(arrival_steps, 'arrival_steps')
        soc_on_arrival = None if soc_on_arrival is None else _fraction(soc_on_arrival, 'soc_on_arrival')

        current_ev = simulation.electric_vehicle_id[t]
        if simulation.electric_vehicle_charger_state[t] == CONNECTED and current_ev != ev.name:
            raise ValueError(
                f"Charger '{charger_id}' is connected to '{current_ev}' at time step {t}; "
                f"call away('{charger_id}') before announcing '{ev.name}'."
            )

        holder = self._holder(ev.name, t, exclude=key)
        if holder is not None:
            raise ValueError(
                f"'{ev.name}' is connected to charger '{holder}' at time step {t}; "
                f"call away('{holder}') for an external charger or wait for its file schedule to release the vehicle "
                f"before announcing it at '{charger_id}'."
            )

        # A row holds one state: announcing the vehicle connected here means it has left at this
        # step and will come back, so its session ends as with away().
        self._write_away(simulation, t)
        simulation.electric_vehicle_charger_state[t] = INCOMING
        simulation.electric_vehicle_id[t] = ev.name
        if arrival_steps is not None:
            simulation.electric_vehicle_estimated_arrival_time[t] = arrival_steps
        if soc_on_arrival is not None:
            simulation.electric_vehicle_estimated_soc_arrival[t] = soc_on_arrival

    def away(self, charger_id):
        self._require_writes('away')
        _, charger = self._resolve_charger(charger_id, external=True)
        self._write_away(charger.charger_simulation, int(self.env.time_step))

    def set_vehicle_soc(self, ev_id, soc):
        self._require_writes('set_vehicle_soc')
        ev = self._resolve_vehicle(ev_id)
        self._require_provider_vehicle(ev)
        soc = _fraction(soc, 'soc')
        t = int(self.env.time_step)
        running = self._in_running_session(ev.name, t)
        if running is not None:
            raise ValueError(
                f"'{ev.name}' continues its charging session at '{running}' at time step {t}; "
                'CityLearn computes the SOC of a running session. Call away() first if the vehicle has left.'
            )

        self._set_soc(ev, soc)

    def _set_soc(self, ev: 'ElectricVehicle', soc: float):
        battery = ev.battery
        t = int(battery.time_step)
        before = float(battery.soc[t])
        if np.float32(soc) != before:
            battery.force_set_soc(float(soc))
        # An SOC reported by the mobility simulation is known before this step's control action.
        ev._arrival_soc_time_step = t
        self._soc_set_this_step.add(ev.name)
        self._record_soc_write(ev.name, t, before, float(battery.soc[t]))

    def _record_soc_write(self, name: str, t: int, before: float, after: float):
        writes = self._soc_writes.get(name)
        if writes is None:
            rows = max(int(self.env.time_steps), t + 1)
            writes = (np.full(rows, np.nan, dtype='float32'), np.full(rows, np.nan, dtype='float32'))
            self._soc_writes[name] = writes

        before_values, after_values = writes
        if t < len(before_values):
            if np.isnan(before_values[t]):
                before_values[t] = before
            after_values[t] = after

    # ------------------------------------------------------------------- reads

    def vehicle_soc(self, ev_id) -> float:
        battery = self._resolve_vehicle(ev_id).battery
        return float(battery.soc[int(battery.time_step)])

    def charger_energy_kwh(self, charger_id) -> float:
        _, charger = self._resolve_charger(charger_id, external=False)
        t = int(self.env.time_step) - 1
        consumption = charger.electricity_consumption
        if t < 0 or t >= len(consumption):
            return 0.0

        return float(consumption[t])

    def charger_power_kw(self, charger_id) -> float:
        step_hours = max(float(self.env.seconds_per_time_step) / 3600.0, 1.0e-12)
        return self.charger_energy_kwh(charger_id) / step_hours

    # ------------------------------------------------------------------- replay

    def replay_provider(self) -> Optional['MobilityReplay']:
        """Provider that replays this episode's mobility in a business-as-usual sidecar."""

        if self._episode_provider is None or not (self._external or self._soc_writes):
            return None

        rows = {}
        for key, charger in self._external.items():
            simulation = charger.charger_simulation
            rows[key] = {name: np.array(getattr(simulation, name), copy=True) for name in _ROW_DEFAULTS}

        writes = {name: (before.copy(), after.copy()) for name, (before, after) in self._soc_writes.items()}
        return MobilityReplay(rows, writes, int(self.env.time_step))


class MobilityReplay:
    """Replays recorded external charger rows and SOC changes in another environment.

    The rows are copied as written. An SOC that the provider set is applied as the same SOC when
    the replaying vehicle had the same SOC before the write, and otherwise as the same change, so
    that the replaying run keeps its own charging history and adds the same driving consumption.
    """

    def __init__(
        self,
        rows: Mapping[str, Mapping[str, np.ndarray]],
        soc_writes: Mapping[str, Tuple[np.ndarray, np.ndarray]],
        recorded_time_step: int,
    ):
        self._rows = rows
        self._soc_writes = soc_writes
        self._recorded_time_step = int(recorded_time_step)

    def reset(self, env: 'CityLearnEnv') -> None:
        self._apply(env, 0)

    def update(self, env: 'CityLearnEnv', time_step: int) -> None:
        self._apply(env, int(time_step))

    def _apply(self, env: 'CityLearnEnv', t: int):
        if t > self._recorded_time_step:
            return

        service: CityLearnMobilityService = env._mobility_service
        for name, (before_values, after_values) in self._soc_writes.items():
            ev = service._vehicles.get(name)
            if ev is None or t >= len(after_values) or np.isnan(after_values[t]):
                continue
            before = float(ev.battery.soc[int(ev.battery.time_step)])
            if np.float32(before) == before_values[t]:
                value = float(after_values[t])
            else:
                value = float(np.clip(before + float(after_values[t]) - float(before_values[t]), 0.0, 1.0))
            service._set_soc(ev, value)

        for key, fields in self._rows.items():
            charger = service._external.get(key)
            if charger is None:
                continue
            simulation = charger.charger_simulation
            if t >= len(simulation.electric_vehicle_charger_state):
                continue
            for name, values in fields.items():
                if t < len(values):
                    getattr(simulation, name)[t] = values[t]
