# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Drive electric vehicle connections at runtime from an external mobility simulator.

A charger whose schema entry declares ``"charger_simulation": {"source": "external"}`` has no
schedule file. Its schedule rows (connected, incoming or away, EV, session, departure countdown,
required departure SOC, estimated arrival) are written while the episode runs by a
:class:`MobilityProvider`, for example an adapter around SUMO or CARLA. CityLearn then uses those
rows exactly like rows read from a file: for the charger-EV association, the arrival SOC, the
observations, the KPIs, the departure audit and the business-as-usual reference.

The provider writes through :attr:`citylearn.citylearn.CityLearnEnv.mobility`, a
:class:`MobilityInterface`. Writes are accepted only while CityLearn calls the provider:

* :meth:`MobilityProvider.reset` runs inside ``env.reset()``, after the buildings and vehicles are
  reset and before the chargers are associated for time step 0.
* :meth:`MobilityProvider.update` runs inside ``env.step()``, after the energy of the finished
  interval has been computed and the environment has advanced to ``time_step``, and before the
  chargers are associated for ``time_step``. The observations that ``step()`` returns therefore
  already show the connections written here.
* An optional ``finalize(env)`` method reads the settled energy and SOC at the terminal
  transition. Schedule writes are accepted only in ``reset`` and ``update``.
* An optional ``comparison_identity()`` method returns JSON data that identifies the mobility
  inputs, e.g. a hash of the SUMO configuration and the seed. The export comparison evidence
  records it. Runs with different identities do not pair, and runs without one give no
  controller claim.

A vehicle whose charger schedule replays fixed trip energy (``electric_vehicle_trip_energy_kwh``)
follows that schedule; the provider cannot connect it, announce it or set its SOC.

See ``docs/mobility_provider.md`` for the contract, the schema keys and an example.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, List, Optional, Protocol, runtime_checkable

from numpy import bool_

if TYPE_CHECKING:
    from citylearn.citylearn import CityLearnEnv
    from citylearn.internal.mobility import CityLearnMobilityService

__all__ = ['MobilityProvider', 'MobilityInterface']


@runtime_checkable
class MobilityProvider(Protocol):
    """Source of EV connections, arrivals, departures and driving SOC changes.

    Any object with these two methods can be passed as ``CityLearnEnv(mobility_provider=...)`` or
    assigned to ``env.mobility_provider`` before ``env.reset()``.
    """

    def reset(self, env: 'CityLearnEnv') -> None:
        """Start a new episode and write the mobility state of time step 0.

        Called by every ``env.reset()``, including the one the constructor runs when the provider
        is passed to it.
        """

    def update(self, env: 'CityLearnEnv', time_step: int) -> None:
        """Write the mobility state of ``time_step``, the new current time step.

        The energy of interval ``time_step - 1`` is final; read it with
        :meth:`MobilityInterface.vehicle_soc` and :meth:`MobilityInterface.charger_energy_kwh`.
        The provider may advance the mobility simulation to ``time_step`` here.
        """


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, (bool, bool_)):
        raise ValueError(f'{name} must be a number, got {value!r}.')

    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a number, got {value!r}.') from None

    if not math.isfinite(number):
        raise ValueError(f'{name} must be finite, got {value!r}.')

    return number


def _fraction(value: Any, name: str) -> float:
    number = _finite_number(value, name)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f'{name} must be in [0, 1], got {value!r}.')

    return number


def _steps(value: Any, name: str) -> int:
    number = _finite_number(value, name)
    if number < 0.0 or number != int(number):
        raise ValueError(f'{name} must be a non-negative whole number of time steps, got {value!r}.')

    return int(number)


class MobilityInterface:
    """Validated write and read access to the external chargers and vehicles of an environment.

    Charger IDs are the unique charger names of the schema. Vehicle IDs are the names in
    ``electric_vehicles_def``.
    State of charge (SOC) values are fractions in [0, 1].

    A connection applies for the whole control interval. It persists until :meth:`away` or another call
    changes it. The departure and arrival countdowns decrease by one per step and stop at 0.
    """

    def __init__(self, service: 'CityLearnMobilityService'):
        self._service = service

    # ------------------------------------------------------------------ writes

    def connect(
        self,
        charger_id: str,
        ev_id: str,
        *,
        soc: Optional[float] = None,
        departure_steps: Optional[int] = None,
        required_soc: Optional[float] = None,
        session_id: Optional[str] = None,
    ) -> None:
        """Plug ``ev_id`` into the external charger ``charger_id`` at the current time step.

        Parameters
        ----------
        charger_id: str
            External charger.
        ev_id: str
            Vehicle. It must not be connected to another charger at this time step.
        soc: float, optional
            SOC on arrival. Allowed only when this call starts a session. It sets the vehicle's
            SOC like :meth:`set_vehicle_soc`. Without it the session starts from the SOC the
            vehicle has in CityLearn.
        departure_steps: int, optional
            Estimated time steps until departure, including the current step. Values beyond the episode length are stored
            as the episode length, the upper bound of the observation space. Unknown (``-1``)
            when omitted at session start. Kept when omitted on a running session.
        required_soc: float, optional
            SOC the user requires at departure. Unknown when omitted at session start; kept when
            omitted on a running session.
        session_id: str, optional
            Session identity. A different ID for the vehicle already connected here starts a new
            session. The generated ID includes the episode index when omitted at session start.
        """

        self._service.connect(
            charger_id, ev_id, soc=soc, departure_steps=departure_steps, required_soc=required_soc,
            session_id=session_id,
        )

    def incoming(
        self,
        charger_id: str,
        ev_id: str,
        *,
        arrival_steps: Optional[int] = None,
        soc_on_arrival: Optional[float] = None,
    ) -> None:
        """Announce that ``ev_id`` is on its way to the external charger ``charger_id``.

        ``arrival_steps`` (time steps until arrival) and ``soc_on_arrival`` are estimates that the
        observations show; the SOC the session starts with is set by :meth:`connect` or
        :meth:`set_vehicle_soc`.

        A schedule row holds one state per time step. If ``ev_id`` itself is connected to this
        charger, the call means it has left at this time step and will return: its session ends as
        with :meth:`away`. A charger connected to another vehicle must be freed with :meth:`away`
        first. If the vehicle is connected to another external charger, call :meth:`away` on that
        charger before announcing it. For a file-based connection, wait until its schedule releases
        the vehicle.
        """

        self._service.incoming(charger_id, ev_id, arrival_steps=arrival_steps, soc_on_arrival=soc_on_arrival)

    def away(self, charger_id: str) -> None:
        """Leave the external charger ``charger_id`` free (no vehicle connected or incoming)."""

        self._service.away(charger_id)

    def set_vehicle_soc(self, ev_id: str, soc: float) -> None:
        """Set the current SOC of a vehicle that is not in a running charging session.

        Use it for the energy a vehicle consumed or received away from CityLearn's chargers,
        e.g. while driving. An SOC set here is part of the observation of this time step.
        """

        self._service.set_vehicle_soc(ev_id, soc)

    # ------------------------------------------------------------------- reads

    def vehicle_soc(self, ev_id: str) -> float:
        """Current SOC of ``ev_id`` as CityLearn holds it.

        In :meth:`MobilityProvider.update` this is the SOC after the charging of the finished
        interval and the battery's standby loss. For a vehicle that is neither declared external nor
        written in this callback, CityLearn applies its random driving SOC drift after the callback.
        """

        return self._service.vehicle_soc(ev_id)

    def charger_energy_kwh(self, charger_id: str) -> float:
        """Signed AC energy of ``charger_id`` in the last finished interval, in kWh.

        Positive values are drawn from the building (charging), negative values are fed to it
        (vehicle-to-building). Any charger can be read, not only external ones. 0 before the
        first interval.
        """

        return self._service.charger_energy_kwh(charger_id)

    def charger_power_kw(self, charger_id: str) -> float:
        """Average AC power of ``charger_id`` over the last finished interval, in kW."""

        return self._service.charger_power_kw(charger_id)

    @property
    def external_charger_ids(self) -> List[str]:
        """IDs of the chargers whose schedule the provider writes."""

        return self._service.external_charger_ids

    @property
    def external_vehicle_ids(self) -> List[str]:
        """IDs of the vehicles declared ``"external": true``."""

        return self._service.external_vehicle_ids

    @property
    def vehicle_ids(self) -> List[str]:
        """IDs of all vehicles of the environment."""

        return self._service.vehicle_ids
