# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Iterable

from citylearn.energy_model import ElectricHeater, HeatPump
from citylearn.internal import grid_availability
from citylearn.internal.units import energy_kwh_to_power_kw, power_kw_to_energy_kwh

if TYPE_CHECKING:
    from citylearn.citylearn import CityLearnEnv


class PhysicsInvariantError(AssertionError):
    """A hard physics invariant was violated.

    Subclasses ``AssertionError`` so existing handlers keep working, but is raised
    explicitly, so ``python -O`` does not disable the checks.
    """


class CityLearnPhysicsInvariantService:
    """Runtime physics/assertion checks evaluated per control step.

    The net balance rebuilds net consumption from the device series that produced it, so it cannot see a
    wrong device series. The device identities compare each series with the model's own inputs and states
    instead: thermal electricity with the heat output and the COP or efficiency, served energy with the
    demand, battery energy changes with the terminal energy, the efficiency and the discharge reserve, and
    the stored energy of a battery with its degraded capacity.
    """

    # Thermal end uses: (name, heating, device, storage, device output, demand, and the names in non-finite errors).
    THERMAL_SERVICES = tuple(
        (name, heating, f'{name}_device', f'{name}_storage', f'energy_from_{name}_device', f'{name}_demand',
         f'{name} device output', f'{name} storage balance', f'{name} demand')
        for name, heating in (('cooling', False), ('heating', True), ('dhw', True))
    )

    SOC_EPS = 1.0e-4
    ENERGY_EPS = 5.0e-4
    # Floor for step-scaled ENERGY_EPS so float32 noise on ultra-short steps never false-fails (#510).
    ENERGY_EPS_FLOOR = 2.0e-6
    # Device series are stored in float32, whose relative rounding is about 6e-8.
    RELATIVE_EPS = 1.0e-5
    # Stored energy is reconstructed from float32 SOC * capacity; rounding scales with capacity.
    STORAGE_FLOAT32_EPS = 1.0e-6

    def __init__(self, env: "CityLearnEnv"):
        self.env = env
        self._battery_energy_before_actions = None
        self._thermal_storage_before_actions = None
        self._actions_applied_at_step = -1
        # Thermal services of each building, kept only while assert_step_invariants runs: two checks read them.
        self._step_services = None

    def reset(self):
        """Clear per-step snapshots at episode reset so t == 0 pre-action state is distinct from post-action."""
        self._battery_energy_before_actions = None
        self._thermal_storage_before_actions = None
        self._actions_applied_at_step = -1
        self._step_services = None

    def capture_battery_energy_before_actions(self, time_step: int):
        """Snapshot actual SOC after arrivals/losses and before control actions.

        Do not read ``energy_init``: the independent check must detect a model
        that silently replaces measured energy with its operational reserve.
        """
        self._actions_applied_at_step = int(time_step)
        batteries = [
            (f'{building.name}.electrical_storage', building.electrical_storage)
            for building in self.env.buildings
        ]
        batteries.extend((f'{ev.name}.battery', ev.battery)
                         for ev in self.env.electric_vehicles)
        seen = set()
        snapshot = []
        for name, battery in batteries:
            if battery is None or id(battery) in seen:
                continue
            seen.add(id(battery))
            energy = float(battery.soc[time_step]) * float(battery.capacity)
            terminal = self._battery_terminal_energy(battery, time_step)
            snapshot.append((name, battery, energy, battery.stored_energy_transfer, terminal))
        self._battery_energy_before_actions = (int(time_step), snapshot)

        thermal_snapshot = {}
        for building in self.env.buildings:
            for attr in ('cooling_storage', 'heating_storage', 'dhw_storage'):
                storage = getattr(building, attr, None)
                if storage is None or self._to_scalar(getattr(storage, 'capacity', 0.0), 0.0) <= 0.0:
                    continue
                energy = float(storage.soc[time_step]) * float(storage.capacity)
                thermal_snapshot[f'{building.name}.{attr}'] = energy
        self._thermal_storage_before_actions = (int(time_step), thermal_snapshot)

    def _assert_battery_energy_changes(self, time_step: int):
        snapshot = self._battery_energy_before_actions
        self._battery_energy_before_actions = None
        if snapshot is None or snapshot[0] != time_step:
            return
        for name, battery, energy_before, transfer_before, terminal_before in snapshot[1]:
            cap = max(self._to_scalar(getattr(battery, 'capacity', 0.0), 0.0), 0.0)
            events = (
                list(getattr(battery, 'energy_provenance_events', None) or ())
                if getattr(battery, '_energy_event_step', None) == time_step
                else []
            )
            if cap > 0.0:
                loss = self._to_scalar(getattr(battery, 'step_loss_fraction', 0.0), 0.0)
                for ev in events:
                    if ev.get('kind') == 'standby':
                        expected_standby = min(max(float(ev['before']) * (1.0 - loss), 0.0), cap)
                        actual_standby = float(ev['after'])
                        if not (abs(actual_standby - expected_standby) <= self._storage_energy_tolerance(battery, actual_standby, expected_standby)):
                            raise PhysicsInvariantError(
                                f"Battery standby decay mismatch for '{name}' at t={time_step}: "
                                f"after={actual_standby:.6f} kWh, expected={expected_standby:.6f} kWh."
                            )

            energy_after = float(battery.soc[time_step]) * float(battery.capacity)
            expected_change = battery.stored_energy_transfer - transfer_before
            change = energy_after - energy_before
            if not (abs(change - expected_change) <= self._storage_energy_tolerance(battery, change, expected_change)):
                raise PhysicsInvariantError(
                    f"Stored battery energy mismatch for '{name}' at t={time_step}: "
                    f"before={energy_before:.6f} kWh, after={energy_after:.6f} kWh, "
                    f"expected_change={expected_change:.6f} kWh."
                )
            # The transfer journal above cannot see a wrong terminal energy, which is what the building nets.
            # The terminal energy must be the sum of the step's charge and discharge operations, and the stored
            # energy must follow each operation at its own efficiency (one history entry per operation).
            terminal = self._battery_terminal_energy(battery, time_step) - terminal_before
            operations = [float(event['terminal']) for event in events
                          if event.get('kind') == 'transfer']
            operated = sum(operations)
            if not (abs(terminal - operated) <= self._energy_tolerance(terminal, operated, owner=battery)):
                raise PhysicsInvariantError(
                    f"Battery terminal energy does not match its charge and discharge operations for '{name}' "
                    f"at t={time_step}: terminal={terminal:.6f} kWh, operations={operated:.6f} kWh."
                )
            if operations and cap > 0.0:
                step_seconds = max(
                    self._to_scalar(
                        getattr(battery, 'seconds_per_time_step', getattr(self.env, 'seconds_per_time_step', 3600.0)),
                        3600.0,
                    ),
                    1.0,
                )
                operated_in = sum(e for e in operations if e > 0.0)
                operated_out = sum(-e for e in operations if e < 0.0)
                limit_in_kwh = None
                limit_out_kwh = None
                if operated_in > 0.0 and hasattr(battery, '_step_share_power'):
                    max_in_kw = max(self._to_scalar(battery._step_share_power(True, energy_before), 0.0), 0.0)
                    limit_in_kwh = power_kw_to_energy_kwh(max_in_kw, step_seconds)
                    if not (operated_in <= limit_in_kwh + self._energy_tolerance(operated_in, limit_in_kwh, owner=battery)):
                        raise PhysicsInvariantError(
                            f"Battery charge power curve/limit exceeded for '{name}' at t={time_step}: "
                            f"charge={operated_in:.6f} kWh, limit={limit_in_kwh:.6f} kWh/step."
                        )
                if operated_out > 0.0 and hasattr(battery, '_step_share_power'):
                    max_out_kw = max(self._to_scalar(battery._step_share_power(False, energy_before), 0.0), 0.0)
                    limit_out_kwh = power_kw_to_energy_kwh(max_out_kw, step_seconds)
                    if not (operated_out <= limit_out_kwh + self._energy_tolerance(operated_out, limit_out_kwh, owner=battery)):
                        raise PhysicsInvariantError(
                            f"Battery discharge power curve/limit exceeded for '{name}' at t={time_step}: "
                            f"discharge={operated_out:.6f} kWh, limit={limit_out_kwh:.6f} kWh/step."
                        )
                if (
                    operated_in > 0.0
                    and operated_out > 0.0
                    and limit_in_kwh is not None
                    and limit_out_kwh is not None
                    and limit_in_kwh > 0.0
                    and limit_out_kwh > 0.0
                ):
                    duty_share = operated_in / limit_in_kwh + operated_out / limit_out_kwh
                    duty_tol = 1.0e-5 + self._step_energy_eps(battery) / max(min(limit_in_kwh, limit_out_kwh), 1.0e-9)
                    if not (duty_share <= 1.0 + duty_tol):
                        raise PhysicsInvariantError(
                            f"Battery combined charge/discharge step duty exceeded for '{name}' at t={time_step}: "
                            f"duty={duty_share:.6f} > 1.0."
                        )
            # Only the last entries are read: copying the whole history made each step cost grow with the episode.
            history = getattr(battery, 'efficiency_history', None)
            history = () if history is None else history
            efficiencies = (list(history[-len(operations):]) if operations and len(history) >= len(operations)
                            else [battery.efficiency]*len(operations))
            expected = 0.0
            for energy, efficiency in zip(operations, efficiencies):
                one_way = max(float(efficiency), 1.0e-12)**0.5
                expected += energy*one_way if energy >= 0.0 else energy/one_way
            if not (abs(change - expected) <= self._storage_energy_tolerance(battery, change, expected)):
                raise PhysicsInvariantError(
                    f"Battery energy change does not match its terminal energy for '{name}' at t={time_step}: "
                    f"stored change={change:.6f} kWh, terminal={terminal:.6f} kWh, expected stored change={expected:.6f} kWh."
                )
            depth_of_discharge = getattr(battery, 'depth_of_discharge', None)
            if any(energy < 0.0 for energy in operations) and depth_of_discharge is not None:
                # A discharge stops at the reserve, or at the stored energy if standby losses already took it lower.
                reserve = min(max(1.0 - float(depth_of_discharge), 0.0)*float(battery.capacity), energy_before)
                if not (energy_after >= reserve - self._storage_energy_tolerance(battery, energy_after, reserve)):
                    raise PhysicsInvariantError(
                        f"Battery discharged below its depth-of-discharge reserve for '{name}' at t={time_step}: "
                        f"stored={energy_after:.6f} kWh, reserve={reserve:.6f} kWh."
                    )
            if cap > 0.0 and time_step > 0 and not any(ev.get('kind') == 'external' for ev in events):
                loss = self._to_scalar(getattr(battery, 'step_loss_fraction', 0.0), 0.0)
                prev_soc = self._state(battery.soc, time_step - 1, f'{name} previous soc')
                expected_before = min(max(prev_soc * (1.0 - loss), 0.0), 1.0) * cap
                if not (abs(energy_before - expected_before) <= self._storage_energy_tolerance(battery, energy_before, expected_before)):
                    raise PhysicsInvariantError(
                        f"Battery pre-action energy mismatch after standby loss for '{name}' at t={time_step}: "
                        f"before_actions={energy_before:.6f} kWh, expected={expected_before:.6f} kWh."
                    )

    def _battery_terminal_energy(self, battery, time_step: int) -> float:
        """Net energy at the battery terminals at ``time_step``, in control-step kWh (charge positive)."""

        return self._state(battery.electricity_consumption, time_step, 'battery electricity')

    # The checks test their condition inline and format the message only for a violation: formatting it at
    # every step cost more than the checks themselves.
    @staticmethod
    def _require(condition: bool, message: str):
        if not condition:
            raise PhysicsInvariantError(message)

    @staticmethod
    def _state(values, idx: int, name: str, default: float = 0.0) -> float:
        """Read a simulated state value; a NaN or inf value is a violation, not zero."""

        try:
            value = values[idx]
        except (IndexError, KeyError, TypeError):
            return float(default)

        try:
            scalar = float(value)
        except (TypeError, ValueError):
            return float(default)

        if not math.isfinite(scalar):
            raise PhysicsInvariantError(f'Non-finite {name}: {scalar!r}.')

        return scalar

    @staticmethod
    def _to_scalar(value, default: float = 0.0) -> float:
        try:
            scalar = float(value)
        except (TypeError, ValueError):
            return float(default)

        if not math.isfinite(scalar):
            return float(default)

        return scalar

    @staticmethod
    def _safe_index(values, idx: int, default: float = 0.0) -> float:
        """Read a state value at ``idx``; missing values default, non-finite values are violations.

        The same as ``_state(values, idx, 'value', default)``, written out because it runs about ten times
        per building and step.
        """

        try:
            value = values[idx]
        except (IndexError, KeyError, TypeError):
            return float(default)

        try:
            scalar = float(value)
        except (TypeError, ValueError):
            return float(default)

        if not math.isfinite(scalar):
            raise PhysicsInvariantError(f'Non-finite value: {scalar!r}.')

        return scalar

    def assert_step_invariants(self, time_step: int):
        """Raise ``PhysicsInvariantError`` (an ``AssertionError``) if hard physics invariants are violated."""

        t = int(max(time_step, 0))
        buildings = list(self.env.buildings)
        topology = getattr(self.env, "_topology_service", None)
        if (
            getattr(self.env, "topology_mode", "static") == "dynamic"
            and topology is not None
            and hasattr(topology, "active_member_ids_at")
        ):
            active_member_ids = set(topology.active_member_ids_at(t))
            buildings = [
                building
                for building in buildings
                if str(getattr(building, "name", "")) in active_member_ids
            ]

        checks = (
            self._assert_building_energy_balance,
            self._assert_thermal_device_conversion,
            self._assert_served_energy_within_demand,
            self._assert_thermal_storage_balance,
            self._assert_outage_local_balance,
            self._assert_soc_bounds,
            self._assert_storage_power_bounds,
            self._assert_charger_power_bounds,
            self._assert_charger_efficiency,
            self._assert_electrical_service_limits,
        )
        # The thermal services are read once per building and step and shared by the checks that use them.
        self._step_services = {}
        try:
            for building in buildings:
                for check in checks:
                    try:
                        check(building, t)
                    except PhysicsInvariantError as error:
                        if str(error).startswith('Non-finite'):
                            raise PhysicsInvariantError(
                                f"{error} Found by {check.__name__.lstrip('_')} for '{building.name}' at t={t}."
                            ) from None
                        raise
        finally:
            self._step_services = None
            self._thermal_storage_before_actions = None
        self._assert_battery_energy_changes(t)

    def _assert_building_energy_balance(self, building, t: int):
        if bool(getattr(building, "power_outage", False)):
            return

        net = self._safe_index(building.net_electricity_consumption, t, 0.0)
        unique_thermal = {
            id(d): d
            for d in (building.cooling_device, building.heating_device, building.dhw_device)
            if d is not None
        }
        terms = (
            sum(self._safe_index(dev.electricity_consumption, t, 0.0) for dev in unique_thermal.values())
            + self._safe_index(building.non_shiftable_load_device.electricity_consumption, t, 0.0)
            + self._safe_index(building.electrical_storage.electricity_consumption, t, 0.0)
            + self._safe_index(building.solar_generation, t, 0.0)
            + self._safe_index(building.chargers_electricity_consumption, t, 0.0)
            + self._safe_index(building.deferrable_appliances_electricity_consumption, t, 0.0)
            + self._safe_index(getattr(building, 'escalators_electricity_consumption', []), t, 0.0)
        )

        if not (abs(net - terms) <= self._energy_tolerance(net, terms, owner=building)):
            raise PhysicsInvariantError(
                f"Net energy balance mismatch for '{building.name}' at t={t}: "
                f"net={net:.6f} kWh, terms={terms:.6f} kWh."
            )

        if hasattr(building, 'pv_curtailment'):
            curtailment = self._safe_index(building.pv_curtailment, t, 0.0)
            if not (abs(curtailment) <= self._step_energy_eps(building)):
                raise PhysicsInvariantError(
                    f"Non-zero PV curtailment outside outage for '{building.name}' at t={t}: "
                    f"curtailment={curtailment:.6f} kWh."
                )

    def _step_energy_eps(self, owner=None) -> float:
        seconds = self._to_scalar(
            getattr(owner, 'seconds_per_time_step', getattr(self.env, 'seconds_per_time_step', 3600.0)),
            3600.0,
        )
        step_hours = max(seconds, 0.0) / 3600.0
        return max(self.ENERGY_EPS * step_hours, self.ENERGY_EPS_FLOOR)

    def _energy_tolerance(self, *values: float, owner=None) -> float:
        return self._step_energy_eps(owner) + self.RELATIVE_EPS*max([*map(abs, values), 0.0])

    def _storage_energy_tolerance(self, storage, *values: float) -> float:
        cap = max(self._to_scalar(getattr(storage, 'capacity', 0.0), 0.0), 0.0)
        return self._energy_tolerance(*values, owner=storage) + self.STORAGE_FLOAT32_EPS*cap

    @staticmethod
    def _step_ratio(owner) -> float:
        ratio = getattr(owner, 'time_step_ratio', None)
        return 1.0 if ratio in (None, 0) else float(ratio)

    def _thermal_services(self, building, t: int):
        """Thermal end uses at step ``t`` as (name, device, heating, output kWh, demand kWh, served kWh).

        Output is the device's heat to the building plus its storage charge, in control-step kWh; demand and
        served heat (device plus storage discharge) are in dataset-resolution kWh, the unit of the demand series.
        """

        # getattr: a service unpickled from an earlier release has no cache attribute.
        cache = getattr(self, '_step_services', None)
        if cache is not None:
            key = (id(building), t)
            services = cache.get(key)
            if services is None:
                services = cache[key] = self._read_thermal_services(building, t)
            return services
        return self._read_thermal_services(building, t)

    def _read_thermal_services(self, building, t: int):
        ratio = self._step_ratio(building)
        services = []
        state = self._state
        for (name, heating, device_attribute, storage_attribute, output_attribute, demand_attribute,
             output_label, balance_label, demand_label) in self.THERMAL_SERVICES:
            device = getattr(building, device_attribute, None)
            if device is None:
                continue
            storage = getattr(building, storage_attribute, None)
            from_device = state(getattr(building, output_attribute), t, output_label)
            balance = state(getattr(storage, 'energy_balance', []), t, balance_label)
            demand = state(getattr(building, demand_attribute), t, demand_label)
            output = from_device*ratio + max(balance, 0.0)
            served = from_device + max(-balance, 0.0)/ratio
            services.append((name, device, heating, output, demand, served))
        return services

    def _assert_thermal_device_conversion(self, building, t: int):
        """Electricity of each heat pump and electric heater times its COP or efficiency equals its heat output."""

        temperature = self._state(building.weather.outdoor_dry_bulb_temperature, t, 'outdoor dry bulb temperature')
        # A device that serves several end uses (a heat pump for heating and DHW, say) draws their sum.
        devices = {}
        for name, device, heating, output, _, _ in self._thermal_services(building, t):
            if isinstance(device, HeatPump):
                factor = float(device.get_cop(temperature, heating))
            elif isinstance(device, ElectricHeater):
                factor = float(device.efficiency)
            else:
                continue
            names, expected, _ = devices.get(id(device), ((), 0.0, device))
            devices[id(device)] = (names + (name,), expected + output/max(factor, 1.0e-12), device)

        # At t == 0 before actions, `_clip_outage_electric_loads_to_local_supply()` clips device electricity
        # to islanded supply without changing the reset-populated heat outputs; on every controlled step
        # (including t > 0 outages), heat output and electricity must match strictly (#510).
        pre_action_outage = (
            bool(getattr(building, 'power_outage', False))
            and t == 0
            and getattr(self, '_actions_applied_at_step', -1) != 0
        )
        for names, expected, device in devices.values():
            label = '/'.join(names)
            electricity = self._state(device.electricity_consumption, t, f'{label} device electricity')
            tolerance = self._energy_tolerance(electricity, expected, owner=building)
            consistent = (electricity <= expected + tolerance if pre_action_outage
                          else abs(electricity - expected) <= tolerance)
            if not consistent:
                raise PhysicsInvariantError(
                    f"Thermal device conversion mismatch for '{building.name}' ({label}) at t={t}: "
                    f"electricity={electricity:.6f} kWh, heat output/COP={expected:.6f} kWh."
                )

    def _assert_served_energy_within_demand(self, building, t: int):
        """Served cooling, heating, DHW and non-shiftable load never exceed their demand."""

        for name, _, _, _, demand, served in self._thermal_services(building, t):
            if not (served <= demand + self._energy_tolerance(served, demand, owner=building)):
                raise PhysicsInvariantError(
                    f"Served {name} energy exceeds demand for '{building.name}' at t={t}: "
                    f"served={served:.6f} kWh, demand={demand:.6f} kWh."
                )

        device = getattr(building, 'non_shiftable_load_device', None)
        if device is None:
            return
        served = self._state(device.electricity_consumption, t, 'non-shiftable load electricity')
        demand = self._state(building.non_shiftable_load, t, 'non-shiftable load')*self._step_ratio(building)
        if not (served <= demand + self._energy_tolerance(served, demand, owner=building)):
            raise PhysicsInvariantError(
                f"Served non-shiftable load exceeds demand for '{building.name}' at t={t}: "
                f"served={served:.6f} kWh, demand={demand:.6f} kWh."
            )

    def _assert_thermal_storage_balance(self, building, t: int):
        """Thermal storage SOC follows standby decay and charge/discharge balance at one-way efficiency."""

        step_seconds = max(self._to_scalar(getattr(building, 'seconds_per_time_step', 1.0), 1.0), 1.0)
        snapshot = getattr(self, '_thermal_storage_before_actions', None)
        snapshot_map = snapshot[1] if snapshot is not None and snapshot[0] == t else None

        for attr in ('cooling_storage', 'heating_storage', 'dhw_storage'):
            storage = getattr(building, attr, None)
            if storage is None:
                continue
            cap = self._to_scalar(getattr(storage, 'capacity', 0.0), 0.0)
            if cap <= 0.0:
                continue

            label = f'{building.name}.{attr}'
            soc_now = self._state(storage.soc, t, f'{attr} soc')
            energy_after = soc_now * cap
            balance = self._state(storage.energy_balance, t, f'{attr} energy balance')
            one_way = max(self._to_scalar(getattr(storage, 'one_way_efficiency', 1.0), 1.0), 1.0e-12)

            max_in = getattr(storage, 'max_input_power', None)
            if max_in is not None:
                limit_in = power_kw_to_energy_kwh(max(self._to_scalar(max_in, 0.0), 0.0), step_seconds)
                if not (balance <= limit_in + self._energy_tolerance(balance, limit_in, owner=building)):
                    raise PhysicsInvariantError(
                        f"Thermal storage charge power bound exceeded for '{label}' at t={t}: "
                        f"balance={balance:.6f} kWh, limit={limit_in:.6f} kWh/step."
                    )
            max_out = getattr(storage, 'max_output_power', None)
            if max_out is not None:
                limit_out = power_kw_to_energy_kwh(max(self._to_scalar(max_out, 0.0), 0.0), step_seconds)
                if not (-balance <= limit_out + self._energy_tolerance(balance, limit_out, owner=building)):
                    raise PhysicsInvariantError(
                        f"Thermal storage discharge power bound exceeded for '{label}' at t={t}: "
                        f"balance={balance:.6f} kWh, limit={limit_out:.6f} kWh/step."
                    )

            events = (
                list(getattr(storage, 'energy_provenance_events', None) or ())
                if getattr(storage, '_energy_event_step', None) == t
                else []
            )
            external_indices = [idx for idx, ev in enumerate(events) if ev.get('kind') == 'external']
            if external_indices:
                last_ext = external_indices[-1]
                energy_before = float(events[last_ext]['after'])
                post_events = events[last_ext + 1:]
            else:
                if t == 0:
                    energy_before = self._to_scalar(getattr(storage, 'initial_soc', 0.0), 0.0) * cap
                else:
                    prev_soc = self._state(storage.soc, t - 1, f'{attr} previous soc')
                    loss = self._to_scalar(getattr(storage, 'step_loss_fraction', 0.0), 0.0)
                    energy_before = min(max(prev_soc * (1.0 - loss), 0.0), 1.0) * cap
                post_events = events
                if snapshot_map is not None and label in snapshot_map:
                    snap_before = snapshot_map[label]
                    if not (abs(snap_before - energy_before) <= self._storage_energy_tolerance(storage, snap_before, energy_before)):
                        raise PhysicsInvariantError(
                            f"Thermal storage standby balance mismatch for '{label}' at t={t}: "
                            f"before_actions={snap_before:.6f} kWh, expected={energy_before:.6f} kWh."
                        )

            transfers = [float(ev['terminal']) for ev in post_events if ev.get('kind') == 'transfer']
            if transfers:
                operated_in = sum(e for e in transfers if e > 0.0)
                operated_out = sum(-e for e in transfers if e < 0.0)
                if max_in is not None:
                    limit_in = power_kw_to_energy_kwh(max(self._to_scalar(max_in, 0.0), 0.0), step_seconds)
                    if not (operated_in <= limit_in + self._energy_tolerance(operated_in, limit_in, owner=building)):
                        raise PhysicsInvariantError(
                            f"Thermal storage charge power bound exceeded for '{label}' at t={t}: "
                            f"charge={operated_in:.6f} kWh, limit={limit_in:.6f} kWh/step."
                        )
                if max_out is not None:
                    limit_out = power_kw_to_energy_kwh(max(self._to_scalar(max_out, 0.0), 0.0), step_seconds)
                    if not (operated_out <= limit_out + self._energy_tolerance(operated_out, limit_out, owner=building)):
                        raise PhysicsInvariantError(
                            f"Thermal storage discharge power bound exceeded for '{label}' at t={t}: "
                            f"discharge={operated_out:.6f} kWh, limit={limit_out:.6f} kWh/step."
                        )
                if max_in is not None and max_out is not None and operated_in > 0.0 and operated_out > 0.0:
                    limit_in = power_kw_to_energy_kwh(max(self._to_scalar(max_in, 0.0), 0.0), step_seconds)
                    limit_out = power_kw_to_energy_kwh(max(self._to_scalar(max_out, 0.0), 0.0), step_seconds)
                    if limit_in > 0.0 and limit_out > 0.0:
                        duty_share = operated_in / limit_in + operated_out / limit_out
                        duty_tol = 1.0e-5 + self._step_energy_eps(storage) / max(min(limit_in, limit_out), 1.0e-9)
                        if not (duty_share <= 1.0 + duty_tol):
                            raise PhysicsInvariantError(
                                f"Thermal storage combined charge/discharge step duty exceeded for '{label}' at t={t}: "
                                f"duty={duty_share:.6f} > 1.0."
                            )
            if len(transfers) > 1:
                operated = sum(transfers)
                if not (abs(balance - operated) <= self._energy_tolerance(balance, operated, owner=building)):
                    raise PhysicsInvariantError(
                        f"Thermal storage balance mismatch for '{label}' at t={t}: "
                        f"balance={balance:.6f} kWh, operations={operated:.6f} kWh."
                    )
                expected_change = sum(e * one_way if e >= 0.0 else e / one_way for e in transfers)
            else:
                expected_change = balance * one_way if balance >= 0.0 else balance / one_way

            change = energy_after - energy_before
            if not (abs(change - expected_change) <= self._storage_energy_tolerance(storage, change, expected_change)):
                raise PhysicsInvariantError(
                    f"Thermal storage energy balance mismatch for '{label}' at t={t}: "
                    f"before={energy_before:.6f} kWh, after={energy_after:.6f} kWh, "
                    f"balance={balance:.6f} kWh, expected_change={expected_change:.6f} kWh."
                )

    def _assert_outage_local_balance(self, building, t: int):
        outage_signal = self._safe_index(getattr(building, "power_outage_signal", []), t, 0.0)
        if not bool(getattr(building, "simulate_power_outage", False)) or outage_signal == 0.0:
            return

        eps = self._step_energy_eps(building)
        net = self._safe_index(building.net_electricity_consumption, t, 0.0)
        if not (abs(net) <= eps):
            raise PhysicsInvariantError(
                f"Non-zero grid exchange during outage for '{building.name}' at t={t}: "
                f"net={net:.6f} kWh, expected=0 kWh."
            )

        solar_generation = self._safe_index(building.solar_generation, t, 0.0)
        storage_energy = self._safe_index(building.electrical_storage.electricity_consumption, t, 0.0)
        charger_energy = self._safe_index(building.chargers_electricity_consumption, t, 0.0)

        chargers = building.electric_vehicle_chargers or ()
        if chargers:
            charger_flows = [self._safe_index(charger.electricity_consumption, t, 0.0) for charger in chargers]
            charger_net = sum(charger_flows)
            if not (abs(charger_net - charger_energy) <= self._energy_tolerance(charger_net, charger_energy, owner=building)):
                raise PhysicsInvariantError(
                    f"Outage charger aggregate mismatch for '{building.name}' at t={t}: "
                    f"sum={charger_net:.6f} kWh, building={charger_energy:.6f} kWh."
                )
            charger_charge = sum(max(flow, 0.0) for flow in charger_flows)
            charger_discharge = sum(max(-flow, 0.0) for flow in charger_flows)
        else:
            charger_charge = max(charger_energy, 0.0)
            charger_discharge = max(-charger_energy, 0.0)

        if not bool(getattr(building, 'outage_vehicle_to_building', False)) and charger_discharge > eps:
            raise PhysicsInvariantError(
                f"EV charger discharged during outage without vehicle-to-building enabled for '{building.name}' "
                f"at t={t}: charger_discharge={charger_discharge:.6f} kWh."
            )

        pv_available = max(-solar_generation, 0.0)
        storage_discharge = max(-storage_energy, 0.0) + charger_discharge
        local_sources = pv_available + storage_discharge
        unique_thermal = {
            id(d): d
            for d in (building.cooling_device, building.heating_device, building.dhw_device)
            if d is not None
        }
        local_loads = (
            sum(self._safe_index(dev.electricity_consumption, t, 0.0) for dev in unique_thermal.values())
            + self._safe_index(building.non_shiftable_load_device.electricity_consumption, t, 0.0)
            + max(storage_energy, 0.0)
            + charger_charge
            + self._safe_index(building.deferrable_appliances_electricity_consumption, t, 0.0)
            + self._safe_index(getattr(building, 'escalators_electricity_consumption', []), t, 0.0)
        )

        if not (local_loads <= local_sources + self._energy_tolerance(local_loads, local_sources, owner=building)):
            raise PhysicsInvariantError(
                f"Outage local energy balance violated for '{building.name}' at t={t}: "
                f"loads={local_loads:.6f} kWh, local_sources={local_sources:.6f} kWh."
            )

        # Storage discharges only into the islanded load that PV leaves (#229).
        uncovered_load = max(local_loads - pv_available, 0.0)
        if not (storage_discharge <= uncovered_load + self._energy_tolerance(storage_discharge, uncovered_load, owner=building)):
            raise PhysicsInvariantError(
                f"Outage storage discharge exceeds the load not covered by PV for '{building.name}' at t={t}: "
                f"discharge={storage_discharge:.6f} kWh, uncovered_load={uncovered_load:.6f} kWh."
            )

        if hasattr(building, 'pv_curtailment'):
            curtailment = self._safe_index(building.pv_curtailment, t, 0.0)
            expected_curtailment = max(local_sources - local_loads, 0.0)
            tol = self._energy_tolerance(curtailment, expected_curtailment, pv_available, owner=building)
            if not (-eps <= curtailment <= pv_available + tol and abs(curtailment - expected_curtailment) <= tol):
                raise PhysicsInvariantError(
                    f"Outage PV curtailment mismatch for '{building.name}' at t={t}: "
                    f"curtailment={curtailment:.6f} kWh, expected={expected_curtailment:.6f} kWh, "
                    f"available_pv={pv_available:.6f} kWh."
                )

    def _assert_soc_bounds(self, building, t: int):
        for name in ("cooling_storage", "heating_storage", "dhw_storage", "electrical_storage"):
            storage = getattr(building, name, None)
            if storage is None:
                continue

            soc = self._safe_index(getattr(storage, "soc", []), t, 0.0)
            if not (-self.SOC_EPS <= soc <= 1.0 + self.SOC_EPS):
                raise PhysicsInvariantError(
                    f"{name} SOC out of bounds for '{building.name}' at t={t}: soc={soc:.6f}."
                )
            self._assert_declared_soc_envelope(f"{building.name}.{name}", storage, soc, t)
            self._assert_within_degraded_capacity(f"{building.name}.{name}", storage, soc, t)

        for charger in building.electric_vehicle_chargers or []:
            for ev in self._iter_charger_evs(charger):
                soc = self._safe_index(ev.battery.soc, t, 0.0)
                if not (-self.SOC_EPS <= soc <= 1.0 + self.SOC_EPS):
                    raise PhysicsInvariantError(
                        f"EV SOC out of bounds for '{ev.name}' at t={t}: soc={soc:.6f}."
                    )
                self._assert_declared_soc_envelope(f"{ev.name}.battery", ev.battery, soc, t)
                self._assert_within_degraded_capacity(f"{ev.name}.battery", ev.battery, soc, t)

    def _assert_declared_soc_envelope(self, name: str, battery, soc: float, t: int):
        max_soc = getattr(battery, "max_soc", None)
        if max_soc is None:
            return
        max_soc_f = self._to_scalar(max_soc, 1.0)
        if not (soc <= max_soc_f + self.SOC_EPS):
            raise PhysicsInvariantError(
                f"SOC exceeds declared max_soc for '{name}' at t={t}: soc={soc:.6f}, max_soc={max_soc_f:.6f}."
            )

    def _assert_within_degraded_capacity(self, name: str, battery, soc: float, t: int):
        """A battery stores at most its degraded capacity at the start of the step (#487)."""

        before = getattr(battery, "capacity_before_step", None)
        if before is None:
            return
        limit = math.nan
        if 0 <= t < len(before):
            limit = float(before[t])
        if not math.isfinite(limit):
            limit = self._to_scalar(getattr(battery, "degraded_capacity", math.nan), math.nan)
        if not math.isfinite(limit):
            return
        stored = soc*self._to_scalar(battery.capacity, 0.0)
        if not (stored <= limit + self._storage_energy_tolerance(battery, stored, limit)):
            raise PhysicsInvariantError(
                f"Stored energy exceeds its degraded capacity for '{name}' at t={t}: "
                f"stored={stored:.6f} kWh, degraded capacity={limit:.6f} kWh."
            )

    def _assert_storage_power_bounds(self, building, t: int):
        step_seconds = max(self._to_scalar(getattr(building, 'seconds_per_time_step', 1.0), 1.0), 1.0)
        battery = getattr(building, "electrical_storage", None)
        if battery is None:
            return

        nominal_power_kw = self._to_scalar(getattr(battery, "nominal_power", 0.0), 0.0)
        if nominal_power_kw <= 0.0:
            return

        energy_kwh = self._safe_index(building.electrical_storage_electricity_consumption, t, 0.0)
        max_ch_kw = min(nominal_power_kw, self._to_scalar(getattr(battery, "max_charge_kw", nominal_power_kw), nominal_power_kw))
        max_dis_kw = min(nominal_power_kw, self._to_scalar(getattr(battery, "max_discharge_kw", nominal_power_kw), nominal_power_kw))
        max_charge_kwh = power_kw_to_energy_kwh(max(max_ch_kw, 0.0), step_seconds)
        max_discharge_kwh = power_kw_to_energy_kwh(max(max_dis_kw, 0.0), step_seconds)
        if not (energy_kwh <= max_charge_kwh + self._energy_tolerance(energy_kwh, max_charge_kwh, owner=building)):
            raise PhysicsInvariantError(
                f"Battery power bound exceeded for '{building.name}' at t={t}: "
                f"energy={energy_kwh:.6f} kWh, limit={max_charge_kwh:.6f} kWh/step."
            )
        if not (-energy_kwh <= max_discharge_kwh + self._energy_tolerance(energy_kwh, max_discharge_kwh, owner=building)):
            raise PhysicsInvariantError(
                f"Battery power bound exceeded for '{building.name}' at t={t}: "
                f"energy={energy_kwh:.6f} kWh, limit={-max_discharge_kwh:.6f} kWh/step."
            )

    def _assert_charger_power_bounds(self, building, t: int):
        step_seconds = max(self._to_scalar(getattr(building, 'seconds_per_time_step', 1.0), 1.0), 1.0)

        for charger in building.electric_vehicle_chargers or []:
            max_ch_kw = max(self._to_scalar(getattr(charger, "max_charging_power", 0.0), 0.0), 0.0)
            max_dis_kw = max(self._to_scalar(getattr(charger, "max_discharging_power", 0.0), 0.0), 0.0)
            max_charge_kwh = power_kw_to_energy_kwh(max_ch_kw, step_seconds)
            max_discharge_kwh = power_kw_to_energy_kwh(max_dis_kw, step_seconds)

            applied_energy_kwh = self._safe_index(charger.electricity_consumption, t, 0.0)
            commanded_energy_kwh = self._safe_index(charger.past_charging_action_values_kwh, t, 0.0)

            if applied_energy_kwh > max_charge_kwh + self._energy_tolerance(applied_energy_kwh, max_charge_kwh, owner=building):
                raise PhysicsInvariantError(
                    f"Charger power bound exceeded (charging) at '{building.name}:{charger.charger_id}' t={t}: "
                    f"applied={applied_energy_kwh:.6f} kWh, limit={max_charge_kwh:.6f} kWh/step."
                )
            if -applied_energy_kwh > max_discharge_kwh + self._energy_tolerance(applied_energy_kwh, max_discharge_kwh, owner=building):
                raise PhysicsInvariantError(
                    f"Charger power bound exceeded (discharging) at '{building.name}:{charger.charger_id}' t={t}: "
                    f"applied={applied_energy_kwh:.6f} kWh, limit={-max_discharge_kwh:.6f} kWh/step."
                )
            if commanded_energy_kwh > max_charge_kwh + self._energy_tolerance(commanded_energy_kwh, max_charge_kwh, owner=building):
                raise PhysicsInvariantError(
                    f"Charger command bound exceeded (charging) at '{building.name}:{charger.charger_id}' t={t}: "
                    f"commanded={commanded_energy_kwh:.6f} kWh, limit={max_charge_kwh:.6f} kWh/step."
                )
            if -commanded_energy_kwh > max_discharge_kwh + self._energy_tolerance(commanded_energy_kwh, max_discharge_kwh, owner=building):
                raise PhysicsInvariantError(
                    f"Charger command bound exceeded (discharging) at '{building.name}:{charger.charger_id}' t={t}: "
                    f"commanded={commanded_energy_kwh:.6f} kWh, limit={-max_discharge_kwh:.6f} kWh/step."
                )

    def _assert_charger_efficiency(self, building, t: int):
        """EV charger AC energy and connected EV battery DC terminal energy match the charger efficiency curve."""

        for charger in getattr(building, 'electric_vehicle_chargers', None) or []:
            ac_energy = self._safe_index(charger.electricity_consumption, t, 0.0)
            ev = getattr(charger, 'connected_electric_vehicle', None)
            if ev is None:
                if abs(ac_energy) > self._step_energy_eps(building):
                    raise PhysicsInvariantError(
                        f"Disconnected charger recorded AC energy at '{building.name}:{charger.charger_id}' "
                        f"t={t}: ac={ac_energy:.6f} kWh."
                    )
                continue

            step_seconds = max(
                self._to_scalar(
                    getattr(charger, 'seconds_per_time_step', getattr(building, 'seconds_per_time_step', 1.0)),
                    1.0,
                ),
                1.0,
            )
            max_ch_kw = max(self._to_scalar(getattr(charger, 'max_charging_power', 0.0), 0.0), 0.0)
            max_dis_kw = max(self._to_scalar(getattr(charger, 'max_discharging_power', 0.0), 0.0), 0.0)

            def _check_pair(ac_val: float, dc_val: float):
                if ac_val >= 0.0:
                    norm_p = (
                        abs(energy_kwh_to_power_kw(ac_val, step_seconds)) / max(max_ch_kw, 1.0e-12)
                        if max_ch_kw > 0.0 else 0.0
                    )
                    eff = float(charger.get_efficiency(norm_p, True))
                    expected_dc = ac_val * eff
                    tol = self._energy_tolerance(dc_val, expected_dc, ac_val, owner=building)
                    if abs(dc_val - expected_dc) > tol:
                        raise PhysicsInvariantError(
                            f"EV charger AC-to-DC conversion mismatch at '{building.name}:{charger.charger_id}' "
                            f"t={t}: ac={ac_val:.6f} kWh, dc={dc_val:.6f} kWh, eff={eff:.6f}, "
                            f"expected_dc={expected_dc:.6f} kWh."
                        )
                else:
                    norm_p = (
                        abs(energy_kwh_to_power_kw(ac_val, step_seconds)) / max(max_dis_kw, 1.0e-12)
                        if max_dis_kw > 0.0 else 0.0
                    )
                    eff = float(charger.get_efficiency(norm_p, False))
                    expected_ac = dc_val * eff
                    tol = self._energy_tolerance(ac_val, expected_ac, dc_val, owner=building)
                    if abs(ac_val - expected_ac) > tol:
                        raise PhysicsInvariantError(
                            f"EV charger DC-to-AC conversion mismatch at '{building.name}:{charger.charger_id}' "
                            f"t={t}: ac={ac_val:.6f} kWh, dc={dc_val:.6f} kWh, eff={eff:.6f}, "
                            f"expected_ac={expected_ac:.6f} kWh."
                        )

            events = (
                [
                    event for event in (getattr(ev.battery, 'energy_provenance_events', None) or ())
                    if event.get('kind') == 'transfer'
                ]
                if getattr(ev.battery, '_energy_event_step', None) == t
                else []
            )
            nonzero_events = [
                event for event in events
                if abs(float(event.get('bus', 0.0))) > 0.0 or abs(float(event.get('terminal', 0.0))) > 0.0
            ]
            if len(nonzero_events) > 1:
                bus_sum = sum(float(event['bus']) for event in nonzero_events)
                if abs(ac_energy - bus_sum) > self._energy_tolerance(ac_energy, bus_sum, owner=building):
                    raise PhysicsInvariantError(
                        f"EV charger AC energy does not match transfer journal at '{building.name}:{charger.charger_id}' "
                        f"t={t}: ac={ac_energy:.6f} kWh, journal={bus_sum:.6f} kWh."
                    )
                for event in nonzero_events:
                    _check_pair(float(event['bus']), float(event['terminal']))
            else:
                dc_energy = self._state(ev.battery.electricity_consumption, t, f'{ev.name} battery electricity')
                _check_pair(ac_energy, dc_energy)

    def _assert_electrical_service_limits(self, building, t: int):
        """Three-phase and single-phase electrical-service limits bind controllable storage and EV chargers."""

        if not getattr(building, '_electrical_service_enabled', False) or bool(getattr(building, 'power_outage', False)):
            return

        allocation = getattr(building, '_electrical_service_allocation', None)
        if allocation is None or allocation[0] != t:
            return

        step_seconds = max(self._to_scalar(building.seconds_per_time_step, 3600.0), 1.0e-9)
        step_hours = step_seconds / 3600.0
        three_phase = getattr(building, '_electrical_service_mode', 'single_phase') == 'three_phase'
        phase_names = ('L1', 'L2', 'L3') if three_phase else ('L1',)
        split_mode = str(getattr(building, '_electrical_service_default_split', 'balanced')).strip().lower()

        def _add_connection(target: dict, value: float, connection):
            if not three_phase:
                target['L1'] += value
                return
            if connection in ('L1', 'L2', 'L3'):
                target[connection] += value
            elif connection == 'all_phases':
                share = value / 3.0
                target['L1'] += share
                target['L2'] += share
                target['L3'] += share
            elif split_mode == 'l1':
                target['L1'] += value
            elif split_mode == 'l2':
                target['L2'] += value
            elif split_mode == 'l3':
                target['L3'] += value
            else:
                share = value / 3.0
                target['L1'] += share
                target['L2'] += share
                target['L3'] += share

        total_kw = self._safe_index(building.net_electricity_consumption, t, 0.0) / step_hours
        storage_kw = self._safe_index(building.electrical_storage.electricity_consumption, t, 0.0) / step_hours
        phase_kw = {phase: 0.0 for phase in phase_names}
        ctrl_import_phase = {phase: 0.0 for phase in phase_names}
        ctrl_export_phase = {phase: 0.0 for phase in phase_names}

        storage_conn = getattr(building, 'electrical_storage_phase_connection', None)
        _add_connection(phase_kw, storage_kw, storage_conn)
        if storage_kw > 0.0:
            _add_connection(ctrl_import_phase, storage_kw, storage_conn)
        elif storage_kw < 0.0:
            _add_connection(ctrl_export_phase, -storage_kw, storage_conn)

        assigned_kw = storage_kw
        ctrl_import_total = max(storage_kw, 0.0)
        ctrl_export_total = max(-storage_kw, 0.0)
        charger_phase_map = getattr(building, '_charger_phase_map', {}) or {}
        for charger in building.electric_vehicle_chargers or []:
            c_kw = self._safe_index(charger.electricity_consumption, t, 0.0) / step_hours
            assigned_kw += c_kw
            conn = charger_phase_map.get(charger.charger_id)
            _add_connection(phase_kw, c_kw, conn)
            if c_kw > 0.0:
                ctrl_import_total += c_kw
                _add_connection(ctrl_import_phase, c_kw, conn)
            elif c_kw < 0.0:
                ctrl_export_total += -c_kw
                _add_connection(ctrl_export_phase, -c_kw, conn)

        unassigned_kw = total_kw - assigned_kw
        _add_connection(phase_kw, unassigned_kw, None)

        def _power_tol(*values: float) -> float:
            return self._energy_tolerance(*(v * step_hours for v in values), owner=building) / step_hours

        phase_sum = sum(phase_kw.values())
        if abs(phase_sum - total_kw) > _power_tol(phase_sum, total_kw):
            raise PhysicsInvariantError(
                f"Electrical service phase sum mismatch for '{building.name}' at t={t}: "
                f"sum={phase_sum:.6f} kW, total={total_kw:.6f} kW."
            )

        service_limits = getattr(building, '_electrical_service_limits', {}) or {}
        total_limits = service_limits.get('total', {}) or {}
        if getattr(building, '_available_grid_power', None) is not None:
            total_limits = grid_availability.total_limits_at(building, total_limits, t)
        per_phase_limits = service_limits.get('per_phase', {}) or {}

        scopes = [
            (
                'total',
                total_kw,
                ctrl_import_total,
                ctrl_export_total,
                total_limits.get('import_kw'),
                total_limits.get('export_kw'),
            )
        ]
        for phase in phase_names:
            limits = per_phase_limits.get(phase, {}) or {}
            scopes.append((
                f'phase {phase}',
                phase_kw[phase],
                ctrl_import_phase[phase],
                ctrl_export_phase[phase],
                limits.get('import_kw'),
                limits.get('export_kw'),
            ))

        for scope_label, power_kw, ctrl_imp, ctrl_exp, raw_imp, raw_exp in scopes:
            if raw_imp is not None:
                imp_lim = self._to_scalar(raw_imp, math.nan)
                if math.isfinite(imp_lim):
                    tol = _power_tol(power_kw, imp_lim)
                    if power_kw > imp_lim + tol and ctrl_imp > tol:
                        raise PhysicsInvariantError(
                            f"Electrical service {scope_label} import limit exceeded with controllable charging "
                            f"for '{building.name}' at t={t}: power={power_kw:.6f} kW, limit={imp_lim:.6f} kW, "
                            f"controllable_import={ctrl_imp:.6f} kW."
                        )
            if raw_exp is not None:
                exp_lim = self._to_scalar(raw_exp, math.nan)
                if math.isfinite(exp_lim):
                    tol = _power_tol(power_kw, exp_lim)
                    if -power_kw > exp_lim + tol and ctrl_exp > tol:
                        raise PhysicsInvariantError(
                            f"Electrical service {scope_label} export limit exceeded with controllable discharge "
                            f"for '{building.name}' at t={t}: power={power_kw:.6f} kW, limit={-exp_lim:.6f} kW, "
                            f"controllable_export={ctrl_exp:.6f} kW."
                        )

    @staticmethod
    def _iter_charger_evs(charger) -> Iterable:
        yielded = set()
        for ev in (
            getattr(charger, "connected_electric_vehicle", None),
            getattr(charger, "incoming_electric_vehicle", None),
        ):
            if ev is None:
                continue
            ev_id = getattr(ev, "name", id(ev))
            if ev_id in yielded:
                continue
            yielded.add(ev_id)
            yield ev
