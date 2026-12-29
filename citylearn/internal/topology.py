# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

from __future__ import annotations

from copy import deepcopy
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

import numpy as np

from citylearn.energy_model import Battery, DeferrableAppliance, PLACEHOLDER_DEVICE_RANDOM_SEED, PV
from citylearn.utilities import parse_bool

if TYPE_CHECKING:
    from citylearn.building import Building
    from citylearn.citylearn import CityLearnEnv
    from citylearn.electric_vehicle import ElectricVehicle
    from citylearn.electric_vehicle_charger import Charger


SUPPORTED_OPERATIONS = {
    'add_member',
    'remove_member',
    'add_asset',
    'remove_asset',
}
SUPPORTED_ASSET_TYPES = {
    'charger',
    'deferrable_appliance',
    'pv',
    'electrical_storage',
}


@dataclass(frozen=True)
class TopologyEvent:
    """Canonical in-memory topology event."""

    event_id: str
    time_step: int
    operation: str
    target_member_id: Optional[str]
    target_asset_type: Optional[str]
    target_asset_id: Optional[str]
    source_member_id: Optional[str]
    source_asset_id: Optional[str]
    overrides: Mapping[str, Any]
    order: int


@dataclass(frozen=True)
class _BuildingStructureSnapshot:
    """Lightweight references and metadata needed to restore a building topology."""

    electric_vehicle_chargers: Sequence[Charger]
    deferrable_appliances: Sequence[DeferrableAppliance]
    pv: PV
    electrical_storage: Battery
    observation_metadata: Mapping[str, bool]
    action_metadata: Mapping[str, bool]
    building_override_values: Mapping[str, Any]


class CityLearnTopologyService:
    """Schema-driven dynamic topology lifecycle and mutation service."""

    def __init__(self, env: "CityLearnEnv"):
        self.env = env
        self._member_pool: Dict[str, Building] = {}
        self._member_order: List[str] = []
        self._ev_pool: Dict[str, ElectricVehicle] = {}
        self._ev_order: List[str] = []
        self._initial_active_member_ids: List[str] = []
        self._initial_member_pool: Dict[str, Building] = {}
        self._initial_member_order: List[str] = []
        self._initial_building_structures: Dict[str, _BuildingStructureSnapshot] = {}
        self._active_member_ids: List[str] = []
        self._active_ev_ids: List[str] = []
        self._started_ev_ids: Set[str] = set()
        self.suspended_evs: Sequence[ElectricVehicle] = ()
        self._member_lifecycle: Dict[str, Dict[str, Any]] = {}
        self._events: List[TopologyEvent] = []
        self._event_cursor: int = 0
        self._topology_version: int = 0
        self._event_log: List[Mapping[str, Any]] = []
        self._active_member_history: Dict[int, List[str]] = {}
        self._active_ev_history: Dict[int, List[str]] = {}
        self._topology_version_history: Dict[int, int] = {}
        self._active_charger_history: Dict[int, Dict[str, Dict[str, Charger]]] = {}
        self._active_storage_history: Dict[int, Dict[str, Optional[Battery]]] = {}
        self._active_deferrable_appliance_history: Dict[int, Dict[str, Dict[str, DeferrableAppliance]]] = {}
        self._last_history_signature = None
        self._last_history_time_step = None
        self._charger_observation_flags = self._collect_charger_observation_flags()
        self._charger_action_enabled = self._is_schema_action_active('electric_vehicle_storage')

    @property
    def enabled(self) -> bool:
        return getattr(self.env, 'topology_mode', 'static') == 'dynamic'

    @property
    def member_pool(self) -> Mapping[str, Building]:
        return self._member_pool

    @property
    def ev_pool(self) -> Mapping[str, ElectricVehicle]:
        return self._ev_pool

    @property
    def active_member_ids(self) -> Sequence[str]:
        return tuple(self._active_member_ids)

    @property
    def active_ev_ids(self) -> Sequence[str]:
        return tuple(self._active_ev_ids)

    @property
    def topology_version(self) -> int:
        return int(self._topology_version)

    @property
    def event_log(self) -> Sequence[Mapping[str, Any]]:
        return tuple(self._event_log)

    @property
    def member_lifecycle(self) -> Mapping[str, Mapping[str, Any]]:
        return {
            member_id: dict(state)
            for member_id, state in self._member_lifecycle.items()
        }

    def initialize(self, buildings: Sequence[Building], electric_vehicles: Sequence[ElectricVehicle]):
        """Initialize static pools and parse deterministic event stream."""

        self._member_pool = {building.name: building for building in buildings}
        self._member_order = [building.name for building in buildings]
        self._ev_pool = {ev.name: ev for ev in electric_vehicles}
        self._ev_order = [ev.name for ev in electric_vehicles]
        self._events = self._parse_events()
        self._validate_events()
        self._initial_member_pool = dict(self._member_pool)
        self._initial_member_order = list(self._member_order)
        self._initial_building_structures = {
            member_id: self._snapshot_building_structure(building)
            for member_id, building in self._member_pool.items()
        }

        include_flags = self._initial_member_include_flags()
        self._initial_active_member_ids = [
            member_id for member_id in self._member_order if include_flags.get(member_id, True)
        ]

        if len(self._initial_active_member_ids) == 0 and len(self._member_order) > 0:
            self._initial_active_member_ids = [self._member_order[0]]

    def reset(self):
        """Reset topology and pools for a fresh episode."""

        if not self.enabled:
            return

        self._restore_initial_structure()

        for building in self._member_pool.values():
            self._bind_building_runtime_context(building)
            building.reset()
            self._sync_dynamic_asset_metadata(building)
            building.observation_space = building.estimate_observation_space(include_all=False, normalize=False)
            building.action_space = building.estimate_action_space()

        for ev in self._ev_pool.values():
            self._bind_ev_runtime_context(ev)
            ev.reset()

        self._active_member_ids = list(self._initial_active_member_ids)
        self._active_ev_ids = []
        self._started_ev_ids = set()
        self.suspended_evs = ()
        self._member_lifecycle = {
            member_id: {
                'born_at': 0 if member_id in set(self._active_member_ids) else None,
                'removed_at': None,
                'active': member_id in set(self._active_member_ids),
            }
            for member_id in self._member_order
        }

        self._event_cursor = 0
        self._topology_version = 0
        self._event_log = []
        self._active_member_history = {}
        self._active_ev_history = {}
        self._topology_version_history = {}
        self._active_charger_history = {}
        self._active_storage_history = {}
        self._active_deferrable_appliance_history = {}
        self._last_history_signature = None
        self._last_history_time_step = None

        self.apply_events_for_time_step(0)

    def _snapshot_building_structure(self, building: Building) -> _BuildingStructureSnapshot:
        override_values: Dict[str, Any] = {}
        for event in self._events:
            if event.operation != 'add_member' or event.target_member_id != building.name:
                continue

            for key in event.overrides:
                if key in {'name', 'chargers', 'deferrable_appliances', 'electrical_storage', 'pv'}:
                    continue
                if hasattr(building, key) and key not in override_values:
                    override_values[key] = deepcopy(getattr(building, key))

        return _BuildingStructureSnapshot(
            electric_vehicle_chargers=tuple(building.electric_vehicle_chargers or []),
            deferrable_appliances=tuple(building.deferrable_appliances or []),
            pv=building.pv,
            electrical_storage=building.electrical_storage,
            observation_metadata=dict(building.observation_metadata),
            action_metadata=dict(building.action_metadata),
            building_override_values=override_values,
        )

    def _restore_initial_structure(self):
        """Restore the schema-loaded member pool and asset composition before reset."""

        self._member_pool = dict(self._initial_member_pool)
        self._member_order = list(self._initial_member_order)

        for member_id in self._member_order:
            building = self._member_pool[member_id]
            snapshot = self._initial_building_structures[member_id]
            chargers_changed = tuple(building.electric_vehicle_chargers or []) != snapshot.electric_vehicle_chargers
            building.electric_vehicle_chargers = list(snapshot.electric_vehicle_chargers)
            building.deferrable_appliances = list(snapshot.deferrable_appliances)
            building.pv = snapshot.pv
            building.electrical_storage = snapshot.electrical_storage

            for key, value in snapshot.building_override_values.items():
                setattr(building, key, deepcopy(value))

            if chargers_changed:
                # The events of the last episode also changed which phase each charger is connected to.
                self._reread_charging_constraints(building)

            building.observation_metadata = dict(snapshot.observation_metadata)
            building.action_metadata = dict(snapshot.action_metadata)

        prune = getattr(getattr(self.env, 'reward_function', None), 'prune_dynamic_buildings', None)
        if callable(prune):
            prune()

    def apply_events_for_time_step(self, time_step: int) -> bool:
        """Apply schema events due at the current episode-local time step.

        Topology-event timestamps belong to the global dataset timeline, while
        ``Environment.time_step`` is local to the current episode.  Replaying
        events before the episode start reconstructs the composition that must
        be visible at local step zero; events inside the episode are then
        applied when their global timestamp is reached.
        """

        if not self.enabled:
            return False

        changed = False
        tracker = getattr(self.env, 'episode_tracker', None)
        episode_start = int(
            getattr(tracker, 'episode_start_time_step', 0) or 0
        )
        global_time_step = episode_start + int(time_step)

        while self._event_cursor < len(self._events):
            event = self._events[self._event_cursor]

            if event.time_step > global_time_step:
                break

            # An event before the selected episode window is replayed at local
            # step zero to establish topology state without simulating the
            # omitted history.  In-window events use the actual local step so
            # newly inserted assets align with the sliced time-series state.
            event_local_time_step = (
                int(time_step)
                if event.time_step >= episode_start
                else 0
            )
            event_changed = self._apply_event(event, event_local_time_step)
            changed = changed or event_changed
            self._event_log.append(
                {
                    'id': event.event_id,
                    'time_step': event.time_step,
                    'operation': event.operation,
                    'target_member_id': event.target_member_id,
                    'target_asset_type': event.target_asset_type,
                    'target_asset_id': event.target_asset_id,
                    'source_member_id': event.source_member_id,
                    'source_asset_id': event.source_asset_id,
                    'applied': bool(event_changed),
                    'topology_version': int(self._topology_version),
                    'episode_time_step': event_local_time_step,
                }
            )
            self._event_cursor += 1

        if changed or self._last_history_time_step is None:
            self._set_active_views()

        self._record_history(time_step)

        return changed

    def active_member_ids_at(self, time_step: int) -> List[str]:
        return self._history_lookup(self._active_member_history, time_step, list(self._active_member_ids))

    def active_ev_ids_at(self, time_step: int) -> List[str]:
        return self._history_lookup(self._active_ev_history, time_step, list(self._active_ev_ids))

    def topology_version_at(self, time_step: int) -> int:
        values = self._history_lookup(self._topology_version_history, time_step, int(self._topology_version))
        return int(values)

    def active_chargers_at(self, time_step: int, member_id: str) -> Mapping[str, Charger]:
        snapshot = self._history_lookup_reference(self._active_charger_history, time_step, {})
        member_chargers = snapshot.get(member_id, {})
        return dict(member_chargers)

    def was_ev_connected(self, ev: ElectricVehicle, time_step: int) -> bool:
        snapshot = self._history_lookup_reference(self._active_charger_history, time_step, {})
        return any(
            charger.past_connected_evs[time_step] is ev
            for member_chargers in snapshot.values() for charger in member_chargers.values()
        )

    def active_storage_at(self, time_step: int, member_id: str) -> Optional[Battery]:
        snapshot = self._history_lookup_reference(self._active_storage_history, time_step, {})
        return snapshot.get(member_id)

    def active_deferrable_appliances_at(self, time_step: int, member_id: str) -> Mapping[str, DeferrableAppliance]:
        snapshot = self._history_lookup_reference(self._active_deferrable_appliance_history, time_step, {})
        member_appliances = snapshot.get(member_id, {})
        return dict(member_appliances)

    def historical_chargers(self, member_id: str) -> Sequence[Charger]:
        """Return every distinct charger instance that was active for a member.

        Dynamic remove/reinstall events create a fresh runtime instance from the
        immutable schema template.  Retaining both instances is necessary for
        end-of-episode KPIs: the current building view alone otherwise drops EV
        service and energy recorded before the removal.
        """

        return tuple(self._historical_asset_instances(
            self._active_charger_history,
            member_id,
        ))

    def historical_deferrable_appliances(self, member_id: str) -> Sequence[DeferrableAppliance]:
        """Return every distinct deferrable instance active for a member."""

        return tuple(self._historical_asset_instances(
            self._active_deferrable_appliance_history,
            member_id,
        ))

    def historical_storages(self, member_id: str) -> Sequence[Battery]:
        """Return every distinct stationary-storage instance active for a member.

        Storage removal followed by catalogue-based recommissioning creates a
        new physical/runtime instance.  Keeping both objects prevents the KPI
        layer from silently discarding throughput and degradation accumulated
        by the instance that was removed.
        """

        instances: List[Battery] = []
        seen_object_ids = set()
        for time_step in sorted(self._active_storage_history):
            storage = self._active_storage_history[time_step].get(member_id)
            if storage is None or id(storage) in seen_object_ids:
                continue

            seen_object_ids.add(id(storage))
            instances.append(storage)

        return tuple(instances)

    @staticmethod
    def _historical_asset_instances(
        history: Mapping[int, Mapping[str, Mapping[str, Any]]],
        member_id: str,
    ) -> List[Any]:
        instances: List[Any] = []
        seen_object_ids = set()

        for time_step in sorted(history):
            member_assets = history[time_step].get(member_id, {})
            for asset in member_assets.values():
                object_id = id(asset)
                if object_id in seen_object_ids:
                    continue

                seen_object_ids.add(object_id)
                instances.append(asset)

        return instances

    @classmethod
    def _history_lookup(cls, history: Mapping[int, Any], time_step: int, default: Any):
        value = cls._history_lookup_reference(history, time_step, default)
        # Histories hold lists of ID strings and integers: copying a list is a deep copy.
        return list(value) if isinstance(value, list) else value

    @staticmethod
    def _history_lookup_reference(history: Mapping[int, Any], time_step: int, default: Any):
        if time_step in history:
            return history[time_step]

        valid = (k for k in history.keys() if k <= time_step)
        latest = max(valid, default=None)
        if latest is None:
            return default

        return history[latest]

    def _record_history(self, time_step: int):
        time_step = int(time_step)
        signature = (
            tuple(self._active_member_ids),
            tuple(self._active_ev_ids),
            int(self._topology_version),
        )
        if (
            self._last_history_time_step is not None
            and time_step != self._last_history_time_step
            and signature == self._last_history_signature
        ):
            return

        self._active_member_history[time_step] = list(self._active_member_ids)
        self._active_ev_history[time_step] = list(self._active_ev_ids)
        self._topology_version_history[time_step] = int(self._topology_version)
        charger_snapshot: Dict[str, Dict[str, Charger]] = {}
        storage_snapshot: Dict[str, Optional[Battery]] = {}
        deferrable_snapshot: Dict[str, Dict[str, DeferrableAppliance]] = {}

        for member_id in self._active_member_ids:
            building = self._member_pool.get(member_id)
            if building is None:
                continue

            charger_snapshot[member_id] = {
                charger.charger_id: charger for charger in (building.electric_vehicle_chargers or [])
            }
            storage_snapshot[member_id] = (
                building.electrical_storage if self._has_electrical_storage_asset(building) else None
            )
            deferrable_snapshot[member_id] = {
                appliance.name: appliance for appliance in (building.deferrable_appliances or [])
            }

        self._active_charger_history[time_step] = charger_snapshot
        self._active_storage_history[time_step] = storage_snapshot
        self._active_deferrable_appliance_history[time_step] = deferrable_snapshot
        self._last_history_signature = signature
        self._last_history_time_step = time_step

    def _set_active_views(self):
        env = self.env
        active_set = set(self._active_member_ids)
        active_buildings = [
            self._member_pool[member_id]
            for member_id in self._member_order
            if member_id in active_set
        ]
        env.buildings = active_buildings

        t = int(getattr(env, 'time_step', 0))
        time_steps = int(getattr(env, 'time_steps', t + 1) or (t + 1))
        # After the terminal transition the environment points at the terminal observation row, which
        # is never executed. Buildings stay on the last executed interval, as the runtime leaves them,
        # so an event at the terminal step does not add an unexecuted interval to their series.
        terminal = 0 < t and t >= time_steps - 1
        building_t = max(time_steps - 2, 0) if terminal else t
        for building in active_buildings:
            self._bind_building_runtime_context(building)
            self._set_building_time_step(building, building_t)
            if terminal:
                building._terminal_observation_time_step = t

        active_ev_ids = self._collect_active_ev_ids(active_buildings)
        previous_ev_ids = set(self._active_ev_ids)
        self._active_ev_ids = [ev_id for ev_id in self._ev_order if ev_id in active_ev_ids]
        env.electric_vehicles = [self._ev_pool[ev_id] for ev_id in self._active_ev_ids]

        for ev in env.electric_vehicles:
            self._bind_ev_runtime_context(ev)
            # The catalogue EV is created once. Later charger changes only change its participation.
            if ev.name not in self._started_ev_ids:
                self._started_ev_ids.add(ev.name)
                if t > 0:
                    ev.time_step = ev.battery.time_step = t
                    ev.battery.initialize_at_activation()
            elif ev.time_step < t:
                # The ordinary terminal transition leaves devices at the last executed interval.
                # A topology event at that boundary still needs a valid SOC for association.
                ev.next_time_step()
            if ev.name not in previous_ev_ids:
                ev._arrival_soc_time_step = ev.time_step

        self.suspended_evs = tuple(
            self._ev_pool[ev_id] for ev_id in self._ev_order
            if ev_id in self._started_ev_ids and ev_id not in active_ev_ids
        )

    @staticmethod
    def _set_building_time_step(building: Building, time_step: int):
        building.time_step = time_step

        for attr_name in (
            'cooling_device',
            'heating_device',
            'dhw_device',
            'non_shiftable_load_device',
            'cooling_storage',
            'heating_storage',
            'dhw_storage',
            'electrical_storage',
            'pv',
        ):
            obj = getattr(building, attr_name, None)
            if obj is not None and hasattr(obj, 'time_step'):
                obj.time_step = time_step

        for charger in building.electric_vehicle_chargers or []:
            charger.time_step = time_step

        for appliance in building.deferrable_appliances or []:
            appliance.time_step = time_step

        for escalator in building.escalators or []:
            escalator.time_step = time_step

    @staticmethod
    def _initialize_storage_at_activation(building: Building, thermal_storage: bool = False):
        """Apply the declared initial SoC at a mid-episode activation boundary.

        The electrical storage is always initialised. `thermal_storage` also initialises the cooling,
        heating and DHW tanks, for a member that joins (or rejoins): `Building.reset` sets the initial
        SoC at episode step 0 only, so its tanks would otherwise open with the empty SoC of the step
        before its activation. An electrical storage added to an active member leaves its tanks as they are.
        """

        storage = getattr(building, 'electrical_storage', None)
        if storage is not None and hasattr(storage, 'force_set_soc'):
            capacity = float(getattr(storage, 'capacity', 0.0) or 0.0)
            nominal_power = float(getattr(storage, 'nominal_power', 0.0) or 0.0)
            if capacity > 0.0 and nominal_power > 0.0:
                initial_soc = float(getattr(storage, 'initial_soc', 0.0) or 0.0)
                storage.force_set_soc(initial_soc)

        for attr_name in ('cooling_storage', 'heating_storage', 'dhw_storage') if thermal_storage else ():
            tank = getattr(building, attr_name, None)
            # At step 0 the reset state already holds the initial SoC.
            if (
                tank is None
                or not hasattr(tank, 'initialize_at_activation')
                or int(getattr(tank, 'time_step', 0) or 0) <= 0
                or float(getattr(tank, 'capacity', 0.0) or 0.0) <= 0.0
            ):
                continue
            tank.initialize_at_activation()

    def _bind_ev_runtime_context(self, ev: ElectricVehicle):
        env = self.env
        ev.episode_tracker = env.episode_tracker
        ev.random_seed = env.random_seed
        ev.time_step_ratio = env.time_step_ratio

    def _bind_building_runtime_context(self, building: Building):
        env = self.env
        building.episode_tracker = env.episode_tracker
        building.random_seed = env.random_seed
        building.time_step_ratio = env.time_step_ratio

        for charger in building.electric_vehicle_chargers or []:
            charger.episode_tracker = env.episode_tracker
            charger.random_seed = env.random_seed
            charger.time_step_ratio = building.time_step_ratio

        for appliance in building.deferrable_appliances or []:
            appliance.episode_tracker = env.episode_tracker
            appliance.random_seed = env.random_seed
            appliance.time_step_ratio = building.time_step_ratio

        for escalator in building.escalators or []:
            escalator.episode_tracker = env.episode_tracker
            escalator.random_seed = env.random_seed
            escalator.time_step_ratio = building.time_step_ratio

    @staticmethod
    def _rekey_cloned_member_streams(building: Building, source_member_id: str, target_member_id: str):
        """Give a member cloned from `source_member_id` its own random streams (#304).

        The deep copy keeps the source's stream keys, ``('building', <source>, ...)``, on the building,
        its occupant, devices and appliances, so the clone would draw exactly what its source draws.
        Every key under the source prefix is moved to the target's. Keys of other owners, such as
        ``('electric_vehicle', ...)``, and objects seeded on their own (empty key) are left alone, and
        the walk does not enter other buildings or the environment.
        """

        from citylearn.base import Environment
        from citylearn.building import Building as BuildingClass
        from citylearn.citylearn import CityLearnEnv

        source, target = ('building', source_member_id), ('building', target_member_id)
        seen: Set[int] = set()
        stack: List[Any] = [building]

        while stack:
            obj = stack.pop()

            if id(obj) in seen:
                continue

            seen.add(id(obj))

            if isinstance(obj, Environment):
                if obj is not building and isinstance(obj, (BuildingClass, CityLearnEnv)):
                    continue

                key = obj.random_stream_key

                if key[:2] == source:
                    obj.random_stream_key = (*target, *key[2:])

                stack.extend(vars(obj).values())

            elif isinstance(obj, (list, tuple, set)):
                stack.extend(obj)

            elif isinstance(obj, dict):
                stack.extend(obj.values())

    #: Prefixes of the observation and action names that embed a charger id.
    _CHARGER_NAME_PREFIXES = (
        'electric_vehicle_charger_',
        'connected_electric_vehicle_at_charger_',
        'incoming_electric_vehicle_at_charger_',
        'charging_phase_one_hot_',
        'charger_',
    )

    @staticmethod
    def cloned_charger_id(charger_id: str, source_member_id: str, target_member_id: str) -> str:
        """Id a charger takes in a member cloned from `source_member_id`.

        The source member's name in the id becomes the target's. Otherwise the identifier that ends the
        member name (``1`` in ``Building_1``, ``001`` in ``Member_001``) is replaced by the target's at its
        first standalone occurrence, so ``charger_1_1`` of ``Building_1`` becomes ``charger_2_1`` in
        ``Building_2`` and ``CHG-M001-01`` of ``Member_001`` becomes ``CHG-M009-01`` in ``Member_009``.
        When neither applies, or the id would not change, ``_<target member>`` is appended.
        """

        if source_member_id and source_member_id in charger_id:
            renamed = charger_id.replace(source_member_id, target_member_id, 1)
        else:
            renamed = charger_id
            source = re.search(r'[A-Za-z0-9]+$', source_member_id or '')
            target = re.search(r'[A-Za-z0-9]+$', target_member_id or '')

            if source is not None and target is not None:
                token = source.group()
                boundary = r'\d' if token.isdigit() else r'[A-Za-z0-9]'
                renamed = re.sub(
                    rf'(?<!{boundary}){re.escape(token)}(?!{boundary})', lambda _: target.group(), charger_id, count=1,
                )

        return renamed if renamed != charger_id else f'{charger_id}_{target_member_id}'

    @classmethod
    def cloned_charger_renames(
        cls, charger_ids: Iterable[str], members: Iterable[Building], source_member_id: str, target_member_id: str,
    ) -> Dict[str, str]:
        """New id of each charger of a member cloned from `source_member_id`, keyed by its current id.

        Each id becomes :py:meth:`cloned_charger_id`, with ``_2``, ``_3``... appended when another charger
        of `members` already has it.
        """

        taken = {charger.charger_id for member in members for charger in member.electric_vehicle_chargers or []}
        renames: Dict[str, str] = {}

        for old in charger_ids:
            new = cls.cloned_charger_id(old, source_member_id, target_member_id)
            candidate, suffix = new, 2

            while candidate in taken or candidate in renames.values():
                candidate, suffix = f'{new}_{suffix}', suffix + 1

            renames[old] = candidate

        return renames

    @classmethod
    def renamed_charger_key(cls, key: str, renames: Dict[str, str]) -> str:
        """Observation or action name `key` with the charger id it embeds renamed by `renames`."""

        if key.startswith('electric_vehicle_storage_'):
            charger_id = key[len('electric_vehicle_storage_'):]
            return f'electric_vehicle_storage_{renames[charger_id]}' if charger_id in renames else key

        # Longest ids first, so an id that starts another one is never matched in its place.
        ordered = sorted(renames.items(), key=lambda item: len(item[0]), reverse=True)

        for prefix in cls._CHARGER_NAME_PREFIXES:
            if key.startswith(prefix):
                for old, new in ordered:
                    if key.startswith(f'{prefix}{old}_'):
                        return f'{prefix}{new}{key[len(prefix) + len(old):]}'

        return key

    def _rename_cloned_member_chargers(self, building: Building, source_member_id: str, target_member_id: str):
        """Give the chargers of a member cloned from `source_member_id` ids of their own.

        The deep copy keeps the source's charger ids, so warnings, observation and action names and exports
        named the clone's chargers after the source's. Each id becomes :py:meth:`cloned_charger_renames`,
        and the names and phase assignments that embed it follow.
        """

        chargers = list(building.electric_vehicle_chargers or [])

        if not chargers:
            return

        renames = self.cloned_charger_renames(
            [charger.charger_id for charger in chargers], self._member_pool.values(), source_member_id,
            target_member_id,
        )

        for charger in chargers:
            charger.charger_id = renames[charger.charger_id]

        def rename(key: str) -> str:
            return self.renamed_charger_key(key, renames)

        for attribute in ('observation_metadata', 'action_metadata'):
            metadata = getattr(building, attribute, None)

            if isinstance(metadata, dict):
                setattr(building, attribute, {rename(key): value for key, value in metadata.items()})

        phase_map = getattr(building, '_charger_phase_map', None)

        if isinstance(phase_map, dict):
            building._charger_phase_map = {renames.get(key, key): value for key, value in phase_map.items()}

        for phase in getattr(building, '_phase_limits', None) or []:
            if isinstance(phase, dict) and isinstance(phase.get('chargers'), list):
                phase['chargers'] = [renames.get(charger_id, charger_id) for charger_id in phase['chargers']]

        constraints = getattr(building, '_charging_constraints_config', None)

        if isinstance(constraints, dict):
            for phase in constraints.get('phases', None) or []:
                if isinstance(phase, dict) and isinstance(phase.get('chargers'), list):
                    phase['chargers'] = [renames.get(charger_id, charger_id) for charger_id in phase['chargers']]

        # Rebuilds the lookup by id and the phase one-hot observations.
        building._update_charger_lookup()

    def _collect_active_ev_ids(self, buildings: Iterable[Building]) -> Set[str]:
        active_ev_ids: Set[str] = set()

        if not self._ev_pool:
            return active_ev_ids

        for building in buildings:
            for charger in building.electric_vehicle_chargers or []:
                sim_ids = getattr(charger.charger_simulation, 'electric_vehicle_id', None)
                if sim_ids is not None:
                    for ev_id in sim_ids:
                        if self._is_valid_ev_id(ev_id) and ev_id in self._ev_pool:
                            active_ev_ids.add(ev_id)

                for ev_obj in (
                    getattr(charger, 'connected_electric_vehicle', None),
                    getattr(charger, 'incoming_electric_vehicle', None),
                ):
                    ev_name = getattr(ev_obj, 'name', None)
                    if isinstance(ev_name, str) and ev_name in self._ev_pool:
                        active_ev_ids.add(ev_name)

        return active_ev_ids

    @staticmethod
    def _is_valid_ev_id(value: Any) -> bool:
        if not isinstance(value, str):
            return False

        text = value.strip()
        return text not in {'', 'nan'}

    def _apply_event(self, event: TopologyEvent, time_step: int) -> bool:
        op = event.operation

        if op == 'add_member':
            return self._add_member(event, time_step)

        if op == 'remove_member':
            return self._remove_member(event, time_step)

        if op == 'add_asset':
            return self._add_asset(event, time_step)

        if op == 'remove_asset':
            return self._remove_asset(event, time_step)

        raise ValueError(f'Unsupported topology operation: {op}')

    def _add_member(self, event: TopologyEvent, time_step: int) -> bool:
        target_member_id = event.target_member_id
        if target_member_id is None:
            raise ValueError('add_member requires target_member_id.')

        if target_member_id not in self._member_pool:
            source_member_id = event.source_member_id
            if source_member_id is None or source_member_id not in self._member_pool:
                raise ValueError(
                    f"add_member target '{target_member_id}' is not preloaded and source_member_id is invalid."
                )

            cloned = deepcopy(self._member_pool[source_member_id])
            cloned.name = target_member_id
            self._rekey_cloned_member_streams(cloned, source_member_id, target_member_id)
            self._rename_cloned_member_chargers(cloned, source_member_id, target_member_id)
            self._bind_building_runtime_context(cloned)
            self._member_pool[target_member_id] = cloned
            self._member_order.append(target_member_id)
            self._member_lifecycle[target_member_id] = {
                'born_at': None,
                'removed_at': None,
                'active': False,
            }

        if target_member_id in self._active_member_ids:
            return False

        building = self._member_pool[target_member_id]
        rejoining = self._member_lifecycle.get(target_member_id, {}).get('born_at') is not None
        had_chargers = bool(getattr(building, '_had_electric_vehicle_chargers', False)) if rejoining else False
        prefix, storage_prefix, phase_prefix = (
            self._capture_member_energy_prefix(building, time_step) if rejoining else ([], None, {})
        )
        if rejoining:
            # Histories keep physical instances; resetting them would erase
            # pre-exit throughput and charger service as well as building totals.
            prev_storage = building.electrical_storage
            prev_storage_lineage = None
            prev_degraded_capacity = None
            prev_before_prefix = None
            if prev_storage is not None and float(getattr(prev_storage, 'capacity', 0.0) or 0.0) > 0.0:
                prev_storage_lineage = getattr(prev_storage, '_rejoined_storage_lineage_id', None)
                if prev_storage_lineage is None:
                    prev_storage_lineage = id(prev_storage)
                    prev_storage._rejoined_storage_lineage_id = prev_storage_lineage
                prev_degraded_capacity = float(getattr(prev_storage, 'degraded_capacity', prev_storage.capacity))
                prev_cbs = getattr(prev_storage, 'capacity_before_step', None)
                if prev_cbs is not None and time_step > 0:
                    prev_before_prefix = prev_cbs[:min(int(time_step), len(prev_cbs))].copy()
            building.deferrable_appliances = [deepcopy(a) for a in building.deferrable_appliances or []]
            building.electrical_storage = deepcopy(building.electrical_storage)
            building.electric_vehicle_chargers = [deepcopy(c) for c in building.electric_vehicle_chargers or []]
        else:
            prev_storage_lineage = None
            prev_degraded_capacity = None
            prev_before_prefix = None
        self._bind_building_runtime_context(building)
        building.reset()
        if had_chargers:
            building._had_electric_vehicle_chargers = True
        reward_function = getattr(self.env, 'reward_function', None)
        if hasattr(reward_function, 'ensure_building'):
            reward_function.ensure_building(target_member_id, source_name=event.source_member_id)
        for obj, key, values in prefix:
            current = getattr(obj, key)
            current[:len(values)] = values
        for phase_name, values in phase_prefix.items():
            building._charging_phase_power_history_kw[phase_name][:len(values)] = values
        building._archived_storage_electricity, building._archived_storage_energy_balance = (
            storage_prefix if storage_prefix is not None else (None, None)
        )
        self._set_building_time_step(building, time_step)
        for escalator in building.escalators or []:
            escalator._activated_at_step = int(time_step)
        if rejoining and prev_storage_lineage is not None and building.electrical_storage is not None:
            rejoined_storage = building.electrical_storage
            rejoined_storage._rejoined_storage_lineage_id = prev_storage_lineage
            rejoined_storage._activated_at_step = int(time_step)
            if prev_degraded_capacity is not None and np.isfinite(prev_degraded_capacity):
                rejoined_storage._activation_capacity = prev_degraded_capacity
                rejoined_storage._capacity_history.append(max(prev_degraded_capacity, 0.0))
                cbs = getattr(rejoined_storage, 'capacity_before_step', None)
                if cbs is not None:
                    if prev_before_prefix is not None:
                        cbs[:len(prev_before_prefix)] = prev_before_prefix
                    if 0 <= int(time_step) < len(cbs):
                        cbs[int(time_step)] = max(prev_degraded_capacity, 0.0)
        self._initialize_storage_at_activation(building, thermal_storage=True)
        self._skip_expired_deferrable_requests(
            building,
            self._global_time_step(time_step),
        )

        for appliance in building.deferrable_appliances or []:
            self._exclude_previous_deferrable_requests(target_member_id, appliance)
        self._active_member_ids.append(target_member_id)
        lifecycle = self._member_lifecycle.setdefault(target_member_id, {'born_at': None, 'removed_at': None, 'active': False})
        lifecycle['active'] = True
        lifecycle['removed_at'] = None
        if lifecycle.get('born_at') is None:
            lifecycle['born_at'] = int(time_step)

        self._apply_building_overrides(building, event.overrides, event)
        self._refresh_building_after_mutation(building)
        self._topology_version += 1
        return True

    @staticmethod
    def _capture_member_energy_prefix(building, time_step):
        """Preserve completed electrical/thermal flows and escalator service, not recommissioned SoC.

        The charging-constraint and electrical-service histories (requested pressure, total and
        per-phase power) are kept as well: the electrical-service KPIs read them over the member's
        whole window, which a rejoin does not restart.
        """
        objects = [building, building.cooling_device, building.heating_device,
                   building.dhw_device, building.non_shiftable_load_device,
                   building.cooling_storage, building.heating_storage, building.dhw_storage,
                   *(building.escalators or [])]
        # Only the series of `Escalator` itself, because an escalator class of the user can have arrays that its reset
        # removes or resizes.
        escalator_series = (
            '_ElectricDevice__electricity_consumption', 'state_history', 'requested_state_history', 'state_changes',
            'action_applied', 'service_required', 'service_met', 'unserved_passengers',
        )
        prefixes = []
        seen = set()
        for obj in objects:
            if id(obj) in seen:
                continue
            seen.add(id(obj))
            is_escalator = any(obj is escalator for escalator in building.escalators or [])
            for key, values in vars(obj).items():
                if key.startswith('_archived_storage'):
                    # The series of replaced batteries are part of `storage_prefix`.
                    continue
                is_flow = key in ('_charging_constraint_violation_history', '_charging_total_power_history_kw') or any(
                    token in key for token in ('electricity_consumption', 'solar_generation',
                    'energy_balance', 'energy_from_', 'energy_to_', 'power_outage_signal', 'pv_curtailment'))
                if is_escalator:
                    is_flow = key in escalator_series
                if is_flow and isinstance(values, np.ndarray) and values.ndim == 1:
                    prefixes.append((obj, key, values[:time_step].copy()))
        phase_prefix = {
            phase_name: values[:time_step].copy()
            for phase_name, values in building._charging_phase_power_history_kw.items()
        }
        storage_prefix = building._electrical_storage_history_prefix(time_step)
        return prefixes, storage_prefix, phase_prefix

    def _archive_replaced_storage(self, building: Building, time_step: int) -> None:
        # A removed or replaced battery keeps its history in the building's series, so the baselines without
        # storage remove its dispatch before the event.
        building._archive_electrical_storage_history(time_step)

    def _global_time_step(self, local_time_step: int) -> int:
        tracker = getattr(self.env, 'episode_tracker', None)
        episode_start = int(
            getattr(tracker, 'episode_start_time_step', 0) or 0
        )
        return episode_start + int(local_time_step)

    @staticmethod
    def _skip_expired_deferrable_requests(
        building: Building,
        global_time_step: int,
    ):
        for appliance in building.deferrable_appliances or []:
            if hasattr(appliance, 'skip_cycles_before'):
                appliance.skip_cycles_before(global_time_step)

    def _remove_member(self, event: TopologyEvent, time_step: int) -> bool:
        target_member_id = event.target_member_id
        if target_member_id is None:
            raise ValueError('remove_member requires target_member_id.')

        if target_member_id not in self._active_member_ids:
            return False

        removed_building = self._member_pool[target_member_id]
        if getattr(removed_building, 'electrical_storage', None) is not None:
            removed_building.electrical_storage._deactivated_at_step = int(time_step)
        for appliance in removed_building.deferrable_appliances or []:
            appliance.cancel_pending_and_running(self._global_time_step(time_step), reason='member_removed')
        self._active_member_ids = [member_id for member_id in self._active_member_ids if member_id != target_member_id]
        lifecycle = self._member_lifecycle.setdefault(target_member_id, {'born_at': None, 'removed_at': None, 'active': False})
        lifecycle['active'] = False
        lifecycle['removed_at'] = int(time_step)
        self._topology_version += 1
        return True

    def _add_asset(self, event: TopologyEvent, time_step: int) -> bool:
        building = self._resolve_target_building(event)
        asset_type = event.target_asset_type

        if asset_type == 'charger':
            return self._add_charger_asset(building, event, time_step)

        if asset_type == 'deferrable_appliance':
            return self._add_deferrable_appliance_asset(building, event, time_step)

        if asset_type == 'pv':
            source_building = self._resolve_source_building(event)
            building.pv = deepcopy(self._resolve_source_pv(source_building))
            self._apply_object_overrides(building.pv, event.overrides, event)
            self._bind_building_runtime_context(building)
            building.pv.reset()
            self._set_building_time_step(building, time_step)
            building._refresh_pv_generation_from(time_step)
            self._refresh_building_after_mutation(building)
            self._topology_version += 1
            return True

        if asset_type == 'electrical_storage':
            source_building = self._resolve_source_building(event)
            # The replaced instance's history stays in the building's series (see _remove_asset).
            if getattr(building, 'electrical_storage', None) is not None:
                building.electrical_storage._deactivated_at_step = int(time_step)
            self._archive_replaced_storage(building, time_step)
            building.electrical_storage = deepcopy(self._resolve_source_storage(source_building))
            self._apply_object_overrides(building.electrical_storage, event.overrides, event)
            self._bind_building_runtime_context(building)
            building.electrical_storage.reset()
            building.electrical_storage._activated_at_step = int(time_step)
            self._set_building_time_step(building, time_step)
            self._initialize_storage_at_activation(building)
            self._sync_electrical_storage_metadata(building)
            self._refresh_building_after_mutation(building)
            self._topology_version += 1
            return True

        raise ValueError(f'Unsupported target_asset_type for add_asset: {asset_type}')

    def _remove_asset(self, event: TopologyEvent, time_step: int) -> bool:
        building = self._resolve_target_building(event)
        asset_type = event.target_asset_type

        if asset_type == 'charger':
            charger_id = event.target_asset_id
            if charger_id is None:
                raise ValueError('remove_asset for charger requires target_asset_id.')

            chargers = list(building.electric_vehicle_chargers or [])
            remaining = [charger for charger in chargers if charger.charger_id != charger_id]

            if len(remaining) == len(chargers):
                return False

            building.electric_vehicle_chargers = remaining
            self._sync_charger_metadata(building)
            self._refresh_building_after_mutation(building)
            self._set_building_time_step(building, time_step)
            self._topology_version += 1
            return True

        if asset_type == 'deferrable_appliance':
            appliance_id = event.target_asset_id
            if appliance_id is None:
                raise ValueError('remove_asset for deferrable_appliance requires target_asset_id.')

            appliances = list(building.deferrable_appliances or [])
            removed = [appliance for appliance in appliances if appliance.name == appliance_id]
            remaining = [appliance for appliance in appliances if appliance.name != appliance_id]

            if len(remaining) == len(appliances):
                return False

            for appliance in removed:
                if hasattr(appliance, 'cancel_pending_and_running'):
                    appliance.cancel_pending_and_running(self._global_time_step(time_step), reason='asset_removed')

            building.deferrable_appliances = remaining
            self._sync_deferrable_appliance_metadata(building)
            self._refresh_building_after_mutation(building)
            self._set_building_time_step(building, time_step)
            self._topology_version += 1
            return True

        if asset_type == 'pv':
            building.pv = PV(
                0.0, seconds_per_time_step=building.seconds_per_time_step, random_seed=PLACEHOLDER_DEVICE_RANDOM_SEED,
                random_stream_version=building.random_stream_version,
            )
            self._bind_building_runtime_context(building)
            building.pv.reset()
            self._set_building_time_step(building, time_step)
            building._refresh_pv_generation_from(time_step)
            self._refresh_building_after_mutation(building)
            self._topology_version += 1
            return True

        if asset_type == 'electrical_storage':
            # The removed battery's consumption before `time_step` is part of the building's past net
            # consumption: keep it in the building's series, as removed PV keeps its past production.
            # Otherwise the baselines without storage would add back a dispatch that no longer appears.
            if getattr(building, 'electrical_storage', None) is not None:
                building.electrical_storage._deactivated_at_step = int(time_step)
            self._archive_replaced_storage(building, time_step)
            building.electrical_storage = Battery(
                0.0, 0.0, seconds_per_time_step=building.seconds_per_time_step, random_seed=PLACEHOLDER_DEVICE_RANDOM_SEED,
                random_stream_version=building.random_stream_version,
            )
            self._bind_building_runtime_context(building)
            building.electrical_storage.reset()
            self._set_building_time_step(building, time_step)
            self._sync_electrical_storage_metadata(building)
            self._refresh_building_after_mutation(building)
            self._topology_version += 1
            return True

        raise ValueError(f'Unsupported target_asset_type for remove_asset: {asset_type}')

    def _add_charger_asset(self, building: Building, event: TopologyEvent, time_step: int) -> bool:
        target_asset_id = event.target_asset_id
        if target_asset_id is None:
            raise ValueError('add_asset for charger requires target_asset_id.')

        if any(charger.charger_id == target_asset_id for charger in building.electric_vehicle_chargers or []):
            return False

        source_building = self._resolve_source_building(event)
        source_asset_id = event.source_asset_id if event.source_asset_id is not None else target_asset_id
        source_charger = self._resolve_source_charger(source_building, source_asset_id)
        cloned: Charger = deepcopy(source_charger)
        cloned.charger_id = target_asset_id
        self._apply_object_overrides(cloned, event.overrides, event)
        cloned.episode_tracker = building.episode_tracker
        cloned.random_seed = building.random_seed
        cloned.time_step_ratio = building.time_step_ratio
        cloned.reset()
        cloned.time_step = time_step
        # The clone repeats its source's EV schedule; EV association gives chargers that
        # existed earlier precedence, so one EV is never plugged into both.
        cloned._topology_added_time_step = int(time_step)

        chargers = list(building.electric_vehicle_chargers or [])
        chargers.append(cloned)
        building.electric_vehicle_chargers = chargers
        self._sync_charger_metadata(building)
        self._refresh_building_after_mutation(building)
        self._set_building_time_step(building, time_step)

        self._topology_version += 1
        return True

    def _exclude_previous_deferrable_requests(self, member_id, appliance):
        offered = set()
        for previous in self.historical_deferrable_appliances(member_id):
            if previous is not appliance and previous.name == appliance.name:
                offered.update(row['cycle_id'] for row in previous.service_audit()['records'] if row['included'])
        appliance.exclude_previously_offered_cycles(offered)

    def _add_deferrable_appliance_asset(self, building: Building, event: TopologyEvent, time_step: int) -> bool:
        target_asset_id = event.target_asset_id
        if target_asset_id is None:
            raise ValueError('add_asset for deferrable_appliance requires target_asset_id.')

        if any(appliance.name == target_asset_id for appliance in building.deferrable_appliances or []):
            return False

        source_building = self._resolve_source_building(event)
        source_asset_id = event.source_asset_id if event.source_asset_id is not None else target_asset_id
        source_appliance = self._resolve_source_deferrable_appliance(source_building, source_asset_id)
        cloned: DeferrableAppliance = deepcopy(source_appliance)
        cloned.name = target_asset_id
        self._apply_object_overrides(cloned, event.overrides, event)
        cloned.episode_tracker = building.episode_tracker
        cloned.random_seed = building.random_seed
        cloned.time_step_ratio = building.time_step_ratio
        cloned.reset()
        cloned.time_step = time_step
        cloned.skip_cycles_before(self._global_time_step(time_step))
        self._exclude_previous_deferrable_requests(building.name, cloned)

        appliances = list(building.deferrable_appliances or [])
        appliances.append(cloned)
        building.deferrable_appliances = appliances
        self._sync_deferrable_appliance_metadata(building)
        self._refresh_building_after_mutation(building)
        self._set_building_time_step(building, time_step)

        self._topology_version += 1
        return True

    def _resolve_target_building(self, event: TopologyEvent) -> Building:
        member_id = event.target_member_id
        if member_id is None:
            raise ValueError(f'{event.operation} requires target_member_id.')

        building = self._member_pool.get(member_id)
        if building is None:
            raise ValueError(f"Unknown target_member_id '{member_id}' in topology event '{event.event_id}'.")

        if member_id not in self._active_member_ids:
            raise ValueError(f"target_member_id '{member_id}' is inactive. Activate member before asset mutation.")

        return building

    def _resolve_source_building(self, event: TopologyEvent) -> Building:
        source_member_id = event.source_member_id if event.source_member_id is not None else event.target_member_id

        if source_member_id is None:
            raise ValueError(f"{event.operation} requires source_member_id or target_member_id.")

        source_building = self._member_pool.get(source_member_id)
        if source_building is None:
            raise ValueError(f"Unknown source_member_id '{source_member_id}' in topology event '{event.event_id}'.")

        return source_building

    def _resolve_source_charger(self, source_building: Building, source_asset_id: str):
        if source_asset_id is None:
            raise ValueError('source_asset_id is required for charger add_asset operations.')

        for charger in source_building.electric_vehicle_chargers or []:
            if charger.charger_id == source_asset_id:
                return charger

        # A remove -> reinstall sequence must be able to recover the exact
        # schema-loaded charger, including its independent EV schedule.  The
        # initial structure snapshot is deliberately retained across topology
        # mutations and resets, so it is the canonical template pool when the
        # live asset has already been removed.
        snapshot = self._initial_building_structures.get(source_building.name)
        for charger in (() if snapshot is None else snapshot.electric_vehicle_chargers):
            if charger.charger_id == source_asset_id:
                return charger

        raise ValueError(f"Source charger '{source_asset_id}' was not found in member '{source_building.name}'.")

    def _resolve_source_deferrable_appliance(self, source_building: Building, source_asset_id: str):
        if source_asset_id is None:
            raise ValueError('source_asset_id is required for deferrable_appliance add_asset operations.')

        for appliance in source_building.deferrable_appliances or []:
            if appliance.name == source_asset_id:
                return appliance

        snapshot = self._initial_building_structures.get(source_building.name)
        for appliance in (() if snapshot is None else snapshot.deferrable_appliances):
            if appliance.name == source_asset_id:
                return appliance

        raise ValueError(f"Source deferrable appliance '{source_asset_id}' was not found in member '{source_building.name}'.")

    def _resolve_source_pv(self, source_building: Building) -> PV:
        pv = getattr(source_building, 'pv', None)
        if pv is not None and float(getattr(pv, 'nominal_power', 0.0)) > 0.0:
            return pv

        snapshot = self._initial_building_structures.get(source_building.name)
        if snapshot is not None and float(getattr(snapshot.pv, 'nominal_power', 0.0)) > 0.0:
            return snapshot.pv

        raise ValueError(f"Source PV was not found in member '{source_building.name}'.")

    def _resolve_source_storage(self, source_building: Building) -> Battery:
        storage = getattr(source_building, 'electrical_storage', None)
        if storage is not None and self._has_electrical_storage_asset(source_building):
            return storage

        snapshot = self._initial_building_structures.get(source_building.name)
        if snapshot is not None:
            capacity = float(getattr(snapshot.electrical_storage, 'capacity', 0.0))
            nominal_power = float(getattr(snapshot.electrical_storage, 'nominal_power', 0.0))
            if capacity > 0.0 and nominal_power > 0.0:
                return snapshot.electrical_storage

        raise ValueError(f"Source electrical storage was not found in member '{source_building.name}'.")

    @staticmethod
    def _reread_charging_constraints(building: Building):
        """Derive the charging limits and the phase of each charger again from the building's present chargers."""

        building._initialize_charging_constraints(
            getattr(building, '_charging_constraints_config', {}) or {},
            electrical_service=getattr(building, '_electrical_service_config', {}) or {},
            electrical_storage_phase_connection=getattr(building, '_electrical_storage_phase_connection', None),
        )

    def _refresh_building_after_mutation(self, building: Building):
        self._bind_building_runtime_context(building)

        if hasattr(building, '_update_charger_lookup'):
            building._update_charger_lookup()

        if hasattr(building, '_initialize_charging_constraints'):
            # Re-reading the limits must not erase the recorded steps: the electrical-service
            # KPIs read these histories over the member's whole window.
            violation_history = building._charging_constraint_violation_history
            total_power_history = building._charging_total_power_history_kw
            phase_power_history = building._charging_phase_power_history_kw
            self._reread_charging_constraints(building)
            building._charging_constraint_violation_history = violation_history
            building._charging_total_power_history_kw = total_power_history
            building._charging_phase_power_history_kw = {
                name: phase_power_history.get(name, values)
                for name, values in building._charging_phase_power_history_kw.items()
            }

        self._sync_dynamic_asset_metadata(building)
        building.observation_space = building.estimate_observation_space(include_all=False, normalize=False)
        building.action_space = building.estimate_action_space()

    def _sync_dynamic_asset_metadata(self, building: Building):
        self._sync_charger_metadata(building)
        self._sync_deferrable_appliance_metadata(building)
        self._sync_electrical_storage_metadata(building)

    def _sync_charger_metadata(self, building: Building):
        if not hasattr(building, 'observation_metadata') or not hasattr(building, 'action_metadata'):
            return

        charger_observation_prefixes = (
            'electric_vehicle_charger_',
            'connected_electric_vehicle_at_charger_',
            'incoming_electric_vehicle_at_charger_',
        )
        for key in list(building.observation_metadata.keys()):
            if key.startswith(charger_observation_prefixes):
                building.observation_metadata[key] = False

        for key in list(building.action_metadata.keys()):
            if key.startswith('electric_vehicle_storage_'):
                building.action_metadata[key] = False

        global_charger_action_inactive = self._is_action_inactive_for_building(
            building,
            'electric_vehicle_storage',
        )

        for charger in building.electric_vehicle_chargers or []:
            charger_id = charger.charger_id

            if self._charger_observation_flags.get('electric_vehicle_charger_connected_state', False):
                building.observation_metadata[f'electric_vehicle_charger_{charger_id}_connected_state'] = True

            if self._charger_observation_flags.get('connected_electric_vehicle_at_charger_departure_time', False):
                building.observation_metadata[f'connected_electric_vehicle_at_charger_{charger_id}_departure_time'] = True

            if self._charger_observation_flags.get('connected_electric_vehicle_at_charger_required_soc_departure', False):
                building.observation_metadata[f'connected_electric_vehicle_at_charger_{charger_id}_required_soc_departure'] = True

            if self._charger_observation_flags.get('connected_electric_vehicle_at_charger_soc', False):
                building.observation_metadata[f'connected_electric_vehicle_at_charger_{charger_id}_soc'] = True

            if self._charger_observation_flags.get('connected_electric_vehicle_at_charger_battery_capacity', False):
                building.observation_metadata[f'connected_electric_vehicle_at_charger_{charger_id}_battery_capacity'] = True

            if self._charger_observation_flags.get('electric_vehicle_charger_incoming_state', False):
                building.observation_metadata[f'electric_vehicle_charger_{charger_id}_incoming_state'] = True

            if self._charger_observation_flags.get('incoming_electric_vehicle_at_charger_estimated_arrival_time', False):
                building.observation_metadata[f'incoming_electric_vehicle_at_charger_{charger_id}_estimated_arrival_time'] = True

            if self._charger_observation_flags.get('incoming_electric_vehicle_at_charger_estimated_soc_arrival', False):
                building.observation_metadata[f'incoming_electric_vehicle_at_charger_{charger_id}_estimated_soc_arrival'] = True

            if self._charger_action_enabled and not global_charger_action_inactive and not self._is_action_inactive_for_building(
                building,
                f'electric_vehicle_storage_{charger_id}',
            ):
                building.action_metadata[f'electric_vehicle_storage_{charger_id}'] = True

    def _sync_deferrable_appliance_metadata(self, building: Building):
        if not hasattr(building, 'observation_metadata') or not hasattr(building, 'action_metadata'):
            return

        for key in list(building.observation_metadata.keys()):
            if key.startswith('deferrable_appliance_') and key != 'deferrable_appliance_electricity_consumption':
                building.observation_metadata[key] = False

        for key in list(building.action_metadata.keys()):
            if key.startswith('deferrable_appliance_'):
                building.action_metadata[key] = False

        schema = self.env.schema if isinstance(getattr(self.env, 'schema', None), Mapping) else {}
        helper_observations = {
            key: parse_bool(value.get('active', False), default=False, path=f'observations.{key}.active')
            for key, value in (schema.get('deferrable_appliance_observations_helper', {}) or {}).items()
        }
        if not helper_observations:
            helper_observations = {
                key: parse_bool(value.get('active', False), default=False, path=f'observations.{key}.active')
                for key, value in (schema.get('observations', {}) or {}).items()
                if str(key).startswith('deferrable_appliance_')
                and str(key) != 'deferrable_appliance_electricity_consumption'
            }
        action_enabled = self._is_schema_action_active('deferrable_appliance')
        global_action_inactive = self._is_action_inactive_for_building(building, 'deferrable_appliance')

        for appliance in building.deferrable_appliances or []:
            for helper_name, enabled in helper_observations.items():
                if enabled:
                    feature_name = helper_name.replace('deferrable_appliance_', '', 1)
                    building.observation_metadata[f'deferrable_appliance_{appliance.name}_{feature_name}'] = True

            if action_enabled and not global_action_inactive and not self._is_action_inactive_for_building(
                building,
                f'deferrable_appliance_{appliance.name}',
            ):
                building.action_metadata[f'deferrable_appliance_{appliance.name}'] = True

    def _sync_electrical_storage_metadata(self, building: Building):
        has_storage = self._has_electrical_storage_asset(building)
        action_enabled = self._is_schema_action_active('electrical_storage')
        action_inactive = self._is_action_inactive_for_building(building, 'electrical_storage')

        if 'electrical_storage' in building.action_metadata:
            building.action_metadata['electrical_storage'] = bool(has_storage and action_enabled and not action_inactive)

        if 'electrical_storage_soc' in building.observation_metadata:
            building.observation_metadata['electrical_storage_soc'] = bool(
                has_storage and self._is_schema_observation_active('electrical_storage_soc')
            )

        if 'electrical_storage_electricity_consumption' in building.observation_metadata:
            building.observation_metadata['electrical_storage_electricity_consumption'] = bool(
                has_storage and self._is_schema_observation_active('electrical_storage_electricity_consumption')
            )

    @staticmethod
    def _has_electrical_storage_asset(building: Building) -> bool:
        battery = getattr(building, 'electrical_storage', None)
        if battery is None:
            return False

        capacity = getattr(battery, 'capacity', 0.0)
        nominal_power = getattr(battery, 'nominal_power', 0.0)
        return float(capacity) > 0.0 and float(nominal_power) > 0.0

    def _declared_inactive_actions(self, building: Building) -> Set[str]:
        cached = getattr(building, '_declared_inactive_actions', None)
        if isinstance(cached, (set, list, tuple)):
            return {str(value) for value in cached}

        schema = self.env.schema if isinstance(getattr(self.env, 'schema', None), Mapping) else {}
        building_schema = (schema.get('buildings', {}) or {}).get(getattr(building, 'name', ''), {})
        raw = (building_schema or {}).get('inactive_actions')
        if raw is None:
            return set()
        if not isinstance(raw, (list, tuple, set)):
            raw = [raw]
        return {str(value) for value in raw}

    def _is_action_inactive_for_building(self, building: Building, action_name: str) -> bool:
        return str(action_name) in self._declared_inactive_actions(building)

    # Building override keys handled by the asset operations, not by setattr.
    _STRUCTURAL_BUILDING_KEYS = frozenset({'name', 'chargers', 'deferrable_appliances', 'electrical_storage', 'pv'})

    @staticmethod
    def _apply_object_overrides(obj: Any, overrides: Mapping[str, Any], event: TopologyEvent = None):
        if not isinstance(overrides, Mapping):
            return

        context = f" in topology event '{event.event_id}'" if event is not None else ''
        for key, value in overrides.items():
            if not hasattr(obj, key):
                raise ValueError(f"Unknown override '{key}' for {type(obj).__name__}{context}.")
            if isinstance(obj, Battery) and key == 'efficiency':
                # Assigning `efficiency` only appends to the efficiency history, which `reset()` truncates, and
                # the simulation reads `power_efficiency_curve` (#425).
                if getattr(obj, '_curve_reference_efficiency', None) is None and 'power_efficiency_curve' not in overrides:
                    raise ValueError(
                        f"Override efficiency={value!r} for {type(obj).__name__}{context} has no effect: the battery "
                        "has a power_efficiency_curve from its schema, which sets its efficiency at every step. "
                        "Override power_efficiency_curve instead."
                    )
                try:
                    obj.set_rated_efficiency(value)
                except Exception as error:
                    raise ValueError(
                        f"Invalid override {key}={value!r} for {type(obj).__name__}{context}: {error}"
                    ) from error
                continue
            try:
                setattr(obj, key, value)
            except Exception as error:
                raise ValueError(
                    f"Invalid override {key}={value!r} for {type(obj).__name__}{context}: {error}"
                ) from error

    @classmethod
    def _apply_building_overrides(cls, building: Building, overrides: Mapping[str, Any], event: TopologyEvent = None):
        if not isinstance(overrides, Mapping):
            return

        cls._apply_object_overrides(
            building,
            {key: value for key, value in overrides.items() if key not in cls._STRUCTURAL_BUILDING_KEYS},
            event,
        )

    def _validate_events(self):
        """Check every event that can fire in the simulation at construction instead of when it fires (#461).

        The events are replayed in order on the loaded members: member ids must name a loaded member (or one
        an earlier ``add_member`` cloned), asset events must target an active member, a removed charger or
        deferrable appliance must exist, an added one must be new, and the source asset an ``add_asset`` copies
        must exist, resolved with the same default as the event (``source_asset_id``, else
        ``target_asset_id``). Override keys must exist on the object they target, and override values are
        applied to a copy. Events after `simulation_end_time_step` never fire and are not checked.
        """

        schema = self.env.schema if isinstance(getattr(self.env, 'schema', None), Mapping) else {}
        schema_buildings = schema.get('buildings', {}) or {}
        pool = self._member_pool
        # The members carry the episode tracker; the env sets its own after the topology is initialized.
        tracker = next((getattr(b, 'episode_tracker', None) for b in pool.values()), None) \
            or getattr(self.env, 'episode_tracker', None)
        simulation_end = getattr(tracker, 'simulation_end_time_step', None)

        known = set(pool)
        include_flags = self._initial_member_include_flags()
        active = {member_id for member_id in self._member_order if include_flags.get(member_id, True)}
        if not active and self._member_order:
            active = {self._member_order[0]}

        # Asset ids per member as the events change them; None where they cannot be known before the run
        # (the chargers of a cloned member are renamed when it is created).
        chargers = {m: {c.charger_id for c in b.electric_vehicle_chargers or []} for m, b in pool.items()}
        appliances = {m: {a.name for a in b.deferrable_appliances or []} for m, b in pool.items()}
        # A source asset can also be one the member had at the start, as in a remove -> reinstall sequence.
        source_chargers = {m: set(ids) for m, ids in chargers.items()}
        source_appliances = {m: set(ids) for m, ids in appliances.items()}
        asset_sets = {'charger': (chargers, source_chargers), 'deferrable_appliance': (appliances, source_appliances)}

        def require_member(member_id, event, role):
            if member_id is None:
                raise ValueError(f"{event.operation} in topology event '{event.event_id}' requires {role}.")
            if member_id not in known:
                hint = (
                    ' The member is declared in the schema but was not loaded (buildings=...); the event fires at '
                    f'time step {event.time_step}, inside the simulation.'
                    if member_id in schema_buildings else ''
                )
                raise ValueError(f"Unknown {role} '{member_id}' in topology event '{event.event_id}'.{hint}")

        for event in self._events:
            if simulation_end is not None and event.time_step > int(simulation_end):
                break

            if event.operation == 'add_member':
                target = event.target_member_id
                if target is None:
                    raise ValueError(f"add_member in topology event '{event.event_id}' requires target_member_id.")
                if target not in known and event.source_member_id is None:
                    # Without a source the member must be loaded; report it as the unknown member.
                    require_member(target, event, 'target_member_id')
                if target not in known:
                    require_member(event.source_member_id, event, 'source_member_id')
                    known.add(target)
                    source = event.source_member_id
                    chargers[target] = None
                    appliances[target] = None if appliances.get(source) is None else set(appliances[source])
                    source_chargers[target] = None
                    source_appliances[target] = None if appliances[target] is None else set(appliances[target])
                active.add(target)
                if event.overrides and target in pool:
                    self._check_override_keys(
                        pool[target],
                        {k: v for k, v in event.overrides.items() if k not in self._STRUCTURAL_BUILDING_KEYS},
                        event,
                    )
                continue

            require_member(event.target_member_id, event, 'target_member_id')
            if event.operation == 'remove_member':
                active.discard(event.target_member_id)
                continue

            target = event.target_member_id
            if target not in active:
                raise ValueError(
                    f"target_member_id '{target}' of topology event '{event.event_id}' is inactive at time step "
                    f"{event.time_step}. Activate the member before changing its assets."
                )

            asset_type = event.target_asset_type
            if asset_type in asset_sets:
                current, sources = asset_sets[asset_type]
                asset_id = event.target_asset_id
                if asset_id is None:
                    raise ValueError(
                        f"{event.operation} for {asset_type} in topology event '{event.event_id}' requires "
                        'target_asset_id.'
                    )

                if event.operation == 'remove_asset':
                    if current[target] is not None and asset_id not in current[target]:
                        raise ValueError(
                            f"Topology event '{event.event_id}' removes {asset_type} '{asset_id}' from member "
                            f"'{target}', which has no such {asset_type} at time step {event.time_step}. "
                            f"Its {asset_type} ids are {sorted(current[target])}."
                        )
                    if current[target] is not None:
                        current[target].discard(asset_id)
                    continue

                if current[target] is not None and asset_id in current[target]:
                    raise ValueError(
                        f"Topology event '{event.event_id}' adds {asset_type} '{asset_id}' to member '{target}', "
                        f'which already has one with that id at time step {event.time_step}.'
                    )
                source_member = event.source_member_id or target
                require_member(source_member, event, 'source_member_id')
                source_asset = event.source_asset_id if event.source_asset_id is not None else asset_id
                if sources[source_member] is not None and source_asset not in sources[source_member]:
                    raise ValueError(
                        f"Topology event '{event.event_id}' copies {asset_type} '{source_asset}' from member "
                        f"'{source_member}', which has no such {asset_type}. Set source_asset_id to one of "
                        f"{sorted(sources[source_member])}."
                    )
                if current[target] is not None:
                    current[target].add(asset_id)
                if sources[target] is not None:
                    sources[target].add(asset_id)
            elif event.operation == 'add_asset':
                require_member(event.source_member_id or target, event, 'source_member_id')

            if event.operation == 'add_asset' and event.overrides:
                source_id = event.source_member_id or target
                if source_id in pool:
                    source = self._initial_override_target(pool[source_id], event)
                    if source is not None:
                        # Apply to a copy now, so an invalid key or value fails at construction instead of
                        # leaving the env half-changed when the event fires.
                        self._check_override_keys(source, event.overrides, event)
                        self._apply_object_overrides(deepcopy(source), event.overrides, event)

    def _initial_override_target(self, source_building: Building, event: TopologyEvent):
        """The source asset an add_asset event copies, if it exists before any event fires."""

        try:
            if event.target_asset_type == 'pv':
                return self._resolve_source_pv(source_building)
            if event.target_asset_type == 'electrical_storage':
                return self._resolve_source_storage(source_building)
            # The same default as the event itself: the target id when no source id is given (#461).
            source_asset_id = event.source_asset_id if event.source_asset_id is not None else event.target_asset_id
            if event.target_asset_type == 'charger':
                return self._resolve_source_charger(source_building, source_asset_id)
            if event.target_asset_type == 'deferrable_appliance':
                return self._resolve_source_deferrable_appliance(source_building, source_asset_id)
        except ValueError:
            return None  # created by an earlier event; checked when this event fires

        return None

    @staticmethod
    def _check_override_keys(obj: Any, overrides: Mapping[str, Any], event: TopologyEvent):
        if not isinstance(overrides, Mapping):
            raise ValueError(f"overrides in topology event '{event.event_id}' must be an object.")
        unknown = sorted(key for key in overrides if not hasattr(obj, key))
        if unknown:
            raise ValueError(
                f"Unknown override(s) {unknown} for {type(obj).__name__} in topology event '{event.event_id}'."
            )

    def _parse_events(self) -> List[TopologyEvent]:
        raw_events = []
        if isinstance(self.env.schema, Mapping):
            raw_events = self.env.schema.get('topology_events', []) or []

        events: List[TopologyEvent] = []

        for order, item in enumerate(raw_events):
            if not isinstance(item, Mapping):
                raise ValueError(f'topology_events[{order}] must be an object.')

            event_id = str(item.get('id', f'topology_event_{order}'))
            try:
                time_step = int(item.get('time_step'))
            except Exception as exc:
                raise ValueError(f"topology_events[{order}].time_step must be an integer.") from exc

            operation = str(item.get('operation', '')).strip().lower()
            if operation not in SUPPORTED_OPERATIONS:
                raise ValueError(
                    f"topology_events[{order}].operation='{operation}' is not supported."
                )

            target_asset_type = item.get('target_asset_type')
            if target_asset_type is not None:
                target_asset_type = str(target_asset_type).strip().lower()

            if operation in {'add_asset', 'remove_asset'} and target_asset_type not in SUPPORTED_ASSET_TYPES:
                raise ValueError(
                    f"topology_events[{order}] target_asset_type must be one of {sorted(SUPPORTED_ASSET_TYPES)}."
                )

            events.append(
                TopologyEvent(
                    event_id=event_id,
                    time_step=time_step,
                    operation=operation,
                    target_member_id=self._normalize_optional_str(item.get('target_member_id')),
                    target_asset_type=target_asset_type,
                    target_asset_id=self._normalize_optional_str(item.get('target_asset_id')),
                    source_member_id=self._normalize_optional_str(item.get('source_member_id')),
                    source_asset_id=self._normalize_optional_str(item.get('source_asset_id')),
                    overrides=deepcopy(item.get('overrides', {}) or {}),
                    order=order,
                )
            )

        events.sort(key=lambda e: (e.time_step, e.order, e.event_id))

        seen_ids: Set[str] = set()
        for event in events:
            if event.event_id in seen_ids:
                raise ValueError(f"Duplicate topology event id '{event.event_id}'.")
            seen_ids.add(event.event_id)

        return events

    @staticmethod
    def _normalize_optional_str(value: Any) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        return None if text == '' else text

    def _initial_member_include_flags(self) -> Mapping[str, bool]:
        flags: Dict[str, bool] = {}
        schema_buildings = {}

        if isinstance(self.env.schema, Mapping):
            schema_buildings = self.env.schema.get('buildings', {}) or {}

        for member_id in self._member_order:
            include = True
            schema_building = schema_buildings.get(member_id, {}) if isinstance(schema_buildings, Mapping) else {}
            include = parse_bool(
                schema_building.get('include', True),
                default=True,
                path=f'buildings.{member_id}.include',
            )
            flags[member_id] = bool(include)

        return flags

    def _collect_charger_observation_flags(self) -> Mapping[str, bool]:
        observations = {}
        if isinstance(self.env.schema, Mapping):
            observations = self.env.schema.get('observations', {}) or {}

        flags = {}
        for key in (
            'electric_vehicle_charger_connected_state',
            'connected_electric_vehicle_at_charger_departure_time',
            'connected_electric_vehicle_at_charger_required_soc_departure',
            'connected_electric_vehicle_at_charger_soc',
            'connected_electric_vehicle_at_charger_battery_capacity',
            'electric_vehicle_charger_incoming_state',
            'incoming_electric_vehicle_at_charger_estimated_arrival_time',
            'incoming_electric_vehicle_at_charger_estimated_soc_arrival',
        ):
            value = observations.get(key, {}) if isinstance(observations, Mapping) else {}
            active = parse_bool(
                value.get('active', False) if isinstance(value, Mapping) else False,
                default=False,
                path=f'observations.{key}.active',
            )
            flags[key] = bool(active)

        return flags

    def _is_schema_action_active(self, action_name: str) -> bool:
        actions = {}
        if isinstance(self.env.schema, Mapping):
            actions = self.env.schema.get('actions', {}) or {}

        action_data = actions.get(action_name, {}) if isinstance(actions, Mapping) else {}
        return bool(
            parse_bool(
                action_data.get('active', False) if isinstance(action_data, Mapping) else False,
                default=False,
                path=f'actions.{action_name}.active',
            )
        )

    def _is_schema_observation_active(self, observation_name: str) -> bool:
        observations = {}
        if isinstance(self.env.schema, Mapping):
            observations = self.env.schema.get('observations', {}) or {}

        obs_data = observations.get(observation_name, {}) if isinstance(observations, Mapping) else {}
        return bool(
            parse_bool(
                obs_data.get('active', False) if isinstance(obs_data, Mapping) else False,
                default=False,
                path=f'observations.{observation_name}.active',
            )
        )
