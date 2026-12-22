# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Canonical entity observation/action contract for CityLearnEnv."""

from __future__ import annotations
from dataclasses import dataclass
import time
from math import isfinite
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from gymnasium import spaces
import numpy as np

from citylearn.internal import entity_layout, entity_observations, forecast_dataset, grid_availability
from citylearn.internal.actions import building_action_kwargs
from citylearn.internal.scalars import clip_action


@dataclass(frozen=True)
class ChargerRef:
    """Resolved charger location inside the environment."""

    row: int
    building_index: int
    building_name: str
    charger_id: str
    global_id: str


@dataclass(frozen=True)
class StorageRef:
    """Resolved storage location inside the environment."""

    row: int
    building_index: int
    building_name: str
    storage_id: str
    global_id: str


@dataclass(frozen=True)
class PVRef:
    """Resolved PV location inside the environment."""

    row: int
    building_index: int
    building_name: str
    pv_id: str
    global_id: str


@dataclass(frozen=True)
class DeferrableApplianceRef:
    """Resolved deferrable appliance location inside the environment."""

    row: int
    building_index: int
    building_name: str
    appliance_id: str
    global_id: str


class _RawIdLookup(dict):
    """Raw (building-less) entity id -> building-qualified id; refuses an id two buildings share."""

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind

    def __getitem__(self, raw_id):
        global_ids = super().__getitem__(raw_id)
        if len(global_ids) > 1:
            raise AssertionError(
                f"{self.kind} id '{raw_id}' in the action map is ambiguous: it names "
                f"{', '.join(global_ids)}. Use the building-qualified id."
            )
        return global_ids[0]


class CityLearnEntityInterfaceService:
    """Build and parse canonical entity payloads."""

    BASE_BUNDLE = "entity_base"
    CORE_BUNDLE = "entity_core_electrical"
    COMMUNITY_BUNDLE = "entity_community_operational"
    FORECAST_BUNDLE = "entity_forecasts_existing"
    DERIVED_FORECAST_BUNDLE = "entity_forecasts_derived"
    TEMPORAL_BUNDLE = "entity_temporal_derived"
    ACTION_FEEDBACK_BUNDLE = "entity_action_feedback"
    DEMAND_RESPONSE_BUNDLE = "entity_demand_response"
    ROBUSTNESS_BUNDLE = "entity_robustness"
    MARKET_BUNDLE = "entity_market"
    DEFAULT_OBSERVATION_BUNDLES = {
        CORE_BUNDLE: False,
        COMMUNITY_BUNDLE: False,
        FORECAST_BUNDLE: False,
        DERIVED_FORECAST_BUNDLE: False,
        TEMPORAL_BUNDLE: False,
        ACTION_FEEDBACK_BUNDLE: False,
        DEMAND_RESPONSE_BUNDLE: False,
        ROBUSTNESS_BUNDLE: False,
        MARKET_BUNDLE: False,
    }
    FORECAST_HORIZONS = (
        ("15m", 15 * 60),
        ("1h", 60 * 60),
        ("3h", 3 * 60 * 60),
        ("6h", 6 * 60 * 60),
        ("24h", 24 * 60 * 60),
    )
    DERIVED_FORECAST_BUILDING_SIGNALS = ("load", "pv", "net")
    DERIVED_FORECAST_DISTRICT_SIGNALS = ("load", "pv", "net")

    # Upper bound of departure_feasibility_ratio (required / deliverable energy); larger values saturate.
    DEPARTURE_FEASIBILITY_MAX = 1.0e6
    # Unified sentinel for unavailable/disconnected scalar observations (e.g. EV SOC, deadlines).
    UNAVAILABLE_SENTINEL = -1.0

    LEGACY_CHARGER_FEATURES = [
        "connected_state",
        "incoming_state",
        "connected_ev_soc",
        "connected_ev_required_soc_departure",
        "connected_ev_battery_capacity_kwh",
        "connected_ev_departure_time_step",
        "incoming_ev_estimated_soc_arrival",
        "incoming_ev_estimated_arrival_time_step",
        "max_charging_power_kw",
        "max_discharging_power_kw",
    ]
    BASE_CHARGER_FEATURES = [
        "min_charging_power_kw",
        "min_discharging_power_kw",
        "charger_efficiency_ratio",
    ]
    EXTRA_CHARGER_FEATURES = [
        "commanded_power_kw",
        "applied_power_kw",
        "hours_until_departure",
        "time_until_departure_ratio",
        "energy_to_required_soc_kwh",
        "required_average_power_kw",
        "charging_slack_kw",
        "charging_priority_ratio",
        "connected_ev_soc_min_ratio",
        "can_charge",
        "can_discharge",
        "available_charge_power_kw",
        "available_discharge_power_kw",
        "available_charge_action_normalized",
        "available_discharge_action_normalized",
        "max_deliverable_energy_until_departure_kwh",
        "departure_energy_margin_kwh",
        "departure_feasibility_ratio",
        "min_required_action_normalized",
        "charge_efficiency_at_max_ratio",
        "discharge_efficiency_at_max_ratio",
        "incoming_ev_required_soc_departure",
        "incoming_ev_departure_time_step",
        "incoming_ev_hours_until_departure",
        "incoming_ev_time_until_departure_ratio",
    ]
    CHARGER_ACTION_FEEDBACK_FEATURES = [
        "last_requested_action_normalized",
        "last_limited_action_normalized",
        "last_requested_power_kw",
        "last_limited_power_kw",
        "last_projection_error_kw",
        "applied_energy_prev_15m_kwh",
        "applied_power_mean_prev_15m_kw",
        "time_since_last_nonzero_action_hours",
        "clip_reason_availability",
        "clip_reason_power_limit",
        "clip_reason_soc_limit",
        "clip_reason_building_headroom",
        "clip_reason_phase_headroom",
        "clip_reason_export_headroom",
        "clip_reason_outage",
    ]
    STORAGE_ACTION_FEEDBACK_FEATURES = [
        "last_requested_action_normalized",
        "last_limited_action_normalized",
        "last_requested_power_kw",
        "last_limited_power_kw",
        "last_applied_power_kw",
        "last_projection_error_kw",
        "applied_energy_prev_15m_kwh",
        "applied_power_mean_prev_15m_kw",
        "time_since_last_nonzero_action_hours",
        "clip_reason_power_limit",
        "clip_reason_soc_limit",
        "clip_reason_building_headroom",
        "clip_reason_phase_headroom",
        "clip_reason_export_headroom",
        "clip_reason_outage",
    ]
    ACTION_FEEDBACK_FEATURES = CHARGER_ACTION_FEEDBACK_FEATURES
    DEFERRABLE_ACTION_FEEDBACK_FEATURES = [
        "last_start_requested",
        "last_start_applied",
        "start_blocked",
        "clip_reason_building_headroom",
        "clip_reason_phase_headroom",
        "clip_reason_outage",
        "clip_reason_deferrable_window",
    ]
    INCOMING_CHARGER_LEGACY_FEATURES = {
        "incoming_state": "electric_vehicle_charger_incoming_state",
        "incoming_ev_estimated_soc_arrival": "incoming_electric_vehicle_at_charger_estimated_soc_arrival",
        "incoming_ev_estimated_arrival_time_step": "incoming_electric_vehicle_at_charger_estimated_arrival_time",
    }
    INCOMING_CHARGER_CORE_FEATURES = (
        "incoming_ev_required_soc_departure",
        "incoming_ev_departure_time_step",
        "incoming_ev_hours_until_departure",
        "incoming_ev_time_until_departure_ratio",
    )
    LEGACY_EV_FEATURES = [
        "soc",
        "battery_capacity_kwh",
        "depth_of_discharge_ratio",
    ]
    EXTRA_EV_FEATURES = [
        "soc_min_ratio",
        "soc_max_ratio",
        "energy_available_kwh",
        "energy_to_full_kwh",
    ]
    LEGACY_STORAGE_FEATURES = [
        "soc",
        "capacity_kwh",
        "nominal_power_kw",
        "electricity_consumption_kwh",
    ]
    EXTRA_STORAGE_FEATURES = [
        "max_charge_power_kw",
        "max_discharge_power_kw",
        "energy_to_full_kwh",
        "energy_available_kwh",
        "can_charge",
        "can_discharge",
        "available_charge_power_kw",
        "available_discharge_power_kw",
        "available_charge_action_normalized",
        "available_discharge_action_normalized",
        "charge_headroom_ratio",
        "discharge_available_ratio",
        "usable_soc_ratio",
        "soc_min_ratio",
    ]
    BASE_STORAGE_FEATURES = [
        "efficiency_ratio",
    ]
    PV_FEATURES = [
        "generation_power_kw",
        "installed_power_kw",
        "generation_capacity_factor_ratio",
    ]
    DEFERRABLE_APPLIANCE_FEATURES = [
        "pending",
        "running",
        "can_start",
        "deadline_missed",
        "hours_until_earliest_start",
        "hours_until_latest_start",
        "hours_until_deadline",
        "start_window_width_hours",
        "slack_steps",
        "urgency_ratio",
        "cycle_duration_steps",
        "remaining_duration_steps",
        "cycle_energy_kwh",
        "remaining_energy_kwh",
        "current_step_power_kw",
        "start_power_kw",
        "cycle_average_power_kw",
        "cycle_peak_power_kw",
        "priority",
        "must_run",
        "must_start_now",
    ]
    CORE_BUILDING_EXTRA_FEATURES = [
        "net_power_kw",
        "import_power_kw",
        "export_power_kw",
        "load_power_kw",
        "pv_power_kw",
        "pv_surplus_power_kw",
        "bess_power_kw",
        "ev_charging_power_kw",
        "charging_total_service_power_kw",
        "building_import_headroom_kw",
        "building_export_headroom_kw",
        "import_phase_headroom_kw",
        "export_phase_headroom_kw",
        "flexible_charge_power_capacity_kw",
        "flexible_discharge_power_capacity_kw",
        "flexible_energy_to_full_kwh",
        "flexible_energy_available_kwh",
    ]
    COMMUNITY_DISTRICT_EXTRA_FEATURES = [
        "community_net_power_kw",
        "community_import_power_kw",
        "community_export_power_kw",
        "community_pv_power_kw",
        "community_bess_power_kw",
        "community_ev_power_kw",
        "community_building_headroom_kw",
        "community_building_export_headroom_kw",
        "community_phase_headroom_kw",
        "community_phase_export_headroom_kw",
        "community_flexible_charge_power_capacity_kw",
        "community_flexible_discharge_power_capacity_kw",
        "community_flexible_energy_to_full_kwh",
        "community_flexible_energy_available_kwh",
        "active_buildings_count",
        "active_chargers_count",
        "active_evs_count",
        "topology_version",
    ]
    TEMPORAL_BUILDING_FEATURES = [
        "net_energy_prev_3_mean_kwh_step",
    ]
    TEMPORAL_DISTRICT_FEATURES = [
        "community_net_prev_3_mean_kwh_step",
        "hour_sin",
        "hour_cos",
        "day_type_sin",
        "day_type_cos",
        "month_sin",
        "month_cos",
        "is_weekend",
    ]
    DEMAND_RESPONSE_DISTRICT_FEATURES = [
        "dr_active",
        "dr_issuer_code",
        "dr_direction",
        "dr_target_power_kw",
        "dr_baseline_power_kw",
        "dr_baseline_valid",
        "dr_time_remaining_hours",
        "dr_activation_price_eur_per_kwh",
        "dr_shortfall_penalty_eur_per_kwh",
        "dr_previous_delivered_power_kw",
        "dr_previous_shortfall_power_kw",
    ]
    ROBUSTNESS_DISTRICT_FEATURES = [
        "robustness_active",
        "robustness_observation_corruption_count_previous",
        "robustness_forecast_corruption_count_previous",
        "robustness_action_corruption_count_previous",
        "robustness_asset_unavailable_count",
    ]
    MARKET_BUILDING_FEATURES = [
        "market_cleared_price",
        "market_cleared_quantity_kwh",
        "market_next_grid_import_price",
        "market_next_grid_export_price",
    ]
    MARKET_DISTRICT_FEATURES = [
        "market_cleared_price",
        "market_cleared_volume_kwh",
        "market_last_clearing_price",
        "market_last_clearing_volume_kwh",
    ]

    def __init__(self, env):
        self.env = env
        self._initialized = False
        self._layout_topology_version = -1
        self._observation_bundles = self._resolve_observation_bundles()
        self._action_feedback_series_cache: Dict[int, Dict[str, Any]] = {}
        self._forecast_dataset_cache: Dict[int, Tuple[Any, Any, Any]] = {}

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        # The feedback and forecast caches are keyed by object ids, which mean other objects in a copy (or in
        # another process).
        state['_action_feedback_series_cache'] = {}
        state['_forecast_dataset_cache'] = {}
        state['_observation_forecast_config'] = None
        return state

    def reset(self):
        """Rebuild specs and reusable buffers for the current episode layout."""

        self._action_feedback_series_cache = {}
        self._forecast_dataset_cache = {}
        self._build_entity_layout()
        self._build_spaces()
        self._build_specs()
        self._initialized = True
        self._layout_topology_version = int(getattr(self.env, 'topology_version', 0))

    def invalidate(self):
        """Mark specs/layout as stale and rebuild on next access."""

        self._initialized = False
        self._action_feedback_series_cache = {}
        self._forecast_dataset_cache = {}

    @property
    def observation_space(self) -> spaces.Dict:
        self._ensure_initialized()
        return self._observation_space

    @property
    def action_space(self) -> spaces.Dict:
        self._ensure_initialized()
        return self._action_space

    @property
    def specs(self) -> Mapping[str, Any]:
        self._ensure_initialized()
        return self._specs

    #: Derived observations that :py:meth:`observation_payload` can leave out for a reader that reads none of them:
    #: the ``entity_forecasts_derived`` features (``'derived_forecasts'``), the ``entity_temporal_derived`` features
    #: (``'temporal'``), the building and community ``flexible_*`` capacities of ``entity_core_electrical`` and
    #: ``entity_community_operational`` (``'flexible_capacity'``), and the ``entity_action_feedback`` features of the
    #: chargers (``'charger_action_feedback'``) and of the deferrable appliances (``'deferrable_action_feedback'``).
    OPTIONAL_OBSERVATION_GROUPS = (
        "derived_forecasts", "temporal", "flexible_capacity", "charger_action_feedback", "deferrable_action_feedback",
    )

    def observation_payload(self, skip: Sequence[str] = ()) -> Mapping[str, Any]:
        """Build canonical observations, preserving timing and copy ownership.

        The groups of :py:attr:`OPTIONAL_OBSERVATION_GROUPS` named in `skip` are not computed: their columns keep their
        reset value (zero), and the layout, every other value and the env's own observations are unchanged. Only a
        reader that reads none of those features may skip them (the business-as-usual agent, #498).
        """
        self._ensure_initialized()
        # Empty while this call has not read the derived forecast settings yet, None outside a call
        # (:py:meth:`_derived_forecast_config`). A nested call restores the outer call's state when it ends.
        previous = getattr(self, "_observation_forecast_config", None)
        self._observation_forecast_config = {}
        try:
            return self._observation_payload(skip)
        finally:
            self._observation_forecast_config = previous

    def _observation_payload(self, skip: Sequence[str]) -> Mapping[str, Any]:
        env = self.env
        context = entity_observations.context_for(self, skip)
        debug_timing = bool(getattr(env, "debug_timing", False))
        timings: Dict[str, float] = {}
        section_start = time.perf_counter() if debug_timing else 0.0

        def finish_section(name: str):
            nonlocal section_start
            if not debug_timing:
                return
            now = time.perf_counter()
            timings[f"entity_observation_{name}_time"] = now - section_start
            section_start = now

        entity_observations.reset_buffers(self)
        finish_section("buffer_reset")
        building_data = entity_observations.fill_building_rows(self, context)
        finish_section("building")
        entity_observations.fill_district_row(self, context, building_data)
        finish_section("district")
        connected_ev_names = entity_observations.fill_charger_rows(self, context)
        finish_section("charger")
        entity_observations.fill_ev_rows(self, context, connected_ev_names=connected_ev_names)
        finish_section("ev")
        entity_observations.fill_storage_rows(self, context)
        finish_section("storage")
        entity_observations.fill_pv_rows(self, context)
        finish_section("pv")
        entity_observations.fill_deferrable_rows(self, context)
        finish_section("deferrable_appliance")
        entity_observations.fill_relation_masks(self, context)
        finish_section("edges")
        entity_observations.sanitize_tables(self)
        finish_section("sanitize")
        copy_start = time.perf_counter() if debug_timing else 0.0
        payload = entity_observations.snapshot_payload(self, context)
        if debug_timing:
            timings["entity_observation_copy_time"] = time.perf_counter() - copy_start
            env._last_entity_observation_debug_timing = timings
        else:
            env._last_entity_observation_debug_timing = {}
        return payload

    def _runtime_status_payload(self) -> Mapping[str, Any]:
        """Return raw connection/quality evidence for typed consumers.

        This payload intentionally contains no policy health classification.
        Consumers such as the Typed Interface Compiler own that derivation.
        """

        service = getattr(self.env, "_robustness_service", None)
        if service is not None:
            status = dict(service.runtime_status())
        else:
            status = {
                "version": "runtime_status_v1",
                "emits_health_state": False,
                "active_events": [],
                "asset_connections": [],
                "asset_availability": [],
                "sensor_channels": [],
                "actuator_channels": [],
                "communication_links": [],
                "value_quality": [],
            }
        status["asset_connections"] = self._asset_connection_status_records()
        return status

    def _asset_connection_status_records(self) -> List[Mapping[str, Any]]:
        records: List[Mapping[str, Any]] = []
        for ref in self._charger_refs:
            connected = bool(
                ref.row < len(self._charger_to_ev_connected_mask)
                and self._charger_to_ev_connected_mask[ref.row] > 0.5
            )
            ev_id = None
            if connected and ref.row < len(self._charger_to_ev_connected):
                ev_row = int(self._charger_to_ev_connected[ref.row, 1])
                if 0 <= ev_row < len(self._ev_ids):
                    ev_id = str(self._ev_ids[ev_row])
            records.append(
                {
                    "relation": "charger_to_ev_connected",
                    "source_type": "charger",
                    "source_id": str(ref.global_id),
                    "target_type": "ev",
                    "target_id": ev_id,
                    "building_id": str(ref.building_name),
                    "connection": "CONNECTED" if connected else "DISCONNECTED",
                    "availability": "AVAILABLE",
                    "quality": "NOMINAL",
                    "fault_mode": None,
                    "event_ids": [],
                }
            )
        return records

    def parse_actions(self, actions: Any) -> List[Mapping[str, float]]:
        """Parse canonical entity action payload into per-building action dicts."""

        self._ensure_initialized()
        if self._is_flat_like(actions):
            vectors = self._parse_flat_like(actions)
            return self._map_vectors_to_action_dicts(vectors)

        if not isinstance(actions, Mapping):
            raise AssertionError("Entity interface expects mapping payload with action tables.")

        tables = actions.get("tables", actions)
        if not isinstance(tables, Mapping):
            raise AssertionError("Entity action 'tables' must be a mapping of entity tables.")

        building_table = self._action_table_candidate(actions, tables, "building")
        charger_table = self._action_table_candidate(actions, tables, "charger")
        deferrable_appliance_table = self._action_table_candidate(actions, tables, "deferrable_appliance")

        building_table = self._to_2d_array(building_table, rows=len(self._building_ids), cols=len(self._building_action_features))
        charger_table = self._to_2d_array(charger_table, rows=len(self._charger_refs), cols=len(self._charger_action_features))
        deferrable_appliance_table = self._to_2d_array(
            deferrable_appliance_table,
            rows=len(self._deferrable_appliance_refs),
            cols=len(self._deferrable_appliance_action_features),
        )
        if self._has_action_overrides(actions):
            building_overrides, charger_overrides, deferrable_appliance_overrides = self._resolve_map_overrides(actions)
        else:
            building_overrides, charger_overrides, deferrable_appliance_overrides = {}, {}, {}

        parsed_actions = []
        for building_idx, building in enumerate(self.env.buildings):
            per_building_map = building_overrides.get(building.name, {})
            values = []

            for action_name, low, high in zip(building.active_actions, building.action_space.low, building.action_space.high):
                value = 0.0
                if action_name in self._building_action_col_by_name:
                    col = self._building_action_col_by_name[action_name]
                    if building_table is not None:
                        value = building_table[building_idx, col]
                    if isinstance(per_building_map, Mapping) and action_name in per_building_map:
                        value = self._action_scalar(per_building_map[action_name], float(value))

                elif action_name.startswith("electric_vehicle_storage_"):
                    row = self._charger_row_by_ev_action_name.get((building_idx, action_name))
                    if row is not None and row >= 0 and charger_table is not None and charger_table.shape[1] > 0:
                        value = charger_table[row, 0]
                    charger_ref = self._charger_refs[row] if row is not None and row >= 0 else None
                    if charger_ref is not None:
                        charger_payload = charger_overrides.get(charger_ref.global_id, {})
                        if isinstance(charger_payload, Mapping) and "electric_vehicle_storage" in charger_payload:
                            value = self._action_scalar(charger_payload["electric_vehicle_storage"], float(value))
                    if isinstance(per_building_map, Mapping) and action_name in per_building_map:
                        value = self._action_scalar(per_building_map[action_name], float(value))

                elif action_name.startswith("deferrable_appliance_"):
                    row = self._deferrable_appliance_row_by_action_name.get((building_idx, action_name))
                    if row is not None and row >= 0 and deferrable_appliance_table is not None and deferrable_appliance_table.shape[1] > 0:
                        value = deferrable_appliance_table[row, 0]
                    ref = self._deferrable_appliance_refs[row] if row is not None and row >= 0 else None
                    if ref is not None:
                        payload = deferrable_appliance_overrides.get(ref.global_id, {})
                        if isinstance(payload, Mapping) and "start" in payload:
                            value = self._action_scalar(payload["start"], float(value))
                    if isinstance(per_building_map, Mapping) and action_name in per_building_map:
                        value = self._action_scalar(per_building_map[action_name], float(value))

                if not np.isfinite(float(value)):
                    # Reject before clipping, as the flat interface does: np.clip maps inf to a bound and keeps NaN.
                    raise ValueError(
                        f"Action '{action_name}' of building '{building.name}' is {value!r}; actions must be finite numbers."
                    )
                values.append(float(clip_action(value, low, high)))

            parsed_actions.append(building_action_kwargs(building.active_actions, values))

        return parsed_actions

    @staticmethod
    def _action_table_candidate(actions: Mapping[str, Any], tables: Mapping[str, Any], name: str) -> Any:
        value = tables.get(name)
        if tables is actions and isinstance(value, Mapping):
            return None
        return value

    @staticmethod
    def _has_action_overrides(actions: Mapping[str, Any]) -> bool:
        raw_map = actions.get("map")
        if raw_map is not None:
            if not isinstance(raw_map, Mapping):
                raise AssertionError("Entity action 'map' must be a mapping keyed by canonical entity ids.")
            if len(raw_map) > 0:
                return True

        for key in ("building", "charger", "deferrable_appliance"):
            value = actions.get(key)
            if isinstance(value, Mapping) and len(value) > 0:
                return True

        return False

    def _resolve_map_overrides(self, actions: Mapping[str, Any]) -> Tuple[Mapping[str, Mapping[str, Any]], Mapping[str, Mapping[str, Any]], Mapping[str, Mapping[str, Any]]]:
        raw_map = actions.get("map")
        if raw_map is None:
            raw_map = {}
            legacy_building_map = actions.get("building") or {}
            legacy_charger_map = actions.get("charger") or {}
            legacy_deferrable_map = actions.get("deferrable_appliance") or {}
            if isinstance(legacy_building_map, Mapping):
                for key, payload in legacy_building_map.items():
                    raw_map[f"building:{key}"] = payload
            if isinstance(legacy_charger_map, Mapping):
                for key, payload in legacy_charger_map.items():
                    raw_map[f"charger:{key}"] = payload
            if isinstance(legacy_deferrable_map, Mapping):
                for key, payload in legacy_deferrable_map.items():
                    raw_map[f"deferrable_appliance:{key}"] = payload

        if not isinstance(raw_map, Mapping):
            raise AssertionError("Entity action 'map' must be a mapping keyed by canonical entity ids.")

        building_ids = set(self._building_ids)
        charger_global_ids = {ref.global_id for ref in self._charger_refs}
        charger_raw_to_global = self._raw_id_lookup(
            "Charger", ((ref.charger_id, ref.global_id) for ref in self._charger_refs)
        )
        deferrable_global_ids = {ref.global_id for ref in self._deferrable_appliance_refs}
        # Appliance names are scoped to their building and may repeat across buildings.
        deferrable_raw_to_global = self._raw_id_lookup(
            "Deferrable appliance",
            ((ref.appliance_id, ref.global_id) for ref in self._deferrable_appliance_refs),
        )
        building_overrides: Dict[str, Mapping[str, Any]] = {}
        charger_overrides: Dict[str, Mapping[str, Any]] = {}
        deferrable_appliance_overrides: Dict[str, Mapping[str, Any]] = {}

        for raw_id, payload in raw_map.items():
            if not isinstance(payload, Mapping):
                raise AssertionError(f"Entity action map entry for '{raw_id}' must be a mapping of action values.")

            raw_key = str(raw_id)
            entity_kind, entity_id = self._split_map_id(raw_key)

            if entity_kind is None:
                if raw_key in building_ids:
                    entity_kind, entity_id = "building", raw_key
                elif raw_key in charger_global_ids:
                    entity_kind, entity_id = "charger", raw_key
                elif raw_key in charger_raw_to_global:
                    entity_kind, entity_id = "charger", charger_raw_to_global[raw_key]
                elif raw_key in deferrable_global_ids:
                    entity_kind, entity_id = "deferrable_appliance", raw_key
                elif raw_key in deferrable_raw_to_global:
                    entity_kind, entity_id = "deferrable_appliance", deferrable_raw_to_global[raw_key]
                else:
                    raise AssertionError(f"Unknown entity id '{raw_key}' in action map.")

            if entity_kind == "building":
                if entity_id not in building_ids:
                    raise AssertionError(f"Unknown building id '{entity_id}' in action map.")
                building_overrides[entity_id] = dict(payload)
                continue

            if entity_kind == "charger":
                if entity_id in charger_raw_to_global:
                    entity_id = charger_raw_to_global[entity_id]
                if entity_id not in charger_global_ids:
                    raise AssertionError(f"Unknown charger id '{entity_id}' in action map.")
                charger_overrides[entity_id] = dict(payload)
                continue

            if entity_kind == "deferrable_appliance":
                if entity_id in deferrable_raw_to_global:
                    entity_id = deferrable_raw_to_global[entity_id]
                if entity_id not in deferrable_global_ids:
                    raise AssertionError(f"Unknown deferrable_appliance id '{entity_id}' in action map.")
                deferrable_appliance_overrides[entity_id] = dict(payload)
                continue

            raise AssertionError(f"Unknown entity kind '{entity_kind}' in action map id '{raw_key}'.")

        self._validate_override_keys(building_overrides, charger_overrides, deferrable_appliance_overrides)
        return building_overrides, charger_overrides, deferrable_appliance_overrides

    @staticmethod
    def _raw_id_lookup(kind: str, pairs) -> "_RawIdLookup":
        lookup = _RawIdLookup(kind)
        for raw_id, global_id in pairs:
            lookup.setdefault(raw_id, []).append(global_id)
        return lookup

    @staticmethod
    def _split_map_id(raw_key: str) -> Tuple[Optional[str], Optional[str]]:
        if ":" not in raw_key:
            return None, None
        entity_kind, entity_id = raw_key.split(":", 1)
        entity_kind = entity_kind.strip().lower()
        entity_id = entity_id.strip()
        if entity_kind == "" or entity_id == "":
            return None, None
        return entity_kind, entity_id

    def _validate_override_keys(
        self,
        building_overrides: Mapping[str, Mapping[str, Any]],
        charger_overrides: Mapping[str, Mapping[str, Any]],
        deferrable_appliance_overrides: Mapping[str, Mapping[str, Any]],
    ):
        for building in self.env.buildings:
            payload = building_overrides.get(building.name, {})
            if not payload:
                continue
            unknown = [key for key in payload.keys() if key not in set(building.active_actions)]
            if unknown:
                raise AssertionError(
                    f"Unknown building action keys for '{building.name}': {sorted(unknown)}."
                )

        for charger_global_id, payload in charger_overrides.items():
            unknown = [key for key in payload.keys() if key != "electric_vehicle_storage"]
            if unknown:
                raise AssertionError(
                    f"Unknown charger action keys for '{charger_global_id}': {sorted(unknown)}."
                )

        for appliance_global_id, payload in deferrable_appliance_overrides.items():
            unknown = [key for key in payload.keys() if key != "start"]
            if unknown:
                raise AssertionError(
                    f"Unknown deferrable_appliance action keys for '{appliance_global_id}': {sorted(unknown)}."
                )

    def _parse_flat_like(self, actions: Any) -> List[List[float]]:
        env = self.env

        def _is_scalar(value: Any) -> bool:
            return bool(np.isscalar(value))

        def _to_vector(value: Any, *, context: str) -> List[float]:
            if isinstance(value, np.ndarray):
                if value.ndim == 1:
                    return value.tolist()
                if value.ndim == 2 and value.shape[0] == 1:
                    return value[0].tolist()
                raise AssertionError(f"{context} must be a 1D action vector.")

            if isinstance(value, (list, tuple)):
                if len(value) == 0:
                    return []
                if all(_is_scalar(v) for v in value):
                    return list(value)
                if len(value) == 1 and isinstance(value[0], (list, tuple, np.ndarray)):
                    return _to_vector(value[0], context=context)
                raise AssertionError(f"{context} must be a 1D action vector.")

            raise AssertionError(f"{context} must be a 1D action vector.")

        vectors: List[List[float]]
        if env.central_agent:
            merged = _to_vector(actions, context="central_agent actions")
            expected = env._expected_central_action_count
            if len(merged) != expected:
                raise AssertionError(f"Expected {expected} actions but {len(merged)} were parsed to env.step.")
            vectors = []
            cursor = 0
            for building in env.buildings:
                size = building.action_space.shape[0]
                vectors.append(merged[cursor:cursor + size])
                cursor += size
        else:
            if isinstance(actions, np.ndarray):
                if actions.ndim != 2:
                    raise AssertionError("Expected one action vector per building when central_agent=False.")
                vectors = [row.tolist() for row in actions]
            elif isinstance(actions, (list, tuple)):
                vectors = [_to_vector(row, context=f"building action vector at index {idx}") for idx, row in enumerate(actions)]
            else:
                raise AssertionError("Expected one action vector per building when central_agent=False.")

            expected = len(env.buildings)
            if len(vectors) != expected:
                raise AssertionError(f"Expected {expected} building action vectors but {len(vectors)} were provided.")

        for building, vector in zip(env.buildings, vectors):
            expected = building.action_space.shape[0]
            if len(vector) != expected:
                raise AssertionError(f"Expected {expected} for {building.name} but {len(vector)} actions were provided.")

        return vectors

    def _map_vectors_to_action_dicts(self, vectors: Sequence[Sequence[float]]) -> List[Mapping[str, float]]:
        parsed_actions = []
        active_actions = self.env._active_actions_cache

        # Flat vectors follow the flat rule: clipped to the action space, as the entity tables are.
        for i, building in enumerate(self.env.buildings):
            space = building.action_space
            lows, highs = space.low.tolist(), space.high.tolist()
            values = []
            for act_name, action, low, high in zip(active_actions[i], vectors[i], lows, highs):
                if isinstance(action, (bool, np.bool_)):
                    raise ValueError(
                        f"Action '{act_name}' of building '{building.name}' is {action!r}; actions must be finite numbers."
                    )
                values.append(clip_action(action, low, high))
            parsed_actions.append(building_action_kwargs(active_actions[i], values))

        return parsed_actions

    def _resolve_observation_bundles(self) -> Mapping[str, bool]:
        schema = self.env.schema if isinstance(self.env.schema, Mapping) else {}
        raw = schema.get("observation_bundles") if isinstance(schema, Mapping) else None
        if raw is None:
            raw = {}
        elif not isinstance(raw, Mapping):
            raise ValueError(f"observation_bundles must be a mapping, got {type(raw).__name__}.")

        unknown = sorted(set(raw.keys()) - set(self.DEFAULT_OBSERVATION_BUNDLES.keys()))
        if unknown:
            accepted = sorted(self.DEFAULT_OBSERVATION_BUNDLES.keys())
            raise ValueError(f"Unknown observation_bundles key(s): {unknown}. Accepted keys: {accepted}.")

        resolved = dict(self.DEFAULT_OBSERVATION_BUNDLES)
        market_uses_bids = bool(getattr(getattr(self.env, "_community_market_service", None), "uses_bids", False))
        is_flat = getattr(self.env, "interface", "flat") == "flat"
        for bundle_name in resolved:
            default_flag = True if (bundle_name == self.MARKET_BUNDLE and market_uses_bids) else False
            if is_flat and bundle_name == self.MARKET_BUNDLE and market_uses_bids:
                resolved[bundle_name] = True
                continue
            value = raw.get(bundle_name, default_flag)
            if isinstance(value, Mapping):
                value = value.get("active", default_flag)
            if isinstance(value, str):
                resolved[bundle_name] = value.strip().lower() in {"1", "true", "yes", "on"}
            else:
                resolved[bundle_name] = bool(value)

        return resolved

    def _bundle_enabled(self, bundle_name: str) -> bool:
        return bool(self._observation_bundles.get(bundle_name, False))

    def _step_hours(self) -> float:
        return max(float(self.env.seconds_per_time_step) / 3600.0, 1.0e-6)

    @staticmethod
    def _append_unique(target: List[str], values: Sequence[str]):
        for value in values:
            if value not in target:
                target.append(value)

    def _derived_forecast_horizons(self) -> Tuple[Tuple[str, int], ...]:
        """Return derived forecast horizons whose duration is at least one simulation time step."""
        step_seconds = max(float(getattr(self.env, "seconds_per_time_step", 3600.0) or 3600.0), 1.0)
        horizons = tuple(
            (label, seconds)
            for label, seconds in self.FORECAST_HORIZONS
            if float(seconds) >= step_seconds - 1.0e-9
        )
        return horizons if horizons else (self.FORECAST_HORIZONS[-1],)

    @classmethod
    def _derived_forecast_building_features(
        cls,
        horizons: Optional[Sequence[Tuple[str, int]]] = None,
    ) -> List[str]:
        active_horizons = cls.FORECAST_HORIZONS if horizons is None else horizons
        features: List[str] = []
        for label, _ in active_horizons:
            for signal in cls.DERIVED_FORECAST_BUILDING_SIGNALS:
                features.append(f"forecast_{signal}_next_{label}_kw")
        return features

    @classmethod
    def _derived_forecast_district_features(
        cls,
        horizons: Optional[Sequence[Tuple[str, int]]] = None,
    ) -> List[str]:
        active_horizons = cls.FORECAST_HORIZONS if horizons is None else horizons
        features: List[str] = []
        for label, _ in active_horizons:
            features.append(f"forecast_price_next_{label}")
            for signal in cls.DERIVED_FORECAST_DISTRICT_SIGNALS:
                features.append(f"forecast_community_{signal}_next_{label}_kw")
        return features

    def _forecast_config_meta(self) -> Mapping[str, Any]:
        config = self._derived_forecast_config()
        method = config["method"]
        return {
            "source": "actual_future" if method == "actual_future" else "mixed_causal",
            "type": "point",
            "load_pv_method": method,
            "price_source": config["price_source"],
            "price_horizon_steps": list(config["price_horizon_steps"]),
            "price_intermediate_horizon_alignment": (
                "realized_target"
                if config["price_source"] == "known_future_market_input"
                else "earliest_declared_horizon_with_historical_issue_time"
            ),
            "persistence_period_seconds": config["period_seconds"],
            "cold_start": config["cold_start"],
            "horizons": [label for label, _ in self._derived_forecast_horizons()],
            "building_signals": list(self.DERIVED_FORECAST_BUILDING_SIGNALS),
            "district_signals": ["price", *[f"community_{signal}" for signal in self.DERIVED_FORECAST_DISTRICT_SIGNALS]],
        }

    def _derived_forecast_config(self) -> Mapping[str, Any]:
        # Within one observation_payload call the schema settings cannot change, so the first result of the call is
        # reused by every building and horizon of that call (#495).
        resolved = getattr(self, "_observation_forecast_config", None)
        if resolved:
            return resolved["config"]
        schema = getattr(self.env, "schema", {}) or {}
        raw = schema.get("derived_forecasts", {}) if isinstance(schema, Mapping) else {}
        raw = raw if isinstance(raw, Mapping) else {}
        # Called for every building and step: reuse the validated result while
        # the schema settings are unchanged.
        key = repr(sorted(raw.items(), key=lambda item: str(item[0])))
        cached = getattr(self, "_derived_forecast_config_cache", None)
        if cached is not None and cached[0] == key:
            config = cached[1]
        else:
            config = self._validated_derived_forecast_config(raw)
            self._derived_forecast_config_cache = (key, config)
        if resolved is not None:
            resolved["config"] = config
        return config

    def _validated_derived_forecast_config(self, raw: Mapping[str, Any]) -> Mapping[str, Any]:
        method = str(raw.get("load_pv_method", raw.get("method", "daily_persistence"))).strip().lower()
        if method not in {"actual_future", "daily_persistence"}:
            raise ValueError(
                "derived_forecasts.load_pv_method must be one of "
                "{'actual_future', 'daily_persistence'}."
            )

        period_seconds = float(raw.get("persistence_period_seconds", 24 * 60 * 60))
        if not np.isfinite(period_seconds) or period_seconds <= 0.0:
            raise ValueError("derived_forecasts.persistence_period_seconds must be > 0.")

        cold_start = str(raw.get("cold_start", "previous_step")).strip().lower()
        if cold_start not in {"previous_step", "current_step"}:
            raise ValueError(
                "derived_forecasts.cold_start must be one of {'previous_step', 'current_step'}."
            )
        if cold_start == "current_step":
            cold_start = "previous_step"

        price_source = str(
            raw.get("price_source", "known_future_market_input")
        ).strip().lower()
        if price_source not in {
            "known_future_market_input",
            "publication_aware_day_ahead_market_input",
            "daily_persistence",
        }:
            raise ValueError(
                "derived_forecasts.price_source must be one of "
                "{'known_future_market_input', "
                "'publication_aware_day_ahead_market_input', "
                "'daily_persistence'}."
            )

        raw_price_horizons = raw.get("price_horizon_steps", [1, 2, 3])
        try:
            price_horizon_steps = tuple(int(value) for value in raw_price_horizons)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "derived_forecasts.price_horizon_steps must be an ordered sequence of positive integers."
            ) from exc
        if (
            len(price_horizon_steps) != 3
            or any(value <= 0 for value in price_horizon_steps)
            or tuple(sorted(price_horizon_steps)) != price_horizon_steps
            or len(set(price_horizon_steps)) != len(price_horizon_steps)
        ):
            raise ValueError(
                "derived_forecasts.price_horizon_steps must contain three strictly increasing positive integers."
            )

        return {
            "method": method,
            "period_seconds": period_seconds,
            "cold_start": cold_start,
            "price_source": price_source,
            "price_horizon_steps": price_horizon_steps,
        }

    @staticmethod
    def _series_mean(values: Sequence[float], indices: Sequence[int], fallback: float) -> float:
        filtered: List[float] = []
        for idx in indices:
            if idx < 0:
                continue
            try:
                value = float(values[idx])
            except Exception:
                continue
            if np.isfinite(value):
                filtered.append(value)
        if len(filtered) == 0:
            return float(fallback)
        return float(np.mean(filtered))

    FEATURE_UNIT_MAP: Mapping[str, str] = {
        # Calendar & temporal
        "month": "index",
        "day_type": "index",
        "hour": "index",
        "minutes": "index",
        "seconds": "index",
        "daylight_savings_status": "flag",
        "hour_sin": "unitless",
        "hour_cos": "unitless",
        "day_type_sin": "unitless",
        "day_type_cos": "unitless",
        "month_sin": "unitless",
        "month_cos": "unitless",
        "is_weekend": "flag",
        # Weather, carbon & pricing
        "outdoor_dry_bulb_temperature": "deg_c",
        "outdoor_relative_humidity": "percent",
        "diffuse_solar_irradiance": "w_per_m2",
        "direct_solar_irradiance": "w_per_m2",
        "carbon_intensity": "kgco2_per_kwh",
        "electricity_pricing": "currency_per_kwh",
        # Indoor thermal, comfort & occupancy
        "indoor_dry_bulb_temperature": "deg_c",
        "average_unmet_cooling_setpoint_difference": "deg_c",
        "indoor_relative_humidity": "percent",
        "indoor_dry_bulb_temperature_cooling_set_point": "deg_c",
        "indoor_dry_bulb_temperature_heating_set_point": "deg_c",
        "indoor_dry_bulb_temperature_cooling_delta": "deg_c",
        "indoor_dry_bulb_temperature_heating_delta": "deg_c",
        "comfort_band": "deg_c",
        "occupant_count": "count",
        "occupant_interaction_indoor_dry_bulb_temperature_set_point_delta": "deg_c",
        "hvac_mode": "code",
        # Building demands, consumptions, SOCs & efficiencies
        "non_shiftable_load": "kwh",
        "solar_generation": "kwh",
        "cooling_demand": "kwh",
        "heating_demand": "kwh",
        "dhw_demand": "kwh",
        "cooling_electricity_consumption": "kwh",
        "heating_electricity_consumption": "kwh",
        "dhw_electricity_consumption": "kwh",
        "cooling_storage_electricity_consumption": "kwh",
        "heating_storage_electricity_consumption": "kwh",
        "dhw_storage_electricity_consumption": "kwh",
        "electrical_storage_electricity_consumption": "kwh",
        "net_electricity_consumption": "kwh",
        "deferrable_appliance_electricity_consumption": "kwh",
        "washing_machine_electricity_consumption": "kwh",
        "cooling_storage_soc": "ratio",
        "heating_storage_soc": "ratio",
        "dhw_storage_soc": "ratio",
        "electrical_storage_soc": "ratio",
        "cooling_device_efficiency": "cop",
        "heating_device_efficiency": "cop",
        "dhw_device_efficiency": "cop",
        "power_outage": "flag",
        "power_outage_unserved_energy": "kwh",
        "available_grid_power": "kw",
        "charging_constraint_violation_kwh": "kwh",
        "charging_building_headroom_kw": "kw",
        "charging_building_export_headroom_kw": "kw",
        # Core building electrical & temporal
        "net_power_kw": "kw",
        "import_power_kw": "kw",
        "export_power_kw": "kw",
        "load_power_kw": "kw",
        "pv_power_kw": "kw",
        "pv_surplus_power_kw": "kw",
        "bess_power_kw": "kw",
        "ev_charging_power_kw": "kw",
        "charging_total_service_power_kw": "kw",
        "building_import_headroom_kw": "kw",
        "building_export_headroom_kw": "kw",
        "import_phase_headroom_kw": "kw",
        "export_phase_headroom_kw": "kw",
        "flexible_charge_power_capacity_kw": "kw",
        "flexible_discharge_power_capacity_kw": "kw",
        "flexible_energy_to_full_kwh": "kwh",
        "flexible_energy_available_kwh": "kwh",
        "net_energy_prev_3_mean_kwh_step": "kwh_step",
        # Community / district operational & temporal
        "community_net_power_kw": "kw",
        "community_import_power_kw": "kw",
        "community_export_power_kw": "kw",
        "community_pv_power_kw": "kw",
        "community_bess_power_kw": "kw",
        "community_ev_power_kw": "kw",
        "community_building_headroom_kw": "kw",
        "community_building_export_headroom_kw": "kw",
        "community_phase_headroom_kw": "kw",
        "community_phase_export_headroom_kw": "kw",
        "community_flexible_charge_power_capacity_kw": "kw",
        "community_flexible_discharge_power_capacity_kw": "kw",
        "community_flexible_energy_to_full_kwh": "kwh",
        "community_flexible_energy_available_kwh": "kwh",
        "community_net_prev_3_mean_kwh_step": "kwh_step",
        "active_buildings_count": "count",
        "active_chargers_count": "count",
        "active_evs_count": "count",
        "topology_version": "index",
        # Demand response
        "dr_active": "flag",
        "dr_issuer_code": "code",
        "dr_direction": "code",
        "dr_target_power_kw": "kw",
        "dr_baseline_power_kw": "kw",
        "dr_baseline_valid": "flag",
        "dr_time_remaining_hours": "h",
        "dr_activation_price_eur_per_kwh": "eur_per_kwh",
        "dr_shortfall_penalty_eur_per_kwh": "eur_per_kwh",
        "dr_previous_delivered_power_kw": "kw",
        "dr_previous_shortfall_power_kw": "kw",
        # Robustness
        "robustness_active": "flag",
        "robustness_observation_corruption_count_previous": "count",
        "robustness_forecast_corruption_count_previous": "count",
        "robustness_action_corruption_count_previous": "count",
        "robustness_asset_unavailable_count": "count",
        # Charger
        "connected_state": "flag",
        "incoming_state": "flag",
        "connected_ev_soc": "ratio",
        "connected_ev_required_soc_departure": "ratio",
        "connected_ev_battery_capacity_kwh": "kwh",
        "connected_ev_departure_time_step": "time_step",
        "incoming_ev_estimated_soc_arrival": "ratio",
        "incoming_ev_estimated_arrival_time_step": "time_step",
        "max_charging_power_kw": "kw",
        "max_discharging_power_kw": "kw",
        "min_charging_power_kw": "kw",
        "min_discharging_power_kw": "kw",
        "charger_efficiency_ratio": "ratio",
        "commanded_power_kw": "kw",
        "applied_power_kw": "kw",
        "hours_until_departure": "h",
        "time_until_departure_ratio": "ratio",
        "energy_to_required_soc_kwh": "kwh",
        "required_average_power_kw": "kw",
        "charging_slack_kw": "kw",
        "charging_priority_ratio": "ratio",
        "connected_ev_soc_min_ratio": "ratio",
        "can_charge": "flag",
        "can_discharge": "flag",
        "available_charge_power_kw": "kw",
        "available_discharge_power_kw": "kw",
        "available_charge_action_normalized": "ratio",
        "available_discharge_action_normalized": "ratio",
        "max_deliverable_energy_until_departure_kwh": "kwh",
        "departure_energy_margin_kwh": "kwh",
        "departure_feasibility_ratio": "ratio",
        "min_required_action_normalized": "ratio",
        "charge_efficiency_at_max_ratio": "ratio",
        "discharge_efficiency_at_max_ratio": "ratio",
        "incoming_ev_required_soc_departure": "ratio",
        "incoming_ev_departure_time_step": "time_step",
        "incoming_ev_hours_until_departure": "h",
        "incoming_ev_time_until_departure_ratio": "ratio",
        # Action feedback (charger, storage, deferrable)
        "last_requested_action_normalized": "ratio",
        "last_limited_action_normalized": "ratio",
        "last_requested_power_kw": "kw",
        "last_limited_power_kw": "kw",
        "last_applied_power_kw": "kw",
        "last_projection_error_kw": "kw",
        "applied_energy_prev_15m_kwh": "kwh",
        "applied_power_mean_prev_15m_kw": "kw",
        "time_since_last_nonzero_action_hours": "h",
        "clip_reason_availability": "flag",
        "clip_reason_power_limit": "flag",
        "clip_reason_soc_limit": "flag",
        "clip_reason_building_headroom": "flag",
        "clip_reason_phase_headroom": "flag",
        "clip_reason_export_headroom": "flag",
        "clip_reason_outage": "flag",
        "clip_reason_deferrable_window": "flag",
        "last_start_requested": "flag",
        "last_start_applied": "flag",
        "start_blocked": "flag",
        # EV
        "soc": "ratio",
        "battery_capacity_kwh": "kwh",
        "depth_of_discharge_ratio": "ratio",
        "soc_min_ratio": "ratio",
        "soc_max_ratio": "ratio",
        "energy_available_kwh": "kwh",
        "energy_to_full_kwh": "kwh",
        # Storage
        "capacity_kwh": "kwh",
        "nominal_power_kw": "kw",
        "electricity_consumption_kwh": "kwh",
        "efficiency_ratio": "ratio",
        "max_charge_power_kw": "kw",
        "max_discharge_power_kw": "kw",
        "charge_headroom_ratio": "ratio",
        "discharge_available_ratio": "ratio",
        "usable_soc_ratio": "ratio",
        # PV
        "generation_power_kw": "kw",
        "installed_power_kw": "kw",
        "generation_capacity_factor_ratio": "ratio",
        # Deferrable appliance
        "pending": "flag",
        "running": "flag",
        "can_start": "flag",
        "deadline_missed": "flag",
        "hours_until_earliest_start": "h",
        "hours_until_latest_start": "h",
        "hours_until_deadline": "h",
        "start_window_width_hours": "h",
        "slack_steps": "time_step",
        "urgency_ratio": "ratio",
        "cycle_duration_steps": "time_step",
        "remaining_duration_steps": "time_step",
        "cycle_energy_kwh": "kwh",
        "remaining_energy_kwh": "kwh",
        "current_step_power_kw": "kw",
        "start_power_kw": "kw",
        "cycle_average_power_kw": "kw",
        "cycle_peak_power_kw": "kw",
        "priority": "ratio",
        "must_run": "flag",
        "must_start_now": "flag",
        # Entity action features
        "cooling_storage": "action_normalized",
        "heating_storage": "action_normalized",
        "dhw_storage": "action_normalized",
        "electrical_storage": "action_normalized",
        "electric_vehicle_storage": "action_normalized",
        "cooling_device": "action_normalized",
        "heating_device": "action_normalized",
        "cooling_or_heating_device": "action_normalized",
        "market_bid_quantity": "action_normalized",
        "market_bid_price": "action_normalized",
        "start": "flag",
        # Community market (entity_market)
        "market_cleared_price": "currency_per_kwh",
        "market_cleared_quantity_kwh": "kwh",
        "market_cleared_volume_kwh": "kwh",
        "market_next_grid_import_price": "currency_per_kwh",
        "market_next_grid_export_price": "currency_per_kwh",
        "market_last_clearing_price": "currency_per_kwh",
        "market_last_clearing_volume_kwh": "kwh",
    }
    _ESCALATOR_SUFFIX_UNITS: Mapping[str, str] = {
        "_passengers_from_trains_15min": "count",
        "_background_pedestrians_15min": "count",
        "_passengers_expected_15min": "count",
        "_unserved_passengers_15min": "count",
        "_passing_trains": "count",
        "_minutes_to_next_train": "min",
        "_people_detected": "flag",
        "_available": "flag",
        "_service_required": "flag",
        "_service_met": "flag",
        "_state": "index",
        "_requested_state": "index",
        "_power_kw": "kw",
    }

    @classmethod
    def _infer_unit(cls, name: str) -> str:
        key = str(name).strip().lower()
        exact = cls.FEATURE_UNIT_MAP.get(key)
        if exact is not None:
            return exact

        # Parameterized forecast predictions: <base>_predicted_<k>
        if "_predicted_" in key:
            base, _, horizon = key.rpartition("_predicted_")
            if horizon.isdigit() and base in cls.FEATURE_UNIT_MAP:
                return cls.FEATURE_UNIT_MAP[base]

        # Parameterized derived forecasts: forecast_price_next_<h>, forecast_[community_]<sig>_next_<h>_kw
        if key.startswith("forecast_price_next_"):
            return "currency_per_kwh"
        if key.startswith("forecast_") and "_next_" in key and key.endswith("_kw"):
            return "kw"

        # Parameterized phase features: charging_phase_<p>_{power,headroom,export_headroom}_kw, phase_connection_<p>
        if key.startswith("charging_phase_") and (
            key.endswith("_power_kw") or key.endswith("_headroom_kw")
        ):
            return "kw"
        if key.startswith("phase_connection_"):
            return "flag"

        # Parameterized escalator observations and actions: escalator_<name>_<suffix> or escalator_<name>
        if key.startswith("escalator_"):
            for suffix, unit in cls._ESCALATOR_SUFFIX_UNITS.items():
                if key.endswith(suffix):
                    return unit
            return "action_normalized"

        if key.startswith("market_bid_quantity_") or key.startswith("market_bid_price_"):
            return "action_normalized"

        return "unknown"

    def _feature_metadata_for_table(self, table_name: str, features: Sequence[str]) -> Mapping[str, Mapping[str, Any]]:
        bundle_map = self._table_feature_bundle.get(table_name, {})
        legacy_map = self._table_feature_legacy.get(table_name, {})
        metadata: Dict[str, Mapping[str, Any]] = {}

        for feature in features:
            metadata[feature] = {
                "unit": self._infer_unit(feature),
                "bundle": bundle_map.get(feature, "legacy"),
                "legacy": bool(legacy_map.get(feature, True)),
            }

        return metadata

    def _build_electrical_building_metrics(
        self,
        *,
        building,
        endogenous_t: int,
        control_t: int,
        step_hours: float,
        flexible_capacity: bool = True,
    ) -> Mapping[str, float]:
        settled = int(control_t) > 0
        if settled:
            net_energy = self._safe_index(building.net_electricity_consumption, endogenous_t, 0.0)
            import_energy = max(net_energy, 0.0)
            export_energy = max(-net_energy, 0.0)
            pv_energy = abs(self._safe_index(building.solar_generation, endogenous_t, 0.0))
            bess_energy = self._safe_index(building.electrical_storage_electricity_consumption, endogenous_t, 0.0)
            ev_energy = self._safe_index(building.chargers_electricity_consumption, endogenous_t, 0.0)
            cooling = self._safe_index(building.cooling_electricity_consumption, endogenous_t, 0.0)
            heating = self._safe_index(building.heating_electricity_consumption, endogenous_t, 0.0)
            dhw = self._safe_index(building.dhw_electricity_consumption, endogenous_t, 0.0)
            non_shiftable = self._safe_index(building.non_shiftable_load_electricity_consumption, endogenous_t, 0.0)
            deferrable = self._safe_index(building.deferrable_appliances_electricity_consumption, endogenous_t, 0.0)
            escalators = self._safe_index(getattr(building, "escalators_electricity_consumption", ()), endogenous_t, 0.0)
            chargers = building.electric_vehicle_chargers or ()
            if chargers:
                ev_charge_energy = sum(
                    max(self._safe_index(charger.electricity_consumption, endogenous_t, 0.0), 0.0)
                    for charger in chargers
                )
            else:
                ev_charge_energy = max(ev_energy, 0.0)
            # Only positive per-charger EV charging counts as load; V2G discharge on one charger
            # must not net out positive charging on another charger or inflate PV surplus.
            load_energy = max(cooling + heating + dhw + non_shiftable + deferrable + escalators + ev_charge_energy, 0.0)
            pv_surplus_energy = max(pv_energy - load_energy, 0.0)
        else:
            net_energy = 0.0
            import_energy = 0.0
            export_energy = 0.0
            pv_energy = 0.0
            bess_energy = 0.0
            ev_energy = 0.0
            load_energy = 0.0
            pv_surplus_energy = 0.0

        constraint_state = (
            (getattr(building, "_charging_constraints_state", {}) or {})
            if getattr(building, "_charging_constraints_enabled", False)
            else {}
        )
        outage_limited = (
            self._power_outage_at_control_step(building, control_t)
            and getattr(building, "_charging_constraints_enabled", False)
        )
        building_headroom = self._live_building_import_headroom_kw(building, control_t=control_t)
        building_export_headroom = constraint_state.get("building_export_headroom_kw")
        if (
            outage_limited
            and building_export_headroom is not None
            and isfinite(self._safe_scalar(building_export_headroom, np.nan))
        ):
            building_export_headroom = 0.0
        phase_headroom = constraint_state.get("phase_headroom_kw") or {}
        phase_export_headroom = constraint_state.get("phase_export_headroom_kw") or {}
        phase_power = constraint_state.get("phase_power_kw") or {}
        total_service_power = self._safe_scalar(constraint_state.get("total_power_kw"), np.nan)
        if not isfinite(total_service_power):
            total_service_power = 0.0
        finite_phase_import = [
            v for v in (
                self._safe_scalar(value, np.nan)
                for value in phase_headroom.values()
                if value is not None
            )
            if isfinite(v) and v < self.UNLIMITED_HEADROOM_KW
        ]
        finite_phase_export = [
            v for v in (
                self._safe_scalar(value, np.nan)
                for value in phase_export_headroom.values()
                if value is not None
            )
            if isfinite(v) and v < self.UNLIMITED_HEADROOM_KW
        ]
        all_phase_import_limited = bool(phase_headroom) and len(finite_phase_import) == len(phase_headroom)
        all_phase_export_limited = bool(phase_export_headroom) and len(finite_phase_export) == len(phase_export_headroom)
        phase_headroom_sum = (
            (0.0 if outage_limited else sum(finite_phase_import))
            if all_phase_import_limited
            else self.UNLIMITED_HEADROOM_KW
        )
        phase_export_headroom_sum = (
            (0.0 if outage_limited else sum(finite_phase_export))
            if all_phase_export_limited
            else self.UNLIMITED_HEADROOM_KW
        )
        phase_headroom_community = (
            (0.0 if outage_limited else sum(finite_phase_import))
            if all_phase_import_limited
            else np.nan
        )
        phase_export_headroom_community = (
            (0.0 if outage_limited else sum(finite_phase_export))
            if all_phase_export_limited
            else np.nan
        )
        flexible_metrics = self._building_flexible_capacity_metrics(
            building=building,
            control_t=control_t,
            endogenous_t=endogenous_t,
            step_hours=step_hours,
        ) if flexible_capacity else {}

        metrics = {
            "net_power_kw": net_energy / step_hours,
            "import_power_kw": import_energy / step_hours,
            "export_power_kw": export_energy / step_hours,
            "load_power_kw": load_energy / step_hours,
            "pv_power_kw": pv_energy / step_hours,
            "pv_surplus_power_kw": pv_surplus_energy / step_hours,
            "bess_power_kw": bess_energy / step_hours,
            "ev_charging_power_kw": ev_energy / step_hours,
            "charging_total_service_power_kw": total_service_power,
            "building_import_headroom_kw": self._safe_scalar(building_headroom, 0.0),
            "building_export_headroom_kw": self._safe_scalar(building_export_headroom, 0.0),
            "import_phase_headroom_kw": phase_headroom_sum,
            "export_phase_headroom_kw": phase_export_headroom_sum,
            **flexible_metrics,
            "_building_headroom_kw": self._safe_scalar(building_headroom, np.nan),
            "_building_export_headroom_kw": self._safe_scalar(building_export_headroom, np.nan),
            "_phase_headroom_kw": phase_headroom_community,
            "_phase_export_headroom_kw": phase_export_headroom_community,
            "_control_time_step": float(control_t),
        }
        for phase_name in self._phase_names:
            metrics[f"charging_phase_{phase_name}_power_kw"] = self._safe_scalar(
                phase_power.get(phase_name, 0.0),
                0.0,
            )
        return metrics

    def _build_temporal_building_metrics(
        self,
        *,
        building,
        endogenous_t: int,
        settled: bool = True,
    ) -> Mapping[str, float]:
        if not settled:
            return {
                "net_energy_prev_3_mean_kwh_step": 0.0,
            }
        prev_1 = max(endogenous_t, 0)
        net_prev_1 = self._safe_index(building.net_electricity_consumption, prev_1, 0.0)
        indices = list(range(max(endogenous_t - 2, 0), endogenous_t + 1))
        if len(indices) == 0:
            indices = [prev_1]

        net_prev_3_mean = self._series_mean(
            building.net_electricity_consumption,
            indices,
            fallback=net_prev_1,
        )

        return {
            "net_energy_prev_3_mean_kwh_step": net_prev_3_mean,
        }

    def _build_calendar_temporal_metrics(self, *, building, time_step: int) -> Mapping[str, float]:
        hour = self._safe_index(getattr(building.energy_simulation, "hour", []), time_step, 1.0)
        minutes = self._safe_index(getattr(building.energy_simulation, "minutes", []), time_step, 0.0)
        seconds = self._safe_index(getattr(building.energy_simulation, "seconds", []), time_step, 0.0)
        day_type = self._safe_index(getattr(building.energy_simulation, "day_type", []), time_step, 1.0)
        month = self._safe_index(getattr(building.energy_simulation, "month", []), time_step, 1.0)

        fractional_hour = float(hour) + float(minutes) / 60.0 + float(seconds) / 3600.0
        day_type_int = int(round(day_type))
        effective_day_type = 7.0 if day_type_int == 8 else float(day_type)

        def cyc(value: float, period: float) -> Tuple[float, float]:
            angle = 2.0 * np.pi * (float(value) % period) / period
            return float(np.sin(angle)), float(np.cos(angle))

        hour_sin, hour_cos = cyc(fractional_hour, 24.0)
        day_sin, day_cos = cyc(effective_day_type, 7.0)
        month_sin, month_cos = cyc(month, 12.0)

        return {
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "day_type_sin": day_sin,
            "day_type_cos": day_cos,
            "month_sin": month_sin,
            "month_cos": month_cos,
            "is_weekend": 1.0 if day_type_int in {6, 7, 8} else 0.0,
        }

    def _build_forecast_district_metrics(self, first_building_data: Mapping[str, Any]) -> Mapping[str, float]:
        forecasts: Dict[str, float] = {}
        for key, value in first_building_data.items():
            if "_predicted_" not in str(key):
                continue
            forecasts[str(key)] = self._safe_scalar(value, 0.0)
        return forecasts

    # Headroom of a quantity without a limit (no electrical service limit, or no
    # limit on that phase/direction). The tables must stay finite, so "no limit"
    # is the upper bound of the headroom observation space, never 0 kW.
    UNLIMITED_HEADROOM_KW = 1.0e6

    @staticmethod
    def _power_outage_at_control_step(building, control_t: Optional[int] = None) -> bool:
        outage_fn = getattr(building, "_power_outage_at", None)
        if callable(outage_fn):
            return bool(outage_fn(control_t))
        return bool(getattr(building, "power_outage", False))

    def _live_building_import_headroom_kw(self, building, *, control_t: int) -> float:
        """Building import headroom at step ``control_t``, using live ``available_grid_power[control_t]`` when present."""
        if not getattr(building, "_charging_constraints_enabled", False):
            return np.nan
        state = getattr(building, "_charging_constraints_state", {}) or {}
        available_grid = getattr(building, "_available_grid_power", None)
        outage = self._power_outage_at_control_step(building, control_t)
        if available_grid is not None:
            last = len(available_grid.values) - 1
            step_index = min(max(int(control_t), 0), max(last, 0))
            import_limit = self._safe_scalar(grid_availability.import_limit_kw(building, step_index), np.nan)
            if not isfinite(import_limit):
                return np.nan
            if outage:
                return 0.0
            settled_total_kw = self._safe_scalar(state.get("total_power_kw"), 0.0) if int(control_t) > 0 else 0.0
            return float(import_limit - settled_total_kw)
        headroom = self._safe_scalar(state.get("building_headroom_kw"), np.nan)
        if isfinite(headroom) and outage:
            return 0.0
        return headroom

    def _unlimited_headroom_values(self, building, *, control_t: Optional[int] = None) -> Mapping[str, float]:
        """Headroom features of ``building`` whose quantity has no limit (plus live ``available_grid_power`` headroom)."""
        state = getattr(building, "_charging_constraints_state", {}) or {}
        if not getattr(building, "_charging_constraints_enabled", False):
            state = {}
        unlimited = self.UNLIMITED_HEADROOM_KW
        resolved_control_t = int(getattr(self.env, "time_step", 0)) if control_t is None else int(control_t)
        outage = self._power_outage_at_control_step(building, resolved_control_t)
        values: Dict[str, float] = {}
        live_headroom = self._live_building_import_headroom_kw(building, control_t=resolved_control_t)
        if not isfinite(live_headroom):
            values.update(dict.fromkeys(("charging_building_headroom_kw", "building_import_headroom_kw"), unlimited))
        elif getattr(building, "_available_grid_power", None) is not None or outage:
            values["charging_building_headroom_kw"] = live_headroom
            values["building_import_headroom_kw"] = live_headroom
        export_headroom = self._safe_scalar(state.get("building_export_headroom_kw"), np.nan)
        if not isfinite(export_headroom):
            values.update(dict.fromkeys(("charging_building_export_headroom_kw", "building_export_headroom_kw"), unlimited))
        elif outage:
            values["charging_building_export_headroom_kw"] = 0.0
            values["building_export_headroom_kw"] = 0.0
        for key, direction, aggregate in (
            ("phase_headroom_kw", "", "import_phase_headroom_kw"),
            ("phase_export_headroom_kw", "_export", "export_phase_headroom_kw"),
        ):
            phases = state.get(key) or {}
            finite = {
                name for name, value in phases.items()
                if value is not None and isfinite(self._safe_scalar(value, np.nan))
            }
            for phase in self._phase_names:
                if phase not in finite:
                    values[f"charging_phase_{phase}{direction}_headroom_kw"] = unlimited
                elif outage:
                    values[f"charging_phase_{phase}{direction}_headroom_kw"] = 0.0
            if not phases or len(finite) < len(phases):
                values[aggregate] = unlimited
            elif outage:
                values[aggregate] = 0.0
        return values

    def _headroom_power_limit_for_connection(
        self,
        building,
        phase_connection: Optional[str],
        *,
        export: bool = False,
        control_t: Optional[int] = None,
    ) -> float:
        state = getattr(building, "_charging_constraints_state", {}) or {}
        phase_key = "phase_export_headroom_kw" if export else "phase_headroom_kw"
        limits: List[float] = []

        if export:
            total_headroom = self._safe_scalar(state.get("building_export_headroom_kw"), np.nan)
            if isfinite(total_headroom):
                limits.append(total_headroom)
        else:
            resolved_control_t = int(getattr(self.env, "time_step", 0)) if control_t is None else int(control_t)
            total_headroom = self._live_building_import_headroom_kw(building, control_t=resolved_control_t)
            if isfinite(total_headroom):
                limits.append(total_headroom)

        phase_headrooms = state.get(phase_key) or {}
        if isinstance(phase_headrooms, Mapping) and len(phase_headrooms) > 0:
            all_phase_names = {str(name) for name in phase_headrooms.keys()}
            finite_phase_values = {
                str(name): self._safe_scalar(value, np.nan)
                for name, value in phase_headrooms.items()
                if value is not None and isfinite(self._safe_scalar(value, np.nan))
            }
            connection = None if phase_connection is None else str(phase_connection)

            if connection in all_phase_names:
                if connection in finite_phase_values:
                    limits.append(finite_phase_values[connection])
            else:
                split_mode = str(getattr(building, "_electrical_service_default_split", "balanced")).upper()
                if split_mode in all_phase_names and connection != "all_phases":
                    if split_mode in finite_phase_values:
                        limits.append(finite_phase_values[split_mode])
                elif len(finite_phase_values) > 0:
                    limits.append(min(finite_phase_values.values()) * len(all_phase_names))

        if len(limits) == 0:
            return float("inf")
        return float(min(limits))

    def _setpoint_power_limit_from_headroom(
        self,
        headroom_limit_kw: float,
        current_signed_power_kw: float,
        *,
        export: bool = False,
    ) -> float:
        """Convert remaining headroom into the admissible absolute setpoint for one asset."""

        headroom_limit_kw = self._safe_scalar(headroom_limit_kw, np.nan)
        if not isfinite(headroom_limit_kw):
            return float("inf")

        current_signed_power_kw = self._safe_scalar(current_signed_power_kw, 0.0)
        adjusted_limit = (
            headroom_limit_kw - current_signed_power_kw
            if export
            else headroom_limit_kw + current_signed_power_kw
        )
        return max(adjusted_limit, 0.0)

    def _outage_causal_pv_charge_limit_kw(
        self,
        building,
        *,
        control_t: int,
        endogenous_t: int,
        step_hours: float,
    ) -> float:
        """Causal upper bound on local PV charging power during a grid outage (never peeks at step t)."""
        installed_pv = self._safe_scalar(getattr(getattr(building, "pv", None), "nominal_power", 0.0), 0.0)
        if installed_pv <= 0.0:
            return 0.0
        if int(control_t) <= 0:
            return max(installed_pv, 0.0)
        prev_pv = abs(self._safe_index(getattr(building, "solar_generation", ()), endogenous_t, 0.0))
        prev_base_load = (
            self._safe_index(getattr(building, "cooling_electricity_consumption", ()), endogenous_t, 0.0)
            + self._safe_index(getattr(building, "heating_electricity_consumption", ()), endogenous_t, 0.0)
            + self._safe_index(getattr(building, "dhw_electricity_consumption", ()), endogenous_t, 0.0)
            + self._safe_index(getattr(building, "non_shiftable_load_electricity_consumption", ()), endogenous_t, 0.0)
            + self._safe_index(getattr(building, "deferrable_appliances_electricity_consumption", ()), endogenous_t, 0.0)
            + self._safe_index(getattr(building, "escalators_electricity_consumption", ()), endogenous_t, 0.0)
        )
        return max(prev_pv - max(prev_base_load, 0.0), 0.0) / max(step_hours, 1.0e-6)

    def _charger_core_decision_metrics(
        self,
        *,
        building,
        charger,
        connected: bool,
        current_soc: float,
        battery_capacity: float,
        required_soc: float,
        energy_to_required_soc: float,
        required_average_power: float,
        hours_until_departure: float,
        max_charging_power: float,
        max_discharging_power: float,
        charge_conversion: float,
        discharge_conversion: float,
        step_hours: float,
        current_power_kw: float = 0.0,
        control_t: Optional[int] = None,
        endogenous_t: Optional[int] = None,
        charger_charge_eff: Optional[float] = None,
        charger_discharge_eff: Optional[float] = None,
    ) -> Mapping[str, float]:
        """Charger feasibility features. Powers are AC-side, at the charger; energies are stored EV energy.

        `charge_conversion` and `discharge_conversion` take AC energy to stored energy and back: the charger
        efficiency times the EV battery's one-way efficiency (#421).
        """
        if not connected or battery_capacity <= 0.0 or current_soc < 0.0:
            return {
                "connected_ev_soc_min_ratio": self.UNAVAILABLE_SENTINEL,
                "can_charge": 0.0,
                "can_discharge": 0.0,
                "available_charge_power_kw": 0.0,
                "available_discharge_power_kw": 0.0,
                "available_charge_action_normalized": 0.0,
                "available_discharge_action_normalized": 0.0,
                "max_deliverable_energy_until_departure_kwh": 0.0,
                "departure_energy_margin_kwh": 0.0,
                "departure_feasibility_ratio": self.UNAVAILABLE_SENTINEL,
                "min_required_action_normalized": 0.0,
            }

        resolved_control_t = int(getattr(self.env, "time_step", 0)) if control_t is None else int(control_t)
        resolved_endogenous_t = max(resolved_control_t - 1, 0) if endogenous_t is None else int(endogenous_t)
        battery = getattr(charger.connected_electric_vehicle, "battery", None)
        depth_of_discharge = self._safe_scalar(getattr(battery, "depth_of_discharge", 1.0), 1.0)
        soc_min = float(np.clip(1.0 - depth_of_discharge, 0.0, 1.0))
        energy_available = max((current_soc - soc_min) * battery_capacity, 0.0)
        energy_to_full = self._energy_to_full_kwh(
            battery,
            current_soc,
            battery_capacity,
            max((self._soc_max(battery) - current_soc) * battery_capacity, 0.0),
        )
        outage = self._power_outage_at_control_step(building, resolved_control_t)

        charge_efficiency = max(self._safe_scalar(charge_conversion, 1.0), 1.0e-6)
        discharge_efficiency = max(self._safe_scalar(discharge_conversion, 1.0), 1.0e-6)
        charge_power_by_soc = energy_to_full / max(charge_efficiency * step_hours, 1.0e-6)
        discharge_power_by_soc = energy_available * discharge_efficiency / max(step_hours, 1.0e-6)

        if charger_charge_eff is None:
            charger_charge_eff = (
                charger.get_efficiency(1.0, True)
                if hasattr(charger, "get_efficiency")
                else getattr(charger, "efficiency", 1.0)
            )
        charger_charge_eff = max(self._safe_scalar(charger_charge_eff, 1.0), 1.0e-6)
        if charger_discharge_eff is None:
            charger_discharge_eff = (
                charger.get_efficiency(1.0, False)
                if hasattr(charger, "get_efficiency")
                else getattr(charger, "efficiency", 1.0)
            )
        charger_discharge_eff = max(self._safe_scalar(charger_discharge_eff, 1.0), 1.0e-6)
        battery_charge_power_ac = float("inf")
        if battery is not None and hasattr(battery, "get_max_input_power"):
            battery_in_dc = self._safe_scalar(battery.get_max_input_power(), np.nan)
            if isfinite(battery_in_dc):
                battery_charge_power_ac = max(battery_in_dc, 0.0) / charger_charge_eff
        battery_discharge_power_ac = float("inf")
        if battery is not None and hasattr(battery, "get_max_output_power"):
            battery_out_dc = self._safe_scalar(battery.get_max_output_power(), np.nan)
            if isfinite(battery_out_dc):
                battery_discharge_power_ac = max(battery_out_dc, 0.0) * charger_discharge_eff

        current_power_kw = self._safe_scalar(current_power_kw, 0.0)
        import_limit = self._setpoint_power_limit_from_headroom(
            self._headroom_power_limit_for_connection(
                building,
                getattr(charger, "phase_connection", None),
                export=False,
                control_t=resolved_control_t,
            ),
            current_power_kw,
            export=False,
        )
        export_limit = self._setpoint_power_limit_from_headroom(
            self._headroom_power_limit_for_connection(
                building,
                getattr(charger, "phase_connection", None),
                export=True,
                control_t=resolved_control_t,
            ),
            current_power_kw,
            export=True,
        )
        charge_candidates = [max(max_charging_power, 0.0), charge_power_by_soc]
        discharge_candidates = [max(max_discharging_power, 0.0), discharge_power_by_soc]
        if isfinite(battery_charge_power_ac):
            charge_candidates.append(battery_charge_power_ac)
        if isfinite(battery_discharge_power_ac):
            discharge_candidates.append(battery_discharge_power_ac)
        if isfinite(import_limit):
            charge_candidates.append(import_limit)
        if isfinite(export_limit):
            discharge_candidates.append(export_limit)

        if outage:
            outage_pv_limit = self._outage_causal_pv_charge_limit_kw(
                building,
                control_t=resolved_control_t,
                endogenous_t=resolved_endogenous_t,
                step_hours=step_hours,
            )
            available_charge_power = max(
                min(max(max_charging_power, 0.0), charge_power_by_soc, battery_charge_power_ac, outage_pv_limit),
                0.0,
            )
            command_limit = min(max(max_charging_power, 0.0), outage_pv_limit)
            if bool(getattr(building, "outage_vehicle_to_building", False)):
                # Vehicle-to-building backup: the islanded building cannot export, so grid headroom does not apply.
                available_discharge_power = max(
                    min(max(max_discharging_power, 0.0), discharge_power_by_soc, battery_discharge_power_ac),
                    0.0,
                )
                discharge_command_limit = max(max_discharging_power, 0.0)
            else:
                available_discharge_power = 0.0
                discharge_command_limit = 0.0
        else:
            available_charge_power = max(min(charge_candidates), 0.0)
            command_limit = max(max_charging_power, 0.0)
            if isfinite(import_limit):
                command_limit = min(command_limit, max(import_limit, 0.0))
            available_discharge_power = max(min(discharge_candidates), 0.0)
            discharge_command_limit = max(max_discharging_power, 0.0)
            if isfinite(export_limit):
                discharge_command_limit = min(discharge_command_limit, max(export_limit, 0.0))

        # Battery headroom limits energy actually accepted in the last interval,
        # not the minimum viable charger command. Below the charger deadband a
        # command produces no energy at all. Permit the minimum command when the
        # electrical envelope allows it, or when an end-of-charge top-off (or
        # near-DoD bottom-off) has device-feasible power below min_power and
        # still fits within the electrical envelope (matching non_scalable
        # allocation in building_ops).
        available_charge_request = 0.0
        minimum_charge_power = max(self._safe_scalar(getattr(charger, 'min_charging_power', 0.0), 0.0), 0.0)
        device_feasible_charge_kw = max(
            min(max(max_charging_power, 0.0), charge_power_by_soc, battery_charge_power_ac),
            0.0,
        )
        if available_charge_power > 0.0:
            if command_limit + 1.0e-9 < minimum_charge_power:
                is_feasible_top_off = (
                    minimum_charge_power > 0.0
                    and max_charging_power + 1.0e-9 >= minimum_charge_power
                    and 1.0e-9 < device_feasible_charge_kw < minimum_charge_power - 1.0e-9
                    and device_feasible_charge_kw <= command_limit + 1.0e-9
                )
                if is_feasible_top_off:
                    available_charge_power = device_feasible_charge_kw
                    available_charge_request = min(minimum_charge_power, max(max_charging_power, 0.0))
                else:
                    available_charge_request = 0.0
                    available_charge_power = 0.0
            else:
                available_charge_request = min(max(available_charge_power, minimum_charge_power), command_limit)

        available_discharge_request = 0.0
        minimum_discharge_power = max(self._safe_scalar(getattr(charger, 'min_discharging_power', 0.0), 0.0), 0.0)
        device_feasible_discharge_kw = max(
            min(max(max_discharging_power, 0.0), discharge_power_by_soc, battery_discharge_power_ac),
            0.0,
        )
        if available_discharge_power > 0.0:
            if discharge_command_limit + 1.0e-9 < minimum_discharge_power:
                is_feasible_bottom_off = (
                    minimum_discharge_power > 0.0
                    and max_discharging_power + 1.0e-9 >= minimum_discharge_power
                    and 1.0e-9 < device_feasible_discharge_kw < minimum_discharge_power - 1.0e-9
                    and device_feasible_discharge_kw <= discharge_command_limit + 1.0e-9
                )
                if is_feasible_bottom_off:
                    available_discharge_power = device_feasible_discharge_kw
                    available_discharge_request = min(minimum_discharge_power, max(max_discharging_power, 0.0))
                else:
                    available_discharge_request = 0.0
                    available_discharge_power = 0.0
            else:
                available_discharge_request = min(
                    max(available_discharge_power, minimum_discharge_power),
                    discharge_command_limit,
                )

        max_deliverable = min(
            available_charge_power * max(hours_until_departure, 0.0) * charge_efficiency,
            energy_to_full,
        )
        departure_margin = max_deliverable - max(energy_to_required_soc, 0.0)
        departure_feasibility = (
            min(max(energy_to_required_soc, 0.0) / max(max_deliverable, 1.0e-6), self.DEPARTURE_FEASIBILITY_MAX)
            if energy_to_required_soc > 0.0
            else 0.0
        )
        min_required_action = (
            required_average_power / max(max_charging_power, 1.0e-6)
            if required_average_power > 0.0
            else 0.0
        )
        min_required_action = min(min_required_action, self.DEPARTURE_FEASIBILITY_MAX)
        if hours_until_departure < 0.0:
            max_deliverable = departure_margin = min_required_action = 0.0
            departure_feasibility = -1.0

        return {
            "connected_ev_soc_min_ratio": soc_min,
            "can_charge": 1.0 if available_charge_request > 1.0e-9 else 0.0,
            "can_discharge": 1.0 if available_discharge_request > 1.0e-9 else 0.0,
            "available_charge_power_kw": available_charge_power,
            "available_discharge_power_kw": available_discharge_power,
            "available_charge_action_normalized": available_charge_request / max(max_charging_power, 1.0e-6),
            "available_discharge_action_normalized": available_discharge_request / max(max_discharging_power, 1.0e-6),
            "max_deliverable_energy_until_departure_kwh": max_deliverable,
            "departure_energy_margin_kwh": departure_margin,
            "departure_feasibility_ratio": departure_feasibility,
            "min_required_action_normalized": min_required_action,
        }

    def _storage_core_decision_metrics(
        self,
        *,
        building,
        storage,
        soc: float,
        capacity: float,
        nominal_power: float,
        soc_min: float,
        energy_to_full: float,
        energy_available: float,
        max_charge_power: float,
        max_discharge_power: float,
        one_way_efficiency: float,
        step_hours: float,
        include_headroom: bool = True,
        current_power_kw: float = 0.0,
        soc_max: float = 1.0,
        control_t: Optional[int] = None,
        endogenous_t: Optional[int] = None,
    ) -> Mapping[str, float]:
        # Each conversion keeps the one-way efficiency, the square root of the round-trip efficiency, read from
        # the battery's curve at the power it applies (#421).
        resolved_control_t = int(getattr(self.env, "time_step", 0)) if control_t is None else int(control_t)
        resolved_endogenous_t = max(resolved_control_t - 1, 0) if endogenous_t is None else int(endogenous_t)
        one_way_efficiency = max(self._safe_scalar(one_way_efficiency, 1.0), 1.0e-6)
        charge_efficiency = self._storage_limit_one_way_efficiency(
            storage, max_charge_power, energy_to_full, step_hours, charging=True, fallback=one_way_efficiency,
        )
        discharge_efficiency = self._storage_limit_one_way_efficiency(
            storage, max_discharge_power, energy_available, step_hours, charging=False, fallback=one_way_efficiency,
        )
        charge_power_by_soc = energy_to_full / max(charge_efficiency * step_hours, 1.0e-6)
        discharge_power_by_soc = energy_available * discharge_efficiency / max(step_hours, 1.0e-6)

        charge_candidates = [max(max_charge_power, 0.0), charge_power_by_soc]
        discharge_candidates = [max(max_discharge_power, 0.0), discharge_power_by_soc]
        if include_headroom:
            connection = getattr(building, "electrical_storage_phase_connection", None)
            current_power_kw = self._safe_scalar(current_power_kw, 0.0)
            import_limit = self._setpoint_power_limit_from_headroom(
                self._headroom_power_limit_for_connection(
                    building,
                    connection,
                    export=False,
                    control_t=resolved_control_t,
                ),
                current_power_kw,
                export=False,
            )
            export_limit = self._setpoint_power_limit_from_headroom(
                self._headroom_power_limit_for_connection(
                    building,
                    connection,
                    export=True,
                    control_t=resolved_control_t,
                ),
                current_power_kw,
                export=True,
            )
            if isfinite(import_limit):
                charge_candidates.append(import_limit)
            if isfinite(export_limit):
                discharge_candidates.append(export_limit)

        outage = self._power_outage_at_control_step(building, resolved_control_t)
        if outage:
            outage_pv_limit = self._outage_causal_pv_charge_limit_kw(
                building,
                control_t=resolved_control_t,
                endogenous_t=resolved_endogenous_t,
                step_hours=step_hours,
            )
            available_charge_power = max(min(max(max_charge_power, 0.0), charge_power_by_soc, outage_pv_limit), 0.0)
            # The battery can discharge into the islanded building, where grid export headroom does not apply.
            available_discharge_power = max(min(max(max_discharge_power, 0.0), discharge_power_by_soc), 0.0)
        else:
            available_charge_power = max(min(charge_candidates), 0.0)
            available_discharge_power = max(min(discharge_candidates), 0.0)
        usable_denominator = max(soc_max - soc_min, 1.0e-6)

        return {
            "can_charge": 1.0 if available_charge_power > 1.0e-9 else 0.0,
            "can_discharge": 1.0 if available_discharge_power > 1.0e-9 else 0.0,
            "available_charge_power_kw": available_charge_power,
            "available_discharge_power_kw": available_discharge_power,
            "available_charge_action_normalized": available_charge_power / max(nominal_power, 1.0e-6),
            "available_discharge_action_normalized": available_discharge_power / max(nominal_power, 1.0e-6),
            "charge_headroom_ratio": energy_to_full / max(capacity, 1.0e-6),
            "discharge_available_ratio": energy_available / max(capacity, 1.0e-6),
            "usable_soc_ratio": float(np.clip((soc - soc_min) / usable_denominator, 0.0, 1.0)),
        }

    def _building_flexible_capacity_metrics(
        self,
        *,
        building,
        control_t: int,
        endogenous_t: int,
        step_hours: float,
    ) -> Mapping[str, float]:
        charge_power = 0.0
        discharge_power = 0.0
        energy_to_full = 0.0
        energy_available = 0.0
        outage = self._power_outage_at_control_step(building, control_t)
        outage_pv_limit = (
            self._outage_causal_pv_charge_limit_kw(
                building,
                control_t=control_t,
                endogenous_t=endogenous_t,
                step_hours=step_hours,
            )
            if outage else float("inf")
        )

        storage = getattr(building, "electrical_storage", None)
        if storage is not None:
            capacity = self._safe_scalar(getattr(storage, "capacity", 0.0), 0.0)
            nominal_power = self._safe_scalar(getattr(storage, "nominal_power", 0.0), 0.0)
            soc = self._current_storage_soc(storage, endogenous_t)
            depth_of_discharge = self._safe_scalar(getattr(storage, "depth_of_discharge", 1.0), 1.0)
            soc_min = max(1.0 - depth_of_discharge, 0.0)
            soc_max = self._soc_max(storage)
            current_energy = soc * max(capacity, 0.0)
            storage_energy_to_full = self._energy_to_full_kwh(
                storage, soc, max(capacity, 0.0), max(soc_max * capacity - current_energy, 0.0)
            )
            storage_energy_available = max((soc - soc_min) * max(capacity, 0.0), 0.0)
            max_charge_power = (
                self._safe_scalar(storage.get_max_input_power(), nominal_power)
                if hasattr(storage, "get_max_input_power")
                else nominal_power
            )
            max_discharge_power = (
                self._safe_scalar(storage.get_max_output_power(), nominal_power)
                if hasattr(storage, "get_max_output_power")
                else nominal_power
            )
            storage_metrics = self._storage_core_decision_metrics(
                building=building,
                storage=storage,
                soc=soc,
                capacity=capacity,
                nominal_power=nominal_power,
                soc_min=soc_min,
                energy_to_full=storage_energy_to_full,
                energy_available=storage_energy_available,
                max_charge_power=max_charge_power,
                max_discharge_power=max_discharge_power,
                one_way_efficiency=self._safe_scalar(
                    getattr(storage, "one_way_efficiency", None),
                    self._safe_scalar(getattr(storage, "efficiency", 1.0), 1.0) ** 0.5,
                ),
                step_hours=step_hours,
                include_headroom=False,
                soc_max=soc_max,
                control_t=control_t,
                endogenous_t=endogenous_t,
            )
            charge_power += self._safe_scalar(storage_metrics.get("available_charge_power_kw", 0.0), 0.0)
            discharge_power += self._safe_scalar(storage_metrics.get("available_discharge_power_kw", 0.0), 0.0)
            energy_to_full += storage_energy_to_full
            energy_available += storage_energy_available

        v2b_enabled = bool(getattr(building, "outage_vehicle_to_building", False))
        for charger in building.electric_vehicle_chargers or []:
            sim = getattr(charger, "charger_simulation", None)
            state = self._safe_index(getattr(sim, "electric_vehicle_charger_state", []), control_t, np.nan)
            if state != 1 or charger.connected_electric_vehicle is None:
                continue

            ev = charger.connected_electric_vehicle
            battery = getattr(ev, "battery", None)
            capacity = self._safe_scalar(getattr(battery, "capacity", 0.0), 0.0)
            soc = self._current_storage_soc(battery, endogenous_t, fallback=-1.0)
            if capacity <= 0.0 or soc < 0.0:
                continue

            depth_of_discharge = self._safe_scalar(getattr(battery, "depth_of_discharge", 1.0), 1.0)
            soc_min = max(1.0 - depth_of_discharge, 0.0)
            ev_energy_to_full = self._energy_to_full_kwh(
                battery, soc, capacity, max((self._soc_max(battery) - soc) * capacity, 0.0)
            )
            ev_energy_available = max((soc - soc_min) * capacity, 0.0)
            max_charge_power = max(self._safe_scalar(getattr(charger, "max_charging_power", 0.0), 0.0), 0.0)
            max_discharge_power = max(self._safe_scalar(getattr(charger, "max_discharging_power", 0.0), 0.0), 0.0)
            min_charge_power = max(self._safe_scalar(getattr(charger, "min_charging_power", 0.0), 0.0), 0.0)
            min_discharge_power = max(self._safe_scalar(getattr(charger, "min_discharging_power", 0.0), 0.0), 0.0)
            charger_charge_eff = self._safe_scalar(
                charger.get_efficiency(1.0, True) if hasattr(charger, "get_efficiency") else getattr(charger, "efficiency", 1.0),
                1.0,
            )
            charger_discharge_eff = self._safe_scalar(
                charger.get_efficiency(1.0, False) if hasattr(charger, "get_efficiency") else getattr(charger, "efficiency", 1.0),
                1.0,
            )
            charge_conversion = max(
                charger_charge_eff * self._battery_one_way_efficiency(
                    battery, max_charge_power * charger_charge_eff, charging=True
                ),
                1.0e-6,
            )
            discharge_conversion = max(
                charger_discharge_eff * self._battery_one_way_efficiency(
                    battery, max_discharge_power / max(charger_discharge_eff, 1.0e-6), charging=False
                ),
                1.0e-6,
            )
            battery_charge_power_ac = float("inf")
            if battery is not None and hasattr(battery, "get_max_input_power"):
                battery_in_dc = self._safe_scalar(battery.get_max_input_power(), np.nan)
                if isfinite(battery_in_dc):
                    battery_charge_power_ac = max(battery_in_dc, 0.0) / max(charger_charge_eff, 1.0e-6)
            battery_discharge_power_ac = float("inf")
            if battery is not None and hasattr(battery, "get_max_output_power"):
                battery_out_dc = self._safe_scalar(battery.get_max_output_power(), np.nan)
                if isfinite(battery_out_dc):
                    battery_discharge_power_ac = max(battery_out_dc, 0.0) * max(charger_discharge_eff, 1.0e-6)

            ev_charge_limit = min(max_charge_power, outage_pv_limit) if outage else max_charge_power
            device_feasible_ev_charge_kw = max(
                min(
                    max_charge_power,
                    battery_charge_power_ac,
                    ev_energy_to_full / max(charge_conversion * step_hours, 1.0e-6),
                ),
                0.0,
            )
            ev_charge_kw = min(ev_charge_limit, device_feasible_ev_charge_kw)
            if ev_charge_limit + 1.0e-9 < min_charge_power:
                is_feasible_top_off = (
                    min_charge_power > 0.0
                    and max_charge_power + 1.0e-9 >= min_charge_power
                    and 1.0e-9 < device_feasible_ev_charge_kw < min_charge_power - 1.0e-9
                    and device_feasible_ev_charge_kw <= ev_charge_limit + 1.0e-9
                )
                if not is_feasible_top_off:
                    ev_charge_kw = 0.0

            if outage and not v2b_enabled:
                ev_discharge_kw = 0.0
            else:
                ev_discharge_kw = min(
                    max_discharge_power,
                    battery_discharge_power_ac,
                    ev_energy_available * discharge_conversion / max(step_hours, 1.0e-6),
                )
                if max_discharge_power + 1.0e-9 < min_discharge_power:
                    ev_discharge_kw = 0.0

            charge_power += max(ev_charge_kw, 0.0)
            discharge_power += max(ev_discharge_kw, 0.0)
            energy_to_full += ev_energy_to_full
            energy_available += ev_energy_available

        return {
            "flexible_charge_power_capacity_kw": charge_power,
            "flexible_discharge_power_capacity_kw": discharge_power,
            "flexible_energy_to_full_kwh": energy_to_full,
            "flexible_energy_available_kwh": energy_available,
        }

    def _deferrable_core_decision_metrics(
        self,
        appliance,
        observations: Mapping[str, float],
        *,
        control_t: Optional[int] = None,
    ) -> Mapping[str, float]:
        step_hours = self._step_hours()
        local_step = int(control_t) if control_t is not None else None
        global_for_fn = getattr(appliance, "_global_time_step_for", None)
        current_global_fn = getattr(appliance, "_current_global_time_step", None)
        try:
            if local_step is not None and callable(global_for_fn):
                current_step = int(global_for_fn(local_step))
            elif callable(current_global_fn):
                current_step = int(current_global_fn())
            else:
                current_step = int(local_step if local_step is not None else getattr(appliance, "time_step", self.env.time_step))
        except Exception:
            current_step = int(local_step if local_step is not None else getattr(self.env, "time_step", 0))

        earliest = self._safe_scalar(observations.get("earliest_start_time_step", -1.0), -1.0)
        latest = self._safe_scalar(observations.get("latest_start_time_step", -1.0), -1.0)
        pending = self._safe_scalar(observations.get("pending", 0.0), 0.0) > 0.0

        try:
            start_energy = self._safe_scalar(appliance.preview_start_energy_kwh(1.0), 0.0)
        except Exception:
            start_energy = 0.0

        hours_until_earliest = max(earliest - current_step, 0.0) * step_hours if pending and earliest >= 0.0 else self.UNAVAILABLE_SENTINEL
        start_window_width = max(latest - earliest, 0.0) * step_hours if pending and earliest >= 0.0 and latest >= 0.0 else 0.0
        must_start_now = 1.0 if pending and latest >= 0.0 and latest <= float(current_step) else 0.0

        return {
            "hours_until_earliest_start": hours_until_earliest,
            "start_window_width_hours": start_window_width,
            "start_power_kw": start_energy / step_hours,
            "must_start_now": must_start_now,
        }

    _CHARGER_CLIP_REASONS = (
        "availability",
        "power_limit",
        "soc_limit",
        "building_headroom",
        "phase_headroom",
        "export_headroom",
        "outage",
    )
    _STORAGE_CLIP_REASONS = (
        "power_limit",
        "soc_limit",
        "building_headroom",
        "phase_headroom",
        "export_headroom",
        "outage",
    )
    _DEFERRABLE_CLIP_REASONS = (
        "building_headroom",
        "phase_headroom",
        "outage",
        "deferrable_window",
    )

    def _feedback_reason_metrics(self, owner, index: int, reasons: Sequence[str] = _CHARGER_CLIP_REASONS) -> Mapping[str, float]:
        metrics = {}
        for reason in reasons:
            key = f"clip_reason_{reason}"
            values = getattr(owner, f"action_feedback_{key}", [])
            metrics[key] = self._safe_index(values, index, 0.0)
        return metrics

    def _feedback_window_indices(self, index: int, window_seconds: float = 15 * 60) -> List[int]:
        step_seconds = max(float(getattr(self.env, "seconds_per_time_step", 3600.0) or 3600.0), 1.0)
        steps = max(int(np.ceil(float(window_seconds) / step_seconds)), 1)
        end = max(int(index), 0)
        start = max(end - steps + 1, 0)
        return list(range(start, end + 1))

    def _action_feedback_last_nonzero_index(
        self,
        values: Sequence[float],
        index: int,
        cache_key: Any,
    ) -> Tuple[int, int]:
        try:
            length = len(values)
        except Exception:
            length = 0
        if length <= 0:
            return -1, -1

        target = min(max(int(index), 0), length - 1)
        cache_key = id(values) if cache_key is None else cache_key
        cached = self._action_feedback_series_cache.get(cache_key)
        if cached is None or int(cached.get("target", -1)) > target:
            last_nonzero = -1
            for previous in range(target, -1, -1):
                if abs(self._safe_index(values, previous, 0.0)) > 1.0e-9:
                    last_nonzero = previous
                    break
            self._action_feedback_series_cache[cache_key] = {
                "target": target,
                "last_nonzero": last_nonzero,
            }
            return last_nonzero, target

        current_target = int(cached.get("target", -1))
        last_nonzero = int(cached.get("last_nonzero", -1))
        while current_target < target:
            current_target += 1
            if abs(self._safe_index(values, current_target, 0.0)) > 1.0e-9:
                last_nonzero = current_target

        cached["target"] = target
        cached["last_nonzero"] = last_nonzero
        return last_nonzero, target

    def _action_feedback_applied_window_metrics(
        self,
        values: Sequence[float],
        index: int,
        step_hours: float,
        *,
        window_seconds: float = 15 * 60,
        cache_key: Any = None,
    ) -> Tuple[float, float, float]:
        try:
            length = len(values)
        except Exception:
            length = 0
        if length <= 0:
            return 0.0, 0.0, -1.0

        target = min(max(int(index), 0), length - 1)
        step_seconds = max(float(getattr(self.env, "seconds_per_time_step", 3600.0) or 3600.0), 1.0)
        steps = max(int(np.ceil(float(window_seconds) / step_seconds)), 1)
        start = max(target - steps + 1, 0)
        stop = target + 1
        window_values = np.asarray(values[start:stop], dtype="float64")
        window_energy = float(np.nan_to_num(window_values, nan=0.0, posinf=0.0, neginf=0.0).sum())
        window_count = max(stop - start, 1)
        mean_power = window_energy / max(float(window_count) * step_hours, 1.0e-12)
        last_nonzero, _ = self._action_feedback_last_nonzero_index(values, target, cache_key)
        time_since = float((target - last_nonzero) * step_hours) if last_nonzero >= 0 else -1.0
        return window_energy, mean_power, time_since

    def _charger_action_feedback_metrics(
        self,
        charger,
        index: int,
        step_hours: float,
        *,
        settled: bool = True,
    ) -> Mapping[str, float]:
        if not settled:
            metrics = {
                "last_requested_action_normalized": 0.0,
                "last_limited_action_normalized": 0.0,
                "last_requested_power_kw": 0.0,
                "last_limited_power_kw": 0.0,
                "last_projection_error_kw": 0.0,
                "applied_energy_prev_15m_kwh": 0.0,
                "applied_power_mean_prev_15m_kw": 0.0,
                "time_since_last_nonzero_action_hours": -1.0,
            }
            for reason in self._CHARGER_CLIP_REASONS:
                metrics[f"clip_reason_{reason}"] = 0.0
            return metrics
        applied_values = getattr(charger, "electricity_consumption", [])
        requested_action = self._safe_index(getattr(charger, "action_feedback_requested_action_normalized", []), index, 0.0)
        limited_action = self._safe_index(getattr(charger, "action_feedback_limited_action_normalized", []), index, 0.0)
        requested_power = self._safe_index(getattr(charger, "action_feedback_requested_power_kw", []), index, 0.0)
        limited_power = self._safe_index(getattr(charger, "action_feedback_limited_power_kw", []), index, 0.0)
        applied_energy = self._safe_index(applied_values, index, 0.0)
        applied_power = applied_energy / step_hours
        window_energy, window_power_mean, time_since_nonzero = self._action_feedback_applied_window_metrics(
            applied_values,
            index,
            step_hours,
            cache_key=(id(charger), "charger_applied_energy"),
        )

        return {
            "last_requested_action_normalized": requested_action,
            "last_limited_action_normalized": limited_action,
            "last_requested_power_kw": requested_power,
            "last_limited_power_kw": limited_power,
            "last_projection_error_kw": requested_power - applied_power,
            "applied_energy_prev_15m_kwh": window_energy,
            "applied_power_mean_prev_15m_kw": window_power_mean,
            "time_since_last_nonzero_action_hours": time_since_nonzero,
            **self._feedback_reason_metrics(charger, index),
        }

    def _storage_action_feedback_metrics(
        self,
        building,
        index: int,
        step_hours: float,
        *,
        settled: bool = True,
    ) -> Mapping[str, float]:
        if not settled:
            metrics = {
                "last_requested_action_normalized": 0.0,
                "last_limited_action_normalized": 0.0,
                "last_requested_power_kw": 0.0,
                "last_limited_power_kw": 0.0,
                "last_applied_power_kw": 0.0,
                "last_projection_error_kw": 0.0,
                "applied_energy_prev_15m_kwh": 0.0,
                "applied_power_mean_prev_15m_kw": 0.0,
                "time_since_last_nonzero_action_hours": -1.0,
            }
            for reason in self._STORAGE_CLIP_REASONS:
                metrics[f"clip_reason_{reason}"] = 0.0
            return metrics
        applied_values = getattr(building, "electrical_storage_electricity_consumption", [])
        requested_action = self._safe_index(getattr(building, "action_feedback_electrical_storage_requested_action_normalized", []), index, 0.0)
        limited_action = self._safe_index(getattr(building, "action_feedback_electrical_storage_limited_action_normalized", []), index, 0.0)
        requested_power = self._safe_index(getattr(building, "action_feedback_electrical_storage_requested_power_kw", []), index, 0.0)
        limited_power = self._safe_index(getattr(building, "action_feedback_electrical_storage_limited_power_kw", []), index, 0.0)
        applied_energy = self._safe_index(applied_values, index, 0.0)
        applied_power = applied_energy / step_hours
        window_energy, window_power_mean, time_since_nonzero = self._action_feedback_applied_window_metrics(
            applied_values,
            index,
            step_hours,
            cache_key=(id(building), "storage_applied_energy"),
        )

        metrics = {
            "last_requested_action_normalized": requested_action,
            "last_limited_action_normalized": limited_action,
            "last_requested_power_kw": requested_power,
            "last_limited_power_kw": limited_power,
            "last_applied_power_kw": applied_power,
            "last_projection_error_kw": requested_power - applied_power,
            "applied_energy_prev_15m_kwh": window_energy,
            "applied_power_mean_prev_15m_kw": window_power_mean,
            "time_since_last_nonzero_action_hours": time_since_nonzero,
        }
        for reason in self._STORAGE_CLIP_REASONS:
            key = f"clip_reason_{reason}"
            metrics[key] = self._safe_index(
                getattr(building, f"action_feedback_electrical_storage_{key}", []),
                index,
                0.0,
            )
        return metrics

    def _deferrable_action_feedback_metrics(
        self,
        appliance,
        index: int,
        *,
        settled: bool = True,
    ) -> Mapping[str, float]:
        if not settled:
            metrics = {
                "last_start_requested": 0.0,
                "last_start_applied": 0.0,
                "start_blocked": 0.0,
            }
            for reason in self._DEFERRABLE_CLIP_REASONS:
                metrics[f"clip_reason_{reason}"] = 0.0
            return metrics
        return {
            "last_start_requested": self._safe_index(
                getattr(appliance, "action_feedback_last_start_requested", []),
                index,
                0.0,
            ),
            "last_start_applied": self._safe_index(
                getattr(appliance, "action_feedback_last_start_applied", []),
                index,
                0.0,
            ),
            "start_blocked": self._safe_index(
                getattr(appliance, "action_feedback_start_blocked", []),
                index,
                0.0,
            ),
            **self._feedback_reason_metrics(appliance, index, self._DEFERRABLE_CLIP_REASONS),
        }

    def _dataset_energy_to_control_step_for_building(self, building, energy_kwh: float) -> float:
        ratio = getattr(building, "time_step_ratio", None)
        ratio = 1.0 if ratio in (None, 0) else float(ratio)
        return self._safe_scalar(energy_kwh, 0.0) * ratio

    def _forecast_point_index(self, time_step: int, horizon_seconds: float, length: int) -> int:
        if length <= 0:
            return -1

        step_seconds = max(float(getattr(self.env, "seconds_per_time_step", 3600.0) or 3600.0), 1.0)
        steps_ahead = max(int(np.ceil(float(horizon_seconds) / step_seconds)), 1)
        return self._forecast_point_index_from_steps(time_step, steps_ahead, length)

    @staticmethod
    def _forecast_point_index_from_steps(time_step: int, steps_ahead: int, length: int) -> int:
        if length <= 0:
            return -1

        return min(max(int(time_step) + int(steps_ahead), 0), length - 1)

    def _derived_forecast_point_index_from_steps(
        self,
        time_step: int,
        steps_ahead: int,
        length: int,
    ) -> int:
        """Resolve a load/PV forecast source without accidental future or step-t leakage."""

        if length <= 0:
            return -1

        config = self._derived_forecast_config()
        if config["method"] == "actual_future":
            return self._forecast_point_index_from_steps(time_step, steps_ahead, length)

        max_causal = min(int(time_step) - 1, length - 1)
        if max_causal < 0:
            # At t = 0 no prior interval has settled, so derived load/PV forecasts emit 0.0.
            return -1

        step_seconds = max(
            float(getattr(self.env, "seconds_per_time_step", 3600.0) or 3600.0),
            1.0,
        )
        period_steps = max(1, int(round(config["period_seconds"] / step_seconds)))
        raw_target = int(time_step) + int(steps_ahead)
        diff = raw_target - max_causal
        if diff > 0:
            periods_back = (diff + period_steps - 1) // period_steps
            source = raw_target - periods_back * period_steps
        else:
            source = raw_target
        if source < 0:
            return max_causal

        return source

    def _derived_price_forecast_value(
        self,
        pricing,
        time_step: int,
        steps_ahead: int,
    ) -> float:
        """Return a price forecast without reading unpublished future truth.

        Publication-aware datasets expose three declared forecast horizons.
        A requested intermediate horizon is aligned to the shortest available
        horizon that can target the same delivery step, issued far enough in
        the past that its array index is no later than the current step.  This
        makes 15-minute and 3-hour entity features causal even though the base
        CityLearn pricing contract stores only three forecast columns.
        """

        actual = getattr(pricing, "electricity_pricing", [])
        length = len(actual)
        target = self._forecast_point_index_from_steps(
            time_step,
            steps_ahead,
            length,
        )
        if target < 0:
            return 0.0

        config = self._derived_forecast_config()
        price_source = config["price_source"]
        if price_source == "known_future_market_input":
            return self._safe_index(actual, target, 0.0)

        current = min(max(int(time_step), 0), length - 1)
        if price_source == "publication_aware_day_ahead_market_input":
            forecast_series = (
                getattr(pricing, "electricity_pricing_predicted_1", []),
                getattr(pricing, "electricity_pricing_predicted_2", []),
                getattr(pricing, "electricity_pricing_predicted_3", []),
            )
            for declared_horizon, values in zip(
                config["price_horizon_steps"],
                forecast_series,
            ):
                if declared_horizon < int(steps_ahead):
                    continue

                issue_step = current - (declared_horizon - int(steps_ahead))
                if issue_step >= 0 and len(values) == length:
                    return self._safe_index(values, issue_step, 0.0)

        period_steps = max(
            1,
            int(round(
                config["period_seconds"]
                / max(float(getattr(self.env, "seconds_per_time_step", 3600.0) or 3600.0), 1.0)
            )),
        )
        source = target - period_steps
        if source < 0 or source > current:
            source = current
        return self._safe_index(actual, source, 0.0)

    def _building_forecast_components_at_step(
        self,
        building,
        step: int,
        *,
        include_deferrable: bool = True,
        _sources: Optional[Dict] = None,
    ) -> Tuple[float, float, float]:
        # References live only for this forecast request, never across observation phases.
        sources = {} if _sources is None else _sources

        def series(owner, name):
            key = (id(owner), name)
            if key not in sources:
                sources[key] = getattr(owner, name, [])
            return sources[key]

        step_hours = self._step_hours()
        temperature = self._safe_index(series(building.weather, "outdoor_dry_bulb_temperature"), step, 0.0)
        energy_simulation = building.energy_simulation

        non_shiftable = self._dataset_energy_to_control_step_for_building(
            building,
            self._safe_index(series(energy_simulation, "non_shiftable_load"), step, 0.0),
        )
        cooling_demand = self._dataset_energy_to_control_step_for_building(
            building,
            self._safe_index(series(energy_simulation, "cooling_demand"), step, 0.0),
        )
        heating_demand = self._dataset_energy_to_control_step_for_building(
            building,
            self._safe_index(series(energy_simulation, "heating_demand"), step, 0.0),
        )
        dhw_demand = self._dataset_energy_to_control_step_for_building(
            building,
            self._safe_index(series(energy_simulation, "dhw_demand"), step, 0.0),
        )

        cooling = self._safe_scalar(building.cooling_device.get_input_power(cooling_demand, temperature, heating=False), 0.0)
        if building.heating_device.__class__.__name__ == "HeatPump":
            heating = self._safe_scalar(building.heating_device.get_input_power(heating_demand, temperature, heating=True), 0.0)
        else:
            heating = self._safe_scalar(building.heating_device.get_input_power(heating_demand), 0.0)
        if building.dhw_device.__class__.__name__ == "HeatPump":
            dhw = self._safe_scalar(building.dhw_device.get_input_power(dhw_demand, temperature, heating=True), 0.0)
        else:
            dhw = self._safe_scalar(building.dhw_device.get_input_power(dhw_demand), 0.0)
        deferrable = 0.0
        if include_deferrable:
            deferrable = self._scheduled_deferrable_energy(building, step)
        load_energy = max(non_shiftable + cooling + heating + dhw + deferrable, 0.0)
        try:
            solar_generation = building._pv_generation_to_control_step([
                self._safe_index(series(energy_simulation, "solar_generation"), step, 0.0)
            ])
            pv_energy = abs(self._safe_index(solar_generation, 0, 0.0))
        except Exception:
            pv_energy = abs(self._safe_index(getattr(building, "solar_generation", []), step, 0.0))

        load_kw = load_energy / step_hours
        pv_kw = pv_energy / step_hours
        net_kw = load_kw - pv_kw
        return load_kw, pv_kw, net_kw

    def _scheduled_deferrable_energy(self, building, step: int) -> float:
        """Scheduled deferrable-appliance consumption at `step`; it depends on the actions, so it is read per step."""

        return sum(
            self._safe_index(getattr(appliance, "electricity_consumption", []), step, 0.0)
            for appliance in building.deferrable_appliances or []
        )

    def _forecast_dataset(self, building, step_hours: float):
        """Dataset part of the forecasts of `building` over the episode (#494), or None to compute it per step.

        The arrays are computed again whenever their key changes (see :py:mod:`citylearn.internal.forecast_dataset`),
        and the cache is emptied on reset, on invalidation and so on every topology change.
        """

        found = forecast_dataset.dataset_key(building, step_hours)
        if found is None:
            return None

        key, references = found
        entry = self._forecast_dataset_cache.get(id(building))
        if entry is None or entry[0] != key:
            entry = (key, references, forecast_dataset.dataset_arrays(building, step_hours))
            self._forecast_dataset_cache[id(building)] = entry

        return entry[2]

    def _forecast_components(self, building, step: int, dataset, step_hours: float, sources: Dict) -> Tuple[float, float, float]:
        """Load, PV and net power forecast at `step`; the same values as :py:meth:`_building_forecast_components_at_step`."""

        if dataset is None:
            return self._building_forecast_components_at_step(building, step, include_deferrable=True, _sources=sources)

        base_load, pv = dataset
        load_kw = max(base_load.item(step) + self._scheduled_deferrable_energy(building, step), 0.0)/step_hours
        pv_kw = pv.item(step)
        return load_kw, pv_kw, load_kw - pv_kw

    def _build_derived_forecast_building_metrics(self, *, building, time_step: int) -> Mapping[str, float]:
        metrics: Dict[str, float] = {}
        length = len(getattr(building.energy_simulation, "non_shiftable_load", []))
        sources, components = {}, {}
        step_hours = self._step_hours()
        dataset = self._forecast_dataset(building, step_hours) if length > 0 else None

        for label, steps_ahead in self._forecast_step_offsets:
            point_index = self._derived_forecast_point_index_from_steps(
                time_step,
                steps_ahead,
                length,
            )
            if point_index not in components:
                components[point_index] = (
                    self._forecast_components(building, point_index, dataset, step_hours, sources)
                    if point_index >= 0 else (0.0, 0.0, 0.0)
                )
            load_kw, pv_kw, net_kw = components[point_index]
            metrics[f"forecast_load_next_{label}_kw"] = load_kw
            metrics[f"forecast_pv_next_{label}_kw"] = pv_kw
            metrics[f"forecast_net_next_{label}_kw"] = net_kw

        return metrics

    def _build_derived_forecast_district_metrics(
        self,
        *,
        time_step: int,
        community_values: Optional[Mapping[str, Mapping[str, float]]] = None,
    ) -> Mapping[str, float]:
        metrics: Dict[str, float] = {}
        if len(self.env.buildings) == 0:
            return metrics
        first = self.env.buildings[0]
        step_hours = self._step_hours()
        datasets = (
            [
                self._forecast_dataset(building, step_hours)
                if len(getattr(building.energy_simulation, "non_shiftable_load", [])) > 0 else None
                for building in self.env.buildings
            ]
            if community_values is None else None
        )

        for label, steps_ahead in self._forecast_step_offsets:
            metrics[f"forecast_price_next_{label}"] = self._derived_price_forecast_value(
                first.pricing,
                time_step,
                steps_ahead,
            )
            if community_values is None:
                label_values = {signal: 0.0 for signal in self.DERIVED_FORECAST_DISTRICT_SIGNALS}
                for building, dataset in zip(self.env.buildings, datasets):
                    length = len(getattr(building.energy_simulation, "non_shiftable_load", []))
                    point_index = self._derived_forecast_point_index_from_steps(
                        time_step,
                        steps_ahead,
                        length,
                    )
                    if point_index < 0:
                        continue
                    load_kw, pv_kw, net_kw = self._forecast_components(
                        building, point_index, dataset, step_hours, {},
                    )
                    label_values["load"] += load_kw
                    label_values["pv"] += pv_kw
                    label_values["net"] += net_kw
            else:
                label_values = community_values.get(label, {})

            for signal in self.DERIVED_FORECAST_DISTRICT_SIGNALS:
                value = self._safe_scalar(label_values.get(signal, 0.0), 0.0)
                metrics[f"forecast_community_{signal}_next_{label}_kw"] = float(value)

        return metrics

    def _build_community_district_metrics(
        self,
        building_electrical_metrics: Sequence[Mapping[str, float]],
    ) -> Mapping[str, float]:
        net_power = sum(self._safe_scalar(m.get("net_power_kw", 0.0), 0.0) for m in building_electrical_metrics)
        # Feeder-level net import and export (local sharing offsets within the community).
        import_power = max(net_power, 0.0)
        export_power = max(-net_power, 0.0)
        pv_power = sum(self._safe_scalar(m.get("pv_power_kw", 0.0), 0.0) for m in building_electrical_metrics)
        bess_power = sum(self._safe_scalar(m.get("bess_power_kw", 0.0), 0.0) for m in building_electrical_metrics)
        ev_power = sum(self._safe_scalar(m.get("ev_charging_power_kw", 0.0), 0.0) for m in building_electrical_metrics)
        flexible_charge_power = sum(self._safe_scalar(m.get("flexible_charge_power_capacity_kw", 0.0), 0.0) for m in building_electrical_metrics)
        flexible_discharge_power = sum(self._safe_scalar(m.get("flexible_discharge_power_capacity_kw", 0.0), 0.0) for m in building_electrical_metrics)
        flexible_energy_to_full = sum(self._safe_scalar(m.get("flexible_energy_to_full_kwh", 0.0), 0.0) for m in building_electrical_metrics)
        flexible_energy_available = sum(self._safe_scalar(m.get("flexible_energy_available_kwh", 0.0), 0.0) for m in building_electrical_metrics)

        def _aggregate_headroom(metric_key: str) -> float:
            if not building_electrical_metrics:
                return self.UNLIMITED_HEADROOM_KW
            values = [self._safe_scalar(m.get(metric_key), np.nan) for m in building_electrical_metrics]
            if any(not np.isfinite(v) or v >= self.UNLIMITED_HEADROOM_KW for v in values):
                return self.UNLIMITED_HEADROOM_KW
            return float(sum(values))

        community_building_headroom = _aggregate_headroom("_building_headroom_kw")
        community_building_export_headroom = _aggregate_headroom("_building_export_headroom_kw")
        community_phase_headroom = _aggregate_headroom("_phase_headroom_kw")
        community_phase_export_headroom = _aggregate_headroom("_phase_export_headroom_kw")

        return {
            "community_net_power_kw": net_power,
            "community_import_power_kw": import_power,
            "community_export_power_kw": export_power,
            "community_pv_power_kw": pv_power,
            "community_bess_power_kw": bess_power,
            "community_ev_power_kw": ev_power,
            "community_building_headroom_kw": community_building_headroom,
            "community_building_export_headroom_kw": community_building_export_headroom,
            "community_phase_headroom_kw": community_phase_headroom,
            "community_phase_export_headroom_kw": community_phase_export_headroom,
            "community_flexible_charge_power_capacity_kw": flexible_charge_power,
            "community_flexible_discharge_power_capacity_kw": flexible_discharge_power,
            "community_flexible_energy_to_full_kwh": flexible_energy_to_full,
            "community_flexible_energy_available_kwh": flexible_energy_available,
            "active_buildings_count": float(len(self.env.buildings)),
            "active_chargers_count": float(sum(len(b.electric_vehicle_chargers or []) for b in self.env.buildings)),
            "active_evs_count": float(len(self.env.electric_vehicles)),
            "topology_version": float(getattr(self.env, "topology_version", 0)),
        }

    def _build_temporal_district_metrics(
        self,
        *,
        endogenous_t: int,
        settled: bool = True,
    ) -> Mapping[str, float]:
        if not settled:
            return {
                "community_net_prev_3_mean_kwh_step": 0.0,
            }
        prev_1 = max(endogenous_t, 0)
        community_net_prev_1 = sum(
            self._safe_index(building.net_electricity_consumption, prev_1, 0.0)
            for building in self.env.buildings
        )
        indices = list(range(max(endogenous_t - 2, 0), endogenous_t + 1))
        if len(indices) == 0:
            indices = [prev_1]

        aggregate_window = []
        for idx in indices:
            aggregate_window.append(
                sum(self._safe_index(building.net_electricity_consumption, idx, 0.0) for building in self.env.buildings)
            )

        community_net_prev_3_mean = float(np.mean(aggregate_window)) if len(aggregate_window) > 0 else community_net_prev_1
        return {
            "community_net_prev_3_mean_kwh_step": community_net_prev_3_mean,
        }

    def _build_entity_layout(self):
        env = self.env
        self._building_ids = [b.name for b in env.buildings]
        self._ev_ids = [ev.name for ev in env.electric_vehicles]
        self._ev_row_by_name = {name: i for i, name in enumerate(self._ev_ids)}

        self._charger_refs: List[ChargerRef] = []
        row = 0
        for b_idx, building in enumerate(env.buildings):
            for charger in building.electric_vehicle_chargers or []:
                global_id = f"{building.name}/{charger.charger_id}"
                self._charger_refs.append(
                    ChargerRef(
                        row=row,
                        building_index=b_idx,
                        building_name=building.name,
                        charger_id=charger.charger_id,
                        global_id=global_id,
                    )
                )
                row += 1

        self._storage_refs: List[StorageRef] = []
        storage_row = 0
        for b_idx, building in enumerate(env.buildings):
            if self._has_electrical_storage(building):
                storage_id = "electrical_storage"
                global_id = f"{building.name}/{storage_id}"
                self._storage_refs.append(
                    StorageRef(
                        row=storage_row,
                        building_index=b_idx,
                        building_name=building.name,
                        storage_id=storage_id,
                        global_id=global_id,
                    )
                )
                storage_row += 1

        self._pv_refs: List[PVRef] = []
        pv_row = 0
        for b_idx, building in enumerate(env.buildings):
            if not self._has_pv_asset(building):
                continue
            pv_id = "pv"
            global_id = f"{building.name}/{pv_id}"
            self._pv_refs.append(
                PVRef(
                    row=pv_row,
                    building_index=b_idx,
                    building_name=building.name,
                    pv_id=pv_id,
                    global_id=global_id,
                )
            )
            pv_row += 1

        self._deferrable_appliance_refs: List[DeferrableApplianceRef] = []
        deferrable_row = 0
        for b_idx, building in enumerate(env.buildings):
            for appliance in building.deferrable_appliances or []:
                global_id = f"{building.name}/{appliance.name}"
                self._deferrable_appliance_refs.append(
                    DeferrableApplianceRef(
                        row=deferrable_row,
                        building_index=b_idx,
                        building_name=building.name,
                        appliance_id=appliance.name,
                        global_id=global_id,
                    )
                )
                deferrable_row += 1

        self._charger_row_by_global_id = {ref.global_id: ref.row for ref in self._charger_refs}
        self._charger_row_by_raw_id = {ref.charger_id: ref.row for ref in self._charger_refs}
        self._charger_row_by_building_and_raw_id = {
            (ref.building_index, ref.charger_id): ref.row for ref in self._charger_refs
        }
        env_departure_zero_based = any(
            self._is_zero_based_departure_countdown(getattr(charger, "charger_simulation", None))
            for building in env.buildings
            for charger in (getattr(building, "electric_vehicle_chargers", None) or [])
        )
        classify_fn = getattr(type(env), "_classify_charger_departure_zero_based", None)
        self._charger_departure_zero_based: Dict[int, bool] = {}
        for ref in self._charger_refs:
            charger_obj = env.buildings[ref.building_index]._charger_lookup.get(ref.charger_id)
            per_charger = (
                classify_fn(getattr(charger_obj, "charger_simulation", None))
                if callable(classify_fn)
                else None
            )
            self._charger_departure_zero_based[ref.row] = (
                env_departure_zero_based if per_charger is None else bool(per_charger)
            )
        self._phase_names: List[str] = []
        for building in env.buildings:
            if not getattr(building, "_include_phase_encoding", False):
                continue
            phase_names = [
                str(phase.get("name"))
                for phase in getattr(building, "_phase_limits", []) or []
                if isinstance(phase, Mapping) and phase.get("name")
            ]
            if not phase_names:
                phase_names = [
                    str(phase_name)
                    for phase_name in getattr(building, "_phase_encoding_phase_names", []) or []
                    if str(phase_name) not in {"all_phases", "unassigned"}
                ]
            for phase_name in phase_names:
                if phase_name not in self._phase_names:
                    self._phase_names.append(phase_name)
        self._charger_phase_names = list(self._phase_names)
        self._storage_phase_names = list(self._phase_names)
        self._charger_row_by_ev_action_name = {}
        self._deferrable_appliance_by_building_and_id = {}
        for b_idx, building in enumerate(env.buildings):
            for appliance in building.deferrable_appliances or []:
                self._deferrable_appliance_by_building_and_id[(b_idx, appliance.name)] = appliance
        self._deferrable_appliance_row_by_global_id = {ref.global_id: ref.row for ref in self._deferrable_appliance_refs}
        self._deferrable_appliance_row_by_raw_id = {ref.appliance_id: ref.row for ref in self._deferrable_appliance_refs}
        self._deferrable_appliance_row_by_building_and_raw_id = {
            (ref.building_index, ref.appliance_id): ref.row for ref in self._deferrable_appliance_refs
        }
        self._deferrable_appliance_row_by_action_name = {}

        shared = set(env.shared_observations)
        self._district_features = []
        for building in env.buildings:
            for name in building.active_observations:
                if name in shared and not self._is_entity_specific_observation(name):
                    if name not in self._district_features:
                        self._district_features.append(name)

        self._building_features = []
        self._building_active_observation_sets = []
        for building in env.buildings:
            active_set = set(building.active_observations)
            self._building_active_observation_sets.append(active_set)
            for name in building.active_observations:
                if name in shared or self._is_entity_specific_observation(name):
                    continue
                if name not in self._building_features:
                    self._building_features.append(name)

        self._table_feature_bundle: Dict[str, Dict[str, str]] = {
            "district": {},
            "building": {},
            "charger": {},
            "ev": {},
            "storage": {},
            "pv": {},
            "deferrable_appliance": {},
        }
        self._table_feature_legacy: Dict[str, Dict[str, bool]] = {
            "district": {},
            "building": {},
            "charger": {},
            "ev": {},
            "storage": {},
            "pv": {},
            "deferrable_appliance": {},
        }

        for name in self._district_features:
            bundle_name = self.FORECAST_BUNDLE if "_predicted_" in str(name) else "legacy"
            self._table_feature_bundle["district"][name] = bundle_name
            self._table_feature_legacy["district"][name] = True

        for name in self._building_features:
            self._table_feature_bundle["building"][name] = "legacy"
            self._table_feature_legacy["building"][name] = True

        if self._bundle_enabled(self.CORE_BUNDLE):
            # Core provides canonical building_{import,export}_headroom_kw; drop the legacy headroom
            # aliases from entity's building table so both pairs are never emitted simultaneously.
            legacy_headroom_aliases = ("charging_building_headroom_kw", "charging_building_export_headroom_kw")
            self._building_features = [f for f in self._building_features if f not in legacy_headroom_aliases]
            for alias in legacy_headroom_aliases:
                self._table_feature_bundle["building"].pop(alias, None)
                self._table_feature_legacy["building"].pop(alias, None)
            self._append_unique(self._building_features, self.CORE_BUILDING_EXTRA_FEATURES)
            for name in self.CORE_BUILDING_EXTRA_FEATURES:
                self._table_feature_bundle["building"][name] = self.CORE_BUNDLE
                self._table_feature_legacy["building"][name] = False
            self._building_phase_power_features = [f"charging_phase_{phase_name}_power_kw" for phase_name in self._phase_names]
            self._append_unique(self._building_features, self._building_phase_power_features)
            for name in self._building_phase_power_features:
                self._table_feature_bundle["building"][name] = self.CORE_BUNDLE
                self._table_feature_legacy["building"][name] = False
        else:
            self._building_phase_power_features = []

        if self._bundle_enabled(self.TEMPORAL_BUNDLE):
            self._append_unique(self._building_features, self.TEMPORAL_BUILDING_FEATURES)
            for name in self.TEMPORAL_BUILDING_FEATURES:
                self._table_feature_bundle["building"][name] = self.TEMPORAL_BUNDLE
                self._table_feature_legacy["building"][name] = False

        if self._bundle_enabled(self.COMMUNITY_BUNDLE):
            self._append_unique(self._district_features, self.COMMUNITY_DISTRICT_EXTRA_FEATURES)
            for name in self.COMMUNITY_DISTRICT_EXTRA_FEATURES:
                self._table_feature_bundle["district"][name] = self.COMMUNITY_BUNDLE
                self._table_feature_legacy["district"][name] = False

        if self._bundle_enabled(self.TEMPORAL_BUNDLE):
            self._append_unique(self._district_features, self.TEMPORAL_DISTRICT_FEATURES)
            for name in self.TEMPORAL_DISTRICT_FEATURES:
                self._table_feature_bundle["district"][name] = self.TEMPORAL_BUNDLE
                self._table_feature_legacy["district"][name] = False

        if self._bundle_enabled(self.DEMAND_RESPONSE_BUNDLE):
            self._append_unique(self._district_features, self.DEMAND_RESPONSE_DISTRICT_FEATURES)
            for name in self.DEMAND_RESPONSE_DISTRICT_FEATURES:
                self._table_feature_bundle["district"][name] = self.DEMAND_RESPONSE_BUNDLE
                self._table_feature_legacy["district"][name] = False

        if self._bundle_enabled(self.ROBUSTNESS_BUNDLE):
            self._append_unique(self._district_features, self.ROBUSTNESS_DISTRICT_FEATURES)
            for name in self.ROBUSTNESS_DISTRICT_FEATURES:
                self._table_feature_bundle["district"][name] = self.ROBUSTNESS_BUNDLE
                self._table_feature_legacy["district"][name] = False

        if self._bundle_enabled(self.MARKET_BUNDLE):
            self._append_unique(self._district_features, self.MARKET_DISTRICT_FEATURES)
            for name in self.MARKET_DISTRICT_FEATURES:
                self._table_feature_bundle["district"][name] = self.MARKET_BUNDLE
                self._table_feature_legacy["district"][name] = False
            self._append_unique(self._building_features, self.MARKET_BUILDING_FEATURES)
            for name in self.MARKET_BUILDING_FEATURES:
                self._table_feature_bundle["building"][name] = self.MARKET_BUNDLE
                self._table_feature_legacy["building"][name] = False

        active_forecast_horizons = self._derived_forecast_horizons()
        if self._bundle_enabled(self.DERIVED_FORECAST_BUNDLE):
            derived_district_features = self._derived_forecast_district_features(active_forecast_horizons)
            self._append_unique(self._district_features, derived_district_features)
            for name in derived_district_features:
                self._table_feature_bundle["district"][name] = self.DERIVED_FORECAST_BUNDLE
                self._table_feature_legacy["district"][name] = False

            derived_building_features = self._derived_forecast_building_features(active_forecast_horizons)
            self._append_unique(self._building_features, derived_building_features)
            for name in derived_building_features:
                self._table_feature_bundle["building"][name] = self.DERIVED_FORECAST_BUNDLE
                self._table_feature_legacy["building"][name] = False

        if self._bundle_enabled(self.FORECAST_BUNDLE) and len(env.buildings) > 0:
            active_set = set(env.buildings[0].active_observations)
            forecast_keys = [key for key in env.buildings[0].active_observations if "_predicted_" in str(key)]
            for building in env.buildings[1:]:
                for key in building.active_observations:
                    if "_predicted_" in str(key) and key not in active_set:
                        active_set.add(key)
                        forecast_keys.append(key)
            self._append_unique(self._district_features, forecast_keys)
            for name in forecast_keys:
                self._table_feature_bundle["district"][name] = self.FORECAST_BUNDLE
                self._table_feature_legacy["district"][name] = True

        self._dataset_has_incoming_ev = self._detect_dataset_incoming_ev()
        self._incoming_ev_enabled = self._dataset_has_incoming_ev and any(
            self._schema_observation_active(schema_key, default=False)
            for schema_key in self.INCOMING_CHARGER_LEGACY_FEATURES.values()
        )

        self._charger_features = list(self.LEGACY_CHARGER_FEATURES)
        for name in self.LEGACY_CHARGER_FEATURES:
            self._table_feature_bundle["charger"][name] = "legacy"
            self._table_feature_legacy["charger"][name] = True
        self._append_unique(self._charger_features, self.BASE_CHARGER_FEATURES)
        for name in self.BASE_CHARGER_FEATURES:
            self._table_feature_bundle["charger"][name] = self.BASE_BUNDLE
            self._table_feature_legacy["charger"][name] = False
        if self._bundle_enabled(self.CORE_BUNDLE):
            self._append_unique(self._charger_features, self.EXTRA_CHARGER_FEATURES)
            for name in self.EXTRA_CHARGER_FEATURES:
                self._table_feature_bundle["charger"][name] = self.CORE_BUNDLE
                self._table_feature_legacy["charger"][name] = False
        step_seconds = max(float(getattr(self.env, "seconds_per_time_step", 3600.0) or 3600.0), 1.0)
        include_prev_15m_feedback = step_seconds <= 900.0 + 1.0e-9
        if self._bundle_enabled(self.ACTION_FEEDBACK_BUNDLE):
            charger_feedback_features = [
                name for name in self.CHARGER_ACTION_FEEDBACK_FEATURES
                if include_prev_15m_feedback or name not in {"applied_energy_prev_15m_kwh", "applied_power_mean_prev_15m_kw"}
            ]
            self._append_unique(self._charger_features, charger_feedback_features)
            for name in charger_feedback_features:
                self._table_feature_bundle["charger"][name] = self.ACTION_FEEDBACK_BUNDLE
                self._table_feature_legacy["charger"][name] = False
        self._charger_phase_features = [f"phase_connection_{phase_name}" for phase_name in self._charger_phase_names]
        self._append_unique(self._charger_features, self._charger_phase_features)
        for name in self._charger_phase_features:
            self._table_feature_bundle["charger"][name] = self.BASE_BUNDLE
            self._table_feature_legacy["charger"][name] = False

        self._ev_features = list(self.LEGACY_EV_FEATURES)
        for name in self.LEGACY_EV_FEATURES:
            self._table_feature_bundle["ev"][name] = "legacy"
            self._table_feature_legacy["ev"][name] = True
        if self._bundle_enabled(self.CORE_BUNDLE):
            self._append_unique(self._ev_features, self.EXTRA_EV_FEATURES)
            for name in self.EXTRA_EV_FEATURES:
                self._table_feature_bundle["ev"][name] = self.CORE_BUNDLE
                self._table_feature_legacy["ev"][name] = False

        self._storage_features = list(self.LEGACY_STORAGE_FEATURES)
        for name in self.LEGACY_STORAGE_FEATURES:
            self._table_feature_bundle["storage"][name] = "legacy"
            self._table_feature_legacy["storage"][name] = True
        self._append_unique(self._storage_features, self.BASE_STORAGE_FEATURES)
        for name in self.BASE_STORAGE_FEATURES:
            self._table_feature_bundle["storage"][name] = self.BASE_BUNDLE
            self._table_feature_legacy["storage"][name] = False
        if self._bundle_enabled(self.CORE_BUNDLE):
            self._append_unique(self._storage_features, self.EXTRA_STORAGE_FEATURES)
            for name in self.EXTRA_STORAGE_FEATURES:
                self._table_feature_bundle["storage"][name] = self.CORE_BUNDLE
                self._table_feature_legacy["storage"][name] = False
        if self._bundle_enabled(self.ACTION_FEEDBACK_BUNDLE):
            storage_feedback_features = [
                name for name in self.STORAGE_ACTION_FEEDBACK_FEATURES
                if include_prev_15m_feedback or name not in {"applied_energy_prev_15m_kwh", "applied_power_mean_prev_15m_kw"}
            ]
            self._append_unique(self._storage_features, storage_feedback_features)
            for name in storage_feedback_features:
                self._table_feature_bundle["storage"][name] = self.ACTION_FEEDBACK_BUNDLE
                self._table_feature_legacy["storage"][name] = False
        self._storage_phase_features = [f"phase_connection_{phase_name}" for phase_name in self._storage_phase_names]
        self._append_unique(self._storage_features, self._storage_phase_features)
        for name in self._storage_phase_features:
            self._table_feature_bundle["storage"][name] = self.BASE_BUNDLE
            self._table_feature_legacy["storage"][name] = False

        self._pv_features = list(self.PV_FEATURES)
        for name in self._pv_features:
            self._table_feature_bundle["pv"][name] = self.BASE_BUNDLE
            self._table_feature_legacy["pv"][name] = False

        self._deferrable_appliance_features = list(self.DEFERRABLE_APPLIANCE_FEATURES)
        for name in self._deferrable_appliance_features:
            self._table_feature_bundle["deferrable_appliance"][name] = self.BASE_BUNDLE
            self._table_feature_legacy["deferrable_appliance"][name] = False
        if self._bundle_enabled(self.ACTION_FEEDBACK_BUNDLE):
            self._append_unique(self._deferrable_appliance_features, self.DEFERRABLE_ACTION_FEEDBACK_FEATURES)
            for name in self.DEFERRABLE_ACTION_FEEDBACK_FEATURES:
                self._table_feature_bundle["deferrable_appliance"][name] = self.ACTION_FEEDBACK_BUNDLE
                self._table_feature_legacy["deferrable_appliance"][name] = False

        self._apply_explicit_observation_filters()

        self._building_action_features = []
        self._charger_action_features = []
        self._deferrable_appliance_action_features = []
        for b_idx, building in enumerate(env.buildings):
            for action_name in building.active_actions:
                if action_name.startswith("electric_vehicle_storage_"):
                    charger_id = action_name.replace("electric_vehicle_storage_", "")
                    resolved_row = self._charger_row_by_building_and_raw_id.get((b_idx, charger_id))
                    if resolved_row is None:
                        resolved_row = self._charger_row_by_raw_id.get(charger_id)
                    if resolved_row is not None:
                        self._charger_row_by_ev_action_name[(b_idx, action_name)] = resolved_row
                    if "electric_vehicle_storage" not in self._charger_action_features:
                        self._charger_action_features.append("electric_vehicle_storage")
                elif action_name.startswith("deferrable_appliance_"):
                    appliance_id = action_name.replace("deferrable_appliance_", "", 1)
                    resolved_row = self._deferrable_appliance_row_by_building_and_raw_id.get((b_idx, appliance_id))
                    if resolved_row is None:
                        resolved_row = self._deferrable_appliance_row_by_raw_id.get(appliance_id)
                    if resolved_row is not None:
                        self._deferrable_appliance_row_by_action_name[(b_idx, action_name)] = resolved_row
                    if "start" not in self._deferrable_appliance_action_features:
                        self._deferrable_appliance_action_features.append("start")
                elif action_name not in self._building_action_features:
                    self._building_action_features.append(action_name)

        self._building_action_col_by_name = {name: i for i, name in enumerate(self._building_action_features)}
        self._charger_action_col_by_name = {name: i for i, name in enumerate(self._charger_action_features)}
        self._deferrable_appliance_action_col_by_name = {name: i for i, name in enumerate(self._deferrable_appliance_action_features)}
        self._district_base_observation_names = tuple(
            name for name in self._district_features
            if self._table_feature_legacy["district"].get(name, False)
        )
        self._building_base_observation_names = tuple(
            name for name in self._building_features
            if self._table_feature_legacy["building"].get(name, False)
        )
        self._first_building_base_observation_names = tuple(
            dict.fromkeys(self._building_base_observation_names + self._district_base_observation_names)
        )

        self._district_obs = np.zeros((1, len(self._district_features)), dtype=np.float32)
        self._building_obs = np.zeros((len(self._building_ids), len(self._building_features)), dtype=np.float32)
        self._charger_obs = np.zeros((len(self._charger_refs), len(self._charger_features)), dtype=np.float32)
        self._ev_obs = np.zeros((len(self._ev_ids), len(self._ev_features)), dtype=np.float32)
        self._storage_obs = np.zeros((len(self._storage_refs), len(self._storage_features)), dtype=np.float32)
        self._pv_obs = np.zeros((len(self._pv_refs), len(self._pv_features)), dtype=np.float32)
        self._deferrable_appliance_obs = np.zeros((len(self._deferrable_appliance_refs), len(self._deferrable_appliance_features)), dtype=np.float32)
        self._district_feature_cols = {name: i for i, name in enumerate(self._district_features)}
        self._building_feature_cols = {name: i for i, name in enumerate(self._building_features)}
        forecast_labels = tuple(label for label, _ in self.FORECAST_HORIZONS)
        schema_buildings = (
            self.env.schema.get("buildings")
            if isinstance(getattr(self.env, "schema", None), Mapping)
            else None
        ) or {}
        overrides = getattr(self.env, "_constructor_overrides", None) or {}
        kw_inact = overrides.get("inactive_observations")
        kw_act = overrides.get("active_observations")
        self._building_inactive_feature_cols: List[Tuple[int, ...]] = []
        for i, building in enumerate(env.buildings):
            b_name = str(getattr(building, "name", ""))
            b_schema = schema_buildings.get(b_name)
            if kw_inact is not None:
                inact_seq = (
                    kw_inact[i]
                    if isinstance(kw_inact, (list, tuple)) and kw_inact and isinstance(kw_inact[0], (list, tuple)) and i < len(kw_inact)
                    else kw_inact
                )
                explicit_inact = set(inact_seq or ())
            elif isinstance(b_schema, Mapping) and b_schema.get("inactive_observations") is not None:
                explicit_inact = set(b_schema.get("inactive_observations") or ())
            else:
                explicit_inact = set()
            if isinstance(kw_act, (list, tuple)) and kw_act and isinstance(kw_act[0], (list, tuple)) and i < len(kw_act):
                explicit_inact |= set(self._building_base_observation_names) - set(kw_act[i])
            masked_names = set(explicit_inact)
            if "non_shiftable_load" in masked_names:
                masked_names.update({"non_shiftable_load", "load_power_kw", "pv_surplus_power_kw"})
                masked_names.update(f"forecast_load_next_{lb}_kw" for lb in forecast_labels)
                masked_names.update(f"forecast_net_next_{lb}_kw" for lb in forecast_labels)
            if "solar_generation" in masked_names:
                masked_names.update({"solar_generation", "pv_power_kw", "pv_surplus_power_kw"})
                masked_names.update(f"forecast_pv_next_{lb}_kw" for lb in forecast_labels)
                masked_names.update(f"forecast_net_next_{lb}_kw" for lb in forecast_labels)
            if "net_electricity_consumption" in masked_names:
                masked_names.update({
                    "net_electricity_consumption", "net_power_kw", "import_power_kw",
                    "export_power_kw", "net_energy_prev_3_mean_kwh_step", "charging_total_service_power_kw",
                })
            if "electrical_storage_soc" in masked_names:
                masked_names.update({
                    "electrical_storage_soc", "flexible_charge_power_capacity_kw",
                    "flexible_discharge_power_capacity_kw", "flexible_energy_to_full_kwh",
                    "flexible_energy_available_kwh",
                })
            if "electrical_storage_electricity_consumption" in masked_names:
                masked_names.update({"electrical_storage_electricity_consumption", "bess_power_kw"})
            cols = tuple(sorted(
                self._building_feature_cols[name]
                for name in masked_names
                if name in self._building_feature_cols
            ))
            self._building_inactive_feature_cols.append(cols)
        self._charger_feature_cols = {name: i for i, name in enumerate(self._charger_features)}
        self._ev_feature_cols = {name: i for i, name in enumerate(self._ev_features)}
        self._storage_feature_cols = {name: i for i, name in enumerate(self._storage_features)}
        self._pv_feature_cols = {name: i for i, name in enumerate(self._pv_features)}
        self._deferrable_appliance_feature_cols = {
            name: i for i, name in enumerate(self._deferrable_appliance_features)
        }
        step_seconds = max(float(getattr(self.env, "seconds_per_time_step", 3600.0) or 3600.0), 1.0)
        self._forecast_step_offsets = tuple(
            (label, max(int(np.ceil(float(seconds) / step_seconds)), 1))
            for label, seconds in active_forecast_horizons
        )
        self._build_static_observation_rows()

        self._district_to_building = np.zeros((len(self._building_ids), 2), dtype=np.int32)
        if len(self._building_ids) > 0:
            self._district_to_building[:, 1] = np.arange(len(self._building_ids), dtype=np.int32)

        self._building_to_charger = np.full((len(self._charger_refs), 2), -1, dtype=np.int32)
        for ref in self._charger_refs:
            self._building_to_charger[ref.row] = np.array([ref.building_index, ref.row], dtype=np.int32)

        self._building_to_storage = np.full((len(self._storage_refs), 2), -1, dtype=np.int32)
        for ref in self._storage_refs:
            self._building_to_storage[ref.row] = np.array([ref.building_index, ref.row], dtype=np.int32)

        self._building_to_pv = np.full((len(self._pv_refs), 2), -1, dtype=np.int32)
        for ref in self._pv_refs:
            self._building_to_pv[ref.row] = np.array([ref.building_index, ref.row], dtype=np.int32)

        self._building_to_deferrable_appliance = np.full((len(self._deferrable_appliance_refs), 2), -1, dtype=np.int32)
        for ref in self._deferrable_appliance_refs:
            self._building_to_deferrable_appliance[ref.row] = np.array([ref.building_index, ref.row], dtype=np.int32)

        self._charger_to_ev_connected = np.full((len(self._charger_refs), 2), -1, dtype=np.int32)
        self._charger_to_ev_connected_mask = np.zeros((len(self._charger_refs),), dtype=np.float32)
        self._charger_to_ev_incoming = np.full((len(self._charger_refs), 2), -1, dtype=np.int32)
        self._charger_to_ev_incoming_mask = np.zeros((len(self._charger_refs),), dtype=np.float32)

    def _detect_dataset_incoming_ev(self) -> bool:
        """Return True iff any charger simulation contains state == 2 (incoming EV) or is written by a mobility provider."""
        # Imported here because citylearn.internal.mobility imports this module.
        from citylearn.internal.mobility import is_external_schedule

        for building in self.env.buildings:
            for charger in getattr(building, "electric_vehicle_chargers", None) or []:
                sim = getattr(charger, "charger_simulation", None)
                if sim is None:
                    continue
                if is_external_schedule(sim):
                    return True
                raw = getattr(sim, "_electric_vehicle_charger_state", None)
                if raw is None:
                    raw = getattr(sim, "electric_vehicle_charger_state", None)
                if raw is None:
                    continue
                arr = np.asarray(raw, dtype="float64")
                if arr.size > 0 and bool(np.any(arr == 2.0)):
                    return True
        return False

    def _building_observation_override_sets(self) -> List[Tuple[Optional[set], set]]:
        """Resolve per-building (active_observations, inactive_observations) override sets."""
        overrides = getattr(self.env, "_constructor_overrides", None) or {}
        env_active = overrides.get("active_observations")
        if env_active is None:
            env_active = getattr(self.env, "active_observations", None)
        env_inactive = overrides.get("inactive_observations")
        if env_inactive is None:
            env_inactive = getattr(self.env, "inactive_observations", None)
        schema = self.env.schema if isinstance(self.env.schema, Mapping) else {}
        buildings_cfg = schema.get("buildings", {}) if isinstance(schema, Mapping) else {}
        result: List[Tuple[Optional[set], set]] = []
        for idx, building in enumerate(self.env.buildings or []):
            b_active: Optional[set] = None
            if env_active is not None:
                if (
                    isinstance(env_active, (list, tuple))
                    and len(env_active) > 0
                    and isinstance(env_active[0], (list, tuple, set))
                ):
                    b_active = set(env_active[idx]) if idx < len(env_active) else set()
                else:
                    b_active = set(env_active)
            if env_inactive is not None:
                if (
                    isinstance(env_inactive, (list, tuple))
                    and len(env_inactive) > 0
                    and isinstance(env_inactive[0], (list, tuple, set))
                ):
                    b_inactive = set(env_inactive[idx]) if idx < len(env_inactive) else set()
                else:
                    b_inactive = set(env_inactive)
            else:
                b_schema = (
                    buildings_cfg.get(getattr(building, "name", None), {})
                    if isinstance(buildings_cfg, Mapping)
                    else {}
                )
                raw_b_inactive = b_schema.get("inactive_observations") if isinstance(b_schema, Mapping) else None
                if raw_b_inactive is None:
                    raw_b_inactive = getattr(building, "inactive_observations", None)
                b_inactive = set(raw_b_inactive or ())
            result.append((b_active, b_inactive))
        return result

    @staticmethod
    def _parse_schema_active_flag(entry: Any) -> bool:
        raw_active = entry.get("active", False) if isinstance(entry, Mapping) else entry
        if isinstance(raw_active, str):
            return raw_active.strip().lower() in {"1", "true", "yes", "on"}
        return bool(raw_active)

    @staticmethod
    def _observation_key_active_for_building(
        building: Any,
        key: str,
        schema_active: Optional[bool],
        b_active: Optional[set],
        b_inactive: set,
        *,
        in_schema_obs: bool = False,
    ) -> Optional[bool]:
        if key in b_inactive:
            return False
        if b_active is not None:
            return key in b_active
        meta = getattr(building, "observation_metadata", None) or {}
        if key in meta:
            return bool(meta[key])
        is_charger_helper = (
            key.startswith("electric_vehicle_charger_")
            or key.startswith("connected_electric_vehicle_at_charger_")
            or key.startswith("incoming_electric_vehicle_at_charger_")
        )
        if is_charger_helper:
            prefix_matches = [
                bool(v) for k, v in meta.items()
                if (
                    key.startswith("electric_vehicle_charger_")
                    and k.startswith("electric_vehicle_charger_")
                    and k.endswith(key[len("electric_vehicle_charger"):])
                ) or (
                    key.startswith("connected_electric_vehicle_at_charger_")
                    and k.startswith("connected_electric_vehicle_at_charger_")
                    and k.endswith(key[len("connected_electric_vehicle_at_charger"):])
                ) or (
                    key.startswith("incoming_electric_vehicle_at_charger_")
                    and k.startswith("incoming_electric_vehicle_at_charger_")
                    and k.endswith(key[len("incoming_electric_vehicle_at_charger"):])
                )
            ]
            if prefix_matches:
                return any(prefix_matches)
            if getattr(building, "electric_vehicle_chargers", None):
                return False
        is_deferrable_helper = (
            key.startswith("deferrable_appliance_")
            and key != "deferrable_appliance_electricity_consumption"
        )
        if is_deferrable_helper:
            suffix = key[len("deferrable_appliance_"):]
            matches = [
                bool(v) for k, v in meta.items()
                if k.startswith("deferrable_appliance_") and k.endswith(f"_{suffix}")
            ]
            if matches:
                return any(matches)
            if in_schema_obs and getattr(building, "deferrable_appliances", None):
                return False
        return schema_active

    def _schema_observation_active(self, key: str, *, default: bool) -> bool:
        """Return whether observation `key` is active according to schema['observations'], overrides, and metadata."""
        schema = self.env.schema if isinstance(self.env.schema, Mapping) else {}
        obs_cfg = schema.get("observations", {}) if isinstance(schema, Mapping) else {}
        in_schema_obs = isinstance(obs_cfg, Mapping) and key in obs_cfg
        schema_active = self._parse_schema_active_flag(obs_cfg[key]) if in_schema_obs else None

        if self.env.buildings:
            override_sets = self._building_observation_override_sets()
            building_flags = []
            for building, (b_active, b_inactive) in zip(self.env.buildings, override_sets):
                flag = self._observation_key_active_for_building(
                    building,
                    key,
                    schema_active,
                    b_active,
                    b_inactive,
                    in_schema_obs=in_schema_obs,
                )
                if flag is not None:
                    building_flags.append(flag)
            if building_flags:
                return any(building_flags)

        if schema_active is not None:
            return schema_active
        return bool(default)

    def _explicitly_disabled_schema_observations(self) -> set:
        """Return observation names explicitly disabled via schema['observations'], overrides, or building metadata."""
        disabled = set()
        schema = self.env.schema if isinstance(self.env.schema, Mapping) else {}
        obs_cfg = schema.get("observations", {}) if isinstance(schema, Mapping) else {}
        candidate_keys = set()
        schema_active_map: Dict[str, bool] = {}
        if isinstance(obs_cfg, Mapping):
            for key, entry in obs_cfg.items():
                key_str = str(key)
                candidate_keys.add(key_str)
                is_active = self._parse_schema_active_flag(entry)
                schema_active_map[key_str] = is_active
                if not is_active:
                    disabled.add(key_str)

        if self.env.buildings:
            override_sets = self._building_observation_override_sets()
            for building, (_, b_inactive) in zip(self.env.buildings, override_sets):
                candidate_keys.update(str(k) for k in (getattr(building, "observation_metadata", None) or {}).keys())
                candidate_keys.update(str(k) for k in b_inactive)

            for key in candidate_keys:
                schema_active = schema_active_map.get(key)
                in_schema_obs = key in schema_active_map
                flags = []
                for building, (b_active, b_inactive) in zip(self.env.buildings, override_sets):
                    flag = self._observation_key_active_for_building(
                        building,
                        key,
                        schema_active,
                        b_active,
                        b_inactive,
                        in_schema_obs=in_schema_obs,
                    )
                    if flag is not None:
                        flags.append(flag)
                if flags and not any(flags):
                    disabled.add(key)
                elif flags and any(flags):
                    disabled.discard(key)

        return disabled

    def _apply_explicit_observation_filters(self) -> None:
        """Remove features explicitly disabled in schema['observations'] and gate incoming EV columns."""
        disabled = self._explicitly_disabled_schema_observations()
        if self._bundle_enabled(self.MARKET_BUNDLE):
            explicit_inact = set()
            for _, b_inactive in self._building_observation_override_sets():
                explicit_inact.update(str(k) for k in b_inactive)
            for m_feat in (*self.MARKET_BUILDING_FEATURES, *self.MARKET_DISTRICT_FEATURES):
                if m_feat not in explicit_inact:
                    disabled.discard(m_feat)
        table_disabled: Dict[str, set] = {
            name: set(disabled)
            for name in ("district", "building", "charger", "ev", "storage", "pv", "deferrable_appliance")
        }

        building_flex_features = {
            "flexible_charge_power_capacity_kw",
            "flexible_discharge_power_capacity_kw",
            "flexible_energy_to_full_kwh",
            "flexible_energy_available_kwh",
        }
        district_flex_features = {
            "community_flexible_charge_power_capacity_kw",
            "community_flexible_discharge_power_capacity_kw",
            "community_flexible_energy_to_full_kwh",
            "community_flexible_energy_available_kwh",
        }
        dynamic_topology = getattr(self.env, "topology_mode", "static") == "dynamic"
        has_storage_assets = bool(self._storage_refs) or dynamic_topology
        has_charger_assets = bool(self._charger_refs) or dynamic_topology
        forecast_horizon_labels = tuple(label for label, _ in self.FORECAST_HORIZONS)

        if "electrical_storage_soc" in disabled:
            table_disabled["storage"].update({
                "soc", "energy_to_full_kwh", "energy_available_kwh",
                "charge_headroom_ratio", "discharge_available_ratio", "usable_soc_ratio",
                "can_charge", "can_discharge",
                "available_charge_power_kw", "available_discharge_power_kw",
                "available_charge_action_normalized", "available_discharge_action_normalized",
            })
            table_disabled["building"].add("electrical_storage_soc")
            if has_storage_assets:
                table_disabled["building"].update(building_flex_features)
                table_disabled["district"].update(district_flex_features)
        if "electrical_storage_electricity_consumption" in disabled:
            table_disabled["storage"].update({
                "electricity_consumption_kwh",
                "last_projection_error_kw",
            })
            table_disabled["building"].update({
                "electrical_storage_electricity_consumption", "bess_power_kw",
            })
            table_disabled["district"].add("community_bess_power_kw")
        if "solar_generation" in disabled:
            table_disabled["building"].update({
                "solar_generation", "pv_power_kw", "pv_surplus_power_kw",
            })
            table_disabled["pv"].update({
                "generation_power_kw", "generation_capacity_factor_ratio",
            })
            table_disabled["district"].add("community_pv_power_kw")
            for label in forecast_horizon_labels:
                table_disabled["building"].update({
                    f"forecast_pv_next_{label}_kw",
                    f"forecast_net_next_{label}_kw",
                })
                table_disabled["district"].update({
                    f"forecast_community_pv_next_{label}_kw",
                    f"forecast_community_net_next_{label}_kw",
                })
        if "non_shiftable_load" in disabled:
            table_disabled["building"].update({
                "non_shiftable_load", "load_power_kw", "pv_surplus_power_kw",
            })
            for label in forecast_horizon_labels:
                table_disabled["building"].update({
                    f"forecast_load_next_{label}_kw",
                    f"forecast_net_next_{label}_kw",
                })
                table_disabled["district"].update({
                    f"forecast_community_load_next_{label}_kw",
                    f"forecast_community_net_next_{label}_kw",
                })
        if "electricity_pricing" in disabled:
            for label in forecast_horizon_labels:
                table_disabled["district"].add(f"forecast_price_next_{label}")
        if "net_electricity_consumption" in disabled:
            table_disabled["building"].update({
                "net_electricity_consumption", "net_power_kw",
                "import_power_kw", "export_power_kw",
                "net_energy_prev_3_mean_kwh_step",
                "charging_total_service_power_kw",
            })
            table_disabled["district"].update({
                "community_net_power_kw", "community_import_power_kw",
                "community_export_power_kw", "community_net_prev_3_mean_kwh_step",
            })
        charge_avail_features = {
            "can_charge",
            "available_charge_power_kw",
            "available_charge_action_normalized",
        }
        discharge_avail_features = {
            "can_discharge",
            "available_discharge_power_kw",
            "available_discharge_action_normalized",
        }
        charger_deliverability_features = {
            "max_deliverable_energy_until_departure_kwh",
            "departure_energy_margin_kwh",
            "departure_feasibility_ratio",
        }
        if "charging_building_headroom_kw" in disabled:
            table_disabled["building"].update({
                "building_import_headroom_kw",
                "flexible_charge_power_capacity_kw",
            })
            table_disabled["district"].update({
                "community_building_headroom_kw",
                "community_flexible_charge_power_capacity_kw",
            })
            table_disabled["storage"].update(charge_avail_features)
            table_disabled["charger"].update(charge_avail_features | charger_deliverability_features)
        if "charging_building_export_headroom_kw" in disabled:
            table_disabled["building"].update({
                "building_export_headroom_kw",
                "flexible_discharge_power_capacity_kw",
            })
            table_disabled["district"].update({
                "community_building_export_headroom_kw",
                "community_flexible_discharge_power_capacity_kw",
            })
            table_disabled["storage"].update(discharge_avail_features)
            table_disabled["charger"].update(discharge_avail_features)
        has_simulated_outage = any(
            bool(getattr(b, "simulate_power_outage", False))
            for b in (getattr(self.env, "_all_buildings", None) or self.env.buildings or ())
        )
        if "power_outage" in disabled and has_simulated_outage:
            phase_headroom_cols = {
                f"charging_phase_{phase}_headroom_kw" for phase in self._phase_names
            } | {
                f"charging_phase_{phase}_export_headroom_kw" for phase in self._phase_names
            }
            table_disabled["building"].update({
                "charging_building_headroom_kw",
                "charging_building_export_headroom_kw",
                "building_import_headroom_kw",
                "building_export_headroom_kw",
                "import_phase_headroom_kw",
                "export_phase_headroom_kw",
                "flexible_charge_power_capacity_kw",
                "flexible_discharge_power_capacity_kw",
            } | phase_headroom_cols)
            table_disabled["district"].update({
                "community_building_headroom_kw",
                "community_building_export_headroom_kw",
                "community_phase_headroom_kw",
                "community_phase_export_headroom_kw",
                "community_flexible_charge_power_capacity_kw",
                "community_flexible_discharge_power_capacity_kw",
            })
            table_disabled["storage"].update(charge_avail_features | discharge_avail_features)
            table_disabled["charger"].update(
                charge_avail_features | discharge_avail_features | charger_deliverability_features
            )
            table_disabled["deferrable_appliance"].add("can_start")
        if "hour" in disabled:
            table_disabled["district"].update({"hour_sin", "hour_cos"})
        if "day_type" in disabled:
            table_disabled["district"].update({"day_type_sin", "day_type_cos", "is_weekend"})
        if "month" in disabled:
            table_disabled["district"].update({"month_sin", "month_cos"})

        if "electric_vehicle_charger_connected_state" in disabled:
            table_disabled["charger"].add("connected_state")
        if "connected_electric_vehicle_at_charger_soc" in disabled:
            table_disabled["charger"].update({
                "connected_ev_soc",
                "can_charge", "can_discharge",
                "available_charge_power_kw", "available_discharge_power_kw",
                "available_charge_action_normalized", "available_discharge_action_normalized",
                "energy_to_required_soc_kwh", "required_average_power_kw",
                "charging_slack_kw", "charging_priority_ratio",
                "max_deliverable_energy_until_departure_kwh", "departure_energy_margin_kwh",
                "departure_feasibility_ratio", "min_required_action_normalized",
            })
            table_disabled["ev"].update({"soc", "energy_available_kwh", "energy_to_full_kwh"})
            if has_charger_assets:
                table_disabled["building"].update(building_flex_features)
                table_disabled["district"].update(district_flex_features)
        if "connected_electric_vehicle_at_charger_required_soc_departure" in disabled:
            table_disabled["charger"].update({
                "connected_ev_required_soc_departure", "energy_to_required_soc_kwh",
                "required_average_power_kw",
                "charging_slack_kw", "charging_priority_ratio", "departure_energy_margin_kwh",
                "departure_feasibility_ratio", "min_required_action_normalized",
                "incoming_ev_required_soc_departure",
            })
        if "connected_electric_vehicle_at_charger_battery_capacity" in disabled:
            table_disabled["charger"].add("connected_ev_battery_capacity_kwh")
            table_disabled["ev"].add("battery_capacity_kwh")
        if "connected_electric_vehicle_at_charger_departure_time" in disabled:
            table_disabled["charger"].update({
                "connected_ev_departure_time_step", "hours_until_departure", "time_until_departure_ratio",
                "required_average_power_kw", "charging_slack_kw",
                "charging_priority_ratio", "max_deliverable_energy_until_departure_kwh",
                "departure_energy_margin_kwh", "departure_feasibility_ratio", "min_required_action_normalized",
                "incoming_ev_departure_time_step", "incoming_ev_hours_until_departure",
                "incoming_ev_time_until_departure_ratio",
            })

        # Incoming EV features appear ONLY when BOTH dataset has charger_state == 2 AND user config enables them.
        for feat, schema_key in self.INCOMING_CHARGER_LEGACY_FEATURES.items():
            if not self._dataset_has_incoming_ev or not self._schema_observation_active(schema_key, default=False):
                table_disabled["charger"].add(feat)
        if not self._incoming_ev_enabled:
            table_disabled["charger"].update(self.INCOMING_CHARGER_CORE_FEATURES)

        for feat in list(self._deferrable_appliance_features):
            if f"deferrable_appliance_{feat}" in disabled:
                table_disabled["deferrable_appliance"].add(feat)
        if "deferrable_appliance_earliest_start_time_step" in disabled:
            table_disabled["deferrable_appliance"].update({"hours_until_earliest_start", "start_window_width_hours"})
        if "deferrable_appliance_latest_start_time_step" in disabled:
            table_disabled["deferrable_appliance"].update({
                "hours_until_latest_start", "start_window_width_hours", "must_start_now",
            })
        if "deferrable_appliance_deadline_time_step" in disabled:
            table_disabled["deferrable_appliance"].add("hours_until_deadline")

        for table_name, attr_name in (
            ("district", "_district_features"),
            ("building", "_building_features"),
            ("charger", "_charger_features"),
            ("ev", "_ev_features"),
            ("storage", "_storage_features"),
            ("pv", "_pv_features"),
            ("deferrable_appliance", "_deferrable_appliance_features"),
        ):
            blocked = table_disabled[table_name]
            if not blocked:
                continue
            kept = [f for f in getattr(self, attr_name) if f not in blocked]
            setattr(self, attr_name, kept)
            kept_set = set(kept)
            self._table_feature_bundle[table_name] = {
                k: v for k, v in self._table_feature_bundle[table_name].items() if k in kept_set
            }
            self._table_feature_legacy[table_name] = {
                k: v for k, v in self._table_feature_legacy[table_name].items() if k in kept_set
            }

    def _build_static_observation_rows(self):
        entity_layout.build_static_observation_rows(self)

    def _build_spaces(self):
        entity_layout.build_spaces(self)

    def _build_specs(self):
        entity_layout.build_specs(self)

    def _default_bounds_for_feature(self, name: str) -> Tuple[float, float]:
        key = str(name).lower()
        if key.endswith("_sin") or key.endswith("_cos"):
            return -1.0, 1.0
        if key in {
            "is_weekend",
            "start_blocked",
            "last_start_requested",
            "last_start_applied",
            "can_charge",
            "can_discharge",
            "must_start_now",
            "dr_active",
            "dr_baseline_valid",
            "robustness_active",
        }:
            return 0.0, 1.0
        if key == "dr_direction":
            return -1.0, 1.0
        if key == "dr_issuer_code":
            return 0.0, 2.0
        if key.endswith("_eur_per_kwh"):
            return 0.0, 1.0e6
        if key in {
            "market_cleared_price",
            "market_last_clearing_price",
            "market_next_grid_import_price",
            "market_next_grid_export_price",
        }:
            return -1.0e6, 1.0e6
        if key in {"market_cleared_volume_kwh", "market_last_clearing_volume_kwh"}:
            service = getattr(self.env, "_community_market_service", None)
            max_vol = float(service.max_community_exchange_kwh()) if service is not None else 1.0e6
            return 0.0, max_vol
        if key == "market_cleared_quantity_kwh":
            service = getattr(self.env, "_community_market_service", None)
            max_vol = float(service.max_community_exchange_kwh()) if service is not None else 1.0e6
            return -max_vol, max_vol
        if key.startswith("clip_reason_"):
            return 0.0, 1.0
        if key in {"departure_feasibility_ratio", "min_required_action_normalized"}:
            return -1.0, 1.0e6
        if key in {"available_charge_action_normalized", "available_discharge_action_normalized"}:
            return 0.0, 1.0
        if key.endswith("_action_normalized") or key in {"last_requested_action_normalized", "last_limited_action_normalized"}:
            return -1.0, 1.0
        if key.startswith("time_since_"):
            return -1.0, float(max(self.env.time_steps, 1)) * self._step_hours()
        if key.endswith("_soc_ratio") or key.endswith("_ratio"):
            return 0.0, 1.0
        if key.endswith("_time_step"):
            return -1.0, float(max(self.env.time_steps, 1))
        if key == "robustness_asset_unavailable_count" or (
            key.startswith("robustness_") and key.endswith("_count_previous")
        ):
            return 0.0, 1.0e6
        if key.endswith("_count"):
            upper = float(max(len(self._building_ids), len(self._charger_refs), len(self._ev_ids), 1))
            return 0.0, upper
        if key.endswith("_power_kw") or "headroom_kw" in key:
            return -1.0e6, 1.0e6
        if key.endswith("_kwh_step"):
            return -1.0e6, 1.0e6
        if key.endswith("_capacity_kwh") or key.endswith("_kwh"):
            return -1.0e6, 1.0e6
        return -1.0e6, 1.0e6

    def _charger_time_high_limit(self) -> float:
        high = float(max(getattr(self.env, 'time_steps', 0) or 0, 1))
        for ref in self._charger_refs:
            building = self.env.buildings[ref.building_index]
            charger = building._charger_lookup.get(ref.charger_id)
            simulation = getattr(charger, 'charger_simulation', None)
            if simulation is None:
                continue
            zero_based = getattr(self, "_charger_departure_zero_based", {}).get(ref.row, False)
            for attribute in (
                'electric_vehicle_departure_time',
                'electric_vehicle_estimated_arrival_time',
            ):
                raw_values = np.array(getattr(simulation, attribute, []), dtype='float64')
                values = raw_values[np.isfinite(raw_values) & (raw_values >= 0.0)]
                if values.size > 0:
                    extra = 1.0 if (zero_based and attribute == 'electric_vehicle_departure_time') else 0.0
                    high = max(high, float(np.nanmax(values)) + extra)
        return high

    def _deferrable_time_high_limit(self) -> float:
        high = float(max(getattr(self.env, 'time_steps', 0) or 0, 1))
        for ref in self._deferrable_appliance_refs:
            appliance = self._deferrable_appliance_by_building_and_id.get((ref.building_index, ref.appliance_id))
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

    def _observation_bounds_for_features(self, names: Sequence[str], *, owner: str, per_building: bool = False):
        if owner == "district":
            if len(names) == 0:
                return np.zeros((1, 0), dtype=np.float32), np.zeros((1, 0), dtype=np.float32)
            if len(self.env.buildings) == 0:
                zeros = np.zeros((1, len(names)), dtype=np.float32)
                return zeros.copy(), zeros
            building = self.env.buildings[0]
            low_map, high_map = building.estimate_observation_space_limits(include_all=True, periodic_normalization=False)
            low_values: List[float] = []
            high_values: List[float] = []
            for name in names:
                default_low, default_high = self._default_bounds_for_feature(name)
                key = str(name).lower()
                if (
                    getattr(self.env, "topology_mode", "static") == "dynamic"
                    and key in {"solar_generation", "electrical_storage_soc"}
                ):
                    low_values.append(float(default_low))
                    high_values.append(float(default_high))
                    continue
                if "headroom_kw" in key:
                    low_values.append(float(default_low))
                    high_values.append(float(default_high))
                    continue
                low_values.append(self._safe_scalar(low_map.get(name, default_low), default_low))
                high_values.append(self._safe_scalar(high_map.get(name, default_high), default_high))
            low = np.array([low_values], dtype=np.float32)
            high = np.array([high_values], dtype=np.float32)
            return low, high

        if not per_building:
            return np.zeros((len(self._building_ids), 0), dtype=np.float32), np.zeros((len(self._building_ids), 0), dtype=np.float32)

        rows = len(self._building_ids)
        cols = len(names)
        low = np.full((rows, cols), -1.0e6, dtype=np.float32)
        high = np.full((rows, cols), 1.0e6, dtype=np.float32)
        if cols == 0:
            return low, high

        for i, building in enumerate(self.env.buildings):
            low_map, high_map = building.estimate_observation_space_limits(include_all=True, periodic_normalization=False)
            for j, name in enumerate(names):
                default_low, default_high = self._default_bounds_for_feature(name)
                key = str(name).lower()
                if (
                    getattr(self.env, "topology_mode", "static") == "dynamic"
                    and key in {"solar_generation", "electrical_storage_soc"}
                ):
                    low[i, j] = float(default_low)
                    high[i, j] = float(default_high)
                    continue
                if "headroom_kw" in key:
                    low[i, j] = float(default_low)
                    high[i, j] = float(default_high)
                    continue
                low[i, j] = self._safe_scalar(low_map.get(name, default_low), default_low)
                high[i, j] = self._safe_scalar(high_map.get(name, default_high), default_high)
            inact_cols = (
                self._building_inactive_feature_cols[i]
                if hasattr(self, "_building_inactive_feature_cols") and i < len(self._building_inactive_feature_cols)
                else ()
            )
            for col in inact_cols:
                if 0 <= col < cols:
                    low[i, col] = min(float(low[i, col]), float(self.UNAVAILABLE_SENTINEL))
                    high[i, col] = max(float(high[i, col]), float(self.UNAVAILABLE_SENTINEL))

        return low, high

    def _charger_observation_bounds(self):
        rows = len(self._charger_refs)
        cols = len(self._charger_features)
        low = np.full((rows, cols), -1.0e6, dtype=np.float32)
        high = np.full((rows, cols), 1.0e6, dtype=np.float32)
        if rows == 0:
            return low, high

        step_hours = self._step_hours()
        max_departure = self._charger_time_high_limit()
        max_capacity = max([self._safe_scalar(ev.battery.capacity, 0.0) for ev in self.env.electric_vehicles] + [0.0])
        charging_limits = [
            self._safe_scalar(charger.max_charging_power, 0.0)
            for building in self.env.buildings
            for charger in (building.electric_vehicle_chargers or [])
        ]
        min_charging_limits = [
            self._safe_scalar(getattr(charger, "min_charging_power", 0.0), 0.0)
            for building in self.env.buildings
            for charger in (building.electric_vehicle_chargers or [])
        ]
        discharging_limits = [
            self._safe_scalar(charger.max_discharging_power, 0.0)
            for building in self.env.buildings
            for charger in (building.electric_vehicle_chargers or [])
        ]
        min_discharging_limits = [
            self._safe_scalar(getattr(charger, "min_discharging_power", 0.0), 0.0)
            for building in self.env.buildings
            for charger in (building.electric_vehicle_chargers or [])
        ]
        max_charge_kw = max(charging_limits + [0.0])
        max_discharge_kw = max(discharging_limits + [0.0])
        max_min_charge_kw = max(min_charging_limits + [0.0])
        max_min_discharge_kw = max(min_discharging_limits + [0.0])
        max_abs_power_kw = max(max_charge_kw, max_discharge_kw, 1.0)
        # The required powers are AC-side, so the bound divides by the lowest charging conversion (#421).
        max_theoretical_avg_power = max(
            max_capacity / (max(step_hours, 1.0e-6) * self._lowest_charge_conversion()), max_abs_power_kw, 1.0
        )

        bounds = {
            "connected_state": (0.0, 1.0),
            "incoming_state": (0.0, 1.0),
            "connected_ev_soc": (self.UNAVAILABLE_SENTINEL, 1.0),
            "connected_ev_required_soc_departure": (self.UNAVAILABLE_SENTINEL, 1.0),
            "connected_ev_battery_capacity_kwh": (self.UNAVAILABLE_SENTINEL, max(max_capacity, 1.0)),
            "connected_ev_departure_time_step": (self.UNAVAILABLE_SENTINEL, max_departure),
            "incoming_ev_estimated_soc_arrival": (self.UNAVAILABLE_SENTINEL, 1.0),
            "incoming_ev_estimated_arrival_time_step": (self.UNAVAILABLE_SENTINEL, max_departure),
            "max_charging_power_kw": (0.0, max(max_charge_kw, 1.0)),
            "max_discharging_power_kw": (0.0, max(max_discharge_kw, 1.0)),
            "min_charging_power_kw": (0.0, max(max_min_charge_kw, 1.0)),
            "min_discharging_power_kw": (0.0, max(max_min_discharge_kw, 1.0)),
            "charger_efficiency_ratio": (0.0, 1.0),
            "commanded_power_kw": (-max_abs_power_kw, max_abs_power_kw),
            "applied_power_kw": (-max_abs_power_kw, max_abs_power_kw),
            "hours_until_departure": (self.UNAVAILABLE_SENTINEL, max_departure * step_hours),
            "time_until_departure_ratio": (self.UNAVAILABLE_SENTINEL, 1.0),
            "energy_to_required_soc_kwh": (0.0, max(max_capacity, 1.0)),
            "required_average_power_kw": (0.0, max_theoretical_avg_power),
            "charging_slack_kw": (-max_theoretical_avg_power, max(max_charge_kw, 1.0)),
            "charging_priority_ratio": (0.0, 1.0),
            "connected_ev_soc_min_ratio": (self.UNAVAILABLE_SENTINEL, 1.0),
            "can_charge": (0.0, 1.0),
            "can_discharge": (0.0, 1.0),
            "available_charge_power_kw": (0.0, max(max_charge_kw, 1.0)),
            "available_discharge_power_kw": (0.0, max(max_discharge_kw, 1.0)),
            "available_charge_action_normalized": (0.0, 1.0),
            "available_discharge_action_normalized": (0.0, 1.0),
            "max_deliverable_energy_until_departure_kwh": (0.0, max(max_capacity, max_charge_kw * max_departure * step_hours, 1.0)),
            "departure_energy_margin_kwh": (-max(max_capacity, 1.0), max(max_capacity, max_charge_kw * max_departure * step_hours, 1.0)),
            "departure_feasibility_ratio": (self.UNAVAILABLE_SENTINEL, self.DEPARTURE_FEASIBILITY_MAX),
            "min_required_action_normalized": (0.0, 1.0e6),
            "charge_efficiency_at_max_ratio": (0.0, 1.0),
            "discharge_efficiency_at_max_ratio": (0.0, 1.0),
            "incoming_ev_required_soc_departure": (self.UNAVAILABLE_SENTINEL, 1.0),
            "incoming_ev_departure_time_step": (self.UNAVAILABLE_SENTINEL, max_departure),
            "incoming_ev_hours_until_departure": (self.UNAVAILABLE_SENTINEL, max_departure * step_hours),
            "incoming_ev_time_until_departure_ratio": (self.UNAVAILABLE_SENTINEL, 1.0),
        }

        for j, feature in enumerate(self._charger_features):
            if str(feature).startswith("phase_connection_"):
                feature_low, feature_high = 0.0, 1.0
            else:
                feature_low, feature_high = bounds.get(feature, self._default_bounds_for_feature(feature))
            low[:, j] = feature_low
            high[:, j] = feature_high

        return low, high

    def _ev_observation_bounds(self):
        rows = len(self._ev_ids)
        cols = len(self._ev_features)
        low = np.full((rows, cols), -1.0e6, dtype=np.float32)
        high = np.full((rows, cols), 1.0e6, dtype=np.float32)
        if rows == 0:
            return low, high

        max_capacity = max([self._safe_scalar(ev.battery.capacity, 0.0) for ev in self.env.electric_vehicles] + [0.0])

        bounds = {
            "soc": (self.UNAVAILABLE_SENTINEL, 1.0),
            "soc_min_ratio": (0.0, 1.0),
            "soc_max_ratio": (0.0, 1.0),
            "battery_capacity_kwh": (0.0, max(max_capacity, 1.0)),
            "depth_of_discharge_ratio": (0.0, 1.0),
            "energy_available_kwh": (0.0, max(max_capacity, 1.0)),
            "energy_to_full_kwh": (0.0, max(max_capacity, 1.0)),
        }

        for j, feature in enumerate(self._ev_features):
            feature_low, feature_high = bounds.get(feature, self._default_bounds_for_feature(feature))
            low[:, j] = feature_low
            high[:, j] = feature_high

        return low, high

    def _storage_observation_bounds(self):
        rows = len(self._storage_refs)
        cols = len(self._storage_features)
        low = np.full((rows, cols), -1.0e6, dtype=np.float32)
        high = np.full((rows, cols), 1.0e6, dtype=np.float32)

        if rows == 0:
            return low, high

        step_hours = self._step_hours()
        for ref in self._storage_refs:
            building = self.env.buildings[ref.building_index]
            storage = building.electrical_storage
            capacity = self._safe_scalar(getattr(storage, "capacity", 0.0), 0.0)
            nominal_power = self._safe_scalar(getattr(storage, "nominal_power", 0.0), 0.0)
            energy_limit = max(nominal_power * step_hours, 1.0)
            row = ref.row

            for col, feature in enumerate(self._storage_features):
                feature_low, feature_high = self._default_bounds_for_feature(feature)
                if feature == "soc":
                    feature_low, feature_high = 0.0, 1.0
                elif feature in {"capacity_kwh", "energy_to_full_kwh", "energy_available_kwh"}:
                    feature_low, feature_high = 0.0, max(capacity, 1.0)
                elif feature in {"nominal_power_kw", "max_charge_power_kw", "max_discharge_power_kw"}:
                    feature_low, feature_high = 0.0, max(nominal_power, 1.0)
                elif feature in {"available_charge_power_kw", "available_discharge_power_kw"}:
                    feature_low, feature_high = 0.0, max(nominal_power, 1.0)
                elif feature in {"available_charge_action_normalized", "available_discharge_action_normalized"}:
                    feature_low, feature_high = 0.0, 1.0
                elif feature in {"can_charge", "can_discharge", "charge_headroom_ratio", "discharge_available_ratio", "usable_soc_ratio"}:
                    feature_low, feature_high = 0.0, 1.0
                elif feature == "electricity_consumption_kwh":
                    feature_low, feature_high = -energy_limit, energy_limit
                elif feature in {"efficiency_ratio", "soc_min_ratio"}:
                    feature_low, feature_high = 0.0, 1.0
                elif str(feature).startswith("phase_connection_"):
                    feature_low, feature_high = 0.0, 1.0
                low[row, col] = feature_low
                high[row, col] = feature_high

        return low, high

    def _pv_observation_bounds(self):
        rows = len(self._pv_refs)
        cols = len(self._pv_features)
        low = np.full((rows, cols), -1.0e6, dtype=np.float32)
        high = np.full((rows, cols), 1.0e6, dtype=np.float32)
        if rows == 0:
            return low, high

        step_hours = self._step_hours()
        for ref in self._pv_refs:
            building = self.env.buildings[ref.building_index]
            installed_power = self._safe_scalar(getattr(building.pv, "nominal_power", 0.0), 0.0)
            max_generation_energy = installed_power * step_hours
            try:
                sim_solar = building._pv_generation_to_control_step(
                    building.energy_simulation.__getattr__(
                        "solar_generation",
                        start_time_step=building.episode_tracker.simulation_start_time_step,
                        end_time_step=building.episode_tracker.simulation_end_time_step,
                    )
                )
                peak_energy = float(np.nanmax(np.abs(sim_solar)))
                if np.isfinite(peak_energy):
                    max_generation_energy = max(max_generation_energy, peak_energy)
            except Exception:
                try:
                    peak_energy = float(np.nanmax(np.abs(building.solar_generation)))
                    if np.isfinite(peak_energy):
                        max_generation_energy = max(max_generation_energy, peak_energy)
                except Exception:
                    pass
            max_generation_power = max(installed_power, max_generation_energy / step_hours)
            row = ref.row
            for col, feature in enumerate(self._pv_features):
                if feature == "generation_power_kw":
                    low[row, col], high[row, col] = 0.0, max(max_generation_power, 1.0)
                elif feature == "installed_power_kw":
                    low[row, col], high[row, col] = 0.0, max(installed_power, 1.0)
                elif feature == "generation_capacity_factor_ratio":
                    high_ratio = max_generation_power / installed_power if installed_power > 0.0 else 1.0
                    low[row, col], high[row, col] = 0.0, max(high_ratio, 1.0)
                else:
                    low[row, col], high[row, col] = self._default_bounds_for_feature(feature)
        return low, high

    def _deferrable_appliance_observation_bounds(self):
        rows = len(self._deferrable_appliance_refs)
        cols = len(self._deferrable_appliance_features)
        low = np.full((rows, cols), -1.0e6, dtype=np.float32)
        high = np.full((rows, cols), 1.0e6, dtype=np.float32)
        if rows == 0:
            return low, high

        max_time_step = self._deferrable_time_high_limit()
        max_energy = 1.0
        max_duration = 1.0
        max_power = 1.0
        for ref in self._deferrable_appliance_refs:
            appliance = self._deferrable_appliance_by_building_and_id.get((ref.building_index, ref.appliance_id))
            if appliance is None:
                continue
            for cycle in appliance.deferrable_appliance_simulation.flexibility_schedule:
                max_energy = max(max_energy, float(cycle.get('total_energy_kwh', 0.0)))
                max_duration = max(max_duration, float(cycle.get('duration_steps', 0.0)))
                for time_key in ('earliest_start_time_step', 'latest_start_time_step', 'deadline_time_step'):
                    max_time_step = max(max_time_step, float(cycle.get(time_key, -1.0)))
                profile = np.array(cycle.get('load_profile', []), dtype='float64')
                if profile.size > 0:
                    max_power = max(max_power, float(np.nanmax(profile)) / self._step_hours())
        max_power = max_power + 1.0e-6

        bounds = {
            "pending": (0.0, 1.0),
            "running": (0.0, 1.0),
            "can_start": (0.0, 1.0),
            "deadline_missed": (0.0, 1.0),
            "hours_until_earliest_start": (self.UNAVAILABLE_SENTINEL, max_time_step * self._step_hours()),
            "hours_until_latest_start": (self.UNAVAILABLE_SENTINEL, max_time_step * self._step_hours()),
            "hours_until_deadline": (self.UNAVAILABLE_SENTINEL, max_time_step * self._step_hours()),
            "start_window_width_hours": (0.0, max_time_step * self._step_hours()),
            "slack_steps": (self.UNAVAILABLE_SENTINEL, max_time_step),
            "urgency_ratio": (self.UNAVAILABLE_SENTINEL, 1.0),
            "cycle_duration_steps": (0.0, max_duration),
            "remaining_duration_steps": (0.0, max_duration),
            "cycle_energy_kwh": (0.0, max_energy),
            "remaining_energy_kwh": (0.0, max_energy),
            "current_step_power_kw": (0.0, max_power),
            "start_power_kw": (0.0, max_power),
            "cycle_average_power_kw": (0.0, max_power),
            "cycle_peak_power_kw": (0.0, max_power),
            "priority": (0.0, 1.0),
            "must_run": (0.0, 1.0),
            "must_start_now": (0.0, 1.0),
        }
        for j, feature in enumerate(self._deferrable_appliance_features):
            feature_low, feature_high = bounds.get(feature, self._default_bounds_for_feature(feature))
            low[:, j] = feature_low
            high[:, j] = feature_high
        return low, high

    def _building_action_bounds(self):
        rows = len(self._building_ids)
        cols = len(self._building_action_features)
        low = np.zeros((rows, cols), dtype=np.float32)
        high = np.zeros((rows, cols), dtype=np.float32)
        for i, building in enumerate(self.env.buildings):
            for action_name, a_low, a_high in zip(building.active_actions, building.action_space.low, building.action_space.high):
                col = self._building_action_col_by_name.get(action_name)
                if col is None:
                    continue
                low[i, col] = float(a_low)
                high[i, col] = float(a_high)
        return low, high

    def _charger_action_bounds(self):
        rows = len(self._charger_refs)
        cols = len(self._charger_action_features)
        low = np.zeros((rows, cols), dtype=np.float32)
        high = np.zeros((rows, cols), dtype=np.float32)
        if cols == 0:
            return low, high

        for ref in self._charger_refs:
            building = self.env.buildings[ref.building_index]
            for action_name, a_low, a_high in zip(building.active_actions, building.action_space.low, building.action_space.high):
                expected = f"electric_vehicle_storage_{ref.charger_id}"
                if action_name == expected:
                    low[ref.row, 0] = float(a_low)
                    high[ref.row, 0] = float(a_high)
                    break

        return low, high

    def _deferrable_appliance_action_bounds(self):
        rows = len(self._deferrable_appliance_refs)
        cols = len(self._deferrable_appliance_action_features)
        low = np.zeros((rows, cols), dtype=np.float32)
        high = np.zeros((rows, cols), dtype=np.float32)
        if cols == 0:
            return low, high

        for ref in self._deferrable_appliance_refs:
            building = self.env.buildings[ref.building_index]
            expected = f"deferrable_appliance_{ref.appliance_id}"
            for action_name, a_low, a_high in zip(building.active_actions, building.action_space.low, building.action_space.high):
                if action_name == expected:
                    low[ref.row, 0] = float(a_low)
                    high[ref.row, 0] = float(a_high)
                    break

        return low, high

    def _ensure_initialized(self):
        if not self._initialized:
            self.reset()
            return

        current_topology_version = int(getattr(self.env, 'topology_version', 0))
        if current_topology_version != self._layout_topology_version:
            self.reset()

    def _soc_max(self, battery) -> float:
        """Upper SOC limit: InventoryBattery declares `max_soc`; a Battery charges to 1."""

        return self._safe_scalar(getattr(battery, "max_soc", 1.0), 1.0)

    def _lowest_charge_conversion(self) -> float:
        """Lowest charger efficiency times lowest EV battery one-way efficiency in the environment."""

        def lowest(value: float, curve) -> float:
            values = [self._safe_scalar(value, 1.0)]
            if curve is not None and np.size(curve) > 0:
                values.append(float(np.nanmin(np.asarray(curve, dtype=float)[1])))
            return float(np.clip(min(values), 1.0e-6, 1.0))

        chargers = [
            lowest(getattr(charger, "efficiency", 1.0), getattr(charger, "charge_efficiency_curve", None))
            for building in self.env.buildings
            for charger in (building.electric_vehicle_chargers or [])
        ]
        batteries = [
            lowest(getattr(ev.battery, "efficiency", 1.0), getattr(ev.battery, "power_efficiency_curve", None)) ** 0.5
            for ev in self.env.electric_vehicles
        ]
        return min(chargers + [1.0]) * min(batteries + [1.0])

    def _storage_limit_one_way_efficiency(
        self, storage, max_power_kw: float, energy_kwh: float, step_hours: float, *, charging: bool, fallback: float,
    ) -> float:
        """One-way efficiency of `storage` at the power it applies to a full-power request.

        The request is limited by `max_power_kw` and by the stored `energy_kwh` it can take (charging) or give
        (discharging). As :py:meth:`citylearn.energy_model.Battery.charge` does, the efficiency curve is read
        twice: at the power limit, then at the limited power. Storage without a curve keeps `fallback`.
        """

        declared = self._declared_one_way_efficiency(storage, charging)
        if declared is not None:
            return declared
        if not callable(getattr(storage, "get_current_efficiency", None)):
            return fallback

        step_hours = max(self._safe_scalar(step_hours, 1.0), 1.0e-12)
        max_energy = max(self._safe_scalar(max_power_kw, 0.0), 0.0) * step_hours
        energy_kwh = max(self._safe_scalar(energy_kwh, 0.0), 0.0)
        limited = max_energy
        one_way = fallback
        for _ in range(2):
            efficiency = self._safe_scalar(storage.get_current_efficiency(limited / step_hours), np.nan)
            if not isfinite(efficiency) or efficiency <= 0.0:
                return fallback
            one_way = self._one_way_from_round_trip(efficiency)
            limited = min(max_energy, energy_kwh / one_way if charging else energy_kwh * one_way)
        return one_way

    @staticmethod
    def _clip_efficiency(value: float) -> float:
        """`value` clipped to [1e-6, 1] for a finite float, as `float(np.clip(value, 1.0e-6, 1.0))` (#495).

        NumPy's clip keeps the bound when it equals the value (`max(a, b)` is `a if a > b else b`); Python's `max`
        and `min` keep their first argument on ties, so the bounds come first.
        """

        return min(1.0, max(1.0e-6, value))

    @classmethod
    def _one_way_from_round_trip(cls, efficiency: float) -> float:
        """`float(np.clip(efficiency, 1.0e-6, 1.0) ** 0.5)` for a finite float, with the same float64 power."""

        return float(np.float64(cls._clip_efficiency(efficiency)) ** 0.5)

    def _declared_one_way_efficiency(self, battery, charging: bool) -> Optional[float]:
        """The one-way efficiency a battery declares per direction (`InventoryBattery`), else None."""

        value = getattr(battery, "charging_efficiency" if charging else "discharging_efficiency", None)
        if value is None:
            return None
        value = self._safe_scalar(value, np.nan)
        return self._clip_efficiency(value) if isfinite(value) and value > 0.0 else None

    def _battery_one_way_efficiency(self, battery, power_kw: float, charging: bool = True) -> float:
        """One-way efficiency of `battery` at terminal power `power_kw`: the square root of its round-trip curve."""

        declared = self._declared_one_way_efficiency(battery, charging)
        if declared is not None:
            return declared
        fallback = self._safe_scalar(getattr(battery, "one_way_efficiency", 1.0), 1.0)
        get_current_efficiency = getattr(battery, "get_current_efficiency", None)
        if not callable(get_current_efficiency):
            return self._clip_efficiency(fallback)
        efficiency = self._safe_scalar(get_current_efficiency(max(self._safe_scalar(power_kw, 0.0), 0.0)), np.nan)
        if not isfinite(efficiency) or efficiency <= 0.0:
            return self._clip_efficiency(fallback)
        return self._one_way_from_round_trip(efficiency)

    @staticmethod
    def _is_zero_based_departure_countdown(simulation) -> bool:
        """Return True when a charger schedule uses 0-based departure countdowns (0 on the last connected step)."""
        if simulation is None:
            return False
        states = getattr(simulation, "_electric_vehicle_charger_state", None)
        departures = getattr(simulation, "_electric_vehicle_departure_time", None)
        if states is None or departures is None:
            states = getattr(simulation, "electric_vehicle_charger_state", ())
            departures = getattr(simulation, "electric_vehicle_departure_time", ())
        states_arr = np.asarray(states, dtype=float)
        dep_arr = np.asarray(departures, dtype=float)
        n = min(states_arr.size, dep_arr.size)
        if n <= 0:
            return False
        states_arr = states_arr[:n]
        dep_arr = dep_arr[:n]
        valid = (states_arr == 1.0) & np.isfinite(dep_arr) & (dep_arr >= 0.0)
        return bool(np.any(valid) and np.any(dep_arr[valid] <= 1.0e-9))

    def _current_storage_soc(self, storage, endogenous_t: int, fallback: float = 0.0) -> float:
        """Current post-standby storage SOC matching ``storage.energy_init`` and ``get_max_input_power()``."""
        term_soc = getattr(storage, "_terminal_observation_soc", None)
        if term_soc is not None and int(getattr(self.env, "time_step", -1)) == term_soc[0]:
            return self._safe_scalar(term_soc[1], fallback)
        soc_series = getattr(storage, "soc", None)
        if soc_series is None or len(soc_series) == 0:
            return fallback
        storage_t = getattr(storage, "time_step", None)
        if storage_t is not None:
            idx = int(storage_t)
            initialized = getattr(storage, "_StorageDevice__soc_initialized", None)
            if initialized is not None and 0 < idx < len(initialized) and not initialized[idx]:
                idx -= 1
            if 0 <= idx < len(soc_series):
                return self._safe_scalar(soc_series[idx], fallback)
        return self._safe_index(soc_series, endogenous_t, fallback)

    def _energy_to_full_kwh(self, battery, soc: float, capacity: float, energy_to_full: float) -> float:
        """Cap the nominal `energy_to_full` at the energy `battery` still accepts after capacity fade.

        `Battery.charge` stops at `degraded_capacity`, which fade lowers below `capacity` while the SOC
        stays relative to `capacity`, so a faded battery is full below `_soc_max`. Where the SOC limit
        binds first, the nominal value is returned unchanged. Uses the same float32 ULP guard as
        :py:meth:`citylearn.energy_model.Battery._limit_charge_energy`.
        """

        degraded_capacity = getattr(battery, "degraded_capacity", None)
        if degraded_capacity is None:
            return energy_to_full
        degraded_capacity = max(self._safe_scalar(degraded_capacity, capacity), 0.0)
        soc_max = self._soc_max(battery)
        if degraded_capacity >= soc_max * capacity:
            if energy_to_full <= 1.0e-4 * capacity and float(np.float32(soc_max)) <= float(np.float32(soc)):
                return 0.0
            return energy_to_full
        remaining = degraded_capacity - soc * capacity
        if remaining <= 0.0:
            return 0.0
        if remaining <= 1.0e-4 * capacity:
            cap_denom = max(float(capacity), 1.0e-9)
            if float(np.float32(degraded_capacity / cap_denom)) <= float(np.float32(soc)):
                return 0.0
        return remaining

    @staticmethod
    def _action_scalar(value: Any, default: float = 0.0) -> float:
        """Read an action override; reject non-numeric values, booleans, NaN and inf."""

        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"Action value {value!r} must be a finite number.")
        try:
            return float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Action value {value!r} must be a finite number.") from exc

    @staticmethod
    def _safe_scalar(value: Any, default: float = 0.0) -> float:
        try:
            scalar = float(value)
        except (TypeError, ValueError):
            return float(default)
        if not isfinite(scalar):
            return float(default)
        return scalar

    @classmethod
    def _safe_index(cls, values: Any, index: int, default: float = 0.0) -> float:
        try:
            return cls._safe_scalar(values[index], default)
        except Exception:
            return float(default)

    @staticmethod
    def _fill_obs_row_from_mapping(row: np.ndarray, feature_names: Sequence[str], values: Mapping[str, Any]) -> None:
        if len(feature_names) == 0:
            return

        for index, name in enumerate(feature_names):
            try:
                row[index] = values.get(name, 0.0)
            except (TypeError, ValueError):
                row[index] = 0.0

        np.nan_to_num(row, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    @classmethod
    def _set_obs_value(
        cls,
        row: np.ndarray,
        feature_cols: Mapping[str, int],
        name: str,
        value: Any,
        default: float = 0.0,
    ) -> None:
        col = feature_cols.get(name)
        if col is None:
            return

        try:
            row[col] = value
        except (TypeError, ValueError):
            row[col] = default

    @classmethod
    def _fill_obs_row_sparse(
        cls,
        row: np.ndarray,
        feature_cols: Mapping[str, int],
        values: Mapping[str, Any],
    ) -> None:
        # The same writes as one `_set_obs_value` call per item (names outside the table are skipped, a value the
        # table cannot take is written as 0.0), in one loop without a method call per value (#495).
        get = feature_cols.get
        for name, value in values.items():
            col = get(name)
            if col is None:
                continue
            try:
                row[col] = value
            except (TypeError, ValueError):
                row[col] = 0.0

    @staticmethod
    def _to_2d_array(value: Any, *, rows: int, cols: int) -> Optional[np.ndarray]:
        if value is None:
            return None
        raw_arr = np.asarray(value)
        if raw_arr.dtype.kind == "b":
            raise ValueError("Entity action tables must contain finite numeric values, not booleans.")
        try:
            arr64 = np.asarray(raw_arr, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("Entity action tables must contain finite numeric values.") from exc
        if arr64.ndim == 1 and cols > 0 and arr64.shape[0] == cols and rows == 1:
            arr64 = arr64.reshape(1, cols)
        if arr64.ndim != 2:
            raise AssertionError("Entity action tables must be 2D arrays.")
        if arr64.shape[0] != rows or arr64.shape[1] != cols:
            raise AssertionError(f"Entity action table shape mismatch: expected ({rows}, {cols}) got {arr64.shape}.")
        if not np.all(np.isfinite(arr64)):
            raise ValueError("Entity action tables must be finite.")
        return np.clip(arr64, -1.0e30, 1.0e30).astype(np.float32)

    @staticmethod
    def _has_electrical_storage(building) -> bool:
        storage = getattr(building, "electrical_storage", None)
        if storage is None:
            return False
        capacity = float(getattr(storage, "capacity", 0.0))
        nominal_power = float(getattr(storage, "nominal_power", 0.0))
        return capacity > 0.0 and nominal_power > 0.0

    @staticmethod
    def _has_pv_asset(building) -> bool:
        pv = getattr(building, "pv", None)
        if pv is None:
            return False
        nominal_power = float(getattr(pv, "nominal_power", 0.0))
        return nominal_power > 0.0

    @staticmethod
    def _is_entity_specific_observation(name: str) -> bool:
        key = str(name)
        return (
            key.startswith("electric_vehicle_charger_")
            or key.startswith("connected_electric_vehicle_at_charger_")
            or key.startswith("incoming_electric_vehicle_at_charger_")
            or key.startswith("charging_phase_one_hot_")
            or (key.startswith("deferrable_appliance_") and key != "deferrable_appliance_electricity_consumption")
            or key in {
                "market_cleared_price",
                "market_cleared_quantity_kwh",
                "market_cleared_volume_kwh",
                "market_next_grid_import_price",
                "market_next_grid_export_price",
                "market_last_clearing_price",
                "market_last_clearing_volume_kwh",
            }
        )

    @staticmethod
    def _is_flat_like(actions: Any) -> bool:
        if isinstance(actions, np.ndarray):
            return True
        if isinstance(actions, (list, tuple)):
            if len(actions) == 0:
                return True
            first = actions[0]
            return np.isscalar(first) or isinstance(first, (list, tuple, np.ndarray))
        return False
