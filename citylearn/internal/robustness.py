# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

from gymnasium import spaces
import numpy as np
import pandas as pd

from citylearn.utilities import parse_bool
from citylearn.internal.actions import zero_building_action_kwargs
from citylearn.internal.robustness_history import RobustnessHistory
from citylearn.internal.temporal import PARQUET_SUFFIXES

if TYPE_CHECKING:
    from citylearn.citylearn import CityLearnEnv


REQUIRED_EVENT_COLUMNS = {
    "event_id",
    "module",
    "target_type",
    "target_id",
    "target_feature",
    "start_time_step",
    "end_time_step",
    "mode",
}


@dataclass(frozen=True)
class RobustnessEvent:
    """Canonical robustness event loaded from a dataset file."""

    event_id: str
    module: str
    target_type: str
    target_id: str
    target_feature: str
    start_time_step: int
    end_time_step: int
    mode: str
    event_domain: str
    value: Optional[float]
    std: Optional[float]
    min_value: Optional[float]
    max_value: Optional[float]
    replacement_value: Optional[float]
    delay_steps: int
    order: int


class CityLearnRobustnessService:
    """Dataset-driven robustness perturbations for observations, actions and asset availability."""

    DEFAULT_MISSING_REPLACEMENT_VALUE = -9999.0
    UNAVAILABLE_SENTINEL = -1.0
    _SENTINEL_TOLERANCE = 1.0e-6
    _SENTINEL_PRESERVING_MODES = frozenset({"noise", "bias", "clip"})
    _ENTITY_SENTINEL_OBSERVATIONS = {
        "ev": frozenset({"soc"}),
        "charger": frozenset({
            "connected_ev_soc",
            "connected_ev_required_soc_departure",
            "connected_ev_battery_capacity_kwh",
            "connected_ev_departure_time_step",
            "connected_ev_soc_min_ratio",
            "hours_until_departure",
            "time_until_departure_ratio",
            "departure_feasibility_ratio",
            "incoming_ev_estimated_soc_arrival",
            "incoming_ev_estimated_arrival_time_step",
            "incoming_ev_required_soc_departure",
            "incoming_ev_departure_time_step",
            "incoming_ev_hours_until_departure",
            "incoming_ev_time_until_departure_ratio",
            "time_since_last_nonzero_action_hours",
        }),
        "storage": frozenset({"time_since_last_nonzero_action_hours"}),
        "deferrable_appliance": frozenset({
            "hours_until_earliest_start",
            "hours_until_latest_start",
            "hours_until_deadline",
            "slack_steps",
            "slack_ratio",
            "urgency_ratio",
            "earliest_start_time_step",
            "latest_start_time_step",
            "deadline_time_step",
            "cycle_peak_step_offset_ratio",
        }),
    }
    _FLAT_EV_SENTINEL_PREFIXES = (
        "connected_electric_vehicle_at_charger_",
        "incoming_electric_vehicle_at_charger_",
    )
    _FLAT_DEFERRABLE_SENTINEL_SUFFIXES = (
        "_earliest_start_time_step",
        "_latest_start_time_step",
        "_deadline_time_step",
        "_hours_until_earliest_start",
        "_hours_until_latest_start",
        "_hours_until_deadline",
        "_slack_steps",
        "_slack_ratio",
        "_urgency_ratio",
        "_cycle_peak_step_offset_ratio",
    )
    MODULE_ALIASES = {
        "observation": "observations",
        "forecast": "forecasts",
        "action": "actions",
        "asset": "assets",
    }
    VALID_MODES = {
        "observation": {"missing", "noise", "bias", "stuck", "clip"},
        "forecast": {"missing", "noise", "bias", "stuck", "clip"},
        "action": {"dropout", "noise", "bias", "stuck", "delay", "clip"},
        "asset": {"unavailable"},
    }
    VALID_TARGET_TYPES = {
        "district",
        "building",
        "storage",
        "charger",
        "ev",
        "pv",
        "deferrable_appliance",
    }
    VALID_EVENT_DOMAINS = {
        "ASSET_CONNECTION",
        "ASSET_AVAILABILITY",
        "SENSOR_CHANNEL",
        "ACTUATOR_CHANNEL",
        "COMMUNICATION_LINK",
        "VALUE_QUALITY",
    }
    TELEMETRY_FEATURES = {"telemetry", "both", "*"}
    CONTROL_FEATURES = {"control", "both", "*"}
    KPI_KEYS = (
        "robustness_events_count",
        "robustness_active_time_step_count",
        "robustness_observation_corruption_count",
        "robustness_forecast_corruption_count",
        "robustness_action_corruption_count",
        "robustness_asset_unavailable_time_step_count",
        "robustness_missing_observation_count",
        "robustness_action_dropout_count",
    )

    def __init__(self, env: "CityLearnEnv"):
        self.env = env
        self.enabled = False
        self.events_file: Optional[str] = None
        self.random_seed = 0
        self.missing_replacement_value = self.DEFAULT_MISSING_REPLACEMENT_VALUE
        self.modules_enabled: Dict[str, bool] = {
            "observations": False,
            "forecasts": False,
            "actions": False,
            "assets": False,
        }
        self._events: List[RobustnessEvent] = []
        self._cursor = 0
        self._active_cache_step: Optional[int] = None
        self._active_cache: List[RobustnessEvent] = []
        self._history = RobustnessHistory()
        self._stuck_values: Dict[Tuple[str, str], float] = {}
        # Stuck values of entity_observation_view(), kept apart from the env's own.
        self._view_stuck_values: Dict[Tuple[str, str], float] = {}
        self._action_history: Dict[str, List[Tuple[int, float]]] = {}
        self._applied_action_history: Dict[str, List[Tuple[int, float]]] = {}
        self._flat_layout_cache = None
        self._validated_layout_signature = None
        self._declared_target_validator = None
        self._observation_contract_cache = None
        self._observed_steps = set()
        self._max_delay_steps = 1
        self._configure()

    @property
    def events(self) -> Sequence[RobustnessEvent]:
        return tuple(self._events)

    @property
    def history(self) -> Mapping[int, Mapping[str, Any]]:
        return {key: self._public_record(value) for key, value in sorted(self._history.items())}

    def iter_history(self, start=None, stop=None):
        """Yield detached public records in [start, stop), without a full copy."""
        for step in sorted(self._history):
            if (start is None or step >= start) and (stop is None or step < stop):
                yield step, deepcopy(self._public_record(self._history[step]))

    def history_window(self, start=None, stop=None):
        """Return a detached public snapshot of the requested step window."""
        return dict(self.iter_history(start, stop))

    def initialize(self):
        """Load event definitions after `env.root_directory` is available."""
        from citylearn.internal.observation_contract import configuration
        configuration(self.env)
        top_contract = self.env.schema.get("agent_observation_contract") if isinstance(self.env.schema, Mapping) else None
        if top_contract is not None and not isinstance(top_contract, Mapping):
            raise ValueError("agent_observation_contract must be a mapping.")

        if not self.enabled:
            self._events = []
            return

        if not self.events_file:
            raise ValueError("robustness.events_file is required when robustness.enabled=true.")

        path = Path(str(self.events_file)).expanduser()
        if not path.is_absolute():
            path = Path(str(getattr(self.env, "root_directory", "") or "")) / path

        if not path.is_file():
            raise FileNotFoundError(f"robustness.events_file does not exist: {path}")

        suffix = path.suffix.lower()
        if suffix in PARQUET_SUFFIXES:
            frame = pd.read_parquet(path)
        elif suffix in {".csv", ".txt"}:
            # Preserve explicit "nan"/"inf" parameters for validation; only
            # empty fields represent omitted CSV parameters.
            frame = pd.read_csv(path, keep_default_na=False)
        else:
            raise ValueError("robustness.events_file must be a CSV or Parquet file.")

        self._events = self._parse_events(frame)
        self._max_delay_steps = max((event.delay_steps for event in self._events), default=1)

    def reset(self):
        """Reset episode-local state without reloading event definitions."""

        if (self.env.schema.get('robustness') or {}).get('random_seed') is None:
            self.random_seed = int(self.env.random_seed)
        self._cursor = 0
        self._active_cache_step = None
        self._active_cache = []
        self._history = RobustnessHistory()
        self._stuck_values = {}
        self._view_stuck_values = {}
        self._action_history = {}
        self._applied_action_history = {}
        self._flat_layout_cache = None
        self._validated_layout_signature = None
        self._declared_target_validator = None
        self._observation_contract_cache = None
        self._observed_steps = set()

    def get_metadata(self) -> Mapping[str, Any]:
        from citylearn.internal.observation_contract import configuration
        from citylearn.internal.robustness_audit import metadata as audit_metadata
        return {
            'agent_observation_contract': configuration(self.env),
            'counter_contract': audit_metadata(),
            "enabled": bool(self.enabled),
            "events_file": self.events_file,
            "random_seed": int(self.random_seed),
            "missing_replacement_value": float(self.missing_replacement_value),
            "modules": {
                key: {"enabled": bool(value)}
                for key, value in self.modules_enabled.items()
            },
            "event_count": int(len(self._events)),
        }

    def observation_values(self) -> Mapping[str, float]:
        """Return entity robustness bundle values for the district table."""

        if not self.enabled:
            return self._zero_observation_values()

        current_step = self._global_time_step()
        previous = self._counts_for_step(current_step - 1)
        active = [event for event in self._active_events(current_step) if self._module_enabled(event.module)]
        active_asset_count = sum(1 for event in active if event.module == "asset")

        return {
            "robustness_active": 1.0 if active else 0.0,
            "robustness_observation_corruption_count_previous": float(previous["observation"]),
            "robustness_forecast_corruption_count_previous": float(previous["forecast"]),
            "robustness_action_corruption_count_previous": float(previous["action"]),
            "robustness_asset_unavailable_count": float(active_asset_count),
        }

    def observation_meta(self, *, current_step: Optional[int] = None) -> Mapping[str, Any]:
        step = self._global_time_step() if current_step is None else int(current_step)
        active = [event for event in self._active_events(step) if self._module_enabled(event.module)]
        counts = self._counts_for_step(step)
        return {
            "enabled": bool(self.enabled),
            "active_event_ids": [event.event_id for event in active],
            "active_modules": sorted({event.module for event in active}),
            "applied_event_ids": sorted(self._history.get(step, {}).get("event_ids", set())),
            "last_step_counts": {
                "observation": counts["observation"],
                "forecast": counts["forecast"],
                "action": counts["action"],
                "asset": counts["asset"],
                "missing_observation": counts["missing"],
                "action_dropout": counts["dropout"],
            },
        }

    def runtime_status(self, *, current_step: Optional[int] = None) -> Mapping[str, Any]:
        """Return raw runtime evidence without deriving TI-MARL health.

        ``fault_mode`` is deliberately preserved as the simulator cause.  The
        consumer decides whether the same evidence is healthy, degraded,
        stale, missing or failed for its own semantic contract.
        """

        step = self._global_time_step() if current_step is None else int(current_step)
        active = [
            event
            for event in self._active_events(step)
            if self._module_enabled(event.module)
        ]
        payload: Dict[str, Any] = {
            "version": "runtime_status_v1",
            "emits_health_state": False,
            "active_events": [self._runtime_event_record(event, step) for event in active],
            "asset_connections": [],
            "asset_availability": [],
            "sensor_channels": [],
            "actuator_channels": [],
            "communication_links": [],
            "value_quality": [],
        }
        collection_by_domain = {
            "ASSET_AVAILABILITY": "asset_availability",
            "SENSOR_CHANNEL": "sensor_channels",
            "ACTUATOR_CHANNEL": "actuator_channels",
            "COMMUNICATION_LINK": "communication_links",
            "VALUE_QUALITY": "value_quality",
        }
        for event in active:
            collection = collection_by_domain.get(event.event_domain)
            if collection is None:
                # ASSET_CONNECTION is represented from actual entity relations
                # by the entity-interface service, not inferred from a fault.
                continue
            payload[collection].extend(self._resolved_runtime_status_records(event, step))

        for key in collection_by_domain.values():
            payload[key].sort(
                key=lambda row: (
                    str(row.get("target_type", "")),
                    str(row.get("target_id", "")),
                    str(row.get("target_feature", "")),
                    str(row.get("event_id", "")),
                )
            )
        return payload

    def apply_observations(self, observations: Any) -> Any:
        from citylearn.internal.observation_contract import apply
        if self.enabled:
            self._observed_steps.add(self._global_time_step())
        return apply(self, self._apply_observation_events(observations))

    def entity_observation_view(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Apply this step's observation events to an entity payload in place, without recording them.

        The flat interface corrupts only the flat vectors. Consumers that read
        entity observations under the flat interface (the rule-based baselines)
        get the values the entity interface returns for the same step. Noise
        is a function of the seed, event, step and target, so nothing is drawn
        from a random stream. Stuck values are kept apart from the env's own and
        no application is recorded, so the env's observations, robustness
        history and KPIs do not change.
        """

        if not self.enabled:
            return payload
        step = self._global_time_step()
        active = self._active_observation_events(step)
        if active:
            self._apply_entity_observation_events(
                payload, active, step, record=False, stuck_values=self._view_stuck_values
            )
        return payload

    def _active_observation_events(self, step: int) -> List[RobustnessEvent]:
        return [
            event for event in self._active_events(step)
            if self._module_enabled(event.module)
            and (
                event.module in {"observation", "forecast"}
                or (event.module == "asset" and event.target_feature in self.TELEMETRY_FEATURES)
            )
        ]

    def _apply_observation_events(self, observations: Any) -> Any:
        """Apply observation/forecast/telemetry events to the agent-facing payload."""

        if not self.enabled:
            return observations

        step = self._global_time_step()
        active = self._active_observation_events(step)

        if not active:
            return observations

        if getattr(self.env, "interface", "flat") == "entity" and isinstance(observations, Mapping):
            self._apply_entity_observation_events(observations, active, step)
            meta = observations.setdefault("meta", {})
            if isinstance(meta, dict):
                meta["robustness"] = self.observation_meta(current_step=step)
            return observations

        self._apply_flat_observation_events(observations, active, step)
        return observations

    def apply_actions(self, parsed_actions: Sequence[Mapping[str, Any]]) -> Sequence[Mapping[str, Any]]:
        """Apply action-channel and asset-control events to parsed action dictionaries."""

        if not self.enabled:
            return parsed_actions

        step = self._global_time_step()
        active = [
            event for event in self._active_events(step)
            if self._module_enabled(event.module)
            and (
                event.module == "action"
                or (event.module == "asset" and event.target_feature in self.CONTROL_FEATURES)
            )
        ]
        actions_module_enabled = self._module_enabled("action")
        delay_events = (
            [
                event for event in self._events
                if event.module == "action" and event.mode == "delay"
            ]
            if actions_module_enabled
            else []
        )
        hold_events = (
            [
                event for event in self._events
                if event.module == "action" and event.mode in {"dropout", "stuck"}
            ]
            if actions_module_enabled
            else []
        )

        if not active and not delay_events and not hold_events:
            return parsed_actions

        if not active:
            descriptors = self._action_descriptors(parsed_actions)
            for descriptor in descriptors:
                if delay_events and any(self._action_event_matches(event, descriptor) for event in delay_events):
                    self._append_action_history(descriptor["target_key"], step, descriptor["get"]())
                if hold_events and any(self._action_event_matches(event, descriptor) for event in hold_events):
                    self._record_applied_action(
                        descriptor["target_key"],
                        step,
                        self._clip_descriptor_action(descriptor, descriptor["get"]()),
                    )
            return parsed_actions

        actions = deepcopy(parsed_actions)
        descriptors = self._action_descriptors(actions)

        if delay_events:
            for descriptor in descriptors:
                if any(self._action_event_matches(event, descriptor) for event in delay_events):
                    self._append_action_history(descriptor["target_key"], step, descriptor["get"]())

        # Channel transforms keep file order (e.g. bias then clip). Asset
        # availability is a final control constraint, never a transform that
        # a later channel event can undo.
        channel_events = [event for event in active if event.module == "action"]
        availability_events = [event for event in active if event.module == "asset"]
        dropped_targets = set()
        unavailable_targets = set()
        for event in channel_events + availability_events:
            for descriptor in descriptors:
                if event.module == "asset":
                    if not self._asset_control_event_matches(event, descriptor):
                        continue
                    descriptor["set"](0.0)
                    unavailable_targets.add(descriptor["target_key"])
                    self._record_application(event, "action", descriptor, mode="dropout")
                    self._record_application(event, "asset", descriptor, mode="unavailable")
                    continue

                if not self._action_event_matches(event, descriptor):
                    continue

                original = descriptor["get"]()
                updated = self._apply_action_value(event, original, descriptor["target_key"], step)
                descriptor["set"](updated)
                if event.mode == "dropout":
                    dropped_targets.add(descriptor["target_key"])
                mode = "dropout" if event.mode == "dropout" else event.mode
                self._record_application(event, "action", descriptor, mode=mode)

        # A PV array has no agent action; an unavailable control port takes it
        # out of service, so it produces nothing during this step.
        for event in availability_events:
            for building, descriptor in self._pv_outage_targets(event):
                building._set_pv_out_of_service(building.time_step)
                self._record_application(event, "asset", descriptor, mode="unavailable")

        if hold_events:
            for descriptor in descriptors:
                target_key = descriptor["target_key"]
                if (
                    (target_key not in dropped_targets or target_key in unavailable_targets)
                    and any(self._action_event_matches(event, descriptor) for event in hold_events)
                ):
                    self._record_applied_action(
                        target_key,
                        step,
                        self._clip_descriptor_action(descriptor, descriptor["get"]()),
                    )

        return actions

    def adjust_observation_space(self, observation_space: Any) -> Any:
        """Describe configured corruptions without changing sensor values."""

        from citylearn.internal.observation_contract import configuration
        contract = configuration(self.env)
        if contract['mode'] == 'hidden_faults':
            return self._adjust_space_bounds(observation_space, -np.inf, np.inf)
        if not self.enabled:
            return observation_space
        from citylearn.internal.robustness_spaces import adjusted_space
        return adjusted_space(self, observation_space)

    def adjust_normalized_observation_space(self, observation_space: Any) -> Any:
        """Describe configured telemetry corruptions in normalized flat observation coordinates."""

        if not self.enabled:
            return observation_space
        from citylearn.internal.robustness_spaces import adjusted_normalized_space
        return adjusted_normalized_space(self, observation_space)

    @contextmanager
    def events_disabled(self):
        """Disable the events for a moment, for example to read the spaces that the environment has without them."""

        enabled = self.enabled
        self.enabled = False

        try:
            yield
        finally:
            self.enabled = enabled

    def audit_summary(self):
        from citylearn.internal.robustness_audit import summary
        return summary(self)

    def _target_validator(self):
        if self._declared_target_validator is None:
            from citylearn.internal.robustness_targets import declared_target_view
            self._declared_target_validator = declared_target_view(self)
        return self._declared_target_validator

    def summarize(self, building_names: Sequence[str], *, executed_only: bool = False) -> Tuple[Mapping[str, Mapping[str, float]], Mapping[str, float]]:
        return self._history.summary(
            [str(name) for name in building_names],
            executed_before=self._global_time_step() if executed_only else None,
        )

    def validate_targets(self):
        """Validate enabled events against the current flat/entity layout."""
        from citylearn.internal.observation_contract import validate
        validate(self)

        if not self.enabled:
            return

        signature = self._layout_signature()
        if self._validated_layout_signature == signature:
            return

        for event in self._events:
            if not self._module_enabled(event.module):
                continue
            if not self._event_has_target(event):
                if self.env.topology_mode == "dynamic":
                    if self._target_validator()._event_has_target(event):
                        continue
                raise ValueError(
                    "robustness event "
                    f"'{event.event_id}' target does not match any declared {event.module} target."
                )

        self._validated_layout_signature = signature

    def _configure(self):
        schema = self.env.schema if isinstance(self.env.schema, Mapping) else {}
        config = schema.get("robustness", {}) if isinstance(schema, Mapping) else {}
        if not isinstance(config, Mapping):
            config = {}

        self.enabled = parse_bool(config.get("enabled", False), default=False, path="robustness.enabled")
        self.events_file = config.get("events_file")
        seed = config.get("random_seed")
        if seed is None:
            seed = getattr(self.env, "random_seed", None)
        self.random_seed = self._int_required(
            0 if seed is None else seed, path="robustness.random_seed"
        )
        replacement = config.get("missing_replacement_value")
        self.missing_replacement_value = self._finite_float(
            self.DEFAULT_MISSING_REPLACEMENT_VALUE if replacement is None else replacement,
            path="robustness.missing_replacement_value",
        )

        raw_modules = config.get("modules", {}) if isinstance(config, Mapping) else {}
        if not isinstance(raw_modules, Mapping):
            raw_modules = {}

        for plural in self.modules_enabled:
            value = raw_modules.get(plural, {"enabled": True})
            if isinstance(value, Mapping):
                value = value.get("enabled", True)
            self.modules_enabled[plural] = parse_bool(value, default=True, path=f"robustness.modules.{plural}.enabled")

        if not self.enabled:
            for key in self.modules_enabled:
                self.modules_enabled[key] = False

    def _parse_events(self, frame: pd.DataFrame) -> List[RobustnessEvent]:
        missing = REQUIRED_EVENT_COLUMNS.difference(set(frame.columns))
        if missing:
            raise ValueError(f"robustness.events_file is missing columns: {sorted(missing)}.")

        events: List[RobustnessEvent] = []
        event_ids = set()
        for order, row in frame.reset_index(drop=True).iterrows():
            event_id = str(row["event_id"]).strip()
            if self._parameter_missing(row["event_id"]) or event_id.lower() == "nan":
                raise ValueError(f"robustness event at row {order} has an empty event_id.")
            if event_id in event_ids:
                raise ValueError(f"robustness event '{event_id}'.event_id must be unique (duplicate at row {order}).")
            event_ids.add(event_id)
            event_path = f"robustness event '{event_id}'"

            module = str(row["module"]).strip().lower()
            if module not in self.MODULE_ALIASES:
                raise ValueError(f"robustness event '{event_id}' module must be one of {sorted(self.MODULE_ALIASES)}.")

            target_type = str(row["target_type"]).strip().lower()
            if target_type not in self.VALID_TARGET_TYPES:
                raise ValueError(f"robustness event '{event_id}' target_type must be one of {sorted(self.VALID_TARGET_TYPES)}.")

            target_id = str(row["target_id"]).strip()
            if target_id == "" or target_id.lower() == "nan":
                target_id = "*"

            target_feature = str(row["target_feature"]).strip()
            if target_feature == "" or target_feature.lower() == "nan":
                target_feature = "*"
            target_feature = target_feature.lower()

            start = self._int_required(row["start_time_step"], path=f"robustness event '{event_id}'.start_time_step")
            end = self._int_required(row["end_time_step"], path=f"robustness event '{event_id}'.end_time_step")
            if start < 0:
                raise ValueError(f"{event_path}.start_time_step must be non-negative.")
            if end < 0:
                raise ValueError(f"{event_path}.end_time_step must be non-negative.")
            if end < start:
                raise ValueError(f"{event_path}.end_time_step cannot be earlier than start_time_step.")

            mode = str(row["mode"]).strip().lower()
            if mode not in self.VALID_MODES[module]:
                raise ValueError(
                    f"robustness event '{event_id}' mode must be one of {sorted(self.VALID_MODES[module])} "
                    f"for module '{module}'."
                )

            raw_event_domain = row.get("event_domain")
            if raw_event_domain is None or str(raw_event_domain).strip().lower() in {"", "nan"}:
                event_domain = self._default_event_domain(module, mode)
            else:
                event_domain = str(raw_event_domain).strip().upper()
            if event_domain not in self.VALID_EVENT_DOMAINS:
                raise ValueError(
                    f"robustness event '{event_id}' event_domain must be one of "
                    f"{sorted(self.VALID_EVENT_DOMAINS)}."
                )
            self._validate_event_domain(
                event_id=event_id,
                module=module,
                mode=mode,
                event_domain=event_domain,
            )

            raw_delay = row.get("delay_steps")
            delay_steps = 1 if self._parameter_missing(raw_delay) else self._int_required(
                raw_delay, path=f"{event_path}.delay_steps"
            )
            if delay_steps < 1:
                raise ValueError(f"{event_path}.delay_steps must be a positive integer.")

            parameters = {
                name: self._optional_float(row.get(name), path=f"{event_path}.{name}")
                for name in ("value", "std", "min_value", "max_value", "replacement_value")
            }
            if parameters["std"] is not None and parameters["std"] < 0.0:
                raise ValueError(f"{event_path}.std must be non-negative.")
            if (
                parameters["min_value"] is not None
                and parameters["max_value"] is not None
                and parameters["min_value"] > parameters["max_value"]
            ):
                raise ValueError(f"{event_path}.max_value cannot be less than min_value.")

            events.append(
                RobustnessEvent(
                    event_id=event_id,
                    module=module,
                    target_type=target_type,
                    target_id=target_id,
                    target_feature=target_feature,
                    start_time_step=start,
                    end_time_step=end,
                    mode=mode,
                    event_domain=event_domain,
                    **parameters,
                    delay_steps=delay_steps,
                    order=int(order),
                )
            )

        return sorted(events, key=lambda item: (item.start_time_step, item.end_time_step, item.order))

    @staticmethod
    def _default_event_domain(module: str, mode: str) -> str:
        if module == "asset":
            return "ASSET_AVAILABILITY"
        if module == "action" and mode in {"dropout", "delay", "stuck"}:
            return "ACTUATOR_CHANNEL"
        return "VALUE_QUALITY"

    @staticmethod
    def _validate_event_domain(*, event_id: str, module: str, mode: str, event_domain: str) -> None:
        if event_domain == "ASSET_CONNECTION":
            raise ValueError(
                f"robustness event '{event_id}' cannot declare ASSET_CONNECTION; "
                "asset connection is reported from actual entity relations."
            )
        allowed_modules = {
            "ASSET_CONNECTION": set(),
            "ASSET_AVAILABILITY": {"asset"},
            "SENSOR_CHANNEL": {"observation", "forecast"},
            "ACTUATOR_CHANNEL": {"action"},
            "COMMUNICATION_LINK": {"observation", "forecast"},
            "VALUE_QUALITY": {"observation", "forecast", "action"},
        }
        if module not in allowed_modules[event_domain]:
            raise ValueError(
                f"robustness event '{event_id}' event_domain='{event_domain}' "
                f"is incompatible with module='{module}'."
            )
        loss_modes = {
            "SENSOR_CHANNEL": {"missing", "stuck"},
            "ACTUATOR_CHANNEL": {"dropout", "delay", "stuck"},
            "COMMUNICATION_LINK": {"missing", "stuck"},
            "ASSET_AVAILABILITY": {"unavailable"},
            "ASSET_CONNECTION": {"unavailable"},
        }
        if event_domain in loss_modes and mode not in loss_modes[event_domain]:
            raise ValueError(
                f"robustness event '{event_id}' mode='{mode}' is incompatible "
                f"with event_domain='{event_domain}'."
            )

    def _runtime_event_record(self, event: RobustnessEvent, step: int) -> Mapping[str, Any]:
        return {
            "event_id": event.event_id,
            "event_domain": event.event_domain,
            "fault_mode": event.mode,
            "target_type": event.target_type,
            "target_id": event.target_id,
            "target_feature": event.target_feature,
            "start_time_step": int(event.start_time_step),
            "active_duration_steps": max(int(step) - int(event.start_time_step) + 1, 0),
        }

    def _resolved_runtime_status_records(
        self,
        event: RobustnessEvent,
        step: int,
    ) -> List[Mapping[str, Any]]:
        descriptors: List[Mapping[str, Any]] = []
        if event.module in {"observation", "forecast"}:
            specs = self.env.entity_specs
            table_spec = specs.get("tables", {}).get(event.target_type, {})
            ids = list(table_spec.get("ids", []))
            features = list(table_spec.get("features", []))
            for row_index in self._matching_entity_rows(event, event.target_type, ids):
                for feature_index in self._matching_feature_indices(event, features):
                    if feature_index >= len(features):
                        continue
                    descriptors.append(
                        self._entity_observation_descriptor(
                            event.target_type,
                            ids,
                            row_index,
                            features[feature_index],
                        )
                    )
        elif event.module in {"action", "asset"}:
            descriptors = [
                descriptor
                for descriptor in self._validation_action_descriptors()
                if (
                    self._action_event_matches(event, descriptor)
                    if event.module == "action"
                    else self._asset_control_event_matches(event, descriptor)
                )
            ]
            if event.module == "asset" and not descriptors:
                specs = self.env.entity_specs
                table_spec = specs.get("tables", {}).get(event.target_type, {})
                ids = list(table_spec.get("ids", []))
                for row_index in self._matching_entity_rows(event, event.target_type, ids):
                    descriptors.append(
                        self._entity_observation_descriptor(
                            event.target_type,
                            ids,
                            row_index,
                            event.target_feature,
                        )
                    )

        status = self._runtime_quality_fields(event, step)
        records: List[Mapping[str, Any]] = []
        seen = set()
        for descriptor in descriptors:
            target_id = str(descriptor.get("global_id") or descriptor.get("target_id") or "")
            target_feature = str(descriptor.get("target_feature") or event.target_feature)
            key = (target_id, target_feature)
            if key in seen:
                continue
            seen.add(key)
            records.append(
                {
                    "event_id": event.event_id,
                    "event_ids": [event.event_id],
                    "event_domain": event.event_domain,
                    "fault_mode": event.mode,
                    "target_type": str(descriptor.get("target_type") or event.target_type),
                    "target_id": target_id,
                    "target_feature": target_feature,
                    "building_id": descriptor.get("building"),
                    **status,
                }
            )
        return records

    @staticmethod
    def _runtime_quality_fields(event: RobustnessEvent, step: int) -> Mapping[str, Any]:
        unavailable = event.mode in {"missing", "dropout", "unavailable"}
        if event.mode == "stuck":
            last_fresh = (
                max(int(event.start_time_step) - 1, 0)
                if event.module == "action"
                else int(event.start_time_step)
            )
        elif event.mode == "delay":
            last_fresh = max(int(step) - max(int(event.delay_steps), 1), 0)
        elif unavailable or event.mode in {"noise", "bias", "clip"}:
            last_fresh = max(int(event.start_time_step) - 1, 0)
        else:
            last_fresh = int(step)
        last_update = max(int(event.start_time_step) - 1, 0) if unavailable else int(step)
        return {
            "availability": "UNAVAILABLE" if unavailable else "AVAILABLE",
            "connection": "NOT_APPLICABLE",
            "quality": "INVALID" if unavailable else "IMPAIRED",
            "last_update_time_step": last_update,
            "last_fresh_time_step": last_fresh,
            "age_steps": max(int(step) - last_fresh, 0),
        }

    def _active_events(self, global_time_step: int) -> List[RobustnessEvent]:
        if not self.enabled or len(self._events) == 0:
            return []

        t = int(global_time_step)
        if self._active_cache_step == t:
            return list(self._active_cache)

        if self._active_cache_step is not None and t < self._active_cache_step:
            self._cursor = 0
            self._active_cache = []

        active = [
            event for event in self._active_cache
            if event.end_time_step >= t
        ]

        while self._cursor < len(self._events) and self._events[self._cursor].start_time_step <= t:
            event = self._events[self._cursor]
            if event.end_time_step >= t:
                active.append(event)
            self._cursor += 1

        active.sort(key=lambda item: item.order)
        self._active_cache_step = t
        self._active_cache = active
        return list(active)

    def _apply_flat_observation_events(self, observations: Any, events: Sequence[RobustnessEvent], step: int):
        layout = self._flat_observation_layout()
        if not isinstance(observations, list):
            return

        pre_event_originals: Dict[Tuple[int, int], float] = {}
        for event in events:
            for agent_index, agent_observations in enumerate(observations):
                if agent_index >= len(layout):
                    continue
                if not isinstance(agent_observations, list):
                    continue
                for feature_index, descriptor in enumerate(layout[agent_index]):
                    if feature_index >= len(agent_observations):
                        continue
                    if not self._observation_event_matches(event, descriptor):
                        continue
                    original = float(agent_observations[feature_index])
                    pre_original = pre_event_originals.setdefault((agent_index, feature_index), original)
                    updated = self._apply_observation_value(
                        event,
                        original,
                        descriptor["target_key"],
                        step,
                        target_type=descriptor["target_type"],
                        feature=descriptor["target_feature"],
                        pre_original=pre_original,
                    )
                    agent_observations[feature_index] = updated
                    kind = "forecast" if event.module == "forecast" else "observation"
                    if event.module == "asset":
                        kind = "observation"
                        self._record_application(event, "asset", descriptor, mode="unavailable")
                    self._record_application(event, kind, descriptor, mode=event.mode)

    _CHARGER_EV_TELEMETRY_FEATURES = frozenset({
        "connected_state",
        "incoming_state",
        "connected_ev_soc",
        "connected_ev_battery_capacity_kwh",
        "connected_ev_required_soc_departure",
        "connected_ev_hours_until_departure",
        "incoming_ev_estimated_soc_arrival",
        "incoming_ev_hours_until_arrival",
        "incoming_ev_required_soc_departure",
        "incoming_ev_hours_until_departure",
        "energy_to_required_soc_kwh",
        "energy_to_full_kwh",
        "energy_available_kwh",
        "required_average_power_kw",
        "flexibility_margin_kw",
        "urgency_ratio",
        "connected_ev_soc_min_ratio",
        "connected_ev_soc_max_ratio",
        "feasible_charge_headroom_kw",
        "feasible_discharge_headroom_kw",
    })
    _EV_DYNAMIC_TELEMETRY_FEATURES = frozenset({
        "soc",
        "energy_available_kwh",
        "energy_to_full_kwh",
    })

    def _apply_entity_observation_events(
        self, payload: Mapping[str, Any], events: Sequence[RobustnessEvent], step: int, *, record: bool = True,
        stuck_values: Optional[Dict[Tuple[str, str], float]] = None,
    ):
        tables = payload.get("tables", {}) if isinstance(payload, Mapping) else {}
        if not isinstance(tables, Mapping):
            return

        specs = self.env.entity_specs
        spec_tables = specs.get("tables", {})
        edges = payload.get("edges") if isinstance(payload, Mapping) else None
        pre_event_originals: Dict[Tuple[str, int, int], float] = {}

        def _apply_table_cells(
            event: RobustnessEvent,
            target_table: str,
            rows: Sequence[int],
            feat_indices: Sequence[int],
            *,
            record_primary_asset: bool,
        ):
            tbl = tables.get(target_table)
            if not isinstance(tbl, np.ndarray) or tbl.ndim != 2 or not rows or not feat_indices:
                return
            t_spec = spec_tables.get(target_table, {})
            t_features = list(t_spec.get("features", []))
            t_ids = list(t_spec.get("ids", []))
            for r_idx in rows:
                for f_idx in feat_indices:
                    if r_idx >= tbl.shape[0] or f_idx >= tbl.shape[1]:
                        continue
                    feature = t_features[f_idx]
                    descriptor = self._entity_observation_descriptor(target_table, t_ids, r_idx, feature)
                    if event.module in {"observation", "forecast"} and not self._observation_feature_allowed(event, feature):
                        continue
                    original = float(tbl[r_idx, f_idx])
                    pre_original = pre_event_originals.setdefault((target_table, r_idx, f_idx), original)
                    updated = self._apply_observation_value(
                        event,
                        original,
                        descriptor["target_key"],
                        step,
                        stuck_values=stuck_values,
                        target_type=target_table,
                        feature=feature,
                        pre_original=pre_original,
                    )
                    tbl[r_idx, f_idx] = updated
                    if not record:
                        continue
                    kind = "forecast" if event.module == "forecast" else "observation"
                    if event.module == "asset":
                        kind = "observation"
                        if record_primary_asset:
                            self._record_application(event, "asset", descriptor, mode="unavailable")
                    self._record_application(event, kind, descriptor, mode=event.mode)

        for event in events:
            table_name = event.target_type
            if table_name not in tables or table_name not in spec_tables:
                continue

            table = tables[table_name]
            if not isinstance(table, np.ndarray) or table.ndim != 2:
                continue

            table_spec = spec_tables[table_name]
            features = list(table_spec.get("features", []))
            ids = list(table_spec.get("ids", []))
            row_indices = self._matching_entity_rows(event, table_name, ids)
            if not row_indices:
                continue

            if event.module == "asset":
                feature_indices = list(range(len(features)))
            else:
                feature_indices = self._matching_feature_indices(event, features)

            linked_targets: List[Tuple[str, List[int], List[int]]] = []
            if event.module == "asset" and event.target_feature in self.TELEMETRY_FEATURES:
                row_set = {int(r) for r in row_indices}
                if table_name == "building":
                    matched_buildings = {str(ids[r]) for r in row_indices if 0 <= r < len(ids)}
                    child_charger_rows: set = set()
                    for child_table in ("storage", "charger", "pv", "deferrable_appliance"):
                        c_spec = spec_tables.get(child_table)
                        if not c_spec or child_table not in tables:
                            continue
                        c_ids = list(c_spec.get("ids", []))
                        c_feats = list(c_spec.get("features", []))
                        c_rows = [
                            idx for idx, cid in enumerate(c_ids)
                            if self._building_for_entity(child_table, cid) in matched_buildings
                        ]
                        if c_rows and c_feats:
                            linked_targets.append((child_table, c_rows, list(range(len(c_feats)))))
                            if child_table == "charger":
                                child_charger_rows.update(c_rows)
                    if child_charger_rows and isinstance(edges, Mapping) and "ev" in spec_tables:
                        conn_pairs = edges.get("charger_to_ev_connected")
                        if isinstance(conn_pairs, np.ndarray) and conn_pairs.ndim == 2 and conn_pairs.shape[1] >= 2:
                            ev_rows = sorted({
                                int(conn_pairs[c_idx, 1])
                                for c_idx in child_charger_rows
                                if 0 <= c_idx < conn_pairs.shape[0] and int(conn_pairs[c_idx, 1]) >= 0
                            })
                            ev_feats = list(spec_tables["ev"].get("features", []))
                            ev_cols = [idx for idx, fn in enumerate(ev_feats) if fn in self._EV_DYNAMIC_TELEMETRY_FEATURES]
                            if ev_rows and ev_cols:
                                linked_targets.append(("ev", ev_rows, ev_cols))
                elif table_name == "charger" and isinstance(edges, Mapping) and "ev" in spec_tables:
                    conn_pairs = edges.get("charger_to_ev_connected")
                    if isinstance(conn_pairs, np.ndarray) and conn_pairs.ndim == 2 and conn_pairs.shape[1] >= 2:
                        ev_rows = sorted({
                            int(conn_pairs[c_idx, 1])
                            for c_idx in row_set
                            if 0 <= c_idx < conn_pairs.shape[0] and int(conn_pairs[c_idx, 1]) >= 0
                        })
                        ev_feats = list(spec_tables["ev"].get("features", []))
                        ev_cols = [idx for idx, fn in enumerate(ev_feats) if fn in self._EV_DYNAMIC_TELEMETRY_FEATURES]
                        if ev_rows and ev_cols:
                            linked_targets.append(("ev", ev_rows, ev_cols))
                elif table_name == "ev" and isinstance(edges, Mapping) and "charger" in spec_tables:
                    affected_chargers: set = set()
                    for pair_key in ("charger_to_ev_connected", "charger_to_ev_incoming"):
                        pairs = edges.get(pair_key)
                        if isinstance(pairs, np.ndarray) and pairs.ndim == 2 and pairs.shape[1] >= 2:
                            for c_idx in range(pairs.shape[0]):
                                if int(pairs[c_idx, 1]) in row_set:
                                    affected_chargers.add(c_idx)
                    if affected_chargers:
                        c_feats = list(spec_tables["charger"].get("features", []))
                        c_cols = [idx for idx, fn in enumerate(c_feats) if fn in self._CHARGER_EV_TELEMETRY_FEATURES]
                        if c_cols:
                            linked_targets.append(("charger", sorted(affected_chargers), c_cols))

                self._mask_entity_edges_for_unavailable_asset(payload, table_name, row_indices)

            if feature_indices:
                _apply_table_cells(event, table_name, row_indices, feature_indices, record_primary_asset=True)
            for l_table, l_rows, l_cols in linked_targets:
                _apply_table_cells(event, l_table, l_rows, l_cols, record_primary_asset=False)

    @staticmethod
    def _mask_entity_edges_for_unavailable_asset(
        payload: Mapping[str, Any], table_name: str, row_indices: Sequence[int]
    ) -> None:
        """Clear dynamic charger-to-EV edges when an asset's telemetry is unavailable."""
        edges = payload.get("edges") if isinstance(payload, Mapping) else None
        if not isinstance(edges, Mapping) or not row_indices:
            return
        row_set = {int(r) for r in row_indices}

        def _clear_charger_rows(charger_rows):
            for pair_key, mask_key in (
                ("charger_to_ev_connected", "charger_to_ev_connected_mask"),
                ("charger_to_ev_incoming", "charger_to_ev_incoming_mask"),
            ):
                pairs = edges.get(pair_key)
                mask = edges.get(mask_key)
                if isinstance(pairs, np.ndarray) and pairs.ndim == 2:
                    for row in charger_rows:
                        if 0 <= row < pairs.shape[0]:
                            pairs[row, :] = -1
                if isinstance(mask, np.ndarray) and mask.ndim == 1:
                    for row in charger_rows:
                        if 0 <= row < mask.shape[0]:
                            mask[row] = 0.0

        if table_name == "charger":
            _clear_charger_rows(row_set)
        elif table_name == "ev":
            for pair_key, mask_key in (
                ("charger_to_ev_connected", "charger_to_ev_connected_mask"),
                ("charger_to_ev_incoming", "charger_to_ev_incoming_mask"),
            ):
                pairs = edges.get(pair_key)
                mask = edges.get(mask_key)
                if isinstance(pairs, np.ndarray) and pairs.ndim == 2 and pairs.shape[1] >= 2:
                    for idx in range(pairs.shape[0]):
                        if int(pairs[idx, 1]) in row_set:
                            pairs[idx, :] = -1
                            if isinstance(mask, np.ndarray) and mask.ndim == 1 and idx < mask.shape[0]:
                                mask[idx] = 0.0
        elif table_name == "building":
            b2c = edges.get("building_to_charger")
            if isinstance(b2c, np.ndarray) and b2c.ndim == 2 and b2c.shape[1] >= 2:
                charger_rows = {int(b2c[i, 1]) for i in range(b2c.shape[0]) if int(b2c[i, 0]) in row_set}
                if charger_rows:
                    _clear_charger_rows(charger_rows)

    @classmethod
    def _is_sentinel_bearing_observation(cls, target_type: str, feature: str) -> bool:
        target_type = str(target_type).lower()
        feature = str(feature)
        if feature in cls._ENTITY_SENTINEL_OBSERVATIONS.get(target_type, ()):
            return True
        if target_type in {"building", "district"}:
            if feature.startswith(cls._FLAT_EV_SENTINEL_PREFIXES):
                return True
            if feature.startswith("deferrable_appliance_") and feature.endswith(cls._FLAT_DEFERRABLE_SENTINEL_SUFFIXES):
                return True
        return False

    def _apply_observation_value(
        self,
        event: RobustnessEvent,
        original: float,
        target_key: str,
        step: int,
        stuck_values: Optional[Dict[Tuple[str, str], float]] = None,
        *,
        target_type: Optional[str] = None,
        feature: Optional[str] = None,
        pre_original: Optional[float] = None,
    ) -> float:
        if event.module == "asset":
            return self._event_replacement_value(event)

        baseline_value = original if pre_original is None else pre_original
        if (
            event.module == "observation"
            and event.mode in self._SENTINEL_PRESERVING_MODES
            and target_type is not None
            and feature is not None
            and self._is_sentinel_bearing_observation(target_type, feature)
            and abs(float(original) - self.UNAVAILABLE_SENTINEL) <= self._SENTINEL_TOLERANCE
            and abs(float(baseline_value) - self.UNAVAILABLE_SENTINEL) <= self._SENTINEL_TOLERANCE
        ):
            return float(self.UNAVAILABLE_SENTINEL)

        if event.mode == "missing":
            return self._event_replacement_value(event)
        if event.mode == "noise":
            std = 0.0 if event.std is None else float(event.std)
            return float(original) + float(self._noise(event, target_key, step, std))
        if event.mode == "bias":
            return float(original) + (0.0 if event.value is None else float(event.value))
        if event.mode == "stuck":
            stuck_values = self._stuck_values if stuck_values is None else stuck_values
            key = (event.event_id, target_key)
            if key not in stuck_values:
                stuck_values[key] = float(original)
            return stuck_values[key]
        if event.mode == "clip":
            low = -np.inf if event.min_value is None else float(event.min_value)
            high = np.inf if event.max_value is None else float(event.max_value)
            return float(np.clip(original, low, high))

        return float(original)

    def _apply_action_value(self, event: RobustnessEvent, original: float, target_key: str, step: int) -> float:
        if event.mode == "dropout":
            return self._last_applied_action_before(target_key, step)
        if event.mode == "noise":
            std = 0.0 if event.std is None else float(event.std)
            return float(original) + float(self._noise(event, target_key, step, std))
        if event.mode == "bias":
            return float(original) + (0.0 if event.value is None else float(event.value))
        if event.mode == "stuck":
            key = (event.event_id, target_key)
            if key not in self._stuck_values:
                self._stuck_values[key] = self._last_applied_action_before(target_key, step)
            return self._stuck_values[key]
        if event.mode == "delay":
            history = self._action_history.get(target_key, [])
            target_step = int(step) - max(int(event.delay_steps), 1)
            candidates = [value for t, value in history if t <= target_step]
            return float(candidates[-1]) if candidates else 0.0
        if event.mode == "clip":
            low = -np.inf if event.min_value is None else float(event.min_value)
            high = np.inf if event.max_value is None else float(event.max_value)
            return float(np.clip(original, low, high))

        return float(original)

    def _flat_feature_descriptor(
        self,
        building,
        feature: str,
        *,
        is_shared: bool,
        central_agent: bool,
    ) -> Mapping[str, Any]:
        target_type = "district" if is_shared else "building"
        target_id = "District" if is_shared else building.name
        building_name = None if (is_shared and central_agent) else building.name
        descriptor = dict(
            self._observation_descriptor(
                target_type,
                target_id,
                feature,
                building_name=building_name,
            )
        )
        if is_shared and not central_agent:
            descriptor["target_key"] = f"district:{building.name}:{feature}"

        feat = str(feature)
        b_name = building.name
        if feat in {"electrical_storage_soc", "electrical_storage_electricity_consumption"}:
            descriptor["asset_type"] = "storage"
            descriptor["asset_raw_id"] = "electrical_storage"
            descriptor["asset_global_id"] = f"{b_name}/electrical_storage"
        elif feat == "solar_generation":
            descriptor["asset_type"] = "pv"
            descriptor["asset_raw_id"] = "pv"
            descriptor["asset_global_id"] = f"{b_name}/pv"
        elif feat.startswith("deferrable_appliance_") and feat != "deferrable_appliance_electricity_consumption":
            for appliance in getattr(building, "deferrable_appliances", None) or ():
                aid = str(getattr(appliance, "name", ""))
                if aid and feat.startswith(f"deferrable_appliance_{aid}_"):
                    descriptor["asset_type"] = "deferrable_appliance"
                    descriptor["asset_raw_id"] = aid
                    descriptor["asset_global_id"] = f"{b_name}/{aid}"
                    break
        else:
            for charger in getattr(building, "electric_vehicle_chargers", None) or ():
                cid = str(getattr(charger, "charger_id", ""))
                if not cid:
                    continue
                if any(
                    feat.startswith(f"{prefix}{cid}_")
                    for prefix in (
                        "electric_vehicle_charger_",
                        "connected_electric_vehicle_at_charger_",
                        "incoming_electric_vehicle_at_charger_",
                        "charger_",
                        "charging_phase_one_hot_",
                    )
                ):
                    descriptor["asset_type"] = "charger"
                    descriptor["asset_raw_id"] = cid
                    descriptor["asset_global_id"] = f"{b_name}/{cid}"
                    descriptor["charger_obj"] = charger
                    break

        return descriptor

    def _flat_observation_layout(self) -> List[List[Mapping[str, Any]]]:
        signature = self._layout_signature()
        if self._flat_layout_cache is not None and self._flat_layout_cache[0] == signature:
            return self._flat_layout_cache[1]

        env = self.env
        shared = set(getattr(env, "shared_observations", []) or [])
        layout: List[List[Mapping[str, Any]]] = []

        if env.central_agent:
            agent_layout: List[Mapping[str, Any]] = []
            seen_shared = set()
            for building in env.buildings:
                for feature in building.flat_observation_order:
                    if feature in shared and feature in seen_shared:
                        continue
                    is_shared = feature in shared
                    agent_layout.append(
                        self._flat_feature_descriptor(
                            building, feature, is_shared=is_shared, central_agent=True
                        )
                    )
                    if is_shared:
                        seen_shared.add(feature)
            layout.append(agent_layout)
        else:
            for building in env.buildings:
                agent_layout = [
                    self._flat_feature_descriptor(
                        building, feature, is_shared=(feature in shared), central_agent=False
                    )
                    for feature in building.flat_observation_order
                ]
                layout.append(agent_layout)

        self._flat_layout_cache = (signature, layout)
        return layout

    @staticmethod
    def _clip_descriptor_action(descriptor: Mapping[str, Any], value: float) -> float:
        bounds = descriptor.get("bounds")
        if bounds is not None:
            low, high = bounds
            return float(np.clip(float(value), float(low), float(high)))
        return float(np.clip(float(value), -1.0, 1.0))

    def _action_descriptors(self, actions: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
        descriptors: List[Mapping[str, Any]] = []

        for building_index, action_dict in enumerate(actions):
            if building_index >= len(self.env.buildings) or not isinstance(action_dict, Mapping):
                continue

            building = self.env.buildings[building_index]
            mutable = action_dict
            bounds_by_action: Dict[str, Tuple[float, float]] = {}
            action_space = getattr(building, "action_space", None)
            active_actions = getattr(building, "active_actions", None) or ()
            if action_space is not None and hasattr(action_space, "low") and hasattr(action_space, "high"):
                for name, low, high in zip(active_actions, action_space.low.tolist(), action_space.high.tolist()):
                    bounds_by_action[str(name)] = (float(low), float(high))

            for key, value in list(mutable.items()):
                if not key.endswith("_action"):
                    continue
                feature = key[:-len("_action")]

                def getter(container=mutable, action_key=key):
                    return float(container.get(action_key, 0.0))

                def setter(updated, container=mutable, action_key=key):
                    container[action_key] = float(updated)

                target_type = "storage" if feature == "electrical_storage" else "building"
                target_id = building.name
                descriptors.append(
                    {
                        "target_type": target_type,
                        "target_id": target_id,
                        "target_feature": feature,
                        "building": building.name,
                        "raw_id": feature,
                        "global_id": f"{building.name}/{feature}" if target_type == "storage" else building.name,
                        "target_key": f"{target_type}:{target_id}:{feature}",
                        "bounds": bounds_by_action.get(feature),
                        "get": getter,
                        "set": setter,
                    }
                )

            ev_actions = mutable.get("electric_vehicle_storage_actions", {})
            if isinstance(ev_actions, Mapping):
                for charger_id in list(ev_actions.keys()):
                    def getter(container=ev_actions, action_key=charger_id):
                        return float(container.get(action_key, 0.0))

                    def setter(updated, container=ev_actions, action_key=charger_id):
                        container[action_key] = float(updated)

                    descriptors.append(
                        {
                            "target_type": "charger",
                            "target_id": str(charger_id),
                            "target_feature": "electric_vehicle_storage",
                            "building": building.name,
                            "raw_id": str(charger_id),
                            "global_id": f"{building.name}/{charger_id}",
                            "target_key": f"charger:{building.name}:{charger_id}:electric_vehicle_storage",
                            "bounds": bounds_by_action.get(f"electric_vehicle_storage_{charger_id}"),
                            "get": getter,
                            "set": setter,
                        }
                    )

            # Escalator actions stay building-level targets named by their action (`escalator_<id>`).
            escalator_actions = mutable.get("escalator_actions", {})
            if isinstance(escalator_actions, Mapping):
                for action_name in list(escalator_actions.keys()):
                    feature = str(action_name)

                    def getter(container=escalator_actions, action_key=action_name):
                        return float(container.get(action_key, 0.0))

                    def setter(updated, container=escalator_actions, action_key=action_name):
                        container[action_key] = float(updated)

                    descriptors.append(
                        {
                            "target_type": "building",
                            "target_id": building.name,
                            "target_feature": feature,
                            "building": building.name,
                            "raw_id": feature,
                            "global_id": building.name,
                            "target_key": f"building:{building.name}:{feature}",
                            "bounds": bounds_by_action.get(feature),
                            "get": getter,
                            "set": setter,
                        }
                    )

            # Market bid actions are building-level targets named by their action (`market_bid_*`).
            market_bid_actions = mutable.get("market_bid_actions", {})
            if isinstance(market_bid_actions, Mapping):
                for action_name in list(market_bid_actions.keys()):
                    feature = str(action_name)

                    def getter(container=market_bid_actions, action_key=action_name):
                        return float(container.get(action_key, 0.0))

                    def setter(updated, container=market_bid_actions, action_key=action_name):
                        container[action_key] = float(updated)

                    descriptors.append(
                        {
                            "target_type": "building",
                            "target_id": building.name,
                            "target_feature": feature,
                            "building": building.name,
                            "raw_id": feature,
                            "global_id": building.name,
                            "target_key": f"building:{building.name}:{feature}",
                            "bounds": bounds_by_action.get(feature),
                            "get": getter,
                            "set": setter,
                        }
                    )

            deferrable_actions = mutable.get("deferrable_appliance_actions", {})
            if isinstance(deferrable_actions, Mapping):
                for action_name in list(deferrable_actions.keys()):
                    feature = str(action_name)
                    prefix = "deferrable_appliance_"
                    appliance_id = (
                        feature[len(prefix):]
                        if feature.startswith(prefix)
                        else feature
                    )

                    def getter(container=deferrable_actions, action_key=action_name):
                        return float(container.get(action_key, 0.0))

                    def setter(updated, container=deferrable_actions, action_key=action_name):
                        container[action_key] = float(updated)

                    descriptors.append(
                        {
                            "target_type": "deferrable_appliance",
                            "target_id": appliance_id,
                            "target_feature": "start",
                            "building": building.name,
                            "raw_id": appliance_id,
                            "global_id": f"{building.name}/{appliance_id}",
                            "target_key": f"deferrable_appliance:{building.name}:{appliance_id}:start",
                            "bounds": bounds_by_action.get(str(action_name)),
                            "get": getter,
                            "set": setter,
                        }
                    )

        return descriptors

    def _event_has_target(self, event: RobustnessEvent) -> bool:
        if event.module in {"observation", "forecast"}:
            if getattr(self.env, "interface", "flat") == "entity":
                specs = self.env.entity_specs
                table_spec = specs.get("tables", {}).get(event.target_type)
                if not table_spec:
                    return False
                ids = list(table_spec.get("ids", []))
                features = list(table_spec.get("features", []))
                return bool(self._matching_entity_rows(event, event.target_type, ids)) and bool(
                    self._matching_feature_indices(event, features)
                )
            return any(
                self._observation_event_matches(event, descriptor)
                for agent_layout in self._flat_observation_layout()
                for descriptor in agent_layout
            )

        if event.module == "asset" and event.target_feature in self.TELEMETRY_FEATURES:
            if getattr(self.env, "interface", "flat") == "entity":
                specs = self.env.entity_specs
                table_spec = specs.get("tables", {}).get(event.target_type)
                if not table_spec:
                    return False
                return bool(self._matching_entity_rows(event, event.target_type, list(table_spec.get("ids", []))))
            return any(
                self._observation_event_matches(event, descriptor)
                for agent in self._flat_observation_layout() for descriptor in agent
            )

        if event.module == "action":
            descriptors = self._validation_action_descriptors()
            return any(self._action_event_matches(event, descriptor) for descriptor in descriptors)

        if event.module == "asset" and event.target_feature in self.CONTROL_FEATURES:
            descriptors = self._validation_action_descriptors()
            return (
                any(self._asset_control_event_matches(event, descriptor) for descriptor in descriptors)
                or bool(self._pv_outage_targets(event))
            )

        return False

    def _pv_outage_targets(self, event: RobustnessEvent) -> List[Tuple[Any, Mapping[str, Any]]]:
        """PV arrays taken out of service by an asset-control unavailability event.

        Only events that target ``pv`` explicitly match. Descriptors use the PV
        entity identity, so the telemetry and control effects of one event count
        as one asset-unavailable application per step.
        """

        if event.target_type != "pv":
            return []

        from citylearn.internal.entity_interface import CityLearnEntityInterfaceService

        targets = []
        for building in getattr(self.env, "buildings", []) or []:
            if not CityLearnEntityInterfaceService._has_pv_asset(building):
                continue
            global_id = f"{building.name}/pv"
            descriptor = self._observation_descriptor(
                "pv", global_id, "generation", building_name=building.name, raw_id=global_id, global_id=global_id,
            )
            if self._asset_control_event_matches(event, descriptor):
                targets.append((building, descriptor))

        return targets

    def _validation_action_descriptors(self) -> List[Mapping[str, Any]]:
        # The same routing as the parsers, so validation sees exactly the targets the runtime exposes.
        zero_actions = [dict(zero_building_action_kwargs(building.active_actions)) for building in self.env.buildings]
        return self._action_descriptors(zero_actions)

    def _observation_event_matches(self, event: RobustnessEvent, descriptor: Mapping[str, Any]) -> bool:
        if event.module == "asset":
            if event.mode != "unavailable" or event.target_feature not in self.TELEMETRY_FEATURES:
                return False
            return self._target_matches(event, descriptor)

        if not self._observation_feature_allowed(event, descriptor["target_feature"]):
            return False
        return self._target_matches(event, descriptor)

    def _action_event_matches(self, event: RobustnessEvent, descriptor: Mapping[str, Any]) -> bool:
        if event.module != "action":
            return False
        if not self._target_matches(event, descriptor):
            return False
        return self._feature_matches(event.target_feature, descriptor["target_feature"])

    def _asset_control_event_matches(self, event: RobustnessEvent, descriptor: Mapping[str, Any]) -> bool:
        if event.module != "asset" or event.mode != "unavailable" or event.target_feature not in self.CONTROL_FEATURES:
            return False
        return self._target_matches(event, descriptor)

    def _target_matches(self, event: RobustnessEvent, descriptor: Mapping[str, Any]) -> bool:
        descriptor_type = str(descriptor.get("target_type", "")).lower()
        if event.target_type != descriptor_type:
            if event.target_type == "building" and descriptor.get("building") is not None:
                if event.target_id == "*" or descriptor.get("building") == event.target_id:
                    return True
            asset_type = str(descriptor.get("asset_type", "")).lower()
            if asset_type and event.target_type == asset_type:
                if event.target_id == "*":
                    return True
                asset_candidates = {
                    str(descriptor.get("building", "")),
                    str(descriptor.get("asset_raw_id", "")),
                    str(descriptor.get("asset_global_id", "")),
                }
                return event.target_id in asset_candidates
            if asset_type == "charger" and event.target_type == "ev":
                charger_obj = descriptor.get("charger_obj")
                if charger_obj is not None:
                    ev_ids = {
                        str(getattr(ev_obj, "name", ""))
                        for ev_obj in (
                            getattr(charger_obj, "connected_electric_vehicle", None),
                            getattr(charger_obj, "incoming_electric_vehicle", None),
                        )
                        if ev_obj is not None
                    }
                    if ev_ids and (event.target_id == "*" or event.target_id in ev_ids):
                        return True
            return False

        if event.target_id == "*":
            return True

        candidate_ids = {
            str(descriptor.get("target_id", "")),
            str(descriptor.get("building", "")),
            str(descriptor.get("raw_id", "")),
            str(descriptor.get("global_id", "")),
        }
        if event.target_type == "district":
            candidate_ids.update({"District", "district_0", "district"})

        return event.target_id in candidate_ids

    @staticmethod
    def _feature_matches(event_feature: str, candidate: str) -> bool:
        if event_feature in {"", "*"}:
            return True
        event_feature = str(event_feature).lower().replace("_action", "")
        candidate = str(candidate).lower().replace("_action", "")
        return event_feature == candidate

    def _observation_feature_allowed(self, event: RobustnessEvent, feature: str) -> bool:
        is_forecast = self._is_forecast_feature(feature)
        if event.module == "forecast" and not is_forecast:
            return False
        if event.module == "observation" and is_forecast:
            return False
        return self._feature_matches(event.target_feature, feature)

    @staticmethod
    def _is_forecast_feature(feature: str) -> bool:
        feature = str(feature)
        return "_predicted_" in feature or feature.startswith("forecast_")

    def _matching_entity_rows(self, event: RobustnessEvent, table_name: str, ids: Sequence[str]) -> List[int]:
        if event.target_id == "*":
            return list(range(len(ids)))
        rows = []
        for idx, entity_id in enumerate(ids):
            descriptor = self._entity_observation_descriptor(table_name, ids, idx, "*")
            if self._target_matches(event, descriptor):
                rows.append(idx)
        return rows

    def _matching_feature_indices(self, event: RobustnessEvent, features: Sequence[str]) -> List[int]:
        return [
            idx for idx, feature in enumerate(features)
            if self._observation_feature_allowed(event, feature)
        ]

    def _entity_observation_descriptor(self, table_name: str, ids: Sequence[str], row_index: int, feature: str) -> Mapping[str, Any]:
        entity_id = str(ids[row_index]) if row_index < len(ids) else ""
        building = self._building_for_entity(table_name, entity_id)
        raw_id = entity_id.split(":")[-1] if ":" in entity_id else entity_id
        return self._observation_descriptor(
            table_name,
            entity_id,
            feature,
            building_name=building,
            raw_id=raw_id,
            global_id=entity_id,
        )

    def _observation_descriptor(
        self,
        target_type: str,
        target_id: str,
        feature: str,
        *,
        building_name: Optional[str] = None,
        raw_id: str = "",
        global_id: str = "",
    ) -> Mapping[str, Any]:
        return {
            "target_type": str(target_type),
            "target_id": str(target_id),
            "target_feature": str(feature),
            "building": building_name,
            "raw_id": raw_id,
            "global_id": global_id,
            "target_key": f"{target_type}:{target_id}:{feature}",
        }

    def _building_for_entity(self, table_name: str, entity_id: str) -> Optional[str]:
        if table_name == "building":
            return entity_id
        raw = str(entity_id)
        if "/" in raw:
            return raw.split("/", 1)[0]
        parts = raw.split(":")
        if len(parts) >= 2:
            return parts[1]
        return None

    def _record_application(self, event: RobustnessEvent, kind: str, descriptor: Mapping[str, Any], *, mode: str):
        step = self._global_time_step()
        record = self._history.writable_record(step)
        target_key = str(descriptor.get("target_key", ""))
        if kind == "asset":
            # An availability event is applied to every observation field and
            # control port of the affected asset.  Those field-level effects
            # remain separate observation/action corruption records, but the
            # asset-time KPI must count the physical entity once per step.
            asset_identity = str(
                descriptor.get("asset_global_id")
                or descriptor.get("global_id")
                or descriptor.get("asset_raw_id")
                or descriptor.get("raw_id")
                or descriptor.get("target_id")
                or target_key
            )
            application_key = f"{event.event_id}:{kind}:{asset_identity}"
        else:
            application_key = f"{event.event_id}:{kind}:{target_key}"
        already_recorded = application_key in record.get(kind, set())
        record["event_ids"].add(event.event_id)
        record["modules"].add(event.module)
        if kind in {"observation", "forecast", "action", "asset"}:
            record[kind].add(application_key)
        if mode == "missing" or (event.module == "asset" and kind == "observation"):
            record["missing"].add(application_key)
        if mode == "dropout" or (event.module == "asset" and kind == "action"):
            record["dropout"].add(application_key)
        if already_recorded:
            return
        record["applications"].append(
            {
                "event_id": event.event_id,
                "module": event.module,
                "kind": kind,
                "mode": mode,
                "target_key": target_key,
                "building": descriptor.get("building"),
            }
        )

    def _counts_for_step(self, step: int) -> Mapping[str, int]:
        return self._history.counts(int(step))

    def _accumulate_summary_sets(self, target: Dict[str, float], record: Mapping[str, Any]):
        target["robustness_observation_corruption_count"] += float(len(record.get("observation", set())))
        target["robustness_forecast_corruption_count"] += float(len(record.get("forecast", set())))
        target["robustness_action_corruption_count"] += float(len(record.get("action", set())))
        target["robustness_asset_unavailable_time_step_count"] += float(len(record.get("asset", set())))
        target["robustness_missing_observation_count"] += float(len(record.get("missing", set())))
        target["robustness_action_dropout_count"] += float(len(record.get("dropout", set())))

    @staticmethod
    def _accumulate_building_application(target: Dict[str, float], application: Mapping[str, Any]):
        kind = application.get("kind")
        mode = application.get("mode")
        if kind == "observation":
            target["robustness_observation_corruption_count"] += 1.0
        elif kind == "forecast":
            target["robustness_forecast_corruption_count"] += 1.0
        elif kind == "action":
            target["robustness_action_corruption_count"] += 1.0
        elif kind == "asset":
            target["robustness_asset_unavailable_time_step_count"] += 1.0
        if mode == "missing" or (application.get("module") == "asset" and kind == "observation"):
            target["robustness_missing_observation_count"] += 1.0
        if mode == "dropout" or (application.get("module") == "asset" and kind == "action"):
            target["robustness_action_dropout_count"] += 1.0

    @classmethod
    def _empty_summary(cls) -> Dict[str, float]:
        return {key: 0.0 for key in cls.KPI_KEYS}

    @staticmethod
    def _record_has_any_application(record: Mapping[str, Any]) -> bool:
        return any(
            len(record.get(key, set())) > 0
            for key in ("observation", "forecast", "action", "asset")
        )

    @staticmethod
    def _public_record(record: Mapping[str, Any]) -> Mapping[str, Any]:
        result = {}
        for key in record:
            if key == "applications":
                continue
            value = record[key]
            result[key] = sorted(value) if isinstance(value, set) else value
        result["applications"] = list(record.get("applications", []))
        return result

    def _zero_observation_values(self) -> Mapping[str, float]:
        return {
            "robustness_active": 0.0,
            "robustness_observation_corruption_count_previous": 0.0,
            "robustness_forecast_corruption_count_previous": 0.0,
            "robustness_action_corruption_count_previous": 0.0,
            "robustness_asset_unavailable_count": 0.0,
        }

    def _append_action_history(self, target_key: str, step: int, value: float):
        history = self._action_history.setdefault(target_key, [])
        if history and history[-1][0] == int(step):
            history[-1] = (int(step), float(value))
        else:
            history.append((int(step), float(value)))
        max_len = max(self._max_delay_steps + 2, 3)
        if len(history) > max_len:
            del history[:-max_len]

    def _record_applied_action(self, target_key: str, step: int, value: float):
        step_int = int(step)
        val = float(value)
        history = self._applied_action_history.setdefault(target_key, [])
        if history and history[-1][0] == step_int:
            history[-1] = (step_int, val)
        else:
            history.append((step_int, val))
        if len(history) > 2:
            del history[:-2]

    def _last_applied_action_before(self, target_key: str, step: int) -> float:
        step_int = int(step)
        history = self._applied_action_history.get(target_key, ())
        for recorded_step, value in reversed(history):
            if recorded_step < step_int:
                return float(value)
        return 0.0

    def _noise(self, event: RobustnessEvent, target_key: str, step: int, std: float) -> float:
        if std == 0.0:
            return 0.0
        payload = f"{self.random_seed}:{event.event_id}:{step}:{target_key}"
        namespace = getattr(self.env, "random_stream_namespace", None)
        payload = (payload if namespace is None else f"{payload}:{namespace}").encode("utf-8")
        seed = int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")
        return float(np.random.RandomState(seed).normal(0.0, std))

    def _event_replacement_value(self, event: RobustnessEvent) -> float:
        if event.replacement_value is not None and np.isfinite(event.replacement_value):
            return float(event.replacement_value)
        return float(self.missing_replacement_value)

    def _module_enabled(self, module: str) -> bool:
        return bool(self.modules_enabled.get(self.MODULE_ALIASES.get(module, module), False))

    def _global_time_step(self) -> int:
        start = int(getattr(getattr(self.env, "episode_tracker", None), "episode_start_time_step", 0) or 0)
        return start + int(getattr(self.env, "time_step", 0) or 0)

    def _layout_signature(self):
        building_names = tuple(building.name for building in getattr(self.env, "buildings", []))
        action_names = tuple(tuple(building.active_actions) for building in getattr(self.env, "buildings", []))
        observation_names = tuple(tuple(building.flat_observation_order) for building in getattr(self.env, "buildings", []))
        topology_version = int(getattr(self.env, "topology_version", 0) or 0)
        return building_names, action_names, observation_names, topology_version, getattr(self.env, "interface", "flat")

    @staticmethod
    def _adjust_space_bounds(space: Any, low_value: float, high_value: float):
        if isinstance(space, list):
            return [CityLearnRobustnessService._adjust_space_bounds(item, low_value, high_value) for item in space]

        if isinstance(space, spaces.Dict):
            if "tables" in space.spaces and "edges" in space.spaces:
                return spaces.Dict(
                    {
                        key: (
                            CityLearnRobustnessService._adjust_space_bounds(value, low_value, high_value)
                            if key == "tables"
                            else value
                        )
                        for key, value in space.spaces.items()
                    }
                )
            return spaces.Dict(
                {
                    key: CityLearnRobustnessService._adjust_space_bounds(value, low_value, high_value)
                    for key, value in space.spaces.items()
                }
            )

        if isinstance(space, spaces.Box) and np.issubdtype(space.dtype, np.floating):
            low = np.minimum(space.low, low_value).astype(space.dtype)
            high = np.maximum(space.high, high_value).astype(space.dtype)
            return spaces.Box(low=low, high=high, dtype=space.dtype)

        return space

    @staticmethod
    def _parameter_missing(value: Any) -> bool:
        if isinstance(value, str):
            return value.strip() == ""
        return value is None or (pd.api.types.is_scalar(value) and bool(pd.isna(value)))

    @classmethod
    def _optional_float(cls, value: Any, *, path: str) -> Optional[float]:
        if cls._parameter_missing(value):
            return None
        return cls._finite_float(value, path=path)

    @staticmethod
    def _finite_float(value: Any, *, path: str) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{path} must be a finite number when supplied.") from exc
        if isinstance(value, (bool, np.bool_)) or not np.isfinite(parsed):
            raise ValueError(f"{path} must be a finite number when supplied.")
        return parsed

    @staticmethod
    def _int_required(value: Any, *, path: str) -> int:
        try:
            parsed = Decimal(str(value))
        except InvalidOperation as exc:
            raise ValueError(f"{path} must be a finite integer.") from exc
        if not parsed.is_finite() or parsed != parsed.to_integral_value():
            raise ValueError(f"{path} must be a finite integer.")
        return int(parsed)
