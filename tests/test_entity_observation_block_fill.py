"""The entity tables filled row by row are the tables filled one value at a time (#495).

The reference below is the per-value filling that the entity interface used before #495: one `_set_obs_value` call per
feature for the charger, EV, storage and PV rows, one call per item for every other mapping, and `np.clip`/`np.isfinite`
in the battery efficiency helpers. It runs on the same state, at the same point of the step, as the env's own payload,
and every table, edge and meta entry must match bit for bit.
"""
from __future__ import annotations

import copy
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pytest

from citylearn.agents.baseline import BusinessAsUsualAgent, RBCCommunityPolicy
from citylearn.citylearn import CityLearnEnv
from citylearn.internal import entity_observations
from citylearn.internal.entity_interface import CityLearnEntityInterfaceService as Entity
from citylearn.internal.entity_observations import ObservationContext

DATASETS = Path(__file__).resolve().parents[1] / 'data' / 'datasets'
ALL_BUNDLES = (
    'entity_core_electrical', 'entity_community_operational', 'entity_forecasts_existing', 'entity_forecasts_derived',
    'entity_temporal_derived', 'entity_action_feedback', 'entity_demand_response', 'entity_robustness',
)


# ---------------------------------------------------------------------------------------------------------------------
# Per-value reference (the filling before #495, kept verbatim apart from the function names).
# ---------------------------------------------------------------------------------------------------------------------

def reference_fill_obs_row_sparse(row, feature_cols, values):
    for name, value in values.items():
        Entity._set_obs_value(row, feature_cols, name, value)


def reference_storage_limit_one_way_efficiency(self, storage, max_power_kw, energy_kwh, step_hours, *, charging, fallback):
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
        if not np.isfinite(efficiency) or efficiency <= 0.0:
            return fallback
        one_way = float(np.clip(efficiency, 1.0e-6, 1.0) ** 0.5)
        limited = min(max_energy, energy_kwh / one_way if charging else energy_kwh * one_way)
    return one_way


def reference_declared_one_way_efficiency(self, battery, charging):
    value = getattr(battery, "charging_efficiency" if charging else "discharging_efficiency", None)
    if value is None:
        return None
    value = self._safe_scalar(value, np.nan)
    return float(np.clip(value, 1.0e-6, 1.0)) if np.isfinite(value) and value > 0.0 else None


def reference_battery_one_way_efficiency(self, battery, power_kw, charging=True):
    declared = self._declared_one_way_efficiency(battery, charging)
    if declared is not None:
        return declared
    fallback = self._safe_scalar(getattr(battery, "one_way_efficiency", 1.0), 1.0)
    get_current_efficiency = getattr(battery, "get_current_efficiency", None)
    if not callable(get_current_efficiency):
        return float(np.clip(fallback, 1.0e-6, 1.0))
    efficiency = self._safe_scalar(get_current_efficiency(max(self._safe_scalar(power_kw, 0.0), 0.0)), np.nan)
    if not np.isfinite(efficiency) or efficiency <= 0.0:
        return float(np.clip(fallback, 1.0e-6, 1.0))
    return float(np.clip(efficiency, 1.0e-6, 1.0) ** 0.5)


def reference_fill_charger_rows(entity: Entity, context: ObservationContext) -> None:
    env = entity.env
    t, endogenous_t, step_hours = context.time_step, context.endogenous_time_step, context.step_hours
    core_bundle_enabled, action_feedback_bundle_enabled = context.core, context.action_feedback
    for ref in entity._charger_refs:
        charger = env.buildings[ref.building_index]._charger_lookup[ref.charger_id]
        sim = charger.charger_simulation
        row = entity._charger_obs[ref.row]
        static_values = entity._charger_static_values.get(ref.row, {})
        state = entity._safe_index(sim.electric_vehicle_charger_state, t, np.nan)
        connected = charger.connected_electric_vehicle is not None and state == 1
        incoming = charger.incoming_electric_vehicle is not None and state == 2
        commanded_energy = entity._safe_index(charger.past_charging_action_values_kwh, endogenous_t, 0.0)
        applied_energy = (
            entity._safe_index(charger.electricity_consumption, endogenous_t, 0.0)
            if core_bundle_enabled else 0.0
        )
        required_soc = entity._safe_index(sim.electric_vehicle_required_soc_departure, t, -0.1)
        departure_steps = entity._safe_index(sim.electric_vehicle_departure_time, t, -1.0)
        max_charging_power = entity._safe_scalar(static_values.get("max_charging_power_kw"), 0.0)
        max_discharging_power = entity._safe_scalar(static_values.get("max_discharging_power_kw"), 0.0)
        charge_efficiency_at_max = entity._safe_scalar(static_values.get("charge_efficiency_at_max_ratio"), 1.0)
        discharge_efficiency_at_max = entity._safe_scalar(static_values.get("discharge_efficiency_at_max_ratio"), 1.0)
        incoming_required_soc = required_soc if incoming else -0.1
        incoming_departure_steps = departure_steps if incoming else -1.0
        incoming_hours_until_departure = (
            incoming_departure_steps * step_hours
            if incoming and incoming_departure_steps >= 0.0
            else -1.0
        )

        # AC-side conversion from the charger terminals to stored EV energy and back: the charger efficiency
        # times the EV battery's one-way efficiency, both at full charger power (#421).
        charge_conversion = charge_efficiency_at_max
        discharge_conversion = discharge_efficiency_at_max
        if connected:
            connected_ev = charger.connected_electric_vehicle
            current_soc = entity._safe_scalar(connected_ev.battery.soc[connected_ev.observation_soc_index(endogenous_t)], -0.1)
            battery_capacity = entity._safe_scalar(connected_ev.battery.capacity, -1.0)
            hours_until_departure = departure_steps * step_hours if departure_steps >= 0.0 else -1.0
            charge_conversion = max(charge_efficiency_at_max * entity._battery_one_way_efficiency(
                connected_ev.battery, max_charging_power * charge_efficiency_at_max
            ), 1.0e-6)
            discharge_conversion = max(discharge_efficiency_at_max * entity._battery_one_way_efficiency(
                connected_ev.battery, max_discharging_power / max(discharge_efficiency_at_max, 1.0e-6), charging=False
            ), 1.0e-6)
            if core_bundle_enabled:
                energy_to_required_soc = max((required_soc - current_soc) * max(battery_capacity, 0.0), 0.0)
                # AC power at the charger that stores `energy_to_required_soc` by departure.
                required_average_power = (
                    energy_to_required_soc / (max(hours_until_departure, 1.0e-6) * charge_conversion)
                    if energy_to_required_soc > 0.0 else 0.0
                )
                avg_power_to_departure = required_average_power
                charging_slack = max_charging_power - required_average_power
                if hours_until_departure == 0.0 and energy_to_required_soc > 0.0:
                    # Departing now with energy missing: the division above reached ~1e7 kW, far outside the
                    # observation bound. Saturate within the bound and keep the meaning "not deliverable in time":
                    # the required power is at least the charger's and the slack is negative.
                    required_average_power = max(
                        max(battery_capacity, 0.0) / (max(step_hours, 1.0e-6) * charge_conversion), max_charging_power
                    )
                    avg_power_to_departure = required_average_power
                    charging_slack = -required_average_power
                if hours_until_departure < 0.0:
                    # Unknown deadline: no prescribed average rate or urgency.
                    required_average_power = avg_power_to_departure = 0.0
                    charging_slack = charging_priority = 0.0
                elif energy_to_required_soc <= 0.0:
                    charging_priority = 0.0
                elif hours_until_departure <= 0.0 or max_charging_power <= 0.0:
                    charging_priority = 1.0
                else:
                    charging_priority = np.clip(required_average_power / max(max_charging_power, 1.0e-6), 0.0, 1.0)
            else:
                energy_to_required_soc = 0.0
                avg_power_to_departure = 0.0
                required_average_power = 0.0
                charging_slack = 0.0
                charging_priority = 0.0
        else:
            current_soc = -0.1
            battery_capacity = -1.0
            hours_until_departure = -1.0
            energy_to_required_soc = 0.0
            avg_power_to_departure = 0.0
            required_average_power = 0.0
            charging_slack = 0.0
            charging_priority = 0.0

        entity._set_obs_value(row, entity._charger_feature_cols, "connected_state", 1.0 if connected else 0.0)
        entity._set_obs_value(row, entity._charger_feature_cols, "incoming_state", 1.0 if incoming else 0.0)
        entity._set_obs_value(row, entity._charger_feature_cols, "connected_ev_soc", current_soc)
        entity._set_obs_value(row, entity._charger_feature_cols, "connected_ev_required_soc_departure", required_soc if connected else -0.1)
        entity._set_obs_value(row, entity._charger_feature_cols, "connected_ev_battery_capacity_kwh", battery_capacity)
        entity._set_obs_value(
            row,
            entity._charger_feature_cols,
            "connected_ev_departure_time_step",
            entity._safe_index(sim.electric_vehicle_departure_time, t, -1.0) if connected else -1.0,
        )
        entity._set_obs_value(
            row,
            entity._charger_feature_cols,
            "incoming_ev_estimated_soc_arrival",
            entity._safe_index(sim.electric_vehicle_estimated_soc_arrival, t, -0.1) if incoming else -0.1,
        )
        entity._set_obs_value(
            row,
            entity._charger_feature_cols,
            "incoming_ev_estimated_arrival_time_step",
            entity._safe_index(sim.electric_vehicle_estimated_arrival_time, t, -1.0) if incoming else -1.0,
        )
        entity._set_obs_value(row, entity._charger_feature_cols, "last_charged_kwh", commanded_energy)
        if core_bundle_enabled:
            charger_decision_metrics = entity._charger_core_decision_metrics(
                building=env.buildings[ref.building_index],
                charger=charger,
                connected=connected,
                current_soc=current_soc,
                battery_capacity=battery_capacity,
                required_soc=required_soc,
                energy_to_required_soc=energy_to_required_soc,
                required_average_power=required_average_power,
                hours_until_departure=hours_until_departure,
                max_charging_power=max_charging_power,
                max_discharging_power=max_discharging_power,
                charge_conversion=charge_conversion,
                discharge_conversion=discharge_conversion,
                step_hours=step_hours,
                current_power_kw=applied_energy / step_hours,
            )
            entity._set_obs_value(row, entity._charger_feature_cols, "commanded_power_kw", commanded_energy / step_hours)
            entity._set_obs_value(row, entity._charger_feature_cols, "applied_power_kw", applied_energy / step_hours)
            entity._set_obs_value(row, entity._charger_feature_cols, "applied_energy_kwh_step", applied_energy)
            entity._set_obs_value(row, entity._charger_feature_cols, "hours_until_departure", hours_until_departure)
            entity._set_obs_value(
                row,
                entity._charger_feature_cols,
                "time_until_departure_ratio",
                np.clip(hours_until_departure / 24.0, 0.0, 1.0) if connected and hours_until_departure >= 0.0 else -1.0,
            )
            entity._set_obs_value(row, entity._charger_feature_cols, "energy_to_required_soc_kwh", energy_to_required_soc)
            entity._set_obs_value(row, entity._charger_feature_cols, "required_average_power_kw", required_average_power)
            entity._set_obs_value(row, entity._charger_feature_cols, "avg_power_to_departure_kw", avg_power_to_departure)
            entity._set_obs_value(row, entity._charger_feature_cols, "charging_slack_kw", charging_slack)
            entity._set_obs_value(row, entity._charger_feature_cols, "charging_priority_ratio", charging_priority)
            entity._fill_obs_row_sparse(row, entity._charger_feature_cols, charger_decision_metrics)
            entity._set_obs_value(row, entity._charger_feature_cols, "incoming_ev_required_soc_departure", incoming_required_soc)
            entity._set_obs_value(row, entity._charger_feature_cols, "incoming_ev_departure_time_step", incoming_departure_steps)
            entity._set_obs_value(row, entity._charger_feature_cols, "incoming_ev_hours_until_departure", incoming_hours_until_departure)
            entity._set_obs_value(
                row,
                entity._charger_feature_cols,
                "incoming_ev_time_until_departure_ratio",
                (
                    np.clip(incoming_hours_until_departure / 24.0, 0.0, 1.0)
                    if incoming and incoming_hours_until_departure >= 0.0
                    else -1.0
                ),
            )
        if action_feedback_bundle_enabled and context.charger_action_feedback:
            entity._fill_obs_row_sparse(
                row,
                entity._charger_feature_cols,
                entity._charger_action_feedback_metrics(charger, endogenous_t, step_hours),
            )


def reference_fill_ev_rows(entity: Entity, context: ObservationContext) -> None:
    env = entity.env
    endogenous_t, core_bundle_enabled = context.endogenous_time_step, context.core
    for i, ev in enumerate(env.electric_vehicles):
        row = entity._ev_obs[i]
        soc = entity._safe_scalar(ev.battery.soc[ev.observation_soc_index(endogenous_t)], 0.0)
        capacity = entity._safe_scalar(ev.battery.capacity, 0.0)
        depth_of_discharge = entity._safe_scalar(ev.battery.depth_of_discharge, 0.0)
        entity._set_obs_value(row, entity._ev_feature_cols, "soc", soc)
        entity._set_obs_value(row, entity._ev_feature_cols, "battery_capacity_kwh", capacity)
        entity._set_obs_value(row, entity._ev_feature_cols, "depth_of_discharge_ratio", depth_of_discharge)
        if core_bundle_enabled:
            soc_min = max(1.0 - depth_of_discharge, 0.0)
            soc_max = entity._soc_max(ev.battery)
            energy_available = max((soc - soc_min) * max(capacity, 0.0), 0.0)
            energy_to_full = entity._energy_to_full_kwh(
                ev.battery, soc, max(capacity, 0.0), max((soc_max - soc) * max(capacity, 0.0), 0.0)
            )
            entity._set_obs_value(row, entity._ev_feature_cols, "soc_ratio", soc)
            entity._set_obs_value(row, entity._ev_feature_cols, "soc_min_ratio", soc_min)
            entity._set_obs_value(row, entity._ev_feature_cols, "soc_max_ratio", soc_max)
            entity._set_obs_value(row, entity._ev_feature_cols, "energy_available_kwh", energy_available)
            entity._set_obs_value(row, entity._ev_feature_cols, "energy_to_full_kwh", energy_to_full)


def reference_fill_storage_rows(entity: Entity, context: ObservationContext) -> None:
    env = entity.env
    endogenous_t, step_hours = context.endogenous_time_step, context.step_hours
    settled = context.time_step > 0
    core_bundle_enabled, action_feedback_bundle_enabled = context.core, context.action_feedback
    for ref in entity._storage_refs:
        building = env.buildings[ref.building_index]
        storage = building.electrical_storage
        row = entity._storage_obs[ref.row]
        capacity = entity._safe_scalar(getattr(storage, "capacity", 0.0), 0.0)
        nominal_power = entity._safe_scalar(getattr(storage, "nominal_power", 0.0), 0.0)
        soc = entity._safe_scalar(storage.soc[endogenous_t], 0.0)
        efficiency_history = getattr(storage, "efficiency_history", None)
        if efficiency_history is not None and len(efficiency_history) > 0:
            base_efficiency = entity._safe_scalar(efficiency_history[0], 1.0)
        else:
            base_efficiency = entity._safe_scalar(getattr(storage, "efficiency", 1.0), 1.0)
        # `one_way_efficiency_ratio` is the one-way efficiency, the square root of the current round-trip
        # efficiency.
        one_way_efficiency = entity._safe_scalar(
            getattr(storage, "one_way_efficiency", base_efficiency ** 0.5),
            base_efficiency ** 0.5,
        )
        entity._set_obs_value(row, entity._storage_feature_cols, "soc", soc)
        entity._set_obs_value(row, entity._storage_feature_cols, "capacity_kwh", capacity)
        entity._set_obs_value(row, entity._storage_feature_cols, "nominal_power_kw", nominal_power)
        entity._set_obs_value(
            row,
            entity._storage_feature_cols,
            "electricity_consumption_kwh",
            entity._safe_scalar(building.electrical_storage_electricity_consumption[endogenous_t], 0.0) if settled else 0.0,
        )
        entity._set_obs_value(
            row,
            entity._storage_feature_cols,
            "min_charge_power_kw",
            entity._safe_scalar(getattr(storage, "min_charge_power", 0.0), 0.0),
        )
        entity._set_obs_value(
            row,
            entity._storage_feature_cols,
            "min_discharge_power_kw",
            entity._safe_scalar(getattr(storage, "min_discharge_power", 0.0), 0.0),
        )
        entity._set_obs_value(row, entity._storage_feature_cols, "efficiency_ratio", base_efficiency)
        entity._set_obs_value(row, entity._storage_feature_cols, "one_way_efficiency_ratio", one_way_efficiency)
        if core_bundle_enabled:
            depth_of_discharge = entity._safe_scalar(getattr(storage, "depth_of_discharge", 1.0), 1.0)
            soc_min = max(1.0 - depth_of_discharge, 0.0)
            soc_max = entity._soc_max(storage)
            current_energy = soc * max(capacity, 0.0)
            energy_to_full = entity._energy_to_full_kwh(
                storage, soc, max(capacity, 0.0), max(soc_max * capacity - current_energy, 0.0)
            )
            energy_available = max((soc - soc_min) * max(capacity, 0.0), 0.0)
            max_charge_power = (
                entity._safe_scalar(storage.get_max_input_power(), nominal_power)
                if hasattr(storage, "get_max_input_power")
                else nominal_power
            )
            max_discharge_power = (
                entity._safe_scalar(storage.get_max_output_power(), nominal_power)
                if hasattr(storage, "get_max_output_power")
                else nominal_power
            )
            decision_metrics = entity._storage_core_decision_metrics(
                building=building,
                storage=storage,
                soc=soc,
                capacity=capacity,
                nominal_power=nominal_power,
                soc_min=soc_min,
                energy_to_full=energy_to_full,
                energy_available=energy_available,
                max_charge_power=max_charge_power,
                max_discharge_power=max_discharge_power,
                one_way_efficiency=entity._safe_scalar(
                    getattr(storage, "one_way_efficiency", None),
                    entity._safe_scalar(getattr(storage, "efficiency", base_efficiency), base_efficiency) ** 0.5,
                ),
                step_hours=step_hours,
                include_headroom=True,
                current_power_kw=(
                    entity._safe_scalar(
                        building.electrical_storage_electricity_consumption[endogenous_t],
                        0.0,
                    ) / step_hours
                    if settled else 0.0
                ),
                soc_max=soc_max,
            )
            entity._set_obs_value(row, entity._storage_feature_cols, "electrical_storage_soc_ratio", soc)
            entity._set_obs_value(row, entity._storage_feature_cols, "max_charge_power_kw", max_charge_power)
            entity._set_obs_value(row, entity._storage_feature_cols, "max_discharge_power_kw", max_discharge_power)
            entity._set_obs_value(row, entity._storage_feature_cols, "energy_to_full_kwh", energy_to_full)
            entity._set_obs_value(row, entity._storage_feature_cols, "energy_available_kwh", energy_available)
            entity._fill_obs_row_sparse(row, entity._storage_feature_cols, decision_metrics)
            entity._set_obs_value(
                row,
                entity._storage_feature_cols,
                "current_efficiency_ratio",
                entity._safe_scalar(getattr(storage, "efficiency", base_efficiency), base_efficiency),
            )
            entity._set_obs_value(
                row,
                entity._storage_feature_cols,
                "degraded_capacity_kwh",
                entity._safe_scalar(getattr(storage, "degraded_capacity", capacity), capacity),
            )
            entity._set_obs_value(row, entity._storage_feature_cols, "soc_min_ratio", soc_min)
        if action_feedback_bundle_enabled:
            entity._fill_obs_row_sparse(
                row,
                entity._storage_feature_cols,
                entity._storage_action_feedback_metrics(building, endogenous_t, step_hours),
            )


def reference_fill_pv_rows(entity: Entity, context: ObservationContext) -> None:
    env = entity.env
    endogenous_t, step_hours = context.endogenous_time_step, context.step_hours
    settled = context.time_step > 0
    if entity._pv_features:
        for ref in entity._pv_refs:
            building = env.buildings[ref.building_index]
            row = entity._pv_obs[ref.row]
            generation_energy = abs(entity._safe_index(building.solar_generation, endogenous_t, 0.0)) if settled else 0.0
            installed_power = entity._safe_scalar(getattr(building.pv, "nominal_power", 0.0), 0.0)
            generation_power = generation_energy / step_hours
            entity._set_obs_value(row, entity._pv_feature_cols, "generation_power_kw", generation_power)
            entity._set_obs_value(row, entity._pv_feature_cols, "generation_energy_kwh_step", generation_energy)
            entity._set_obs_value(row, entity._pv_feature_cols, "installed_power_kw", installed_power)
            entity._set_obs_value(
                row,
                entity._pv_feature_cols,
                "generation_capacity_factor_ratio",
                generation_power / installed_power if installed_power > 0.0 else 0.0,
            )



# ---------------------------------------------------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------------------------------------------------

def per_value_payload(service, monkeypatch, skip=()):
    """The payload of the current time boundary, filled one value at a time by the reference above."""

    with monkeypatch.context() as patch:
        patch.setattr(service, '_fill_obs_row_sparse', reference_fill_obs_row_sparse)
        for name, function in (
            ('_storage_limit_one_way_efficiency', reference_storage_limit_one_way_efficiency),
            ('_declared_one_way_efficiency', reference_declared_one_way_efficiency),
            ('_battery_one_way_efficiency', reference_battery_one_way_efficiency),
        ):
            patch.setattr(service, name, function.__get__(service))
        context = entity_observations.context_for(service, skip)
        entity_observations.reset_buffers(service)
        building_data = entity_observations.fill_building_rows(service, context)
        entity_observations.fill_district_row(service, context, building_data)
        reference_fill_charger_rows(service, context)
        reference_fill_ev_rows(service, context)
        reference_fill_storage_rows(service, context)
        reference_fill_pv_rows(service, context)
        entity_observations.fill_deferrable_rows(service, context)
        entity_observations.fill_relation_masks(service, context)
        entity_observations.sanitize_tables(service)
        return entity_observations.snapshot_payload(service, context)


def assert_bitwise_equal(actual, expected, label):
    assert list(actual) == list(expected), label
    for group in ('tables', 'edges'):
        assert list(actual[group]) == list(expected[group]), f'{label} {group}'
        for name, value in actual[group].items():
            reference = expected[group][name]
            assert value.dtype == reference.dtype and value.shape == reference.shape, f'{label} {group}/{name}'
            assert value.tobytes() == reference.tobytes(), f'{label} {group}/{name} differs'
    assert actual['meta'] == expected['meta'], f'{label} meta'


def schema(name, **overrides):
    root = DATASETS / name
    value = json.loads((root / 'schema.json').read_text())
    value['root_directory'] = str(root)
    value['observation_bundles'] = {bundle: True for bundle in ALL_BUNDLES}
    value['interface'] = 'entity'
    value.update(overrides)
    return value


CASES = {
    # Chargers with EVs plugging and unplugging, a battery, PV and deferrable appliances; two episodes.
    'pt_rec_4': (lambda: CityLearnEnv(
        schema('pt_rec_4'), simulation_start_time_step=0, simulation_end_time_step=95, episode_time_steps=48,
        random_episode_split=False, rolling_episode_split=False, render_mode='none'), 2),
    # Three-phase electrical service limits and phase headroom.
    'three_phase': (lambda: CityLearnEnv(
        schema('citylearn_three_phase_electrical_service_demo'), simulation_start_time_step=0,
        simulation_end_time_step=47, episode_time_steps=48, random_episode_split=False, rolling_episode_split=False,
        render_mode='none'), 1),
    # A member joins and the tables are resized during the episode.
    'topology': (lambda: CityLearnEnv(
        schema('citylearn_three_phase_dynamic_topology_demo'), simulation_start_time_step=990,
        simulation_end_time_step=1069, episode_time_steps=80, random_episode_split=False,
        rolling_episode_split=False, render_mode='none'), 1),
}


@pytest.mark.parametrize('case', sorted(CASES))
def test_block_filled_payload_matches_per_value_reference(case, monkeypatch):
    build, episodes = CASES[case]
    env = build()
    try:
        agent = RBCCommunityPolicy(env)
        service = env._entity_service
        skips = ((), BusinessAsUsualAgent.UNREAD_OBSERVATION_GROUPS, Entity.OPTIONAL_OBSERVATION_GROUPS)
        connected, versions = 0, set()
        for _ in range(episodes):
            observations, _ = env.reset(seed=0)
            assert_bitwise_equal(observations, per_value_payload(service, monkeypatch), f'{case} reset')
            done = False
            while not done:
                observations, _, terminated, truncated, _ = env.step(agent.predict(observations, deterministic=True))
                done = terminated or truncated
                label = f'{case} t={env.time_step}'
                # The env's own payload, built after the actions, against the reference on the same state.
                assert_bitwise_equal(observations, per_value_payload(service, monkeypatch), label)
                for skip in skips:
                    assert_bitwise_equal(
                        service.observation_payload(skip=skip), per_value_payload(service, monkeypatch, skip),
                        f'{label} skip={skip}',
                    )
                connected += int(observations['edges']['charger_to_ev_connected_mask'].sum())
                versions.add(int(observations['meta']['topology_version']))
        if case == 'pt_rec_4':
            assert connected > 0, 'no EV was connected: the charger rows were not exercised'
        if case == 'topology':
            assert len(versions) > 1, 'no topology event happened in the window'
    finally:
        env.close()


# ---------------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------------

EDGE_VALUES = [
    0.0, -0.0, 1.0, -2.5, 1.0e-7, 0.3, True, False, np.float32(0.3), np.float64(-1.25), np.int64(2), 3, np.array(3.0),
    float('nan'), float('inf'), -float('inf'), None, 'bad', '2.3', [1.0], {'a': 1.0},
]


def test_row_fill_writes_the_values_of_one_set_obs_value_per_item():
    names = [f'f{i}' for i in range(len(EDGE_VALUES))]
    feature_cols = {name: i for i, name in enumerate(names)}
    values = {'unknown': 5.0, **dict(zip(names, EDGE_VALUES)), 'other_unknown': None}
    for dtype in (np.float32, np.float64):
        expected = np.full(len(names), 7.0, dtype=dtype)
        reference_fill_obs_row_sparse(expected, feature_cols, values)
        actual = np.full(len(names), 7.0, dtype=dtype)
        Entity._fill_obs_row_sparse(actual, feature_cols, values)
        assert actual.tobytes() == expected.tobytes()


def test_efficiency_clip_matches_numpy_clip_bit_for_bit():
    rng = np.random.default_rng(0)
    values = [1.0e-6, 1.0, 1.0e-6 * (1 + 2 ** -52), 1.0 - 2 ** -53, 1.0 + 2 ** -52, 5.0e-324, 1.0e-300, 1.0e300,
              0.5, 0.9, 0.95, 0.999999, 2.0, 1.0e-7]
    values += [float(v) for v in rng.uniform(0.0, 1.2, 2000)] + [float(v) for v in rng.uniform(1.0e-8, 1.0e-5, 500)]
    # Zero, negative zero and negative values reach `_clip_efficiency` through the fallback efficiency.
    values += [0.0, -0.0, -5.0e-324, -1.0e-7, -0.5, -1.0, -1.0e300]
    # The old one-way power was a NumPy float64 scalar power; it would differ if np.clip returned an array.
    assert type(np.clip(0.5, 1.0e-6, 1.0)) is np.float64
    for value in values:
        assert Entity._clip_efficiency(value).hex() == float(np.clip(value, 1.0e-6, 1.0)).hex()
        assert Entity._one_way_from_round_trip(value).hex() == float(np.clip(value, 1.0e-6, 1.0) ** 0.5).hex()
        assert type(Entity._clip_efficiency(value)) is float and type(Entity._one_way_from_round_trip(value)) is float
    for value in (0.0, -0.0, 1.0, float('nan'), float('inf'), -float('inf'), 1.0e308, -1.0e308, 5.0e-324):
        assert math.isfinite(value) == bool(np.isfinite(value))


# ---------------------------------------------------------------------------------------------------------------------
# Derived forecast settings
# ---------------------------------------------------------------------------------------------------------------------

def forecast_env(**settings):
    return CityLearnEnv(
        schema('pt_rec_4', derived_forecasts=settings), simulation_start_time_step=0, simulation_end_time_step=23,
        episode_time_steps=24, random_episode_split=False, rolling_episode_split=False, render_mode='none')


class CountingSettings(dict):
    """Derived forecast settings that count how often their items are read to build the settings key."""

    reads = 0

    def items(self):
        self.reads += 1
        return super().items()


def test_derived_forecast_settings_are_read_once_per_observation_call(monkeypatch):
    env = forecast_env(load_pv_method='daily_persistence')
    try:
        env.reset(seed=0)
        service = env._entity_service
        settings = CountingSettings(env.schema['derived_forecasts'])
        env.schema['derived_forecasts'] = settings
        validations = []
        original = Entity._validated_derived_forecast_config
        monkeypatch.setattr(Entity, '_validated_derived_forecast_config',
                            lambda self, raw: validations.append(dict(raw)) or original(self, raw))
        service._derived_forecast_config_cache = None
        payload = service.observation_payload()
        # One settings key and one validation per call, for every building, every horizon and the meta.
        assert settings.reads == 1 and len(validations) == 1
        assert service._observation_forecast_config is None
        assert payload['meta']['forecast_config']['load_pv_method'] == 'daily_persistence'
        service.observation_payload()
        assert settings.reads == 2 and len(validations) == 1

        # Outside a call the settings are read again, so a change between calls is seen.
        settings['load_pv_method'] = 'actual_future'
        assert service._derived_forecast_config()['method'] == 'actual_future'
        assert service.observation_payload()['meta']['forecast_config']['load_pv_method'] == 'actual_future'
    finally:
        env.close()


def test_invalid_derived_forecast_settings_still_raise_and_leave_no_call_state():
    env = forecast_env(load_pv_method='daily_persistence')
    try:
        env.reset(seed=0)
        service = env._entity_service
        env.schema['derived_forecasts']['load_pv_method'] = 'oracle'
        with pytest.raises(ValueError, match='load_pv_method'):
            service.observation_payload()
        assert service._observation_forecast_config is None
        env.schema['derived_forecasts']['load_pv_method'] = 'daily_persistence'
        assert service.observation_payload()['meta']['forecast_config']['load_pv_method'] == 'daily_persistence'
    finally:
        env.close()


def test_call_state_is_not_copied_or_pickled():
    env = forecast_env()
    try:
        env.reset(seed=0)
        service = env._entity_service
        service._observation_forecast_config = {'config': {'method': 'stale'}}
        assert service.__getstate__()['_observation_forecast_config'] is None
        assert pickle.loads(pickle.dumps(service))._observation_forecast_config is None
        assert copy.deepcopy(service)._observation_forecast_config is None
    finally:
        env.close()
