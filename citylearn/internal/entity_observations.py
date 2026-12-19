# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Populate entity observation tables and relation masks for one time boundary.

The facade owns topology-aware buffers and feature helpers. Population uses the
current exogenous index and previous settled endogenous index, then sanitises
buffers and returns independent copies. Fault/information masking remains in the
observation contract and robustness services at their established outer stages.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Collection, Dict, List, Mapping, Optional

import numpy as np

if TYPE_CHECKING:
    from citylearn.internal.entity_interface import CityLearnEntityInterfaceService


@dataclass(frozen=True)
class ObservationContext:
    time_step: int
    endogenous_time_step: int
    step_hours: float
    core: bool
    community: bool
    forecast: bool
    derived_forecast: bool
    temporal: bool
    action_feedback: bool
    demand_response: bool
    robustness: bool
    market: bool = False
    flexible_capacity: bool = True
    charger_action_feedback: bool = True
    deferrable_action_feedback: bool = True


def context_for(entity: "CityLearnEntityInterfaceService", skip: Collection[str] = ()) -> ObservationContext:
    """Context of this time boundary; the groups in `skip` (:py:attr:`OPTIONAL_OBSERVATION_GROUPS`) are not filled."""

    unknown = sorted(set(skip) - set(entity.OPTIONAL_OBSERVATION_GROUPS))
    if unknown:
        raise ValueError(f'Unknown observation groups {unknown}; expected some of {list(entity.OPTIONAL_OBSERVATION_GROUPS)}.')
    t = int(entity.env.time_step)
    return ObservationContext(
        t, max(t - 1, 0), entity._step_hours(),
        entity._bundle_enabled(entity.CORE_BUNDLE),
        entity._bundle_enabled(entity.COMMUNITY_BUNDLE),
        entity._bundle_enabled(entity.FORECAST_BUNDLE),
        entity._bundle_enabled(entity.DERIVED_FORECAST_BUNDLE) and 'derived_forecasts' not in skip,
        entity._bundle_enabled(entity.TEMPORAL_BUNDLE) and 'temporal' not in skip,
        entity._bundle_enabled(entity.ACTION_FEEDBACK_BUNDLE),
        entity._bundle_enabled(entity.DEMAND_RESPONSE_BUNDLE),
        entity._bundle_enabled(entity.ROBUSTNESS_BUNDLE),
        entity._bundle_enabled(entity.MARKET_BUNDLE),
        'flexible_capacity' not in skip,
        'charger_action_feedback' not in skip,
        'deferrable_action_feedback' not in skip,
    )


def reset_buffers(entity: "CityLearnEntityInterfaceService") -> None:
    entity._district_obs.fill(0.0)
    entity._building_obs.fill(0.0)
    entity._charger_obs[...] = entity._charger_static_obs
    entity._ev_obs.fill(0.0)
    entity._storage_obs[...] = entity._storage_static_obs
    entity._pv_obs[...] = entity._pv_static_obs
    entity._deferrable_appliance_obs.fill(0.0)


def fill_building_rows(entity: "CityLearnEntityInterfaceService", context: ObservationContext):
    env = entity.env
    t, endogenous_t, step_hours = context.time_step, context.endogenous_time_step, context.step_hours
    core_bundle_enabled, community_bundle_enabled = context.core, context.community
    temporal_bundle_enabled, derived_forecast_bundle_enabled = context.temporal, context.derived_forecast
    requires_building_electrical_metrics = core_bundle_enabled or community_bundle_enabled
    building_electrical_metrics: List[Mapping[str, float]] = []
    derived_forecast_community_values = (
        {
            label: {signal: 0.0 for signal in entity.DERIVED_FORECAST_DISTRICT_SIGNALS}
            for label, _ in entity._forecast_step_offsets
        }
        if derived_forecast_bundle_enabled else None
    )
    first_building_data: Dict[str, Any] = {}
    district_needed = set(entity._district_base_observation_names)
    active_sets = getattr(entity, "_building_active_observation_sets", None)

    for i, building in enumerate(env.buildings):
        row = entity._building_obs[i]
        row.fill(0.0)
        building_active = active_sets[i] if active_sets is not None and i < len(active_sets) else None
        # Exogenous signals are read at current t, while endogenous values come from
        # the latest settled transition (max(t-1, 0)) to avoid uninitialized buffers.
        raw_names = (
            entity._first_building_base_observation_names
            if i == 0
            else entity._building_base_observation_names
        )
        if building_active is not None:
            observation_names = tuple(
                name for name in raw_names
                if name in building_active
            )
            missing_district = tuple(
                name for name in district_needed
                if name not in first_building_data and name in building_active and name not in observation_names
            )
            if missing_district:
                observation_names = observation_names + missing_district
        else:
            observation_names = raw_names

        data = building._ops_service.get_observations_data(
            include_all=False,
            observation_names=observation_names,
        )
        if getattr(building, "escalators", None):
            building._ops_service.update_escalator_observations(
                data,
                observation_names,
                building.escalators,
            )

        for d_name in district_needed:
            if d_name not in first_building_data and d_name in data:
                first_building_data[d_name] = data[d_name]

        if building_active is not None:
            filtered_data = {k: v for k, v in data.items() if k in building_active}
            entity._fill_obs_row_sparse(row, entity._building_feature_cols, filtered_data)
        else:
            entity._fill_obs_row_sparse(row, entity._building_feature_cols, data)
        electrical_metrics = None
        if requires_building_electrical_metrics:
            electrical_metrics = entity._build_electrical_building_metrics(
                building=building,
                endogenous_t=endogenous_t,
                control_t=t,
                step_hours=step_hours,
                flexible_capacity=context.flexible_capacity,
            )

        if core_bundle_enabled and electrical_metrics is not None:
            entity._fill_obs_row_sparse(row, entity._building_feature_cols, electrical_metrics)

        # A quantity without a limit is unlimited, not 0 kW of headroom.
        entity._fill_obs_row_sparse(
            row,
            entity._building_feature_cols,
            entity._unlimited_headroom_values(building, control_t=t),
        )

        if community_bundle_enabled and electrical_metrics is not None:
            building_electrical_metrics.append(electrical_metrics)

        if temporal_bundle_enabled:
            entity._fill_obs_row_sparse(
                row,
                entity._building_feature_cols,
                entity._build_temporal_building_metrics(
                    building=building,
                    endogenous_t=endogenous_t,
                    settled=t > 0,
                ),
            )

        if derived_forecast_bundle_enabled:
            forecast_values = entity._build_derived_forecast_building_metrics(building=building, time_step=t)
            entity._fill_obs_row_sparse(row, entity._building_feature_cols, forecast_values)
            for label, _ in entity._forecast_step_offsets:
                target = derived_forecast_community_values[label]
                for signal in entity.DERIVED_FORECAST_DISTRICT_SIGNALS:
                    target[signal] += entity._safe_scalar(
                        forecast_values.get(f"forecast_{signal}_next_{label}_kw", 0.0),
                        0.0,
                    )

        if context.market:
            market_service = getattr(env, "_community_market_service", None)
            if market_service is not None:
                m_obs = market_service.observation_values_for_building(building.name)
                entity._fill_obs_row_sparse(
                    row,
                    entity._building_feature_cols,
                    {
                        "market_cleared_price": m_obs["market_cleared_price"],
                        "market_cleared_quantity_kwh": m_obs["market_cleared_quantity_kwh"],
                        "market_next_grid_import_price": m_obs["market_next_grid_import_price"],
                        "market_next_grid_export_price": m_obs["market_next_grid_export_price"],
                    },
                )

        inactive_cols = (
            entity._building_inactive_feature_cols[i]
            if hasattr(entity, "_building_inactive_feature_cols") and i < len(entity._building_inactive_feature_cols)
            else ()
        )
        for col in inactive_cols:
            row[col] = entity.UNAVAILABLE_SENTINEL
    return first_building_data, building_electrical_metrics, derived_forecast_community_values


def fill_district_row(entity: "CityLearnEntityInterfaceService", context: ObservationContext, building_data):
    env = entity.env
    t, endogenous_t = context.time_step, context.endogenous_time_step
    first_building_data, building_electrical_metrics, derived_forecast_community_values = building_data
    derived_forecast_bundle_enabled = context.derived_forecast
    community_bundle_enabled, temporal_bundle_enabled = context.community, context.temporal
    demand_response_bundle_enabled, robustness_bundle_enabled = context.demand_response, context.robustness
    district_row = entity._district_obs[0]
    entity._fill_obs_row_sparse(district_row, entity._district_feature_cols, first_building_data)

    if derived_forecast_bundle_enabled:
        entity._fill_obs_row_sparse(
            district_row,
            entity._district_feature_cols,
            entity._build_derived_forecast_district_metrics(
                time_step=t,
                community_values=derived_forecast_community_values,
            ),
        )

    if community_bundle_enabled:
        entity._fill_obs_row_sparse(
            district_row,
            entity._district_feature_cols,
            entity._build_community_district_metrics(building_electrical_metrics),
        )

    if temporal_bundle_enabled:
        entity._fill_obs_row_sparse(
            district_row,
            entity._district_feature_cols,
            entity._build_temporal_district_metrics(
                endogenous_t=endogenous_t,
                settled=t > 0,
            ),
        )
        if len(env.buildings) > 0:
            entity._fill_obs_row_sparse(
                district_row,
                entity._district_feature_cols,
                entity._build_calendar_temporal_metrics(building=env.buildings[0], time_step=t),
            )

    if demand_response_bundle_enabled:
        service = getattr(env, "_demand_response_service", None)
        values = service.observation_values() if service is not None else {}
        entity._fill_obs_row_sparse(district_row, entity._district_feature_cols, values)

    if robustness_bundle_enabled:
        service = getattr(env, "_robustness_service", None)
        values = service.observation_values() if service is not None else {}
        entity._fill_obs_row_sparse(district_row, entity._district_feature_cols, values)

    if context.market:
        service = getattr(env, "_community_market_service", None)
        values = service.district_observation_values() if service is not None else {}
        entity._fill_obs_row_sparse(district_row, entity._district_feature_cols, values)


def fill_charger_rows(entity: "CityLearnEntityInterfaceService", context: ObservationContext) -> set:
    env = entity.env
    t, endogenous_t, step_hours = context.time_step, context.endogenous_time_step, context.step_hours
    core_bundle_enabled, action_feedback_bundle_enabled = context.core, context.action_feedback
    connected_ev_names = set()
    unavailable = entity.UNAVAILABLE_SENTINEL
    for ref in entity._charger_refs:
        charger = env.buildings[ref.building_index]._charger_lookup[ref.charger_id]
        sim = charger.charger_simulation
        row = entity._charger_obs[ref.row]
        static_values = entity._charger_static_values.get(ref.row, {})
        state = entity._safe_index(sim.electric_vehicle_charger_state, t, np.nan)
        connected = charger.connected_electric_vehicle is not None and state == 1
        incoming = charger.incoming_electric_vehicle is not None and state == 2
        commanded_energy = entity._safe_index(charger.past_charging_action_values_kwh, endogenous_t, 0.0) if t > 0 else 0.0
        applied_energy = (
            entity._safe_index(charger.electricity_consumption, endogenous_t, 0.0)
            if (core_bundle_enabled and t > 0) else 0.0
        )
        required_soc = entity._safe_index(sim.electric_vehicle_required_soc_departure, t, unavailable)
        departure_steps = entity._safe_index(sim.electric_vehicle_departure_time, t, unavailable)
        max_charging_power = entity._safe_scalar(static_values.get("max_charging_power_kw"), 0.0)
        max_discharging_power = entity._safe_scalar(static_values.get("max_discharging_power_kw"), 0.0)
        charge_efficiency_at_max = entity._safe_scalar(static_values.get("charge_efficiency_at_max_ratio"), 1.0)
        discharge_efficiency_at_max = entity._safe_scalar(static_values.get("discharge_efficiency_at_max_ratio"), 1.0)
        departure_offset = 1.0 if getattr(entity, "_charger_departure_zero_based", {}).get(ref.row, False) else 0.0
        incoming_required_soc = required_soc if incoming else unavailable
        incoming_departure_steps = departure_steps if incoming else unavailable
        incoming_usable_departure_steps = (
            incoming_departure_steps + departure_offset
            if incoming and incoming_departure_steps >= 0.0
            else unavailable
        )
        incoming_hours_until_departure = (
            incoming_usable_departure_steps * step_hours
            if incoming and incoming_usable_departure_steps >= 0.0
            else unavailable
        )

        # AC-side conversion from the charger terminals to stored EV energy and back: the charger efficiency
        # times the EV battery's one-way efficiency, both at full charger power (#421).
        charge_conversion = charge_efficiency_at_max
        discharge_conversion = discharge_efficiency_at_max
        if connected:
            connected_ev = charger.connected_electric_vehicle
            connected_ev_names.add(connected_ev.name)
            current_soc = entity._current_storage_soc(connected_ev.battery, endogenous_t, fallback=unavailable)
            battery_capacity = entity._safe_scalar(connected_ev.battery.capacity, unavailable)
            usable_departure_steps = (
                departure_steps + (1.0 if (departure_offset > 0.0 or departure_steps == 0.0) else 0.0)
                if departure_steps >= 0.0
                else unavailable
            )
            hours_until_departure = usable_departure_steps * step_hours if usable_departure_steps >= 0.0 else unavailable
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
                charging_slack = max_charging_power - required_average_power
                if hours_until_departure < 0.0:
                    # Unknown deadline: no prescribed average rate or urgency.
                    required_average_power = 0.0
                    charging_slack = charging_priority = 0.0
                elif energy_to_required_soc <= 0.0:
                    charging_priority = 0.0
                elif max_charging_power <= 0.0:
                    charging_priority = 1.0
                else:
                    charging_priority = np.clip(required_average_power / max(max_charging_power, 1.0e-6), 0.0, 1.0)
            else:
                energy_to_required_soc = 0.0
                required_average_power = 0.0
                charging_slack = 0.0
                charging_priority = 0.0
        else:
            current_soc = unavailable
            battery_capacity = unavailable
            hours_until_departure = unavailable
            energy_to_required_soc = 0.0
            required_average_power = 0.0
            charging_slack = 0.0
            charging_priority = 0.0

        # The row's values in the order they were written one by one; one write per row (#495).
        values = {
            "connected_state": 1.0 if connected else 0.0,
            "incoming_state": 1.0 if incoming else 0.0,
            "connected_ev_soc": current_soc,
            "connected_ev_required_soc_departure": required_soc if connected else unavailable,
            "connected_ev_battery_capacity_kwh": battery_capacity,
            # The same read as `departure_steps`.
            "connected_ev_departure_time_step": departure_steps if connected else unavailable,
            "incoming_ev_estimated_soc_arrival": (
                entity._safe_index(sim.electric_vehicle_estimated_soc_arrival, t, unavailable) if incoming else unavailable
            ),
            "incoming_ev_estimated_arrival_time_step": (
                entity._safe_index(sim.electric_vehicle_estimated_arrival_time, t, unavailable) if incoming else unavailable
            ),
        }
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
                control_t=t,
                endogenous_t=endogenous_t,
                charger_charge_eff=charge_efficiency_at_max,
                charger_discharge_eff=discharge_efficiency_at_max,
            )
            values["commanded_power_kw"] = commanded_energy / step_hours
            values["applied_power_kw"] = applied_energy / step_hours
            values["hours_until_departure"] = hours_until_departure
            values["time_until_departure_ratio"] = (
                np.clip(hours_until_departure / 24.0, 0.0, 1.0) if connected and hours_until_departure >= 0.0 else unavailable
            )
            values["energy_to_required_soc_kwh"] = energy_to_required_soc
            values["required_average_power_kw"] = required_average_power
            values["charging_slack_kw"] = charging_slack
            values["charging_priority_ratio"] = charging_priority
            values.update(charger_decision_metrics)
            values["incoming_ev_required_soc_departure"] = incoming_required_soc
            values["incoming_ev_departure_time_step"] = incoming_departure_steps
            values["incoming_ev_hours_until_departure"] = incoming_hours_until_departure
            values["incoming_ev_time_until_departure_ratio"] = (
                np.clip(incoming_hours_until_departure / 24.0, 0.0, 1.0)
                if incoming and incoming_hours_until_departure >= 0.0
                else unavailable
            )
        if action_feedback_bundle_enabled and context.charger_action_feedback:
            values.update(entity._charger_action_feedback_metrics(charger, endogenous_t, step_hours, settled=t > 0))
        entity._fill_obs_row_sparse(row, entity._charger_feature_cols, values)
    return connected_ev_names


def fill_ev_rows(
    entity: "CityLearnEntityInterfaceService",
    context: ObservationContext,
    connected_ev_names: Optional[set] = None,
) -> None:
    env = entity.env
    t, endogenous_t, core_bundle_enabled = context.time_step, context.endogenous_time_step, context.core
    if connected_ev_names is None:
        connected_ev_names = set()
        for ref in entity._charger_refs:
            charger = env.buildings[ref.building_index]._charger_lookup[ref.charger_id]
            sim = charger.charger_simulation
            state = entity._safe_index(sim.electric_vehicle_charger_state, t, np.nan)
            if state == 1 and charger.connected_electric_vehicle is not None:
                connected_ev_names.add(charger.connected_electric_vehicle.name)

    unavailable = entity.UNAVAILABLE_SENTINEL
    for i, ev in enumerate(env.electric_vehicles):
        row = entity._ev_obs[i]
        capacity = entity._safe_scalar(ev.battery.capacity, 0.0)
        depth_of_discharge = entity._safe_scalar(ev.battery.depth_of_discharge, 0.0)
        is_connected = ev.name in connected_ev_names
        if is_connected:
            soc = entity._current_storage_soc(ev.battery, endogenous_t, fallback=unavailable)
        else:
            soc = unavailable
        values = {"soc": soc, "battery_capacity_kwh": capacity, "depth_of_discharge_ratio": depth_of_discharge}
        if core_bundle_enabled:
            soc_min = max(1.0 - depth_of_discharge, 0.0)
            soc_max = entity._soc_max(ev.battery)
            if is_connected and soc >= 0.0:
                energy_available = max((soc - soc_min) * max(capacity, 0.0), 0.0)
                energy_to_full = entity._energy_to_full_kwh(
                    ev.battery, soc, max(capacity, 0.0), max((soc_max - soc) * max(capacity, 0.0), 0.0)
                )
            else:
                energy_available = 0.0
                energy_to_full = 0.0
            values["soc_min_ratio"] = soc_min
            values["soc_max_ratio"] = soc_max
            values["energy_available_kwh"] = energy_available
            values["energy_to_full_kwh"] = energy_to_full
        entity._fill_obs_row_sparse(row, entity._ev_feature_cols, values)


def fill_storage_rows(entity: "CityLearnEntityInterfaceService", context: ObservationContext) -> None:
    env = entity.env
    t, endogenous_t, step_hours = context.time_step, context.endogenous_time_step, context.step_hours
    settled = t > 0
    core_bundle_enabled, action_feedback_bundle_enabled = context.core, context.action_feedback
    for ref in entity._storage_refs:
        building = env.buildings[ref.building_index]
        storage = building.electrical_storage
        row = entity._storage_obs[ref.row]
        capacity = entity._safe_scalar(getattr(storage, "capacity", 0.0), 0.0)
        nominal_power = entity._safe_scalar(getattr(storage, "nominal_power", 0.0), 0.0)
        soc = entity._current_storage_soc(storage, endogenous_t)
        efficiency_history = getattr(storage, "efficiency_history", None)
        if efficiency_history is not None and len(efficiency_history) > 0:
            base_efficiency = entity._safe_scalar(efficiency_history[0], 1.0)
        else:
            base_efficiency = entity._safe_scalar(getattr(storage, "efficiency", 1.0), 1.0)
        # The row's values in the order they were written one by one; one write per row (#495).
        values = {
            "soc": soc,
            "capacity_kwh": capacity,
            "nominal_power_kw": nominal_power,
            "electricity_consumption_kwh": (
                entity._safe_scalar(
                    building.electrical_storage_electricity_consumption[endogenous_t], 0.0
                )
                if settled else 0.0
            ),
            "efficiency_ratio": base_efficiency,
        }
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
                control_t=t,
                endogenous_t=endogenous_t,
            )
            values["max_charge_power_kw"] = max_charge_power
            values["max_discharge_power_kw"] = max_discharge_power
            values["energy_to_full_kwh"] = energy_to_full
            values["energy_available_kwh"] = energy_available
            values.update(decision_metrics)
            values["soc_min_ratio"] = soc_min
        if action_feedback_bundle_enabled:
            values.update(entity._storage_action_feedback_metrics(building, endogenous_t, step_hours, settled=settled))
        entity._fill_obs_row_sparse(row, entity._storage_feature_cols, values)


def fill_pv_rows(entity: "CityLearnEntityInterfaceService", context: ObservationContext) -> None:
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
            entity._fill_obs_row_sparse(row, entity._pv_feature_cols, {
                "generation_power_kw": generation_power,
                "installed_power_kw": installed_power,
                "generation_capacity_factor_ratio": generation_power / installed_power if installed_power > 0.0 else 0.0,
            })


def fill_deferrable_rows(entity: "CityLearnEntityInterfaceService", context: ObservationContext) -> None:
    env = entity.env
    endogenous_t, action_feedback_bundle_enabled = context.endogenous_time_step, context.action_feedback
    for ref in entity._deferrable_appliance_refs:
        building = env.buildings[ref.building_index]
        appliance = entity._deferrable_appliance_by_building_and_id.get((ref.building_index, ref.appliance_id))
        if appliance is None:
            continue
        row = entity._deferrable_appliance_obs[ref.row]
        values = building._ops_service.deferrable_appliance_observations(appliance)
        entity._fill_obs_row_sparse(row, entity._deferrable_appliance_feature_cols, values)
        entity._fill_obs_row_sparse(
            row,
            entity._deferrable_appliance_feature_cols,
            entity._deferrable_core_decision_metrics(appliance, values, control_t=context.time_step),
        )
        if action_feedback_bundle_enabled and context.deferrable_action_feedback:
            entity._fill_obs_row_sparse(
                row,
                entity._deferrable_appliance_feature_cols,
                entity._deferrable_action_feedback_metrics(appliance, endogenous_t, settled=context.time_step > 0),
            )


def fill_relation_masks(entity: "CityLearnEntityInterfaceService", context: ObservationContext) -> None:
    env, t = entity.env, context.time_step
    entity._charger_to_ev_connected.fill(-1)
    entity._charger_to_ev_connected_mask.fill(0.0)
    entity._charger_to_ev_incoming.fill(-1)
    entity._charger_to_ev_incoming_mask.fill(0.0)
    for ref in entity._charger_refs:
        charger = env.buildings[ref.building_index]._charger_lookup[ref.charger_id]
        sim = charger.charger_simulation
        state = entity._safe_index(sim.electric_vehicle_charger_state, t, np.nan)
        if state == 1 and charger.connected_electric_vehicle is not None:
            ev_row = entity._ev_row_by_name.get(charger.connected_electric_vehicle.name)
            if ev_row is not None:
                entity._charger_to_ev_connected[ref.row, 0] = ref.row
                entity._charger_to_ev_connected[ref.row, 1] = ev_row
                entity._charger_to_ev_connected_mask[ref.row] = 1.0

        if entity._incoming_ev_enabled and state == 2 and charger.incoming_electric_vehicle is not None:
            ev_row = entity._ev_row_by_name.get(charger.incoming_electric_vehicle.name)
            if ev_row is not None:
                entity._charger_to_ev_incoming[ref.row, 0] = ref.row
                entity._charger_to_ev_incoming[ref.row, 1] = ev_row
                entity._charger_to_ev_incoming_mask[ref.row] = 1.0


def sanitize_tables(entity: "CityLearnEntityInterfaceService") -> None:
    for table in (
        entity._district_obs,
        entity._building_obs,
        entity._charger_obs,
        entity._ev_obs,
        entity._storage_obs,
        entity._pv_obs,
        entity._deferrable_appliance_obs,
    ):
        np.nan_to_num(table, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


def snapshot_payload(entity: "CityLearnEntityInterfaceService", context: ObservationContext) -> Mapping[str, Any]:
    env = entity.env
    t = context.time_step
    meta_endogenous_t = t - 1 if t > 0 else -1
    edges = {
        "district_to_building": entity._district_to_building.copy(),
        "building_to_charger": entity._building_to_charger.copy(),
        "building_to_storage": entity._building_to_storage.copy(),
        "building_to_pv": entity._building_to_pv.copy(),
        "building_to_deferrable_appliance": entity._building_to_deferrable_appliance.copy(),
        "charger_to_ev_connected": entity._charger_to_ev_connected.copy(),
        "charger_to_ev_connected_mask": entity._charger_to_ev_connected_mask.copy(),
    }
    if entity._incoming_ev_enabled:
        edges["charger_to_ev_incoming"] = entity._charger_to_ev_incoming.copy()
        edges["charger_to_ev_incoming_mask"] = entity._charger_to_ev_incoming_mask.copy()

    meta: Dict[str, Any] = {
        "time_step": t,
        "endogenous_time_step": meta_endogenous_t,
        "seconds_per_time_step": float(getattr(env, "seconds_per_time_step", 3600.0)),
        "spec_version": "entity_v1",
        "temporal_semantics": {
            "decision_time_inputs": "t",
            "realized_measurements": "t_minus_1_settled",
            "initial_realized_value": 0.0,
            "exogenous": "t_decision_inputs_and_t_minus_1_realized",
            "endogenous": "t_minus_1_settled",
            "event_boundary": "events_at_k_apply_after_transition_k_minus_1_to_k_before_observation_k",
        },
        "forecast_config": entity._forecast_config_meta(),
        "topology_version": int(getattr(env, "topology_version", 0)),
    }

    dr_service = getattr(env, "_demand_response_service", None)
    if dr_service is not None and getattr(dr_service, "enabled", False):
        meta["demand_response"] = dr_service.observation_meta()

    rob_service = getattr(env, "_robustness_service", None)
    if context.robustness or (rob_service is not None and getattr(rob_service, "enabled", False)):
        meta["robustness"] = (
            rob_service.observation_meta()
            if rob_service is not None
            else {"enabled": False, "active_event_ids": []}
        )
        meta["runtime_status"] = entity._runtime_status_payload()

    mkt_service = getattr(env, "_community_market_service", None)
    if context.market or (mkt_service is not None and getattr(mkt_service, "uses_bids", False)):
        meta["community_market"] = (
            mkt_service.observation_meta()
            if mkt_service is not None
            else {"enabled": False, "type": None, "uses_bids": False, "cleared_price": None, "cleared_volume_kwh": 0.0}
        )

    payload = {
        "tables": {
            "district": entity._district_obs.copy(),
            "building": entity._building_obs.copy(),
            "charger": entity._charger_obs.copy(),
            "ev": entity._ev_obs.copy(),
            "storage": entity._storage_obs.copy(),
            "pv": entity._pv_obs.copy(),
            "deferrable_appliance": entity._deferrable_appliance_obs.copy(),
        },
        "edges": edges,
        "meta": meta,
    }
    return payload
