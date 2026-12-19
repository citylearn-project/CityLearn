# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Conservative, channel-specific bounds for configured telemetry faults."""

import numpy as np
from gymnasium import spaces


def _round_outward(lower, upper, dtype):
    # Round outward, including intermediate float32 assignments in entity tables
    # and unrounded Python floats in flat outputs.
    with np.errstate(over="ignore"):
        rounded_low, rounded_high = np.asarray([lower, upper], dtype=dtype)
    # Compare in float64: NumPy 2 (NEP 50) would compare a float32 scalar with a Python float in float32.
    if float(rounded_low) > lower:
        rounded_low = np.nextafter(rounded_low, dtype.type(-np.inf))
    if float(rounded_high) < upper:
        rounded_high = np.nextafter(rounded_high, dtype.type(np.inf))
    return float(rounded_low), float(rounded_high)


def _envelope_bounds(service, event, low, high):
    if event.module == "asset" or event.mode == "missing":
        candidate_low = candidate_high = service._event_replacement_value(event)
    elif event.mode == "bias":
        candidate_low, candidate_high = low + (event.value or 0.0), high + (event.value or 0.0)
    elif event.mode == "noise" and (event.std or 0.0) > 0.0:
        candidate_low, candidate_high = -np.inf, np.inf
    elif event.mode == "clip":
        minimum = -np.inf if event.min_value is None else event.min_value
        maximum = np.inf if event.max_value is None else event.max_value
        candidate_low, candidate_high = np.clip([low, high], minimum, maximum)
    else:
        # Stuck samples an earlier value at this same point in the channel
        # pipeline, so the incoming envelope also covers its stored value.
        return low, high

    # Include inactive windows.
    return min(low, float(candidate_low)), max(high, float(candidate_high))


def _envelope(service, event, low, high, dtype):
    lower, upper = _envelope_bounds(service, event, low, high)
    if lower == low and upper == high:
        return low, high
    return _round_outward(lower, upper, dtype)


def _telemetry_events(service):
    return sorted(
        (event for event in service.events if service._module_enabled(event.module)
         and (event.module in {"observation", "forecast"}
              or (event.module == "asset" and event.target_feature in service.TELEMETRY_FEATURES))),
        key=lambda event: event.order,
    )


def adjusted_space(service, observation_space):
    events = _telemetry_events(service)
    if not events:
        return observation_space

    def adjust_box(box, applications):
        low, high = box.low.copy(), box.high.copy()
        for event, index in applications:
            low[index], high[index] = _envelope(
                service, event, float(low[index]), float(high[index]), box.dtype
            )
        return spaces.Box(low=low, high=high, dtype=box.dtype)

    if isinstance(observation_space, spaces.Dict):
        specs = service.env.entity_specs["tables"]
        tables = {}
        building_ids_list = list(specs.get("building", {}).get("ids", []))
        for table, box in observation_space["tables"].spaces.items():
            applications = []
            features, ids = specs[table]["features"], specs[table]["ids"]
            for event in events:
                if event.target_type == table:
                    columns = (range(len(features)) if event.module == "asset"
                               else service._matching_feature_indices(event, features))
                    for row in service._matching_entity_rows(event, table, ids):
                        applications.extend((event, (row, column)) for column in columns)
                    continue

                if event.module != "asset" or event.target_feature not in service.TELEMETRY_FEATURES:
                    continue

                if event.target_type == "building":
                    b_rows = service._matching_entity_rows(event, "building", building_ids_list)
                    matched_b = {str(building_ids_list[r]) for r in b_rows if 0 <= r < len(building_ids_list)}
                    if table in {"storage", "charger", "pv", "deferrable_appliance"} and matched_b:
                        c_rows = [
                            idx for idx, cid in enumerate(ids)
                            if service._building_for_entity(table, cid) in matched_b
                        ]
                        for row in c_rows:
                            applications.extend((event, (row, column)) for column in range(len(features)))
                    elif table == "ev" and matched_b:
                        ev_cols = [idx for idx, fn in enumerate(features) if fn in service._EV_DYNAMIC_TELEMETRY_FEATURES]
                        for row in range(len(ids)):
                            applications.extend((event, (row, column)) for column in ev_cols)
                elif event.target_type == "charger" and table == "ev":
                    ev_cols = [idx for idx, fn in enumerate(features) if fn in service._EV_DYNAMIC_TELEMETRY_FEATURES]
                    for row in range(len(ids)):
                        applications.extend((event, (row, column)) for column in ev_cols)
                elif event.target_type == "ev" and table == "charger":
                    c_cols = [idx for idx, fn in enumerate(features) if fn in service._CHARGER_EV_TELEMETRY_FEATURES]
                    for row in range(len(ids)):
                        applications.extend((event, (row, column)) for column in c_cols)
            tables[table] = adjust_box(box, applications) if applications else box
        return spaces.Dict({**observation_space.spaces, "tables": spaces.Dict(tables)})

    result = []
    for box, layout in zip(observation_space, service._flat_observation_layout()):
        applications = [(event, index) for event in events for index, descriptor in enumerate(layout)
                        if service._observation_event_matches(event, descriptor)]
        result.append(adjust_box(box, applications) if applications else box)
    return result


def adjusted_normalized_space(service, observation_space):
    """Widen normalized flat observation boxes to cover configured telemetry faults."""

    events = _telemetry_events(service)
    if not events:
        return observation_space

    env = service.env
    shared = set(getattr(env, "shared_observations", []) or [])
    periodic = set(env.buildings[0].get_periodic_observation_metadata().keys()) if env.buildings else set()

    def _normalized_entries_for_building(building, seen_shared=None):
        entries = []
        low_map, high_map = building.periodic_normalized_observation_space_limits
        for feature in building.flat_observation_order:
            is_shared = feature in shared
            if seen_shared is not None and is_shared and feature in seen_shared:
                continue
            descriptor = service._flat_feature_descriptor(
                building, feature, is_shared=is_shared, central_agent=bool(env.central_agent)
            )
            matching = [event for event in events if service._observation_event_matches(event, descriptor)]
            if feature in periodic:
                entries.append((f"{feature}_cos", True, low_map, high_map, matching))
                entries.append((f"{feature}_sin", True, low_map, high_map, matching))
            else:
                entries.append((feature, False, low_map, high_map, matching))
            if seen_shared is not None and is_shared:
                seen_shared.add(feature)
        return entries

    if env.central_agent:
        seen_shared = set()
        layouts = [[]]
        for building in env.buildings:
            layouts[0].extend(_normalized_entries_for_building(building, seen_shared=seen_shared))
    else:
        layouts = [_normalized_entries_for_building(building) for building in env.buildings]

    result = []
    for box, entries in zip(observation_space, layouts):
        low, high = box.low.copy(), box.high.copy()
        changed = False
        for index, (norm_key, is_periodic, low_map, high_map, matching) in enumerate(entries):
            if not matching:
                continue
            x_min = float(low_map[norm_key])
            x_max = float(high_map[norm_key])
            if x_min == x_max:
                # Normalize(x_min, x_max) maps every value to 0, already within [0, 1].
                continue
            span = x_max - x_min
            if is_periodic:
                if not any(
                    event.module == "asset"
                    or event.mode in {"missing", "bias", "clip"}
                    or (event.mode == "noise" and (event.std or 0.0) > 0.0)
                    for event in matching
                ):
                    continue
                # Any finite corrupted input still maps through cos/sin into [-1, 1], which may exceed
                # discrete odd-cycle limits such as day_type before min-max normalization.
                n1 = (-1.0 - x_min) / span
                n2 = (1.0 - x_min) / span
                lower = min(float(low[index]), n1, n2)
                upper = max(float(high[index]), n1, n2)
            else:
                raw_low, raw_high = x_min, x_max
                for event in matching:
                    raw_low, raw_high = _envelope_bounds(service, event, raw_low, raw_high)
                if raw_low == x_min and raw_high == x_max:
                    continue
                n1 = (raw_low - x_min) / span
                n2 = (raw_high - x_min) / span
                lower = min(float(low[index]), n1, n2)
                upper = max(float(high[index]), n1, n2)

            if lower < float(low[index]) or upper > float(high[index]):
                low[index], high[index] = _round_outward(lower, upper, box.dtype)
                changed = True
        result.append(spaces.Box(low=low, high=high, dtype=box.dtype) if changed else box)
    return result
