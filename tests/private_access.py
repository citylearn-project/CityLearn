# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Shared test access to CityLearn internals.

Many tests need state that CityLearn does not expose publicly, such as an environment's
internal services or a building's charging-constraint ledger. They read it through these
helpers, so that renaming an internal member means changing one line here instead of
every test that uses it. Tests that exercise a private function or method directly still
call it by name.
"""

from __future__ import annotations


def topology_service(env):
    return env._topology_service


def member_pool(env):
    """Every member the environment has loaded, active or not, keyed by name."""
    return env._topology_service.member_pool


def kpi_service(env):
    return env._kpi_service


def kpi_buildings(env):
    """The buildings the KPI service evaluates."""
    return env._kpi_service._get_kpi_buildings()


def robustness_service(env):
    return env._robustness_service


def entity_service(env):
    return env._entity_service


def provenance_service(env):
    return env._provenance_service


def runtime_service(env):
    return env._runtime_service


def ops_service(env):
    return env._ops_service


def physics_invariant_service(env):
    return env._physics_invariant_service


def demand_response_service(env):
    return env._demand_response_service


def remove_records_of_later_releases(env):
    """Leave an environment that was just reset with the comparison records that release 3.10.3 saves."""
    del env._input_root, env._has_building_objects
    for row in env._comparison_initial_configuration:
        del row['active_observations']
    # That release recorded the devices of the active buildings only.
    joins_later = {b.name for b in env._all_buildings} - {b.name for b in env.buildings}
    for key in list(env._comparison_initial_equipment):
        if key.split('/', 1)[0] in joins_later:
            del env._comparison_initial_equipment[key]


def baseline_service(env):
    """The native business-as-usual baseline service."""
    return env._business_as_usual_baseline_service


def restore_released_baseline_state(env):
    """Leave the baseline service only the attributes that it has in an environment saved by 3.10.1 to 3.10.3."""
    service = env._business_as_usual_baseline_service
    service.__dict__ = {name: value for name, value in vars(service).items()
                        if name in ('env', '_progress', '_reference_wanted')}


def market_settlement_history(env):
    """Per-step community market settlement rows."""
    return env._community_market_settlement_history


def ev_drift_seed(env):
    return env._ev_drift_seed


def remove_attributes(agent, *names):
    """Remove attributes from an agent, as in one that a release without them saved."""
    for name in names:
        vars(agent).pop(name, None)


def charging_constraints_state(building):
    return building._charging_constraints_state


def charging_constraint_last_penalty_kwh(building):
    return building._charging_constraint_last_penalty_kwh


def electrical_service_limits(building):
    """Static limits of the electrical service in kW, in total and per phase. None means no limit."""
    return building._electrical_service_limits


def exported_timestamp(env):
    """Timestamp that an export writes for the current time step."""
    return env._get_iso_timestamp()
