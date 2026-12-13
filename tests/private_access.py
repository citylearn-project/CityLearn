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


def baseline_service(env):
    """The native business-as-usual baseline service."""
    return env._business_as_usual_baseline_service


def market_settlement_history(env):
    """Per-step community market settlement rows."""
    return env._community_market_settlement_history


def ev_drift_seed(env):
    return env._ev_drift_seed


def charging_constraints_state(building):
    return building._charging_constraints_state


def charging_constraint_last_penalty_kwh(building):
    return building._charging_constraint_last_penalty_kwh


def per_building_env(*args, **kwargs):
    """The per-building simulation that CityLearnParallelEnv runs, which `CityLearnEnv(central_agent=False)`
    returned up to CityLearn 3.x: one observation list, action space and reward per building."""
    from citylearn.parallel_env import _PerBuildingCityLearnEnv

    return _PerBuildingCityLearnEnv(*args, **kwargs)


def citylearn_env(*args, central_agent=None, **kwargs):
    """A `CityLearnEnv`, or its per-building simulation when `central_agent` is false, chosen as CityLearn 3.x did.

    Without `central_agent`, the schema's `central_agent` key decides, as it did before CityLearn 4.0 made
    `CityLearnEnv` central-only. Tests of the simulation that index observations, actions or rewards per building
    use it to keep the layout they were written for; tests of the multi-agent API use CityLearnParallelEnv.
    """
    from citylearn.citylearn import CityLearnEnv

    schema = args[0] if args else kwargs.get('schema')

    if central_agent is None:
        central_agent = _schema_central_agent(schema)

    return CityLearnEnv(*args, **kwargs) if central_agent else per_building_env(*args, **kwargs)


def _schema_central_agent(schema) -> bool:
    import json
    from collections.abc import Mapping
    from pathlib import Path

    if isinstance(schema, Mapping):
        return bool(schema.get('central_agent', True))

    if schema is None:
        return True

    path = Path(schema).expanduser()

    if not path.exists():
        path = Path(__file__).resolve().parents[1] / 'data' / 'datasets' / str(schema)

    path = path / 'schema.json' if path.is_dir() else path

    if not path.is_file():
        return True

    return bool(json.loads(path.read_text(encoding='utf-8')).get('central_agent', True))
