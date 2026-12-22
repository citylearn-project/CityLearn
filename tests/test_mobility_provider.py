# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""External mobility provider: runtime EV connections written into external charger rows."""

import copy
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gymnasium")

from citylearn.citylearn import CityLearnEnv
from citylearn.internal.balance_audit import IndependentBalanceAudit
from citylearn.internal.comparison import compare_manifests, context
from citylearn.mobility import MobilityProvider

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "tests" / "data" / "minute_ev_demo"
EV = "Electric_Vehicle_1"
EV2 = "Electric_Vehicle_2"
STEP_SECONDS = 900.0


def _schema(*, second_ev_external=None, file_charger_in_building_1=False):
    """Two buildings with one external 7.2 kW charger each and one external EV (8 x 15 min)."""

    schema = json.loads((DEMO / "schema.json").read_text())
    schema["root_directory"] = str(DEMO)
    building_1 = schema["buildings"]["Building_1"]
    charger = building_1["chargers"]["charger_1_1"]
    building_2 = copy.deepcopy(building_1)
    building_2["chargers"] = {"charger_2_1": copy.deepcopy(charger)}
    building_2["chargers"]["charger_2_1"]["charger_simulation"] = {"source": "external"}
    if not file_charger_in_building_1:
        charger["charger_simulation"] = {"source": "external"}
    schema["buildings"]["Building_2"] = building_2
    vehicle = schema["electric_vehicles_def"][EV]
    vehicle["external"] = True
    # The EVs never lose charge on standby here, so every SOC change has a known cause.
    vehicle["battery"]["attributes"]["loss_coefficient"] = 0.0
    if second_ev_external is not None:
        second = copy.deepcopy(vehicle)
        second["external"] = second_ev_external
        schema["electric_vehicles_def"][EV2] = second
    return schema


class Scripted:
    """Runs `plan[t](env)` in reset (t = 0) and update (t >= 1) and records the calls."""

    def __init__(self, plan=None):
        self.plan = plan or {}
        self.calls = []
        self.seen = {}

    def reset(self, env):
        self.calls.append(("reset", int(env.time_step)))
        self._run(env, 0)

    def update(self, env, time_step):
        self.calls.append(("update", int(time_step), int(env.time_step)))
        self._run(env, int(time_step))

    def _run(self, env, t):
        action = self.plan.get(t)
        if action is not None:
            action(env)


def _flat_actions(env, ev=0.0, storage=0.0):
    actions = []
    for names in env.action_names:
        actions.append(np.array([ev if name.startswith("electric_vehicle_storage") else storage for name in names],
                                dtype="float32"))
    return actions


def _entity_actions(env, ev=0.0, storage=0.0):
    tables = env.action_space["tables"]
    return {"tables": {
        "building": np.full(tables["building"].shape, storage, dtype="float32"),
        "charger": np.full(tables["charger"].shape, ev, dtype="float32"),
    }}


def _actions(env, ev=0.0):
    return _entity_actions(env, ev) if env.interface == "entity" else _flat_actions(env, ev)


def _charger(env, name):
    return next(c for b in env.buildings for c in b.electric_vehicle_chargers or [] if c.charger_id == name)


def _vehicle(env, name=EV):
    return next(ev for ev in env.electric_vehicles if ev.name == name)


def _flat_observation(env, observations, name):
    """Value of an observation by name in a flat (central or per-building) observation."""

    for names, values in zip(env.observation_names, observations):
        if name in names:
            return float(values[names.index(name)])
    raise KeyError(name)


def _connected(env, observations, charger_id):
    if env.interface == "entity":
        specs = env.entity_specs["tables"]["charger"]
        row = [i for i, key in enumerate(specs["ids"]) if key.endswith("/" + charger_id)][0]
        state = observations["tables"]["charger"][row, specs["features"].index("connected_state")]
        soc = observations["tables"]["charger"][row, specs["features"].index("connected_ev_soc")]
        return float(state), float(soc)
    return (
        _flat_observation(env, observations, f"electric_vehicle_charger_{charger_id}_connected_state"),
        _flat_observation(env, observations, f"connected_electric_vehicle_at_charger_{charger_id}_soc"),
    )


# ---------------------------------------------------------------------------- basic contract


def test_external_rows_start_away_and_run_without_provider():
    env = CityLearnEnv(_schema(), central_agent=True, random_seed=0)
    env.reset()
    for name in ("charger_1_1", "charger_2_1"):
        simulation = _charger(env, name).charger_simulation
        assert np.all(simulation.electric_vehicle_charger_state == 3)
        assert np.all(simulation.electric_vehicle_required_soc_departure == -1.0)
        assert np.all(simulation.electric_vehicle_estimated_soc_arrival == -1.0)
        assert len(simulation.electric_vehicle_charger_state) == env.time_steps
    assert env.mobility.external_charger_ids == ["charger_1_1", "charger_2_1"]
    assert env.mobility.external_vehicle_ids == [EV]

    while not env.terminated:
        env.step(_flat_actions(env, ev=1.0))

    assert all(np.all(_charger(env, name).electricity_consumption == 0.0) for name in ("charger_1_1", "charger_2_1"))


def test_provider_is_a_protocol_and_must_have_both_methods():
    assert isinstance(Scripted(), MobilityProvider)
    env = CityLearnEnv(_schema(), central_agent=True, random_seed=0)
    with pytest.raises(TypeError, match="reset\\(env\\) and update\\(env, time_step\\)"):
        env.mobility_provider = object()


def test_update_runs_after_the_interval_and_before_association_for_every_non_terminal_step():
    energy_seen = {}

    def record(env):
        t = int(env.time_step)
        energy_seen[t] = (env.mobility.charger_energy_kwh("charger_1_1"), env.mobility.vehicle_soc(EV))

    plan = {0: lambda env: env.mobility.connect("charger_1_1", EV, soc=0.2)}
    plan.update({t: record for t in range(1, 8)})
    provider = Scripted(plan)
    env = CityLearnEnv(_schema(), central_agent=True, random_seed=0)
    env.mobility_provider = provider
    env.reset()
    assert provider.calls == [("reset", 0)]

    while not env.terminated:
        env.step(_flat_actions(env, ev=1.0))

    # Updates for t = 1 .. T - 2: the terminal transition takes no further action.
    assert provider.calls[1:] == [("update", t, t) for t in range(1, env.time_steps - 1)]
    charger = _charger(env, "charger_1_1")
    battery = _vehicle(env).battery
    for t, (energy, soc) in energy_seen.items():
        # The finished interval's energy and the SOC it produced are already final.
        assert energy == pytest.approx(float(charger.electricity_consumption[t - 1]))
        assert energy > 0.0
        assert soc == pytest.approx(float(battery.soc[t - 1]))
    # After the episode the read API gives the last interval's SOC. The battery array's terminal
    # slot is not advanced into (no action follows the terminal transition), as for every EV.
    last = env.time_steps - 2
    assert env.mobility.vehicle_soc(EV) == pytest.approx(float(battery.soc[last]))
    assert battery.soc[-1] == 0.0


@pytest.mark.parametrize("interface", ["flat", "entity"])
@pytest.mark.parametrize("central_agent", [True, False])
def test_vehicle_moves_between_buildings_with_soc_continuity(interface, central_agent):
    consumption = 0.07
    recorded = {}

    def leave(env):
        recorded["before_drive"] = env.mobility.vehicle_soc(EV)
        env.mobility.away("charger_1_1")
        env.mobility.set_vehicle_soc(EV, recorded["before_drive"] - consumption)

    plan = {
        0: lambda env: env.mobility.connect("charger_1_1", EV, soc=0.3, departure_steps=2, required_soc=0.9),
        2: leave,
        3: lambda env: env.mobility.incoming("charger_2_1", EV, arrival_steps=1, soc_on_arrival=0.2),
        4: lambda env: (env.mobility.away("charger_2_1"),
                        env.mobility.connect("charger_2_1", EV, departure_steps=3, required_soc=0.8)),
    }
    env = CityLearnEnv(_schema(), central_agent=central_agent, interface=interface, random_seed=0,
                       mobility_provider=Scripted(plan))
    observations, _ = env.reset()
    assert _connected(env, observations, "charger_1_1") == (1.0, pytest.approx(0.3))
    assert _connected(env, observations, "charger_2_1")[0] == 0.0

    trace = [observations]
    while not env.terminated:
        observations, *_ = env.step(_actions(env, ev=1.0))
        trace.append(observations)

    battery = _vehicle(env).battery
    # Charged at building 1 in intervals 0 and 1, then driven: the SOC is carried, not reset.
    assert battery.soc[1] > battery.soc[0] > 0.3
    assert recorded["before_drive"] == pytest.approx(float(battery.soc[1]))
    assert battery.soc[2] == pytest.approx(recorded["before_drive"] - consumption, abs=1e-6)
    # No charging and no drift while away (external vehicle, no standby loss).
    assert battery.soc[3] == pytest.approx(float(battery.soc[2]))
    # The session at building 2 starts from the vehicle's own SOC and is the KPI arrival reference.
    arrival_charger = _charger(env, "charger_2_1")
    assert arrival_charger._topology_connection_soc[4] == pytest.approx(float(battery.soc[3]))
    assert battery.soc[4] > battery.soc[3]
    # Observations returned by step() already show the connections written in that step's update.
    assert [_connected(env, trace[t], "charger_1_1")[0] for t in range(8)] == [1, 1, 0, 0, 0, 0, 0, 0]
    assert [_connected(env, trace[t], "charger_2_1")[0] for t in range(8)] == [0, 0, 0, 0, 1, 1, 1, 1]
    # The connected SOC observed on arrival is the arrival SOC, known before the action.
    assert _connected(env, trace[4], "charger_2_1")[1] == pytest.approx(float(battery.soc[3]))
    if interface == "flat":
        assert _flat_observation(env, trace[3], "electric_vehicle_charger_charger_2_1_incoming_state") == 1.0
        assert _flat_observation(
            env, trace[4], "connected_electric_vehicle_at_charger_charger_2_1_departure_time") == 3.0
        assert _flat_observation(
            env, trace[6], "connected_electric_vehicle_at_charger_charger_2_1_departure_time") == 1.0
    assert np.all(_charger(env, "charger_1_1").electricity_consumption[2:] == 0.0)


@pytest.mark.parametrize("soc_change", [-0.1, 0.0, 0.1])
def test_back_to_back_connections_preserve_provenance(soc_change):
    def reconnect(env):
        previous_soc = env.mobility.vehicle_soc(EV)
        env.mobility.connect("charger_1_1", EV, session_id="second", soc=previous_soc + soc_change)

    provider = Scripted({
        0: lambda env: env.mobility.connect("charger_1_1", EV, soc=0.3, session_id="first"),
        1: reconnect,
        2: lambda env: env.mobility.connect("charger_1_1", EV, session_id="third"),
    })
    env = CityLearnEnv(_schema(), central_agent=True, random_seed=0, mobility_provider=provider)
    with IndependentBalanceAudit(env):
        env.step(_flat_actions(env, ev=1.0))
        charger = _charger(env, "charger_1_1")
        capacity_kwh = _vehicle(env).battery.capacity
        assert charger._topology_connection_soc[1] == pytest.approx(_vehicle(env).battery.soc[0] + soc_change)
        env.step(_flat_actions(env, ev=0.0))
        assert charger._topology_connection_soc[2] == pytest.approx(_vehicle(env).battery.soc[1])
        env.step(_flat_actions(env, ev=0.0))
    _, district = env._provenance_service.summary()
    assert district["grid_external_reset_kwh"] == district["unknown_external_reset_kwh"] == 0.0
    moved = district["grid_mobility_kwh"] + district["unknown_mobility_kwh"]
    assert moved == pytest.approx(max(-soc_change, 0.0) * capacity_kwh, abs=2e-6)
    assert district["grid_stored_kwh"] > 0.0


def test_incoming_for_the_connected_vehicle_ends_its_session():
    plan = {
        0: lambda env: env.mobility.connect("charger_1_1", EV, soc=0.3, departure_steps=2, required_soc=0.9),
        # The vehicle left after interval 1 and announces its return in two steps, without away().
        2: lambda env: env.mobility.incoming("charger_1_1", EV, arrival_steps=2, soc_on_arrival=0.25),
        4: lambda env: env.mobility.connect("charger_1_1", EV, departure_steps=5, required_soc=0.8),
    }
    env = CityLearnEnv(_schema(), central_agent=True, random_seed=0, mobility_provider=Scripted(plan))
    observations, _ = env.reset()
    trace = [observations]
    while not env.terminated:
        observations, *_ = env.step(_flat_actions(env, ev=1.0))
        trace.append(observations)

    charger = _charger(env, "charger_1_1")
    simulation = charger.charger_simulation
    assert list(simulation.electric_vehicle_charger_state) == [1, 1, 2, 2, 1, 1, 1, 1]
    assert list(simulation.electric_vehicle_estimated_arrival_time[2:4]) == [2, 1]
    assert _flat_observation(env, trace[2], "electric_vehicle_charger_charger_1_1_incoming_state") == 1.0
    assert _flat_observation(env, trace[2], "electric_vehicle_charger_charger_1_1_connected_state") == 0.0
    assert np.all(charger.electricity_consumption[2:4] == 0.0)
    # The return is a new session that starts from the vehicle's own SOC.
    assert simulation.electric_vehicle_session_id[1] != simulation.electric_vehicle_session_id[4]
    assert charger._topology_connection_soc[4] == pytest.approx(float(_vehicle(env).battery.soc[3]))
    kpis = env.evaluate_v2(include_business_as_usual=False)
    district = kpis[kpis["level"] == "district"].set_index("cost_function")["value"]
    assert district["district_ev_events_departure_count"] == 1


def test_provider_reads_away_soc_while_entity_observation_stays_unavailable():
    plan = {3: lambda env: env.mobility.set_vehicle_soc(EV, 0.123)}
    env = CityLearnEnv(_schema(), central_agent=True, interface="entity", random_seed=0,
                       mobility_provider=Scripted(plan))
    env.reset()
    for _ in range(3):
        observations, *_ = env.step(_entity_actions(env))
    specs = env.entity_specs["tables"]["ev"]
    soc = observations["tables"]["ev"][specs["ids"].index(EV), specs["features"].index("soc")]
    assert soc == -1.0
    assert env.mobility.vehicle_soc(EV) == pytest.approx(0.123)


# -------------------------------------------------------------------- energy limits


def test_external_vehicle_has_no_random_drift_but_other_vehicles_keep_it():
    env = CityLearnEnv(_schema(second_ev_external=False), central_agent=True, random_seed=0,
                       mobility_provider=Scripted())
    env.reset()
    while not env.terminated:
        env.step(_flat_actions(env))
    external = _vehicle(env, EV).battery.soc[:env.time_steps - 1]
    drifting = _vehicle(env, EV2).battery.soc[:env.time_steps - 1]
    assert np.all(external == external[0])
    assert len(set(np.round(drifting, 6))) > 1


# ----------------------------------------------------------------------- episodes


def test_every_episode_starts_away_and_calls_reset():
    plan = {0: lambda env: env.mobility.connect("charger_1_1", EV, soc=0.5, departure_steps=10),
            2: lambda env: env.mobility.connect("charger_2_1", EV2)}
    provider = Scripted(plan)
    env = CityLearnEnv(_schema(second_ev_external=True), central_agent=True, random_seed=0, episode_time_steps=4,
                       mobility_provider=provider)
    for episode in range(2):
        provider.calls.clear()
        env.reset()
        assert env.time_steps == 4
        # Clamped to the episode length, the observation-space bound.
        assert _charger(env, "charger_1_1").charger_simulation.electric_vehicle_departure_time[0] == 4
        assert np.all(_charger(env, "charger_2_1").charger_simulation.electric_vehicle_charger_state == 3)
        while not env.terminated:
            env.step(_flat_actions(env, ev=1.0))
        assert provider.calls == [("reset", 0), ("update", 1, 1), ("update", 2, 2)]
        states = _charger(env, "charger_2_1").charger_simulation.electric_vehicle_charger_state
        assert list(states) == [3, 3, 1, 1]


def test_disjoint_reset_clears_previous_rows_and_starts_a_new_mobility_session():
    name = "charger_1_1"
    provider = Scripted({0: lambda env: env.mobility.connect(name, EV, departure_steps=1, required_soc=0.9)})
    env = CityLearnEnv(_schema(), central_agent=True, random_seed=0, episode_time_steps=[(0, 3), (4, 7)],
                       episode_split_boundary="disjoint", ev_soc_carryover=False, mobility_provider=provider)
    env.reset()
    initial = _charger(env, name).charger_simulation
    first_session = initial.electric_vehicle_session_id[0]
    while not env.terminated:
        env.step(_flat_actions(env))

    provider.plan[1] = lambda env: env.mobility.away(name)
    env.reset()
    simulation = _charger(env, name).charger_simulation
    assert simulation.start_time_step == 4
    assert np.all(simulation._electric_vehicle_charger_state[:4] == 3)
    assert simulation.electric_vehicle_session_id[0] != first_session
    while not env.terminated:
        env.step(_flat_actions(env))
    for reference in (env, env.run_business_as_usual_baseline().env):
        kpis = reference.evaluate_v2(include_business_as_usual=False)
        district = kpis[kpis["level"] == "district"].set_index("cost_function")["value"]
        assert district["district_ev_departure_audit_departures_count"] == 1.0


def test_external_departure_is_one_based_with_zero_remaining_steps():
    from citylearn.internal.building_ops import BuildingOpsService

    provider = Scripted({0: lambda env: env.mobility.connect("charger_1_1", EV, departure_steps=0)})
    env = CityLearnEnv(_schema(), central_agent=True, mobility_provider=provider)
    charger = _charger(env, "charger_1_1")
    simulation = charger.charger_simulation
    assert simulation.electric_vehicle_departure_time[0] == 0
    assert env._classify_charger_departure_zero_based(simulation) is False
    assert BuildingOpsService._classify_charger_ev_departure_zero_based(simulation) is False


def test_entity_interface_and_step_many_call_the_provider_once_per_step():
    provider = Scripted({0: lambda env: env.mobility.connect("charger_1_1", EV, soc=0.5)})
    env = CityLearnEnv(_schema(), central_agent=True, interface="entity", random_seed=0, mobility_provider=provider)
    provider.calls.clear()
    env.reset()
    env.step(_entity_actions(env, ev=0.5))
    _ = env.observations
    _ = env.observations
    env.step_many(_entity_actions(env, ev=0.5), repeat_steps=3)
    assert provider.calls == [("reset", 0)] + [("update", t, t) for t in range(1, 5)]


# ------------------------------------------------------------------ KPIs and BAU


def test_departure_kpis_and_business_as_usual_replay_follow_the_written_sessions():
    plan = {
        0: lambda env: env.mobility.connect("charger_1_1", EV, soc=0.3, departure_steps=2, required_soc=0.5),
        2: lambda env: (env.mobility.away("charger_1_1"), env.mobility.set_vehicle_soc(EV, 0.25)),
        3: lambda env: env.mobility.connect("charger_2_1", EV, departure_steps=2, required_soc=0.95),
        5: lambda env: env.mobility.away("charger_2_1"),
    }
    env = CityLearnEnv(_schema(), central_agent=True, random_seed=0, mobility_provider=Scripted(plan))
    env.reset()
    while not env.terminated:
        # Half power: the BAU charges at full power and must deliver more in the same sessions.
        env.step(_flat_actions(env, ev=0.5))

    kpis = env.evaluate_v2()
    district = kpis[kpis["level"] == "district"].set_index("cost_function")["value"]
    assert district["district_ev_events_departure_count"] == 2
    assert district["district_ev_departure_audit_departures_count"] == 2
    assert district["district_ev_departure_audit_service_coverage_ratio"] == 1.0
    assert district["district_ev_departure_audit_target_unknown_count"] == 0
    controlled = float(sum(np.sum(_charger(env, c).electricity_consumption) for c in ("charger_1_1", "charger_2_1")))
    assert district["district_ev_total_charge_kwh"] == pytest.approx(controlled, rel=1e-5)
    assert district["district_ev_total_charge_business_as_usual_kwh"] > controlled

    bau = env.run_business_as_usual_baseline().env
    bau_battery = _vehicle(bau).battery
    for name in ("charger_1_1", "charger_2_1"):
        ours = _charger(env, name).charger_simulation
        theirs = _charger(bau, name).charger_simulation
        assert list(theirs.electric_vehicle_charger_state[:7]) == list(ours.electric_vehicle_charger_state[:7])
        assert list(theirs.electric_vehicle_session_id[:7]) == list(ours.electric_vehicle_session_id[:7])
    # The BAU starts from the same arrival SOC, then sees the same driving consumption as a change.
    assert bau_battery.soc[0] > _vehicle(env).battery.soc[0]
    driven = float(_vehicle(env).battery.soc[2]) - float(_vehicle(env).battery.soc[1])
    assert float(bau_battery.soc[2]) - float(bau_battery.soc[1]) == pytest.approx(driven, abs=1e-6)
    bau_consumption = _charger(bau, "charger_2_1").electricity_consumption
    assert bau_consumption[3] == pytest.approx(7.2 * STEP_SECONDS / 3600.0, rel=1e-5)


@pytest.mark.parametrize("departure_steps, departures", [(10, 0), (3, 1)])
def test_disjoint_split_counts_a_live_departure_only_from_the_provider_countdown(departure_steps, departures):
    # No provider row exists after the episode. A session still connected at its end departs in it only
    # when the countdown ends at the terminal row, also when a capped countdown reaches 2 there.
    plan = {0: lambda env: env.mobility.connect("charger_1_1", EV, departure_steps=departure_steps,
                                                required_soc=0.9, session_id="s1")}
    env = CityLearnEnv(_schema(), central_agent=True, random_seed=0, episode_time_steps=4,
                       episode_split_boundary="disjoint", mobility_provider=Scripted(plan))
    env.reset()
    while not env.terminated:
        env.step(_flat_actions(env))

    kpis = env.evaluate_v2(include_business_as_usual=False)
    district = kpis[kpis["level"] == "district"].set_index("cost_function")["value"]
    assert district["district_ev_events_departure_count"] == departures
    assert district["district_ev_departure_audit_departures_count"] == departures


@pytest.mark.parametrize("boundary", ["shared", "disjoint"])
@pytest.mark.parametrize("carryover", [False, True])
def test_a_live_session_that_ends_at_the_episode_boundary_departs_once(boundary, carryover):
    class Provider:
        """Connects the EV on global rows 0 to 2 (countdown 3, 2, 1) and frees the charger from row 3."""

        def reset(self, env):
            self.update(env, 0)

        def update(self, env, time_step):
            row = int(env.episode_tracker.episode_start_time_step) + int(time_step)
            if row == 0:
                env.mobility.connect("charger_1_1", EV, departure_steps=3, required_soc=0.9, session_id="s1")
            elif row >= 3:
                env.mobility.away("charger_1_1")

    env = CityLearnEnv(_schema(), central_agent=True, random_seed=0, episode_time_steps=4,
                       episode_split_boundary=boundary, ev_soc_carryover=carryover, mobility_provider=Provider())
    departures = []
    for _ in range(2):
        env.reset()
        while not env.terminated:
            env.step(_flat_actions(env, ev=1.0))
        kpis = env.evaluate_v2(include_business_as_usual=False)
        district = kpis[kpis["level"] == "district"].set_index("cost_function")["value"]
        departures.append(float(district["district_ev_events_departure_count"]))
    assert departures == [1.0, 0.0]


def test_entity_interface_shows_incoming_vehicles_of_external_chargers():
    plan = {1: lambda env: env.mobility.incoming("charger_2_1", EV, arrival_steps=2, soc_on_arrival=0.3)}
    env = CityLearnEnv(_schema(), central_agent=True, interface="entity", random_seed=0,
                       mobility_provider=Scripted(plan))
    env.reset()
    env.step(_entity_actions(env))
    features = env.entity_specs["tables"]["charger"]["features"]
    assert "incoming_state" in features
    assert _charger(env, "charger_2_1").incoming_electric_vehicle is _vehicle(env)


def test_comparison_evidence_records_the_provider_identity():
    class Identified(Scripted):
        def __init__(self, identity):
            super().__init__()
            self.identity = identity

        def comparison_identity(self):
            return self.identity

    first = context(CityLearnEnv(_schema(), central_agent=True, mobility_provider=Identified({"seed": 1})), {})
    same = context(CityLearnEnv(_schema(), central_agent=True, mobility_provider=Identified({"seed": 1})), {})
    other = context(CityLearnEnv(_schema(), central_agent=True, mobility_provider=Identified({"seed": 2})), {})
    assert first["mobility"]["provider_identity"] == {"seed": 1}
    assert "mobility" not in compare_manifests(
        {"comparison_context": first}, {"comparison_context": same})["mismatches"]
    assert "mobility" in compare_manifests(
        {"comparison_context": first}, {"comparison_context": other})["mismatches"]
    # Without an identity the mobility inputs are unknown, so the comparison gives no controller claim.
    plain = context(CityLearnEnv(_schema(), central_agent=True, mobility_provider=Scripted()), {})
    assert "mobility_provider_identity" in compare_manifests(
        {"comparison_context": plain}, {"comparison_context": plain})["missing_evidence"]
    assert "mobility_provider_identity" not in compare_manifests(
        {"comparison_context": first}, {"comparison_context": same})["missing_evidence"]

    env = CityLearnEnv(_schema(), central_agent=True, mobility_provider=Identified({"seed": float("nan")}))
    with pytest.raises(ValueError, match="comparison_identity"):
        context(env, {})


# ----------------------------------------------------------------------- errors


def _error_env(action, *, second_ev=True, file_charger=False):
    plan = {0: action}
    env = CityLearnEnv(
        _schema(second_ev_external=True if second_ev else None, file_charger_in_building_1=file_charger),
        central_agent=True, random_seed=0,
    )
    env.mobility_provider = Scripted(plan)
    return env


@pytest.mark.parametrize(
    "action, message",
    [
        (lambda env: env.mobility.connect("charger_9_9", EV), "Unknown charger 'charger_9_9'"),
        (lambda env: env.mobility.connect("charger_1_1", "Nobody"), "Unknown electric vehicle 'Nobody'"),
        (lambda env: (env.mobility.connect("charger_1_1", EV), env.mobility.connect("charger_2_1", EV)),
         "connected to charger 'charger_1_1'"),
        (lambda env: (env.mobility.connect("charger_1_1", EV), env.mobility.connect("charger_1_1", EV2)),
         "is connected to 'Electric_Vehicle_1'"),
        (lambda env: (env.mobility.connect("charger_1_1", EV), env.mobility.incoming("charger_1_1", EV2)),
         "before announcing"),
        (lambda env: env.mobility.connect("charger_1_1", EV, soc=1.2), r"soc must be in \[0, 1\]"),
        (lambda env: env.mobility.connect("charger_1_1", EV, soc=float("nan")), "soc must be finite"),
        (lambda env: env.mobility.connect("charger_1_1", EV, required_soc=-0.1), "required_soc must be in"),
        (lambda env: env.mobility.set_vehicle_soc(EV, -0.01), r"soc must be in \[0, 1\]"),
        (lambda env: env.mobility.incoming("charger_1_1", EV, soc_on_arrival=1.5), "soc_on_arrival must be in"),
        (lambda env: env.mobility.connect("charger_1_1", EV, soc=True), "soc must be a number"),
        (lambda env: env.mobility.connect("charger_1_1", EV, departure_steps=np.bool_(False)),
         "departure_steps must be a number"),
        (lambda env: env.mobility.connect("charger_1_1", EV, departure_steps=-2), "departure_steps must be"),
        (lambda env: env.mobility.connect("charger_1_1", EV, departure_steps=1.5), "departure_steps must be"),
        (lambda env: env.mobility.connect("charger_1_1", EV, session_id=" "), "session_id must be"),
    ],
)
def test_invalid_writes_raise_clear_errors(action, message):
    env = _error_env(action)
    with pytest.raises(ValueError, match=message):
        env.reset()


@pytest.mark.parametrize("file_charger", [False, True], ids=["live", "file"])
def test_incoming_rejects_a_vehicle_connected_to_another_charger(file_charger):
    def announce(env):
        if not file_charger:
            env.mobility.connect("charger_1_1", EV)
        env.mobility.incoming("charger_2_1", EV, arrival_steps=1)

    env = _error_env(announce, file_charger=file_charger)
    with pytest.raises(ValueError, match="connected to charger 'charger_1_1'"):
        env.reset()


def test_incoming_allows_a_vehicle_released_by_another_charger():
    def announce(env):
        env.mobility.away("charger_1_1")
        env.mobility.incoming("charger_2_1", EV, arrival_steps=2)

    provider = Scripted({0: lambda env: env.mobility.connect("charger_1_1", EV), 1: announce})
    env = CityLearnEnv(_schema(), central_agent=True, mobility_provider=provider, random_seed=0)
    env.reset()
    env.step(_flat_actions(env))

    assert _charger(env, "charger_1_1").connected_electric_vehicle is None
    assert _charger(env, "charger_2_1").incoming_electric_vehicle is _vehicle(env)


def test_writes_to_running_sessions_and_file_chargers_are_rejected():
    env = _error_env(lambda env: env.mobility.connect("charger_1_1", EV), file_charger=True)
    with pytest.raises(ValueError, match="reads its schedule from a file"):
        env.reset()

    plan = {0: lambda env: env.mobility.connect("charger_1_1", EV, soc=0.4),
            1: lambda env: env.mobility.connect("charger_1_1", EV, soc=0.6)}
    env = CityLearnEnv(_schema(), central_agent=True, random_seed=0, mobility_provider=Scripted(plan))
    env.reset()
    with pytest.raises(ValueError, match="soc is accepted only when a session starts"):
        env.step(_flat_actions(env))

    plan = {0: lambda env: env.mobility.connect("charger_1_1", EV, soc=0.4),
            1: lambda env: env.mobility.set_vehicle_soc(EV, 0.6)}
    env = CityLearnEnv(_schema(), central_agent=True, random_seed=0, mobility_provider=Scripted(plan))
    env.reset()
    with pytest.raises(ValueError, match="continues its charging session"):
        env.step(_flat_actions(env))


@pytest.mark.parametrize("write_separately", [False, True])
def test_same_step_disconnect_does_not_allow_soc_write_into_a_continuing_session(write_separately):
    charger = "charger_1_1"
    session = "live"

    def reconnect(env):
        env.mobility.away(charger)
        if write_separately:
            env.mobility.set_vehicle_soc(EV, 0.6)
        env.mobility.connect(charger, EV, session_id=session, soc=None if write_separately else 0.6)

    def start(env):
        env.mobility.connect(charger, EV, session_id=session, soc=0.4)

    env = CityLearnEnv(_schema(), central_agent=True, mobility_provider=Scripted({0: start, 1: reconnect}))
    with pytest.raises(ValueError, match="soc is accepted only when a session starts"):
        env.step(_flat_actions(env))


def _fixed_trip_schema(tmp_path):
    """Building_1 replays charger_1_1.csv with fixed trip energy for EV; charger_2_1 stays external."""

    root = tmp_path / "trace"
    shutil.copytree(DEMO, root)
    schedule = pd.read_csv(root / "charger_1_1.csv")
    schedule["electric_vehicle_trip_energy_kwh"] = [2.0] + [np.nan] * (len(schedule) - 1)
    schedule.to_csv(root / "charger_1_1.csv", index=False)
    schema = _schema(file_charger_in_building_1=True)
    schema["root_directory"] = str(root)
    return schema


@pytest.mark.parametrize(
    "step, action",
    [
        (0, lambda env: env.mobility.set_vehicle_soc(EV, 0.2)),
        (4, lambda env: env.mobility.connect("charger_2_1", EV)),
        (4, lambda env: env.mobility.incoming("charger_2_1", EV, arrival_steps=1)),
    ],
)
def test_fixed_trip_vehicles_reject_provider_writes(tmp_path, step, action):
    # The schedule deducts the trip energy at arrival. Provider writes would count driving twice or add
    # sessions that the replayed visits do not know.
    env = CityLearnEnv(_fixed_trip_schema(tmp_path), central_agent=True, random_seed=0)
    env.mobility_provider = Scripted({step: action})
    with pytest.raises(ValueError, match="follows a fixed-trip charger schedule"):
        env.reset()
        while env.time_step < step:
            env.step(_flat_actions(env))


def test_writes_outside_the_provider_are_rejected():
    env = CityLearnEnv(_schema(), central_agent=True, random_seed=0)
    env.reset()
    with pytest.raises(RuntimeError, match="only while CityLearn calls the mobility provider"):
        env.mobility.connect("charger_1_1", EV)
    assert env.mobility.vehicle_soc(EV) == pytest.approx(0.4)
    assert env.mobility.charger_energy_kwh("charger_1_1") == 0.0


def test_duplicate_external_charger_ids_are_rejected():
    schema = _schema()
    schema["buildings"]["Building_2"]["chargers"] = {
        "charger_1_1": schema["buildings"]["Building_2"]["chargers"]["charger_2_1"]}
    with pytest.raises(ValueError, match="Charger ids must be unique"):
        CityLearnEnv(schema, central_agent=True, random_seed=0)


def test_mobility_comparison_evidence_records_the_active_provider():
    class Replacement(Scripted):
        pass

    env = CityLearnEnv(_schema(), central_agent=True, mobility_provider=Scripted())
    live = context(env, {})
    assert live["mobility"] == {
        "source": "external",
        "provider": f"{Scripted.__module__}.{Scripted.__qualname__}",
        "provider_identity": None,
        "external_chargers": ["charger_1_1", "charger_2_1"],
        "external_vehicles": [EV],
        "business_as_usual": "observed_mobility_replay",
    }
    env.mobility_provider = Replacement()
    assert context(env, {})["mobility"] == live["mobility"]
    env.reset()
    changed = context(env, {})
    assert "mobility" in compare_manifests(
        {"comparison_context": live}, {"comparison_context": changed}
    )["mismatches"]


def test_comparison_evidence_includes_external_vehicles_with_file_chargers():
    schema = _schema(file_charger_in_building_1=True)
    del schema["buildings"]["Building_2"]
    env = CityLearnEnv(schema, central_agent=True)
    evidence = context(env, {})["mobility"]
    assert evidence["external_chargers"] == []
    assert evidence["external_vehicles"] == [EV]


def test_provider_replacement_applies_at_reset():
    first = Scripted()
    second = Scripted()
    env = CityLearnEnv(_schema(), central_agent=True, mobility_provider=first)
    env.mobility_provider = second
    env.step(_flat_actions(env))
    assert first.calls == [("reset", 0), ("update", 1, 1)]
    assert second.calls == []
    env.reset()
    assert second.calls == [("reset", 0)]


def test_finalizer_reads_settled_terminal_transfer_once():
    class Provider(Scripted):
        def finalize(self, env):
            self.seen["terminal_energy"] = env.mobility.charger_energy_kwh("charger_1_1")
            self.seen["terminal_soc"] = env.mobility.vehicle_soc(EV)
            self.calls.append(("finalize", env.time_step))
            with pytest.raises(RuntimeError, match="only while CityLearn calls the mobility provider"):
                env.mobility.away("charger_1_1")

    provider = Provider({0: lambda env: env.mobility.connect("charger_1_1", EV, soc=0.2)})
    env = CityLearnEnv(_schema(), central_agent=True, mobility_provider=provider)
    while not env.terminated:
        env.step(_flat_actions(env, ev=1.0))
    assert provider.calls[-1] == ("finalize", env.time_step)
    assert [kind for kind, *_ in provider.calls].count("finalize") == 1
    assert provider.seen["terminal_energy"] == _charger(env, "charger_1_1").electricity_consumption[-2] > 0
    assert provider.seen["terminal_soc"] == env.mobility.vehicle_soc(EV)


def test_schema_errors():
    schema = _schema()
    schema["buildings"]["Building_1"]["chargers"]["charger_1_1"]["charger_simulation"] = {"source": "sumo"}
    with pytest.raises(ValueError, match='charger_simulation.source must be "external"'):
        CityLearnEnv(schema, central_agent=True)

    schema = _schema()
    schema["buildings"]["Building_1"]["chargers"]["charger_1_1"]["charger_simulation"] = {
        "source": "external", "file": "x.csv"}
    with pytest.raises(ValueError, match="unknown keys"):
        CityLearnEnv(schema, central_agent=True)

    with pytest.raises(ValueError, match='not supported with topology_mode="dynamic"'):
        CityLearnEnv(_schema(), central_agent=True, interface="entity", topology_mode="dynamic")

    # Without external chargers, an external vehicle or a provider is still rejected under dynamic topology.
    schema = _schema(file_charger_in_building_1=True)
    schema["buildings"]["Building_2"]["chargers"] = {}
    with pytest.raises(ValueError, match='external vehicles are not supported with topology_mode="dynamic"'):
        CityLearnEnv(copy.deepcopy(schema), central_agent=True, interface="entity", topology_mode="dynamic")
    schema["electric_vehicles_def"][EV]["external"] = False
    with pytest.raises(ValueError, match='mobility_provider is not supported with topology_mode="dynamic"'):
        CityLearnEnv(copy.deepcopy(schema), central_agent=True, interface="entity", topology_mode="dynamic",
                     mobility_provider=Scripted())
    # Assignment fails before a reset can advance the episode.
    env = CityLearnEnv(schema, central_agent=True, interface="entity", topology_mode="dynamic", episode_time_steps=3)
    episode = env.episode_tracker.episode
    with pytest.raises(ValueError, match='mobility_provider is not supported with topology_mode="dynamic"'):
        env.mobility_provider = Scripted()
    assert env.mobility_provider is None
    assert env.episode_tracker.episode == episode
