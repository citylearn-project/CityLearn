# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

import json
import shutil
import numpy as np
import pandas as pd
import pytest

from pathlib import Path
from private_access import kpi_service

pytest.importorskip("gymnasium")

from citylearn.citylearn import CityLearnEnv
from citylearn.data import ChargerSimulation
from citylearn.internal import ev_departure_audit
from citylearn.internal.loading import CityLearnLoadingService


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = str((ROOT / "data/datasets/citylearn_challenge_2022_phase_all_plus_evs/schema.json").resolve(strict=True))
MINUTE_SCHEMA_PATH = (ROOT / "tests/data/minute_ev_demo/schema.json").resolve(strict=True)


def _zero_actions(env: CityLearnEnv):
    return [np.zeros(space.shape, dtype="float32") for space in env.action_space]


def _find_transition(from_state: int):
    for csv_path in sorted(Path(SCHEMA_PATH).parent.glob("charger_*_*.csv")):
        df = pd.read_csv(csv_path)
        for idx in range(len(df) - 1):
            if (
                df.loc[idx, "electric_vehicle_charger_state"] == from_state
                and df.loc[idx + 1, "electric_vehicle_charger_state"] == 1
            ):
                return csv_path, idx

    raise AssertionError(f"No {from_state}->1 transition found in {Path(SCHEMA_PATH).parent}.")


@pytest.mark.parametrize("from_state", [2, 3])
def test_ev_soc_matches_dataset_on_arrival(from_state: int):
    csv_path, transition_index = _find_transition(from_state)
    charger_id = csv_path.stem

    env = CityLearnEnv(SCHEMA_PATH, central_agent=True, random_seed=0)
    env.reset()

    # Advance the environment to the timestep of interest.
    for _ in range(transition_index + 1):
        env.step(_zero_actions(env))

    # Identify the EV connected to the selected charger.
    target_ev_id = None

    for building in env.buildings:
        for charger in building.electric_vehicle_chargers or []:
            if charger.charger_id == charger_id:
                sim = charger.charger_simulation
                target_ev_id = sim.electric_vehicle_id[transition_index + 1]
                break
        if target_ev_id:
            break

    assert target_ev_id, "Expected EV id for charger transition not found."

    ev = next(ev for ev in env.electric_vehicles if ev.name == target_ev_id)

    step = env.time_step
    prev_state = sim.electric_vehicle_charger_state[step - 1] if step > 0 else float("nan")

    candidate_index = None
    if prev_state in (2, 3):
        candidate_index = step - 1
    elif 0 <= step < len(sim.electric_vehicle_estimated_soc_arrival):
        candidate_index = step

    estimated_soc = None
    if candidate_index is not None and 0 <= candidate_index < len(sim.electric_vehicle_estimated_soc_arrival):
        candidate_value = sim.electric_vehicle_estimated_soc_arrival[candidate_index]
        if isinstance(candidate_value, (float, np.floating)) and not np.isnan(candidate_value) and candidate_value >= 0:
            estimated_soc = float(candidate_value)

    if estimated_soc is None:
        expected_soc = float(ev.battery.soc[step - 1])
        required_soc = float(sim.electric_vehicle_required_soc_departure[step])
        assert float(ev.battery.soc[env.time_step]) == pytest.approx(expected_soc, abs=1e-6)
        if not np.isclose(expected_soc, required_soc):
            assert float(ev.battery.soc[env.time_step]) != pytest.approx(required_soc, abs=1e-6)
        return

    expected_soc = estimated_soc

    assert pytest.approx(expected_soc, abs=1e-6) == float(ev.battery.soc[env.time_step])


def test_arrival_soc_estimate_found_on_earlier_incoming_row():
    # charger_12_1: Electric_Vehicle_4 is incoming at rows 705 (one step to arrival, estimate 17 %) and
    # 706 (no estimate), then connects at 707.
    env = CityLearnEnv(
        SCHEMA_PATH, central_agent=True, simulation_start_time_step=695, simulation_end_time_step=730, random_seed=1,
    )
    env.reset()
    charger = next(
        c for b in env.buildings for c in (b.electric_vehicle_chargers or []) if c.charger_id == 'charger_12_1'
    )
    sim = charger.charger_simulation
    ev = next(e for e in env.electric_vehicles if e.name == 'Electric_Vehicle_4')
    arrival = 707 - 695
    assert sim.electric_vehicle_charger_state[arrival - 2:arrival + 1].tolist() == [2, 2, 1]
    assert sim.electric_vehicle_estimated_soc_arrival[arrival - 1] < 0.0, 'last incoming row has no estimate'
    estimate = float(sim.electric_vehicle_estimated_soc_arrival[arrival - 2])
    assert estimate == pytest.approx(0.17, abs=0.05)

    while env.time_step < arrival:
        env.step(_zero_actions(env))

    assert charger.connected_electric_vehicle is ev
    assert float(ev.battery.soc[arrival]) == pytest.approx(estimate, abs=1e-6)
    states = np.asarray(sim.electric_vehicle_charger_state, dtype='float64')
    assert kpi_service(env)._ev_arrival_soc_for_interval(sim, ev, states, arrival) == pytest.approx(estimate, abs=1e-6)
    env.close()


def _connection_soc(schema, charger_id: str, connection: int, window: tuple, episode_start: int) -> float:
    """SOC with which an EV connects to `charger_id` at time step `connection` of a simulation `window`."""

    env = CityLearnEnv(
        schema, random_seed=0, offline=True, simulation_start_time_step=window[0],
        simulation_end_time_step=window[1], episode_time_steps=[(episode_start, window[1])],
    )
    try:
        env.reset()
        while env.time_step < connection - episode_start:
            env.step([np.zeros(space.shape, dtype='float32') for space in env.action_space])
        charger = next(
            c for b in env.buildings for c in (b.electric_vehicle_chargers or []) if c.charger_id == charger_id
        )
        return float(charger.connected_electric_vehicle.battery.soc[env.time_step])
    finally:
        env.close()


@pytest.mark.parametrize('dataset, charger_id, connection, start, expected', [
    # The estimate is on row 333.
    ('citylearn_three_phase_electrical_service_demo', 'charger_15_1', 334, 334, 0.01),
    ('citylearn_three_phase_dynamic_topology_demo', 'charger_15_1', 334, 334, 0.01),
    # The estimate is on row 705. The window starts on the connection, or on the second of two incoming rows.
    ('citylearn_challenge_2022_phase_all_plus_evs', 'charger_12_1', 707, 707, 0.17),
    ('citylearn_challenge_2022_phase_all_plus_evs', 'charger_12_1', 707, 706, 0.17),
    # The file of this charger has rows for the steps 1000 to 3199 only, and the loader fills its blank cells.
    ('citylearn_three_phase_dynamic_topology_demo', 'charger_18_1', 1050, 1050, 0.79),
    # Parquet file with 15-second rows.
    ('citylearn_three_phase_dynamic_asset_changes_demo_15s_parquet', 'charger_1_1', 10320, 10320, 0.84),
])
def test_window_that_starts_at_a_connection_reads_the_arrival_soc_before_it(
    dataset, charger_id, connection, start, expected,
):
    if dataset.endswith('parquet'):
        pytest.importorskip('pyarrow')

    # The window is long enough to hold the estimate of the next EV.
    for first in (start, start - 50):
        soc = _connection_soc(dataset, charger_id, connection, (first, connection + 50), start)
        assert soc == pytest.approx(expected, abs=1e-6)


#: Arrival SOC in percent by time step. The trip of the EV is longer than the rows that are read back first.
_LONG_TRIP = {234: 35.0, 250: 35.0}


def _schema_with_arrival(
    tmp_path, estimates: dict, first_incoming: int = 234, sessions: dict = None, noise_std: float = 0.0,
) -> dict:
    """`charger_1_1` alone, with an EV that is on its way from step `first_incoming` on and connects at step 334.

    `estimates` gives the arrival SOC in percent, and `sessions` the session ID from a time step on.
    """

    incoming = 334 - first_incoming
    schema = json.loads(Path(SCHEMA_PATH).read_text(encoding='utf-8'))
    schema['root_directory'] = str(Path(SCHEMA_PATH).parent)
    schema['buildings'] = {'Building_1': schema['buildings']['Building_1']}
    rows = pd.DataFrame({
        'electric_vehicle_charger_state': [3]*first_incoming + [2]*incoming + [1]*16,
        'electric_vehicle_id': [None]*first_incoming + ['Electric_Vehicle_5']*(incoming + 16),
        'electric_vehicle_departure_time': [np.nan]*334 + list(range(16, 0, -1)),
        'electric_vehicle_required_soc_departure': [np.nan]*334 + [80.0]*16,
        'electric_vehicle_estimated_arrival_time': (
            [np.nan]*first_incoming + list(range(incoming, 0, -1)) + [np.nan]*16
        ),
        'electric_vehicle_estimated_soc_arrival': pd.Series(estimates, dtype='float64').reindex(range(350)),
    })
    if sessions is not None:
        rows['electric_vehicle_session_id'] = pd.Series(sessions).reindex(range(350)).ffill()
    rows.to_csv(tmp_path / 'charger.csv', index=False)
    charger = schema['buildings']['Building_1']['chargers']['charger_1_1']
    charger.update(charger_simulation=str(tmp_path / 'charger.csv'), noise_std=noise_std)
    return schema


@pytest.mark.parametrize('noise_std, estimates', [
    (0.0, _LONG_TRIP), (0.05, _LONG_TRIP), (0.0, {**_LONG_TRIP, 334: 60.0}),
])
def test_window_start_finds_the_arrival_soc_of_a_long_trip(tmp_path, noise_std, estimates):
    schema = _schema_with_arrival(tmp_path, estimates, noise_std=noise_std)
    from_first_row = _connection_soc(schema, 'charger_1_1', 334, (0, 345), 334)

    assert (from_first_row == pytest.approx(0.35, abs=1e-6)) == (noise_std == 0.0)
    assert _connection_soc(schema, 'charger_1_1', 334, (334, 345), 334) == from_first_row
    assert _connection_soc(schema, 'charger_1_1', 334, (260, 345), 260) == from_first_row


@pytest.mark.parametrize('estimates, sessions, estimated_soc, used', [
    # The estimate belongs to an earlier session of the same EV.
    ({331: 60.0}, {330: 'S1', 332: 'S2'}, 0.6, False),
    # One percent. Only the value on row 100 shows that the column gives the arrival SOC in percent.
    ({100: 40.0, 333: 1.0}, None, 0.01, True),
])
def test_rows_before_the_window_are_read_like_the_whole_file(tmp_path, estimates, sessions, estimated_soc, used):
    schema = _schema_with_arrival(tmp_path, estimates, first_incoming=330, sessions=sessions)
    from_first_row = _connection_soc(schema, 'charger_1_1', 334, (0, 345), 334)

    assert (from_first_row == pytest.approx(estimated_soc, abs=1e-6)) == used
    assert _connection_soc(schema, 'charger_1_1', 334, (334, 345), 334) == from_first_row


def test_arrival_soc_before_the_window_applies_only_to_the_first_connection(tmp_path):
    schema = _schema_with_arrival(tmp_path, _LONG_TRIP)
    first_socs = []
    for window_start in (0, 334):
        env = CityLearnEnv(
            schema, random_seed=0, offline=True, simulation_start_time_step=window_start,
            simulation_end_time_step=345, episode_time_steps=[(334, 338), (339, 343)],
        )
        try:
            for _ in range(2):
                env.reset()
                charger = env.buildings[0].electric_vehicle_chargers[0]
                first_socs.append(float(charger.connected_electric_vehicle.battery.soc[0]))
        finally:
            env.close()

    # The EV connects at the start of the first episode, and it is already connected at the start of the second.
    assert first_socs[0] == pytest.approx(0.35, abs=1e-6)
    assert first_socs[1] != pytest.approx(0.35, abs=1e-6)
    assert first_socs[2:] == first_socs[:2]


@pytest.mark.parametrize('first_incoming, start, earlier', [
    # The EV is away at the start, the window holds an estimate, or the EV is already connected.
    (234, 0, []), (234, 100, []), (234, 234, []), (234, 240, []), (234, 335, []), (234, 340, []),
    # The EV is on its way after the last row with an estimate, or connects.
    (234, 260, [(196, 259)]), (234, 330, [(266, 329), (0, 329)]), (234, 334, [(270, 333), (0, 333)]),
    # A short trip without an estimate: the first block holds all of its rows.
    (330, 334, [(270, 333)]),
])
def test_rows_before_the_window_are_read_only_for_an_arrival_at_its_start(
    tmp_path, monkeypatch, first_incoming, start, earlier,
):
    schema = _schema_with_arrival(tmp_path, _LONG_TRIP, first_incoming)
    read = CityLearnLoadingService._read_timeseries_dataframe
    windows = []

    def counted_read(self, filepath, **kwargs):
        if str(filepath).endswith('charger.csv'):
            windows.append((kwargs['start_time_step'], kwargs['end_time_step']))
        return read(self, filepath, **kwargs)

    monkeypatch.setattr(CityLearnLoadingService, '_read_timeseries_dataframe', counted_read)
    env = CityLearnEnv(
        schema, random_seed=0, offline=True, simulation_start_time_step=start, simulation_end_time_step=345,
    )
    env.close()

    assert windows == [(start, 345), *earlier]


def test_arrival_soc_index_reads_only_the_incoming_rows_of_the_arriving_ev():
    index = ChargerSimulation.arrival_soc_index
    states = np.array([1, 2, 2, 2, 1, 3, 2, 3, 1, 2, 2, 1], dtype='float32')
    ids = np.array(['A', 'A', 'A', 'A', 'A', None, 'A', None, 'A', 'A', 'B', 'B'], dtype=object)
    soc = np.array([-0.1, 0.3, 0.4, -0.1, -0.1, -0.1, 0.5, -0.1, -0.1, 0.6, -0.1, -0.1], dtype='float32')

    assert index(states, ids, soc, 4) == 2  # latest estimate of the incoming block
    soc[3] = 0.45
    assert index(states, ids, soc, 4) == 3  # the usual case: the last incoming row
    assert index(states, ids, soc, 8) is None  # an announcement behind away rows is stale
    assert index(states, ids, soc, 11) is None  # never another EV's estimate
    soc[0] = 0.2
    assert index(states, ids, soc, 0) == 0  # no preceding row: the arrival row itself


def test_arrival_soc_index_stops_at_an_explicit_session_boundary():
    index = ChargerSimulation.arrival_soc_index
    states = np.array([1, 2, 2, 2, 1], dtype='float32')
    ids = np.array(['A'] * 5, dtype=object)
    soc = np.array([-0.1, 0.3, -0.1, -0.1, -0.1], dtype='float32')

    # One session, or no session IDs: the estimate on row 1 belongs to this arrival.
    for sessions in (None, np.array(['', '', np.nan, 'nan', ''], dtype=object), np.array(['S0'] + ['S1'] * 4, dtype=object)):
        assert index(states, ids, soc, 4, sessions) == 1
    # Row 1 announced an earlier session of the same EV, also across rows without a session ID.
    assert index(states, ids, soc, 4, np.array(['S0', 'S1', 'S2', 'S2', 'S2'], dtype=object)) is None
    assert index(states, ids, soc, 4, np.array(['S0', 'S1', '', '', 'S2'], dtype=object)) is None
    soc[1], soc[3] = -0.1, 0.3
    assert index(states, ids, soc, 4, np.array(['S0', 'S1', 'S1', 'S1', 'S2'], dtype=object)) is None
    soc[4] = 0.7
    assert index(states, ids, soc, 4, np.array(['S0', 'S1', 'S1', 'S1', 'S2'], dtype=object)) == 4  # its own estimate


def test_arrival_soc_index_falls_back_to_the_connection_row():
    index = ChargerSimulation.arrival_soc_index
    states = np.array([2, 2, 1, 3, 1, 2, 1], dtype='float32')
    ids = np.array(['A', 'A', 'A', None, 'A', 'B', 'A'], dtype=object)
    soc = np.array([-0.1, -0.1, 0.7, -0.1, 0.6, 0.2, 0.5], dtype='float32')

    assert index(states, ids, soc, 2) == 2  # incoming rows without an estimate
    assert index(states, ids, soc, 4) == 4  # an away row without an estimate
    assert index(states, ids, soc, 6) == 6  # never the estimate of another EV
    soc[1] = 0.4
    assert index(states, ids, soc, 2) == 1  # an estimate on the incoming rows comes first
    soc[4] = -0.1
    assert index(states, ids, soc, 4) is None  # no estimate at all: the EV keeps its simulated SOC


@pytest.mark.parametrize(
    "rows, expected_soc",
    [
        # (session ID, estimated arrival SOC) of the incoming rows 1-3 and the connection row 4.
        pytest.param([("", -0.1), ("", -0.1), ("", 0.35), ("", -0.1)], 0.35, id="incoming-row"),
        pytest.param([("", -0.1), ("", -0.1), ("", -0.1), ("", 0.7)], 0.7, id="connection-row-only"),
        pytest.param([("S1", 0.3), ("S2", -0.1), ("S2", -0.1), ("S2", -0.1)], None, id="earlier-session-in-incoming-rows"),
        pytest.param([("S1", -0.1), ("S1", -0.1), ("S1", 0.3), ("S2", -0.1)], None, id="earlier-session-before-connection"),
        pytest.param([("S1", 0.3), ("S2", -0.1), ("S2", -0.1), ("S2", 0.7)], 0.7, id="earlier-session-and-connection-row"),
    ],
)
def test_battery_arrival_soc_matches_kpi_and_departure_audit_references(rows, expected_soc):
    env = CityLearnEnv(str(MINUTE_SCHEMA_PATH), central_agent=True, random_seed=0)
    env.reset()
    charger = env.buildings[0].electric_vehicle_chargers[0]
    ev = charger.connected_electric_vehicle
    sim = charger.charger_simulation
    # The EV leaves after row 0, is incoming at rows 1-3 and connects again at row 4 until row 7.
    arrival = 4
    sim.electric_vehicle_charger_state[:8] = [1, 2, 2, 2, 1, 1, 1, 1]
    sim.electric_vehicle_id[:8] = ev.name
    sim.electric_vehicle_departure_time[:8] = [1, -1, -1, -1, 4, 3, 2, 1]
    sim.electric_vehicle_session_id[:8] = [""] + [session for session, _ in rows] + [rows[-1][0]] * 3
    sim.electric_vehicle_estimated_soc_arrival[:8] = [-0.1] + [soc for _, soc in rows] + [-0.1] * 3

    while env.time_step < arrival:
        env.step(_zero_actions(env))

    assert charger.connected_electric_vehicle is ev
    service = kpi_service(env)
    states = np.asarray(sim.electric_vehicle_charger_state, dtype='float64')
    assert service._ev_connected_interval_start(sim, states, 7) == arrival
    battery_soc = float(ev.battery.soc[arrival])
    audit_soc = ev_departure_audit.arrival_soc(service, sim, ev.battery, states, arrival)

    if expected_soc is None:
        # No estimate for this session: the EV keeps its simulated SOC, never the 30 % of session S1.
        assert battery_soc == pytest.approx(float(ev.battery.soc[arrival - 1]), abs=1e-6)
        assert battery_soc != pytest.approx(0.3, abs=1e-3)
        assert audit_soc is None
    else:
        assert battery_soc == pytest.approx(expected_soc, abs=1e-6)
        assert audit_soc == pytest.approx(battery_soc, abs=1e-6)

    assert service._ev_arrival_soc_for_interval(sim, ev, states, arrival) == pytest.approx(battery_soc, abs=1e-6)
    env.close()


@pytest.mark.parametrize("session_ids", [("1", "2"), ("01", "1")])
def test_numeric_csv_session_ids_keep_arrival_soc_within_the_session(tmp_path, session_ids):
    shutil.copytree(MINUTE_SCHEMA_PATH.parent, tmp_path, dirs_exist_ok=True)
    charger_path = tmp_path / "charger_1_1.csv"
    charger_data = pd.read_csv(charger_path)
    previous, current = session_ids
    charger_data["electric_vehicle_charger_state"] = [1, 2, 2, 2, 1, 1, 1, 1]
    charger_data["electric_vehicle_departure_time"] = [1, -1, -1, -1, 4, 3, 2, 1]
    charger_data["electric_vehicle_session_id"] = ["0", previous, "", current, current, current, current, current]
    charger_data["electric_vehicle_estimated_soc_arrival"] = [-0.1, 30, -0.1, -0.1, -0.1, -0.1, -0.1, -0.1]
    charger_data.to_csv(charger_path, index=False)

    env = CityLearnEnv(
        str(tmp_path / "schema.json"), central_agent=True, random_seed=0, physics_invariant_checks=True,
    )
    try:
        env.reset()
        arrival = 4
        for _ in range(arrival):
            env.step(_zero_actions(env))

        charger = env.buildings[0].electric_vehicle_chargers[0]
        ev = charger.connected_electric_vehicle
        sim = charger.charger_simulation
        assert sim.electric_vehicle_session_id[[1, 3]].tolist() == [previous, current]
        states = np.asarray(sim.electric_vehicle_charger_state, dtype="float64")
        battery_soc = float(ev.battery.soc[arrival])
        assert battery_soc == pytest.approx(float(ev.battery.soc[arrival - 1]))
        assert battery_soc != pytest.approx(0.3)
        assert kpi_service(env)._ev_arrival_soc_for_interval(sim, ev, states, arrival) == pytest.approx(battery_soc)
        assert ev_departure_audit.arrival_soc(kpi_service(env), sim, ev.battery, states, arrival) is None
    finally:
        env.close()


def test_arrival_soc_stores_at_most_the_degraded_capacity():
    # #487: the arrival SOC is a fraction of the nominal capacity, so an arrival at 100 % of a degraded
    # battery stored more energy than its degraded capacity.
    env = CityLearnEnv(str(MINUTE_SCHEMA_PATH), central_agent=True, random_seed=0, physics_invariant_checks=True)
    try:
        env.reset()
        charger = env.buildings[0].electric_vehicle_chargers[0]
        ev = charger.connected_electric_vehicle
        battery = ev.battery
        sim = charger.charger_simulation
        # The EV leaves after row 0, is incoming at rows 1-3 and connects at row 4 at 100 % SOC.
        arrival = 4
        sim.electric_vehicle_charger_state[:8] = [1, 2, 2, 2, 1, 1, 1, 1]
        sim.electric_vehicle_id[:8] = ev.name
        sim.electric_vehicle_departure_time[:8] = [1, -1, -1, -1, 4, 3, 2, 1]
        sim.electric_vehicle_session_id[:8] = [""] * 8
        sim.electric_vehicle_estimated_soc_arrival[:8] = [-0.1, -0.1, -0.1, -0.1, 1.0, -0.1, -0.1, -0.1]
        # Degrade the battery on purpose: 10 % of its capacity is lost.
        battery._capacity_history[-1] = 0.9 * float(battery.capacity)

        while env.time_step < arrival:
            env.step(_zero_actions(env))

        degraded = float(battery.degraded_capacity)
        stored = float(battery.soc[arrival]) * float(battery.capacity)
        assert degraded < float(battery.capacity)
        assert stored <= degraded
        assert stored == pytest.approx(degraded, rel=1e-6)
        # The step after the arrival passes the physics invariants, which check the same limit.
        env.step(_zero_actions(env))
    finally:
        env.close()


def test_forced_soc_is_limited_to_the_degraded_capacity():
    env = CityLearnEnv(str(MINUTE_SCHEMA_PATH), central_agent=True, random_seed=0)
    try:
        env.reset()
        battery = env.electric_vehicles[0].battery
        capacity = float(battery.capacity)
        battery._capacity_history[-1] = 0.75 * capacity
        battery.force_set_soc(0.5)
        assert float(battery.soc[battery.time_step]) == pytest.approx(0.5)
        battery.force_set_soc(1.0)
        assert battery.energy_init <= 0.75 * capacity
        assert battery.energy_init == pytest.approx(0.75 * capacity, rel=1e-6)
        with pytest.raises(AttributeError):
            battery.force_set_soc(1.5)
    finally:
        env.close()


def test_connected_ev_without_arrival_soc_uses_initial_soc_on_reset():
    env = CityLearnEnv(str(MINUTE_SCHEMA_PATH), central_agent=True, random_seed=0)
    env.reset()

    ev = env.electric_vehicles[0]
    charger = env.buildings[0].electric_vehicle_chargers[0]

    assert charger.connected_electric_vehicle is ev
    assert charger.charger_simulation.electric_vehicle_required_soc_departure[0] == pytest.approx(0.8)
    assert ev.battery.initial_soc == pytest.approx(0.4)
    assert float(ev.battery.soc[0]) == pytest.approx(ev.battery.initial_soc)


def _soc_simulation(required, arrival, **kwargs):
    n = len(required)
    return ChargerSimulation(
        electric_vehicle_charger_state=[1, 1, 2, 2, 3][:n],
        electric_vehicle_id=["EV"] * n,
        electric_vehicle_departure_time=[1, 1, -1, -1, -1][:n],
        electric_vehicle_required_soc_departure=required,
        electric_vehicle_estimated_arrival_time=[-1, -1, 1, 1, -1][:n],
        electric_vehicle_estimated_soc_arrival=arrival,
        noise_std=0.0,
        **kwargs,
    )


def test_charger_simulation_soc_fields_accept_fraction_and_percent_units():
    fraction = _soc_simulation([0.8, 1.0, np.nan, -0.1, 0.0], [0.4, 0.01, np.nan, -0.1, 1.0000000000000013])
    assert set(fraction._soc_units.values()) == {"fraction"}
    np.testing.assert_allclose(fraction.electric_vehicle_required_soc_departure, [0.8, 1.0, -1.0, -1.0, 0.0], atol=1.0e-6)
    np.testing.assert_allclose(fraction.electric_vehicle_estimated_soc_arrival, [0.4, 0.01, -1.0, -1.0, 1.0], atol=1.0e-6)

    percent = _soc_simulation([80.0, 100.0, np.nan, -0.1, 150.0], [40.0, 1.0, np.nan, -0.1, 0.5])
    assert set(percent._soc_units.values()) == {"percent"}
    np.testing.assert_allclose(percent.electric_vehicle_required_soc_departure, [0.8, 1.0, -1.0, -1.0, 1.0], atol=1.0e-6)
    np.testing.assert_allclose(percent.electric_vehicle_estimated_soc_arrival, [0.4, 0.01, -1.0, -1.0, 0.005], atol=1.0e-6)


def test_soc_unit_is_decided_once_per_column():
    """#368: one value above 1 makes the whole column percent; each column has its own unit."""

    simulation = _soc_simulation([0.8, 0.9], [1.0, 50.0])
    assert simulation._soc_units == {
        "electric_vehicle_required_soc_departure": "fraction",
        "electric_vehicle_estimated_soc_arrival": "percent",
    }
    np.testing.assert_allclose(simulation.electric_vehicle_required_soc_departure, [0.8, 0.9], atol=1.0e-6)
    np.testing.assert_allclose(simulation.electric_vehicle_estimated_soc_arrival, [0.01, 0.5], atol=1.0e-6)


def test_soc_unit_can_be_declared():
    simulation = _soc_simulation([0.8, 1.0], [1.0, 0.5], soc_unit="percent")
    np.testing.assert_allclose(simulation.electric_vehicle_required_soc_departure, [0.008, 0.01], atol=1.0e-6)

    with pytest.raises(ValueError, match="soc_unit"):
        _soc_simulation([0.8], [0.4], soc_unit="percentage")


def test_per_value_soc_unit_of_physics_v1_was_removed():
    # The value-by-value rule of physics version 1 was removed in CityLearn 3.8.1 (#466).
    with pytest.raises(ValueError, match="soc_unit"):
        _soc_simulation([0.8, 80.0], [0.4, 40.0], soc_unit="per_value")


def test_ev_battery_schema_attributes_are_loaded(tmp_path):
    schema = json.loads(MINUTE_SCHEMA_PATH.read_text())
    schema["root_directory"] = str(MINUTE_SCHEMA_PATH.parent.resolve())

    attrs = schema["electric_vehicles_def"]["Electric_Vehicle_1"]["battery"]["attributes"]
    attrs.update(
        {
            "efficiency": 1.0,
            "capacity_loss_coefficient": 0.0,
            "power_efficiency_curve": [[0.0, 1.0], [1.0, 1.0]],
            "capacity_power_curve": [[0.0, 1.0], [1.0, 1.0]],
        }
    )

    schema_path = tmp_path / "schema.json"
    schema_path.write_text(json.dumps(schema))

    env = CityLearnEnv(str(schema_path), central_agent=True, random_seed=0)
    env.reset()

    battery = env.electric_vehicles[0].battery
    assert battery.efficiency == pytest.approx(1.0)
    assert battery.capacity_loss_coefficient == pytest.approx(0.0)
    assert np.allclose(battery.power_efficiency_curve, np.array([[0.0, 1.0], [1.0, 1.0]]).T)
    assert np.allclose(battery.capacity_power_curve, np.array([[0.0, 1.0], [1.0, 1.0]]).T)


def test_connected_ev_soc_carries_forward_to_current_observations():
    env = CityLearnEnv(str(MINUTE_SCHEMA_PATH), central_agent=True, random_seed=0)
    env.reset()

    charger = env.buildings[0].electric_vehicle_chargers[0]
    ev = charger.connected_electric_vehicle
    initial_soc = float(ev.battery.soc[env.time_step])

    env.step(_zero_actions(env))

    assert charger.connected_electric_vehicle is ev
    assert float(ev.battery.soc[env.time_step]) == pytest.approx(initial_soc)

    observations = env.buildings[0].observations(
        include_all=True,
        normalize=False,
        periodic_normalization=False,
        check_limits=True,
    )
    soc_key = f"connected_electric_vehicle_at_charger_{charger.charger_id}_soc"
    assert observations[soc_key] == pytest.approx(initial_soc)


def test_connected_ev_current_soc_reference_does_not_overwrite_runtime_control():
    env = CityLearnEnv(str(MINUTE_SCHEMA_PATH), central_agent=True, random_seed=0)
    env.reset()

    charger = env.buildings[0].electric_vehicle_chargers[0]
    ev = charger.connected_electric_vehicle
    assert ev is not None
    initial_soc = float(ev.battery.soc[env.time_step])
    forced_reference = min(initial_soc + 0.35, 0.95)
    current_soc = np.full(
        len(charger.charger_simulation.electric_vehicle_charger_state),
        -0.1,
        dtype="float32",
    )
    current_soc[1] = forced_reference
    charger.charger_simulation.electric_vehicle_current_soc = current_soc

    env.step(_zero_actions(env))

    assert charger.connected_electric_vehicle is ev
    assert float(ev.battery.soc[env.time_step]) == pytest.approx(initial_soc)
    assert float(ev.battery.soc[env.time_step]) != pytest.approx(forced_reference)
    env.close()


@pytest.mark.parametrize("explicit_session_identity", [False, True])
def test_back_to_back_session_of_same_ev_reinitializes_arrival_soc_once(
    explicit_session_identity: bool,
):
    env = CityLearnEnv(str(MINUTE_SCHEMA_PATH), central_agent=True, random_seed=0)
    env.reset()

    charger = env.buildings[0].electric_vehicle_chargers[0]
    ev = charger.connected_electric_vehicle
    assert ev is not None
    sim = charger.charger_simulation
    sim.electric_vehicle_charger_state[:2] = 1
    sim.electric_vehicle_id[:2] = ev.name
    sim.electric_vehicle_session_id[:2] = (
        ["SESSION_1", "SESSION_2"] if explicit_session_identity else ["", ""]
    )
    sim.electric_vehicle_departure_time[:2] = [1, 4]
    sim.electric_vehicle_current_soc = np.full(
        len(sim.electric_vehicle_charger_state), -0.1, dtype="float32"
    )
    sim.electric_vehicle_current_soc[1] = 0.25

    env.step(_zero_actions(env))

    assert charger.connected_electric_vehicle is ev
    assert float(ev.battery.soc[env.time_step]) == pytest.approx(0.25)
    env.close()


def test_static_battery_soc_carries_forward_to_current_observations(tmp_path):
    schema = json.loads(MINUTE_SCHEMA_PATH.read_text())
    schema["root_directory"] = str(MINUTE_SCHEMA_PATH.parent.resolve())
    schema["buildings"]["Building_1"]["electrical_storage"]["attributes"]["loss_coefficient"] = 0.0

    schema_path = tmp_path / "schema.json"
    schema_path.write_text(json.dumps(schema))

    env = CityLearnEnv(str(schema_path), central_agent=True, random_seed=0)
    env.reset()

    building = env.buildings[0]
    initial_soc = float(building.electrical_storage.soc[env.time_step])

    env.step(_zero_actions(env))

    assert float(building.electrical_storage.soc[env.time_step]) == pytest.approx(initial_soc)
    observations = building.observations(
        include_all=True,
        normalize=False,
        periodic_normalization=False,
        check_limits=True,
    )
    assert observations["electrical_storage_soc"] == pytest.approx(initial_soc)


def test_storage_observation_bounds_are_scaled_to_control_step_energy(tmp_path):
    schema = json.loads(MINUTE_SCHEMA_PATH.read_text())
    schema["root_directory"] = str(MINUTE_SCHEMA_PATH.parent.resolve())
    schema["observations"]["electrical_storage_electricity_consumption"] = {
        "active": True,
        "shared_in_central_agent": False,
    }

    schema_path = tmp_path / "schema.json"
    schema_path.write_text(json.dumps(schema))

    env = CityLearnEnv(str(schema_path), central_agent=True, random_seed=0)
    env.reset()

    building = env.buildings[0]
    low, high = building.estimate_observation_space_limits(
        include_all=True,
        periodic_normalization=False,
    )
    expected_limit = building.electrical_storage.nominal_power * building.seconds_per_time_step / 3600.0
    delta = building.observation_space_limit_delta

    assert low["electrical_storage_electricity_consumption"] == pytest.approx(-expected_limit - delta)
    assert high["electrical_storage_electricity_consumption"] == pytest.approx(expected_limit + delta)


def test_ev_kpi_evaluation_with_evs_and_chargers():
    env = CityLearnEnv(SCHEMA_PATH, central_agent=True, random_seed=0)
    env.reset()

    for _ in range(10):
        env.step(_zero_actions(env))

    df = env.evaluate()

    district_values = df[df["level"] == "district"]["value"]
    assert district_values.notna().any(), "District-level KPI values should contain finite entries when EVs are present."


def test_ev_current_soc_overrides_arrival_estimate_when_present():
    csv_path, transition_index = _find_transition(2)
    charger_id = csv_path.stem

    env = CityLearnEnv(SCHEMA_PATH, central_agent=True, random_seed=0)
    env.reset()

    target_charger = None
    for building in env.buildings:
        for charger in building.electric_vehicle_chargers or []:
            if charger.charger_id == charger_id:
                target_charger = charger
                break
        if target_charger is not None:
            break

    assert target_charger is not None, "Expected charger for transition was not found."
    sim = target_charger.charger_simulation
    forced_soc = 0.42
    current_soc = np.full(len(sim.electric_vehicle_charger_state), -0.1, dtype="float32")
    current_soc[transition_index + 1] = forced_soc
    sim.electric_vehicle_current_soc = current_soc

    for _ in range(transition_index + 1):
        env.step(_zero_actions(env))

    connected_ev = target_charger.connected_electric_vehicle
    assert connected_ev is not None, "Expected EV to be connected at the transition step."
    assert float(connected_ev.battery.soc[env.time_step]) == pytest.approx(forced_soc, abs=1e-6)
    building=next(b for b in env.buildings if target_charger in (b.electric_vehicle_chargers or []))
    key=f'connected_electric_vehicle_at_charger_{target_charger.charger_id}_soc'
    building.observation_metadata[key]=True
    assert building.observations()[key]==pytest.approx(forced_soc,abs=1e-6)
    env.step(_zero_actions(env))
    assert building.observations()[key]==pytest.approx(connected_ev.battery.soc[env.time_step-1],abs=1e-6)
    env.close()


def test_current_soc_initializes_runtime_reconnection_inside_occupied_window():
    csv_path, transition_index = _find_transition(2)
    charger_id = csv_path.stem
    env = CityLearnEnv(SCHEMA_PATH, central_agent=True, random_seed=0)
    env.reset()

    for _ in range(transition_index + 2):
        env.step(_zero_actions(env))

    target_charger = next(
        charger
        for building in env.buildings
        for charger in (building.electric_vehicle_chargers or [])
        if charger.charger_id == charger_id
    )
    sim = target_charger.charger_simulation
    assert sim.electric_vehicle_charger_state[env.time_step - 1] == 1
    assert sim.electric_vehicle_charger_state[env.time_step] == 1

    forced_soc = 0.42
    current_soc = np.full(len(sim.electric_vehicle_charger_state), -0.1, dtype="float32")
    current_soc[env.time_step] = forced_soc
    sim.electric_vehicle_current_soc = current_soc
    target_charger.connected_electric_vehicle = None
    # A newly activated/recommissioned charger has no committed association at
    # the preceding runtime step even if its annual schedule says occupied.
    target_charger.past_connected_evs[env.time_step - 1] = None

    env.associate_chargers_to_electric_vehicles()

    connected_ev = target_charger.connected_electric_vehicle
    assert connected_ev is not None
    assert float(connected_ev.battery.soc[env.time_step]) == pytest.approx(forced_soc, abs=1e-6)
    env.close()


def test_negative_soc_sentinels_remain_missing_values():
    values = ChargerSimulation.normalize_soc_series([-1.0, -0.1, np.nan, 0.0, 1.0, 80.0, 150.0])
    assert values.tolist() == pytest.approx([-1.0, -1.0, -1.0, 0.0, 0.01, 0.8, 1.0])
