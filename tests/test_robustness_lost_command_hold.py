# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Regression tests for #526: hold last received setpoint on lost action commands."""

from __future__ import annotations

import copy
import pickle
from pathlib import Path

import numpy as np
import pytest

from citylearn.citylearn import CityLearnEnv
from private_access import robustness_service, runtime_service
from test_robustness import (
    _clean_schema,
    _copy_schema,
    _event,
    _storage_action,
    _write_events,
    _zero_actions,
)

pytest.importorskip("gymnasium")


def _storage_and_charger_action(env: CityLearnEnv, *, storage: float, charger: float):
    if env.interface == "entity":
        action = _zero_actions(env)
        building_features = env.entity_specs["actions"]["building"]["features"]
        charger_features = env.entity_specs["actions"]["charger"]["features"]
        action["tables"]["building"][0, building_features.index("electrical_storage")] = float(storage)
        action["tables"]["charger"][0, charger_features.index("electric_vehicle_storage")] = float(charger)
        return action

    action = _zero_actions(env)
    names = env.action_names[0]
    action[0][names.index("electrical_storage")] = float(storage)
    action[0][names.index("electric_vehicle_storage_charger_1_1")] = float(charger)
    return action


@pytest.mark.parametrize("interface", ["flat", "entity"])
def test_action_dropout_holds_last_applied_setpoint_and_defaults_to_zero_at_step_zero(
    tmp_path: Path,
    interface: str,
):
    # 1. Fault starting at step 0 with no prior command defaults to 0.0.
    step0_schema = _copy_schema(tmp_path, name=f"dropout_step0_{interface}", interface=interface)
    _write_events(
        step0_schema,
        [
            _event(
                event_id="drop_0",
                module="action",
                target_type="storage",
                target_id="Building_1",
                target_feature="electrical_storage",
                start=0,
                end=1,
                mode="dropout",
            )
        ],
    )
    step0_env = CityLearnEnv(
        _clean_schema(step0_schema),
        central_agent=True,
        episode_time_steps=4,
        random_seed=0,
        physics_invariant_checks=True,
    )
    try:
        step0_env.reset(seed=0)
        for requested in (0.8, 0.5):
            _, _, _, _, info = step0_env.step(_storage_action(step0_env, requested))
            if interface == "entity":
                entry = next(
                    row for row in info["entity_action_execution"]["entries"]
                    if row["action_name"] == "electrical_storage"
                )
                assert entry["requested_value"] == pytest.approx(requested)
                assert entry["post_channel_value"] == pytest.approx(0.0)
        np.testing.assert_allclose(
            step0_env.buildings[0].electrical_storage_electricity_consumption[:2],
            [0.0, 0.0],
            atol=1e-9,
        )
    finally:
        step0_env.close()

    # 2. Fault starting at step 2 holds step 1's applied setpoint (0.6) across [2, 4] and recovers at step 5.
    hold_schema = _copy_schema(tmp_path, name=f"dropout_hold_{interface}", interface=interface)
    _write_events(
        hold_schema,
        [
            _event(
                event_id="drop_2_4",
                module="action",
                target_type="storage",
                target_id="Building_1",
                target_feature="electrical_storage",
                start=2,
                end=4,
                mode="dropout",
            )
        ],
    )
    ref_schema = _copy_schema(tmp_path, name=f"dropout_ref_{interface}", interface=interface, enabled=False)
    _write_events(ref_schema, [_event(start=0, end=0)])

    hold_env = CityLearnEnv(
        _clean_schema(hold_schema),
        central_agent=True,
        episode_time_steps=7,
        random_seed=0,
        physics_invariant_checks=True,
    )
    ref_env = CityLearnEnv(
        _clean_schema(ref_schema),
        central_agent=True,
        episode_time_steps=7,
        random_seed=0,
        physics_invariant_checks=True,
    )
    try:
        hold_env.reset(seed=0)
        ref_env.reset(seed=0)

        # Non-fault step 0 must not deepcopy parsed_actions (preserves fast path in runtime.py).
        parsed0 = runtime_service(hold_env).parse_actions(_storage_action(hold_env, 0.2))
        assert robustness_service(hold_env).apply_actions(parsed0) is parsed0

        requested_seq = [0.2, 0.6, -0.8, 0.0, -0.5, -0.3]
        expected_applied_seq = [0.2, 0.6, 0.6, 0.6, 0.6, -0.3]

        for step_idx, (requested, expected_applied) in enumerate(zip(requested_seq, expected_applied_seq)):
            _, _, _, _, info = hold_env.step(_storage_action(hold_env, requested))
            ref_env.step(_storage_action(ref_env, expected_applied))
            if interface == "entity":
                entry = next(
                    row for row in info["entity_action_execution"]["entries"]
                    if row["action_name"] == "electrical_storage"
                )
                assert entry["requested_value"] == pytest.approx(requested)
                assert entry["post_channel_value"] == pytest.approx(expected_applied)
                if 2 <= step_idx <= 4:
                    assert "actuator_channel_modified" in entry["limitation_reasons"]

        np.testing.assert_allclose(
            hold_env.buildings[0].electrical_storage_electricity_consumption[:6],
            ref_env.buildings[0].electrical_storage_electricity_consumption[:6],
            atol=1e-9,
        )
        # Ensure steps 2..4 actually charged (positive consumption), not zeroed out.
        assert np.all(np.asarray(hold_env.buildings[0].electrical_storage_electricity_consumption[2:4]) > 0.0)
    finally:
        hold_env.close()
        ref_env.close()


@pytest.mark.parametrize("interface", ["flat", "entity"])
def test_action_stuck_latches_pre_fault_setpoint_not_start_step_command(
    tmp_path: Path,
    interface: str,
):
    # 1. Action stuck at start=0 with no prior command latches 0.0, ignoring step 0's requested 0.7.
    step0_schema = _copy_schema(tmp_path, name=f"stuck_step0_{interface}", interface=interface)
    _write_events(
        step0_schema,
        [
            _event(
                event_id="stuck_0",
                module="action",
                target_type="storage",
                target_id="Building_1",
                target_feature="electrical_storage",
                start=0,
                end=1,
                mode="stuck",
            )
        ],
    )
    step0_env = CityLearnEnv(
        _clean_schema(step0_schema),
        central_agent=True,
        episode_time_steps=4,
        random_seed=0,
        physics_invariant_checks=True,
    )
    try:
        step0_env.reset(seed=0)
        step0_env.step(_storage_action(step0_env, 0.7))
        step0_env.step(_storage_action(step0_env, 0.9))
        np.testing.assert_allclose(
            step0_env.buildings[0].electrical_storage_electricity_consumption[:2],
            [0.0, 0.0],
            atol=1e-9,
        )
    finally:
        step0_env.close()

    # 2. Action stuck at start=1..2 latches step 0's applied 0.6, ignoring -0.9 at start_time_step=1.
    stuck_schema = _copy_schema(tmp_path, name=f"stuck_prefault_{interface}", interface=interface)
    _write_events(
        stuck_schema,
        [
            _event(
                event_id="stuck_1_2",
                module="action",
                target_type="storage",
                target_id="Building_1",
                target_feature="electrical_storage",
                start=1,
                end=2,
                mode="stuck",
            )
        ],
    )
    ref_schema = _copy_schema(tmp_path, name=f"stuck_ref_{interface}", interface=interface, enabled=False)
    _write_events(ref_schema, [_event(start=0, end=0)])

    stuck_env = CityLearnEnv(
        _clean_schema(stuck_schema),
        central_agent=True,
        episode_time_steps=5,
        random_seed=0,
        physics_invariant_checks=True,
    )
    ref_env = CityLearnEnv(
        _clean_schema(ref_schema),
        central_agent=True,
        episode_time_steps=5,
        random_seed=0,
        physics_invariant_checks=True,
    )
    try:
        stuck_env.reset(seed=0)
        ref_env.reset(seed=0)

        requested_seq = [0.6, -0.9, 0.0, -0.2]
        expected_applied_seq = [0.6, 0.6, 0.6, -0.2]
        for step_idx, (requested, expected_applied) in enumerate(zip(requested_seq, expected_applied_seq)):
            obs, _, _, _, info = stuck_env.step(_storage_action(stuck_env, requested))
            ref_env.step(_storage_action(ref_env, expected_applied))
            if interface == "entity":
                entry = next(
                    row for row in info["entity_action_execution"]["entries"]
                    if row["action_name"] == "electrical_storage"
                )
                assert entry["requested_value"] == pytest.approx(requested)
                assert entry["post_channel_value"] == pytest.approx(expected_applied)
                # After step 0, env.time_step is 1 (start of stuck window): last_fresh must be 0, age_steps == 1.
                if step_idx == 0:
                    record = obs["meta"]["runtime_status"]["actuator_channels"][0]
                    assert record["fault_mode"] == "stuck"
                    assert record["last_fresh_time_step"] == 0
                    assert record["age_steps"] == 1
                elif step_idx == 1:
                    record = obs["meta"]["runtime_status"]["actuator_channels"][0]
                    assert record["fault_mode"] == "stuck"
                    assert record["last_fresh_time_step"] == 0
                    assert record["age_steps"] == 2

        np.testing.assert_allclose(
            stuck_env.buildings[0].electrical_storage_electricity_consumption[:4],
            ref_env.buildings[0].electrical_storage_electricity_consumption[:4],
            atol=1e-9,
        )
        assert stuck_env.buildings[0].electrical_storage_electricity_consumption[1] > 0.0
        assert stuck_env.buildings[0].electrical_storage_electricity_consumption[2] > 0.0
    finally:
        stuck_env.close()
        ref_env.close()


@pytest.mark.parametrize("interface", ["flat", "entity"])
@pytest.mark.parametrize("mode", ["dropout", "stuck"])
def test_lost_command_retains_ev_charger_load_against_shared_electrical_limit(
    tmp_path: Path,
    interface: str,
    mode: str,
):
    limit_kw = 8.0

    def _build(name: str, *, with_fault: bool):
        schema = _copy_schema(tmp_path, name=name, interface=interface, enabled=with_fault)
        schema["buildings"]["Building_1"]["electrical_service"] = {
            "mode": "single_phase",
            "limits": {"total": {"import_kw": limit_kw, "export_kw": 50.0}},
        }
        # Give battery enough capacity so charging at 5 kW over 3 15-min steps (3.75 kWh) stays below 100% SOC.
        schema["buildings"]["Building_1"]["electrical_storage"]["attributes"].update(
            capacity=20.0,
            nominal_power=5.0,
            initial_soc=0.2,
        )
        events = [
            _event(
                event_id=f"charger_{mode}",
                module="action",
                target_type="charger",
                target_id="Building_1/charger_1_1",
                target_feature="electric_vehicle_storage",
                start=1,
                end=2,
                mode=mode,
            )
        ]
        _write_events(schema, events)
        return CityLearnEnv(
            _clean_schema(schema),
            central_agent=True,
            episode_time_steps=5,
            random_seed=0,
            physics_invariant_checks=True,
        )

    faulted = _build(f"ev_limit_fault_{interface}_{mode}", with_fault=True)
    no_fault = _build(f"ev_limit_clean_{interface}_{mode}", with_fault=False)
    try:
        faulted.reset(seed=0)
        no_fault.reset(seed=0)

        # Step 0 (pre-fault): charger at full power (~7.2 kW), battery idle.
        # Steps 1-2 (fault window): agent commands charger OFF (0.0) and battery FULL charge (1.0 = 5 kW).
        # Step 3 (post-fault): charger OFF (0.0), battery 0.5.
        schedule = [
            (0.0, 1.0),
            (1.0, 0.0),
            (1.0, 0.0),
            (0.5, 0.0),
        ]
        for storage_cmd, charger_cmd in schedule:
            faulted.step(_storage_and_charger_action(faulted, storage=storage_cmd, charger=charger_cmd))
            no_fault.step(_storage_and_charger_action(no_fault, storage=storage_cmd, charger=charger_cmd))

        b_fault = faulted.buildings[0]
        b_clean = no_fault.buildings[0]
        charger_fault = b_fault.electric_vehicle_chargers[0]
        charger_clean = b_clean.electric_vehicle_chargers[0]

        # During the fault window (steps 1 and 2), the charger keeps drawing power instead of dropping to 0.
        assert np.all(np.asarray(charger_fault.electricity_consumption[1:3]) > 0.5)
        np.testing.assert_allclose(charger_clean.electricity_consumption[1:3], [0.0, 0.0], atol=1e-9)

        # Because the stuck/dropped charger still occupies the shared 8 kW site limit, the battery is throttled
        # strictly below what it charges when the charger actually turned off.
        batt_fault = np.asarray(b_fault.electrical_storage_electricity_consumption[1:3], dtype=float)
        batt_clean = np.asarray(b_clean.electrical_storage_electricity_consumption[1:3], dtype=float)
        assert np.all(batt_fault < batt_clean - 0.1)

        # Shared electrical limit is respected (convert 15-min kWh to kW via * 4.0).
        step_hours = faulted.seconds_per_time_step / 3600.0
        net_power_kw = np.asarray(b_fault.net_electricity_consumption[:4], dtype=float) / step_hours
        assert np.all(net_power_kw <= limit_kw + 1e-5)

        # Once communication recovers at step 3, charger turns off and battery charges normally.
        assert charger_fault.electricity_consumption[3] == pytest.approx(0.0, abs=1e-9)
        assert b_fault.electrical_storage_electricity_consumption[3] == pytest.approx(
            b_clean.electrical_storage_electricity_consumption[3], abs=1e-6
        )
    finally:
        faulted.close()
        no_fault.close()


def test_sequential_bias_hold_asset_override_delay_and_idempotence(tmp_path: Path):
    # 1. bias(+0.3) at step 0 -> dropout at step 1 -> stuck at step 2 holds 0.5 throughout.
    seq_schema = _copy_schema(tmp_path, name="seq_bias_drop_stuck", interface="flat")
    _write_events(
        seq_schema,
        [
            _event(
                event_id="b0",
                module="action",
                target_type="storage",
                target_id="Building_1",
                target_feature="electrical_storage",
                start=0,
                end=0,
                mode="bias",
                value=0.3,
            ),
            _event(
                event_id="d1",
                module="action",
                target_type="storage",
                target_id="Building_1",
                target_feature="electrical_storage",
                start=1,
                end=1,
                mode="dropout",
            ),
            _event(
                event_id="s2",
                module="action",
                target_type="storage",
                target_id="Building_1",
                target_feature="electrical_storage",
                start=2,
                end=2,
                mode="stuck",
            ),
        ],
    )
    seq_env = CityLearnEnv(_clean_schema(seq_schema), central_agent=True, episode_time_steps=5, random_seed=0)
    try:
        seq_env.reset(seed=0)
        rob = robustness_service(seq_env)
        # Step 0: 0.2 + 0.3 = 0.5 (calling apply_actions twice at same step stays idempotent).
        assert rob.apply_actions([{"electrical_storage_action": 0.2}])[0]["electrical_storage_action"] == pytest.approx(0.5)
        assert rob.apply_actions([{"electrical_storage_action": 0.2}])[0]["electrical_storage_action"] == pytest.approx(0.5)
        seq_env.step(_storage_action(seq_env, 0.2))

        # Step 1 (dropout): ignores -0.7, holds 0.5 (idempotent on repeated call at same step).
        assert rob.apply_actions([{"electrical_storage_action": -0.7}])[0]["electrical_storage_action"] == pytest.approx(0.5)
        assert rob.apply_actions([{"electrical_storage_action": 0.9}])[0]["electrical_storage_action"] == pytest.approx(0.5)
        seq_env.step(_storage_action(seq_env, -0.7))

        # Step 2 (stuck): ignores 0.1, latches 0.5.
        assert rob.apply_actions([{"electrical_storage_action": 0.1}])[0]["electrical_storage_action"] == pytest.approx(0.5)
        seq_env.step(_storage_action(seq_env, 0.1))
    finally:
        seq_env.close()

    # 2. Asset unavailable at step 1 overrides dropout to 0.0, and continuing dropout at step 2 stays at 0.0.
    asset_schema = _copy_schema(tmp_path, name="asset_then_dropout", interface="entity")
    _write_events(
        asset_schema,
        [
            _event(
                event_id="drop_1_2",
                module="action",
                target_type="storage",
                target_id="Building_1",
                target_feature="electrical_storage",
                start=1,
                end=2,
                mode="dropout",
            ),
            _event(
                event_id="asset_1",
                module="asset",
                target_type="storage",
                target_id="Building_1",
                target_feature="control",
                start=1,
                end=1,
                mode="unavailable",
            ),
        ],
    )
    asset_env = CityLearnEnv(
        _clean_schema(asset_schema),
        central_agent=True,
        episode_time_steps=5,
        random_seed=0,
        physics_invariant_checks=True,
    )
    try:
        asset_env.reset(seed=0)
        asset_env.step(_storage_action(asset_env, 0.6))
        _, _, _, _, info1 = asset_env.step(_storage_action(asset_env, 0.8))
        _, _, _, _, info2 = asset_env.step(_storage_action(asset_env, 0.8))
        for info in (info1, info2):
            entry = next(
                row for row in info["entity_action_execution"]["entries"]
                if row["action_name"] == "electrical_storage"
            )
            assert entry["post_channel_value"] == pytest.approx(0.0)
        np.testing.assert_allclose(
            asset_env.buildings[0].electrical_storage_electricity_consumption[1:3],
            [0.0, 0.0],
            atol=1e-9,
        )
    finally:
        asset_env.close()

    # 3. Delay still replays delayed requested commands from _action_history even when dropout is configured.
    delay_schema = _copy_schema(tmp_path, name="delay_and_dropout", interface="flat")
    _write_events(
        delay_schema,
        [
            _event(
                event_id="delay_1_2",
                module="action",
                target_type="storage",
                target_id="Building_1",
                target_feature="electrical_storage",
                start=1,
                end=2,
                mode="delay",
                delay_steps=1,
            ),
            _event(
                event_id="drop_3",
                module="action",
                target_type="storage",
                target_id="Building_1",
                target_feature="electrical_storage",
                start=3,
                end=3,
                mode="dropout",
            ),
        ],
    )
    delay_env = CityLearnEnv(_clean_schema(delay_schema), central_agent=True, episode_time_steps=5, random_seed=0)
    try:
        delay_env.reset(seed=0)
        rob = robustness_service(delay_env)
        # Step 0: requested 0.2 -> applied 0.2
        assert rob.apply_actions([{"electrical_storage_action": 0.2}])[0]["electrical_storage_action"] == pytest.approx(0.2)
        delay_env.step(_storage_action(delay_env, 0.2))
        # Step 1 (delay=1): requested 0.7 -> applies step 0's requested 0.2
        assert rob.apply_actions([{"electrical_storage_action": 0.7}])[0]["electrical_storage_action"] == pytest.approx(0.2)
        delay_env.step(_storage_action(delay_env, 0.7))
        # Step 2 (delay=1): requested -0.4 -> applies step 1's requested 0.7 (not step 1's applied 0.2)
        assert rob.apply_actions([{"electrical_storage_action": -0.4}])[0]["electrical_storage_action"] == pytest.approx(0.7)
        delay_env.step(_storage_action(delay_env, -0.4))
        # Step 3 (dropout): holds step 2's applied 0.7
        assert rob.apply_actions([{"electrical_storage_action": 0.0}])[0]["electrical_storage_action"] == pytest.approx(0.7)
    finally:
        delay_env.close()


@pytest.mark.parametrize("copy_mode", ["deepcopy", "pickle"])
@pytest.mark.parametrize("fault_mode", ["dropout", "stuck"])
def test_deepcopy_and_pickle_mid_episode_preserve_last_applied_action_and_reset_clears_it(
    tmp_path: Path,
    copy_mode: str,
    fault_mode: str,
):
    schema = _copy_schema(tmp_path, name=f"copy_{copy_mode}_{fault_mode}", interface="entity")
    _write_events(
        schema,
        [
            _event(
                event_id=f"ev_{fault_mode}",
                module="action",
                target_type="storage",
                target_id="Building_1",
                target_feature="electrical_storage",
                start=1,
                end=3,
                mode=fault_mode,
            )
        ],
    )
    env = CityLearnEnv(
        _clean_schema(schema),
        central_agent=True,
        episode_time_steps=6,
        random_seed=0,
        physics_invariant_checks=True,
    )
    clone_before_fault = None
    clone_mid_fault = None
    try:
        schedule = [0.6, -0.8, 0.0, -0.5, -0.2]
        env.reset(seed=0)

        # Step 0 (pre-fault): applies 0.6.
        env.step(_storage_action(env, schedule[0]))
        # Clone right BEFORE the fault starts (tests _applied_action_history copy).
        clone_before_fault = (
            copy.deepcopy(env) if copy_mode == "deepcopy" else pickle.loads(pickle.dumps(env))
        )

        # Step 1 (fault starts): latches/holds 0.6.
        env.step(_storage_action(env, schedule[1]))
        # Clone MID-FAULT (tests _stuck_values and _applied_action_history copy).
        clone_mid_fault = (
            copy.deepcopy(env) if copy_mode == "deepcopy" else pickle.loads(pickle.dumps(env))
        )

        for value in schedule[2:]:
            env.step(_storage_action(env, value))
        for value in schedule[1:]:
            clone_before_fault.step(_storage_action(clone_before_fault, value))
        for value in schedule[2:]:
            clone_mid_fault.step(_storage_action(clone_mid_fault, value))

        expected_batt = np.asarray(env.buildings[0].electrical_storage_electricity_consumption[:5], dtype=float)
        expected_net = np.asarray(env.net_electricity_consumption[:5], dtype=float)
        expected_kpis = env.evaluate_v2(include_business_as_usual=False)
        assert expected_batt[1] > 0.0 and expected_batt[2] > 0.0

        for clone in (clone_before_fault, clone_mid_fault):
            np.testing.assert_allclose(
                np.asarray(clone.buildings[0].electrical_storage_electricity_consumption[:5], dtype=float),
                expected_batt,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                np.asarray(clone.net_electricity_consumption[:5], dtype=float),
                expected_net,
                atol=1e-12,
            )
            actual_kpis = clone.evaluate_v2(include_business_as_usual=False)
            merged = expected_kpis.merge(
                actual_kpis, on=["level", "name", "cost_function"], suffixes=("_exp", "_act"), how="outer"
            )
            assert len(merged) == len(expected_kpis) == len(actual_kpis)
            np.testing.assert_allclose(
                merged["value_exp"].astype(float),
                merged["value_act"].astype(float),
                rtol=1e-9,
                atol=1e-9,
                equal_nan=True,
            )

        # Reset must clear episode-local applied action history so episode 2 starts clean.
        env.reset(seed=0)
        assert robustness_service(env)._applied_action_history == {}
        assert robustness_service(env)._stuck_values == {}
    finally:
        env.close()
        if clone_before_fault is not None:
            clone_before_fault.close()
        if clone_mid_fault is not None:
            clone_mid_fault.close()


def test_dropout_with_downstream_bias_does_not_compound_and_supports_wildcard_target(tmp_path: Path):
    schema = _copy_schema(tmp_path, name="dropout_plus_bias_wildcard", interface="entity")
    _write_events(
        schema,
        [
            _event(
                event_id="drop_1_3",
                module="action",
                target_type="storage",
                target_id="*",
                target_feature="electrical_storage",
                start=1,
                end=3,
                mode="dropout",
            ),
            _event(
                event_id="bias_1_3",
                module="action",
                target_type="storage",
                target_id="*",
                target_feature="electrical_storage",
                start=1,
                end=3,
                mode="bias",
                value=0.2,
            ),
        ],
    )
    env = CityLearnEnv(
        _clean_schema(schema),
        central_agent=True,
        episode_time_steps=6,
        random_seed=0,
        physics_invariant_checks=True,
    )
    try:
        env.reset(seed=0)
        # Step 0 (pre-fault): apply 0.1.
        env.step(_storage_action(env, 0.1))

        # Steps 1..3: dropout holds 0.1 and downstream bias adds +0.2 -> 0.3 on every step (never 0.3, 0.5, 0.7).
        for requested in (-0.8, 0.0, 0.9):
            _, _, _, _, info = env.step(_storage_action(env, requested))
            entry = next(
                row for row in info["entity_action_execution"]["entries"]
                if row["action_name"] == "electrical_storage"
            )
            assert entry["requested_value"] == pytest.approx(requested)
            assert entry["post_channel_value"] == pytest.approx(0.3)

        # Step 4 (faults ended): normal command applies cleanly.
        _, _, _, _, info4 = env.step(_storage_action(env, -0.25))
        entry4 = next(
            row for row in info4["entity_action_execution"]["entries"]
            if row["action_name"] == "electrical_storage"
        )
        assert entry4["post_channel_value"] == pytest.approx(-0.25)
    finally:
        env.close()
