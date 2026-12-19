# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Regression tests for UNAVAILABLE_SENTINEL (-1.0) preservation under observation robustness."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from citylearn.agents.baseline import BusinessAsUsualAgent
from citylearn.citylearn import CityLearnEnv
from citylearn.internal.robustness import CityLearnRobustnessService, RobustnessEvent
from test_robustness import (
    _clean_schema,
    _copy_schema,
    _event,
    _flat_value,
    _write_events,
    _zero_actions,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
REC_30_ROBUSTNESS_SCHEMA = (
    REPO_ROOT / "data" / "datasets" / "pt_rec_30" / "evaluation" / "rec_30_robustness.json"
)


def test_rec_30_robustness_preserves_disconnected_ev_sentinel_while_perturbing_connected():
    """Bundled rec_30_robustness keeps disconnected EV soc == -1.0 while perturbing/clipping connected EVs."""

    env = CityLearnEnv(
        str(REC_30_ROBUSTNESS_SCHEMA),
        interface="entity",
        central_agent=True,
        simulation_start_time_step=515,
        simulation_end_time_step=538,
        episode_time_steps=24,
        random_episode_split=False,
        rolling_episode_split=False,
        render_mode="none",
        export_kpis_on_episode_end=False,
        random_seed=0,
    )
    try:
        agent = BusinessAsUsualAgent(env)
        obs, _ = env.reset(seed=0)
        ev_ids = env.entity_specs["tables"]["ev"]["ids"]
        ev_feats = env.entity_specs["tables"]["ev"]["features"]
        soc_col = ev_feats.index("soc")
        ev_by_id = {ev.name: ev for ev in env.electric_vehicles}

        disconnected_checked = 0
        connected_checked = 0
        connected_perturbed = 0

        for step in range(24):
            assert env.observation_space.contains(obs)
            ev_table = np.asarray(obs["tables"]["ev"], dtype=float)
            live_connected = {
                c.connected_electric_vehicle.name
                for b in env.buildings
                for c in (b.electric_vehicle_chargers or [])
                if c.connected_electric_vehicle is not None
            }
            endogenous_t = max(env.time_step - 1, 0)

            for row_i, ev_id in enumerate(ev_ids):
                observed_soc = float(ev_table[row_i, soc_col])
                if ev_id not in live_connected:
                    disconnected_checked += 1
                    assert observed_soc == pytest.approx(-1.0, abs=1e-6), (
                        f"t={step} disconnected EV {ev_id} sentinel corrupted to {observed_soc}"
                    )
                else:
                    connected_checked += 1
                    assert 0.0 <= observed_soc <= 1.0, (
                        f"t={step} connected EV {ev_id} soc out of [0, 1]: {observed_soc}"
                    )
                    ev_obj = ev_by_id[ev_id]
                    raw_soc = float(ev_obj.battery.soc[ev_obj.observation_soc_index(endogenous_t)])
                    if not np.isclose(observed_soc, raw_soc, atol=1e-6):
                        connected_perturbed += 1

            if step < 23:
                obs, _, te, tr, _ = env.step(agent.predict(obs, deterministic=True))
                if bool(np.all(te)) or bool(np.all(tr)):
                    break

        assert disconnected_checked > 0
        assert connected_checked > 0
        assert connected_perturbed > 0
    finally:
        env.close()


def test_flat_disconnected_ev_soc_preserves_sentinel_under_noise_bias_and_clip(tmp_path: Path):
    """Flat connected_electric_vehicle_at_charger_*_soc keeps -1.0 when disconnected and perturbs when connected."""

    schema = _copy_schema(tmp_path, name="flat_ev_sentinel", interface="flat")
    feature = "connected_electric_vehicle_at_charger_charger_1_1_soc"
    _write_events(
        schema,
        [
            _event(
                event_id="flat_soc_noise",
                target_type="building",
                target_id="Building_1",
                target_feature=feature,
                start=0,
                end=7,
                mode="noise",
                std=0.05,
            ),
            _event(
                event_id="flat_soc_bias",
                target_type="building",
                target_id="Building_1",
                target_feature=feature,
                start=0,
                end=7,
                mode="bias",
                value=0.1,
            ),
            _event(
                event_id="flat_soc_clip",
                target_type="building",
                target_id="Building_1",
                target_feature=feature,
                start=0,
                end=7,
                mode="clip",
                min_value=0.0,
                max_value=1.0,
            ),
        ],
    )
    clean_schema = _copy_schema(tmp_path, name="flat_ev_clean", interface="flat", enabled=False)

    rob_env = CityLearnEnv(_clean_schema(schema), central_agent=True, episode_time_steps=8, random_seed=0)
    clean_env = CityLearnEnv(_clean_schema(clean_schema), central_agent=True, episode_time_steps=8, random_seed=0)
    try:
        rob_obs, _ = rob_env.reset(seed=0)
        clean_obs, _ = clean_env.reset(seed=0)

        connected_steps = 0
        disconnected_steps = 0
        for step in range(8):
            raw_soc = _flat_value(clean_env, clean_obs, feature)
            rob_soc = _flat_value(rob_env, rob_obs, feature)
            if np.isclose(raw_soc, -1.0, atol=1e-6):
                disconnected_steps += 1
                assert rob_soc == pytest.approx(-1.0, abs=1e-6), (
                    f"Flat disconnected EV soc sentinel clobbered at step {step}: {rob_soc}"
                )
            else:
                connected_steps += 1
                assert 0.0 <= rob_soc <= 1.0
                assert rob_soc != pytest.approx(raw_soc, abs=1e-6)

            if step < 7:
                rob_obs, *_ = rob_env.step(_zero_actions(rob_env))
                clean_obs, *_ = clean_env.step(_zero_actions(clean_env))

        assert connected_steps > 0
        assert disconnected_steps > 0
    finally:
        rob_env.close()
        clean_env.close()


@pytest.mark.parametrize("module,mode,target_feature", [
    ("observation", "missing", "soc"),
    ("asset", "unavailable", "telemetry"),
])
def test_missing_and_asset_unavailable_still_override_ev_sentinel_to_replacement_value(
    tmp_path: Path, module: str, mode: str, target_feature: str
):
    """Explicit observation missing and asset unavailable still override disconnected EV -1.0 to -9999.0."""

    schema = _copy_schema(tmp_path, name=f"ev_{module}_{mode}", interface="entity")
    _write_events(
        schema,
        [
            _event(
                event_id=f"ev_{mode}",
                module=module,
                target_type="ev",
                target_id="*",
                target_feature=target_feature,
                start=4,
                end=5,
                mode=mode,
                replacement_value=-9999.0,
            )
        ],
    )
    env = CityLearnEnv(_clean_schema(schema), central_agent=True, episode_time_steps=8, random_seed=0)
    try:
        obs, _ = env.reset(seed=0)
        soc_col = env.entity_specs["tables"]["ev"]["features"].index("soc")
        for step in range(6):
            val = float(obs["tables"]["ev"][0, soc_col])
            if step in (4, 5):
                # Step 4-5 in minute_ev_demo has charger state == 3 (disconnected EV).
                assert val == pytest.approx(-9999.0, abs=1e-6)
            if step < 5:
                obs, *_ = env.step(_zero_actions(env))
    finally:
        env.close()


def test_sentinel_bearing_features_cover_charger_deferrable_and_dr_baseline():
    """Unit check that charger, deferrable, flat EV, and DR baseline sentinels preserve -1.0 under noise/bias/clip."""

    service = object.__new__(CityLearnRobustnessService)
    service.random_seed = 0
    service.env = None
    service.missing_replacement_value = -9999.0
    service._stuck_values = {}

    sentinel_cases = [
        ("ev", "soc"),
        ("charger", "connected_ev_soc"),
        ("charger", "hours_until_departure"),
        ("charger", "time_until_departure_ratio"),
        ("charger", "incoming_ev_estimated_soc_arrival"),
        ("charger", "time_since_last_nonzero_action_hours"),
        ("storage", "time_since_last_nonzero_action_hours"),
        ("deferrable_appliance", "hours_until_earliest_start"),
        ("deferrable_appliance", "hours_until_deadline"),
        ("deferrable_appliance", "slack_steps"),
        ("deferrable_appliance", "urgency_ratio"),
        ("building", "connected_electric_vehicle_at_charger_c1_soc"),
        ("building", "incoming_electric_vehicle_at_charger_c1_estimated_soc_arrival"),
        ("building", "deferrable_appliance_washer_slack_steps"),
    ]
    for target_type, feature in sentinel_cases:
        for mode, extra in (
            ("noise", {"std": 0.5}),
            ("bias", {"value": 0.25}),
            ("clip", {"min_value": 0.0, "max_value": 1.0}),
        ):
            event = RobustnessEvent(
                event_id=f"e_{target_type}_{feature}_{mode}",
                module="observation",
                target_type=target_type,
                target_id="*",
                target_feature=feature,
                start_time_step=0,
                end_time_step=10,
                mode=mode,
                event_domain="VALUE_QUALITY",
                value=extra.get("value"),
                std=extra.get("std"),
                min_value=extra.get("min_value"),
                max_value=extra.get("max_value"),
                replacement_value=None,
                delay_steps=1,
                order=0,
            )
            out = service._apply_observation_value(
                event,
                -1.0,
                f"{target_type}:*:{feature}",
                0,
                target_type=target_type,
                feature=feature,
            )
            assert out == pytest.approx(-1.0, abs=1e-6), (
                f"{target_type}.{feature} under {mode} clobbered -1.0 to {out}"
            )

    # Non-sentinel feature with value -1.0 (e.g. net power or temperature) MUST still be perturbed/clipped.
    temp_clip = RobustnessEvent(
        event_id="temp_clip",
        module="observation",
        target_type="building",
        target_id="*",
        target_feature="outdoor_dry_bulb_temperature",
        start_time_step=0,
        end_time_step=10,
        mode="clip",
        event_domain="VALUE_QUALITY",
        value=None,
        std=None,
        min_value=0.0,
        max_value=50.0,
        replacement_value=None,
        delay_steps=1,
        order=0,
    )
    assert service._apply_observation_value(
        temp_clip,
        -1.0,
        "building:*:outdoor_dry_bulb_temperature",
        0,
        target_type="building",
        feature="outdoor_dry_bulb_temperature",
    ) == pytest.approx(0.0)

    # Chained bias pushing a valid connected EV SOC (pre_original=0.5) to -1.0 must still be clipped to 0.0.
    ev_clip = RobustnessEvent(
        event_id="ev_clip_chained",
        module="observation",
        target_type="ev",
        target_id="*",
        target_feature="soc",
        start_time_step=0,
        end_time_step=10,
        mode="clip",
        event_domain="VALUE_QUALITY",
        value=None,
        std=None,
        min_value=0.0,
        max_value=1.0,
        replacement_value=None,
        delay_steps=1,
        order=1,
    )
    assert service._apply_observation_value(
        ev_clip,
        -1.0,
        "ev:EV1:soc",
        0,
        target_type="ev",
        feature="soc",
        pre_original=0.5,
    ) == pytest.approx(0.0)


def test_stuck_mode_still_latches_ev_soc_cleanly(tmp_path: Path):
    """Stuck observation mode still latches the initial EV SOC value across connected and disconnected steps."""

    schema = _copy_schema(tmp_path, name="ev_stuck", interface="entity")
    _write_events(
        schema,
        [
            _event(
                event_id="ev_soc_stuck",
                module="observation",
                target_type="ev",
                target_id="*",
                target_feature="soc",
                start=3,
                end=5,
                mode="stuck",
            )
        ],
    )
    env = CityLearnEnv(_clean_schema(schema), central_agent=True, episode_time_steps=8, random_seed=0)
    try:
        obs, _ = env.reset(seed=0)
        soc_col = env.entity_specs["tables"]["ev"]["features"].index("soc")
        latched = None
        for step in range(7):
            val = float(obs["tables"]["ev"][0, soc_col])
            if step == 3:
                # Step 3 is connected -> latches a valid [0, 1] SOC.
                assert 0.0 <= val <= 1.0
                latched = val
            elif step in (4, 5):
                # Steps 4-5 are disconnected, yet stuck holds the latched value from step 3.
                assert val == pytest.approx(latched, abs=1e-6)
            elif step == 6:
                # Step 6 recovers to the disconnected sentinel -1.0.
                assert val == pytest.approx(-1.0, abs=1e-6)
            if step < 6:
                obs, *_ = env.step(_zero_actions(env))
    finally:
        env.close()
