"""Add a new building to the district in the middle of an episode."""

import copy
import json
from pathlib import Path

import numpy as np

from citylearn.citylearn import CityLearnEnv

DATASET_DIR = (
    Path(__file__).resolve().parents[1]
    / "data/datasets/citylearn_three_phase_dynamic_topology_demo"
)


def load_schema():
    """Use the demo topology schema with one early add_member event and a short episode."""
    schema = copy.deepcopy(json.loads((DATASET_DIR / "schema.json").read_text(encoding="utf-8")))
    schema["root_directory"] = str(DATASET_DIR)
    schema["simulation_end_time_step"] = 23
    schema["episode_time_steps"] = 24
    schema["topology_events"] = [
        {
            "id": "evt_add_member_18",
            "time_step": 12,
            "operation": "add_member",
            "target_member_id": "Building_18",
        }
    ]
    return schema


def zero_actions(env):
    """Build an action payload with zero-valued rows for every action table."""
    return {
        "tables": {
            name: np.zeros(space.shape, dtype="float32")
            for name, space in env.action_space["tables"].items()
        }
    }


def show_tables(env, observations, label):
    """Print the shape and member IDs of the entity tables in an observation."""
    building_ids = env.entity_specs["tables"]["building"]["ids"]
    shapes = {name: list(table.shape) for name, table in observations["tables"].items()}
    print(f"{label} (t={env.time_step}): tables={shapes}")
    print(f"  buildings ({len(building_ids)}): {', '.join(building_ids)}")


def run():
    env = CityLearnEnv(load_schema(), interface="entity", topology_mode="dynamic", random_seed=0)
    try:
        observations, _ = env.reset(seed=0)
        show_tables(env, observations, "Reset")
        while env.time_step < 11:
            observations, *_ = env.step(zero_actions(env))
        show_tables(env, observations, "Before event")
        observations, *_ = env.step(zero_actions(env))
        show_tables(env, observations, "After event")
        print("topology_version:", observations["meta"]["topology_version"])
    finally:
        env.close()


if __name__ == "__main__":
    run()
