"""Add a building to a community partway through an episode.

Load the public dynamic-topology dataset by name, keep its original member
addition event, and print the observation tables before and after the event.
"""

import numpy as np
from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet


def load_schema():
    """Load the demo dataset with a simulation window around its original event."""
    schema = DataSet().get_schema("citylearn_three_phase_dynamic_topology_demo")
    schema["simulation_start_time_step"] = 988
    schema["simulation_end_time_step"] = 1011
    return schema


def zero_actions(env):
    """Build an action for every table using the current entity action space."""
    return {
        "tables": {
            name: np.zeros(space.shape, dtype="float32")
            for name, space in env.action_space["tables"].items()
        }
    }


def show_tables(env, observations, label):
    """Print the observation table shapes and the active members at this step."""
    tables = observations["tables"]
    shapes = {name: list(table.shape) for name, table in tables.items()}
    building_ids = env.entity_specs["tables"]["building"]["ids"]
    print(f"{label} (t={env.time_step}): tables={shapes}")
    print(f"  buildings ({len(building_ids)}): {', '.join(building_ids)}")


def run():
    """Run 12 zero-action steps so that the dataset's add_member event fires."""
    env = CityLearnEnv(load_schema(), interface="entity", topology_mode="dynamic", random_seed=0)
    try:
        observations, _ = env.reset(seed=0)
        show_tables(env, observations, "After reset")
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
