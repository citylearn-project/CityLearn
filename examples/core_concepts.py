"""How CityLearn works, one idea after the other, on the dataset of the Get started guide."""

from citylearn.agents.baseline import BusinessAsUsualAgent
from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet


# [schema]
# The schema of a public dataset, as a Python dictionary.
schema = DataSet().get_schema("citylearn_challenge_2022_phase_all_plus_evs")
building = schema["buildings"]["Building_1"]
print("Buildings in the schema:", len(schema["buildings"]))
print("Equipment of Building_1:", ", ".join(
    key for key in ("pv", "electrical_storage", "chargers", "deferrable_appliances") if key in building
))

# Change the community before the simulation: a larger battery in Building_1.
building["electrical_storage"]["attributes"]["capacity"] = 10.0
# [/schema]

# [environment]
env = CityLearnEnv(schema, episode_time_steps=24, interface="entity", render_mode="none")
print("Battery of Building_1:", env.buildings[0].electrical_storage.capacity, "kWh")
print("Episode:", env.episode_time_steps, "time steps of", env.seconds_per_time_step, "seconds")
# [/environment]

# [observations]
observations, info = env.reset(seed=0)
for table, values in observations["tables"].items():
    # One row for each building, charger, car... and one column for each value.
    print("Observation table", table, "has shape", values.shape)
# [/observations]

# [actions]
for kind, spec in env.entity_specs["actions"].items():
    print("Action table", kind, "->", ", ".join(spec["features"]), "| devices:", len(spec["ids"]))
# [/actions]

# [controller]
agent = BusinessAsUsualAgent(env)
actions = agent.predict(observations)
# [/controller]

# [reward]
observations, rewards, terminated, truncated, info = env.step(actions)
print("Rewards after one time step:", len(rewards), "(one for each building)")
# [/reward]

env.close()
