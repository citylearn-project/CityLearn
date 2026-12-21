"""Load the Normal scenario of a Portugal REC dataset, and another scenario from its folder."""

from pathlib import Path

from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet

# The Normal scenario of REC-30, for one day of 96 steps of 15 minutes.
env = CityLearnEnv("pt_rec_30", episode_time_steps=96)
print(len(env.buildings), "members,", env.seconds_per_time_step, "s per step,", env.interface, "interface")
env.close()

# Another scenario of the same dataset: its schema is in the evaluation folder.
folder = Path(DataSet().get_dataset("pt_rec_30")).parent
env = CityLearnEnv(str(folder / "evaluation" / "rec_30_combined.json"), episode_time_steps=96)
print(len(env.buildings), "members,", env.seconds_per_time_step, "s per step,", env.interface, "interface")
env.close()
