"""A reward of your own: a penalty for the energy imported from the grid."""

from citylearn.citylearn import CityLearnEnv
from citylearn.reward_function import RewardFunction


class GridImportReward(RewardFunction):
    # The observations that this reward needs from each building.
    required_observation_names = ("net_electricity_consumption",)

    def calculate(self, observations):
        rewards = [-max(float(o["net_electricity_consumption"]), 0.0) for o in observations]
        return [sum(rewards)] if self.central_agent else rewards


def run(central_agent=False):
    env = CityLearnEnv(
        "citylearn_challenge_2022_phase_all_plus_evs",
        central_agent=central_agent,
        episode_time_steps=24,
        interface="entity",
        reward_function=GridImportReward,
        render_mode="none",
    )
    try:
        observations, info = env.reset(seed=0)
        # An empty action leaves every device idle for one time step.
        observations, rewards, terminated, truncated, info = env.step({"map": {}})
        print(len(rewards), "rewards, the first is", round(rewards[0], 3))
        return rewards
    finally:
        env.close()


if __name__ == "__main__":
    run()
