"""Run one short episode, then read its KPI table and scorecard."""

from citylearn.agents.baseline import BusinessAsUsualAgent
from citylearn.citylearn import CityLearnEnv

ROWS_TO_READ = [
    "district_cost_ratio_to_baseline_total_ratio",
    "district_cost_ratio_to_business_as_usual_total_ratio",
    "district_energy_grid_ratio_to_baseline_export_total_ratio",
    "district_solar_self_consumption_ratio_self_consumption_ratio",
    "district_emissions_ratio_to_baseline_total_ratio",
    "district_energy_grid_shape_quality_peak_daily_average_to_baseline_ratio",
]


def run():
    env = CityLearnEnv(
        "citylearn_challenge_2022_phase_all_plus_evs",
        episode_time_steps=24,
        interface="flat",
        render_mode="none",
    )
    try:
        agent = BusinessAsUsualAgent(env)
        observations, _ = env.reset(seed=0)
        terminated = truncated = False
        while not (terminated or truncated):
            actions = agent.predict(observations)
            observations, _, terminated, truncated, _ = env.step(actions)

        kpis = env.evaluate_v2()
        scorecard = env.scorecard(kpis, level="district")
    finally:
        env.close()

    community = kpis[kpis["level"] == "district"].set_index("cost_function")
    selected = community.loc[ROWS_TO_READ, "value"].reset_index()

    print(f"Full table: {len(kpis)} rows, {len(community)} for the community")
    print(selected.to_string(index=False))
    print(f"\nScorecard: {len(scorecard)} rows")
    print(scorecard[["cost_function", "value"]].to_string(index=False))
    return kpis, scorecard, selected


if __name__ == "__main__":
    run()
