from citylearn.agents.baseline import BusinessAsUsualAgent
from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet

schema = DataSet().get_schema("citylearn_challenge_2022_phase_all_plus_evs")

# The switch: surplus solar energy is sold to the neighbours before the grid.
schema["community_market"] = {
    "enabled": True,
    "type": "settlement",
    "attributes": {
        "local_price_ratio_to_grid_import": 0.8,
        "settlement_version": 2,
        "grid_export_price": 0.04,
    },
}

env = CityLearnEnv(schema, episode_time_steps=24, render_mode="none")
agent = BusinessAsUsualAgent(env)
observations, info = env.reset(seed=0)
terminated = truncated = False

while not (terminated or truncated):
    actions = agent.predict(observations)
    observations, rewards, terminated, truncated, info = env.step(actions)

kpis = env.evaluate_v2()
selected = [
    "district_cost_community_market_counterfactual_total_eur",
    "district_cost_community_market_settled_total_eur",
    "district_cost_community_market_savings_total_eur",
    "district_energy_grid_community_market_local_traded_total_kwh",
]
print(kpis.loc[
    (kpis["level"] == "district") & kpis["cost_function"].isin(selected),
    ["cost_function", "value"],
].to_string(index=False))
env.close()
