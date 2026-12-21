"""Answer a demand-response request with the community's batteries."""

import csv
import tempfile
from pathlib import Path

import numpy as np

from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet


class DemandResponseRule:
    """Discharge for a down request, charge for an up request, otherwise idle."""

    def __init__(self, env):
        self.action_space = env.action_space["tables"]
        self.action_features = env.entity_specs["actions"]["building"]["features"]
        self.district_features = env.entity_specs["tables"]["district"]["features"]
        self.total_storage_power = sum(
            building.electrical_storage.nominal_power for building in env.buildings
        )

    def predict(self, observations):
        actions = {
            name: np.zeros(space.shape, dtype="float32")
            for name, space in self.action_space.items()
        }
        district = observations["tables"]["district"][0]
        active = district[self.district_features.index("dr_active")] > 0
        if active:
            direction = district[self.district_features.index("dr_direction")]
            target = district[self.district_features.index("dr_target_power_kw")]
            storage = self.action_features.index("electrical_storage")
            actions["building"][:, storage] = np.clip(
                direction * target / self.total_storage_power, -1.0, 1.0
            )
        return actions


def run_demand_response(episode_time_steps=8):
    with tempfile.TemporaryDirectory() as directory:
        requests = Path(directory) / "demand_response_requests.csv"
        with requests.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "request_id",
                    "issuer",
                    "direction",
                    "start_time_step",
                    "end_time_step",
                    "target_power_kw",
                    "activation_price_eur_per_kwh",
                    "shortfall_penalty_eur_per_kwh",
                    "tolerance_power_kw",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "request_id": "evening_down",
                    "issuer": "dso",
                    "direction": "up",
                    "start_time_step": 4,
                    "end_time_step": 4,
                    "target_power_kw": 0.2,
                    "activation_price_eur_per_kwh": 0.35,
                    "shortfall_penalty_eur_per_kwh": 1.20,
                    "tolerance_power_kw": 0.05,
                }
            )

        schema = DataSet().get_schema(
            "citylearn_challenge_2022_phase_all_demand_response"
        )
        schema["demand_response"]["requests_file"] = str(requests)
        env = CityLearnEnv(
            schema,
            episode_time_steps=episode_time_steps,
            interface="entity",
            render_mode="none",
            random_seed=0,
        )
        try:
            agent = DemandResponseRule(env)
            observations, _ = env.reset(seed=0)
            terminated = truncated = False
            while not (terminated or truncated):
                observations, _, terminated, truncated, _ = env.step(
                    agent.predict(observations)
                )
            kpis = env.evaluate_v2(include_business_as_usual=False)
            selected = [
                "district_demand_response_compliance_ratio",
                "district_demand_response_delivered_total_kwh",
                "district_demand_response_net_revenue_total_eur",
            ]
            print(
                kpis.loc[
                    kpis["cost_function"].isin(selected),
                    ["cost_function", "value"],
                ].to_string(index=False)
            )
        finally:
            env.close()


if __name__ == "__main__":
    run_demand_response()
