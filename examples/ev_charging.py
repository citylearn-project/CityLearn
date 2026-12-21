"""Charge electric vehicles when electricity is cheap, and compare with business as usual."""

from typing import List, Optional, Type

import pandas as pd

from citylearn.agents.baseline import BusinessAsUsualAgent
from citylearn.citylearn import CityLearnEnv

DATASET = "citylearn_challenge_2022_phase_all_plus_evs"
CHARGER_ACTION_PREFIX = "electric_vehicle_storage_"
DEPARTURE_MARGIN_STEPS = 8
EV_KPIS = [
    "district_ev_total_charge_kwh",
    "district_ev_departure_audit_min_acceptable_service_feasible_ratio",
    "district_cost_total_control_eur",
]


class CheapPriceEVAgent(BusinessAsUsualAgent):
    """Business-as-usual actions, except for the EV chargers.

    A connected vehicle charges at full power when the price now is no higher
    than each of the three forecast prices (6, 12 and 24 hours ahead in this
    dataset), or when it leaves within ``DEPARTURE_MARGIN_STEPS`` time steps.
    Otherwise its charger stays idle.
    """

    def predict(self, observations: List[List[float]], deterministic: Optional[bool] = None) -> List[List[float]]:
        actions = super().predict(observations, deterministic)
        for names, observation, action_names, action in zip(
            self.observation_names, observations, self.action_names, actions
        ):
            value = dict(zip(names, observation))
            forecast_prices = [value[f"electricity_pricing_predicted_{horizon}"] for horizon in (1, 2, 3)]
            cheap = value["electricity_pricing"] <= min(forecast_prices)
            for index, name in enumerate(action_names):
                if not name.startswith(CHARGER_ACTION_PREFIX):
                    continue
                charger = name[len(CHARGER_ACTION_PREFIX):]
                connected = value[f"electric_vehicle_charger_{charger}_connected_state"] == 1
                steps_to_departure = value[f"connected_electric_vehicle_at_charger_{charger}_departure_time"]
                leaving_soon = 0 <= steps_to_departure <= DEPARTURE_MARGIN_STEPS
                action[index] = 1.0 if connected and (cheap or leaving_soon) else 0.0
        return actions


def run_episode(agent_class: Type[BusinessAsUsualAgent], episode_time_steps: int) -> pd.Series:
    """Run one episode and return the community EV KPIs.

    Parameters
    ----------
    agent_class : type
        The controller to run, ``BusinessAsUsualAgent`` or a subclass.
    episode_time_steps : int
        Number of one-hour time steps in the episode.

    Returns
    -------
    pandas.Series
        The values of ``EV_KPIS``, indexed by KPI name.
    """
    env = CityLearnEnv(DATASET, central_agent=True, episode_time_steps=episode_time_steps,
                       interface="flat", render_mode="none", random_seed=0)
    try:
        agent = agent_class(env)
        observations, _ = env.reset(seed=0)
        terminated = truncated = False
        while not (terminated or truncated):
            observations, _, terminated, truncated, _ = env.step(agent.predict(observations))
        kpis = env.evaluate_v2(include_business_as_usual=False).set_index("cost_function")["value"]
        return kpis[EV_KPIS]
    finally:
        env.close()


def run(episode_time_steps: int = 48) -> pd.DataFrame:
    """Run business as usual and the cheap-price rule, and print their EV KPIs side by side.

    Parameters
    ----------
    episode_time_steps : int, default 48
        Number of one-hour time steps in each episode.

    Returns
    -------
    pandas.DataFrame
        One row for each KPI, with the columns ``business_as_usual`` and ``cheap_price_rule``.
    """
    table = pd.DataFrame({
        "business_as_usual": run_episode(BusinessAsUsualAgent, episode_time_steps),
        "cheap_price_rule": run_episode(CheapPriceEVAgent, episode_time_steps),
    })
    print(table.to_string(float_format="{:.3f}".format))
    return table


if __name__ == "__main__":
    run()
