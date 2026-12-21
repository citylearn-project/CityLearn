"""A controller of your own: charge each car only as fast as it needs."""

from citylearn.citylearn import CityLearnEnv


class ChargeAsNeeded:
    """Charge each connected car at the power that makes it ready at departure."""

    def __init__(self, env):
        # The names of the rows and of the columns of every observation table.
        self.tables = env.entity_specs["tables"]

    def rows(self, observations, table):
        """Return one observation table as {row name: {column name: value}}."""
        names = self.tables[table]
        return {
            row: dict(zip(names["features"], values))
            for row, values in zip(names["ids"], observations["tables"][table])
        }

    def predict(self, observations):
        actions = {}

        for name, charger in self.rows(observations, "charger").items():
            share = 0.0  # share of the maximum power of the charger, from 0 to 1
            if charger["connected_state"] > 0:
                share = charger["required_average_power_kw"] / charger["max_charging_power_kw"]
            actions[f"charger:{name}"] = {"electric_vehicle_storage": min(max(share, 0.0), 1.0)}

        for name, appliance in self.rows(observations, "deferrable_appliance").items():
            # Start a flexible appliance as soon as it may start.
            actions[f"deferrable_appliance:{name}"] = {"start": float(appliance["can_start"] > 0)}

        # The batteries receive no action, so they stay idle.
        return {"map": actions}


def run():
    env = CityLearnEnv(
        "citylearn_challenge_2022_phase_all_plus_evs",
        episode_time_steps=24,
        interface="entity",
        render_mode="none",
    )
    try:
        controller = ChargeAsNeeded(env)
        observations, info = env.reset(seed=0)
        terminated = truncated = False

        while not (terminated or truncated):
            actions = controller.predict(observations)
            observations, rewards, terminated, truncated, info = env.step(actions)

        scorecard = env.scorecard(level="district")
        selected = [
            "district_cost_total_control_eur",
            "district_cost_total_business_as_usual_eur",
            "district_energy_grid_total_import_control_kwh",
            "district_energy_grid_total_import_business_as_usual_kwh",
            "district_ev_departure_audit_min_acceptable_service_feasible_ratio",
        ]
        print(scorecard.loc[
            scorecard["cost_function"].isin(selected),
            ["cost_function", "value"],
        ].to_string(index=False))
        return scorecard
    finally:
        env.close()


if __name__ == "__main__":
    run()
